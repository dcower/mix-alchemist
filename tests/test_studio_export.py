"""Unit tests for `mix_alchemist.studio.stem_export`."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from mix_alchemist.engine.mix_graph import DiffMixGraph
from mix_alchemist.engine.track_topology import TrackTopology, stem_specs_from_names
from mix_alchemist.studio.stem_export import (
    BUS_NAMES,
    STUDIO_MANIFEST_VERSION,
    STUDIO_SR,
    export_studio_pack,
    export_studio_pack_from_wavs,
    partition_graph_buses,
    role_to_studio_bus,
)


def _tone(freq_hz: float, amp: float, n: int, sr: int = 44100, pan: float = 0.0) -> torch.Tensor:
    t = torch.arange(n, dtype=torch.float32) / float(sr)
    sig = amp * torch.sin(2.0 * math.pi * freq_hz * t)
    lg = math.sqrt(0.5 * (1.0 - pan))
    rg = math.sqrt(0.5 * (1.0 + pan))
    return torch.stack([sig * lg, sig * rg], dim=0)


def _make_multitrack_graph(sr: int = 44100) -> tuple[DiffMixGraph, torch.Tensor, torch.Tensor]:
    names = ["Drums Bus", "Kick", "Snare", "Bass", "Rhythm Gtr", "Lead Vocal", "Synth Pad"]
    roles = ["drums", "kick", "snare", "bass", "rhythm_gtr", "lead_vocal", "synth"]
    track_idxs = [1, 2, 3, 4, 5, 6, 7]
    parent_map = {1: None, 2: 1, 3: 1, 4: None, 5: None, 6: None, 7: None}
    specs = stem_specs_from_names(names, roles=roles, track_idxs=track_idxs, parent_map=parent_map)
    topo = TrackTopology.from_stem_specs(specs)
    g = DiffMixGraph(
        specs,
        topology=topo,
        sr=sr,
        use_bus_fx=False,
        use_fdn=True,
        use_unmask=False,
        use_lfo_stabilizer=False,
        use_bleed_expander=False,
        device="cpu",
    )
    # Force non-zero room send so room_wet contributes cleanly to other_fx
    with torch.no_grad():
        g.room_send.data[:] = 0.12

    n = int(sr * 1.0)
    stems = torch.stack(
        [
            torch.zeros(2, n),  # bus placeholder
            _tone(62.0, 0.22, n, sr=sr),  # kick
            _tone(210.0, 0.16, n, sr=sr, pan=-0.1),  # snare
            _tone(92.0, 0.20, n, sr=sr),  # bass
            _tone(330.0, 0.14, n, sr=sr, pan=0.6),  # guitar
            _tone(520.0, 0.15, n, sr=sr, pan=0.05),  # lead vocal
            _tone(780.0, 0.08, n, sr=sr, pan=-0.5),  # synth pad
        ],
        dim=0,
    ).unsqueeze(1)  # [K, S=1, C=2, N]
    residual = _tone(1450.0, 0.03, n, sr=sr, pan=-0.2).unsqueeze(0)  # [S=1, 2, N]
    return g, stems, residual


def test_role_partition_disjoint_vocals_and_leads() -> None:
    assert role_to_studio_bus("kick") == "drums"
    assert role_to_studio_bus("toms") == "drums"
    assert role_to_studio_bus("perc") == "drums"
    assert role_to_studio_bus("808") == "bass"
    assert role_to_studio_bus("rhythm_gtr") == "guitars"
    assert role_to_studio_bus("lead_guitar") == "guitars"
    assert role_to_studio_bus("lead_vocal") == "vocals_leads"
    assert role_to_studio_bus("lead") == "vocals_leads"
    assert role_to_studio_bus("synth") == "other_fx"
    assert role_to_studio_bus("sfx") == "other_fx"


def test_partition_graph_buses_null_residual_and_no_vocal_overlap() -> None:
    g, stems, residual = _make_multitrack_graph(sr=44100)
    scaled_buses, y_mix, audit = partition_graph_buses(g, stems, residual_mix=residual)
    assert tuple(scaled_buses.keys()) == BUS_NAMES
    assert y_mix.shape[0] == 1
    assert audit["null_max_abs"] < 1e-4
    assert audit["null_rms_dbfs"] < -90.0

    # Verify exact numerical sum equals k_norm * premaster directly against forward()
    with torch.no_grad():
        _, aux = g.forward(stems, pre_gain=1.0, skip_master=False, residual_mix=residual)
    k_norm = float(audit["k_norm"])
    bus_sum = sum(b.to(torch.float64) for b in scaled_buses.values())
    ref_pm = aux["premaster"].to(torch.float64) * k_norm
    max_abs = float((bus_sum - ref_pm).abs().max().item())
    assert max_abs < 1e-4

    # Verify vocals are assigned strictly to vocals_leads (not duplicated into other_fx)
    assert "Lead Vocal" in audit["assignments"]["vocals_leads"]
    assert "Lead Vocal" not in audit["assignments"]["other_fx"]
    assert "Synth Pad" in audit["assignments"]["other_fx"]
    assert float(scaled_buses["vocals_leads"].abs().max().item()) > 1e-3


def test_export_studio_pack_48k_pcm16_and_energy_shares(tmp_path: Path) -> None:
    g_a, stems, residual = _make_multitrack_graph(sr=44100)
    g_b, _, _ = _make_multitrack_graph(sr=44100)
    with torch.no_grad():
        g_b.fader_db.data[3] = 2.0  # bass boost in direction B

    manifest = export_studio_pack(
        tmp_path,
        graphs={"ref_balanced": g_a, "bass_forward": g_b},
        stems_by_section={"sec_1": stems},
        section_labels={"sec_1": "S1 Test"},
        raw_mixes={"sec_1": stems.sum(dim=0)},
        residual_by_section={"sec_1": residual},
        target_lufs=-11.5,
    )
    assert manifest["schema"] == STUDIO_MANIFEST_VERSION
    assert manifest["sample_rate"] == STUDIO_SR
    assert manifest["bit_depth"] == 16
    assert (tmp_path / "studio_pack" / "manifest.json").is_file()

    sec = manifest["sections"][0]
    assert sec["stems"]["available"] is True
    assert sec["stems"]["null_residual_dbfs"] < -90.0
    w_k = sec["stems"]["energy_shares"]
    assert set(w_k.keys()) == set(BUS_NAMES)
    assert sum(w_k.values()) == pytest.approx(1.0, abs=1e-6)

    for rel in (*sec["stems"]["paths"].values(), sec["stems"]["reference_mix"]):
        fp = tmp_path / "studio_pack" / rel
        assert fp.is_file()
        info = sf.info(str(fp))
        assert info.samplerate == STUDIO_SR
        assert info.subtype == "PCM_16"
        assert info.channels == 2


def test_export_studio_pack_from_wavs_fallback_three_sections(tmp_path: Path) -> None:
    sr = 44100
    n = sr * 12  # 12s -> splits cleanly into 3 contrasting 2s sections
    t = np.arange(n, dtype=np.float32) / float(sr)
    env = np.concatenate(
        [np.full(n // 3, 0.08), np.full(n // 3, 0.20), np.full(n - 2 * (n // 3), 0.35)]
    )
    mix = np.stack([env * np.sin(2 * np.pi * 220 * t), env * np.sin(2 * np.pi * 221 * t)], axis=1)
    sf.write(str(tmp_path / "final_mix.wav"), mix.astype(np.float32), sr, subtype="PCM_16")
    sf.write(str(tmp_path / "raw_mix.wav"), (mix * 0.7).astype(np.float32), sr, subtype="PCM_16")
    stems_dir = tmp_path / "stems"
    stems_dir.mkdir()
    sf.write(str(stems_dir / "drums_bus.wav"), (mix * 0.5).astype(np.float32), sr, subtype="PCM_16")
    sf.write(str(stems_dir / "bass.wav"), (mix * 0.5).astype(np.float32), sr, subtype="PCM_16")

    manifest = export_studio_pack_from_wavs(tmp_path, clip_dur_s=2.0, max_sections=3)
    assert len(manifest["sections"]) == 3
    assert manifest["has_raw"] is True
    for sec in manifest["sections"]:
        assert sec["stems"]["available"] is True
        w_k = sec["stems"]["energy_shares"]
        assert sum(w_k.values()) == pytest.approx(1.0, abs=1e-6)
        assert "raw" in sec["mixes"]
        assert "current" in sec["mixes"]
    reloaded = json.loads((tmp_path / "studio_pack" / "manifest.json").read_text(encoding="utf-8"))
    assert reloaded["sample_rate"] == STUDIO_SR
