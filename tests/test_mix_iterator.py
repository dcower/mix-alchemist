"""CPU-only synthetic integration tests for `brief -> mix -> iterate` and graft + BT votes."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from mix_alchemist.engine import alchemist_2 as a2
from mix_alchemist.engine import human_steering as hs
from mix_alchemist.engine import mix_explorer as me
from mix_alchemist.engine import mix_iterator as mi
from mix_alchemist.engine.mix_graph import DiffMixGraph

SR = 44100


def _write_synthetic_4stem_dir(stem_dir: Path, dur_s: float = 2.0) -> Path:
    stem_dir.mkdir(parents=True, exist_ok=True)
    n = int(SR * dur_s)
    t = np.arange(n, dtype=np.float32) / float(SR)
    rng = np.random.default_rng(13)
    # Kick/snare pulse + bass + stereo guitar + vocal tone
    drums_m = 0.22 * np.sin(2.0 * math.pi * 65.0 * t) * np.exp(-5.0 * (t % 0.5))
    bass_m = 0.16 * np.sin(2.0 * math.pi * 82.0 * t) + 0.08 * np.sin(2.0 * math.pi * 328.0 * t)
    gtr_l = 0.12 * np.sin(2.0 * math.pi * 440.0 * t) + 0.02 * rng.standard_normal(n).astype(
        np.float32
    )
    gtr_r = 0.12 * np.sin(2.0 * math.pi * 442.0 * t) + 0.02 * rng.standard_normal(n).astype(
        np.float32
    )
    vox_m = 0.10 * np.sin(2.0 * math.pi * 980.0 * t)
    for name, arr in (
        ("01_Drums.wav", np.stack([drums_m, drums_m], axis=1)),
        ("02_Bass.wav", np.stack([bass_m, bass_m], axis=1)),
        ("03_Rhythm_Guitar.wav", np.stack([gtr_l, gtr_r], axis=1)),
        ("04_Lead_Vocal.wav", np.stack([vox_m, vox_m], axis=1)),
    ):
        sf.write(str(stem_dir / name), arr.astype(np.float32), SR)
    return stem_dir


def test_brief_mix_iterate_dry_run_end_to_end(tmp_path: Path) -> None:
    stem_dir = _write_synthetic_4stem_dir(tmp_path / "stems")
    brief = hs.default_steering_preset("rock", kind="brief")
    brief["targets"]["lufs"] = -12.0
    brief_path = hs.save_steering(brief, tmp_path / "mix_brief.json")

    run1_dir = tmp_path / "run_01"
    res1 = a2.run_alchemist_2(
        a2.Alchemist2Config(
            input_path=stem_dir,
            out_dir=run1_dir,
            mode="fast",
            device="cpu",
            dry_run=True,
            brief_path=brief_path,
            neural_profile="dsp-only",
        )
    )
    assert res1.artist_fx_audit["passed"] is True
    assert (run1_dir / "run_context.json").is_file()
    assert (run1_dir / "graph_state.pt").is_file()
    ctx1 = json.loads((run1_dir / "run_context.json").read_text(encoding="utf-8"))
    assert ctx1["kind"] == "mix"
    assert ctx1["neural_profile"] == "dsp-only"
    assert ctx1["target_lufs"] == -12.0

    snap1 = me.load_graph_state(run1_dir / "graph_state.pt")
    specs = snap1["graph_init"]["specs"]
    role_to_idx = {str(s["role"]).lower(): i for i, s in enumerate(specs)}
    f_before = snap1["state_dict"]["fader_db"].clone()

    # Steering boosts bass, cuts guitars, locks vocal fader, and logs a vote
    vox_role = next(r for r in role_to_idx if "vocal" in r)
    steering = hs.default_steering_preset("neutral", kind="steering")
    steering["families"]["bass"].update({"level_db": 2.5, "mid_db": 2.0})
    steering["families"]["guitars"].update({"level_db": -1.8, "high_db": -1.2})
    steering["guards"]["lock_track_roles"] = [vox_role]
    steering["pairwise_votes"] = [
        {"winner": "current", "loser": "raw", "role": "bass", "section": "dry_00"}
    ]
    steering_path = hs.save_steering(steering, run1_dir / "human_steering.json")

    run2_dir = tmp_path / "run_02"
    res2 = mi.run_iterate(
        run1_dir,
        steering_path,
        run2_dir,
        harmonize_steps=6,
        lam_anchor=2.0,
        neural_profile="dsp-only",
        export_studio_stems=False,
        device="cpu",
        dry_run=True,
    )
    assert res2.artist_fx_safe is True
    assert res2.neural_profile == "dsp-only"
    assert (run2_dir / "graph_state.pt").is_file()
    assert (run2_dir / "recipe.json").is_file()
    assert (run2_dir / "run_context.json").is_file()
    assert (run2_dir / "iterate_report.json").is_file()
    assert res2.user_pref_bt_path is not None and Path(res2.user_pref_bt_path).is_file()

    bt_payload = json.loads(Path(res2.user_pref_bt_path).read_text(encoding="utf-8"))
    assert bt_payload["n_votes"] == 1
    assert bt_payload["n_comparisons"] >= 1

    snap2 = me.load_graph_state(run2_dir / "graph_state.pt")
    f_after = snap2["state_dict"]["fader_db"]
    bass_i = role_to_idx["bass"]
    gtr_i = next(i for r, i in role_to_idx.items() if "gtr" in r or "guitar" in r)
    vox_i = next(i for r, i in role_to_idx.items() if "vocal" in r)
    assert float(f_after[bass_i].item()) > float(f_before[bass_i].item())
    assert float(f_after[gtr_i].item()) < float(f_before[gtr_i].item())
    assert abs(float(f_after[vox_i].item()) - float(f_before[vox_i].item())) < 1e-4


def test_iterate_with_graft_donors_and_bt_update(tmp_path: Path) -> None:
    stem_dir = _write_synthetic_4stem_dir(tmp_path / "stems")
    explore_dir = tmp_path / "explore_01"
    explore_dir.mkdir()
    s1 = a2._stage1_ingest_and_director(
        a2.Alchemist2Config(
            input_path=stem_dir, out_dir=explore_dir, mode="fast", device="cpu", dry_run=True
        )
    )
    specs = a2._lazy("diff_mix_graph").stem_specs_from_names(
        [str(it["name"]) for it in s1.items],
        roles=[it["role"] for it in s1.items],
        track_idxs=[it["orig"] for it in s1.items],
        parent_map=s1.parent_map,
        pol_allowed=s1.pol_allowed,
    )
    bass_idx = next(i for i, sp in enumerate(specs) if str(sp.role).lower() == "bass")
    gtr_idx = next(
        i
        for i, sp in enumerate(specs)
        if "gtr" in str(sp.role).lower() or "guitar" in str(sp.role).lower()
    )
    for d_name, bass_f, gtr_f, m_score in (
        ("ref_balanced", 0.0, 0.0, 65.0),
        ("bass_forward", 2.2, -0.8, 72.0),
    ):
        g = DiffMixGraph(
            specs,
            topology=s1.topology,
            sr=SR,
            use_bus_fx=False,
            use_fdn=False,
            use_unmask=False,
            use_lfo_stabilizer=False,
            use_bleed_expander=False,
            device="cpu",
        )
        with torch.no_grad():
            g.fader_db.data[bass_idx] = bass_f
            g.fader_db.data[gtr_idx] = gtr_f
        me.save_graph_state(
            g,
            explore_dir / d_name / "graph_state.pt",
            direction=d_name,
            song_name=str(s1.session.song_name),
            bus_metrics={
                "mix_lufs": -12.0,
                "bus_rel_db": {"bass": -6.0 + bass_f},
                "stem_features_8d": [0.0 if bass_f == 0.0 else 1.5] + [0.0] * 7,
            },
            mix_metrics={"mix_score_v2": m_score, "pq_mean": 6.5 if bass_f == 0.0 else 7.2},
            compile_meta={"base_ops": [], "base_vols": {}, "max_ops": 24},
        )
    hs.write_run_context(
        explore_dir,
        kind="explore",
        song_name=str(s1.session.song_name),
        input_path=stem_dir,
        mode="fast",
        target_lufs=-12.0,
        sr=SR,
        neural_profile="dsp-only",
    )

    steering = hs.default_steering_preset("neutral", kind="steering")
    steering["graft"] = {"base": "ref_balanced", "donors": {"bass": "bass_forward"}}
    steering["pairwise_votes"] = [
        {"winner": "bass_forward", "loser": "ref_balanced", "role": "bass"}
    ]
    st_path = hs.save_steering(steering, explore_dir / "human_steering.json")

    out_dir = tmp_path / "iterate_graft"
    res = mi.run_iterate(
        explore_dir,
        st_path,
        out_dir,
        harmonize_steps=4,
        lam_anchor=3.0,
        neural_profile="dsp-only",
        export_studio_stems=False,
        device="cpu",
        dry_run=True,
    )
    assert res.donor_map == {"base": "ref_balanced", "bass": "bass_forward"}
    assert res.artist_fx_safe is True
    assert res.user_pref_bt_path is not None
    bt = json.loads(Path(res.user_pref_bt_path).read_text(encoding="utf-8"))
    assert bt["n_comparisons"] >= 2
    assert bt["phys_l2_norm"] > 0.0
    snap = me.load_graph_state(out_dir / "graph_state.pt")
    assert float(snap["state_dict"]["fader_db"][bass_idx].item()) > 1.0
