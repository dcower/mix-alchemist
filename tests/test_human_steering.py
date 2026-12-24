"""Unit tests for `mix_alchemist.engine.human_steering` (schema, compiler, warmstart, guards)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from mix_alchemist.engine import diff_judge as dj
from mix_alchemist.engine import human_steering as hs
from mix_alchemist.engine.mix_graph import DiffMixGraph
from mix_alchemist.engine.track_topology import TrackTopology, stem_specs_from_names


def _make_4stem_graph() -> DiffMixGraph:
    specs = stem_specs_from_names(
        ["Drums", "Bass", "Rhythm Guitar", "Lead Vocal"],
        roles=["drums", "bass", "rhythm_gtr", "lead_vocal"],
        track_idxs=[1, 2, 3, 4],
    )
    topo = TrackTopology.from_stem_specs(specs)
    return DiffMixGraph(
        specs,
        topology=topo,
        sr=44100,
        use_bus_fx=False,
        use_fdn=False,
        use_unmask=False,
        use_lfo_stabilizer=False,
        use_bleed_expander=False,
        device="cpu",
    )


@pytest.mark.parametrize("preset", hs.STEERING_PRESETS)
def test_default_presets_validate(preset: str) -> None:
    doc = hs.default_steering_preset(preset)
    clean = hs.validate_steering(doc)
    assert clean["schema"] == hs.STEERING_SCHEMA
    assert clean["intent"]["preset"] == preset
    assert clean["guards"]["preserve_automated_fx"] is True


def test_validate_rejects_bad_rails() -> None:
    base = hs.default_steering_preset("neutral")
    with pytest.raises(ValueError, match="schema"):
        hs.validate_steering({**base, "schema": "wrong_v0"})
    with pytest.raises(ValueError, match="kind"):
        hs.validate_steering({**base, "kind": "invalid"})
    with pytest.raises(ValueError, match="preset"):
        hs.validate_steering({**base, "intent": {"preset": "polka"}})
    with pytest.raises(ValueError, match="preserve_automated_fx"):
        hs.validate_steering({**base, "guards": {"preserve_automated_fx": False}})
    with pytest.raises(ValueError, match="level_db"):
        bad = json.loads(json.dumps(base))
        bad["families"]["bass"]["level_db"] = -7.5
        hs.validate_steering(bad)
    # Studio fader range accepts -12..+6 and compiler soft-clamps to [-4.5, +4.5]
    studio_doc = json.loads(json.dumps(base))
    studio_doc["families"]["bass"]["level_db"] = -10.0
    assert (
        hs.validate_steering(studio_doc, allow_studio_fader_range=True)["families"]["bass"][
            "level_db"
        ]
        == -10.0
    )
    comp = hs.compile_steering(studio_doc)
    assert comp.fader_deltas_db["bass"] == pytest.approx(-4.5)
    assert comp.fader_warmstart_db["bass"] == pytest.approx(-3.375)
    with pytest.raises(ValueError, match="distinct"):
        hs.validate_steering({**base, "pairwise_votes": [{"winner": "a", "loser": "a"}]})
    with pytest.raises(ValueError, match="graft donor role"):
        hs.validate_steering({**base, "graft": {"donors": {"kazoo": "dir_a"}}})
    with pytest.raises(ValueError, match="dynamics_feel"):
        hs.validate_steering({**base, "targets": {"dynamics_feel": "extreme"}})
    with pytest.raises(ValueError, match=r"targets\.lufs"):
        hs.validate_steering({**base, "targets": {"lufs": -2.0}})


def test_compile_steering_exact_formulas_and_energy_weighting() -> None:
    doc = hs.default_steering_preset("neutral", kind="steering")
    doc["references"]["ref_weight"] = 1.5
    doc["targets"].update(
        {
            "lufs": -10.5,
            "true_peak_dbtp": -1.2,
            "dynamics_feel": "punchy",
            "plr_offset_db": 0.4,
            "master_punch": 1.0,
            "master_warmth": 0.5,
        }
    )
    doc["families"]["drums"].update({"level_db": 1.2, "low_db": 1.0, "punch": 1.0, "room": 0.5})
    doc["families"]["bass"].update({"level_db": 0.6, "low_db": 0.8, "mid_db": 1.2})
    doc["families"]["guitars"].update({"level_db": -0.6, "high_db": -1.0, "width_pct": 125.0})
    doc["families"]["synths"].update({"level_db": 2.0})
    doc["families"]["fx"].update({"level_db": 0.0})
    doc["explicit_critiques"] = ["vocals:presence:+0.8:1.2"]

    topo = SimpleNamespace(
        graph_tracks=[
            SimpleNamespace(role="synth", rms_lin=3.0),
            SimpleNamespace(role="sfx", rms_lin=1.0),
        ]
    )
    c = hs.compile_steering(doc, topology=topo)
    assert c.has_human_tweaks is True
    assert c.w_critique == pytest.approx(12.0)
    assert c.fader_warmstart_db["drums"] == pytest.approx(0.9)
    assert c.stem_anchor_shifts_db["drums"] == pytest.approx(1.2)
    # Energy weighting: synths weight = 9 / 10 = 0.9 => 0.9 * 2.0 = 1.8
    assert c.stem_anchor_shifts_db["other"] == pytest.approx(1.8)
    assert c.eq_deltas_db["bass"]["col_0"] == pytest.approx(0.4)
    assert c.eq_deltas_db["bass"]["g_lm"] == pytest.approx(0.52)
    assert c.eq_deltas_db["bass"]["g_mid"] == pytest.approx(0.96)
    assert c.eq_deltas_db["guitars"]["g_pr"] == pytest.approx(-0.35)
    assert c.eq_deltas_db["guitars"]["g_air"] == pytest.approx(-0.75)
    assert c.width_nudges["guitars"] == pytest.approx(0.35 * 0.5)
    assert c.punch_nudges["drums"] == pytest.approx(0.20)
    assert c.room_nudges["drums"] == pytest.approx(0.02)
    # punchy(+0.8) + plr_offset(+0.4) + 0.35 * master_punch(+1.0)
    assert c.plr_min_offset_db == pytest.approx(1.55)
    assert c.master_warmth_nudge == pytest.approx(0.09)
    # sub critique emitted for drums/bass, not guitars
    cr_keys = {(cr.stem, cr.band) for cr in c.critiques}
    assert ("drums", "sub") in cr_keys
    assert ("bass", "sub") in cr_keys
    assert ("guitars", "sub") not in cr_keys
    assert ("vocals", "presence") in cr_keys

    # Floor & weight overrides
    fc, jw = dj.FloorConfig(), dj.JudgeWeights()
    base_plr, base_kp3, base_pq = fc.plr_min_db, fc.kp3_max_db, jw.w_pq
    fc, jw = hs.apply_steering_to_floor_and_weights(c, fc, jw)
    assert fc.plr_min_db == pytest.approx(base_plr + 1.55)
    assert fc.kp3_max_db == pytest.approx(base_kp3 - 0.35)
    assert jw.w_pq == pytest.approx(base_pq * 1.5)
    assert jw.w_critique == pytest.approx(12.0)

    expl = hs.format_steering_explanation(c)
    assert len(expl.splitlines()) <= 20
    assert "Fader warmstart" in expl


@pytest.mark.parametrize(
    ("feel", "plr_off", "lufs_off", "glue_nudge"),
    [
        ("open", 1.5, 0.0, 0.0),
        ("punchy", 0.8, 0.0, 0.0),
        ("balanced", 0.0, 0.0, 0.0),
        ("glue", -0.4, 0.0, 0.15),
        ("dense", -0.8, 0.6, 0.0),
    ],
)
def test_dynamics_feel_lookup(
    feel: str, plr_off: float, lufs_off: float, glue_nudge: float
) -> None:
    doc = hs.default_steering_preset("neutral")
    doc["targets"]["dynamics_feel"] = feel
    c = hs.compile_steering(doc)
    assert c.plr_min_offset_db == pytest.approx(plr_off)
    assert c.lufs_offset_db == pytest.approx(lufs_off)
    assert c.master_glue_drive_nudge == pytest.approx(glue_nudge)


def test_warmstart_direction_clamps_and_fader_lock_mask() -> None:
    g = _make_4stem_graph()
    f0 = g.fader_db.detach().clone()
    eq0 = g.eq_block.detach().clone()
    doc = hs.default_steering_preset("neutral")
    doc["families"]["bass"].update({"level_db": 4.0, "low_db": 2.0, "mid_db": 2.0})
    doc["families"]["guitars"].update({"level_db": -2.0, "high_db": -1.5})
    doc["guards"].update(
        {"max_fader_move_db": 2.0, "max_eq_move_db": 3.0, "lock_fader_tracks": [4]}
    )
    comp = hs.compile_steering(doc)
    info = hs.apply_steering_warmstart(g, comp)
    assert info["locked_fader_indices"] == [3]
    # Bass clamped to +2.0 dB rail
    assert float(g.fader_db[1].item() - f0[1].item()) == pytest.approx(2.0, abs=1e-4)
    # Guitar shifted down -1.5 dB (0.75 * -2.0)
    assert float(g.fader_db[2].item() - f0[2].item()) == pytest.approx(-1.5, abs=1e-4)
    # Bass low/mid EQ moved strictly positive
    assert float(g.eq_block[1, 1].item() - eq0[1, 1].item()) > 0.0
    # Locked vocal grad mask zeros gradient on index 3 while preserving bass index 1
    loss = (g.fader_db**2).sum() + g.fader_db.sum()
    loss.backward()
    assert g.fader_db.grad is not None
    assert float(g.fader_db.grad[3].item()) == 0.0
    assert math.isfinite(float(g.fader_db.grad[1].item()))
    assert abs(float(g.fader_db.grad[1].item())) > 0.0


def test_save_and_load_steering_roundtrip(tmp_path: Path) -> None:
    doc = hs.default_steering_preset("rock", kind="steering")
    doc["intent"]["notes"] = "More snare snap, less guitar fizz."
    out_p = hs.save_steering(doc, tmp_path / "steering.json")
    loaded = hs.load_steering(out_p)
    assert loaded["intent"]["preset"] == "rock"
    assert loaded["intent"]["notes"] == "More snare snap, less guitar fizz."
