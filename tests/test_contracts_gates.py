"""Unit tests for `contracts`, `diff_int6_guard`, and `gates`."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from mix_alchemist.engine.contracts import (
    RefMetaContract,
    Stage1Context,
    Stage3BOutput,
    Stage3Output,
    Stage4Output,
    Stage5Output,
    validate_required_handoff,
)
from mix_alchemist.engine.diff_int6_guard import DiffInt6Guard
from mix_alchemist.engine.gates import (
    compute_kick_pump_detail,
    evaluate_dual_kp3,
    evaluate_layer_a_gates,
    has_guitar_ops,
)

SR = 44100


def _clean_stereo_np(dur_s: float = 1.5, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(dur_s * SR))
    t = np.arange(n, dtype=np.float64) / float(SR)
    # Mono sub (<150 Hz) + gently decorrelated mids/highs at safe -4 dBFS peak
    sub = 0.22 * np.sin(2.0 * math.pi * 75.0 * t)
    mid_l = 0.14 * np.sin(2.0 * math.pi * 440.0 * t) + 0.04 * rng.standard_normal(n)
    mid_r = 0.14 * np.sin(2.0 * math.pi * 443.0 * t + 0.6) + 0.04 * rng.standard_normal(n)
    x = np.stack([sub + mid_l, sub + mid_r], axis=1)
    pk = float(np.max(np.abs(x)))
    if pk > 0.6:
        x *= 0.6 / pk
    return x.astype(np.float32)


def test_contracts_validation_and_mapping_roundtrip() -> None:
    ref = RefMetaContract.from_mapping({"ref_lufs": -10.5, "ref_paths": ["ref.wav"]})
    assert ref["ref_lufs"] == -10.5
    assert "ref_lufs_target" in ref
    d = ref.to_dict()
    assert d["ref_paths"] == ["ref.wav"]

    with pytest.raises(ValueError, match="ref_lufs_target"):
        RefMetaContract(ref_lufs_target=-200.0)
    with pytest.raises(ValueError, match="PLR"):
        RefMetaContract(ref_plr_min_db=15.0, ref_plr_max_db=10.0)
    with pytest.raises(ValueError, match="sub_mono_min"):
        RefMetaContract(sub_mono_min=1.5)
    with pytest.raises(ValueError, match="finite"):
        RefMetaContract(ref_lufs_target=float("nan"))

    validate_required_handoff({"a": 1, "b": None}, ["a", "b"], "test", allow_none=["b"])
    with pytest.raises(ValueError, match="missing="):
        validate_required_handoff({"a": 1}, ["a", "b"], "test")
    with pytest.raises(ValueError, match="null="):
        validate_required_handoff({"a": 1, "b": None}, ["a", "b"], "test")

    stems = np.zeros((1, 2, 2, 64), dtype=np.float32)
    ctx = Stage1Context(
        session=None,
        items=[{"orig": 1, "name": "Kick", "role": "kick"}],
        stems_4d_stereo=stems,
        res_other_stereo=None,
        parent_map={1: None},
        pol_allowed=None,
        has_native_room=False,
        crop_lufs_0_lufs=[-14.0, -12.0],
        section_lufs_0_lufs=[-14.0, -12.0],
        train_sec_ids=["v1", "c1"],
        strata=["quiet", "peak"],
        orig_ms_db=None,
        orig_gtr_rel_db=None,
        orig_other_vs_gtr_db=None,
        orig_drums_rel_db=None,
        orig_bass_rel_db=None,
        kick_peaks=None,
        pre_gain_linear=1.0,
        zero_point_parity_db={},
        curves_input={},
        base_vols_db={1: 0.0},
        deharsh_tracks=[],
        aux_track=None,
        ref_meta=ref,
        protected_fx=[],
        director_ops=[],
        director_plan=None,
        director_report={},
        vst_unlock={},
        stripped_graph=None,
    )
    assert ctx["stems_4d"].shape == (1, 2, 2, 64)
    with pytest.raises(ValueError, match="pre_gain_linear"):
        Stage1Context(**{**ctx.to_dict(), "pre_gain_linear": 0.0})
    with pytest.raises(ValueError, match="NaN/Inf"):
        bad = stems.copy()
        bad[0, 0, 0, 0] = np.nan
        Stage1Context(**{**ctx.to_dict(), "stems_4d_stereo": bad})

    stereo = np.zeros((16, 2), dtype=np.float32)
    s3 = Stage3Output(
        recipe_ops=[{"op": "set_track_vol", "track": 1, "vol_db": 0.0}],
        opt_mix_stereo=stereo,
        base_mix_stereo=stereo,
        target_full_lufs=-11.5,
        diff_judge_loss=1.2,
    )
    assert s3["ops"] == s3.recipe_ops
    with pytest.raises(ValueError, match="2-D stereo"):
        Stage3Output(
            recipe_ops=[],
            opt_mix_stereo=np.zeros((16,), dtype=np.float32),
            base_mix_stereo=stereo,
            target_full_lufs=-11.5,
            diff_judge_loss=0.0,
        )
    with pytest.raises(ValueError, match="missing="):
        Stage3Output(
            recipe_ops=[],
            opt_mix_stereo=stereo,
            base_mix_stereo=stereo,
            target_full_lufs=-11.5,
            diff_judge_loss=0.0,
            control_field_state={"in_dim": 8},
        )

    s3b = Stage3BOutput.disabled([{"op": "set_track_vol", "track": 1, "vol_db": 0.0}])
    assert s3b.enabled is False and s3b.to_report_dict()["enabled"] is False
    with pytest.raises(ValueError, match="yield"):
        Stage3BOutput(enabled=True, winner_ops=[], solver="scbo", yield_n=2, yield_feas=3)

    s4 = Stage4Output(ops=[{"op": "set_track_vol", "track": 1, "vol_db": 0.0}])
    assert s4.parmenv_ops == []
    with pytest.raises(TypeError, match="parmenv_ops"):
        Stage4Output(ops=[], parmenv_ops="bad")  # type: ignore[arg-type]

    s5_kwargs = {
        "song_name": "demo",
        "mode": "sim",
        "dry_run": True,
        "recipe_path": "r.json",
        "report_path": "rep.json",
        "harness_report_path": "h.json",
        "pref_ui_path": None,
        "mix_score_v2": 80.0,
        "baseline_mix_score_v2": 70.0,
        "score_lift": 10.0,
        "lufs": -11.5,
        "tp_dbtp": -1.2,
        "plr_db": 10.3,
        "sub_mono": 0.95,
        "ms_ratio_db": -4.2,
        "kp3_db": 1.1,
        "clips": 0,
        "feasible": True,
        "hard_failures": [],
        "artist_fx_safe": True,
        "ysfx_verified": True,
        "stage_timings_s": {"s1": 0.5},
    }
    assert Stage5Output(**s5_kwargs).feasible is True
    with pytest.raises(ValueError, match="artist_fx_safe"):
        Stage5Output(**{**s5_kwargs, "artist_fx_safe": False})
    with pytest.raises(ValueError, match="inconsistent"):
        Stage5Output(**{**s5_kwargs, "hard_failures": ["clips:3"]})


def test_diff_int6_guard_clean_clipped_crackle_phase_and_shapes() -> None:
    torch.manual_seed(0)
    guard = DiffInt6Guard(sr=SR)
    n = 4096
    t = torch.arange(n, dtype=torch.float32) / float(SR)
    # Multi-harmonic + gentle noise mimics clean music (pure single sine has flat peaks)
    clean_1d = (
        0.15 * torch.sin(2.0 * math.pi * 110.0 * t)
        + 0.12 * torch.sin(2.0 * math.pi * 440.0 * t)
        + 0.08 * torch.randn(n)
    )
    clean_2ch = torch.stack([clean_1d, clean_1d], dim=0).requires_grad_(True)

    tot_c, parts_c = guard(clean_2ch)
    assert torch.isfinite(tot_c)
    assert float(tot_c.item()) < 0.05
    assert float(parts_c["sub_clip"].item()) < 0.01
    assert float(parts_c["phase_vdip"].item()) < 0.01
    tot_c.backward()
    assert clean_2ch.grad is not None and torch.isfinite(clean_2ch.grad).all()

    # Clipped flat-top burst triggers elevated sub_clip
    clipped_1d = torch.clamp(2.5 * torch.sin(2.0 * math.pi * 220.0 * t), -0.8, 0.8)
    clipped_2ch = torch.stack([clipped_1d, clipped_1d], dim=0).requires_grad_(True)
    tot_cl, parts_cl = guard(clipped_2ch)
    assert float(parts_cl["sub_clip"].item()) > float(parts_c["sub_clip"].item())
    assert float(tot_cl.item()) > float(tot_c.item())
    tot_cl.backward()
    assert clipped_2ch.grad is not None and torch.isfinite(clipped_2ch.grad).all()

    # Asymmetric single-channel HF crackle impulse triggers crackle_asym
    crackle = torch.stack([clean_1d.clone(), clean_1d.clone()], dim=0)
    crackle[1, 100::512] += 0.9
    _, parts_cr = guard(crackle)
    assert float(parts_cr["crackle_asym"].item()) > 0.1

    # Anti-phase stereo 440 Hz triggers phase_vdip
    antiphase = torch.stack([clean_1d, -clean_1d], dim=0)
    _, parts_ph = guard(antiphase)
    assert float(parts_ph["phase_vdip"].item()) > 1.0

    # B=2 4D batching + 3D + silent zero-input NaN safety
    batch4 = torch.stack(
        [
            torch.stack([clean_2ch.detach(), clipped_2ch.detach()], dim=0),
            torch.zeros(2, 2, n),
        ],
        dim=0,
    ).requires_grad_(True)
    tot_b, _ = guard(batch4)
    assert torch.isfinite(tot_b)
    tot_b.backward()
    assert batch4.grad is not None and torch.isfinite(batch4.grad).all()

    with pytest.raises(ValueError, match="stereo"):
        guard(torch.zeros(1, 1, 1, n))


def test_gates_clean_vs_clipped_and_helpers() -> None:
    clean = _clean_stereo_np(dur_s=1.5)
    profile = {"gate_plr_floor_db": 6.0, "sub_mono_min": 0.85}

    res_clean = evaluate_layer_a_gates(clean, profile, orig=clean, sr=SR, run_integrity=False)
    assert res_clean["feasible"], f"Clean signal unexpectedly failed: {res_clean['hard_failures']}"

    # Hard-clipped burst fails master_clips, master_true_peak, and master_flat_top_clip
    clipped = np.clip(clean * 6.0, -1.0, 1.0).astype(np.float32)
    res_clip = evaluate_layer_a_gates(clipped, profile, orig=clean, sr=SR, run_integrity=False)
    assert not res_clip["feasible"]
    fails = " ".join(res_clip["hard_failures"])
    assert "master_clips" in fails
    assert "master_true_peak" in fails

    # Anti-phase burst fails stereo_phase_cancel
    anti = clean.copy()
    anti[:, 1] = -anti[:, 1]
    res_anti = evaluate_layer_a_gates(anti, profile, orig=clean, sr=SR, run_integrity=False)
    assert not res_anti["feasible"]
    assert any("stereo_phase_cancel" in f for f in res_anti["hard_failures"])

    # KP3 helpers on short/silent & empty inputs
    assert compute_kick_pump_detail(np.zeros((1000, 2), dtype=np.float32), sr=SR)["n_peaks"] == 0
    assert evaluate_dual_kp3({}, {}, {}, sr=SR)["passed"] is True

    # has_guitar_ops helper
    ops = [
        {"op": "set_track_vol", "track": 5, "vol_db": -1.0},
        {"op": "set_track_vol", "track": 2, "vol_db": 0.5},
    ]
    assert has_guitar_ops(ops, guitar_track_ids=[5, 6]) is True
    assert has_guitar_ops(ops, guitar_track_ids=[9, 10]) is False
