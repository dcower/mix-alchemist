"""Unit tests for v21 Pareto-dominant optimizer-geometry fixes."""

from __future__ import annotations

import inspect
import math
from typing import Any

import numpy as np
import pytest
import torch

from mix_alchemist.engine.diff_clip_loss import ClipDistortionConfig, DiffClipDistortionLoss
from mix_alchemist.engine.diff_int6_guard import DiffInt6Guard, Int6GuardConfig
from mix_alchemist.engine.mix_graph import DiffMixGraph
from mix_alchemist.engine.mix_optimizer import optimize_mix_graph, post_prune_lr_lambda
from mix_alchemist.engine.mix_score_v3 import resolve_genre_with_manifold
from mix_alchemist.engine.mix_score_v3_dsp import infer_genre_posterior
from mix_alchemist.engine.opt_solvers import apply_gradient_share_floor
from mix_alchemist.engine.optimize.bo.gp_surrogate import propose_scbo_batch
from mix_alchemist.engine.optimize.bo.scbo_runner import (
    compute_min_constraint_slack,
    phase1_rank_key,
)
from mix_alchemist.engine.track_topology import stem_specs_from_names

SR = 44100


def _make_toy_graph(sr: int = 8000) -> tuple[DiffMixGraph, torch.Tensor]:
    specs = stem_specs_from_names(["Drums", "Bass"], roles=["drums", "bass"], track_idxs=[1, 2])
    g = DiffMixGraph(
        specs,
        sr=sr,
        use_bus_fx=False,
        use_fdn=False,
        use_unmask=False,
        use_lfo_stabilizer=False,
        use_bleed_expander=False,
        device="cpu",
    )
    n = 1024
    t = torch.arange(n, dtype=torch.float32) / float(sr)
    drums = 0.25 * torch.sin(2.0 * math.pi * 120.0 * t)
    bass = 0.20 * torch.sin(2.0 * math.pi * 80.0 * t)
    stems = torch.stack(
        [
            torch.stack([torch.stack([drums, drums]), torch.stack([drums, drums])]),
            torch.stack([torch.stack([bass, bass]), torch.stack([bass, bass])]),
        ]
    )
    return g, stems


def test_post_prune_lr_monotonic_warmup_and_default() -> None:
    sig = inspect.signature(optimize_mix_graph)
    assert float(sig.parameters["post_prune_lr_scale"].default) == pytest.approx(0.25)

    # At post_prune_lr_scale=0.25, 3-step warmup ramps 0.12 -> 0.19 -> 0.25 * base_lr
    ramp_eff = [0.25 * post_prune_lr_lambda(s, t_pol=8, warmup_steps=3) for s in range(8)]
    assert ramp_eff[0] == pytest.approx(0.12, abs=1e-6)
    assert ramp_eff[1] == pytest.approx(0.19, abs=1e-6)
    assert ramp_eff[2] == pytest.approx(0.25, abs=1e-6)
    # Monotonic decay after warmup peak
    assert all(ramp_eff[i] >= ramp_eff[i + 1] - 1e-9 for i in range(2, 7))
    assert 0.25 * post_prune_lr_lambda(8, t_pol=8, warmup_steps=3) == pytest.approx(
        0.25 * 0.18, abs=1e-6
    )

    # End-to-end check on optimize_mix_graph lr_history (no 3x upward shock after pruning)
    g, stems = _make_toy_graph()
    base_lr = 0.045
    res = optimize_mix_graph(
        g,
        stems,
        judge=None,
        steps_a=6,
        steps_b=5,
        steps_c=0,
        lr=base_lr,
        use_param_groups=True,
        use_config_mtl=False,
        use_asam_polish=False,
        use_lbfgs_polish=False,
        use_physical_ema=False,
        full_batch_polish=False,
    )
    lrh = res.diagnostics["lr_history"]
    prune_idx = next(i for i, e in enumerate(lrh) if e["is_prune_step"])
    lr_before = float(lrh[prune_idx]["lr"])
    post_lrs = [float(e["lr"]) for e in lrh[prune_idx + 1 :]]
    assert len(post_lrs) == 5
    # First post-prune LR must NOT jump up (strictly below Phase-A ending LR)
    assert post_lrs[0] < lr_before
    # Smooth 3-step warmup ramps up cleanly then decays; peak <= 1.25 * Phase-A end (never ~3x!)
    assert post_lrs[0] < post_lrs[1] < post_lrs[2]
    assert max(post_lrs) <= lr_before * 1.30
    assert post_lrs[-1] <= post_lrs[2]


def test_dual_m_expanded_constraints_update_on_violation() -> None:
    g, stems = _make_toy_graph()
    seen_dm: list[dict[str, float]] = []

    def _violating_judge(
        y_mix: torch.Tensor, step: int = 0, dual_mult: dict[str, float] | None = None, **_kw: Any
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if dual_mult is not None:
            seen_dm.append(dict(dual_mult))
        loss = (y_mix**2).mean()
        return loss, {
            "min_sub": torch.tensor(0.69),  # violates >= 0.85 (+0.03 margin -> 0.88)
            "max_clip_burst": torch.tensor(0.35),  # violates <= 0.02
            "max_phase_vdip": torch.tensor(0.42),  # violates <= 0.05
            "max_tp": torch.tensor(-1.5),
            "lufs": torch.tensor(-11.5),
        }

    res = optimize_mix_graph(
        g,
        stems,
        judge=_violating_judge,
        steps_a=4,
        steps_b=1,
        steps_c=4,
        lr=0.02,
        alm_mode=True,
        use_config_mtl=False,
        use_asam_polish=False,
        use_lbfgs_polish=False,
        use_physical_ema=False,
        full_batch_polish=False,
    )
    dm = res.diagnostics["dual_mult"]
    for key in ("sub_mono", "clip_burst", "phase_vdip"):
        assert key in dm
        assert dm[key] > 1.0, f"Expected dual_m[{key}] > 1.0 after violation, got {dm[key]}"
    assert any("sub_mono" in d and "clip_burst" in d and "phase_vdip" in d for d in seen_dm)


def test_cvar_p95_pooling_boosts_localized_50ms_burst_gradient() -> None:
    torch.manual_seed(7)
    n_sec = 4.0
    n = int(n_sec * SR)
    t = torch.arange(n, dtype=torch.float32) / float(SR)
    # Clean stereo base (~4 s)
    base = 0.14 * torch.sin(2.0 * math.pi * 110.0 * t) + 0.10 * torch.sin(2.0 * math.pi * 440.0 * t)
    burst_len = int(0.05 * SR)  # 50 ms localized burst
    s0 = n // 2

    # 1) DiffClipDistortionLoss: single 50 ms asymmetric hard-clipped burst
    sig_clip = torch.stack([base.clone(), base.clone()], dim=0)
    sig_clip[0, s0 : s0 + burst_len] = 0.85
    sig_clip[1, s0 : s0 + burst_len] = -0.15

    x_cvar = sig_clip.clone().requires_grad_(True)
    x_mean = sig_clip.clone().requires_grad_(True)
    loss_cvar_fn = DiffClipDistortionLoss(
        sr=SR, cfg=ClipDistortionConfig(pooling_mode="cvar_p95", frame_ms=50.0)
    )
    loss_mean_fn = DiffClipDistortionLoss(
        sr=SR, cfg=ClipDistortionConfig(pooling_mode="mean", frame_ms=50.0)
    )
    lc, _ = loss_cvar_fn(x_cvar)
    lm, _ = loss_mean_fn(x_mean)
    lc.backward()
    lm.backward()
    assert x_cvar.grad is not None and x_mean.grad is not None
    g_cvar = float(x_cvar.grad.abs().max().item())
    g_mean = float(x_mean.grad.abs().max().item())
    assert float(lc.item()) > 3.0 * float(lm.item())
    assert g_cvar > 3.0 * g_mean

    # 2) DiffInt6Guard: single 50 ms asymmetric HF crackle burst over broadband music bed
    hf_bed = 0.04 * torch.randn(n)
    sig_i6 = torch.stack([base + hf_bed, base + hf_bed], dim=0)
    sig_i6[1, s0 : s0 + burst_len : 4] += 0.95
    y_cvar = sig_i6.clone().requires_grad_(True)
    y_mean = sig_i6.clone().requires_grad_(True)
    g_cvar_fn = DiffInt6Guard(sr=SR, cfg=Int6GuardConfig(pooling_mode="cvar_p95"))
    g_mean_fn = DiffInt6Guard(sr=SR, cfg=Int6GuardConfig(pooling_mode="mean"))
    tc, parts_c = g_cvar_fn(y_cvar)
    tm, parts_m = g_mean_fn(y_mean)
    tc.backward()
    tm.backward()
    assert float(parts_c["crackle_asym"].item()) > 3.0 * float(parts_m["crackle_asym"].item())
    assert y_cvar.grad is not None and y_mean.grad is not None
    assert float(y_cvar.grad.norm().item()) > 3.0 * float(y_mean.grad.norm().item())


def test_gradient_share_floor_lifts_active_term_and_safe_on_zero() -> None:
    ref_norm = 100.0
    # Active critique term at 1.0% share -> boosted to 4.0% (4.0x <= 8.0x cap)
    g_small = torch.tensor([0.6, 0.8], dtype=torch.float32)  # norm = 1.0 (1%)
    g_out, boost = apply_gradient_share_floor(g_small, ref_norm, min_share=0.04, max_boost=8.0)
    assert g_out is not None
    assert boost == pytest.approx(4.0, abs=1e-5)
    assert float(torch.linalg.norm(g_out).item()) == pytest.approx(4.0, abs=1e-5)

    # Tiny non-zero noise term at 0.01% share -> boost capped safely at 8.0x
    g_tiny = torch.tensor([0.01, 0.0], dtype=torch.float32)
    g_cap, boost_cap = apply_gradient_share_floor(g_tiny, ref_norm, min_share=0.04, max_boost=8.0)
    assert g_cap is not None
    assert boost_cap == pytest.approx(8.0, abs=1e-5)
    assert float(torch.linalg.norm(g_cap).item()) == pytest.approx(0.08, abs=1e-6)

    # Strictly zero gradient or None -> unchanged (boost = 1.0, no NaN/Inf)
    g_zero = torch.zeros(4, dtype=torch.float32)
    g_z_out, b_z = apply_gradient_share_floor(g_zero, ref_norm, min_share=0.04, max_boost=8.0)
    assert g_z_out is not None and b_z == 1.0 and float(torch.linalg.norm(g_z_out).item()) == 0.0
    g_n_out, b_n = apply_gradient_share_floor(None, ref_norm, min_share=0.04, max_boost=8.0)
    assert g_n_out is None and b_n == 1.0

    # Already above floor -> untouched
    g_big = torch.tensor([6.0, 8.0], dtype=torch.float32)  # norm = 10.0 (10%)
    g_b_out, b_b = apply_gradient_share_floor(g_big, ref_norm, min_share=0.04, max_boost=8.0)
    assert g_b_out is not None and b_b == 1.0


def test_msv3_genre_routing_avoids_zero_ref_loudness_cliff() -> None:
    rng = np.random.default_rng(123)
    n = 4 * SR
    # Generate a guitar-band-heavy stereo spectrum scaled to -13.26 LUFS (near old -12.5 cliff)
    raw = rng.standard_normal((n, 2)).astype(np.float32)
    spec = np.fft.rfft(raw, axis=0)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    tilt = np.where((freqs >= 1200.0) & (freqs <= 4500.0), 3.0, 0.35)[:, None]
    sig = np.fft.irfft(spec * tilt, n=n, axis=0).astype(np.float32)
    from mix_alchemist.engine.mix_score_v3_dsp import measure_lufs_bs1770

    cur_lu = measure_lufs_bs1770(sig, SR)
    sig_1326 = sig * float(10.0 ** ((-13.26 - cur_lu) / 20.0))

    post = infer_genre_posterior(sig_1326, SR)
    assert abs(sum(post.values()) - 1.0) < 1e-6
    assert post["rock_metal"] > 0.25

    class _StubManifold:
        def __init__(self, n_active: int) -> None:
            self.n_active_tracks = n_active

    def _stub_loader(genre: str) -> Any:
        return _StubManifold(26) if genre == "rock_metal" else None

    chosen, diag = resolve_genre_with_manifold(
        sig_1326, SR, requested_genre="auto", manifold_loader=_stub_loader
    )
    assert chosen == "rock_metal"
    assert diag["manifold_refs"]["rock_metal"] == 26
    assert diag["manifold_refs"]["pop_vocal"] == 0


def test_stage3b_phase1_feasibility_restoration_ranking() -> None:
    ckw = {
        "target_lufs": -11.5,
        "ms_floor": -5.5,
        "ms_ceil": -2.5,
        "plr_min": 8.0,
        "sub_min": 0.85,
        "sub_808_heavy": False,
        "kp3_lim": 2.55,
        "lufs_offset": 0.0,
    }
    infeas_bad = {
        "name": "bad_high_obj",
        "feasible": False,
        "int6_audited": True,
        "int6_crit": 0,
        "sel_score": 84.5,
        "sub": 0.693,
        "tp": -1.25,
        "ms": -4.2,
        "max_ms": -3.8,
        "lufs": -11.5,
        "max_lufs": -10.8,
        "plr": 9.8,
        "kp3": 1.8,
    }
    infeas_closer = {
        "name": "closer_low_obj",
        "feasible": False,
        "int6_audited": True,
        "int6_crit": 0,
        "sel_score": 76.2,
        "sub": 0.84,
        "tp": -1.25,
        "ms": -4.2,
        "max_ms": -3.8,
        "lufs": -11.5,
        "max_lufs": -10.8,
        "plr": 9.8,
        "kp3": 1.8,
    }
    feas_ok = {
        "name": "feasible_clean",
        "feasible": True,
        "int6_audited": True,
        "int6_crit": 0,
        "sel_score": 72.0,
        "sub": 0.91,
        "tp": -1.25,
        "ms": -4.2,
        "max_ms": -3.8,
        "lufs": -11.5,
        "max_lufs": -10.8,
        "plr": 9.8,
        "kp3": 1.8,
    }
    s_bad, _ = compute_min_constraint_slack(infeas_bad, **ckw)
    s_close, _ = compute_min_constraint_slack(infeas_closer, **ckw)
    s_ok, _ = compute_min_constraint_slack(feas_ok, **ckw)
    assert s_bad < s_close < 0.0 < s_ok

    ranked = sorted(
        [infeas_bad, infeas_closer, feas_ok],
        key=lambda r: phase1_rank_key(r, ckw=ckw),
        reverse=True,
    )
    assert [r["name"] for r in ranked] == ["feasible_clean", "closer_low_obj", "bad_high_obj"]

    # Also verify SCBO batch proposal remains finite & valid when 0/N points are feasible
    class _DummyGP:
        def predict(self, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return np.zeros(len(Z)), np.ones(len(Z))

        def sample_posterior(
            self, Z: np.ndarray, n_samples: int, rng: np.random.Generator
        ) -> np.ndarray:
            return rng.standard_normal((n_samples, len(Z)))

    Z_obs = np.array([[0.0, 0.0], [0.5, -0.5], [-0.4, 0.4]], dtype=np.float64)
    C_obs = np.array([[0.30, 0.05], [0.05, 0.02], [0.20, 0.15]], dtype=np.float64)
    batch = propose_scbo_batch(Z_obs, _DummyGP(), C_obs, q=4, rng=np.random.default_rng(0))  # type: ignore[arg-type]
    assert batch.shape == (4, 2)
    assert np.all(np.isfinite(batch))
