"""Unit tests for `mix_alchemist.engine.mix_graph_losses`."""

from __future__ import annotations

import math

import torch

from mix_alchemist.engine.mix_graph import DiffMixGraph
from mix_alchemist.engine.mix_graph_losses import (
    PAN_DB_LIMIT,
    apply_group_lasso_prox,
    build_graph_reg_cache,
    calibrate_crop_lufs_targets,
    compute_calibrated_lufs_loss,
    compute_graph_regularization,
    differentiable_k_lufs,
    normalize_premaster_headroom,
)
from mix_alchemist.engine.track_topology import TrackTopology, stem_specs_from_names

SR = 44100


def _sine_stereo(
    freq_hz: float,
    amp: float = 0.2,
    n: int = 2048,
    pan_l: float = 1.0,
    pan_r: float = 1.0,
) -> torch.Tensor:
    t = torch.arange(n, dtype=torch.float32) / float(SR)
    s = amp * torch.sin(2.0 * math.pi * freq_hz * t)
    return torch.stack([s * pan_l, s * pan_r], dim=0)


def _make_mini_graph() -> DiffMixGraph:
    specs = stem_specs_from_names(
        ["Drums Bus", "Kick", "Bass"],
        roles=["drums", "kick", "bass"],
        track_idxs=[1, 2, 3],
        parent_map={1: None, 2: 1, 3: None},
    )
    topo = TrackTopology.from_stem_specs(specs)
    return DiffMixGraph(
        specs,
        topology=topo,
        sr=SR,
        use_bus_fx=False,
        use_fdn=False,
        use_unmask=False,
        use_lfo_stabilizer=False,
        use_bleed_expander=False,
        device="cpu",
    )


def test_calibrate_crop_lufs_targets_and_loss() -> None:
    crop_0 = [-14.0, -10.0, -25.0]
    sec_0 = [-12.0, -10.5, -18.0]
    tgt = calibrate_crop_lufs_targets(crop_0, sec_0, target_full_lufs=-11.5, min_crop_lufs=-12.0)
    assert tgt.shape == (3,)
    # -11.5 + (-2.0) = -13.5 -> clamped to -12.0
    assert math.isclose(float(tgt[0].item()), -12.0, abs_tol=1e-5)
    # -11.5 + (+0.5) = -11.0 -> strictly interior
    assert math.isclose(float(tgt[1].item()), -11.0, abs_tol=1e-5)
    assert math.isclose(float(tgt[2].item()), -12.0, abs_tol=1e-5)

    # Identical -> zero loss
    assert float(compute_calibrated_lufs_loss(tgt, tgt).item()) == 0.0

    # Active mask ignores masked-out crop and handles all-zero mask without NaN
    pred = tgt + torch.tensor([0.0, 0.0, 8.0])
    mask = torch.tensor([1.0, 1.0, 0.0])
    assert float(compute_calibrated_lufs_loss(pred, tgt, active_mask=mask).item()) == 0.0
    z_loss = compute_calibrated_lufs_loss(pred, tgt, active_mask=torch.zeros(3))
    assert math.isfinite(float(z_loss.item())) and float(z_loss.item()) == 0.0


def test_k_lufs_identical_louder_tilted_panned_batch() -> None:
    # Identical signals -> exact zero loss
    ref = _sine_stereo(440.0, amp=0.2).unsqueeze(0)
    ref_lufs = differentiable_k_lufs(ref, sr=SR)
    same_loss = compute_calibrated_lufs_loss(ref_lufs, ref_lufs)
    assert float(same_loss.item()) < 1e-8

    # Louder signal (+6 dB amplitude = ~2x) -> positive loss & +6 LU shift
    louder = (ref * 2.0).clone().requires_grad_(True)
    louder_lufs = differentiable_k_lufs(louder, sr=SR)
    delta_db = float((louder_lufs - ref_lufs).item())
    assert 5.7 < delta_db < 6.3
    louder_loss = compute_calibrated_lufs_loss(louder_lufs, ref_lufs)
    assert float(louder_loss.item()) > 10.0
    louder_loss.backward()
    assert louder.grad is not None and torch.isfinite(louder.grad).all()
    assert float(louder.grad.abs().sum().item()) > 0.0

    # Spectrally tilted signal (2.5 kHz boosted vs 45 Hz sub at equal amplitude) -> K-weighting boost
    sub = _sine_stereo(45.0, amp=0.2)
    hi = _sine_stereo(2500.0, amp=0.2)
    pair = torch.stack([sub, hi], dim=0).requires_grad_(True)  # B=2
    pair_lufs = differentiable_k_lufs(pair, sr=SR)
    assert pair_lufs.shape == (2,)
    assert torch.isfinite(pair_lufs).all()
    assert float(pair_lufs[1].item()) > float(pair_lufs[0].item()) + 2.0
    tilt_loss = compute_calibrated_lufs_loss(pair_lufs[1:], pair_lufs[:1].detach())
    assert float(tilt_loss.item()) > 1.0
    tilt_loss.backward()
    assert pair.grad is not None and torch.isfinite(pair.grad).all()

    # Hard-panned signal with same total RMS power vs centered signal -> finite positive LUFS
    amp_center = 0.2 / math.sqrt(2.0)
    center = _sine_stereo(1000.0, amp=amp_center, pan_l=1.0, pan_r=1.0)
    panned = _sine_stereo(1000.0, amp=0.2, pan_l=1.0, pan_r=0.0)
    pan_batch = torch.stack([center, panned], dim=0).requires_grad_(True)
    pan_lufs = differentiable_k_lufs(pan_batch, sr=SR)
    assert pan_lufs.shape == (2,) and torch.isfinite(pan_lufs).all()
    pan_diff = abs(float(pan_lufs[0].item()) - float(pan_lufs[1].item()))
    assert pan_diff < 0.5  # Power-preserving stereo sum
    pan_lufs.sum().backward()
    assert pan_batch.grad is not None and torch.isfinite(pan_batch.grad).all()

    # Hard-panned boosted L channel -> positive loss vs ref
    pan_hot = _sine_stereo(440.0, amp=0.2, pan_l=1.8, pan_r=0.2).unsqueeze(0)
    assert (
        float(compute_calibrated_lufs_loss(differentiable_k_lufs(pan_hot, sr=SR), ref_lufs)) > 0.5
    )


def test_k_lufs_zero_input_nan_safety() -> None:
    zeros = torch.zeros(2, 2, 2048, dtype=torch.float32, requires_grad=True)
    out = differentiable_k_lufs(zeros, sr=SR)
    assert out.shape == (2,)
    assert torch.isfinite(out).all()
    loss = out.mean()
    loss.backward()
    assert zeros.grad is not None
    assert torch.isfinite(zeros.grad).all()


def test_graph_reg_and_group_lasso_prox() -> None:
    g = _make_mini_graph()
    cache = build_graph_reg_cache(g)
    # Kick (idx 1) has parent Drums Bus (idx 0)
    assert (0, 1) in cache.direct_parent_pairs
    assert float(cache.path_mat[1, 0].item()) == 1.0
    assert float(cache.has_parent_mask[1].item()) == 1.0

    aux = {
        "p": {
            "hpf_g": torch.zeros(g.K),
            "lpf_g": torch.zeros(g.K),
            "f_lpf": torch.full((g.K,), 18000.0),
        },
        "master_params": {},
    }
    act_w = torch.ones(g.K)
    reg0 = compute_graph_regularization(g, aux, act_w, cache)
    assert math.isclose(float(reg0.item()), 0.0, abs_tol=1e-6)

    # Perturb EQ + fader + pan (including parent+child stacking) -> positive reg + finite grad
    with torch.no_grad():
        g.eq_block.fill_(0.5)
        g.fader_db.data[0] = 2.0
        g.fader_db.data[1] = 2.5
        g.pan_db.data[0] = 1.5
    reg1 = compute_graph_regularization(g, aux, act_w, cache)
    assert float(reg1.item()) > 1.0
    reg1.backward()
    for prm in (g.eq_block, g.fader_db, g.pan_db):
        assert prm.grad is not None and torch.isfinite(prm.grad).all()

    # Proximal group-lasso shrinks parameters and respects bounds
    with torch.no_grad():
        g.pan_db.data[0] = PAN_DB_LIMIT * 2.0
        g.delay_ms.data[0] = 1.0
    before_eq_norm = float(torch.linalg.norm(g.eq_block.data).item())
    stats = apply_group_lasso_prox(g, lr=0.1, lam_eq=0.5, lam_fader=0.5, lam_pan=0.5)
    after_eq_norm = float(torch.linalg.norm(g.eq_block.data).item())
    assert after_eq_norm < before_eq_norm
    assert torch.all(g.pan_db.data.abs() <= PAN_DB_LIMIT + 1e-6)
    assert {"active_eq_blocks", "pruned_eq_blocks", "pruned_pct"} <= set(stats.keys())


def test_normalize_premaster_headroom_quiet_and_hot() -> None:
    torch.manual_seed(11)
    g = _make_mini_graph()
    n_samps = 1024
    base_stem = _sine_stereo(220.0, amp=0.05, n=n_samps)
    quiet = base_stem.unsqueeze(0).unsqueeze(0).repeat(g.K, 2, 1, 1)
    trim_q, pk_q = normalize_premaster_headroom(g, quiet, max_peak_db=5.5)
    assert trim_q == 0.0
    assert pk_q is not None and pk_q < 5.5

    hot = quiet * 20.0  # Well above +5.5 dBFS
    trim_h, pk_h = normalize_premaster_headroom(g, hot, max_peak_db=3.0)
    assert trim_h < -0.5
    assert pk_h is not None and pk_h > 3.0
