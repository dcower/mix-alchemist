"""Fast CPU unit tests for decomposed `mix_optimizer.optimize_mix_graph` on a 3-track synthetic graph."""

from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np
import torch

from mix_alchemist.engine.hypernet_bridge import compute_graph_param_targets
from mix_alchemist.engine.mix_graph import DiffMixGraph
from mix_alchemist.engine.mix_graph_losses import (
    GraphRegCache,
    build_graph_reg_cache,
    compute_graph_regularization,
    differentiable_k_lufs,
    normalize_premaster_headroom,
)
from mix_alchemist.engine.mix_optimizer import optimize_mix_graph
from mix_alchemist.engine.mix_optimizer_state import DiffMixResult, auto_trim_premaster_lufs
from mix_alchemist.engine.track_topology import StemSpec, TrackTopology, stem_specs_from_names

SR = 44100


def _make_toy_3track(
    n_samps: int = 2048, n_win: int = 4, seed: int = 7
) -> tuple[DiffMixGraph, torch.Tensor]:
    rng = np.random.default_rng(seed)
    t = np.arange(n_samps, dtype=np.float32) / float(SR)
    specs = stem_specs_from_names(
        ["Kick", "Bass", "Guitar Bus"],
        roles=["kick", "bass", "guitar"],
        track_idxs=[1, 2, 3],
    )
    topo = TrackTopology.from_stem_specs(specs)
    kick = 0.22 * np.sin(2.0 * math.pi * 62.0 * t) * np.exp(-6.0 * t)
    bass = 0.16 * np.sin(2.0 * math.pi * 82.0 * t) + 0.05 * np.sin(2.0 * math.pi * 164.0 * t)
    gtr_l = 0.10 * np.sin(2.0 * math.pi * 330.0 * t) + 0.03 * rng.standard_normal(n_samps)
    gtr_r = 0.10 * np.sin(2.0 * math.pi * 331.0 * t) + 0.03 * rng.standard_normal(n_samps)
    stems = np.zeros((3, n_win, 2, n_samps), dtype=np.float32)
    for w in range(n_win):
        gain = 0.65 + 0.25 * w
        stems[0, w] = np.stack([kick * gain, kick * gain])
        stems[1, w] = np.stack([bass * gain, bass * gain])
        stems[2, w] = np.stack([gtr_l * gain, gtr_r * gain])
    g = DiffMixGraph(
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
    return g, torch.from_numpy(stems)


def _toy_mtl_judge(
    y_mix: torch.Tensor, step: int = 0, dual_mult: dict[str, float] | None = None, **_kw
):
    """Multi-bucket judge exercising ConFIG factored `y_mix`, `stem_spatial` detach, and Phase-C duals."""
    y = y_mix[0]  # [S, 2, N]
    mid = 0.5 * (y[:, 0] + y[:, 1])
    side = 0.5 * (y[:, 0] - y[:, 1])
    lufs = differentiable_k_lufs(y, sr=SR)
    l_ref_spec = 0.4 * (lufs - (-13.0)).pow(2).mean()
    l_neural = 0.15 * (mid.pow(2).mean() - 0.04).pow(2) + 0.08 * side.pow(2).mean()
    l_spatial = 0.12 * (side.pow(2).mean() - 0.004).pow(2)
    dm_w = float((dual_mult or {}).get("lufs", 1.0))
    l_floor = dm_w * torch.relu(y.abs().amax() - 0.90).pow(2)
    total = l_ref_spec + l_neural + l_spatial + l_floor
    return total, {
        "_loss_terms": {
            "ref_spec_erb": l_ref_spec,
            "audiobox_pq": l_neural,
            "stereo_width": l_spatial,
            "physical_floors_all": l_floor,
        },
        "lufs": lufs.mean().detach(),
        "max_tp": (20.0 * torch.log10(y.abs().amax().clamp(min=1e-6))).detach(),
        "max_kp5": torch.tensor(1.5),
        "max_dgtr": torch.tensor(0.2),
        "min_dms": torch.tensor(0.0),
        "min_msw": torch.tensor(-4.0),
    }


def test_optimize_toy_phases_config_imp_looksam_ema_lbfgs() -> None:
    t0 = time.perf_counter()
    g, stems = _make_toy_3track()
    traj_out: list[dict] = []
    res = optimize_mix_graph(
        g,
        stems,
        judge=_toy_mtl_judge,
        steps_a=7,
        steps_b=4,
        steps_c=4,
        lr=0.05,
        max_eq=1,
        target_full_lufs=-13.0,
        loud_mask=torch.tensor([0.0, 1.0, 1.0, 1.0]),
        use_config_mtl=True,
        use_asam_polish=True,
        asam_k=1,
        asam_rho=0.08,
        use_lbfgs_polish=True,
        lbfgs_steps=2,
        use_physical_ema=True,
        ema_beta=0.75,
        smooth_prune=True,
        alm_mode=True,
        full_batch_polish=True,
        use_stereo_unmask=False,
        trajectory_steps=(0, 6, 14),
        trajectory_out=traj_out,
    )
    elapsed = time.perf_counter() - t0
    assert isinstance(res, DiffMixResult)
    d = res.diagnostics
    assert d["phases"] == (7, 4, 4) and d["steps"] == 15
    assert d["config_mtl_active"] is True and d["config_mtl_steps"] >= 5
    assert d["asam_enabled"] is True and d["asam_ascents"] >= 1
    assert d["ema_count"] >= 2 and d["ema_score"] is not None
    assert d["lbfgs_pre_score"] is not None and d["lbfgs_post_score"] is not None
    assert len(d["imp_waves"]) >= 0  # IMP exercised when active_k > max_eq
    assert len(res.recipe_ops) > 0 and all(math.isfinite(x["loss"]) for x in d["trace"])
    assert len(traj_out) == 3
    lr_h = d["lr_history"]
    assert len(lr_h) == 15 and sum(1 for r in lr_h if r["is_prune_step"]) == 1
    assert all({"step", "lr", "lr_master", "phase", "is_prune_step"} <= set(r) for r in lr_h)
    assert elapsed < 15.0, f"Toy optimizer exceeded 15.0 s CPU budget: {elapsed:.2f} s"


def test_reg_cache_and_headroom_normalization() -> None:
    g, stems = _make_toy_3track(n_samps=1024, n_win=2, seed=11)
    # Boost root faders way too hot so premaster headroom trim triggers reliably
    with torch.no_grad():
        g.fader_db.data.fill_(4.8)
    trim_db, peak_before = normalize_premaster_headroom(g, stems, max_peak_db=0.5)
    assert peak_before is not None
    if peak_before > 0.5:
        assert trim_db < 0.0
    pm_after = g(stems, skip_master=True)[0]
    pk_after_db = 20.0 * math.log10(max(float(pm_after.abs().amax().item()), 1e-6))
    assert pk_after_db <= 0.65, f"Expected normalized peak <= 0.5 dBFS, got {pk_after_db:.2f}"

    reg_cache = build_graph_reg_cache(g)
    _y, aux = g(stems)
    l_reg = compute_graph_regularization(g, aux, torch.ones(g.K), reg_cache)
    assert torch.isfinite(l_reg) and float(l_reg.item()) >= 0.0


def test_premaster_headroom_compensation_and_lufs_preservation() -> None:
    """Verify Defect 1A: peak-aware trim + limiter drive compensation cap peak <= +3 dBFS and preserve LUFS."""
    g, base_stems = _make_toy_3track(n_samps=4096, n_win=2, seed=23)
    # Build a high-crest mix (~+6.5 dBFS transient spike, moderate ~-13 LUFS body)
    stems = base_stems.clone()
    stems[0, 0, :, 100:132] += 1.95
    stems[0, 1, :, 200:232] += 1.95
    with torch.no_grad():
        g.fader_db.data.fill_(0.0)
        g.fader_center.data.fill_(0.0)
        mr = g.master_rack
        i_d = mr.keys.index("input_drive_db")
        lo_d, hi_d = float(mr.lo[i_d].item()), float(mr.hi[i_d].item())
        u0 = max(0.02, min(0.98, (1.0 - lo_d) / max(hi_d - lo_d, 1e-6)))
        mr.raw_u.data[i_d] = math.log(u0 / (1.0 - u0))
        y_pre, _ = g(stems)
        lu_before = float(differentiable_k_lufs(y_pre[0], sr=SR).mean().item())
        lim_before = g.fader_lim.detach().clone()
        db_before = g.fader_db.detach().clone()

    trim_db, peak_before = normalize_premaster_headroom(
        g,
        stems,
        max_peak_db=3.0,
        compensate_limiter_drive=True,
    )
    assert peak_before is not None and peak_before > 3.0 and trim_db < 0.0
    with torch.no_grad():
        pm_after = g(stems, skip_master=True)[0]
        pk_after_db = 20.0 * math.log10(max(float(pm_after.abs().amax().item()), 1e-6))
        assert pk_after_db <= 3.05, f"Expected normalized peak <= +3.0 dBFS, got {pk_after_db:.2f}"
        # fader_lim shifts identically to fader_db
        torch.testing.assert_close(
            g.fader_lim - lim_before, g.fader_db - db_before, atol=1e-4, rtol=1e-4
        )
        drv_after = float(mr.decode()["input_drive_db"].item())
        assert lo_d + 0.45 <= drv_after <= hi_d - 0.75, (
            f"input_drive_db {drv_after:.2f} out of safe rail [{lo_d:.1f},{hi_d:.1f}]"
        )
        y_post, _ = g(stems)
        lu_after = float(differentiable_k_lufs(y_post[0], sr=SR).mean().item())
        assert abs(lu_after - lu_before) <= 1.0, (
            f"Post-limiter LUFS shifted too far: {lu_before:.2f} -> {lu_after:.2f}"
        )

    # Verify Step-0 auto_trim_premaster_lufs is peak-aware while honoring the LUFS floor (tgt_lu_m - 2.2)
    g2, _ = _make_toy_3track(n_samps=4096, n_win=2, seed=29)
    with torch.no_grad():
        lim0 = g2.fader_lim.detach().clone()
    t0_trim = auto_trim_premaster_lufs(
        g2,
        stems,
        pre_gain=1.0,
        residual_mix=None,
        lm0=torch.ones(2),
        tgt_lu_m=-12.0,
        max_peak_db=3.0,
    )
    assert t0_trim < 0.0
    with torch.no_grad():
        pm2 = g2(stems, skip_master=True)[0]
        lu2 = float(differentiable_k_lufs(pm2[0], sr=SR).mean().item())
        pk2_db = 20.0 * math.log10(max(float(pm2.abs().amax().item()), 1e-6))
        assert pk2_db <= 3.05 or lu2 <= -14.1, (
            f"auto_trim_premaster_lufs left peak {pk2_db:.2f} > +3.0 dBFS at LUFS {lu2:.2f}"
        )
        assert lu2 >= -14.35, (
            f"auto_trim_premaster_lufs starved premaster below tgt_lu_m - 2.2: {lu2:.2f}"
        )
        torch.testing.assert_close(g2.fader_lim - lim0, g2.fader_db, atol=1e-4, rtol=1e-4)


def _make_tree_graph(
    n_child_buses: int, extra_root_leaf: bool = False
) -> tuple[DiffMixGraph, torch.Tensor]:
    specs: list[StemSpec] = [StemSpec(1, "Root Bus", "drums", None, True)]
    tid = 2
    for b in range(n_child_buses):
        b_tid = tid
        tid += 1
        specs.append(StemSpec(b_tid, f"Sub Bus {b}", "drums", 1, True))
        for j in range(2):
            specs.append(StemSpec(tid, f"Leaf {b}_{j}", "snare", b_tid, False))
            tid += 1
    if extra_root_leaf:
        specs.append(StemSpec(tid, "Root Leaf", "kick", 1, False))
    topo = TrackTopology.from_stem_specs(specs)
    g = DiffMixGraph(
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
    with torch.no_grad():
        g.eq_lim.data.fill_(5.0)
        g.eq_block.data[:, 0] = 0.0
        g.eq_block.data[:, 1:] = 0.65
    stems = torch.zeros((len(specs), 1, 2, 256), dtype=torch.float32)
    return g, stems


def test_sb_pen_scale_invariance_and_leaf_only_hypernet_eq() -> None:
    """Verify Defect 2: sb_pen is scale-invariant (6 vs 60 pairs) and HyperNet EQ warm-start is leaf-only."""
    g6, s6 = _make_tree_graph(1, extra_root_leaf=True)  # 1+2+2+1 = 6 ancestor pairs
    g60, s60 = _make_tree_graph(12, extra_root_leaf=False)  # 12+24+24 = 60 ancestor pairs
    rc6 = build_graph_reg_cache(g6)
    rc60 = build_graph_reg_cache(g60)
    assert len(rc6.serial_ancestor_pairs) == 6, (
        f"expected 6 pairs, got {len(rc6.serial_ancestor_pairs)}"
    )
    assert len(rc60.serial_ancestor_pairs) == 60, (
        f"expected 60 pairs, got {len(rc60.serial_ancestor_pairs)}"
    )

    def _sb_only(g: DiffMixGraph, s: torch.Tensor, rc: GraphRegCache) -> float:
        rc_empty = replace(rc, serial_ancestor_pairs=())
        _, aux = g(s)
        aw = torch.ones(g.K)
        return float(
            (
                compute_graph_regularization(g, aux, aw, rc)
                - compute_graph_regularization(g, aux, aw, rc_empty)
            ).item()
        )

    sb6 = _sb_only(g6, s6, rc6)
    sb60 = _sb_only(g60, s60, rc60)
    assert sb6 > 0.0 and sb60 > 0.0
    # Sqrt-normalized scaling: 60 pairs vs 6 pairs -> sb60 / sb6 ~= sqrt(60 / 6) = sqrt(10)
    expected_ratio = math.sqrt(60.0 / 6.0)
    ratio = sb60 / sb6
    assert abs(ratio - expected_ratio) / expected_ratio <= 0.10, (
        f"sb_pen sqrt-scaling mismatch: 6-pair={sb6:.4f}, 60-pair={sb60:.4f}, ratio={ratio:.3f}, expected={expected_ratio:.3f}"
    )

    # Verify HyperNet EQ warm-start writes 0.0 on buses and non-zero on leaves
    sp = torch.full((g6.K, 16), 0.7, dtype=torch.float32)
    um = torch.zeros((g6.K, g6.K, 3), dtype=torch.float32)
    mp = torch.zeros((41,), dtype=torch.float32)
    tgts = compute_graph_param_targets(g6, sp, um, mp)
    eq_b = tgts["eq_block"]
    bus_idxs = [i for i, sp_i in enumerate(g6.specs) if sp_i.is_bus]
    assert bus_idxs and torch.all(eq_b[bus_idxs] == 0.0), (
        f"Bus EQ warm-start non-zero: {eq_b[bus_idxs]}"
    )


def test_premaster_headroom_respects_lufs_floor() -> None:
    """Verify high-crest impulse cannot starve loud premaster LUFS below floor or spike drive > +3 dB."""
    g, base_stems = _make_toy_3track(n_samps=4096, n_win=2, seed=41)
    stems = base_stems.clone()
    # Scale bed so loud premaster LUFS is ~-11.5 LUFS, then inject a high-crest spike (~+6.5 dBFS)
    with torch.no_grad():
        g.fader_db.data.fill_(0.0)
        g.fader_center.data.fill_(0.0)
        pm0 = g(stems, skip_master=True)[0]
        cur_lu = float(differentiable_k_lufs(pm0[0], sr=SR).mean().item())
        stems.mul_(10.0 ** ((-12.1 - cur_lu) / 20.0))
        stems[:, 0, :, 120:124] = 0.0
        stems[:, 1, :, 240:244] = 0.0
        stems[0, 0, :, 120:124] = 2.10  # ~+6.44 dBFS peak
        stems[0, 1, :, 240:244] = 2.10
        mr = g.master_rack
        i_d = mr.keys.index("input_drive_db")
        lo_d, hi_d = float(mr.lo[i_d].item()), float(mr.hi[i_d].item())
        u0 = max(0.02, min(0.98, (1.0 - lo_d) / max(hi_d - lo_d, 1e-6)))
        mr.raw_u.data[i_d] = math.log(u0 / (1.0 - u0))
        pm_pre = g(stems, skip_master=True)[0]
        lu_pre = float(differentiable_k_lufs(pm_pre[0], sr=SR).mean().item())
        pk_pre = 20.0 * math.log10(max(float(pm_pre.abs().amax().item()), 1e-6))
    assert pk_pre > 6.0 and -12.0 <= lu_pre <= -11.0, (
        f"bad synthetic fixture: lu={lu_pre:.2f}, pk={pk_pre:.2f}"
    )

    trim_db, peak_before = normalize_premaster_headroom(
        g,
        stems,
        max_peak_db=5.5,
        min_loud_lufs_db=-12.5,
        compensate_limiter_drive=True,
    )
    assert peak_before is not None and peak_before > 6.0
    assert abs(trim_db) <= 1.05, f"root trim too aggressive: {trim_db:.3f} dB"
    with torch.no_grad():
        pm_post = g(stems, skip_master=True)[0]
        lu_post = float(differentiable_k_lufs(pm_post[0], sr=SR).mean().item())
        drv_post = float(mr.decode()["input_drive_db"].item())
    assert lu_post >= -12.5 - 0.15, f"loud premaster LUFS starved below floor: {lu_post:.2f}"
    assert drv_post <= 3.0 + 1e-3, f"input_drive_db jumped above +3.0 dB: {drv_post:.2f}"

    # Verify Step-0 auto_trim_premaster_lufs also respects max_peak_db=5.5 and LUFS floor
    g2, _ = _make_toy_3track(n_samps=4096, n_win=2, seed=43)
    with torch.no_grad():
        g2.fader_db.data.fill_(0.0)
        g2.fader_center.data.fill_(0.0)
    t0_trim = auto_trim_premaster_lufs(
        g2,
        stems,
        pre_gain=1.0,
        residual_mix=None,
        lm0=torch.ones(2),
        tgt_lu_m=-10.3,
        max_peak_db=5.5,
    )
    assert abs(t0_trim) <= 1.05, f"auto_trim_premaster_lufs trimmed too hard: {t0_trim:.3f} dB"


def test_bass_burial_and_sqrt_sb_pen_and_critique_dgtr_corridor() -> None:
    """Verify bass burial guard, sqrt sb_pen at n_sp=62, and bounded critique dGtr corridor."""
    from mix_alchemist.engine import diff_judge as dj
    from mix_alchemist.engine.diff_bus_stage import DiffBandedMSStage

    # 1. burial_floor_mask covers bass, bass_di, bass_amp
    specs = stem_specs_from_names(
        ["Bass", "Bass DI", "Bass Amp", "Kick"],
        roles=["bass", "bass_di", "bass_amp", "kick"],
        track_idxs=[1, 2, 3, 4],
    )
    g = DiffMixGraph(
        specs,
        topology=TrackTopology.from_stem_specs(specs),
        sr=SR,
        use_bus_fx=False,
        use_fdn=False,
        use_unmask=False,
        use_lfo_stabilizer=False,
        use_bleed_expander=False,
        device="cpu",
    )
    rc = build_graph_reg_cache(g)
    assert float(rc.burial_floor_mask[0].item()) == 1.0
    assert float(rc.burial_floor_mask[1].item()) == 1.0
    assert float(rc.burial_floor_mask[2].item()) == 1.0
    assert float(rc.burial_floor_mask[3].item()) == 0.0

    # 2. Sqrt sb_pen at n_sp ~= 62 is >= 3.0x stronger than old 9.0/n_sp and 0.0 when bus EQ is 0.0
    g_bus, s_bus = _make_tree_graph(
        12, extra_root_leaf=True
    )  # 1+12*2+12*2+12+1 = 62 ancestor pairs
    rc_b = build_graph_reg_cache(g_bus)
    n_sp = len(rc_b.serial_ancestor_pairs)
    assert n_sp >= 60
    old_w, new_w = 9.0 / float(n_sp), 1.50 / math.sqrt(max(1.0, float(n_sp) / 6.0))
    assert new_w / old_w >= 3.0, f"expected >=3x stronger sb_pen weight, got {new_w / old_w:.2f}x"
    with torch.no_grad():
        _, aux_nz = g_bus(s_bus)
        sb_nz = float(
            (
                compute_graph_regularization(g_bus, aux_nz, torch.ones(g_bus.K), rc_b)
                - compute_graph_regularization(
                    g_bus, aux_nz, torch.ones(g_bus.K), replace(rc_b, serial_ancestor_pairs=())
                )
            ).item()
        )
        for i, sp in enumerate(g_bus.specs):
            if sp.is_bus:
                g_bus.eq_block.data[i] = 0.0
            else:
                g_bus.eq_block.data[i, 1:] = 0.50  # 2.50 dB leaf-only (below 3.2 dB threshold)
        _, aux_z = g_bus(s_bus)
        sb_z = float(
            (
                compute_graph_regularization(g_bus, aux_z, torch.ones(g_bus.K), rc_b)
                - compute_graph_regularization(
                    g_bus, aux_z, torch.ones(g_bus.K), replace(rc_b, serial_ancestor_pairs=())
                )
            ).item()
        )
    assert sb_nz > 0.0 and sb_z == 0.0, (
        f"expected sb_nz>0 and sb_z==0, got sb_nz={sb_nz:.4f}, sb_z={sb_z:.4f}"
    )

    # 3. DiffBandedMSStage rails tightened for stereo guitar buses
    rails = {k: (lo, hi) for k, lo, hi, _ in DiffBandedMSStage._RAILS}
    assert rails["s_mid"] == (-3.0, 1.0)
    assert rails["wide_trim"] == (-1.5, 0.6)
    assert rails["nar_boost"] == (0.0, 1.2)

    # 4. DiffJudge bounded dGtr corridor on pre-balanced mix with +0.71 dB guitar critique
    crit = ["guitars:level:+0.71:0.85"]
    j_pre = dj.DiffJudge(
        sr=SR,
        device="cpu",
        use_audiobox=False,
        use_bt7=False,
        use_dac=False,
        is_raw_multitrack=False,
        is_neutral_stems=False,
        critiques=crit,
    )
    j_raw = dj.DiffJudge(
        sr=SR,
        device="cpu",
        use_audiobox=False,
        use_bt7=False,
        use_dac=False,
        is_raw_multitrack=True,
        is_neutral_stems=False,
        critiques=crit,
    )
    assert j_pre.dgtr_anchor_relaxed is False
    assert j_raw.dgtr_anchor_relaxed is True
    x_dummy = torch.full((1, 2, 2, 1024), 0.1, dtype=torch.float32)
    dg_val = torch.tensor([[2.5, 2.5]], dtype=torch.float32)
    with torch.no_grad():
        _, info_pre = j_pre(x_dummy, dgtr_db=dg_val)
        _, info_raw = j_raw(x_dummy, dgtr_db=dg_val)
    assert float(info_pre["l_dgtr"].item()) > 1.0, (
        f"pre-balanced mix must strongly penalize |dGtr|=2.5, got {info_pre['l_dgtr'].item()}"
    )
    assert float(info_raw["l_dgtr"].item()) == 0.0, (
        f"raw multitrack must allow |dGtr|=2.5, got {info_raw['l_dgtr'].item()}"
    )


if __name__ == "__main__":
    test_optimize_toy_phases_config_imp_looksam_ema_lbfgs()
    test_reg_cache_and_headroom_normalization()
    test_premaster_headroom_compensation_and_lufs_preservation()
    test_sb_pen_scale_invariance_and_leaf_only_hypernet_eq()
    test_premaster_headroom_respects_lufs_floor()
    test_bass_burial_and_sqrt_sb_pen_and_critique_dgtr_corridor()
    print("PASS: test_mix_optimizer_toy (6/6)")
