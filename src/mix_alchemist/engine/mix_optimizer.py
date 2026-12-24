"""Decoupled 3-phase optimizer loop for DiffMixGraph (ConFIG MTL, IMP, S2R, LookSAM-ASAM, EMA, L-BFGS-B)."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mix_alchemist.engine.diff_bus_stage import CleanMasterRackV2
from mix_alchemist.engine.diff_recipe_compiler import compile_to_recipe_ops
from mix_alchemist.engine.diff_unmask import DiffStereoUnmaskLoss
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
from mix_alchemist.engine.mix_optimizer_state import (
    DiffMixResult,
    aggregate_j_info,
    apply_physical_ema,
    auto_trim_premaster_lufs,
    build_optimizer_param_groups,
    build_stratified_full_chunks,
    collect_bounded_raw_u_modules,
    compute_stem_energy_weights,
    probe_gradient_telemetry,
    score_from_judge_metrics,
    split_curriculum_master_group,
    update_physical_ema,
    zero_pruned_adam_state,
)
from mix_alchemist.engine.opt_solvers import (
    DEFAULT_BUCKET_PRIORITY,
    CautiousLBFGSB,
    CurriculumStageSchedule,
    LookSAMState,
    apply_asam_perturbation,
    apply_gradient_share_floor,
    classify_loss_term_bucket,
    compute_asam_perturbation,
    config_combine_buckets,
    detach_mono_pq_pan_grad,
    restore_asam_perturbation,
)
from mix_alchemist.engine.track_topology import default_max_eq_for_nodes


def _slice_batch(v: Any, idx: Sequence[int], total_s: int) -> Any:
    if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == total_s:
        return v[idx]
    return [v[i] for i in idx] if (isinstance(v, (list, tuple)) and len(v) == total_s) else v


def _apply_phase_grad_masks(graph: Any, masks: Mapping[str, torch.Tensor]) -> None:
    if graph.eq_block.grad is not None:
        graph.eq_block.grad.mul_(masks["eq"])
        graph.eq_block.grad[:, 0].zero_()
    if graph.lpf_gate.grad is not None:
        graph.lpf_gate.grad.zero_()
    for nm, prm in (
        ("fader", graph.fader_db),
        ("pan", graph.pan_db),
        ("delay", graph.delay_ms),
        ("room", graph.room_send),
    ):
        if prm.grad is not None:
            prm.grad.mul_(masks[nm])


def post_prune_lr_lambda(s: int, t_pol: int, warmup_steps: int = 3) -> float:
    """Smooth 3-step linear warmup (`0.48 -> 0.76 -> 1.00`) followed by cosine decay to `0.18`."""
    s_i = max(0, int(s))
    t_i = max(1, int(t_pol))
    w_i = max(0, int(warmup_steps))
    if w_i > 0 and s_i < w_i:
        ramp = (
            (0.48, 0.76, 1.00)
            if w_i == 3
            else tuple(0.48 + (0.52 * (j + 1) / float(w_i)) for j in range(w_i))
        )
        return float(ramp[s_i])
    if t_i <= w_i:
        return 1.0
    progress = min(s_i - w_i, t_i - w_i) / float(max(1, t_i - w_i))
    return 0.18 + 0.82 * 0.5 * (1.0 + math.cos(math.pi * progress))


def _flat_cat(
    gl: Sequence[torch.Tensor | None], shapes: Sequence[torch.Size], dev: torch.device
) -> torch.Tensor:
    return torch.cat(
        [
            (
                g.reshape(-1).to(dev, torch.float32)
                if g is not None
                else torch.zeros(int(sh.numel()), device=dev, dtype=torch.float32)
            )
            for g, sh in zip(gl, shapes, strict=False)
        ],
        dim=0,
    )


def _backward_config_chunk(
    b_out: dict[str, Any],
    p_trainable: list[nn.Parameter],
    idx_pan: int,
    w_c: float,
    dev: torch.device,
) -> tuple[dict[str, Any], int]:
    """Run ConFIG multi-task backward (factored `y_mix_j` fast-path or direct per-param path)."""
    b_dict, fl_reg_t = b_out["buckets"], b_out["floor_reg"]
    p_shapes, b_names = (
        [p.shape for p in p_trainable],
        sorted(b_dict, key=lambda k: (1 if k == "neural" else 0, k)),
    )
    has_fl, pan_det = bool(torch.is_tensor(fl_reg_t) and fl_reg_t.requires_grad), 0
    if "y_mix_j" in b_out and "y_mix" in b_out:
        y_mix_t, y_mix_j_t = b_out["y_mix"], b_out["y_mix_j"]
        g_y_fl, gs_fl_dir = None, [None] * len(p_trainable)
        if has_fl:
            fl_all = torch.autograd.grad(
                fl_reg_t, [y_mix_j_t, *p_trainable], retain_graph=True, allow_unused=True
            )
            g_y_fl, gs_fl_dir = (
                (fl_all[0].detach() if fl_all[0] is not None else None),
                [g.detach() if g is not None else None for g in fl_all[1:]],
            )
        share_terms = b_out.get("floor_share_terms") or {}
        active_share = [
            (k, m, t)
            for k, m in (("critique_all", 0.04), ("guard_clip", 0.025))
            if torch.is_tensor(t := share_terms.get(k)) and t.requires_grad
        ]
        g_y_b, g_p_dir = {}, {}
        for bi, bn in enumerate(b_names):
            if bn in ("neural", "ref_spec"):
                if (
                    gb := torch.autograd.grad(
                        b_dict[bn],
                        y_mix_j_t,
                        retain_graph=(bi < len(b_names) - 1 or bool(active_share)),
                        allow_unused=True,
                    )[0]
                ) is not None:
                    g_y_b[bn] = gb.detach()
            else:
                gb_all = torch.autograd.grad(
                    b_dict[bn], [y_mix_j_t, *p_trainable], retain_graph=True, allow_unused=True
                )
                if gb_all[0] is not None:
                    g_y_b[bn] = gb_all[0].detach()
                if any(g is not None for g in gb_all[1:]):
                    g_p_dir[bn] = [g.detach() if g is not None else None for g in gb_all[1:]]
        if "neural" in g_y_b and "stem_spatial" in g_y_b:
            gn, gs_sp = g_y_b["neural"], g_y_b["stem_spatial"]
            gn_m, gn_s, gs_s = (
                0.5 * (gn[..., 0, :] + gn[..., 1, :]),
                0.5 * (gn[..., 0, :] - gn[..., 1, :]),
                0.5 * (gs_sp[..., 0, :] - gs_sp[..., 1, :]),
            )
            gn_det, det_i = detach_mono_pq_pan_grad(gn_s, gs_s)
            if det_i.get("applied") and gn_det is not None:
                g_y_b["neural"] = torch.stack([gn_m + gn_det, gn_m - gn_det], dim=-2)
                pan_det = 1
        cfg_i: dict[str, Any] = {}
        if len(g_y_b) >= 2:
            comb_y, cfg_i = config_combine_buckets(
                {bn: g.reshape(-1).to(dev, torch.float32) for bn, g in g_y_b.items()},
                DEFAULT_BUCKET_PRIORITY,
                return_info=True,
            )
            g_y_tot: torch.Tensor | None = comb_y.reshape(y_mix_t.shape).to(
                y_mix_t.device, y_mix_t.dtype
            )
        else:
            g_y_tot = (
                next(iter(g_y_b.values())).to(y_mix_t.device, y_mix_t.dtype) if g_y_b else None
            )
        # Bounded gradient-share floors for active critique & guard/clip terms (max_boost <= 8.0x)
        boost_log: dict[str, float] = {}
        extra_p_dir: list[torch.Tensor | None] = [None] * len(p_trainable)
        if active_share and g_y_tot is not None:
            ref_y_norm = float(torch.linalg.norm(g_y_tot.detach().float()).item())
            for si, (st_key, min_sh, st_t) in enumerate(active_share):
                gs_st = torch.autograd.grad(
                    st_t,
                    [y_mix_j_t, *p_trainable],
                    retain_graph=(si < len(active_share) - 1),
                    allow_unused=True,
                )
                g_st_y = gs_st[0]
                if g_st_y is not None:
                    g_st_b, bst = apply_gradient_share_floor(
                        g_st_y.detach().float(), ref_y_norm, min_share=min_sh, max_boost=8.0
                    )
                    if bst > 1.0 and g_st_b is not None:
                        g_y_tot = g_y_tot + ((bst - 1.0) * g_st_y.detach()).to(
                            y_mix_t.device, y_mix_t.dtype
                        )
                        boost_log[st_key] = round(bst, 3)
                if any(g is not None for g in gs_st[1:]):
                    dir_ref = sum(
                        float(g.detach().float().pow(2).sum().item())
                        for gl in g_p_dir.values()
                        for g in gl
                        if g is not None
                    )
                    dir_ref_norm = math.sqrt(max(dir_ref, 0.0))
                    if dir_ref_norm > 1e-12:
                        st_flat = _flat_cat(gs_st[1:], p_shapes, dev)
                        _, bst_d = apply_gradient_share_floor(
                            st_flat, dir_ref_norm, min_share=min_sh, max_boost=8.0
                        )
                        if bst_d > 1.0:
                            for idx_p, g_p in enumerate(gs_st[1:]):
                                if g_p is not None:
                                    add_p = (bst_d - 1.0) * g_p.detach()
                                    extra_p_dir[idx_p] = (
                                        (extra_p_dir[idx_p] + add_p)
                                        if extra_p_dir[idx_p] is not None
                                        else add_p
                                    )
                            boost_log[f"{st_key}_dir"] = round(bst_d, 3)
            if boost_log:
                cfg_i["grad_share_boosts"] = boost_log
        if g_y_fl is not None:
            g_y_tot = (
                (g_y_tot + g_y_fl.to(y_mix_t.device, y_mix_t.dtype))
                if g_y_tot is not None
                else g_y_fl.to(y_mix_t.device, y_mix_t.dtype)
            )
        gs_y_p = (
            torch.autograd.grad(
                y_mix_t, p_trainable, grad_outputs=g_y_tot, retain_graph=False, allow_unused=True
            )
            if g_y_tot is not None
            else [None] * len(p_trainable)
        )
        dir_flat = (
            config_combine_buckets(
                {bn: _flat_cat(gl, p_shapes, dev) for bn, gl in g_p_dir.items()},
                DEFAULT_BUCKET_PRIORITY,
                return_info=True,
            )[0]
            if len(g_p_dir) >= 2
            else (_flat_cat(next(iter(g_p_dir.values())), p_shapes, dev) if g_p_dir else None)
        )
        pos = 0
        for prm, sh, gy, gf, gex in zip(
            p_trainable, p_shapes, gs_y_p, gs_fl_dir, extra_p_dir, strict=False
        ):
            n_el = int(sh.numel())
            gp = gy.detach().to(prm.device, prm.dtype) if gy is not None else None
            if dir_flat is not None:
                gd = dir_flat[pos : pos + n_el].reshape(sh).to(prm.device, prm.dtype)
                gp = (gp + gd) if gp is not None else gd
            pos += n_el
            if gex is not None:
                gx = gex.to(prm.device, prm.dtype)
                gp = (gp + gx) if gp is not None else gx
            if gf is not None:
                gp = (
                    (gp + gf.to(prm.device, prm.dtype))
                    if gp is not None
                    else gf.to(prm.device, prm.dtype)
                )
            if gp is not None:
                if prm.grad is None:
                    prm.grad = (w_c * gp).clone()
                else:
                    prm.grad.add_(gp, alpha=w_c)
        return cfg_i, pan_det
    gs_fl = (
        torch.autograd.grad(fl_reg_t, p_trainable, retain_graph=True, allow_unused=True)
        if has_fl
        else [None] * len(p_trainable)
    )
    share_terms_d = b_out.get("floor_share_terms") or {}
    active_share_d = [
        (k, m, t)
        for k, m in (("critique_all", 0.04), ("guard_clip", 0.025))
        if torch.is_tensor(t := share_terms_d.get(k)) and t.requires_grad
    ]
    b_glists = {
        bn: [
            g.detach() if g is not None else None
            for g in torch.autograd.grad(
                b_dict[bn],
                p_trainable,
                retain_graph=(bi < len(b_names) - 1 or bool(active_share_d)),
                allow_unused=True,
            )
        ]
        for bi, bn in enumerate(b_names)
    }
    if idx_pan >= 0 and "neural" in b_glists:
        gn_det, det_i = detach_mono_pq_pan_grad(
            b_glists["neural"][idx_pan],
            b_glists["stem_spatial"][idx_pan] if "stem_spatial" in b_glists else None,
        )
        if det_i.get("applied"):
            b_glists["neural"][idx_pan] = gn_det
            pan_det = 1
    g_comb, cfg_i = config_combine_buckets(
        {bn: _flat_cat(b_glists[bn], p_shapes, dev) for bn in b_names},
        DEFAULT_BUCKET_PRIORITY,
        return_info=True,
    )
    if active_share_d:
        ref_d_norm = float(torch.linalg.norm(g_comb.detach().float()).item())
        boost_log_d: dict[str, float] = {}
        for si, (st_key, min_sh, st_t) in enumerate(active_share_d):
            gs_st = torch.autograd.grad(
                st_t,
                p_trainable,
                retain_graph=(si < len(active_share_d) - 1),
                allow_unused=True,
            )
            if any(g is not None for g in gs_st):
                st_flat = _flat_cat(gs_st, p_shapes, dev)
                _, bst_d = apply_gradient_share_floor(
                    st_flat, ref_d_norm, min_share=min_sh, max_boost=8.0
                )
                if bst_d > 1.0:
                    g_comb = g_comb + (bst_d - 1.0) * st_flat
                    boost_log_d[st_key] = round(bst_d, 3)
        if boost_log_d:
            cfg_i["grad_share_boosts"] = boost_log_d
    pos = 0
    for prm, sh, gf in zip(p_trainable, p_shapes, gs_fl, strict=False):
        n_el = int(sh.numel())
        gp = g_comb[pos : pos + n_el].reshape(sh).to(prm.device, prm.dtype)
        pos += n_el
        if gf is not None:
            gp = gp + gf.detach().to(prm.device, prm.dtype)
        if prm.grad is None:
            prm.grad = (w_c * gp).clone()
        else:
            prm.grad.add_(gp, alpha=w_c)
    return cfg_i, pan_det


def _run_imp_wave(
    graph: Any,
    opt: torch.optim.Optimizer,
    step: int,
    wi: int,
    max_act: int,
    stem_ew: torch.Tensor,
    imp_start_k: int | None,
    imp_keep: torch.Tensor | None,
    log: list[dict[str, Any]],
) -> tuple[int, torch.Tensor | None]:
    """Execute one cubic Gradual IMP wave using energy-weighted EQ block norms."""
    raw_n = torch.linalg.norm(graph.eq_block.data[:, 1:], dim=1)
    act = raw_n > 1e-6
    cur_act = int(act.sum().item())
    imp_start_k = cur_act if imp_start_k is None else imp_start_k
    if imp_start_k > max_act and cur_act > max_act:
        k_cur = max(
            max_act,
            int(
                round(
                    imp_start_k
                    - (imp_start_k - max_act) * (1.0 - (1.0 - (0.13, 0.30, 0.60)[min(wi, 2)]) ** 3)
                )
            ),
        )
        if k_cur < cur_act:
            new_k = torch.zeros(graph.K, dtype=torch.bool, device=graph.eq_block.device)
            new_k[
                torch.topk(
                    torch.where(act, stem_ew * raw_n, torch.full_like(raw_n, -1.0)), k_cur
                ).indices
            ] = True
            dropped = act & (~new_k)
            imp_keep = new_k if imp_keep is None else (imp_keep & new_k)
            with torch.no_grad():
                graph.eq_block.data[:, 1:].mul_(imp_keep.unsqueeze(1).to(graph.eq_block.dtype))
            zero_pruned_adam_state(
                graph,
                opt,
                {
                    "eq": torch.cat(
                        [
                            torch.ones((graph.K, 1), dtype=torch.bool, device=graph.dev),
                            imp_keep.unsqueeze(1).expand(-1, graph.eq_block.shape[1] - 1),
                        ],
                        dim=1,
                    )
                },
            )
            log.append(
                {
                    "step": int(step),
                    "wave": int(wi),
                    "target_k": int(k_cur),
                    "active_k": int(imp_keep.sum().item()),
                    "dropped": [
                        int(graph.specs[d].track_idx)
                        for d in torch.nonzero(dropped, as_tuple=False).reshape(-1).tolist()
                    ],
                }
            )
    return imp_start_k, imp_keep


def _run_s2r_calibration(
    graph: Any,
    x: torch.Tensor,
    masks: Mapping[str, torch.Tensor],
    cal_fn: Callable[..., Any],
    *,
    b_micro: int,
    pre_gain: float,
    loud_mask: torch.Tensor | None,
    residual_mix: torch.Tensor | None,
    phi_t: torch.Tensor | None,
    lm0: torch.Tensor,
    cf_has_aw: bool,
    base_ops: Sequence[Mapping[str, Any]] | None,
    base_vols: Mapping[int, float] | None,
    aux_track: int | None,
    max_ops: int | None,
    tgt_crop: torch.Tensor,
    tgt_lu_m: float,
    tgt_full: float,
    judge: Any | None,
) -> tuple[torch.Tensor, float, dict[str, Any]]:
    """Run online PyTorch -> ysfx_py residual calibration at the Phase A -> B boundary."""
    S, cal_idx, y_cal, lu_cal, tp_cal = (
        x.shape[1],
        sorted(set(np.linspace(0, x.shape[1] - 1, num=min(5, x.shape[1]), dtype=int).tolist())),
        [],
        [],
        [],
    )
    with torch.no_grad():
        for s0 in range(0, len(cal_idx), max(1, b_micro)):
            sub = cal_idx[s0 : s0 + max(1, b_micro)]
            rms_c = _slice_batch(residual_mix, sub, S)
            lms_c = _slice_batch(loud_mask, sub, S)
            cf_ov = (
                {
                    k: v[sub]
                    for k, v in (
                        graph.control_field.forward_deltas(phi_t, active_weights=lm0)
                        if cf_has_aw
                        else graph.control_field.forward_deltas(phi_t)
                    ).items()
                }
                if (
                    graph.control_field is not None
                    and phi_t is not None
                    and S >= 2
                    and hasattr(graph.control_field, "forward_deltas")
                )
                else None
            )
            ym, _ = graph.forward(
                x[:, sub].to(graph.dev),
                pre_gain=pre_gain,
                skip_master=False,
                loud_mask=lms_c,
                residual_mix=(rms_c.to(graph.dev) if torch.is_tensor(rms_c) else rms_c),
                phi_8d=_slice_batch(phi_t, sub, S),
                active_weights=lms_c,
                ctrl_mod_override=cf_ov,
            )
            for bi, lv in enumerate(
                differentiable_k_lufs(ym[0], sr=graph.sr).detach().cpu().tolist()
            ):
                y_np = ym[0, bi].detach().cpu().numpy()
                y_cal.append(y_np)
                lu_cal.append(float(lv))
                tp_cal.append(20.0 * math.log10(max(float(np.max(np.abs(y_np))), 1e-6)))
    snap = graph.export_snapshot_state(active_masks=masks)
    ops, _ = compile_to_recipe_ops(
        snap,
        base_ops=base_ops,
        base_vols=base_vols,
        aux_track=aux_track,
        include_master=True,
        max_ops=max_ops,
    )
    res = cal_fn(
        {
            "snapshot": snap,
            "ops": ops,
            "window_indices": cal_idx,
            "y_torch": y_cal,
            "torch_lufs": float(np.mean(lu_cal)) if lu_cal else tgt_lu_m,
            "torch_tp_dbtp": float(np.max(tp_cal)) if tp_cal else -1.5,
            "torch_lufs_by_idx": dict(zip(cal_idx, lu_cal, strict=False)),
            "torch_tp_by_idx": dict(zip(cal_idx, tp_cal, strict=False)),
            "safe_ceiling_dbtp": float(graph.safe_ceiling_dbtp),
            "target_full_lufs": tgt_full,
            "sr": int(graph.sr),
        }
    )
    if not isinstance(res, Mapping):
        return tgt_crop, tgt_lu_m, {"applied": False}
    dl_r, dt_r, dk_r = (
        float(res.get("delta_lufs", 0.0)),
        float(res.get("delta_tp_dbtp", res.get("delta_tp", 0.0))),
        float(res.get("delta_kp3_db", res.get("delta_kp3", 0.0))),
    )
    dl, dt, dk = (
        (max(-2.5, min(2.5, dl_r)) if math.isfinite(dl_r) else 0.0),
        (max(-1.0, min(2.0, dt_r)) if math.isfinite(dt_r) else 0.0),
        (max(-2.0, min(2.0, dk_r)) if math.isfinite(dk_r) else 0.0),
    )
    ceil0 = float(graph.safe_ceiling_dbtp)
    tgt_crop, tgt_lu_m = tgt_crop - dl, tgt_lu_m - dl
    graph.safe_ceiling_dbtp = max(-3.5, min(-0.90, ceil0 - dt))
    if judge is not None and getattr(judge, "floors", None) is not None:
        if hasattr(judge.floors, "tp_max_dbtp"):
            judge.floors.tp_max_dbtp = max(-3.5, min(-0.90, float(judge.floors.tp_max_dbtp) - dt))
        if hasattr(judge.floors, "kp3_max_db") and dk > 0.0:
            judge.floors.kp3_max_db = max(1.0, float(judge.floors.kp3_max_db) - dk)
    return (
        tgt_crop,
        tgt_lu_m,
        {
            "applied": True,
            "n_windows": len(cal_idx),
            "delta_lufs_raw": round(dl_r, 4),
            "delta_lufs": round(dl, 4),
            "delta_tp_raw": round(dt_r, 4),
            "delta_tp": round(dt, 4),
            "delta_kp3_raw": round(dk_r, 4),
            "delta_kp3": round(dk, 4),
            "safe_ceiling_before": round(ceil0, 4),
            "safe_ceiling_after": round(float(graph.safe_ceiling_dbtp), 4),
            "tgt_lu_m_after": round(tgt_lu_m, 4),
        },
    )


def _run_looksam_step(
    graph: Any,
    opt: torch.optim.Optimizer,
    looksam: LookSAMState,
    named_p: list[tuple[str, nn.Parameter]],
    p_train: list[nn.Parameter],
    scales: list[float],
    masks: Mapping[str, torch.Tensor],
    chunks: list[list[int] | None],
    c_ws: list[float],
    step: int,
    rho: float,
    use_full_w: bool,
    chunk_fn: Callable[..., Any],
) -> None:
    if not looksam.should_ascent():
        looksam.apply_reused_sharpness(p_train)
        return
    g_base = [p.grad.detach().clone() if p.grad is not None else None for p in p_train]
    p_ms: list[torch.Tensor | None] = []
    for nm, p in named_p:
        if nm == "eq_block":
            m = masks["eq"].to(p.device, p.dtype).expand_as(p).clone()
            m[:, 0] = 0.0
            p_ms.append(m)
        elif nm == "lpf_gate" or (nm == "pol_theta" and graph.pol_hard_locked):
            p_ms.append(torch.zeros_like(p))
        elif nm in ("fader_db", "pan_db", "delay_ms", "room_send"):
            p_ms.append(
                masks[
                    {
                        "fader_db": "fader",
                        "pan_db": "pan",
                        "delay_ms": "delay",
                        "room_send": "room",
                    }[nm]
                ].to(p.device, p.dtype)
            )
        else:
            p_ms.append(None)
    pts = compute_asam_perturbation(p_train, scales, rho=float(rho), masks=p_ms)
    if any(pt is not None for pt in pts):
        apply_asam_perturbation(p_train, pts)
        try:
            opt.zero_grad(set_to_none=True)
            for ic, wc in zip(chunks, c_ws, strict=False):
                (chunk_fn(ic, step, use_full_reg_w=use_full_w)[0] * wc).backward()
            _apply_phase_grad_masks(graph, masks)
            looksam.record_ascent(
                g_base, [p.grad.detach().clone() if p.grad is not None else None for p in p_train]
            )
        finally:
            restore_asam_perturbation(p_train, pts)


def _run_lbfgs_polish(
    graph: Any,
    masks: Mapping[str, torch.Tensor],
    chunks: list[list[int] | None],
    total_steps: int,
    sc: int,
    lbfgs_steps: int,
    judge: Any | None,
    chunk_fn: Callable[..., Any],
) -> tuple[int, bool, float | None, float | None, float | None]:
    n_lb, lens = min(6, max(1, int(lbfgs_steps))), [len(c) if c is not None else 1 for c in chunks]
    ws = [float(cl) / float(max(1, sum(lens))) for cl in lens]
    entries: list[tuple[str, nn.Parameter, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for nm, prm in graph.named_parameters():
        if not prm.requires_grad:
            continue
        lo, hi, m = (
            torch.full(prm.shape, -1e6, dtype=torch.float32, device=graph.dev),
            torch.full(prm.shape, 1e6, dtype=torch.float32, device=graph.dev),
            torch.ones(prm.shape, dtype=torch.bool, device=graph.dev),
        )
        if nm == "eq_block":
            lo.fill_(-1.0)
            hi.fill_(1.0)
            m = masks["eq"].to(graph.dev).bool().expand_as(prm).clone()
            m[:, 0] = False
        elif nm == "lpf_gate" or (nm == "pol_theta" and graph.pol_hard_locked):
            m.zero_()
        elif nm == "fader_db":
            lo.copy_(graph.fader_lo)
            hi.copy_(graph.fader_lim)
            m = masks["fader"].to(graph.dev).bool()
        elif nm == "pan_db":
            lo.fill_(-PAN_DB_LIMIT)
            hi.fill_(PAN_DB_LIMIT)
            m = masks["pan"].to(graph.dev).bool()
        elif nm == "delay_ms":
            lo.fill_(-2.0)
            hi.fill_(2.0)
            m = masks["delay"].to(graph.dev).bool()
        elif nm == "room_send":
            lo.zero_()
            hi.copy_(graph.room_send_cap)
            m = masks["room"].to(graph.dev).bool()
        entries.append((nm, prm, lo.reshape(-1), hi.reshape(-1), m.reshape(-1)))
    if not entries:
        return 0, False, None, None, None
    x_lb, lo_lb, hi_lb, m_lb = (
        torch.cat([e[1].detach().float().reshape(-1) for e in entries]),
        torch.cat([e[2] for e in entries]),
        torch.cat([e[3] for e in entries]),
        torch.cat([e[4] for e in entries]),
    )

    def _write(vec: torch.Tensor) -> None:
        with torch.no_grad():
            pos = 0
            for _, p, _, _, _ in entries:
                n = int(p.numel())
                p.data.copy_(vec[pos : pos + n].reshape(p.shape).to(p.device, p.dtype))
                pos += n

    def _fg(vec: torch.Tensor) -> tuple[float, torch.Tensor]:
        _write(vec)
        graph.zero_grad(set_to_none=True)
        lv, jis = 0.0, []
        for ic, wc in zip(chunks, ws, strict=False):
            cl, _, ji, _, _, _ = chunk_fn(
                ic, total_steps - 1, use_full_reg_w=True, eval_grad=(sc > 0)
            )
            lv += wc * float(cl.detach().item())
            jis.append(ji)
            (cl * wc).backward()
        gv = torch.cat(
            [
                (
                    e[1].grad.detach().float().reshape(-1).to(graph.dev)
                    if e[1].grad is not None
                    else torch.zeros(int(e[1].numel()), dtype=torch.float32, device=graph.dev)
                )
                for e in entries
            ]
        ) * m_lb.to(torch.float32)
        return float(
            score_from_judge_metrics(lv, aggregate_j_info(jis, ws, device=graph.dev), judge, sc=sc)
        ), gv

    saved_sd = {k: v.detach().clone() for k, v in graph.state_dict().items()}
    f_lb, g_lb = _fg(x_lb)
    f0, lbfgs, acc = (
        float(f_lb),
        CautiousLBFGSB(history_size=8, c1=1e-4, max_ls_evals=2, curv_eps=1e-8),
        0,
    )
    for _ in range(n_lb):
        x_lb, f_lb, g_lb, ok, _ = lbfgs.step(x_lb, f_lb, g_lb, _fg, lo=lo_lb, hi=hi_lb, mask=m_lb)
        if not ok:
            break
        acc += 1
    pre_s, post_s = (
        (round(f0, 4) if math.isfinite(f0) else None),
        (round(float(f_lb), 4) if math.isfinite(f_lb) else None),
    )
    if math.isfinite(f_lb) and math.isfinite(f0) and f_lb < f0 - 1e-6:
        _write(x_lb)
        return acc, True, pre_s, post_s, float(f_lb)
    graph.load_state_dict(saved_sd)
    graph.pol_hard_locked = True
    return acc, False, pre_s, post_s, None


def _capture_traj(
    graph: Any,
    step: int,
    ph: str,
    lv: float,
    lu: float,
    j_info: Mapping[str, Any],
    l_ref: float,
    l_st: float,
    l_reg: float,
    gt: Mapping[str, Any],
    masks: Mapping[str, torch.Tensor] | None,
    base_ops: Any,
    base_vols: Any,
    aux_track: int | None,
    max_ops: int | None,
    first: bool,
) -> dict[str, Any]:
    with torch.no_grad():
        pv, pn = graph.snapshot_param_vector()
        ops, _ = compile_to_recipe_ops(
            graph.export_snapshot_state(active_masks=masks),
            base_ops=base_ops,
            base_vols=base_vols,
            aux_track=aux_track,
            include_master=True,
            max_ops=max_ops,
        )
        raw_lt = {
            str(tk): round(float(tv.detach().mean().item()), 4)
            for tk, tv in (
                (j_info.get("_loss_terms") if isinstance(j_info, Mapping) else None) or {}
            ).items()
            if torch.is_tensor(tv)
        }
        raw_lt.update(
            {
                "diff_ref_stem_match": round(l_ref, 4),
                "diff_stereo_unmask": round(l_st, 4),
                "l_reg_prox": round(l_reg, 4),
            }
        )
        return {
            "step": int(step),
            "phase": ph,
            "total_loss": round(lv, 4),
            "mean_crop_lufs": round(lu, 2),
            "loss_terms": raw_lt,
            "grad_shares": {
                k: v.get("pct_non_floor", 0.0) for k, v in (gt.get("terms") or {}).items()
            },
            "param_vec": [round(float(v), 5) for v in pv],
            "param_names": (pn if first else None),
            "console": graph.snapshot_console_state(masks),
            "ops": ops,
        }


def optimize_mix_graph(
    graph: Any,
    stems: torch.Tensor | Mapping[str | int, torch.Tensor],
    judge: Callable[..., tuple[torch.Tensor, Mapping[str, Any]]] | None = None,
    *,
    steps_a: int = 38,
    steps_b: int = 24,
    steps_c: int | None = None,
    lr: float = 0.075,
    post_prune_lr_scale: float = 0.25,
    lam_eq: float = 0.22,
    max_eq: int | None = None,
    crop_lufs_0: Sequence[float] | np.ndarray | torch.Tensor | None = None,
    section_lufs_0: Sequence[float] | np.ndarray | torch.Tensor | None = None,
    target_full_lufs: float | None = None,
    max_crop_lufs: float | None = None,
    active_mask: torch.Tensor | None = None,
    loud_mask: torch.Tensor | None = None,
    residual_mix: torch.Tensor | None = None,
    pre_gain: float = 1.0,
    base_ops: Sequence[Mapping[str, Any]] | None = None,
    base_vols: Mapping[int, float] | None = None,
    aux_track: int | None = None,
    judge_kwargs: Mapping[str, Any] | None = None,
    max_ops: int | None = None,
    window_batch_fn: Callable[[int], Sequence[int]] | None = None,
    phi_8d: torch.Tensor | None = None,
    stereo_unmask_loss: nn.Module | None = None,
    use_stereo_unmask: bool = True,
    ref_stem_match_loss: nn.Module | None = None,
    grad_accum_steps: int = 1,
    full_batch_polish: bool = True,
    scale_polish_steps: bool | None = None,
    use_param_groups: bool = True,
    smooth_prune: bool = True,
    alm_mode: bool = True,
    use_physical_ema: bool = True,
    ema_beta: float = 0.88,
    ysfx_calibrator: Callable[[Mapping[str, Any]], Mapping[str, float] | None] | None = None,
    use_config_mtl: bool = True,
    use_asam_polish: bool = True,
    asam_rho: float = 0.10,
    asam_k: int = 2,
    use_lbfgs_polish: bool = True,
    lbfgs_steps: int = 5,
    use_curriculum: bool = True,
    trajectory_steps: Sequence[int] | None = None,
    trajectory_out: list[dict[str, Any]] | None = None,
    trajectory_path_out: list[dict[str, Any]] | None = None,
    trajectory_grad_steps: Sequence[int] | None = None,
) -> DiffMixResult:
    """3-phase AdamW (JND LR/clipping + Curriculum + ConFIG MTL) + LookSAM-ASAM + Cautious L-BFGS-B + ALM/EMA."""
    x = graph._normalize_stems(stems)
    S = x.shape[1]
    graph.detect_sparse_quiet_tracks(x)
    if graph.lfo_stabilizer is not None:
        graph.detect_lfo_pumping_tracks(x)
    if graph.bleed_expander is not None:
        graph.detect_bleedy_drum_tracks(x)
    lr_sym, pan_seed = graph.init_lr_symmetry(x), graph.init_spatial_pan_seed(x)
    with torch.no_grad():
        pol_m = (graph.pol_mask > 0.5) & (graph.pol_theta.abs() < 0.08)
        if bool(pol_m.any().item()) and not graph.pol_hard_locked:
            graph.pol_theta.data[pol_m] = torch.where(
                graph.pol_theta.data[pol_m] < 0.0,
                torch.full_like(graph.pol_theta.data[pol_m], -0.08),
                torch.full_like(graph.pol_theta.data[pol_m], 0.08),
            )
    stem_ew, full_act_w = (
        compute_stem_energy_weights(graph, x),
        graph.compute_activity_reg_weights(x, min_duty=0.0).to(
            graph.eq_block.device, graph.eq_block.dtype
        ),
    )
    st_loss = (
        stereo_unmask_loss
        if stereo_unmask_loss is not None
        else (DiffStereoUnmaskLoss(sr=graph.sr).to(graph.dev) if use_stereo_unmask else None)
    )
    tgt_full = float(graph.target_full_lufs if target_full_lufs is None else target_full_lufs)
    tgt_crop = (
        calibrate_crop_lufs_targets(
            crop_lufs_0,
            section_lufs_0,
            target_full_lufs=tgt_full,
            max_crop_lufs=max_crop_lufs,
            device=graph.dev,
        )
        if (crop_lufs_0 is not None and section_lufs_0 is not None)
        else torch.full((S,), tgt_full, dtype=torch.float32, device=graph.dev)
    )
    lm0 = loud_mask.to(graph.dev) if loud_mask is not None else torch.ones(S, device=graph.dev)
    tgt_lu_m = float((tgt_crop * lm0).sum().item() / lm0.sum().clamp(min=1.0).item())
    pm_auto_trim = auto_trim_premaster_lufs(
        graph, x, pre_gain=pre_gain, residual_mix=residual_mix, lm0=lm0, tgt_lu_m=tgt_lu_m
    )

    sig_p = inspect.signature(judge).parameters if judge is not None else {}
    j_sig, has_varkw = (
        set(sig_p),
        any(v.kind == inspect.Parameter.VAR_KEYWORD for v in sig_p.values()),
    )
    k_accum, b_micro = (
        max(1, int(grad_accum_steps)),
        max(1, min(S, len(list(window_batch_fn(0))) if window_batch_fn is not None else S)),
    )
    sa, sb = max(1, int(steps_a)), max(0, int(steps_b))
    sc = (
        ((sb - (sb := max(1, sb // 2))) if (judge is not None and sb >= 4) else 0)
        if steps_c is None
        else max(0, int(steps_c))
    )
    if (
        (bool(scale_polish_steps) if scale_polish_steps is not None else (trajectory_steps is None))
        and full_batch_polish
        and S >= 8
        and window_batch_fn is not None
        and (sb + sc) > 10
    ):
        tot_p = max(6, min(8, int(round((sb + sc) * max(1, b_micro) / float(S)))))
        sc, sb = (
            (
                max(1, int(round(tot_p * (sc / float(sb + sc))))),
                max(1, tot_p - max(1, int(round(tot_p * (sc / float(sb + sc)))))),
            )
            if sc > 0
            else (0, tot_p)
        )
    total_steps, phase_c_start = max(1, sa + sb + sc), sa + sb
    curriculum = (
        CurriculumStageSchedule(total_steps, sa)
        if use_curriculum
        else CurriculumStageSchedule(1, 1, min_total_steps=999999)
    )
    if use_param_groups:
        p_groups = build_optimizer_param_groups(graph, float(lr))
        if curriculum.enabled:
            p_groups = split_curriculum_master_group(graph, p_groups, float(lr))
        opt: torch.optim.Optimizer = torch.optim.AdamW(p_groups)
        grp_base_lrs, grp_base_wds = (
            [float(g["lr"]) for g in p_groups],
            [float(g.get("weight_decay", 0.0)) for g in p_groups],
        )
        sched: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lr_lambda=lambda s: (
                0.22 + 0.78 * 0.5 * (1.0 + math.cos(math.pi * min(s, sa) / max(1, sa)))
            ),
        )
    else:
        opt, grp_base_lrs, grp_base_wds = (
            torch.optim.Adam(graph.parameters(), lr=float(lr)),
            [float(lr)],
            [0.0],
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=sa, eta_min=float(lr) * 0.22)
    named_p = [(nm, prm) for nm, prm in graph.named_parameters() if prm.requires_grad]
    p_train, idx_pan = (
        [p for _, p in named_p],
        next((i for i, (nm, _) in enumerate(named_p) if nm == "pan_db"), -1),
    )
    sc_map = (
        {id(pg): float(g.get("lr_mult", 0.80)) for g in opt.param_groups for pg in g["params"]}
        if use_param_groups
        else {}
    )
    asam_scales, looksam = (
        [sc_map.get(id(p), 0.80) for p in p_train],
        LookSAMState(k=max(1, int(asam_k)), alpha=0.50),
    )
    asam_end = (
        sa + max(1, (sb + sc) // 2)
        if (use_asam_polish and (sb + sc) >= 2 and float(asam_rho) > 0.0)
        else sa
    )
    cfg_steps = pan_det = lb_acc = ema_n = 0
    cfg_last: dict[str, Any] = {}
    lb_imp = used_ema = False
    lb_pre = lb_post = ema_sc = best_sc = None
    max_act, dual_m = (
        (int(max_eq) if max_eq is not None else default_max_eq_for_nodes(graph.K)),
        dict.fromkeys(
            (
                "kp3",
                "dgtr",
                "ovg",
                "dms",
                "msw",
                "tp",
                "lufs",
                "sub_mono",
                "clip_burst",
                "phase_vdip",
            ),
            1.0,
        ),
    )
    masks, trace, lr_history, cur_lam, best_loss, best_sd, reg_cache = (
        None,
        [],
        [],
        float(lam_eq),
        float("inf"),
        None,
        build_graph_reg_cache(graph),
    )
    tel_steps = {min(4, max(0, sa - 1)), max(0, sa - 2)} if total_steps >= 2 else {0}
    traj_set = {int(s) for s in (trajectory_steps or ())} if trajectory_out is not None else set()
    tel_steps |= (
        {int(s) for s in trajectory_grad_steps} if trajectory_grad_steps is not None else traj_set
    )
    gt_by_step: dict[str, dict[str, Any]] = {}
    phi_t = phi_8d.to(graph.dev) if phi_8d is not None else None
    cf_has_aw = bool(
        graph.control_field is not None
        and hasattr(graph.control_field, "forward_deltas")
        and "active_weights" in inspect.signature(graph.control_field.forward_deltas).parameters
    )
    os_step, has_defer_os = (
        (min(max(0, sa - 1), int(0.55 * total_steps)) if total_steps >= 4 else 0),
        hasattr(graph.master_rack, "use_oversampling"),
    )
    w_s = max(2, int(0.45 * sa))
    w_e = max(w_s + 1, sa - 1)
    imp_ws = (
        {min(sa - 2, max(w_s, w_s + (wi * (w_e - w_s)) // 3)): wi for wi in range(3)}
        if (smooth_prune and sa >= 6)
        else {}
    )
    imp_k0: int | None = None
    imp_keep: torch.Tensor | None = None
    imp_log: list[dict[str, Any]] = []
    s2r_cal: dict[str, Any] = {"applied": False}
    b_mods, ema_phys = (collect_bounded_raw_u_modules(graph) if use_physical_ema else {}), None
    strat_chunks = build_stratified_full_chunks(
        S, b_micro, lm0, crop_lufs_0=crop_lufs_0, tgt_crop=tgt_crop
    )

    def _chunks(step_i: int) -> list[list[int] | None]:
        if step_i >= sa and full_batch_polish:
            return strat_chunks
        if window_batch_fn is not None:
            return [list(window_batch_fn(step_i * k_accum + m)) for m in range(k_accum)]
        if k_accum > 1 and k_accum <= S:
            bs, rem = divmod(S, k_accum)
            return [
                list(range(m * bs + min(m, rem), (m + 1) * bs + min(m + 1, rem)))
                for m in range(k_accum)
            ]
        return [None]

    def _chunk_terms(
        ic: list[int] | None,
        step_i: int,
        *,
        use_full_reg_w: bool,
        eval_grad: bool = True,
        bucket_out: dict[str, Any] | None = None,
    ):
        xs_r, lms, ams, rm_r, tcs, phs = (
            (
                x[:, ic],
                _slice_batch(loud_mask, ic, S),
                _slice_batch(active_mask, ic, S),
                _slice_batch(residual_mix, ic, S),
                tgt_crop[ic],
                _slice_batch(phi_t, ic, S),
            )
            if ic is not None
            else (x, loud_mask, active_mask, residual_mix, tgt_crop, phi_t)
        )
        xs, rms = (
            (xs_r.to(graph.dev) if xs_r.device != graph.dev else xs_r),
            (rm_r.to(graph.dev) if (torch.is_tensor(rm_r) and rm_r.device != graph.dev) else rm_r),
        )
        cf_ov = (
            {
                k: v[ic]
                for k, v in (
                    graph.control_field.forward_deltas(phi_t, active_weights=lm0)
                    if cf_has_aw
                    else graph.control_field.forward_deltas(phi_t)
                ).items()
            }
            if (
                graph.control_field is not None
                and phi_t is not None
                and ic is not None
                and S >= 2
                and hasattr(graph.control_field, "forward_deltas")
            )
            else None
        )
        y_mix, aux = graph.forward(
            xs,
            pre_gain=pre_gain,
            skip_master=False,
            loud_mask=lms,
            residual_mix=rms,
            phi_8d=phs,
            active_weights=lms,
            ctrl_mod_override=cf_ov,
        )
        lufs_w = differentiable_k_lufs(y_mix[0], sr=graph.sr)
        l_lufs = compute_calibrated_lufs_loss(
            lufs_w, tcs, active_mask=(ams if ams is not None else lms), weight=10.0, delta=0.35
        )
        l_reg = compute_graph_regularization(
            graph,
            aux,
            (
                full_act_w
                if use_full_reg_w
                else graph.compute_activity_reg_weights(xs, min_duty=0.0).to(
                    graph.eq_block.device, graph.eq_block.dtype
                )
            ),
            reg_cache,
        )
        l_st = (
            st_loss(aux["nodes"], graph.specs, aux["premaster"], pan_mask=graph.pan_mask)[0]
            if st_loss is not None
            else torch.zeros((), dtype=graph.eq_block.dtype, device=graph.dev)
        )
        l_rf = (
            (2.5 * ref_stem_match_loss(aux["nodes"], graph.specs, aux["premaster"])[0])
            if ref_stem_match_loss is not None
            else torch.zeros((), dtype=graph.eq_block.dtype, device=graph.dev)
        )
        ji: Mapping[str, Any] = {}
        pol_w = 0.05 * min(1.0, max(0.0, (step_i - 0.45 * sa) / max(1.0, 0.55 * sa)))
        if judge is not None:
            jk = {
                k: (_slice_batch(v, ic, S) if ic is not None else v)
                for k, v in (judge_kwargs or {}).items()
            }
            cl0 = (
                torch.as_tensor(crop_lufs_0, dtype=torch.float32, device=graph.dev)
                if crop_lufs_0 is not None
                else None
            )
            for ka, va in (
                ("target_crop_lufs", tcs),
                (
                    "orig_crop_lufs",
                    _slice_batch(cl0, ic, S) if (cl0 is not None and ic is not None) else cl0,
                ),
                ("loud_mask", lms),
                ("premaster", aux["premaster"]),
                ("room_wet", aux.get("room_wet")),
                ("ctrl_deltas", aux.get("ctrl_mod")),
                ("phi_8d", phs),
                ("gtr_bus", aux["y_gtr"]),
                ("other_bus", aux["y_other"]),
                ("drums_bus", aux["y_drums"]),
                ("bass_bus", aux["y_bass"]),
                ("vocals_bus", aux["y_vocals"]),
                ("harm_bus", aux["y_harm"]),
                ("drum_leaves", aux.get("drum_leaves")),
                ("dual_mult", dual_m if (eval_grad and step_i >= phase_c_start) else None),
                ("disable_stem_ref", bool(ref_stem_match_loss is not None)),
            ):
                if (
                    (ka in ("dual_mult", "disable_stem_ref") or ka not in jk)
                    and va is not None
                    and (has_varkw or ka in j_sig)
                ):
                    jk[ka] = va
            if not has_varkw:
                jk = {k: v for k, v in jk.items() if k in j_sig}
            use_yj = bool(
                bucket_out is not None
                and bucket_out.get("use_ymix_factor", False)
                and y_mix.requires_grad
            )
            ym_j = y_mix.detach().requires_grad_(True) if use_yj else y_mix
            j_out, ji = judge(ym_j, step=step_i, **jk)
            reg_ex = (
                (
                    torch.zeros((), dtype=graph.eq_block.dtype, device=graph.dev)
                    if getattr(judge, "_has_ref_bundle", False)
                    else l_lufs
                )
                + l_reg
                + pol_w * aux["pol_pen"]
                + aux["vst_unc_loss"]
                + aux["cab_ir_reg_loss"]
            )
            c_loss = j_out.mean() + reg_ex + l_st + l_rf
            if (
                bucket_out is not None
                and isinstance(ji, Mapping)
                and isinstance(ji.get("_loss_terms"), Mapping)
            ):
                b_sums, fl_ts, lt_tot, any_g = (
                    {},
                    [],
                    torch.zeros((), dtype=graph.eq_block.dtype, device=graph.dev),
                    False,
                )
                for tk, tv in ji["_loss_terms"].items():
                    if not torch.is_tensor(tv):
                        continue
                    tv_s = tv.mean() if tv.ndim > 0 else tv
                    lt_tot = lt_tot + tv_s
                    if not tv_s.requires_grad:
                        continue
                    any_g = True
                    bn = classify_loss_term_bucket(str(tk))
                    (
                        fl_ts.append(tv_s)
                        if bn == "floor"
                        else b_sums.__setitem__(bn, (b_sums[bn] + tv_s) if bn in b_sums else tv_s)
                    )
                for ex in (l_rf, l_st):
                    if ex.requires_grad:
                        any_g = True
                        b_sums["stem_spatial"] = (
                            (b_sums["stem_spatial"] + ex) if "stem_spatial" in b_sums else ex
                        )
                if any_g and len(b_sums) >= 2:
                    fr = reg_ex + sum(
                        fl_ts, torch.zeros((), dtype=graph.eq_block.dtype, device=graph.dev)
                    )
                    jm, jd = j_out.mean(), j_out.mean() - lt_tot
                    if jd.requires_grad and abs(float(jd.detach().item())) > 1e-4 * (
                        abs(float(jm.detach().item())) + 1.0
                    ):
                        fr = fr + jd
                    bucket_out["buckets"], bucket_out["floor_reg"] = b_sums, fr
                    share_t: dict[str, torch.Tensor] = {}
                    crit_t = ji["_loss_terms"].get("critique_all")
                    if torch.is_tensor(crit_t) and crit_t.requires_grad:
                        share_t["critique_all"] = crit_t.mean() if crit_t.ndim > 0 else crit_t
                    gc_parts = [
                        (tv_g.mean() if tv_g.ndim > 0 else tv_g)
                        for gk in ("diff_int6_guard", "diff_clip_dist")
                        if torch.is_tensor(tv_g := ji["_loss_terms"].get(gk)) and tv_g.requires_grad
                    ]
                    if gc_parts:
                        share_t["guard_clip"] = torch.stack(gc_parts).sum()
                    if share_t:
                        bucket_out["floor_share_terms"] = share_t
                    if use_yj:
                        bucket_out["y_mix"], bucket_out["y_mix_j"] = y_mix, ym_j
        else:
            c_loss = (
                l_lufs
                + l_reg
                + l_st
                + l_rf
                + 40.0
                * (
                    F.relu(
                        20.0 * torch.log10(y_mix.abs().amax().clamp(min=1e-6))
                        - graph.safe_ceiling_dbtp
                    )
                    ** 2
                )
                + pol_w * aux["pol_pen"]
                + aux["vst_unc_loss"]
                + aux["cab_ir_reg_loss"]
            )
        return c_loss, lufs_w, ji, l_rf, l_st, l_reg

    try:
        for step in range(total_steps):
            if has_defer_os:
                graph.master_rack.use_oversampling = bool(step >= os_step)
            if (
                graph.cab_ir_simplex is not None
                and step < sa
                and hasattr(graph.cab_ir_simplex, "anneal_temperature")
            ):
                graph.cab_ir_simplex.anneal_temperature(step, sa)
            ch_list = _chunks(step)
            c_lens = [len(c) if c is not None else S for c in ch_list]
            c_ws = [float(cl) / float(max(1, sum(c_lens))) for cl in c_lens]
            use_fw = (step >= sa and full_batch_polish) or (
                len(ch_list) > 1 and window_batch_fn is None
            )
            opt.zero_grad(set_to_none=True)
            lv = lu_v = lr_v = ls_v = lrg_v = 0.0
            j_infos: list[Mapping[str, Any]] = []
            if curriculum.enabled and use_param_groups:
                cs, ms = curriculum.stage_at(step), curriculum.master_lr_scale(step)
                for gi, g in enumerate(opt.param_groups):
                    if g.get("name") == "control_field":
                        g["weight_decay"] = grp_base_wds[gi] if cs >= 3 else 0.0
                    elif g.get("name") == "master_rack" and step < sa:
                        g["lr"] = (
                            grp_base_lrs[gi]
                            * (
                                0.22
                                + 0.78
                                * 0.5
                                * (1.0 + math.cos(math.pi * min(step, sa) / max(1, sa)))
                            )
                            * ms
                        )
            for ci, (ic, wc) in enumerate(zip(ch_list, c_ws, strict=False)):
                is_tel = ci == 0 and step in tel_steps
                b_out: dict[str, Any] | None = (
                    {"use_ymix_factor": not is_tel} if use_config_mtl else None
                )
                cl, lu_w, ji_c, l_rf, l_st, l_rg = _chunk_terms(
                    ic, step, use_full_reg_w=use_fw, bucket_out=b_out
                )
                if is_tel:
                    gt_by_step[str(step)] = probe_gradient_telemetry(
                        graph,
                        ji_c,
                        l_rf,
                        l_st,
                        l_rg,
                        ref_stem_match_active=(ref_stem_match_loss is not None),
                        stereo_loss_active=(st_loss is not None),
                    )
                lv += wc * float(cl.detach().item())
                lu_v += wc * float(lu_w.mean().detach().item())
                lr_v += wc * float(l_rf.detach().item())
                ls_v += wc * float(l_st.detach().item())
                lrg_v += wc * float(l_rg.detach().item())
                j_infos.append(
                    {
                        k: (
                            {
                                str(tk): (tv.detach() if torch.is_tensor(tv) else tv)
                                for tk, tv in v.items()
                            }
                            if (k == "_loss_terms" and isinstance(v, Mapping))
                            else (v.detach() if torch.is_tensor(v) else v)
                        )
                        for k, v in ji_c.items()
                    }
                    if isinstance(ji_c, Mapping)
                    else {}
                )
                if b_out and "buckets" in b_out and len(b_out["buckets"]) >= 2:
                    cfg_last, pd = _backward_config_chunk(b_out, p_train, idx_pan, wc, graph.dev)
                    cfg_steps += 1
                    pan_det += pd
                else:
                    (cl * wc).backward()
            j_info = aggregate_j_info(j_infos, c_ws, device=graph.dev)
            if (
                step >= (phase_c_start if sc > 0 else sa)
                and math.isfinite(lv)
                and (cand := score_from_judge_metrics(lv, j_info, judge, sc=sc)) < best_loss
            ):
                best_loss = best_sc = cand
                best_sd = {k: v.detach().clone() for k, v in graph.state_dict().items()}
            if trajectory_path_out is not None and step == 0:
                with torch.no_grad():
                    pv0, pn0 = graph.snapshot_param_vector()
                    trajectory_path_out.append(
                        {
                            "step": 0,
                            "phase": "init",
                            "loss": round(lv, 4),
                            "param_vec": pv0,
                            "param_names": pn0,
                        }
                    )
            if step < sa and imp_keep is not None and graph.eq_block.grad is not None:
                with torch.no_grad():
                    graph.eq_block.grad[:, 1:].mul_(
                        imp_keep.unsqueeze(1).to(graph.eq_block.grad.dtype)
                    )
            if step >= sa and masks is not None:
                with torch.no_grad():
                    _apply_phase_grad_masks(graph, masks)
            if curriculum.enabled:
                curriculum.apply_grad_masks(graph, step)
            if sa <= step < asam_end and masks is not None:
                _run_looksam_step(
                    graph,
                    opt,
                    looksam,
                    named_p,
                    p_train,
                    asam_scales,
                    masks,
                    ch_list,
                    c_ws,
                    step,
                    float(asam_rho),
                    use_fw,
                    _chunk_terms,
                )
            if use_param_groups:
                for g in opt.param_groups:
                    torch.nn.utils.clip_grad_norm_(
                        g["params"], max_norm=float(g.get("clip_norm", 3.0))
                    )
            else:
                torch.nn.utils.clip_grad_norm_(graph.parameters(), max_norm=3.0)
            step_lr0, step_lr_m = (
                float(opt.param_groups[0]["lr"]),
                float(opt.param_groups[-1]["lr"]),
            )
            opt.step()
            sched.step()
            for vn in graph.vst_nodes.values():
                getattr(vn, "project_trust_box", lambda: None)()
            if max(2, curriculum.s1_end) <= step < sa:
                cur_lr = (
                    float(opt.param_groups[0]["lr"])
                    / float(opt.param_groups[0].get("lr_mult", 1.0))
                    if use_param_groups
                    else float(opt.param_groups[0]["lr"])
                )
                px = apply_group_lasso_prox(
                    graph,
                    lr=cur_lr,
                    lam_eq=cur_lam * min(1.0, (step - 1) / max(1.0, sa * 0.45)),
                    batch_active_frac=(
                        full_act_w
                        if window_batch_fn is None
                        else graph.compute_activity_reg_weights(x, min_duty=0.0)
                    ),
                )
                if step % max(3, sa // 3) == 0 and px["active_eq_blocks"] > max_act + 1:
                    cur_lam *= 1.40
                if imp_keep is not None:
                    with torch.no_grad():
                        graph.eq_block.data[:, 1:].mul_(
                            imp_keep.unsqueeze(1).to(graph.eq_block.dtype)
                        )
                if step in imp_ws:
                    imp_k0, imp_keep = _run_imp_wave(
                        graph, opt, step, imp_ws[step], max_act, stem_ew, imp_k0, imp_keep, imp_log
                    )
            elif step >= sa and masks is not None:
                with torch.no_grad():
                    for nm, prm in (
                        ("eq", graph.eq_block),
                        ("pan", graph.pan_db),
                        ("delay", graph.delay_ms),
                        ("room", graph.room_send),
                    ):
                        prm.data.mul_(masks[nm])
                    graph.fader_db.data.copy_(
                        graph.fader_center
                        + (graph.fader_db.data - graph.fader_center) * masks["fader"]
                    )
                    graph.fader_db.data.clamp_(graph.fader_lo, graph.fader_lim)
                    graph.pan_db.data.clamp_(-PAN_DB_LIMIT, PAN_DB_LIMIT)
                if use_physical_ema:
                    ema_phys = update_physical_ema(
                        graph, ema_phys, beta=ema_beta, bounded_mods=b_mods
                    )
                    ema_n += 1
            if step == sa - 1:
                masks = graph.lock_and_prune(max_eq=max_act, energy_weights=stem_ew)["masks"]
                zero_pruned_adam_state(graph, opt, masks, zero_hpf=True)
                for gi, g in enumerate(opt.param_groups):
                    cf_scale = max(
                        float(post_prune_lr_scale), min(1.0, float(post_prune_lr_scale) * 4.0)
                    )
                    g["lr"] = g["initial_lr"] = grp_base_lrs[gi] * (
                        cf_scale
                        if (curriculum.enabled and g.get("name") == "control_field")
                        else float(post_prune_lr_scale)
                    )
                t_pol = max(1, sb + sc)

                def _pol_lr_lambda(s: int, _t: int = t_pol) -> float:
                    return post_prune_lr_lambda(s, _t, warmup_steps=3)

                sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_pol_lr_lambda)
                if isinstance(graph.master_rack, CleanMasterRackV2):
                    normalize_premaster_headroom(
                        graph,
                        x,
                        pre_gain=pre_gain,
                        loud_mask=loud_mask,
                        residual_mix=residual_mix,
                        phi_t=phi_t,
                        lm0=lm0,
                        cf_has_aw=cf_has_aw,
                        max_peak_db=5.5,
                        min_loud_lufs_db=tgt_lu_m - 2.0,
                        compensate_limiter_drive=True,
                    )
                if ysfx_calibrator is not None:
                    tgt_crop, tgt_lu_m, s2r_cal = _run_s2r_calibration(
                        graph,
                        x,
                        masks,
                        ysfx_calibrator,
                        b_micro=b_micro,
                        pre_gain=pre_gain,
                        loud_mask=loud_mask,
                        residual_mix=residual_mix,
                        phi_t=phi_t,
                        lm0=lm0,
                        cf_has_aw=cf_has_aw,
                        base_ops=base_ops,
                        base_vols=base_vols,
                        aux_track=aux_track,
                        max_ops=max_ops,
                        tgt_crop=tgt_crop,
                        tgt_lu_m=tgt_lu_m,
                        tgt_full=tgt_full,
                        judge=judge,
                    )
            if (
                sc > 0
                and step >= phase_c_start
                and (step - phase_c_start) % (1 if (full_batch_polish and sc <= 8) else 2) == 0
                and j_info
            ):
                dgtr_cap = (
                    4.50
                    if (judge is not None and bool(getattr(judge, "dgtr_anchor_relaxed", False)))
                    else 0.95
                )

                def _ji(k, d, _j_info=j_info):
                    return (
                        float(_j_info[k].detach().item())
                        if (k in _j_info and torch.is_tensor(_j_info[k]))
                        else (
                            float(_j_info[k])
                            if (k in _j_info and isinstance(_j_info[k], (int, float)))
                            else d
                        )
                    )

                sub_min_tgt = (
                    float(getattr(getattr(judge, "floors", None), "sub_mono_min", 0.85))
                    if judge is not None
                    else 0.85
                )
                for dk, cap, stp, viol in (
                    ("kp3", 5.5, 1.4, _ji("max_kp5", 0.0) - 2.20),
                    ("dgtr", 6.0, 1.8, _ji("max_dgtr", 0.0) - dgtr_cap),
                    ("ovg", 5.0, 1.2, _ji("max_dovg", 0.0) - 1.00),
                    ("dms", 5.5, 1.5, -_ji("min_dms", 0.0) - 1.35),
                    ("msw", 5.5, 1.5, -4.90 - _ji("min_msw", 0.0)),
                    ("tp", 4.0, 2.0, _ji("max_tp", -2.0) + 1.10),
                    ("lufs", 3.5, 1.0, abs(_ji("lufs", tgt_lu_m) - tgt_lu_m) - 0.35),
                    ("sub_mono", 6.0, 4.0, (sub_min_tgt + 0.03) - _ji("min_sub", 1.0)),
                    ("clip_burst", 5.5, 2.5, _ji("max_clip_burst", 0.0) - 0.02),
                    ("phase_vdip", 5.5, 2.0, _ji("max_phase_vdip", 0.0) - 0.05),
                ):
                    dual_m[dk] = (
                        min(cap, max(0.35, dual_m[dk] + stp * viol))
                        if alm_mode
                        else min(cap, dual_m[dk] + stp * max(0.0, viol))
                    )
            trace.append(
                {"step": float(step), "loss": round(lv, 4), "mean_crop_lufs": round(lu_v, 2)}
            )
            ph = (
                "init"
                if step == 0
                else (
                    "prune"
                    if step == sa - 1
                    else (
                        "explore"
                        if step < sa - 1
                        else ("primal_dual" if (sc > 0 and step >= phase_c_start) else "polish")
                    )
                )
            )
            lr_history.append(
                {
                    "step": int(step),
                    "lr": step_lr0,
                    "lr_master": step_lr_m,
                    "phase": str(ph),
                    "is_prune_step": bool(step == sa - 1),
                }
            )
            if trajectory_path_out is not None and step > 0:
                with torch.no_grad():
                    trajectory_path_out.append(
                        {
                            "step": int(step),
                            "phase": ph,
                            "loss": round(lv, 4),
                            "param_vec": graph.snapshot_param_vector()[0],
                        }
                    )
            if trajectory_out is not None and step in traj_set:
                trajectory_out.append(
                    _capture_traj(
                        graph,
                        step,
                        ph,
                        lv,
                        lu_v,
                        j_info,
                        lr_v,
                        ls_v,
                        lrg_v,
                        gt_by_step.get(str(step), {}),
                        masks,
                        base_ops,
                        base_vols,
                        aux_track,
                        max_ops,
                        not trajectory_out,
                    )
                )
            if (
                graph.dev.type == "mps"
                and torch.backends.mps.is_available()
                and ((step + 1) % 2 == 0 or torch.mps.driver_allocated_memory() > 10 * (1024**3))
            ):
                torch.mps.empty_cache()
    finally:
        if has_defer_os:
            graph.master_rack.use_oversampling = True
    if best_sd is not None:
        graph.load_state_dict(best_sd)
        graph.pol_hard_locked = True
        if masks is not None:
            with torch.no_grad():
                for nm, prm in (
                    ("eq", graph.eq_block),
                    ("pan", graph.pan_db),
                    ("delay", graph.delay_ms),
                    ("room", graph.room_send),
                ):
                    prm.data.mul_(masks[nm])
                graph.fader_db.data.copy_(
                    graph.fader_center + (graph.fader_db.data - graph.fader_center) * masks["fader"]
                )
    if use_physical_ema and ema_phys is not None and ema_n >= 2:
        e_lens = [len(c) if c is not None else S for c in strat_chunks]
        e_ws = [float(cl) / float(max(1, sum(e_lens))) for cl in e_lens]

        def _eval_full() -> float:
            with torch.no_grad():
                lv_e, jis = 0.0, []
                for ic_e, wc_e in zip(strat_chunks, e_ws, strict=False):
                    cl_e, _, ji_e, _, _, _ = _chunk_terms(
                        ic_e, total_steps - 1, use_full_reg_w=True, eval_grad=False
                    )
                    lv_e += wc_e * float(cl_e.detach().item())
                    jis.append(ji_e)
                return score_from_judge_metrics(
                    lv_e, aggregate_j_info(jis, e_ws, device=graph.dev), judge, sc=sc
                )

        saved_sd = {k: v.detach().clone() for k, v in graph.state_dict().items()}
        best_sc = _eval_full()
        apply_physical_ema(graph, ema_phys, masks=masks, bounded_mods=b_mods)
        ema_sc = _eval_full()
        if math.isfinite(ema_sc) and ema_sc < best_sc:
            used_ema = True
        else:
            graph.load_state_dict(saved_sd)
            graph.pol_hard_locked = True
    if use_lbfgs_polish and full_batch_polish and (sb + sc) >= 6 and masks is not None:
        lb_acc, lb_imp, lb_pre, lb_post, lb_best = _run_lbfgs_polish(
            graph, masks, strat_chunks, total_steps, sc, lbfgs_steps, judge, _chunk_terms
        )
        if lb_best is not None:
            best_sc = lb_best
    pm_trim, pm_pk = (
        normalize_premaster_headroom(
            graph,
            x,
            pre_gain=pre_gain,
            loud_mask=loud_mask,
            residual_mix=residual_mix,
            phi_t=phi_t,
            lm0=lm0,
            cf_has_aw=cf_has_aw,
            max_peak_db=5.5,
            min_loud_lufs_db=tgt_lu_m - 2.0,
            compensate_limiter_drive=True,
        )
        if isinstance(graph.master_rack, CleanMasterRackV2)
        else (0.0, None)
    )
    pruned = graph.lock_and_prune(max_eq=max_act, energy_weights=stem_ew)
    ops, summary = compile_to_recipe_ops(
        pruned,
        base_ops=base_ops,
        base_vols=base_vols,
        aux_track=aux_track,
        include_master=True,
        max_ops=max_ops,
    )
    s_steps = sorted(int(k) for k in gt_by_step)
    latest = gt_by_step[str(s_steps[-1])] if s_steps else {}
    gt = {
        "step": s_steps[-1] if s_steps else 0,
        "terms": dict(latest.get("terms", {})),
        "steps_sampled": s_steps,
        "by_step": gt_by_step,
        "total_sum": latest.get("total_sum", 0.0),
        "non_floor_sum": latest.get("non_floor_sum", 0.0),
    }
    summary.update(
        {
            "grad_telemetry": gt,
            "premaster_auto_trim_db": pm_auto_trim,
            "premaster_headroom_trim_db": pm_trim,
            "premaster_peak_before_db": pm_pk,
        }
    )
    diag = {
        "trace": trace,
        "lr_history": lr_history,
        "steps": total_steps,
        "phases": (sa, sb, sc),
        "dual_mult": dual_m,
        "lr_sym_init": lr_sym,
        "pan_seed_init": pan_seed,
        "hard_panned_tracks": sorted(graph.hard_panned_tracks),
        "gtr_ms_target": graph.bus_slots.get("gtr_ms_target"),
        "rhythm_gtr_target": graph.bus_slots.get("rhythm_gtr"),
        "premaster_auto_trim_db": pm_auto_trim,
        "premaster_headroom_trim_db": pm_trim,
        "premaster_peak_before_db": pm_pk,
        "grad_telemetry": gt,
        "deferred_os_step": os_step,
        "ref_stem_match_active": bool(ref_stem_match_loss is not None),
        "activity_reg_scale": {
            sp.track_idx: round(float(graph.stem_reg_scale[i].item()), 4)
            for i, sp in enumerate(graph.specs)
        },
        "grad_accum_steps": int(k_accum),
        "full_batch_polish": bool(full_batch_polish),
        "use_param_groups": bool(use_param_groups),
        "alm_mode": bool(alm_mode),
        "smooth_prune": bool(smooth_prune),
        "imp_waves": imp_log,
        "used_ema": bool(used_ema),
        "ema_count": int(ema_n),
        "ema_score": (round(float(ema_sc), 4) if ema_sc is not None else None),
        "best_score": (round(float(best_sc), 4) if best_sc is not None else None),
        "s2r_calib": s2r_cal,
        "adam_state_preserved": True,
        "config_mtl_active": bool(cfg_steps > 0),
        "config_mtl_steps": int(cfg_steps),
        "config_last_info": cfg_last,
        "pan_detach_count": int(pan_det),
        "asam_enabled": bool(asam_end > sa),
        "asam_ascents": int(looksam.ascent_steps),
        "asam_reuses": int(looksam.reuse_steps),
        "lbfgs_steps_accepted": int(lb_acc),
        "lbfgs_improved": bool(lb_imp),
        "lbfgs_pre_score": lb_pre,
        "lbfgs_post_score": lb_post,
        "curriculum_enabled": bool(curriculum.enabled),
        "curriculum_s1_end": int(curriculum.s1_end),
    }
    return DiffMixResult(
        ops, pruned, summary, diag, [round(float(v), 3) for v in tgt_crop.detach().cpu().tolist()]
    )
