"""Losses, regularization, proximal sparsity, and headroom helpers for DiffMixGraph."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from mix_alchemist.engine import diff_master_chain as dmc
from mix_alchemist.engine.track_topology import SR_DEFAULT

PAN_DB_LIMIT: float = 4.5


def calibrate_crop_lufs_targets(
    crop_lufs_0: Sequence[float] | np.ndarray | torch.Tensor,
    section_lufs_0: Sequence[float] | np.ndarray | torch.Tensor,
    *,
    target_full_lufs: float = -11.5,
    min_crop_lufs: float = -12.0,
    max_crop_lufs: float | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Compute per-crop LUFS targets preserving section-to-crop loudness offsets."""
    hi = min(-8.0, float(target_full_lufs) + 1.6) if max_crop_lufs is None else float(max_crop_lufs)
    return torch.clamp(
        float(target_full_lufs)
        + (
            torch.as_tensor(crop_lufs_0, dtype=torch.float32, device=device)
            - torch.as_tensor(section_lufs_0, dtype=torch.float32, device=device)
        ),
        float(min_crop_lufs),
        hi,
    )


def compute_calibrated_lufs_loss(
    crop_lufs: torch.Tensor,
    target_crop_lufs: torch.Tensor,
    active_mask: torch.Tensor | None = None,
    *,
    weight: float = 12.0,
    delta: float = 0.35,
) -> torch.Tensor:
    """Weighted Huber loss matching per-crop LUFS to calibrated targets."""
    per_w = F.huber_loss(
        crop_lufs,
        target_crop_lufs.to(device=crop_lufs.device, dtype=crop_lufs.dtype).expand_as(crop_lufs),
        reduction="none",
        delta=float(delta),
    )
    if active_mask is None:
        return float(weight) * per_w.mean()
    m = active_mask.to(device=crop_lufs.device, dtype=crop_lufs.dtype).expand_as(per_w)
    return float(weight) * (per_w * m).sum() / m.sum().clamp(min=1.0)


def differentiable_k_lufs(x: torch.Tensor, sr: int = SR_DEFAULT) -> torch.Tensor:
    """Differentiable K-weighted gated LUFS proxy over stereo batch `[B, 2, N]`."""
    B, _C, N = x.shape
    n_fft = min(4096, max(512, 1 << (N - 1).bit_length()))
    win = torch.hann_window(n_fft, periodic=True, dtype=x.dtype, device=x.device)
    f = torch.fft.rfftfreq(n_fft, d=1.0 / float(sr), device=x.device, dtype=x.dtype)
    f2 = f * f
    w_p = torch.full_like(f, 2.0 / (n_fft * float((win * win).sum().item())))
    w_p[0] *= 0.5
    w_p[-1] *= 0.5
    k_sq = ((f2 / (f2 + 38.135**2)) ** 2) * ((1.5849 * f2 + 1681.97**2) / (f2 + 1681.97**2))
    Z = torch.stft(
        x.reshape(B * 2, N),
        n_fft=n_fft,
        hop_length=min(1024, n_fft // 2),
        win_length=n_fft,
        window=win,
        center=True,
        return_complex=True,
    ).reshape(B, 2, n_fft // 2 + 1, -1)
    k_t = torch.einsum("f,bft->bt", w_p * k_sq, (Z.real**2 + Z.imag**2).sum(dim=1))
    gw = torch.sigmoid(
        2.0
        * (
            10.0 * torch.log10(k_t.clamp(min=1e-12))
            - 10.0 * torch.log10((k_t.mean(-1, keepdim=True) * 0.1).clamp(min=1e-7))
        )
    )
    return -0.691 + 10.0 * torch.log10(((k_t * gw).sum(-1) / (gw.sum(-1) + 1e-6)).clamp(min=1e-12))


@dataclass(frozen=True)
class GraphRegCache:
    """Precomputed hierarchy tensors used by graph regularization each step."""

    path_mat: torch.Tensor
    has_parent_mask: torch.Tensor
    direct_parent_pairs: tuple[tuple[int, int], ...]
    serial_ancestor_pairs: tuple[tuple[int, int], ...]
    burial_floor_mask: torch.Tensor
    sparse_fx_guard_mask: torch.Tensor


def build_graph_reg_cache(graph: Any) -> GraphRegCache:
    """Build immutable regularization index/mask cache from a `DiffMixGraph` instance."""
    dev = graph.dev
    dtype = graph.eq_block.dtype
    serial_ancestor_pairs = tuple(graph._serial_ancestor_pairs())
    direct_parent_pairs: list[tuple[int, int]] = []
    path_mat = torch.eye(graph.K, dtype=dtype, device=dev)
    has_parent_mask = torch.zeros(graph.K, dtype=dtype, device=dev)
    for ci_node, sp_node in enumerate(graph.specs):
        cur_p, seen_p = sp_node.parent_idx, {sp_node.track_idx}
        is_direct = True
        while cur_p is not None and cur_p in graph.idx_by_tid and cur_p not in seen_p:
            anc_i = graph.idx_by_tid[cur_p]
            path_mat[ci_node, anc_i] = 1.0
            has_parent_mask[ci_node] = 1.0
            if is_direct:
                direct_parent_pairs.append((anc_i, ci_node))
                is_direct = False
            seen_p.add(cur_p)
            cur_p = graph.specs[anc_i].parent_idx
    sparse_fx_guard_mask = torch.tensor(
        [
            1.0
            if (sp_n.track_idx in graph.sparse_quiet_tracks or sp_n.role in ("reverb", "sfx"))
            else 0.0
            for sp_n in graph.specs
        ],
        dtype=dtype,
        device=dev,
    )
    burial_floor_mask = torch.tensor(
        [
            1.0
            if (
                sp_n.role
                in (
                    "synth",
                    "pad",
                    "other",
                    "bass",
                    "bass_di",
                    "bass_amp",
                    "bass_distorted",
                    "bass_sub",
                    "sub",
                )
                and sp_n.track_idx not in graph.sparse_quiet_tracks
                and sp_n.role not in ("reverb", "sfx")
            )
            else 0.0
            for sp_n in graph.specs
        ],
        dtype=dtype,
        device=dev,
    )
    return GraphRegCache(
        path_mat=path_mat,
        has_parent_mask=has_parent_mask,
        direct_parent_pairs=tuple(direct_parent_pairs),
        serial_ancestor_pairs=serial_ancestor_pairs,
        burial_floor_mask=burial_floor_mask,
        sparse_fx_guard_mask=sparse_fx_guard_mask,
    )


def compute_graph_regularization(
    graph: Any,
    aux: Mapping[str, Any],
    batch_act_w: torch.Tensor,
    reg_cache: GraphRegCache,
) -> torch.Tensor:
    """Compute EQ, fader, pan, HPF/LPF, serial-ancestor, bus-FX, and master-rack regularization."""
    dev = graph.dev
    dtype = graph.eq_block.dtype
    eq_db_t = torch.clamp(graph.eq_block[:, 1:], -1.0, 1.0) * graph.eq_lim.unsqueeze(1)
    l_lpf_air = (
        0.85 * (batch_act_w * aux["p"]["lpf_g"]).mean()
        + 1.20
        * (
            batch_act_w * aux["p"]["lpf_g"] * F.relu((15000.0 - aux["p"]["f_lpf"]) / 3000.0).pow(2)
        ).mean()
    )
    df_t = graph.fader_db - graph.fader_center
    fader_reg_w = torch.maximum(batch_act_w, torch.full_like(batch_act_w, 0.25))
    l_fader_reg = (
        0.10 * (fader_reg_w * df_t.pow(2)).sum()
        + 0.55 * (fader_reg_w * F.relu(df_t.abs() - 3.0).pow(2)).sum()
    )
    cum_df = reg_cache.path_mat @ df_t
    if reg_cache.direct_parent_pairs:
        sb_fader_pen = torch.zeros((), dtype=dtype, device=dev)
        for a_i, d_i in reg_cache.direct_parent_pairs:
            sb_fader_pen = sb_fader_pen + 0.45 * F.relu(df_t[a_i] * df_t[d_i])
        sb_fader_pen = (
            sb_fader_pen
            + 3.50 * (reg_cache.has_parent_mask * F.relu(cum_df.abs() - 3.0).pow(2)).sum()
        )
        l_fader_reg = l_fader_reg + sb_fader_pen
    if float(reg_cache.burial_floor_mask.sum().item()) > 0.0:
        l_fader_reg = (
            l_fader_reg + 3.50 * (reg_cache.burial_floor_mask * F.relu(-cum_df - 2.5).pow(2)).sum()
        )
    if float(reg_cache.sparse_fx_guard_mask.sum().item()) > 0.0:
        l_fader_reg = (
            l_fader_reg
            + 1.20 * (reg_cache.sparse_fx_guard_mask * F.relu(cum_df - 1.5).pow(2)).sum()
        )
    l_reg = (
        1.25 * (batch_act_w * graph.eq_block[:, 1:].mean(dim=1).pow(2)).sum()
        + 0.08 * (batch_act_w.unsqueeze(1) * graph.eq_block[:, 1:].pow(2)).mean()
        + 2.50 * (batch_act_w.unsqueeze(1) * F.relu(eq_db_t.abs() - 3.2).pow(2)).sum()
        + l_fader_reg
        + 0.025 * (batch_act_w * (graph.pan_db * graph.pan_mask).pow(2)).mean()
        + 0.08 * (graph.pan_db * graph.pan_mask).sum().pow(2)
        + 0.12 * (batch_act_w * aux["p"]["hpf_g"]).mean()
        + l_lpf_air
    )
    if reg_cache.serial_ancestor_pairs:
        sb_pen = torch.zeros((), dtype=dtype, device=dev)
        for a_i, d_i in reg_cache.serial_ancestor_pairs:
            w_d = torch.clamp(batch_act_w[d_i], min=0.25)
            sb_pen = sb_pen + w_d * (
                F.relu(eq_db_t[a_i] * eq_db_t[d_i]).sum()
                + F.relu((eq_db_t[a_i] + eq_db_t[d_i]).abs() - 3.2).pow(2).sum()
            )
        # Sqrt-normalized by pair count (exact 1.50x at 6 bus->bus pairs) to prevent bus+leaf serial EQ stacking
        n_sp = max(1, len(reg_cache.serial_ancestor_pairs))
        l_reg = l_reg + (1.50 / math.sqrt(max(1.0, float(n_sp) / 6.0))) * sb_pen
    if graph.bus_fx:
        bfx_regs = [
            (p_t - p0).pow(2).sum()
            for k, m in graph.bus_fx.items()
            for p_t, p0 in zip(m.parameters(), graph._bus_fx_init.get(k, ()), strict=False)
            if p_t.requires_grad
        ]
        if bfx_regs:
            l_reg = l_reg + 0.25 * torch.stack(bfx_regs).sum()
    mp = aux.get("master_params") or {}
    if mp and "b01_35_db" in mp:
        svf_t = torch.stack([mp[nm] for nm in dmc._SVF10_NAMES], dim=-1)
        l_reg = l_reg + 0.015 * svf_t.pow(2).mean() + 0.10 * svf_t.mean().pow(2)
    if mp and "bb_clip_amt" in mp:
        l_reg = (
            l_reg
            + 4.00 * mp["bb_clip_amt"].pow(2)
            + 2.50 * ((100.0 - mp["ms_link_pct"]) / 45.0).pow(2)
        )
        if "input_drive_db" in mp:
            l_reg = l_reg + 1.50 * F.relu(mp["input_drive_db"] - 3.0).pow(2)
        if "opto_gr_cap_db" in mp:
            l_reg = l_reg + 0.50 * F.relu(mp["opto_gr_cap_db"] - 0.50).pow(2)
        if "mid_triode_pct" in mp and "side_pentode_pct" in mp:
            l_reg = l_reg + 0.80 * (
                (mp["mid_triode_pct"] / 6.0).pow(2) + (mp["side_pentode_pct"] / 2.5).pow(2)
            )
        if "unmask_tame_pct" in mp:
            l_reg = l_reg + 0.35 * (F.relu(mp["unmask_tame_pct"] - 32.0) / 20.0).pow(2)
        high_tilt = torch.zeros((), dtype=dtype, device=dev)
        if all(k_h in mp for k_h in ("b08_4k2_db", "b09_7k8_db", "b10_13k5_db")):
            high_tilt = high_tilt + (mp["b08_4k2_db"] + mp["b09_7k8_db"] + mp["b10_13k5_db"]) / 3.0
        if "mid_tilt_db" in mp:
            high_tilt = high_tilt + mp["mid_tilt_db"]
        if "unmask_bright_tilt_db" in mp:
            high_tilt = high_tilt + mp["unmask_bright_tilt_db"]
        if "side_air_4k_db" in mp:
            high_tilt = high_tilt + mp["side_air_4k_db"]
        l_reg = l_reg + 0.80 * F.relu(high_tilt - 2.5).pow(2)
    return l_reg


@torch.no_grad()
def apply_group_lasso_prox(
    graph: Any,
    *,
    lr: float,
    lam_eq: float = 0.22,
    lam_fader: float = 0.04,
    lam_pan: float = 0.025,
    lam_delay: float = 0.05,
    lam_room: float = 0.012,
    stem_scale: torch.Tensor | None = None,
    batch_active_frac: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Proximal group-lasso shrinkage across EQ blocks, LPF/HPF, faders, pan, delay, and room sends."""
    dev_e, dt_e = graph.eq_block.device, graph.eq_block.dtype
    if stem_scale is not None and batch_active_frac is not None:
        sc = (
            stem_scale.to(device=dev_e, dtype=dt_e).clamp(0.0, 1.0)
            * batch_active_frac.to(device=dev_e, dtype=dt_e).clamp(0.0, 1.0)
        ).clamp(0.0, 1.0)
    elif batch_active_frac is not None:
        sc = batch_active_frac.to(device=dev_e, dtype=dt_e).clamp(0.0, 1.0)
    elif stem_scale is not None:
        sc = stem_scale.to(device=dev_e, dtype=dt_e).clamp(0.0, 1.0)
    else:
        sc = graph.stem_reg_scale.to(device=dev_e, dtype=dt_e).clamp(0.0, 1.0)
    graph.eq_block.data[:, 0].clamp_(0.0, 1.0)
    graph.eq_block.data[:, 1:].clamp_(-1.0, 1.0)
    graph.eq_block.data.mul_(
        torch.clamp(
            1.0
            - (lr * lam_eq * sc.unsqueeze(1))
            / (torch.linalg.norm(graph.eq_block.data, dim=1, keepdim=True) + 1e-8),
            min=0.0,
        )
    )
    graph.lpf_gate.data.copy_(
        torch.clamp(graph.lpf_gate.data - lr * (0.5 * lam_eq) * sc, min=0.0, max=1.0)
        * (graph.eq_lim > 1e-4).to(graph.lpf_gate.dtype)
    )
    for param, lam, mask, lo_b, hi_b, ctr in (
        (graph.fader_db, lam_fader, None, graph.fader_lo, graph.fader_lim, graph.fader_center),
        (graph.pan_db, lam_pan, graph.pan_mask, -PAN_DB_LIMIT, PAN_DB_LIMIT, None),
        (graph.delay_ms, lam_delay, graph.delay_mask, -2.0, 2.0, None),
    ):
        delta = (param.data - ctr) if ctr is not None else param.data
        shrunk = torch.sign(delta) * torch.clamp(delta.abs() - lr * lam * sc, min=0.0)
        param.data.copy_((ctr + shrunk) if ctr is not None else shrunk)
        if mask is not None:
            param.data.mul_(mask)
        param.data.clamp_(lo_b, hi_b)
    graph.room_send.data.copy_(
        torch.minimum(
            torch.clamp(graph.room_send.data - lr * lam_room * sc, min=0.0), graph.room_send_cap
        )
        * graph.room_mask
    )
    active_eq = int((torch.linalg.norm(graph.eq_block.data[:, 1:], dim=1) > 1e-7).sum().item())
    return {
        "active_eq_blocks": active_eq,
        "pruned_eq_blocks": graph.K - active_eq,
        "pruned_pct": round(100.0 * (graph.K - active_eq) / graph.K, 1),
    }


@torch.no_grad()
def normalize_premaster_headroom(
    graph: Any,
    x: torch.Tensor,
    *,
    pre_gain: float = 1.0,
    loud_mask: torch.Tensor | None = None,
    residual_mix: torch.Tensor | None = None,
    phi_t: torch.Tensor | None = None,
    lm0: torch.Tensor | None = None,
    cf_has_aw: bool = False,
    max_peak_db: float = 5.5,
    min_loud_lufs_db: float | None = None,
    compensate_limiter_drive: bool = True,
) -> tuple[float, float | None]:
    """Ensure worst-window premaster peak stays `<= max_peak_db` dBFS by trimming root faders."""
    root_idxs = [
        i
        for i, sp in enumerate(graph.specs)
        if sp.parent_idx is None or sp.parent_idx not in graph.idx_by_tid
    ]
    if not root_idxs:
        return 0.0, None
    S = x.shape[1]

    def _sl(v, idx):
        return (
            v[idx]
            if (torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == S)
            else ([v[i] for i in idx] if (isinstance(v, (list, tuple)) and len(v) == S) else v)
        )

    lm_eff = (
        lm0
        if lm0 is not None
        else (loud_mask.to(graph.dev) if loud_mask is not None else torch.ones(S, device=graph.dev))
    )
    max_pm_pk_lin = 0.0
    pm_lus: list[torch.Tensor] = []
    for s0_pm in range(0, S, 4):
        s1_pm = min(S, s0_pm + 4)
        idx_pm = list(range(s0_pm, s1_pm))
        res_pm = (
            residual_mix[s0_pm:s1_pm].to(graph.dev)
            if torch.is_tensor(residual_mix)
            else residual_mix
        )
        lms_pm = _sl(loud_mask, idx_pm)
        cf_ov_pm = None
        if (
            graph.control_field is not None
            and phi_t is not None
            and S >= 2
            and hasattr(graph.control_field, "forward_deltas")
        ):
            cf_all_pm = (
                graph.control_field.forward_deltas(phi_t, active_weights=lm_eff)
                if cf_has_aw
                else graph.control_field.forward_deltas(phi_t)
            )
            cf_ov_pm = {ck: cv[idx_pm] for ck, cv in cf_all_pm.items()}
        pm_out = graph.forward(
            x[:, idx_pm].to(graph.dev),
            pre_gain=pre_gain,
            skip_master=True,
            loud_mask=lms_pm,
            residual_mix=res_pm,
            phi_8d=_sl(phi_t, idx_pm),
            active_weights=lms_pm,
            ctrl_mod_override=cf_ov_pm,
        )[0]
        max_pm_pk_lin = max(max_pm_pk_lin, float(pm_out.abs().amax().item()))
        pm_lus.append(differentiable_k_lufs(pm_out[0] if pm_out.ndim == 4 else pm_out, sr=graph.sr))
    max_pm_pk_db = 20.0 * math.log10(max(max_pm_pk_lin, 1e-6))
    peak_before_db = round(max_pm_pk_db, 3)
    loud_pm_lu = (
        float((torch.cat(pm_lus, dim=0) * lm_eff).sum().item() / lm_eff.sum().clamp(min=1.0).item())
        if pm_lus
        else -14.0
    )
    trim_db = 0.0
    if max_pm_pk_db > float(max_peak_db):
        trim_pm = float(max_peak_db) - max_pm_pk_db
        if min_loud_lufs_db is not None:
            max_allowed_trim = min(0.0, float(min_loud_lufs_db) - loud_pm_lu)
            trim_pm = max(trim_pm, max_allowed_trim)
        if trim_pm >= -0.05:
            return 0.0, peak_before_db
        for r_i in root_idxs:
            graph.fader_lo.data[r_i] = float(graph.fader_lo[r_i].item()) + trim_pm
            graph.fader_lim.data[r_i] = float(graph.fader_lim[r_i].item()) + trim_pm
            graph.fader_center.data[r_i] = float(graph.fader_center[r_i].item()) + trim_pm
            graph.fader_db.data[r_i] = float(graph.fader_db[r_i].item()) + trim_pm
        if (
            compensate_limiter_drive
            and hasattr(graph, "master_rack")
            and hasattr(graph.master_rack, "keys")
            and "input_drive_db" in graph.master_rack.keys
        ):
            mr = graph.master_rack
            i_d = mr.keys.index("input_drive_db")
            lo_d, hi_d = float(mr.lo[i_d].item()), float(mr.hi[i_d].item())
            cur_d = float(mr.decode()["input_drive_db"].item())
            # Keep >= 0.8 dB below upper rail so post-run limiter_drive_rail (5% margin) never trips
            tgt_d = max(lo_d + 0.5, min(hi_d - 0.8, cur_d - trim_pm))
            u_d = max(0.01, min(0.99, (tgt_d - lo_d) / max(hi_d - lo_d, 1e-6)))
            mr.raw_u.data[i_d] = math.log(u_d / (1.0 - u_d))
        trim_db = round(trim_pm, 3)
    return trim_db, peak_before_db
