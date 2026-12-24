"""Optimizer state, param-groups, physical EMA, telemetry, and chunking helpers for DiffMixGraph."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from mix_alchemist.engine.bounded_param import bounded_sigmoid, inv_bounded_sigmoid
from mix_alchemist.engine.diff_bus_stage import CleanMasterRackV2
from mix_alchemist.engine.mix_graph_losses import PAN_DB_LIMIT, differentiable_k_lufs


@dataclass
class DiffMixResult:
    recipe_ops: list[dict[str, Any]]
    pruned_state: dict[str, Any]
    summary: dict[str, Any]
    diagnostics: dict[str, Any]
    target_crop_lufs: list[float] = field(default_factory=list)


def build_optimizer_param_groups(graph: Any, lr: float) -> list[dict[str, Any]]:
    """Partition trainable parameters into JND-equilibrated AdamW groups with per-group clip norms."""
    base_lr, seen = float(lr), set()
    buckets: dict[str, list[nn.Parameter]] = {
        k: []
        for k in (
            "fader",
            "eq_block",
            "eq_freq_lpf",
            "pan",
            "delay",
            "pol",
            "room_send",
            "control_field",
            "other",
        )
    }
    _key_map = {
        "fader_db": "fader",
        "eq_block": "eq_block",
        "eq_freq_shift": "eq_freq_lpf",
        "lpf_freq_shift": "eq_freq_lpf",
        "lpf_gate": "eq_freq_lpf",
        "pan_db": "pan",
        "delay_ms": "delay",
        "pol_theta": "pol",
        "room_send": "room_send",
    }
    for nm, prm in graph.named_parameters():
        if not prm.requires_grad or id(prm) in seen:
            continue
        seen.add(id(prm))
        buckets[
            "control_field" if nm.startswith("control_field.") else _key_map.get(nm, "other")
        ].append(prm)
    specs = (
        ("fader", 2.0, 0.0, 3.0),
        ("eq_block", 0.45, 0.0, 2.5),
        ("eq_freq_lpf", 0.55, 0.0, 2.0),
        ("pan", 1.8, 0.0, 2.5),
        ("delay", 0.10, 0.0, 1.5),
        ("pol", 1.5, 0.0, 2.0),
        ("room_send", 0.12, 0.0, 1.5),
        ("control_field", 0.06, 1e-2, 1.5),
        ("other", 0.80, 0.0, 3.0),
    )
    return [
        {
            "name": g,
            "params": buckets[g],
            "lr": base_lr * m,
            "lr_mult": m,
            "weight_decay": wd,
            "clip_norm": cn,
        }
        for g, m, wd, cn in specs
        if buckets[g]
    ]


def split_curriculum_master_group(
    graph: Any, p_groups: list[dict[str, Any]], lr: float
) -> list[dict[str, Any]]:
    """Split master rack parameters out of `other` with logit-space `lr_mult=1.6`."""
    master_ids = {
        id(p)
        for n, p in graph.named_parameters()
        if p.requires_grad and n.startswith(("master_rack.", "master_glue.", "master_mb."))
    }
    out: list[dict[str, Any]] = []
    for grp in p_groups:
        if grp.get("name") == "other" and master_ids:
            m_ps, o_ps = (
                [p for p in grp["params"] if id(p) in master_ids],
                [p for p in grp["params"] if id(p) not in master_ids],
            )
            if o_ps:
                out.append({**grp, "params": o_ps})
            if m_ps:
                out.append(
                    {
                        **grp,
                        "name": "master_rack",
                        "params": m_ps,
                        "lr_mult": 1.6,
                        "lr": float(lr) * 1.6,
                    }
                )
        else:
            out.append(grp)
    return out


@torch.no_grad()
def compute_stem_energy_weights(graph: Any, stems: torch.Tensor) -> torch.Tensor:
    """Compute per-node energy weights `rms_i^0.5` (bus energy aggregated bottom-up) for IMP."""
    if stems.ndim != 4 or stems.shape[0] != graph.K:
        return (graph.eq_lim > 1e-4).to(dtype=torch.float32, device=graph.dev)
    x_f, ch = stems.detach().float(), {i: [] for i in range(graph.K)}
    for i, sp in enumerate(graph.specs):
        if (
            sp.parent_idx is not None
            and sp.parent_idx in graph.idx_by_tid
            and graph.idx_by_tid[sp.parent_idx] != i
        ):
            ch[graph.idx_by_tid[sp.parent_idx]].append(i)
    node_ms = [float(x_f[i].pow(2).mean().item()) for i in range(graph.K)]
    agg_ms = {i: node_ms[i] for i in range(graph.K) if not ch[i]}
    pending = [i for i in range(graph.K) if i not in agg_ms]
    for _ in range(graph.K + 1):
        if not pending:
            break
        nxt = [b for b in pending if not all(c in agg_ms for c in ch[b])]
        for b in pending:
            if b not in nxt:
                agg_ms[b] = node_ms[b] + sum(agg_ms[c] for c in ch[b])
        if len(nxt) == len(pending):
            for b in nxt:
                agg_ms[b] = node_ms[b]
            break
        pending = nxt
    raw_w = torch.tensor(
        [math.sqrt(max(0.0, agg_ms.get(i, 0.0))) ** 0.5 for i in range(graph.K)],
        dtype=torch.float32,
        device=graph.dev,
    )
    elig = (graph.eq_lim > 1e-4) & (raw_w > 1e-5)
    return (
        torch.where(
            elig,
            (raw_w / max(float(raw_w[elig].mean().item()), 1e-6)).clamp(0.25, 3.0),
            torch.zeros_like(raw_w),
        )
        if bool(elig.any().item())
        else torch.zeros_like(raw_w)
    )


@torch.no_grad()
def zero_pruned_adam_state(
    graph: Any,
    opt: torch.optim.Optimizer,
    masks: Mapping[str, torch.Tensor],
    *,
    zero_hpf: bool = False,
) -> None:
    """Zero AdamW `exp_avg`/`exp_avg_sq` strictly on pruned entries."""

    def _mask(prm: nn.Parameter, m_t: torch.Tensor) -> None:
        if st := opt.state.get(prm):
            for sk in ("exp_avg", "exp_avg_sq"):
                if torch.is_tensor(buf := st.get(sk)):
                    buf.mul_(m_t.to(device=buf.device, dtype=buf.dtype))

    if "eq" in masks:
        eq_m = (
            masks["eq"]
            .to(device=graph.eq_block.device, dtype=graph.eq_block.dtype)
            .expand_as(graph.eq_block)
            .clone()
        )
        if zero_hpf:
            eq_m[:, 0] = 0.0
        _mask(graph.eq_block, eq_m)
    if zero_hpf and graph.lpf_gate in opt.state:
        _mask(graph.lpf_gate, torch.zeros_like(graph.lpf_gate))
    for k_m, prm in (
        ("fader", graph.fader_db),
        ("pan", graph.pan_db),
        ("delay", graph.delay_ms),
        ("room", graph.room_send),
    ):
        if k_m in masks:
            _mask(prm, masks[k_m])


def collect_bounded_raw_u_modules(graph: Any) -> dict[str, nn.Module]:
    return {
        mn: m
        for mn, m in graph.named_modules()
        if mn
        and hasattr(m, "raw_u")
        and torch.is_tensor(m.raw_u)
        and hasattr(m, "lo")
        and hasattr(m, "hi")
    }


@torch.no_grad()
def snapshot_physical_state(
    graph: Any, bounded_mods: Mapping[str, nn.Module] | None = None
) -> dict[str, torch.Tensor]:
    """Snapshot trainable parameters in decoded physical space (no logit Jensen bias)."""
    b_mods = bounded_mods if bounded_mods is not None else collect_bounded_raw_u_modules(graph)
    b_keys, snap = {f"{mn}.raw_u" for mn in b_mods}, {}
    for nm, prm in graph.named_parameters():
        if not prm.requires_grad or nm in ("pol_theta", "lpf_gate"):
            continue
        t = prm.detach().clone()
        snap[nm] = (
            bounded_sigmoid(
                t,
                b_mods[nm.rsplit(".", 1)[0]].lo.detach(),
                b_mods[nm.rsplit(".", 1)[0]].hi.detach(),
            )
            if nm in b_keys
            else (torch.sigmoid(t) if nm in ("fdn_raw", "edge_raw") else t)
        )
    return snap


@torch.no_grad()
def update_physical_ema(
    graph: Any,
    ema_phys: dict[str, torch.Tensor] | None,
    *,
    beta: float,
    bounded_mods: Mapping[str, nn.Module] | None = None,
) -> dict[str, torch.Tensor]:
    cur = snapshot_physical_state(graph, bounded_mods)
    if ema_phys is None:
        return cur
    b = float(beta)
    for k, v in cur.items():
        if k in ema_phys:
            ema_phys[k].mul_(b).add_(v, alpha=1.0 - b)
        else:
            ema_phys[k] = v
    return ema_phys


@torch.no_grad()
def apply_physical_ema(
    graph: Any,
    ema_phys: Mapping[str, torch.Tensor],
    *,
    masks: Mapping[str, torch.Tensor] | None = None,
    bounded_mods: Mapping[str, nn.Module] | None = None,
) -> None:
    """Write decoded physical-space EMA shadow back to module parameters."""
    b_mods = bounded_mods if bounded_mods is not None else collect_bounded_raw_u_modules(graph)
    b_keys, pmap = {f"{mn}.raw_u" for mn in b_mods}, dict(graph.named_parameters())
    for nm, phys_v in ema_phys.items():
        if (prm := pmap.get(nm)) is None:
            continue
        if nm in b_keys:
            mod = b_mods[nm.rsplit(".", 1)[0]]
            prm.data.copy_(
                inv_bounded_sigmoid(
                    phys_v.to(prm.device, torch.float32),
                    mod.lo.detach().to(prm.device),
                    mod.hi.detach().to(prm.device),
                    eps=1e-4,
                ).to(prm.dtype)
            )
        elif nm in ("fdn_raw", "edge_raw"):
            prm.data.copy_(torch.logit(phys_v.to(prm.device, prm.dtype).clamp(1e-4, 1.0 - 1e-4)))
        elif nm == "eq_block":
            prm.data[:, 1:].copy_(phys_v[:, 1:].to(prm.device, prm.dtype))
        else:
            prm.data.copy_(phys_v.to(prm.device, prm.dtype))
    if masks is not None:
        for nm_m, prm_m in (
            ("eq", graph.eq_block),
            ("pan", graph.pan_db),
            ("delay", graph.delay_ms),
            ("room", graph.room_send),
        ):
            prm_m.data.mul_(masks[nm_m])
        graph.fader_db.data.copy_(
            graph.fader_center + (graph.fader_db.data - graph.fader_center) * masks["fader"]
        )
        graph.fader_db.data.clamp_(graph.fader_lo, graph.fader_lim)
        graph.pan_db.data.clamp_(-PAN_DB_LIMIT, PAN_DB_LIMIT)


def aggregate_j_info(
    infos: Sequence[Mapping[str, Any]], weights: Sequence[float], *, device: torch.device
) -> dict[str, Any]:
    """Aggregate chunk-level judge metrics into full-song max/min/weighted-mean stats."""
    if not infos:
        return {}
    if len(infos) == 1:
        return dict(infos[0])
    out, w_sum, all_keys = {}, (sum(weights) or 1.0), set().union(*(inf.keys() for inf in infos))
    for k in all_keys:
        if k == "_loss_terms":
            lt_agg: dict[str, float] = {}
            for inf, w in zip(infos, weights, strict=False):
                if isinstance(raw_lt := inf.get("_loss_terms"), Mapping):
                    for tk, tv in raw_lt.items():
                        lt_agg[str(tk)] = lt_agg.get(str(tk), 0.0) + (w / w_sum) * (
                            float(tv.detach().mean().item()) if torch.is_tensor(tv) else float(tv)
                        )
            out["_loss_terms"] = {tk: torch.tensor(tv, device=device) for tk, tv in lt_agg.items()}
            continue
        pairs = [
            (w, float(inf[k].detach().mean().item()) if torch.is_tensor(inf[k]) else float(inf[k]))
            for inf, w in zip(infos, weights, strict=False)
            if k in inf and (torch.is_tensor(inf[k]) or isinstance(inf[k], (int, float)))
        ]
        if not pairs:
            continue
        fv, ws = [p[1] for p in pairs], [p[0] for p in pairs]
        out[k] = torch.tensor(
            max(fv)
            if k.startswith("max_")
            else (
                min(fv)
                if k.startswith("min_")
                else sum((w / (sum(ws) or 1.0)) * v for w, v in pairs)
            ),
            dtype=torch.float32,
            device=device,
        )
    return out


def build_stratified_full_chunks(
    S: int,
    b_micro: int,
    lm0: torch.Tensor,
    *,
    crop_lufs_0: Sequence[float] | Any | None = None,
    tgt_crop: torch.Tensor | None = None,
) -> list[list[int] | None]:
    """Disjoint full-song partition pairing quiet + climax windows so macro arc stays live."""
    if b_micro >= S:
        return [None]
    lm_l = lm0.detach().cpu().tolist()
    lu_r = (
        [float(v) for v in crop_lufs_0]
        if (crop_lufs_0 is not None and len(crop_lufs_0) == S)
        else (tgt_crop.detach().cpu().tolist() if tgt_crop is not None else [0.0] * S)
    )
    q_i, l_i, out = (
        sorted([i for i in range(S) if lm_l[i] < 0.5], key=lambda i: lu_r[i]),
        sorted([i for i in range(S) if lm_l[i] >= 0.5], key=lambda i: -lu_r[i]),
        [],
    )
    while q_i and l_i:
        ch = [q_i.pop(0)]
        while len(ch) < b_micro and l_i:
            ch.append(l_i.pop(0))
        while len(ch) < b_micro and q_i:
            ch.append(q_i.pop(0))
        out.append(sorted(ch))
    rem, lo, hi = l_i + q_i, 0, len(l_i) + len(q_i) - 1
    while lo <= hi:
        ch = []
        while len(ch) < b_micro and lo <= hi:
            ch.append(rem[lo])
            lo += 1
            if len(ch) < b_micro and lo <= hi:
                ch.append(rem[hi])
                hi -= 1
        out.append(sorted(ch))
    return out


def probe_gradient_telemetry(
    graph: Any,
    j_info_c: Mapping[str, Any],
    l_ref_c: torch.Tensor,
    l_st_c: torch.Tensor,
    l_reg_c: torch.Tensor,
    *,
    ref_stem_match_active: bool,
    stereo_loss_active: bool,
) -> dict[str, Any]:
    """Measure per-loss-term gradient norms across fader, EQ, pan, and full parameter vector."""
    probe = {
        str(tk): (tv.mean() if tv.ndim > 0 else tv)
        for tk, tv in (
            (j_info_c.get("_loss_terms") if isinstance(j_info_c, Mapping) else None) or {}
        ).items()
        if torch.is_tensor(tv)
    }
    if ref_stem_match_active:
        probe["diff_ref_stem_match"] = l_ref_c
    if stereo_loss_active:
        probe["diff_stereo_unmask"] = l_st_c
    probe["l_reg_prox"] = l_reg_c
    named_p = [(nm, prm) for nm, prm in graph.named_parameters() if prm.requires_grad]
    p_list, p_idx = [p for _, p in named_p], {nm: i for i, (nm, _) in enumerate(named_p)}
    step_terms: dict[str, dict[str, float]] = {}
    for tk, tv in probe.items():
        lv_f = float(tv.detach().item())
        if not tv.requires_grad:
            step_terms[tk] = {
                "loss": round(lv_f, 4),
                "total_norm": 0.0,
                "fader_norm": 0.0,
                "eq_norm": 0.0,
                "pan_norm": 0.0,
            }
            continue
        gs = torch.autograd.grad(tv, p_list, retain_graph=True, allow_unused=True)

        def pn(k, _gs=gs):
            return (
                0.0
                if ((pi := p_idx.get(k, -1)) < 0 or _gs[pi] is None)
                else float(_gs[pi].detach().float().norm().item())
            )

        tot = math.sqrt(
            max(
                0.0,
                sum(
                    float(g.detach().float().pow(2).sum().item())
                    for g in gs
                    if g is not None and torch.isfinite(g).all()
                ),
            )
        )
        step_terms[tk] = {
            "loss": round(lv_f, 4),
            "total_norm": round(tot, 4),
            "fader_norm": round(pn("fader_db"), 4),
            "eq_norm": round(pn("eq_block"), 4),
            "pan_norm": round(pn("pan_db"), 4),
        }
    tot_s, nf_s = (
        sum(v["total_norm"] for v in step_terms.values()),
        sum(v["total_norm"] for k, v in step_terms.items() if k != "physical_floors_all"),
    )
    for tk, d in step_terms.items():
        d["pct_total"] = round(100.0 * d["total_norm"] / max(tot_s, 1e-9), 2)
        d["pct_non_floor"] = (
            0.0
            if tk == "physical_floors_all"
            else round(100.0 * d["total_norm"] / max(nf_s, 1e-9), 2)
        )
    return {"terms": step_terms, "total_sum": round(tot_s, 4), "non_floor_sum": round(nf_s, 4)}


@torch.no_grad()
def auto_trim_premaster_lufs(
    graph: Any,
    x: torch.Tensor,
    *,
    pre_gain: float,
    residual_mix: torch.Tensor | None,
    lm0: torch.Tensor,
    tgt_lu_m: float,
    max_peak_db: float = 5.5,
) -> float:
    """Measure initial premaster LUFS + worst-window peak, trim hot roots, apply safety init, and seed drive."""
    if not isinstance(graph.master_rack, CleanMasterRackV2):
        return 0.0
    S = x.shape[1]

    def _pm_stats() -> tuple[float, float]:
        lus, max_pk_lin = [], 0.0
        for s0 in range(0, S, 4):
            s1 = min(S, s0 + 4)
            res_s = (
                residual_mix[s0:s1].to(graph.dev) if torch.is_tensor(residual_mix) else residual_mix
            )
            pm_s = graph.forward(
                x[:, s0:s1].to(graph.dev), pre_gain=pre_gain, skip_master=True, residual_mix=res_s
            )[0][0]
            lus.append(differentiable_k_lufs(pm_s, sr=graph.sr))
            max_pk_lin = max(max_pk_lin, float(pm_s.abs().amax().item()))
        lu = float((torch.cat(lus, dim=0) * lm0).sum().item() / lm0.sum().clamp(min=1.0).item())
        return lu, 20.0 * math.log10(max(max_pk_lin, 1e-6))

    trim_db = 0.0
    init_lu, init_pk_db = _pm_stats()
    roots = [
        i
        for i, sp in enumerate(graph.specs)
        if sp.parent_idx is None or sp.parent_idx not in graph.idx_by_tid
    ]
    lufs_excess = max(0.0, init_lu - (tgt_lu_m - 1.5))
    max_peak_trim = max(0.0, init_lu - (tgt_lu_m - 2.2))
    peak_excess = min(max(0.0, init_pk_db - float(max_peak_db)), max_peak_trim)
    excess = max(lufs_excess if lufs_excess > 1.0 else 0.0, peak_excess)
    if excess > 0.0 and roots:
        t_val = -min(15.0, float(excess))
        for r_i in roots:
            graph.fader_lo.data[r_i] = max(-22.0, float(graph.fader_lo[r_i].item()) + t_val)
            graph.fader_lim.data[r_i] = float(graph.fader_lim[r_i].item()) + t_val
            graph.fader_center.data[r_i] = graph.fader_db.data[r_i] = t_val
        trim_db = round(t_val, 3)
        init_lu, _ = _pm_stats()
    cold = {
        "mid_triode_pct": (14.0, 4.0),
        "side_pentode_pct": (4.5, 1.5),
        "sub_contrast_pct": (18.0, 8.0),
        "sub_gain_db": (0.45, 0.15),
    }
    dec0 = graph.master_rack.decode()
    if all((k in dec0 and abs(float(dec0[k].item()) - d) < 0.05) for k, (d, _) in cold.items()):
        for k, (_, c_v) in cold.items():
            idx = graph.master_rack.keys.index(k)
            lo_m, hi_m = float(graph.master_rack.lo[idx]), float(graph.master_rack.hi[idx])
            if hi_m > lo_m + 1e-6:
                u = max(0.01, min(0.99, (max(lo_m, min(hi_m, c_v)) - lo_m) / (hi_m - lo_m)))
                graph.master_rack.raw_u.data[idx] = math.log(u / (1.0 - u))
    i_d = graph.master_rack.keys.index("input_drive_db")
    lo_d, hi_d = float(graph.master_rack.lo[i_d]), float(graph.master_rack.hi[i_d])
    u_d = max(
        0.05,
        min(
            0.95,
            (max(lo_d + 0.5, min(hi_d - 0.5, tgt_lu_m - init_lu + 1.0)) - lo_d)
            / max(hi_d - lo_d, 1e-6),
        ),
    )
    graph.master_rack.raw_u.data[i_d] = math.log(u_d / (1.0 - u_d))
    return trim_db


def score_from_judge_metrics(
    lv_val: float, ji_agg: Mapping[str, Any], judge: Any | None, *, sc: int
) -> float:
    if not (sc > 0 and ji_agg):
        return lv_val
    dgtr_cap = (
        4.50 if (judge is not None and bool(getattr(judge, "dgtr_anchor_relaxed", False))) else 1.15
    )

    def _ji(k, d):
        return (
            float(ji_agg[k].detach().item())
            if (k in ji_agg and torch.is_tensor(ji_agg[k]))
            else (float(ji_agg[k]) if (k in ji_agg and isinstance(ji_agg[k], (int, float))) else d)
        )

    return lv_val + 100.0 * (
        max(0.0, _ji("max_kp5", 0.0) - 2.30)
        + max(0.0, _ji("max_dgtr", 0.0) - dgtr_cap)
        + max(0.0, -_ji("min_dms", 0.0) - 1.45)
        + max(0.0, -4.90 - _ji("min_msw", 0.0))
        + max(0.0, _ji("max_tp", -2.0) + 1.06)
    )
