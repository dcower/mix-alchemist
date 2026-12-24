"""Tier-2 optimization solvers for Alchemist 2.0 `DiffMixGraph`.

Implements:
- T2-1: 4-bucket ConFIG conflict-free multi-objective gradient solver + mono-PQ pan detach.
- T2-2: LookSAM-ASAM scale-invariant flatness perturbation + cautious full-batch L-BFGS-B polish.
- T2-3: 3-stage mixing-engineering curriculum schedule (macro balance -> stem sculpt -> master & arc).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

DEFAULT_BUCKET_ORDER: tuple[str, ...] = ("neural", "ref_spec", "stem_spatial", "human")
DEFAULT_BUCKET_PRIORITY: dict[str, float] = {
    "neural": 0.35,
    "ref_spec": 0.25,
    "stem_spatial": 0.25,
    "human": 0.15,
}

_FLOOR_KEYS: frozenset[str] = frozenset(
    {"physical_floors_all", "diff_int6_guard", "diff_clip_dist"}
)
_NEURAL_KEYS: frozenset[str] = frozenset(
    {"audiobox_pq", "audiobox_ce", "v2_lcb", "bt_v7", "s_cos", "dac_ood"}
)
_REF_SPEC_KEYS: frozenset[str] = frozenset(
    {"diff_era", "dual_geo_b9_ms5_multiref", "diff_micro_dyn"}
)
_STEM_SPATIAL_KEYS: frozenset[str] = frozenset(
    {
        "diff_ref_stem_match",
        "diff_stem_ref_dna",
        "diff_stereo_unmask",
        "diff_drum_kit_prior",
        "diff_macro_arc",
    }
)
_HUMAN_KEYS: frozenset[str] = frozenset({"user_pref_bt", "critique_all"})


def classify_loss_term_bucket(key: str) -> str:
    """Map a `DiffJudge` / `DiffMixGraph` loss term key into one of 4 ConFIG buckets or `'floor'`."""
    k = str(key).strip().lower()
    if k in _FLOOR_KEYS or "floor" in k or "int6" in k or "guard" in k or "clip_dist" in k:
        return "floor"
    if k in _NEURAL_KEYS:
        return "neural"
    if k in _REF_SPEC_KEYS:
        return "ref_spec"
    if k in _STEM_SPATIAL_KEYS:
        return "stem_spatial"
    if k in _HUMAN_KEYS:
        return "human"
    if any(tok in k for tok in ("pref", "critique", "human")):
        return "human"
    if any(tok in k for tok in ("stem", "stereo", "drum_kit", "macro_arc", "unmask")):
        return "stem_spatial"
    if any(tok in k for tok in ("audiobox", "bt_v", "v2_lcb", "s_cos", "dac", "ood", "neural")):
        return "neural"
    return "ref_spec"


def _flatten_grads(
    grads: Sequence[torch.Tensor | None],
    shapes: Sequence[torch.Size],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    parts = [
        g.detach().reshape(-1).to(device=device, dtype=dtype)
        if g is not None
        else torch.zeros(int(sh.numel()), device=device, dtype=dtype)
        for g, sh in zip(grads, shapes, strict=False)
    ]
    return torch.cat(parts, dim=0) if parts else torch.zeros(0, device=device, dtype=dtype)


def _unflatten_grads(vec: torch.Tensor, shapes: Sequence[torch.Size]) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    pos = 0
    for sh in shapes:
        n = int(sh.numel())
        out.append(vec[pos : pos + n].reshape(sh))
        pos += n
    return out


def detach_mono_pq_pan_grad(
    g_neural_pan: torch.Tensor | None,
    g_stem_spatial_pan: torch.Tensor | None,
    *,
    eps: float = 1e-12,
    zero_if_no_spatial: bool = False,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Project mono neural (16 kHz AudioBox PQ) `pan_db` grad orthogonal to `g_stem_spatial[pan_db]`.

    Prevents mono perceptual quality objectives from fighting stereo unmasking on panning.
    """
    if g_neural_pan is None:
        return None, {"applied": False, "reason": "no_neural_pan"}
    if g_stem_spatial_pan is None:
        if zero_if_no_spatial:
            return torch.zeros_like(g_neural_pan), {"applied": True, "mode": "zero_no_spatial"}
        return g_neural_pan, {"applied": False, "reason": "no_spatial_pan"}
    gn = g_neural_pan.detach().float().reshape(-1)
    gs = g_stem_spatial_pan.detach().float().reshape(-1)
    gs_sq = float(torch.dot(gs, gs).item())
    if not math.isfinite(gs_sq) or gs_sq <= eps:
        if zero_if_no_spatial:
            return torch.zeros_like(g_neural_pan), {
                "applied": True,
                "mode": "zero_inactive_spatial",
            }
        return g_neural_pan, {"applied": False, "reason": "spatial_zero"}
    gn_norm = float(torch.linalg.norm(gn).item())
    gs_norm = math.sqrt(gs_sq)
    dot_before = float(torch.dot(gn, gs).item())
    cos_before = dot_before / max(gn_norm * gs_norm, eps)
    proj = (dot_before / gs_sq) * gs
    gn_det = (
        (gn - proj)
        .reshape(g_neural_pan.shape)
        .to(device=g_neural_pan.device, dtype=g_neural_pan.dtype)
    )
    return gn_det, {
        "applied": True,
        "mode": "orthogonal",
        "cos_before": round(cos_before, 4),
        "neural_norm_before": round(gn_norm, 6),
        "neural_norm_after": round(float(torch.linalg.norm(gn_det.float()).item()), 6),
    }


def config_combine_buckets(
    bucket_grads: Mapping[str, torch.Tensor] | Sequence[torch.Tensor],
    weights: Mapping[str, float] | Sequence[float] | None = None,
    *,
    eps: float = 1e-12,
    reg: float = 1e-5,
    return_info: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    """Closed-form MxM Conflict-Free Inverse Gradient (ConFIG) solver (Liu et al., ICLR 2025).

    Normalizes active bucket gradients `u_i = g_i / (||g_i|| + eps)`, solves
    `(U^T U + reg * I) alpha = 1`, sets `g_u = U alpha / ||U alpha||`, and scales by
    `sum_i w_i * (g_i · g_u)` so `g* · g_i >= 0` across all active buckets.
    """
    if isinstance(bucket_grads, Mapping):
        names = list(bucket_grads.keys())
        grads_raw = [bucket_grads[k] for k in names]
        if weights is None:
            w_raw = [float(DEFAULT_BUCKET_PRIORITY.get(k, 1.0 / max(1, len(names)))) for k in names]
        elif isinstance(weights, Mapping):
            w_raw = [float(weights.get(k, DEFAULT_BUCKET_PRIORITY.get(k, 1.0))) for k in names]
        else:
            w_raw = [float(x) for x in weights]
    else:
        grads_raw = list(bucket_grads)
        names = [f"b{i}" for i in range(len(grads_raw))]
        if weights is None:
            w_raw = [1.0 / max(1, len(grads_raw))] * len(grads_raw)
        elif isinstance(weights, Mapping):
            w_raw = [float(weights.get(nm, 1.0)) for nm in names]
        else:
            w_raw = [float(x) for x in weights]

    if not grads_raw:
        raise ValueError("config_combine_buckets requires at least one bucket gradient tensor")

    ref_t = grads_raw[0]
    dev, dt, orig_shape = ref_t.device, ref_t.dtype, ref_t.shape
    d_len = int(ref_t.numel())

    active_names: list[str] = []
    active_vecs: list[torch.Tensor] = []
    active_norms: list[float] = []
    active_ws: list[float] = []
    for nm, g, w in zip(names, grads_raw, w_raw, strict=False):
        if g is None or g.numel() != d_len:
            continue
        gf = g.detach().reshape(-1).cpu().to(dtype=torch.float64)
        if not bool(torch.isfinite(gf).all().item()):
            continue
        nrm = float(torch.linalg.norm(gf).item())
        if nrm <= eps:
            continue
        active_names.append(nm)
        active_vecs.append(gf)
        active_norms.append(nrm)
        active_ws.append(max(0.0, float(w)))

    m_act = len(active_vecs)
    if m_act == 0:
        out_z = torch.zeros(orig_shape, device=dev, dtype=dt)
        info = {
            "mode": "empty",
            "active_buckets": [],
            "min_cos": 0.0,
            "cos_matrix": {},
            "scale": 0.0,
        }
        return (out_z, info) if return_info else out_z

    w_sum = sum(active_ws)
    norm_ws = [w / w_sum if w_sum > 0.0 else 1.0 / m_act for w in active_ws]

    if m_act == 1:
        out_1 = active_vecs[0].reshape(orig_shape).to(device=dev, dtype=dt)
        info = {
            "mode": "single",
            "active_buckets": active_names,
            "min_cos": 1.0,
            "cos_matrix": {active_names[0]: {active_names[0]: 1.0}},
            "scale": round(active_norms[0], 6),
        }
        return (out_1, info) if return_info else out_1

    # Stack normalized directions U: [D, M] in float64 on CPU for rock-solid small solve
    u_cols = [gv / (nrm + eps) for gv, nrm in zip(active_vecs, active_norms, strict=False)]
    U = torch.stack(u_cols, dim=1)  # [D, M]
    G = U.T @ U  # [M, M]
    eye_m = torch.eye(m_act, dtype=torch.float64)
    ones_m = torch.ones((m_act,), dtype=torch.float64)

    # Diagnostic pairwise cosine matrix
    cos_mat: dict[str, dict[str, float]] = {}
    for i, ni in enumerate(active_names):
        cos_mat[ni] = {nj: round(float(G[i, j].item()), 4) for j, nj in enumerate(active_names)}

    def _solve_dir(lam: float) -> tuple[torch.Tensor | None, float]:
        mat = G + lam * eye_m
        try:
            alpha = torch.linalg.solve(mat, ones_m)
        except RuntimeError:
            alpha = torch.linalg.pinv(mat) @ ones_m
        if not bool(torch.isfinite(alpha).all().item()):
            return None, 0.0
        v = U @ alpha
        v_norm = float(torch.linalg.norm(v).item())
        if not math.isfinite(v_norm) or v_norm <= 1e-10:
            return None, 0.0
        return v / v_norm, v_norm

    mode = "config"
    g_u, v_norm = _solve_dir(float(reg))
    if g_u is not None:
        dots_u = [float(torch.dot(g_u, u_i).item()) for u_i in u_cols]
        if min(dots_u) < -1e-7:
            # Retry with tighter Tikhonov regularization before fallback
            g_u2, v_norm2 = _solve_dir(1e-9)
            if g_u2 is not None and min(
                float(torch.dot(g_u2, u_i).item()) for u_i in u_cols
            ) >= min(dots_u):
                g_u, v_norm = g_u2, v_norm2
                dots_u = [float(torch.dot(g_u, u_i).item()) for u_i in u_cols]
        if min(dots_u) < -1e-6:
            # Exact degenerate opposition where no strictly positive cone exists -> safe zero fallback
            g_u = None
            mode = "degenerate_zero"

    if g_u is None:
        # Degenerate cancellation (e.g., exact u1 == -u2): zero guarantees g* · g_i == 0 >= 0
        out_deg = torch.zeros(orig_shape, device=dev, dtype=dt)
        info = {
            "mode": mode if mode != "config" else "degenerate_zero",
            "active_buckets": active_names,
            "min_cos": 0.0,
            "cos_matrix": cos_mat,
            "scale": 0.0,
        }
        return (out_deg, info) if return_info else out_deg

    # Scale by sum_i (m_act * w_i) * (g_i · g_u) so aligned M-bucket sum preserves 1:1 norm parity
    # with unscaled floor_reg (instead of shrinking objectives by 1/M relative to physical_floors_all).
    priority_ws = [float(m_act) * w_i for w_i in norm_ws]
    scale = sum(
        w_i * float(torch.dot(g_i, g_u).item())
        for w_i, g_i in zip(priority_ws, active_vecs, strict=False)
    )
    if not math.isfinite(scale) or scale <= 0.0:
        out_deg = torch.zeros(orig_shape, device=dev, dtype=dt)
        info = {
            "mode": "nonpos_scale_zero",
            "active_buckets": active_names,
            "min_cos": 0.0,
            "cos_matrix": cos_mat,
            "scale": 0.0,
        }
        return (out_deg, info) if return_info else out_deg

    g_star = (scale * g_u).reshape(orig_shape).to(device=dev, dtype=dt)
    dots_u_final = [float(torch.dot(g_u, u_i).item()) for u_i in u_cols]
    info = {
        "mode": mode,
        "active_buckets": active_names,
        "min_cos": round(min(dots_u_final), 4),
        "cos_matrix": cos_mat,
        "bucket_cos_with_step": {
            nm: round(dc, 4) for nm, dc in zip(active_names, dots_u_final, strict=False)
        },
        "scale": round(scale, 6),
        "v_norm": round(v_norm, 6),
    }
    return (g_star, info) if return_info else g_star


def apply_gradient_share_floor(
    g_term: torch.Tensor | None,
    ref_norm: float,
    *,
    min_share: float,
    max_boost: float = 8.0,
    eps: float = 1e-12,
) -> tuple[torch.Tensor | None, float]:
    """Boost an active non-zero term gradient toward `min_share * ref_norm`, capped at `max_boost`x.

    Returns `(scaled_grad, boost_factor)`. Strictly leaves `None` and zero/near-zero gradients untouched
    so inactive terms or numerical noise never amplify.
    """
    if g_term is None or not math.isfinite(float(ref_norm)) or float(ref_norm) <= eps:
        return g_term, 1.0
    if float(min_share) <= 0.0 or float(max_boost) <= 1.0:
        return g_term, 1.0
    t_norm = float(torch.linalg.norm(g_term.detach().float()).item())
    if not math.isfinite(t_norm) or t_norm <= eps:
        return g_term, 1.0
    target_norm = float(min_share) * float(ref_norm)
    if t_norm >= target_norm:
        return g_term, 1.0
    boost = min(float(max_boost), target_norm / t_norm)
    return g_term * boost, boost


def compute_asam_perturbation(
    params: Sequence[nn.Parameter],
    group_scales: Sequence[float] | Mapping[int, float] | float = 1.0,
    rho: float = 0.10,
    *,
    masks: Sequence[torch.Tensor | None] | None = None,
    eps: float = 1e-12,
) -> list[torch.Tensor | None]:
    """Compute scale-invariant ASAM ascent perturbation: `eps = rho * T^2 g / (||T g|| + eps)`.

    `T = diag(group_scales)` scales each parameter tensor to JND-normalized coordinates.
    """
    n = len(params)
    if n == 0 or rho <= 0.0:
        return [None] * n

    def _scale_of(i: int, p: nn.Parameter) -> float:
        if isinstance(group_scales, Mapping):
            return float(group_scales.get(id(p), group_scales.get(i, 1.0)))
        if isinstance(group_scales, Sequence) and not isinstance(group_scales, (str, bytes)):
            return float(group_scales[i]) if i < len(group_scales) else 1.0
        return float(group_scales)

    masked_grads: list[torch.Tensor | None] = []
    scales: list[float] = []
    tg_sq = 0.0
    for i, p in enumerate(params):
        g = p.grad
        if not p.requires_grad or g is None or not bool(torch.isfinite(g).all().item()):
            masked_grads.append(None)
            scales.append(0.0)
            continue
        sc = max(0.0, _scale_of(i, p))
        gm = g.detach()
        if masks is not None and i < len(masks) and masks[i] is not None:
            gm = gm * masks[i].to(device=gm.device, dtype=gm.dtype)
        masked_grads.append(gm)
        scales.append(sc)
        if sc > 0.0:
            gn_sq = float(gm.float().pow(2).sum().item())
            tg_sq += (sc * sc) * gn_sq

    norm_tg = math.sqrt(max(0.0, tg_sq))
    if not math.isfinite(norm_tg) or norm_tg <= eps:
        return [None] * n

    coef = float(rho) / (norm_tg + eps)
    perturbs: list[torch.Tensor | None] = []
    for gm, sc in zip(masked_grads, scales, strict=False):
        if gm is None or sc <= 0.0:
            perturbs.append(None)
        else:
            perturbs.append((coef * (sc * sc)) * gm)
    return perturbs


@torch.no_grad()
def apply_asam_perturbation(
    params: Sequence[nn.Parameter], perturbs: Sequence[torch.Tensor | None]
) -> None:
    """Add ASAM perturbation in-place."""
    for p, dp in zip(params, perturbs, strict=False):
        if dp is not None:
            p.data.add_(dp.to(device=p.device, dtype=p.dtype))


@torch.no_grad()
def restore_asam_perturbation(
    params: Sequence[nn.Parameter], perturbs: Sequence[torch.Tensor | None]
) -> None:
    """Subtract ASAM perturbation in-place (exact restore)."""
    for p, dp in zip(params, perturbs, strict=False):
        if dp is not None:
            p.data.sub_(dp.to(device=p.device, dtype=p.dtype))


class LookSAMState:
    """Tracks perpendicular sharpness direction `g_v` to run ASAM ascent every `k` steps."""

    def __init__(self, k: int = 2, alpha: float = 0.50, eps: float = 1e-12) -> None:
        self.k = max(1, int(k))
        self.alpha = float(alpha)
        self.eps = float(eps)
        self._gv: list[torch.Tensor | None] | None = None
        self._step_count: int = 0
        self.ascent_steps: int = 0
        self.reuse_steps: int = 0

    def should_ascent(self) -> bool:
        return (self._gv is None) or (self._step_count % self.k == 0)

    def record_ascent(
        self,
        g_base: Sequence[torch.Tensor | None],
        g_sharp: Sequence[torch.Tensor | None],
    ) -> None:
        """Compute and cache perpendicular sharpness residual `g_v = g_sharp - proj_{g_base}(g_sharp)`."""
        dot_sb = 0.0
        bb_sq = 0.0
        for gb, gs in zip(g_base, g_sharp, strict=False):
            if gb is None or gs is None:
                continue
            gbf = gb.detach().float()
            gsf = gs.detach().float()
            dot_sb += float((gsf * gbf).sum().item())
            bb_sq += float((gbf * gbf).sum().item())
        proj_c = dot_sb / (bb_sq + self.eps) if bb_sq > self.eps else 0.0
        gv_list: list[torch.Tensor | None] = []
        for gb, gs in zip(g_base, g_sharp, strict=False):
            if gs is None:
                gv_list.append(None)
            elif gb is None:
                gv_list.append(gs.detach().clone())
            else:
                gv_list.append((gs.detach() - proj_c * gb.detach()).clone())
        self._gv = gv_list
        self.ascent_steps += 1
        self._step_count += 1

    def apply_reused_sharpness(self, params: Sequence[nn.Parameter]) -> bool:
        """Blend cached perpendicular sharpness direction onto current base gradients."""
        if self._gv is None or len(self._gv) != len(params):
            return False
        gb_sq = 0.0
        gv_sq = 0.0
        for p, gv in zip(params, self._gv, strict=False):
            if p.grad is None or gv is None:
                continue
            gb_sq += float(p.grad.detach().float().pow(2).sum().item())
            gv_sq += float(gv.detach().float().pow(2).sum().item())
        if gv_sq <= self.eps or gb_sq <= self.eps:
            self._step_count += 1
            return False
        scale = self.alpha * math.sqrt(gb_sq / gv_sq)
        for p, gv in zip(params, self._gv, strict=False):
            if p.grad is not None and gv is not None:
                p.grad.add_(gv.to(device=p.grad.device, dtype=p.grad.dtype), alpha=scale)
        self.reuse_steps += 1
        self._step_count += 1
        return True


class CautiousLBFGSB:
    """Two-loop L-BFGS-B with cautious curvature update, box clamping, and Armijo line search.

    Designed for exact full-batch Phase-B/C polish where `s^T y > curv_eps * ||s|| * ||y||`
    guards Hessian approximation stability under piecewise-smooth DSP hinges.
    """

    def __init__(
        self,
        history_size: int = 8,
        *,
        c1: float = 1e-4,
        max_ls_evals: int = 2,
        curv_eps: float = 1e-8,
        max_step_norm: float | None = None,
        backtrack: float = 0.4,
    ) -> None:
        self.history_size = max(1, int(history_size))
        self.c1 = float(c1)
        self.max_ls_evals = max(1, int(max_ls_evals))
        self.curv_eps = float(curv_eps)
        self.max_step_norm = None if max_step_norm is None else float(max_step_norm)
        self.backtrack = float(backtrack)
        self._s: list[torch.Tensor] = []
        self._y: list[torch.Tensor] = []
        self._rho: list[float] = []
        self.accepted_pairs: int = 0
        self.skipped_pairs: int = 0

    def reset(self) -> None:
        self._s.clear()
        self._y.clear()
        self._rho.clear()

    @staticmethod
    def _clamp_box(
        x: torch.Tensor,
        lo: torch.Tensor | None,
        hi: torch.Tensor | None,
    ) -> torch.Tensor:
        out = x
        if lo is not None:
            out = torch.maximum(out, lo.to(device=out.device, dtype=out.dtype))
        if hi is not None:
            out = torch.minimum(out, hi.to(device=out.device, dtype=out.dtype))
        return out

    @staticmethod
    def _active_mask(
        x: torch.Tensor,
        g: torch.Tensor,
        lo: torch.Tensor | None,
        hi: torch.Tensor | None,
        mask: torch.Tensor | None,
        tol: float = 1e-7,
    ) -> torch.Tensor:
        m = (
            mask.to(device=x.device, dtype=torch.bool).clone()
            if mask is not None
            else torch.ones_like(x, dtype=torch.bool)
        )
        if lo is not None:
            lo_t = lo.to(device=x.device, dtype=x.dtype)
            m &= ~((x <= lo_t + tol) & (g > 0.0))
        if hi is not None:
            hi_t = hi.to(device=x.device, dtype=x.dtype)
            m &= ~((x >= hi_t - tol) & (g < 0.0))
        return m

    def direction(self, g: torch.Tensor, active_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Compute L-BFGS two-loop descent direction `d ≈ -H_k g` on free coordinates."""
        g_f = g.detach().cpu().to(dtype=torch.float64)
        if active_mask is not None:
            m_f = active_mask.detach().cpu().to(dtype=torch.float64)
            g_f = g_f * m_f
        else:
            m_f = None
        if float(torch.linalg.norm(g_f).item()) <= 1e-15:
            return torch.zeros_like(g)

        q = g_f.clone()
        k_len = len(self._s)
        alphas = [0.0] * k_len
        for i in range(k_len - 1, -1, -1):
            a_i = self._rho[i] * float(torch.dot(self._s[i], q).item())
            alphas[i] = a_i
            q = q - a_i * self._y[i]

        if k_len > 0:
            s_last = self._s[-1]
            y_last = self._y[-1]
            yy = float(torch.dot(y_last, y_last).item())
            sy = float(torch.dot(s_last, y_last).item())
            gamma = sy / yy if (yy > 1e-18 and sy > 0.0) else 1.0
            gamma = max(1e-6, min(1e6, gamma))
        else:
            gamma = 1.0

        r = gamma * q
        for i in range(k_len):
            beta = self._rho[i] * float(torch.dot(self._y[i], r).item())
            r = r + self._s[i] * (alphas[i] - beta)

        d = -r
        if m_f is not None:
            d = d * m_f

        # Guarantee strict descent on active subspace; else reset curvature buffer and fall back to -g
        if float(torch.dot(d, g_f).item()) >= -1e-16:
            self.reset()
            d = -g_f

        if self.max_step_norm is not None and self.max_step_norm > 0.0:
            dn = float(torch.linalg.norm(d).item())
            if dn > self.max_step_norm:
                d = d * (self.max_step_norm / dn)
        return d.to(device=g.device, dtype=g.dtype)

    def update(self, s: torch.Tensor, y: torch.Tensor, mask: torch.Tensor | None = None) -> bool:
        """Accept curvature pair `(s, y)` iff cautious check `s^T y > curv_eps * ||s|| ||y||` passes."""
        sf = s.detach().cpu().to(dtype=torch.float64)
        yf = y.detach().cpu().to(dtype=torch.float64)
        if mask is not None:
            mf = mask.detach().cpu().to(dtype=torch.float64)
            sf = sf * mf
            yf = yf * mf
        if not (bool(torch.isfinite(sf).all().item()) and bool(torch.isfinite(yf).all().item())):
            self.skipped_pairs += 1
            return False
        sn = float(torch.linalg.norm(sf).item())
        yn = float(torch.linalg.norm(yf).item())
        sy = float(torch.dot(sf, yf).item())
        if sn <= 1e-15 or yn <= 1e-15 or not math.isfinite(sy) or sy <= self.curv_eps * sn * yn:
            self.skipped_pairs += 1
            return False
        self._s.append(sf)
        self._y.append(yf)
        self._rho.append(1.0 / sy)
        if len(self._s) > self.history_size:
            self._s.pop(0)
            self._y.pop(0)
            self._rho.pop(0)
        self.accepted_pairs += 1
        return True

    def step(
        self,
        x: torch.Tensor,
        f_x: float,
        g_x: torch.Tensor,
        eval_fg: Callable[[torch.Tensor], tuple[float, torch.Tensor]],
        *,
        lo: torch.Tensor | None = None,
        hi: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, float, torch.Tensor, bool, int]:
        """Run one box-constrained Armijo backtracking L-BFGS-B step (max `max_ls_evals` evals)."""
        x_cur = self._clamp_box(x.detach(), lo, hi)
        act_m = self._active_mask(x_cur, g_x, lo, hi, mask)
        d = self.direction(g_x, active_mask=act_m)
        if float(torch.linalg.norm(d).item()) <= 1e-15:
            return x_cur, float(f_x), g_x.detach(), False, 0

        # Scale initial step gently when curvature history is still empty
        alpha = 1.0
        if not self._s:
            dn = float(torch.linalg.norm(d).item())
            if dn > 1.0:
                alpha = 1.0 / dn

        n_evals = 0
        for _ls in range(self.max_ls_evals):
            x_cand = x_cur + alpha * d
            if mask is not None:
                mk = mask.to(device=x_cur.device, dtype=torch.bool)
                x_cand = torch.where(mk, x_cand, x_cur)
            x_cand = self._clamp_box(x_cand, lo, hi)
            s_vec = x_cand - x_cur
            if float(torch.linalg.norm(s_vec).item()) <= 1e-14:
                alpha *= self.backtrack
                continue
            f_new, g_new = eval_fg(x_cand)
            n_evals += 1
            dir_deriv = float(
                torch.dot(g_x.detach().cpu().double(), s_vec.detach().cpu().double()).item()
            )
            if math.isfinite(f_new) and f_new <= float(f_x) + self.c1 * dir_deriv:
                y_vec = g_new.detach() - g_x.detach()
                self.update(s_vec, y_vec, mask=mask)
                return x_cand.detach(), float(f_new), g_new.detach(), True, n_evals
            alpha *= self.backtrack

        return x_cur, float(f_x), g_x.detach(), False, n_evals


@dataclass
class CurriculumStageSchedule:
    """3-stage mixing-engineering curriculum schedule (T2-3).

    - Stage 3.1 (`0..int(0.22*sa)-1`): Macro balance & geometry ONLY
      (`fader_db`, `pan_db`, `pol_theta`, `delay_ms`, `eq_block[:,0]` HPF, `master_rack.input_drive_db`).
    - Stage 3.2 (`int(0.22*sa)..sa-1`): Unlock EQ, freq shifts, bus FX, FDN/room, master rack at `0.25x` LR
      (`control_field` remains frozen).
    - Stage 3.3 (`sa..total_steps-1`): Unlock full master rack polish LR + zero-mean `control_field`.
    Auto-disabled cleanly when `total_steps < 12`.
    """

    total_steps: int
    sa: int
    min_total_steps: int = 12
    master_mid_lr_mult: float = 0.25
    s1_frac: float = 0.22
    enabled: bool = field(init=False)
    s1_end: int = field(init=False)

    def __post_init__(self) -> None:
        self.total_steps = max(1, int(self.total_steps))
        self.sa = max(1, int(self.sa))
        self.enabled = (self.total_steps >= int(self.min_total_steps)) and (self.sa >= 4)
        self.s1_end = max(1, int(self.s1_frac * self.sa)) if self.enabled else 0

    def stage_at(self, step: int) -> int:
        """Return curriculum stage `{1, 2, 3}` for optimization step index."""
        if not self.enabled:
            return 3
        s = int(step)
        if s < self.s1_end:
            return 1
        if s < self.sa:
            return 2
        return 3

    def master_lr_scale(self, step: int) -> float:
        """LR multiplier for `master_rack` parameters (full in 3.1 for drive / 3.3 polish, 0.25x in 3.2)."""
        st = self.stage_at(step)
        if st == 2:
            return float(self.master_mid_lr_mult)
        return 1.0

    def control_field_active(self, step: int) -> bool:
        return self.stage_at(step) >= 3

    @staticmethod
    def _master_drive_idx(graph: nn.Module) -> int | None:
        mr = getattr(graph, "master_rack", None)
        if mr is None:
            return None
        keys = getattr(mr, "keys", None)
        if keys is None or "input_drive_db" not in keys:
            return None
        return list(keys).index("input_drive_db")

    @torch.no_grad()
    def apply_grad_masks(self, graph: nn.Module, step: int) -> int:
        """Zero gradients on parameters frozen in the current curriculum stage. Returns active stage."""
        st = self.stage_at(step)
        if not self.enabled or st >= 3:
            return st

        drive_idx = self._master_drive_idx(graph) if st == 1 else None
        for nm, prm in graph.named_parameters():
            if prm.grad is None:
                continue
            if nm.startswith("control_field."):
                # Frozen in BOTH Stage 3.1 and Stage 3.2
                prm.grad.zero_()
                continue
            if st == 1:
                if nm in ("fader_db", "pan_db", "pol_theta", "delay_ms"):
                    continue
                if nm == "eq_block":
                    if prm.grad.ndim >= 2 and prm.grad.shape[1] > 1:
                        prm.grad[:, 1:].zero_()
                    continue
                if nm == "master_rack.raw_u" and drive_idx is not None:
                    g_drv = prm.grad[drive_idx].clone()
                    prm.grad.zero_()
                    prm.grad[drive_idx] = g_drv
                    continue
                # Freeze eq_freq_shift, lpf_gate, lpf_freq_shift, room_send, fdn_raw, edge_raw,
                # bus_fx.*, other master_rack/glue/mb params, deharsh_node, vst_nodes, cab_ir_simplex
                prm.grad.zero_()
        return st

    def is_param_allowed(self, name: str, step: int) -> bool:
        """Return True iff parameter tensor `name` has at least one trainable element at `step`."""
        st = self.stage_at(step)
        if not self.enabled or st >= 3:
            return True
        if name.startswith("control_field."):
            return False
        if st == 2:
            return True
        return name in (
            "fader_db",
            "pan_db",
            "pol_theta",
            "delay_ms",
            "eq_block",
            "master_rack.raw_u",
        )
