"""Active-Subspace Constrained Multi-Fidelity GP Polish (SCBO, `<= 360 L`, pure NumPy + SciPy)."""

from __future__ import annotations

import copy
import json
import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy import linalg, optimize
from scipy.stats import qmc

from mix_alchemist.engine.dsp_plugin_spec import get_slider_val, set_slider_vals

_LOG = logging.getLogger(__name__)

PHYSICAL_BASIS_NAMES: tuple[str, ...] = (
    "drive_ceil",
    "tilt",
    "mid_scoop",
    "width_sub",
    "bus_bal",
    "dyn_punch",
)
STAGE3B_BUS_VOL_MAX_DELTA_DB: float = 0.50
_BUS_ROLES: tuple[str, ...] = ("guitars", "drums", "bass", "kick", "other", "vocals")
_RACK_TO_S3B: dict[str, str] = {
    "side_lmid_240_db": "el_s240",
    "mid_clar_550_db": "el_m550",
    "mid_pres_2k8_db": "el_m2k8",
    "side_air_4k_db": "el_s4k",
    "side_width_db": "el_width",
    "b01_35_db": "eq_35",
    "b02_70_db": "eq_70",
    "b03_140_db": "eq_140",
    "b04_280_db": "eq_280",
    "b05_560_db": "eq_560",
    "b06_1k1_db": "eq_1k1",
    "b07_2k2_db": "eq_2k2",
    "b08_4k2_db": "eq_4k2",
    "b09_7k8_db": "eq_7k8",
    "b10_13k5_db": "eq_13k5",
    "mid_tilt_db": "eq_mtilt",
    "side_air_tilt_db": "eq_stilt",
    "unmask_tame_pct": "um_tame",
    "unmask_recover_pct": "um_rec",
    "unmask_bright_tilt_db": "um_bright",
    "mid_triode_pct": "tb_mid",
    "side_pentode_pct": "tb_side",
    "side_deess_cut_db": "tb_deess",
    "cohesion_corr": "tb_coh",
    "max_side_tuck_db": "tb_tuck",
    "sub_contrast_pct": "sc_pct",
    "sub_gain_db": "sc_gain",
    "input_drive_db": "lim_drv",
    "opto_gr_cap_db": "lim_opto",
    "sub_shave_db": "lim_shave",
    "sust_rel_ms": "lim_srel",
}
_PHYS_AXES: tuple[dict[str, float], ...] = (
    {"lim_drv": 1.0, "lim_opto": 0.45, "lim_shave": 0.35, "lim_srel": -0.55, "sc_gain": 0.30},
    {
        "eq_35": -0.55,
        "eq_70": -0.50,
        "eq_140": -0.35,
        "eq_4k2": 0.55,
        "eq_7k8": 0.60,
        "eq_13k5": 0.50,
        "eq_mtilt": 0.65,
        "eq_stilt": 0.45,
        "um_bright": 0.45,
    },
    {
        "eq_280": -0.55,
        "eq_560": -0.65,
        "eq_1k1": -0.45,
        "eq_2k2": -0.75,
        "el_m550": -0.45,
        "el_m2k8": 0.50,
        "um_tame": 0.40,
        "um_rec": 0.40,
    },
    {
        "el_width": 0.85,
        "el_s240": 0.55,
        "el_s4k": 0.55,
        "eq_stilt": 0.50,
        "tb_coh": -0.45,
        "tb_tuck": -0.45,
        "sc_pct": -0.30,
        "eq_35": -0.25,
    },
    {
        "vol:guitars": 0.65,
        "vol:vocals": 0.55,
        "vol:drums": -0.55,
        "vol:kick": -0.45,
        "vol:bass": 0.40,
        "vol:other": -0.40,
        "eq_70": 0.20,
        "eq_2k2": 0.20,
    },
    {
        "um_rec": 0.65,
        "sc_pct": 0.65,
        "sc_gain": 0.45,
        "tb_mid": 0.45,
        "tb_side": 0.30,
        "tb_deess": 0.30,
        "lim_opto": -0.40,
        "lim_srel": 0.45,
        "eq_70": 0.35,
        "eq_4k2": 0.35,
    },
)
# (role_hint, js_path, slider_key, lo, hi, sigma) — resolved via DSP_PLUGIN_SPECS
_BUS_FX_SPEC: dict[str, tuple[str, str, str, float, float, float]] = {
    "bfx:gtr_ms:s_pres": ("guitars", "alchemist/banded_ms_stage", "s_pres", -3.5, 2.0, 0.45),
    "bfx:gtr_ms:s_air": ("guitars", "alchemist/banded_ms_stage", "s_air", -4.0, 1.5, 0.45),
    "bfx:gtr_ms:wide_trim": ("guitars", "alchemist/banded_ms_stage", "wide_trim", -1.5, 1.5, 0.28),
    "bfx:gtr_ms:wide_mpres": (
        "guitars",
        "alchemist/banded_ms_stage",
        "wide_mpres",
        -1.5,
        1.5,
        0.30,
    ),
    "bfx:dr_glue:thresh": ("drums", "alchemist/vca_glue_clip", "thresh_db", -28.0, -6.0, 1.5),
    "bfx:dr_glue:ratio": ("drums", "alchemist/vca_glue_clip", "ratio", 1.0, 8.0, 0.45),
    "bfx:dr_glue:par_mix": ("drums", "alchemist/vca_glue_clip", "par_mix_pct", 0.0, 55.0, 4.5),
    "bfx:dr_glue:sat_pct": ("drums", "alchemist/vca_glue_clip", "sat_pct", 0.0, 40.0, 3.5),
    "bfx:ba_pult:pb_db": ("bass", "alchemist/kick_bass_apf_pultec", "pb_db", 0.0, 3.2, 0.38),
    "bfx:ba_pult:pc_db": ("bass", "alchemist/kick_bass_apf_pultec", "pc_db", 0.0, 2.8, 0.35),
    "bfx:ba_pult:mf_db": ("bass", "alchemist/kick_bass_apf_pultec", "mf_db", -28.0, -10.0, 1.4),
    "bfx:deharsh:thresh": ("deharsh", "alchemist/spectral_deharsh", "thresh_db", 2.2, 5.5, 0.40),
    "bfx:deharsh:max_cut": ("deharsh", "alchemist/spectral_deharsh", "max_cut_db", 1.2, 5.2, 0.55),
    "bfx:deharsh:strength": ("deharsh", "alchemist/spectral_deharsh", "strength", 0.30, 1.20, 0.14),
}
_EXT_AXES: tuple[dict[str, float], ...] = (
    {
        "bfx:gtr_ms:s_pres": 0.65,
        "bfx:gtr_ms:s_air": 0.55,
        "bfx:gtr_ms:wide_trim": 0.45,
        "bfx:gtr_ms:wide_mpres": -0.35,
    },
    {
        "bfx:dr_glue:thresh": -0.60,
        "bfx:dr_glue:ratio": 0.50,
        "bfx:dr_glue:par_mix": 0.60,
        "bfx:dr_glue:sat_pct": 0.45,
    },
    {"bfx:ba_pult:pb_db": 0.65, "bfx:ba_pult:pc_db": 0.55, "bfx:ba_pult:mf_db": 0.45},
    {"bfx:deharsh:thresh": -0.50, "bfx:deharsh:max_cut": 0.65, "bfx:deharsh:strength": 0.55},
    {"eq_140": 0.60, "eq_280": -0.60, "eq_560": 0.40, "vol:bass": 0.45, "vol:guitars": -0.35},
    {
        "vol:drums": 0.55,
        "vol:kick": 0.45,
        "eq_70": 0.35,
        "eq_4k2": -0.30,
        "bfx:dr_glue:par_mix": 0.35,
    },
)
_TORCH_BFX_MAP: tuple[tuple[str, str, Mapping[str, str]], ...] = (
    (
        "drum_glue_clip",
        "raw_u",
        {
            "thresh_db": "bfx:dr_glue:thresh",
            "ratio": "bfx:dr_glue:ratio",
            "par_mix": "bfx:dr_glue:par_mix",
            "sat_pct": "bfx:dr_glue:sat_pct",
        },
    ),
    (
        "bass_pultec",
        "raw_u",
        {"pb_db": "bfx:ba_pult:pb_db", "pc_db": "bfx:ba_pult:pc_db", "mf_db": "bfx:ba_pult:mf_db"},
    ),
)
_GTR_MS_RAW_IDX: tuple[tuple[int, str], ...] = (
    (3, "bfx:gtr_ms:s_pres"),
    (4, "bfx:gtr_ms:s_air"),
    (5, "bfx:gtr_ms:wide_trim"),
    (8, "bfx:gtr_ms:wide_mpres"),
)
_DEHARSH_KEY_MAP: dict[str, str] = {
    "thresh_db": "bfx:deharsh:thresh",
    "max_cut_db": "bfx:deharsh:max_cut",
    "strength": "bfx:deharsh:strength",
}


@dataclass(frozen=True)
class SubspaceBasis:
    """Orthonormal song-adaptive active subspace mapping `z in R^d` to bounded REAPER parameter deltas."""

    dim: int
    param_names: tuple[str, ...]
    basis: np.ndarray
    scales: np.ndarray
    bounds_lo: np.ndarray
    bounds_hi: np.ndarray
    source: str
    singular_values: tuple[float, ...]
    axis_labels: tuple[str, ...]
    fallback_error: str | None = None


def _canonical_param_table(
    role_tracks: Mapping[str, int | None] | None = None, *, include_bus_fx: bool = False
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, np.ndarray]:
    from mix_alchemist.engine.stage3b_polish import _MASTER_SPEC, MASTER_DIMS_31

    names = [k for k, _ in MASTER_DIMS_31]
    scales = [float(sig) for _, sig in MASTER_DIMS_31]
    lo = [float(_MASTER_SPEC[k][2]) for k in names]
    hi = [float(_MASTER_SPEC[k][3]) for k in names]
    rt = role_tracks or {}
    for rk in _BUS_ROLES:
        if role_tracks is None or rt.get(rk) is not None:
            names.append(f"vol:{rk}")
            scales.append(0.12)
            lo.append(-STAGE3B_BUS_VOL_MAX_DELTA_DB)
            hi.append(STAGE3B_BUS_VOL_MAX_DELTA_DB)
    if include_bus_fx:
        for bk, (_, _, _, blo, bhi, bsig) in _BUS_FX_SPEC.items():
            names.append(bk)
            scales.append(float(bsig))
            lo.append(float(blo))
            hi.append(float(bhi))
    return (
        tuple(names),
        np.asarray(scales, dtype=np.float64),
        np.asarray(lo, dtype=np.float64),
        np.asarray(hi, dtype=np.float64),
    )


def _orthonormal_complete(cols: np.ndarray, fallback: np.ndarray, d: int) -> np.ndarray:
    D, out = fallback.shape[0], []
    for mat in (cols, fallback):
        for j in range(mat.shape[1]):
            if len(out) >= d:
                break
            v = mat[:, j].astype(np.float64, copy=True)
            for q in out:
                v -= float(np.dot(q, v)) * q
            if (nrm := float(np.linalg.norm(v))) > 1e-7:
                out.append(v / nrm)
    while len(out) < d:
        e = np.zeros(D, dtype=np.float64)
        e[len(out) % D] = 1.0
        for q in out:
            e -= float(np.dot(q, e)) * q
        out.append(e / max(float(np.linalg.norm(e)), 1e-12))
    return np.stack(out[:d], axis=1)


def build_physical_fallback_subspace(
    param_names: Sequence[str],
    scales: np.ndarray,
    bounds_lo: np.ndarray,
    bounds_hi: np.ndarray,
    d: int = 6,
) -> SubspaceBasis:
    """Song-agnostic physical orthonormal fallback (6-axis classic or extended `d=10..12` with core bus FX)."""
    idx, D, k = (
        {nm: i for i, nm in enumerate(param_names)},
        len(param_names),
        min(max(1, int(d)), len(param_names)),
    )
    axes = _PHYS_AXES + (_EXT_AXES if k > 6 else ())
    raw = np.zeros((D, len(axes)), dtype=np.float64)
    for j, ax in enumerate(axes):
        for nm, w in ax.items():
            if nm in idx:
                raw[idx[nm], j] = float(w)
    B = _orthonormal_complete(raw, np.eye(D, dtype=np.float64), k)
    labels = (
        PHYSICAL_BASIS_NAMES[:k]
        if k <= 6
        else PHYSICAL_BASIS_NAMES + tuple(f"ext_{i}" for i in range(6, k))
    )
    src = "physical_fallback_6d" if k <= 6 else f"physical_fallback_{k}d"
    return SubspaceBasis(
        k,
        tuple(param_names),
        B,
        np.asarray(scales, dtype=np.float64),
        np.asarray(bounds_lo, dtype=np.float64),
        np.asarray(bounds_hi, dtype=np.float64),
        src,
        tuple([1.0] * k),
        labels,
    )


def _parse_traj_rows(traj_deltas: Any, idx_map: Mapping[str, int], D: int) -> list[np.ndarray]:
    if traj_deltas is None:
        return []
    out: list[np.ndarray] = []
    if isinstance(traj_deltas, Mapping):
        v = np.zeros(D, dtype=np.float64)
        for nm, dv in traj_deltas.items():
            if nm in idx_map and np.isfinite(float(dv)):
                v[idx_map[nm]] = float(dv)
        if (rn := float(np.linalg.norm(v))) > 1e-8:
            out.append(v / rn)
        return out
    arr = np.atleast_2d(np.asarray(traj_deltas, dtype=np.float64))
    for r in arr:
        v = np.zeros(D, dtype=np.float64)
        m = min(D, r.size)
        v[:m] = np.where(np.isfinite(r[:m]), r[:m], 0.0)
        if (rn := float(np.linalg.norm(v))) > 1e-8:
            out.append(v / rn)
    return out


def extract_jacobian_active_subspace(
    graph: Any = None,
    judge: Any = None,
    stems: Any = None,
    d: int = 6,
    *,
    role_tracks: Mapping[str, int | None] | None = None,
    extra_kwargs: Mapping[str, Any] | None = None,
    max_windows: int = 4,
    include_bus_fx: bool | None = None,
    traj_deltas: Any = None,
) -> SubspaceBasis:
    """Extract `d`-dim active subspace from `(DiffMixGraph, DiffJudge)` Jacobian + optional bus FX & Phase-B `traj_deltas`."""
    use_bfx = (int(d) >= 10) if include_bus_fx is None else bool(include_bus_fx)
    names, scales, lo, hi = _canonical_param_table(role_tracks, include_bus_fx=use_bfx)
    fb = build_physical_fallback_subspace(names, scales, lo, hi, d=d)
    idx_map = {nm: i for i, nm in enumerate(names)}
    t_rows = _parse_traj_rows(traj_deltas, idx_map, len(names))
    if graph is None or judge is None or stems is None:
        if not t_rows:
            return fb
        _, sv, Vt = np.linalg.svd(np.stack(t_rows, axis=0), full_matrices=False)
        B = _orthonormal_complete(Vt[: min(fb.dim, Vt.shape[0])].T, fb.basis, fb.dim)
        sv_out = tuple(round(float(x), 4) for x in sv[: fb.dim]) + (0.0,) * max(0, fb.dim - len(sv))
        return SubspaceBasis(
            fb.dim,
            names,
            B,
            scales,
            lo,
            hi,
            "trajectory_subspace",
            sv_out,
            tuple(f"tas_{i}" for i in range(fb.dim)),
        )
    try:
        import torch

        rack = getattr(graph, "master_rack", None)
        if rack is None or not hasattr(rack, "raw_u") or not hasattr(rack, "keys"):
            return fb
        ex = dict(extra_kwargs or {})
        dev = rack.raw_u.device
        cap = max(1, int(max_windows))
        st_in = stems if torch.is_tensor(stems) else torch.as_tensor(stems, dtype=torch.float32)
        if st_in.ndim == 4 and st_in.shape[1] > cap:
            st_in = st_in[:, :cap]
        st_in = st_in.to(dev)
        lm, rm = ex.get("loud_mask"), ex.get("residual_mix")
        if lm is not None and torch.is_tensor(lm):
            if lm.ndim >= 1 and lm.shape[0] > st_in.shape[1]:
                lm = lm[: st_in.shape[1]]
            lm = lm.to(dev)
        if rm is not None and torch.is_tensor(rm):
            if rm.ndim >= 3 and rm.shape[0] > st_in.shape[1]:
                rm = rm[: st_in.shape[1]]
            rm = rm.to(dev)
        y_mix, _ = graph.forward(
            st_in,
            pre_gain=float(ex.get("pre_gain", 1.0)),
            skip_master=False,
            loud_mask=lm,
            residual_mix=rm,
        )
        phys = judge.extract_physical(y_mix) if hasattr(judge, "extract_physical") else {}
        j_out, j_info = judge(y_mix, step=0)
        heads: list[torch.Tensor] = [j_out.mean()]
        for src in (j_info, phys):
            for hk in (
                "pq",
                "bt7",
                "era",
                "lufs",
                "plr_db",
                "corr_sub_150hz",
                "ms_ratio_db",
                "nr95_rate",
            ):
                if (
                    hk in src
                    and torch.is_tensor(src[hk])
                    and src[hk].requires_grad
                    and len(heads) < 8
                ):
                    heads.append(src[hk].float().mean())
        fader_p, specs = getattr(graph, "fader_db", None), getattr(graph, "specs", ())
        req_params: list[torch.Tensor] = [rack.raw_u]
        meta: list[tuple[str, Any]] = [("rack", None)]
        if fader_p is not None and fader_p.requires_grad:
            req_params.append(fader_p)
            meta.append(("fader", None))
        if use_bfx:
            bfx = getattr(graph, "bus_fx", None) or {}
            if (
                "gtr_ms_stage" in bfx
                and getattr(bfx["gtr_ms_stage"], "raw", None) is not None
                and bfx["gtr_ms_stage"].raw.requires_grad
            ):
                req_params.append(bfx["gtr_ms_stage"].raw)
                meta.append(("gtr_ms", None))
            for mkey, p_attr, kmap in _TORCH_BFX_MAP:
                mod = (
                    bfx.get(mkey)
                    if isinstance(bfx, Mapping) or hasattr(bfx, "get")
                    else (bfx.get(mkey, None))
                )
                if mod is not None and hasattr(mod, p_attr) and getattr(mod, p_attr).requires_grad:
                    req_params.append(getattr(mod, p_attr))
                    meta.append(("bfx_k", (getattr(mod, "keys", ()), kmap)))
            s_node = getattr(graph, "deharsh_node", None)
            if s_node is not None and hasattr(s_node, "raw_u") and s_node.raw_u.requires_grad:
                req_params.append(s_node.raw_u)
                meta.append(("bfx_k", (getattr(s_node, "keys", ()), _DEHARSH_KEY_MAP)))
        rows: list[np.ndarray] = []
        for hi_i, h in enumerate(heads):
            gs = torch.autograd.grad(
                h, req_params, retain_graph=(hi_i + 1 < len(heads)), allow_unused=True
            )
            row = np.zeros(len(names), dtype=np.float64)
            for (kind, info), g_t in zip(meta, gs, strict=False):
                if g_t is None:
                    continue
                ga = g_t.detach().cpu().numpy().reshape(-1)
                if kind == "rack":
                    for ri, rk in enumerate(rack.keys):
                        if (
                            (sk := _RACK_TO_S3B.get(str(rk))) in idx_map
                            and ri < len(ga)
                            and np.isfinite(ga[ri])
                        ):
                            row[idx_map[sk]] = float(ga[ri])
                elif kind == "fader":
                    for si, sp in enumerate(specs):
                        rs = str(getattr(sp, "role", "")).lower()
                        bk = (
                            "guitars"
                            if ("gtr" in rs or "guitar" in rs)
                            else ("drums" if "drum" in rs else ("vocals" if "voc" in rs else rs))
                        )
                        if f"vol:{bk}" in idx_map and si < len(ga) and np.isfinite(ga[si]):
                            row[idx_map[f"vol:{bk}"]] += float(ga[si])
                elif kind == "gtr_ms":
                    for gi, nm_t in _GTR_MS_RAW_IDX:
                        if nm_t in idx_map and gi < len(ga) and np.isfinite(ga[gi]):
                            row[idx_map[nm_t]] = float(ga[gi])
                elif kind == "bfx_k":
                    mkeys, kmap = info
                    for ki, mk in enumerate(mkeys):
                        if (
                            (nm_t := kmap.get(str(mk))) in idx_map
                            and ki < len(ga)
                            and np.isfinite(ga[ki])
                        ):
                            row[idx_map[nm_t]] = float(ga[ki])
            if (rn := float(np.linalg.norm(row))) > 1e-8:
                rows.append(row / rn)
        del st_in, lm, rm, y_mix, phys, j_out, j_info, heads
        if dev.type == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        all_rows = rows + t_rows
        if not all_rows:
            return fb
        _, sv, Vt = np.linalg.svd(np.stack(all_rows, axis=0), full_matrices=False)
        B = _orthonormal_complete(Vt[: min(fb.dim, Vt.shape[0])].T, fb.basis, fb.dim)
        sv_out = tuple(round(float(x), 4) for x in sv[: fb.dim]) + (0.0,) * max(0, fb.dim - len(sv))
        src_tag = (
            "jacobian_traj_subspace"
            if (rows and t_rows)
            else ("jacobian_active_subspace" if rows else "trajectory_subspace")
        )
        return SubspaceBasis(
            fb.dim,
            names,
            B,
            scales,
            lo,
            hi,
            src_tag,
            sv_out,
            tuple(f"jas_{i}" for i in range(fb.dim)),
        )
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        _LOG.warning(
            "Jacobian active subspace extraction failed (%s); falling back to physical basis", exc
        )
        return replace(fb, fallback_error=f"{type(exc).__name__}: {exc}")


def apply_global_premaster_trim(
    base_ops: Sequence[Mapping[str, Any]],
    role_tracks: Mapping[str, int | None],
    trim_db: float,
    *,
    lim_drv_delta: float = 0.0,
    safe_limiter: bool = True,
) -> list[dict[str, Any]]:
    """Apply an equal premaster trim across all core buses (preserving relative balance/dGtr, 0 new ops)."""
    from mix_alchemist.engine.stage3b_polish import _apply_bus_delta

    bus_tids = sorted({int(t) for k in _BUS_ROLES if (t := role_tracks.get(k)) is not None})
    delta: dict[str, Any] = {
        "vol": {t: float(trim_db) for t in bus_tids},
        "safe_limiter": safe_limiter,
    }
    if abs(float(lim_drv_delta)) > 1e-6:
        delta["master"] = {"lim_drv": float(lim_drv_delta)}
    return _apply_bus_delta(base_ops, delta)


def build_kp3_relaxation_ops(
    base_ops: Sequence[Mapping[str, Any]],
    role_tracks: Mapping[str, int | None],
    excess_db: float,
    *,
    safe_limiter: bool = True,
) -> list[dict[str, Any]]:
    """Explicit compressor & bus-ducking relaxation when `kp3 > kp3_lim - 0.08` (strictly 0 new ops)."""
    from mix_alchemist.engine.stage3b_polish import _apply_bus_delta

    ex = float(np.clip(excess_db, 0.05, 1.5))
    m_delta = {
        "lim_opto": -min(1.4, 0.55 + 0.9 * ex),
        "lim_srel": min(50.0, 22.0 + 30.0 * ex),
        "lim_drv": -min(0.75, 0.25 + 0.45 * ex),
        "sc_pct": -min(20.0, 8.0 + 14.0 * ex),
    }
    v_delta: dict[int, float] = {}
    if (ki := role_tracks.get("kick")) is not None:
        v_delta[int(ki)] = -min(0.65, 0.30 + 0.45 * ex)
    ops = _apply_bus_delta(
        base_ops, {"master": m_delta, "vol": v_delta, "safe_limiter": safe_limiter}
    )
    scale = float(np.clip(1.0 - 0.45 * min(1.0, ex + 0.35), 0.30, 0.70))
    for o in ops:
        if o.get("op") != "insert_jsfx":
            continue
        jp = str(o.get("js_path", "")).lower()
        sl = list(o.get("sliders") or [])
        if (
            "sub_pocket_sc" in jp
            and (cur := get_slider_val("alchemist/sub_pocket_sc", sl, "max_duck_db")) is not None
        ):
            set_slider_vals(o, {"max_duck_db": round(max(0.0, cur * scale), 4)})
        elif (
            "dyn_punch_deharsh" in jp
            and (cur := get_slider_val("alchemist/dyn_punch_deharsh", sl, "low_punch_db"))
            is not None
        ):
            set_slider_vals(o, {"low_punch_db": round(max(0.0, cur * scale), 4)})
        elif (
            "shell_authority_bus" in jp
            and (cur_a := get_slider_val("alchemist/shell_authority_bus", sl, "attack_snap_db"))
            is not None
        ):
            cur_b = get_slider_val("alchemist/shell_authority_bus", sl, "body_190_db")
            upd = {"attack_snap_db": round(max(0.0, cur_a * scale), 4)}
            if cur_b is not None:
                upd["body_190_db"] = round(max(0.0, cur_b * scale), 4)
            set_slider_vals(o, upd)
    return ops


def build_int6_safety_ops(
    base_ops: Sequence[Mapping[str, Any]],
    role_tracks: Mapping[str, int | None],
    *,
    hot_excess_db: float = 0.0,
    deep: bool = False,
    preserve_sub_mono: bool = False,
) -> list[dict[str, Any]]:
    """Explicit ceiling / sub_shave / opto_gr / drive / link safety move when `Int6_crit > 0` (0 new ops)."""
    from mix_alchemist.engine.stage3b_polish import _apply_bus_delta

    drv_pull = (
        0.0
        if hot_excess_db <= -0.25
        else -min(
            3.5, max(1.4 if not deep else 2.0, float(hot_excess_db) + (1.2 if not deep else 1.8))
        )
    )
    m_delta: dict[str, float] = {
        "lim_drv": drv_pull,
        "lim_shave": -0.10,
        "lim_opto": -1.0 if hot_excess_db <= -0.25 else -2.2,
        "lim_ceil": -0.28,
        "lim_srel": 35.0,
    }
    if deep:
        m_delta.update(
            {
                "um_tame": -35.0,
                "um_rec": -22.0,
                "tb_tuck": -2.2,
                "tb_coh": -0.22,
                "tb_mid": -12.0,
                "sc_pct": -20.0,
            }
        )
    ops = _apply_bus_delta(base_ops, {"master": m_delta, "safe_limiter": True})
    drv_cap = 4.0 if hot_excess_db <= -0.25 else (2.5 if deep else 3.2)
    for o in ops:
        op_t, tr = o.get("op"), int(o.get("track", -1)) if o.get("track") is not None else -1
        if op_t == "insert_jsfx":
            jp, sl = str(o.get("js_path", "")).lower(), list(o.get("sliders") or [])
            if tr == 0 and "adaptive_" in jp and len(sl) >= 7:
                upd_lim = {
                    "input_drive_db": round(
                        min(
                            float(
                                get_slider_val(
                                    "alchemist/adaptive_dual_limiter", sl, "input_drive_db", 0.0
                                )
                                or 0.0
                            ),
                            drv_cap,
                        ),
                        4,
                    ),
                    "opto_gr_cap_db": 0.35,
                    "sub_shave_db": 0.0,
                    "chan_link_pct": 100.0,
                    "tp_ceiling_db": -1.32,
                }
                if len(sl) >= 9:
                    upd_lim["bb_clip_amt"] = 0.0
                if len(sl) >= 10:
                    upd_lim["ms_link_pct"] = 100.0
                set_slider_vals(o, upd_lim)
            elif (
                deep
                and (not preserve_sub_mono)
                and tr == 0
                and "elliptical_ms" in jp
                and len(sl) >= 2
            ):
                set_slider_vals(
                    o,
                    {
                        "ellip_mono_pct": round(
                            min(
                                float(
                                    get_slider_val(
                                        "alchemist/elliptical_ms_eq", sl, "ellip_mono_pct", 42.0
                                    )
                                    or 42.0
                                ),
                                42.0,
                            ),
                            2,
                        )
                    },
                )
            elif deep and tr == 0 and "ms_tube_side_sculpt" in jp and len(sl) >= 3:
                set_slider_vals(
                    o, {"mid_triode_pct": 0.0, "mid_even_bias_pct": 0.0, "side_pentode_pct": 0.0}
                )
            elif deep and tr > 0:
                if "stem_trim_align" in jp and len(sl) >= 3:
                    set_slider_vals(o, {"bal_db": 0.0, "delay_ms": 0.0})
                elif "band_loudness_shaper" in jp and len(sl) >= 9:
                    set_slider_vals(
                        o,
                        {
                            "in_drive_db": 0.0,
                            "curve": 0.0,
                            "eff_lo_pct": 0.0,
                            "eff_mid_pct": 0.0,
                            "eff_hi_pct": 0.0,
                            "out_trim_db": 0.0,
                        },
                    )
                elif "band_loudness_shaper" in jp and len(sl) >= 5:
                    set_slider_vals(o, {"eff_lo_pct": 0.0, "eff_mid_pct": 0.0, "eff_hi_pct": 0.0})
                elif "sub_pocket_sc" in jp and len(sl) >= 7:
                    set_slider_vals(
                        o, {"max_duck_db": 0.0, "warmth_pct": 0.0, "sub_mono_force": 0.0}
                    )
                elif "dyn_punch_deharsh" in jp and len(sl) >= 8:
                    set_slider_vals(
                        o,
                        {
                            "low_punch_db": 0.0,
                            "snap_db": 0.0,
                            "wet_pct": 0.0,
                            **({"sustain_db": 0.0} if len(sl) >= 9 else {}),
                        },
                    )
                elif "sub_contour" in jp and len(sl) >= 10:
                    set_slider_vals(
                        o, {"sub_contrast_pct": 0.0, "sub_gain_db": 0.0, "mix_pct": 0.0}
                    )
                elif "sub_lfo_stabilizer" in jp and len(sl) >= 12:
                    set_slider_vals(
                        o,
                        {
                            "sub_mono_pct": 0.0,
                            "stab_amt_pct": 0.0,
                            "sub_trim_db": 0.0,
                            "sub_dom_gate_db": 0.0,
                        },
                    )
                elif "kick_bass_apf_pultec" in jp and len(sl) >= 8:
                    set_slider_vals(
                        o, {"phase_lock_mode": 0.0, "pb_db": 0.0, "harm_2f_weight": 0.0}
                    )
                elif "vca_glue_clip" in jp and len(sl) >= 8:
                    set_slider_vals(
                        o, {"ratio": 1.0, "par_mix_pct": 0.0, "sat_pct": 0.0, "clip_ceil_db": 0.5}
                    )
                elif "split_band_bass" in jp and len(sl) >= 8:
                    set_slider_vals(
                        o,
                        {
                            "sub_ratio": 1.0,
                            "grit_pct": 0.0,
                            "clank_db": 0.0,
                            "mud_max_db": 0.0,
                            "balance_db": 0.0,
                        },
                    )
                elif "mb4_lr4_dyn" in jp and sl:
                    set_slider_vals(o, {"wet_mix_pct": 0.0})
                elif "console_bus_sat" in jp and sl:
                    set_slider_vals(o, {"wet_pct": 0.0})
                elif "hf_air_exciter" in jp and sl:
                    set_slider_vals(o, {"air_blend_pct": 0.0})
        elif deep and op_t == "set_track_vol" and tr > 0 and o.get("vol_db") is not None:
            o["vol_db"] = round(float(o["vol_db"]) * 0.40, 3)
        elif deep and op_t == "insert_reaeq" and tr > 0:
            is_bass_tr = ("bass" in str(o.get("custom_name", "")).lower()) or (
                role_tracks.get("bass") is not None and tr == int(role_tracks["bass"])
            )
            for b in o.get("bands") or ():
                btype = str(b.get("type", "")).upper()
                if btype == "HPF" and (is_bass_tr or float(b.get("freq_hz", 0.0)) >= 35.0):
                    b["enabled"] = False
                elif btype != "HPF":
                    b["gain_db"] = round(float(b.get("gain_db", 0.0)) * 0.45, 2)
    return ops


def build_lufs_target_ops(
    base_ops: Sequence[Mapping[str, Any]],
    lufs_cur: float,
    target_lufs: float,
    *,
    safe_limiter: bool = True,
) -> list[dict[str, Any]]:
    """Direct limiter-drive trim nudging mix loudness cleanly into `target_lufs ± 0.25 dB` (0 new ops)."""
    from mix_alchemist.engine.stage3b_polish import apply_master_vec

    shift = float(np.clip(float(target_lufs) - float(lufs_cur), -2.5, 2.5))
    return apply_master_vec(base_ops, {"lim_drv": shift}, safe_limiter=safe_limiter)


def decode_latent_to_ops(
    base_ops: Sequence[Mapping[str, Any]],
    z: np.ndarray,
    basis: SubspaceBasis,
    role_tracks: Mapping[str, int | None],
    *,
    safe_limiter: bool = True,
    master_only: bool = False,
    scale_mult: float = 4.2,
) -> list[dict[str, Any]]:
    """Map latent vector `z in R^d` into strictly bounded REAPER slider, bus-vol & optional bus-FX ops (0 new ops)."""
    from mix_alchemist.engine.stage3b_polish import _apply_bus_delta

    zv = np.asarray(z, dtype=np.float64).reshape(-1)
    if zv.size == 0 or float(np.max(np.abs(zv))) < 1e-9:
        return _apply_bus_delta(base_ops, {"safe_limiter": safe_limiter})
    raw_d = basis.basis @ zv[: basis.dim]
    delta = float(scale_mult) * basis.scales * np.tanh(raw_d * 1.35)
    m_vec: dict[str, float] = {}
    v_vec: dict[int, float] = {}
    bfx_vec: list[tuple[str, float]] = []
    for nm, dv in zip(basis.param_names, delta, strict=False):
        if abs(float(dv)) < 1e-6:
            continue
        if nm.startswith("vol:"):
            if not master_only and (tid := role_tracks.get(nm[4:])) is not None:
                v_vec[int(tid)] = float(
                    np.clip(float(dv), -STAGE3B_BUS_VOL_MAX_DELTA_DB, STAGE3B_BUS_VOL_MAX_DELTA_DB)
                )
        elif nm.startswith("bfx:"):
            if not master_only:
                bfx_vec.append((nm, float(dv)))
        else:
            m_vec[nm] = float(dv)
    ops = _apply_bus_delta(base_ops, {"master": m_vec, "vol": v_vec, "safe_limiter": safe_limiter})
    if bfx_vec:
        for nm, dv in bfx_vec:
            r_hint, jp_spec, skey, blo, bhi, _ = _BUS_FX_SPEC[nm]
            tid = role_tracks.get(r_hint) or (
                role_tracks.get("guitars") if r_hint == "deharsh" else None
            )
            op = next(
                (
                    o
                    for o in ops
                    if o.get("op") == "insert_jsfx"
                    and int(o.get("track", -1)) > 0
                    and jp_spec == str(o.get("js_path", "")).lower()
                    and (tid is None or int(o.get("track", -1)) == int(tid))
                ),
                None,
            )
            if (
                op is not None
                and (cur := get_slider_val(jp_spec, op.get("sliders"), skey)) is not None
            ):
                set_slider_vals(op, {skey: round(float(np.clip(cur + dv, blo, bhi)), 4)})
    return ops


class Matern52ARDGP:
    """Fast pure-NumPy/SciPy Matérn-5/2 GP with LogNormal MAP hyperpriors (isotropic for small `n`, ARD once `n >= max(12, 2d+2)`)."""

    def __init__(self, jitter: float = 1e-6) -> None:
        self.jitter, self.X, self.y_mean, self.y_std = float(jitter), None, 0.0, 1.0
        self.ls, self.sf2, self.sn2, self.L, self.alpha, self.is_const, self.is_isotropic = (
            np.ones(1),
            1.0,
            1e-3,
            None,
            None,
            True,
            True,
        )

    @staticmethod
    def _kmat(
        X1: np.ndarray, X2: np.ndarray, ls: np.ndarray, sf2: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        diff = (X1[:, None, :] - X2[None, :, :]) / np.maximum(ls, 1e-4)[None, None, :]
        r2 = np.sum(diff * diff, axis=-1)
        s = math.sqrt(5.0) * np.sqrt(np.maximum(r2, 0.0) + 1e-18)
        es = np.exp(-s)
        return sf2 * (1.0 + s + (5.0 / 3.0) * r2) * es, (1.0 + s) * es, diff

    def _cholesky(self, K: np.ndarray) -> np.ndarray:
        n = K.shape[0]
        for j in (self.jitter, 1e-5, 1e-4, 1e-3, 1e-2):
            try:
                return linalg.cholesky(K + j * np.eye(n), lower=True, check_finite=False)
            except linalg.LinAlgError:  # noqa: PERF203
                continue
        return linalg.cholesky(K + 0.1 * np.eye(n), lower=True, check_finite=False)

    def fit(self, X: np.ndarray, y: np.ndarray, *, maxiter: int = 25) -> Matern52ARDGP:
        Xa, ya = (
            np.atleast_2d(np.asarray(X, dtype=np.float64)),
            np.asarray(y, dtype=np.float64).reshape(-1),
        )
        n, d = Xa.shape
        self.X = Xa.copy()
        self.y_mean = float(np.mean(ya)) if n else 0.0
        self.y_std = float(np.std(ya)) if n > 1 else 0.0
        if n < 2 or self.y_std < 1e-8:
            self.is_const, self.is_isotropic, self.ls, self.sf2, self.sn2, self.L, self.alpha = (
                True,
                True,
                np.ones(d),
                1.0,
                1e-2,
                None,
                None,
            )
            return self
        self.is_const, iso = False, bool(n < max(12, 2 * d + 2))
        self.is_isotropic = iso
        yn = (ya - self.y_mean) / self.y_std
        k_ls, ls_sig2, sn_mu, sn_sig2 = (1 if iso else d), 0.75**2, -3.5, 1.0**2
        x0 = np.concatenate([np.zeros(k_ls), [0.0, math.log(0.03)]])
        bnds = [(-2.2, 2.2)] * k_ls + [(-2.5, 2.5), (-7.0, -0.5)]

        def _nlml_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
            th_ls, th_sf, th_sn = th[:k_ls], float(th[k_ls]), float(th[k_ls + 1])
            ls, sf2, sn2 = (
                (np.full(d, math.exp(float(th_ls[0]))) if iso else np.exp(th_ls)),
                math.exp(th_sf),
                math.exp(th_sn),
            )
            Ks, e1, diff = self._kmat(Xa, Xa, ls, sf2)
            L = self._cholesky(Ks + (sn2 + self.jitter) * np.eye(n))
            alp = linalg.cho_solve((L, True), yn, check_finite=False)
            W = np.outer(alp, alp) - linalg.cho_solve((L, True), np.eye(n), check_finite=False)
            p_ls = 0.5 * float(np.sum((th_ls**2) / ls_sig2))
            p_sn = 0.5 * ((th_sn - sn_mu) ** 2) / sn_sig2
            nlml = (
                0.5 * float(np.dot(yn, alp))
                + float(np.sum(np.log(np.diag(L))))
                + 0.5 * n * math.log(2.0 * math.pi)
                + p_ls
                + p_sn
            )
            g = np.empty(k_ls + 2, dtype=np.float64)
            c = (5.0 / 3.0) * sf2 * e1 * W
            if iso:
                g[0] = (
                    -0.5 * float(np.sum(c * np.sum(diff * diff, axis=-1)))
                    + float(th_ls[0]) / ls_sig2
                )
            else:
                for j in range(d):
                    g[j] = (
                        -0.5 * float(np.sum(c * (diff[:, :, j] ** 2))) + float(th_ls[j]) / ls_sig2
                    )
            g[k_ls], g[k_ls + 1] = (
                -0.5 * float(np.sum(W * Ks)),
                -0.5 * sn2 * float(np.trace(W)) + (th_sn - sn_mu) / sn_sig2,
            )
            return nlml, g

        res = optimize.minimize(
            _nlml_grad,
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=bnds,
            options={"maxiter": int(maxiter)},
        )
        th = res.x if np.all(np.isfinite(res.x)) else x0
        self.ls = np.full(d, math.exp(float(th[0]))) if iso else np.exp(th[:d])
        self.sf2, self.sn2 = math.exp(float(th[k_ls])), math.exp(float(th[k_ls + 1]))
        Ks, _, _ = self._kmat(Xa, Xa, self.ls, self.sf2)
        self.L = self._cholesky(Ks + (self.sn2 + self.jitter) * np.eye(n))
        self.alpha = linalg.cho_solve((self.L, True), yn, check_finite=False)
        return self

    def predict(
        self, X_test: np.ndarray, *, return_cov: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        Xt = np.atleast_2d(np.asarray(X_test, dtype=np.float64))
        m = Xt.shape[0]
        if self.is_const or self.X is None or self.L is None or self.alpha is None:
            mu = np.full(m, self.y_mean, dtype=np.float64)
            return (
                (mu, np.eye(m) * 1e-4) if return_cov else (mu, np.full(m, 1e-2, dtype=np.float64))
            )
        Ks, _, _ = self._kmat(Xt, self.X, self.ls, self.sf2)
        mu = self.y_mean + self.y_std * (Ks @ self.alpha)
        V = linalg.solve_triangular(self.L, Ks.T, lower=True, check_finite=False)
        if not return_cov:
            return mu, self.y_std * np.sqrt(np.maximum(self.sf2 - np.sum(V * V, axis=0), 1e-10))
        Ktt, _, _ = self._kmat(Xt, Xt, self.ls, self.sf2)
        cov = (self.y_std**2) * (Ktt - V.T @ V)
        return mu, 0.5 * (cov + cov.T)

    def sample_posterior(
        self, X_cand: np.ndarray, n_samples: int, rng: np.random.Generator
    ) -> np.ndarray:
        mu, cov = self.predict(X_cand, return_cov=True)
        m = mu.shape[0]
        return mu[None, :] + (
            rng.standard_normal((int(n_samples), m)) @ self._cholesky(cov + 1e-6 * np.eye(m)).T
        )


class MultiFidelityResidualGP:
    """2-Fidelity residual GP: `f(z) = f_DSP(z) + GP(f_neural(z) - f_DSP(z))`."""

    def __init__(self) -> None:
        self.gp_dsp, self.gp_resid, self.resid_active = Matern52ARDGP(), Matern52ARDGP(), False

    def fit(
        self,
        Z_dsp: np.ndarray,
        y_dsp: np.ndarray,
        Z_neural: np.ndarray | None = None,
        y_neural: np.ndarray | None = None,
        y_dsp_at_neural: np.ndarray | None = None,
    ) -> MultiFidelityResidualGP:
        self.gp_dsp.fit(Z_dsp, y_dsp)
        self.resid_active = False
        if (
            Z_neural is not None
            and y_neural is not None
            and y_dsp_at_neural is not None
            and len(Z_neural) >= 3
        ):
            self.gp_resid.fit(
                Z_neural,
                np.asarray(y_neural, dtype=np.float64)
                - np.asarray(y_dsp_at_neural, dtype=np.float64),
            )
            self.resid_active = True
        return self

    def predict(self, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu, sd = self.gp_dsp.predict(Z)
        if not self.resid_active:
            return mu, sd
        mr, sr = self.gp_resid.predict(Z)
        return mu + mr, np.sqrt(sd * sd + sr * sr)

    def sample_posterior(
        self, Z: np.ndarray, n_samples: int, rng: np.random.Generator
    ) -> np.ndarray:
        s = self.gp_dsp.sample_posterior(Z, n_samples, rng)
        return s + self.gp_resid.sample_posterior(Z, n_samples, rng) if self.resid_active else s


def extract_constraint_margins(
    entry: Mapping[str, Any],
    *,
    target_lufs: float,
    ms_floor: float,
    ms_ceil: float,
    plr_min: float,
    sub_min: float,
    sub_808_heavy: bool = False,
    kp3_lim: float = 2.55,
    lufs_offset: float = 0.0,
) -> np.ndarray:
    """Return 6 smooth constraint margins `c <= 0` (strict `kp3 <= kp3_lim - 0.08`, LUFS target accuracy, pre-cliff + `Int6` hurdle)."""
    clips, tp, sub = (
        float(entry.get("clips", 0)),
        float(entry.get("tp", -1.5)),
        float(entry.get("sub", 0.95)),
    )
    ms, max_ms, lufs, max_lufs, plr = (
        float(entry.get("ms", -4.5)),
        float(entry.get("max_ms", -4.5)),
        float(entry.get("lufs", target_lufs)),
        float(entry.get("max_lufs", target_lufs)),
        float(entry.get("plr", 10.5)),
    )
    kp3, kp3_margin = float(entry.get("kp3", 1.5)), float(kp3_lim) - 0.08
    c_kp3 = max(
        kp3 - kp3_margin,
        float(entry.get("kp3_25ms_delta", 0.0)) - 0.25,
        float(entry.get("kp3_hp160_delta", 0.0)) - 0.55,
    )
    if entry.get("kp3_pass") is False and c_kp3 <= 0.0:
        c_kp3 = 0.05
    i6_tot, i6_crit = float(entry.get("int6_total", 0)), float(entry.get("int6_crit", 0))
    sc_v, bs, ap = (
        float(entry.get("sub_clip_flags", 0)) * (0.0 if sub_808_heavy else 1.0),
        float(entry.get("bass_sat_flags", 0)),
        float(entry.get("asym_pin_flags", 0)),
    )
    pre_cliff = 1.2 * max(0.0, tp - (-1.20)) + 0.35 * max(0.0, (plr_min + 0.3) - plr)
    c_hurdle = (
        math.log1p(max(0.0, i6_tot + 0.5 * ap + 0.5 * bs))
        + 2.0 * i6_crit
        + 1.5 * sc_v
        + 3.0 * (1.0 if clips > 0 else 0.0)
        + pre_cliff
        - 0.55
    )
    max_lu_cap = float(target_lufs) + 1.50 + max(0.0, float(lufs_offset))
    c_lufs_plr = max(
        lufs - (target_lufs + 0.35),
        (target_lufs - 0.45) - lufs,
        max_lufs - max_lu_cap,
        plr_min - plr,
    )
    return np.asarray(
        [
            (tp + 1.02) + 3.0 * (clips > 0),
            (sub_min + 0.01) - sub,
            max(ms_floor - ms, ms - ms_ceil, max_ms - 1.5),
            c_lufs_plr,
            c_kp3,
            c_hurdle,
        ],
        dtype=np.float64,
    )


class SepCMAES:
    """Lightweight Constrained Separable CMA-ES (Ros & Hansen 2008) with Deb's feasibility-first ranking."""

    def __init__(
        self,
        d: int,
        *,
        x0: np.ndarray | None = None,
        sigma0: float = 0.55,
        lam: int = 8,
        mu: int = 4,
        z_bound: float = 2.2,
        seed: int = 42,
    ) -> None:
        self.d, self.lam, self.mu, self.z_bound = (
            int(d),
            max(4, int(lam)),
            max(2, min(int(mu), max(4, int(lam)) - 1)),
            float(z_bound),
        )
        self.mean = (
            np.zeros(self.d, dtype=np.float64)
            if x0 is None
            else np.clip(
                np.asarray(x0, dtype=np.float64).reshape(self.d), -self.z_bound, self.z_bound
            )
        )
        self.sigma, self.C, self.p_s, self.p_c = (
            float(sigma0),
            np.ones(self.d, dtype=np.float64),
            np.zeros(self.d, dtype=np.float64),
            np.zeros(self.d, dtype=np.float64),
        )
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=np.float64))
        self.w = w / float(np.sum(w))
        self.mu_eff = 1.0 / float(np.sum(self.w**2))
        self.chi_d = math.sqrt(self.d) * (
            1.0 - 1.0 / (4.0 * self.d) + 1.0 / (21.0 * self.d * self.d)
        )
        self.c_s = (self.mu_eff + 2.0) / (self.d + self.mu_eff + 3.0)
        self.d_s = (
            1.0 + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (self.d + 1.0)) - 1.0) + self.c_s
        )
        self.c_c = (4.0 + self.mu_eff / self.d) / (self.d + 4.0 + 2.0 * self.mu_eff / self.d)
        self.c_1 = 2.0 / ((self.d + 1.3) ** 2 + self.mu_eff)
        self.c_mu = min(
            1.0 - self.c_1,
            (self.d + 2.0)
            / 3.0
            * (2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff))
            / ((self.d + 2.0) ** 2 + self.mu_eff),
        )
        self.rng, self.gen = np.random.default_rng(int(seed)), 0
        self.best_z, self.best_f, self.best_viol, self.best_feas = (
            self.mean.copy(),
            -1e18,
            1e18,
            False,
        )

    def ask(self) -> np.ndarray:
        self._last_y = (
            self.rng.standard_normal((self.lam, self.d))
            * np.sqrt(np.maximum(self.C, 1e-8))[None, :]
        )
        return np.clip(self.mean[None, :] + self.sigma * self._last_y, -self.z_bound, self.z_bound)

    def tell(
        self, Z: np.ndarray, f: np.ndarray, C_marg: np.ndarray | None = None
    ) -> dict[str, Any]:
        Za, fa = (
            np.atleast_2d(np.asarray(Z, dtype=np.float64)),
            np.asarray(f, dtype=np.float64).reshape(-1),
        )
        if C_marg is not None and np.size(C_marg) > 0:
            Cm = np.atleast_2d(np.asarray(C_marg, dtype=np.float64))
            viols = np.sum(np.maximum(0.0, Cm), axis=1)
            feas = np.all(Cm <= 0.0, axis=1)
        else:
            viols, feas = np.zeros(len(fa), dtype=np.float64), np.ones(len(fa), dtype=bool)
        order = sorted(
            range(len(fa)),
            key=lambda i: (bool(feas[i]), -float(viols[i]), float(fa[i])),
            reverse=True,
        )
        old_m = self.mean.copy()
        sel = order[: self.mu]
        self.mean = np.clip(np.sum(self.w[:, None] * Za[sel], axis=0), -self.z_bound, self.z_bound)
        y_w = (self.mean - old_m) / max(self.sigma, 1e-8)
        inv_sq = 1.0 / np.sqrt(np.maximum(self.C, 1e-8))
        self.p_s = (1.0 - self.c_s) * self.p_s + math.sqrt(
            self.c_s * (2.0 - self.c_s) * self.mu_eff
        ) * (y_w * inv_sq)
        ps_n = float(np.linalg.norm(self.p_s))
        self.gen += 1
        h_s = float(
            ps_n / math.sqrt(1.0 - (1.0 - self.c_s) ** (2 * self.gen))
            < (1.4 + 2.0 / (self.d + 1.0)) * self.chi_d
        )
        self.p_c = (1.0 - self.c_c) * self.p_c + h_s * math.sqrt(
            self.c_c * (2.0 - self.c_c) * self.mu_eff
        ) * y_w
        y_sel = (Za[sel] - old_m[None, :]) / max(self.sigma, 1e-8)
        self.C = np.clip(
            (1.0 - self.c_1 - self.c_mu) * self.C
            + self.c_1 * (self.p_c**2)
            + self.c_mu * np.sum(self.w[:, None] * (y_sel**2), axis=0),
            1e-4,
            25.0,
        )
        self.sigma = float(
            np.clip(
                self.sigma * math.exp((self.c_s / self.d_s) * (ps_n / self.chi_d - 1.0)), 0.05, 1.8
            )
        )
        top_i = order[0]
        if (bool(feas[top_i]), -float(viols[top_i]), float(fa[top_i])) > (
            self.best_feas,
            -self.best_viol,
            self.best_f,
        ):
            self.best_z, self.best_f, self.best_viol, self.best_feas = (
                Za[top_i].copy(),
                float(fa[top_i]),
                float(viols[top_i]),
                bool(feas[top_i]),
            )
        return {
            "gen": self.gen,
            "sigma": round(self.sigma, 4),
            "best_f": round(self.best_f, 4),
            "best_viol": round(self.best_viol, 4),
            "best_feas": self.best_feas,
        }


def propose_scbo_batch(
    Z_obs: np.ndarray,
    obj_gp: MultiFidelityResidualGP | Matern52ARDGP,
    C_obs: np.ndarray,
    *,
    q: int = 6,
    tr_radius: float = 1.0,
    tr_radii: tuple[float, float] | None = None,
    two_tr: bool = True,
    z_bound: float = 2.2,
    n_cand: int = 384,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Batch `q`-point Constrained Thompson Sampling (2-TR TuRBO-M when anchor starts infeasible)."""
    gen = rng if rng is not None else np.random.default_rng(42)
    Z, C = (
        np.atleast_2d(np.asarray(Z_obs, dtype=np.float64)),
        np.atleast_2d(np.asarray(C_obs, dtype=np.float64)),
    )
    _, d = Z.shape
    viols, feas = np.sum(np.maximum(0.0, C), axis=1), np.all(C <= 0.0, axis=1)
    y_mu, _ = obj_gp.predict(Z)
    i_minv = int(np.argmin(viols))
    i_best_f = int(np.where(feas)[0][np.argmax(y_mu[feas])]) if np.any(feas) else 0
    c_gps = [Matern52ARDGP().fit(Z, C[:, k]) for k in range(C.shape[1])]
    use_2tr = (
        bool(two_tr)
        and len(Z) >= 2
        and (not bool(feas[0]) or not bool(np.any(feas)))
        and float(np.linalg.norm(Z[i_minv] - Z[i_best_f])) > 1e-4
    )
    r0, r1 = tr_radii if tr_radii is not None else (float(tr_radius), float(tr_radius) * 0.90)
    plan = (
        [(Z[i_best_f], r0, q // 2), (Z[i_minv], r1, q - (q // 2))]
        if use_2tr
        else [(Z[i_best_f if np.any(feas) else i_minv], r0, int(q))]
    )
    picked: list[np.ndarray] = []
    for z_inc, rad, q_sub in plan:
        if q_sub <= 0:
            continue
        lo, hi = np.clip(z_inc - rad, -z_bound, z_bound), np.clip(z_inc + rad, -z_bound, z_bound)
        nc_sub = max(96, n_cand // len(plan))
        m_pow = 1 << max(6, int(math.ceil(math.log2(nc_sub))))
        Z_c = np.vstack(
            [
                lo[None, :]
                + qmc.Sobol(d=d, scramble=True, seed=int(gen.integers(0, 2**31 - 1))).random(m_pow)[
                    :nc_sub
                ]
                * (hi - lo)[None, :],
                np.clip(
                    z_inc[None, :] + gen.normal(0.0, 0.35 * rad, size=(min(48, nc_sub // 3), d)),
                    lo,
                    hi,
                ),
            ]
        )
        f_s, c_s = (
            obj_gp.sample_posterior(Z_c, q_sub, gen),
            np.stack([gp.sample_posterior(Z_c, q_sub, gen) for gp in c_gps], axis=-1),
        )
        for j in range(q_sub):
            vj, fj = np.sum(np.maximum(0.0, c_s[j]), axis=-1), np.all(c_s[j] <= 0.0, axis=-1)
            too_close = (
                (
                    np.min(
                        np.linalg.norm(
                            Z_c[:, None, :] - np.stack(picked, axis=0)[None, :, :], axis=-1
                        ),
                        axis=1,
                    )
                    < 0.12
                )
                if picked
                else np.zeros(len(Z_c), dtype=bool)
            )
            avail_f = fj & (~too_close)
            if np.any(avail_f):
                best_i = int(np.where(avail_f)[0][np.argmax(f_s[j, avail_f])])
            else:
                idx_a = np.where(~too_close)[0] if np.any(~too_close) else np.arange(len(Z_c))
                best_i = int(idx_a[np.argmin(vj[idx_a])])
            picked.append(Z_c[best_i])
    return np.stack(picked, axis=0)


def _non_master_sig(ops: Sequence[Mapping[str, Any]]) -> tuple[tuple[int, str], ...]:
    """Deterministic signature of all non-Track-0 ops so Track-0-only batches hit pre-master cache."""
    return tuple(
        (int(o.get("track", -1)), json.dumps(o, sort_keys=True, default=str))
        for o in ops
        if int(o.get("track", -1)) != 0
    )


def _infer_scbo_volatile_tracks(
    cands: Sequence[tuple[str, list[dict[str, Any]]]], base_ops: Sequence[Mapping[str, Any]]
) -> tuple[int, ...]:
    """Return exact volatile tracks (always includes Track 0; Track-0-only when bus ops match)."""
    base_by_tr: dict[int, list[str]] = {}
    for o in base_ops:
        t = int(o.get("track", -1))
        if t > 0:
            base_by_tr.setdefault(t, []).append(json.dumps(o, sort_keys=True, default=str))
    changed: set[int] = {0}
    for _, ops in cands:
        cand_by_tr: dict[int, list[str]] = {}
        for o in ops:
            t = int(o.get("track", -1))
            if t > 0:
                cand_by_tr.setdefault(t, []).append(json.dumps(o, sort_keys=True, default=str))
        for t in set(base_by_tr) | set(cand_by_tr):
            if base_by_tr.get(t) != cand_by_tr.get(t):
                changed.add(t)
    return tuple(sorted(changed))


def _render_scbo_candidates(
    cands: Sequence[tuple[str, list[dict[str, Any]]]],
    *,
    base_ops: Sequence[Mapping[str, Any]],
    g_raw: Any,
    secs: Sequence[Any],
    full_d: float,
    pe_fn: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
    screen_fn: Callable[[Sequence[Mapping[str, Any]]], list[dict[str, Any]]],
    max_workers: int,
    preroll_s: float = 3.0,
    vol_envelopes: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, np.ndarray]]:
    """Render SCBO `ysfx_py` candidates via `ThreadPoolExecutor(max_workers=8)` + Track-0-only pre-master cache."""
    from concurrent.futures import ThreadPoolExecutor

    from reaper_kit.render import renderer as hfm

    from mix_alchemist.engine import auto_curves as ac
    from mix_alchemist.engine.dsp_utils import ensure_stereo_f32

    if not cands:
        return []
    eff_w = min(8, max(1, int(max_workers)))
    ve_list = [copy.deepcopy(dict(v)) for v in (vol_envelopes or ())]

    def _build_graph(item: tuple[str, list[dict[str, Any]]]) -> Any:
        _, ops = item
        return ac.apply_compiled_to_graph(
            g_raw,
            {"recipe": {"ops": screen_fn(ops)}, "vol_envelopes": ve_list, "parmenvs": pe_fn(ops)},
        )

    if len(cands) > 1 and eff_w > 1:
        with ThreadPoolExecutor(max_workers=min(eff_w, len(cands))) as ex:
            gs = list(ex.map(_build_graph, cands))
    else:
        gs = [_build_graph(it) for it in cands]
    vol = _infer_scbo_volatile_tracks(cands, base_ops)
    if vol == (0,) or len({_non_master_sig(ops) for _, ops in cands}) == 1:
        sec_map = {
            str(s.id): {"start_s": float(s.start_s), "dur_s": float(s.dur_s)} for s in secs
        } | ({"__full__": {"start_s": 0.0, "dur_s": full_d}} if full_d > 0.0 else {})
        ren_m = hfm.Renderer(preroll_s=preroll_s, cache_mb=768.0, volatile=(0,))
        msess = ren_m.prepare_master_session(
            gs[0], sec_map, preroll_s=preroll_s, workers=min(eff_w, max(1, len(sec_map)))
        )
        try:
            return msess.render_master_batch(gs, workers=min(eff_w, max(1, len(gs) * len(sec_map))))
        finally:
            msess.close()
            ren_m.close()
    jobs = [
        {
            "graph": g,
            "t0_s": float(s.start_s),
            "dur_s": float(s.dur_s),
            "return_premaster": False,
            "_ci": ci,
            "_sid": str(s.id),
        }
        for ci, g in enumerate(gs)
        for s in secs
    ] + (
        [
            {
                "graph": g,
                "t0_s": 0.0,
                "dur_s": full_d,
                "return_premaster": False,
                "_ci": ci,
                "_sid": "__full__",
            }
            for ci, g in enumerate(gs)
        ]
        if full_d > 0.0
        else []
    )
    ren = hfm.Renderer(preroll_s=preroll_s, cache_mb=768.0, volatile=vol)
    try:
        outs = ren.render_batch(jobs, workers=min(eff_w, max(1, len(jobs))))
    finally:
        ren.close()
    auds: list[dict[str, np.ndarray]] = [{} for _ in cands]
    for jb, r in zip(jobs, outs, strict=False):
        auds[jb["_ci"]][jb["_sid"]] = ensure_stereo_f32(r["mix"])
    return auds


def _rank_key(rec: Mapping[str, Any]) -> tuple[bool, bool, bool, float]:
    audited = bool(rec.get("int6_audited", False))
    feas = bool(rec.get("feasible", False))
    return (
        audited and feas,
        feas,
        int(rec.get("int6_crit", 0)) == 0,
        float(rec.get("sel_score", -1e9)),
    )


def run_scbo_polish(
    base_ops: Sequence[Mapping[str, Any]],
    seed_ops: Sequence[Mapping[str, Any]],
    sess: Any,
    ref_paths: Sequence[Path],
    *,
    secs: Sequence[Any],
    g_raw: Any,
    rt: Mapping[str, int | None],
    pe_fn: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
    skw: Mapping[str, Any],
    full_d: float,
    lufs_off: float,
    ms_floor: float,
    ms_ceil_eff: float,
    bus_added: int,
    max_workers: int,
    use_neural: bool,
    master_waves: int | None,
    finalist_k: int,
    seed: int,
    ref_profile: Any,
    t0: float,
    subspace_basis: SubspaceBasis | None = None,
    diff_graph: Any = None,
    diff_judge: Any = None,
    diff_stems: Any = None,
    fast_mode: bool = False,
    use_fast_shm_neural: bool | None = None,
    all_secs: Sequence[Any] | None = None,
    verify_winner_all_sections: bool = False,
    g_ref: Any = None,
    x0_cache: dict[str, np.ndarray] | None = None,
    vol_envelopes: Sequence[Mapping[str, Any]] | None = None,
    solver_req: str = "scbo",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Active-Subspace Constrained Multi-Fidelity GP Polish (2-TR TuRBO-M) or Constrained Sep-CMA-ES (`d>=10` / `solver_req='sep_cma'`)."""
    from reaper_kit.render import renderer as hfm

    from mix_alchemist.engine import auto_curves as ac
    from mix_alchemist.engine.stage3b_polish import (
        _apply_int6_to_entry,
        _audit_int6_finalists,
        _score_stage_a_dsp_batch,
        _score_stage_b_neural_inram,
        _verify_winner_all_sections,
    )

    rng, sr, scbo_w = (
        np.random.default_rng(int(seed)),
        int(sess.sr),
        min(8, max(1, int(max_workers))),
    )
    ve_list = [copy.deepcopy(dict(v)) for v in (vol_envelopes or ())]
    use_shm_eff = bool(fast_mode) if use_fast_shm_neural is None else bool(use_fast_shm_neural)
    scbo_preroll, use_full_int6 = (1.5 if fast_mode else 3.0), (full_d > 0.0 and not fast_mode)
    basis = (
        subspace_basis
        if subspace_basis is not None
        else extract_jacobian_active_subspace(
            diff_graph, diff_judge, diff_stems, d=6, role_tracks=rt
        )
    )
    d, n_waves = basis.dim, (max(1, int(master_waves)) if master_waves is not None else 2)
    solver_used = (
        "sep_cma"
        if (
            str(solver_req).lower() == "sep_cma"
            or (str(solver_req).lower() in ("auto", "scbo") and d >= 10)
        )
        else "scbo"
    )
    z0_mat = np.zeros((6, d), dtype=np.float64)
    z0_mat[1, 0] = -1.2
    if d >= 4:
        z0_mat[2, 3] = 1.2
    z0_mat[3:6] = (
        qmc.Sobol(d=d, scramble=True, seed=int(seed) + 17).random(4)[:3] * 2.0 - 1.0
    ) * 1.0
    w0_names = (
        ["scbo_anchor", "scbo_w0_headroom", "scbo_w0_width", "scbo_w0_p1"]
        if fast_mode
        else [
            "scbo_anchor",
            "scbo_w0_headroom",
            "scbo_w0_width",
            "scbo_w0_p1",
            "scbo_w0_p2",
            "scbo_w0_p3",
        ]
    )
    z0_mat = z0_mat[: len(w0_names)]
    w0_cands = [
        (
            nm,
            decode_latent_to_ops(
                seed_ops, z0_mat[i], basis, rt, safe_limiter=True, master_only=False
            ),
        )
        for i, nm in enumerate(w0_names)
    ]

    def _fast_screen_ops(ops_in: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        if not fast_mode:
            return list(ops_in)  # type: ignore[arg-type]
        out = [copy.deepcopy(dict(o)) for o in ops_in]
        for o in out:
            if (
                o.get("op") == "insert_jsfx"
                and int(o.get("track", -1)) == 0
                and "ms_tube" in str(o.get("js_path", "")).lower()
                and len(o.get("sliders") or ()) >= 10
            ):
                set_slider_vals(o, {"os_mode": 1.0})
        return out

    sec_map = {str(s.id): {"start_s": float(s.start_s), "dur_s": float(s.dur_s)} for s in secs}
    a0 = _render_scbo_candidates(
        w0_cands,
        base_ops=seed_ops,
        g_raw=g_raw,
        secs=secs,
        full_d=0.0,
        pe_fn=pe_fn,
        screen_fn=_fast_screen_ops,
        max_workers=scbo_w,
        preroll_s=scbo_preroll,
        vol_envelopes=ve_list,
    )
    res0 = _score_stage_a_dsp_batch(w0_cands, a0, secs, sr, ref_paths, **skw)
    auds_pool: dict[str, dict[str, np.ndarray]] = {
        w0_cands[ci][0]: a0[ci] for ci in range(len(w0_cands))
    }
    kp3_lim = float(skw.get("kp3_lim", 2.55))
    kp3_margin = round(kp3_lim - 0.08, 4)
    ckw = {
        "target_lufs": float(skw["target_lufs"]),
        "ms_floor": float(ms_floor),
        "ms_ceil": float(ms_ceil_eff),
        "plr_min": float(skw["plr_min"]),
        "sub_min": float(skw["sub_min"]),
        "sub_808_heavy": bool(skw.get("sub_808_heavy", False)),
        "kp3_lim": kp3_lim,
        "lufs_offset": float(lufs_off),
    }
    Z_obs, y_dsp, C_obs = (
        list(z0_mat),
        [float(r["sel_score"]) for r in res0],
        [extract_constraint_margins(r, **ckw) for r in res0],
    )
    pool_all, z_by_name, dsp_by_name = (
        list(res0),
        {w0_names[i]: z0_mat[i] for i in range(len(w0_names))},
        {r["name"]: float(r["sel_score"]) for r in res0},
    )
    anchor_rec, champ_w0 = res0[0], max(res0, key=_rank_key)
    hot_excess = float(anchor_rec["lufs"]) - float(skw["target_lufs"])
    pretrim_triggered = hot_excess > 0.8
    kp3_excess = max(
        float(champ_w0["kp3"]) - kp3_margin,
        float(anchor_rec["kp3"]) - kp3_margin,
        float(champ_w0.get("kp3_25ms_delta", 0.0)) - 0.25,
        float(anchor_rec.get("kp3_25ms_delta", 0.0)) - 0.25,
        float(champ_w0.get("kp3_hp160_delta", 0.0)) - 0.55,
        float(anchor_rec.get("kp3_hp160_delta", 0.0)) - 0.55,
    )
    kp3_relax_triggered = (
        (kp3_excess > 0.0)
        or (not bool(champ_w0.get("kp3_pass", True)))
        or (not bool(anchor_rec.get("kp3_pass", True)))
    )
    int6_safety_triggered = (int(champ_w0["int6_crit"]) > 0) or (int(anchor_rec["int6_crit"]) > 0)
    lufs_match_triggered = (abs(float(champ_w0["lufs"]) - float(skw["target_lufs"])) > 0.35) and (
        not int6_safety_triggered
    )
    t_cands: list[tuple[str, list[dict[str, Any]]]] = []
    if pretrim_triggered:
        t_cands.extend(
            [
                (
                    "scbo_w0_pretrim_hi",
                    apply_global_premaster_trim(
                        seed_ops, rt, -min(3.5, max(1.0, hot_excess)), lim_drv_delta=-1.5
                    ),
                ),
                (
                    "scbo_w0_pretrim_lo",
                    apply_global_premaster_trim(
                        seed_ops, rt, -min(2.5, max(0.6, 0.55 * hot_excess)), lim_drv_delta=-1.0
                    ),
                ),
            ]
        )
    if lufs_match_triggered:
        t_cands.append(
            (
                "scbo_w0_lufs_match",
                build_lufs_target_ops(
                    champ_w0["ops"],
                    float(champ_w0["lufs"]),
                    float(skw["target_lufs"]),
                    safe_limiter=True,
                ),
            )
        )
    if float(champ_w0["ms"]) < float(ms_floor) + 0.10:
        from mix_alchemist.engine.stage3b_polish import apply_master_vec

        t_cands.append(
            (
                "scbo_w0_width_fix",
                apply_master_vec(
                    champ_w0["ops"],
                    {"el_width": 1.35, "el_s4k": 0.60, "tb_tuck": -1.0},
                    safe_limiter=True,
                ),
            )
        )
    if kp3_relax_triggered:
        kp3_relax_amt = max(0.15, kp3_excess)
        t_cands.append(
            (
                "scbo_w0_kp3_relax",
                build_kp3_relaxation_ops(champ_w0["ops"], rt, kp3_relax_amt, safe_limiter=True),
            )
        )
        if kp3_relax_amt > 0.20:
            t_cands.append(
                (
                    "scbo_w0_kp3_relax_hi",
                    build_kp3_relaxation_ops(
                        champ_w0["ops"], rt, kp3_relax_amt + 0.35, safe_limiter=True
                    ),
                )
            )
    if int6_safety_triggered:
        t_cands.append(
            (
                "scbo_w0_int6_lim_safe",
                build_int6_safety_ops(seed_ops, rt, hot_excess_db=max(0.0, hot_excess), deep=False),
            )
        )
        t_cands.append(
            (
                "scbo_w0_int6_deep_safe",
                build_int6_safety_ops(
                    seed_ops,
                    rt,
                    hot_excess_db=max(0.0, hot_excess),
                    deep=True,
                    preserve_sub_mono=bool(
                        skw.get("sub_808_heavy", False) or float(anchor_rec.get("sub", 0.0)) >= 0.85
                    ),
                ),
            )
        )
    if t_cands:
        at = _render_scbo_candidates(
            t_cands,
            base_ops=champ_w0["ops"],
            g_raw=g_raw,
            secs=secs,
            full_d=0.0,
            pe_fn=pe_fn,
            screen_fn=_fast_screen_ops,
            max_workers=scbo_w,
            preroll_s=scbo_preroll,
            vol_envelopes=ve_list,
        )
        res_t = _score_stage_a_dsp_batch(t_cands, at, secs, sr, ref_paths, **skw)
        for ci, rec in enumerate(res_t):
            auds_pool[t_cands[ci][0]] = at[ci]
            dsp_by_name[rec["name"]] = float(rec["sel_score"])
        pool_all.extend(res_t)
        champ_w0 = max(pool_all, key=_rank_key)
    rescue_won = champ_w0["name"] not in set(w0_names)
    if rescue_won:
        champ_bus_ops = [copy.deepcopy(dict(o)) for o in champ_w0["ops"]]
    else:
        w0_vols = {
            int(o["track"]): float(o["vol_db"])
            for o in champ_w0["ops"]
            if o.get("op") == "set_track_vol" and o.get("track") is not None
        }
        champ_bus_ops = [
            (
                {**o, "vol_db": w0_vols[int(o["track"])]}
                if (o.get("op") == "set_track_vol" and int(o.get("track", -1)) in w0_vols)
                else copy.deepcopy(dict(o))
            )
            for o in seed_ops
        ]
    y_tot, y_feas = len(pool_all), sum(1 for r in pool_all if r["feasible"])
    near_bnd = (
        (not bool(anchor_rec["feasible"]))
        or float(anchor_rec.get("tp", -2.0)) > -1.25
        or int(anchor_rec.get("int6_crit", 0)) > 0
    )
    scale_mult = 2.4 if near_bnd else 4.2
    two_tr_active = bool(solver_used == "scbo" and (not bool(anchor_rec["feasible"])))
    tr_radii, prev_best, prev_mv = (
        [1.05, 0.90],
        _rank_key(champ_w0),
        float(min(np.sum(np.maximum(0.0, c)) for c in C_obs)),
    )
    cma_opt = (
        SepCMAES(
            d,
            x0=(z_by_name.get(champ_w0["name"], np.zeros(d)) if not rescue_won else np.zeros(d)),
            sigma0=(0.45 if near_bnd else 0.60),
            lam=8,
            mu=4,
            seed=int(seed),
        )
        if solver_used == "sep_cma"
        else None
    )
    mf_gp = MultiFidelityResidualGP()
    neural_by_name: dict[str, dict[str, Any]] = {}
    b_neural_any, neural_s = False, 0.0

    def _eval_neural(cands_n: Sequence[dict[str, Any]]) -> None:
        nonlocal b_neural_any, neural_s
        if not use_neural or not cands_n:
            return
        tn = time.perf_counter()
        scored, ok = _score_stage_b_neural_inram(
            cands_n,
            auds_pool,
            secs,
            sr,
            ref_profile=ref_profile,
            fast_mode=bool(fast_mode),
            use_fast_shm=use_shm_eff,
        )
        neural_s += time.perf_counter() - tn
        b_neural_any = b_neural_any or bool(ok)
        for srec in scored:
            neural_by_name[srec["name"]] = srec

    early_exit, early_exit_wave, waves_ran = False, None, 0
    fast_w0_clear = bool(
        fast_mode
        and champ_w0["feasible"]
        and int(champ_w0["int6_crit"]) == 0
        and int(champ_w0.get("sub_clip_flags", 0)) == 0
        and int(champ_w0.get("bass_sat_flags", 0)) == 0
    )
    if fast_w0_clear:
        early_exit, early_exit_wave = True, 0
    else:
        g_base_m = ac.apply_compiled_to_graph(
            g_raw,
            {
                "recipe": {"ops": _fast_screen_ops(champ_bus_ops)},
                "vol_envelopes": ve_list,
                "parmenvs": pe_fn(champ_bus_ops),
            },
        )
        ren_m = hfm.Renderer(preroll_s=scbo_preroll, cache_mb=768.0, volatile=(0,))
        msess = ren_m.prepare_master_session(
            g_base_m, sec_map, preroll_s=scbo_preroll, workers=min(scbo_w, max(1, len(sec_map)))
        )
        try:
            for w in range(n_waves):
                if cma_opt is not None:
                    Z_w = cma_opt.ask()
                else:
                    n_z = [nm for nm in neural_by_name if nm in z_by_name]
                    Zn = (
                        np.asarray([z_by_name[nm] for nm in n_z], dtype=np.float64)
                        if len(n_z) >= 3
                        else None
                    )
                    yn = (
                        np.asarray(
                            [float(neural_by_name[nm]["sel_score"]) for nm in n_z], dtype=np.float64
                        )
                        if Zn is not None
                        else None
                    )
                    yd_n = (
                        np.asarray([dsp_by_name[nm] for nm in n_z], dtype=np.float64)
                        if Zn is not None
                        else None
                    )
                    mf_gp.fit(
                        np.asarray(Z_obs, dtype=np.float64),
                        np.asarray(y_dsp, dtype=np.float64),
                        Zn,
                        yn,
                        yd_n,
                    )
                    Z_w = propose_scbo_batch(
                        np.asarray(Z_obs, dtype=np.float64),
                        mf_gp,
                        np.asarray(C_obs, dtype=np.float64),
                        q=6,
                        tr_radius=tr_radii[0],
                        tr_radii=(tr_radii[0], tr_radii[1]),
                        two_tr=two_tr_active,
                        rng=rng,
                    )
                cands_w = [
                    (
                        f"{solver_used}_w{w + 1}_c{i}",
                        decode_latent_to_ops(
                            champ_bus_ops,
                            Z_w[i],
                            basis,
                            rt,
                            safe_limiter=True,
                            master_only=True,
                            scale_mult=scale_mult,
                        ),
                    )
                    for i in range(len(Z_w))
                ]
                m_gs = [
                    ac.apply_compiled_to_graph(
                        g_raw,
                        {
                            "recipe": {"ops": _fast_screen_ops(ops)},
                            "vol_envelopes": ve_list,
                            "parmenvs": pe_fn(ops),
                        },
                    )
                    for _, ops in cands_w
                ]
                m_auds = msess.render_master_batch(
                    m_gs, workers=min(scbo_w, max(1, len(m_gs) * len(sec_map)))
                )
                res_w = _score_stage_a_dsp_batch(cands_w, m_auds, secs, sr, ref_paths, **skw)
                c_batch = [extract_constraint_margins(rec, **ckw) for rec in res_w]
                for i, ((cn, _), ma, rec, cm_i) in enumerate(
                    zip(cands_w, m_auds, res_w, c_batch, strict=False)
                ):
                    auds_pool[cn] = ma
                    Z_obs.append(Z_w[i])
                    y_dsp.append(float(rec["sel_score"]))
                    C_obs.append(cm_i)
                    z_by_name[cn] = Z_w[i]
                    dsp_by_name[cn] = float(rec["sel_score"])
                if cma_opt is not None:
                    cma_opt.tell(
                        Z_w,
                        np.asarray([float(r["sel_score"]) for r in res_w], dtype=np.float64),
                        np.stack(c_batch, axis=0),
                    )
                pool_all.extend(res_w)
                y_tot += len(res_w)
                y_feas += sum(1 for r in res_w if r["feasible"])
                waves_ran += 1
                best_now = max(pool_all, key=_rank_key)
                cur_best = _rank_key(best_now)
                cur_mv = float(min(np.sum(np.maximum(0.0, c)) for c in C_obs))
                tr_radii[0] = (
                    min(1.8, tr_radii[0] * 1.3)
                    if cur_best > prev_best
                    else max(0.28, tr_radii[0] * 0.65)
                )
                tr_radii[1] = (
                    min(1.6, tr_radii[1] * 1.25)
                    if cur_mv < prev_mv - 1e-3
                    else max(0.25, tr_radii[1] * 0.65)
                )
                prev_best, prev_mv = cur_best, cur_mv
                if (
                    fast_mode
                    and best_now["feasible"]
                    and int(best_now["int6_crit"]) == 0
                    and best_now["name"] != anchor_rec["name"]
                    and float(best_now["sel_score"]) >= float(anchor_rec["sel_score"]) + 1.5
                    and (w + 1) < n_waves
                ):
                    early_exit, early_exit_wave = True, w + 1
                    break
                if use_neural and n_waves >= 2 and w == 0:
                    k_mid = max(3, min(4, int(finalist_k)))
                    pick_m = sorted(
                        {c["name"]: c for c in pool_all}.values(), key=_rank_key, reverse=True
                    )[:k_mid]
                    if anchor_rec["name"] not in {c["name"] for c in pick_m}:
                        pick_m = [*pick_m[: max(0, k_mid - 1)], anchor_rec]
                    _eval_neural(pick_m)
        finally:
            msess.close()
            ren_m.close()
    # Deferred `_audit_int6`: audit Top-6 finalists + anchor + ALL already neural-scored Wave-1 candidates!
    by_name_pre = {c["name"]: c for c in pool_all}
    top6_pre = sorted(by_name_pre.values(), key=_rank_key, reverse=True)[:6]
    audit_map = {c["name"]: c for c in top6_pre}
    audit_map.setdefault(anchor_rec["name"], anchor_rec)
    for nm, nrec in neural_by_name.items():
        audit_map.setdefault(nm, by_name_pre.get(nm, nrec))
    aud_top6 = _audit_int6_finalists(
        list(audit_map.values()),
        auds_pool,
        int6_sids=skw["int6_sids"],
        base_auds=skw["base_auds"],
        base_ctxs=skw["base_ctxs"],
        sr=sr,
        sub_808_heavy=bool(skw.get("sub_808_heavy", False)),
        full_d=full_d,
        use_full_int6=use_full_int6,
        g_raw=g_raw,
        pe_fn=pe_fn,
        screen_fn=_fast_screen_ops,
        vol_envelopes=ve_list,
        max_workers=scbo_w,
    )
    aud_by_name = {r["name"]: r for r in aud_top6}
    if not any(int(r["int6_crit"]) == 0 and bool(r["feasible"]) for r in aud_top6) and any(
        int(r["int6_crit"]) > 0 for r in aud_top6
    ):
        int6_safety_triggered = True
        base_safe = champ_bus_ops if champ_bus_ops else seed_ops
        s_cands = [
            (
                "scbo_w0_int6_lim_safe",
                build_int6_safety_ops(
                    base_safe, rt, hot_excess_db=max(0.0, hot_excess), deep=False
                ),
            ),
            (
                "scbo_w0_int6_deep_safe",
                build_int6_safety_ops(
                    base_safe,
                    rt,
                    hot_excess_db=max(0.0, hot_excess),
                    deep=True,
                    preserve_sub_mono=bool(
                        skw.get("sub_808_heavy", False) or float(anchor_rec.get("sub", 0.0)) >= 0.85
                    ),
                ),
            ),
        ]
        s_cands = [c for c in s_cands if c[0] not in aud_by_name]
        if s_cands:
            a_s = _render_scbo_candidates(
                s_cands,
                base_ops=seed_ops,
                g_raw=g_raw,
                secs=secs,
                full_d=0.0,
                pe_fn=pe_fn,
                screen_fn=_fast_screen_ops,
                max_workers=scbo_w,
                preroll_s=scbo_preroll,
                vol_envelopes=ve_list,
            )
            r_s = _score_stage_a_dsp_batch(s_cands, a_s, secs, sr, ref_paths, **skw)
            for ci, rec in enumerate(r_s):
                auds_pool[s_cands[ci][0]] = a_s[ci]
                dsp_by_name[rec["name"]] = float(rec["sel_score"])
            r_s_aud = _audit_int6_finalists(
                r_s,
                auds_pool,
                int6_sids=skw["int6_sids"],
                base_auds=skw["base_auds"],
                base_ctxs=skw["base_ctxs"],
                sr=sr,
                sub_808_heavy=bool(skw.get("sub_808_heavy", False)),
                full_d=full_d,
                use_full_int6=use_full_int6,
                g_raw=g_raw,
                pe_fn=pe_fn,
                screen_fn=_fast_screen_ops,
                vol_envelopes=ve_list,
                max_workers=scbo_w,
            )
            for r in r_s_aud:
                aud_by_name[r["name"]] = r
            pool_all.extend(r_s_aud)
            y_tot += len(r_s_aud)
    for nm, arec in aud_by_name.items():
        if nm in neural_by_name:
            neural_by_name[nm] = _apply_int6_to_entry(
                neural_by_name[nm],
                int(arec["int6_total"]),
                int(arec["int6_crit"]),
                int(arec["sub_clip_flags"]),
                int(arec["bass_sat_flags"]),
                int(arec["asym_pin_flags"]),
                sub_808_heavy=bool(skw.get("sub_808_heavy", False)),
            )
    anchor_rec = aud_by_name.get(anchor_rec["name"], anchor_rec)
    pool_all = [aud_by_name.get(c["name"], c) for c in pool_all]
    y_feas = sum(1 for r in pool_all if r["feasible"])
    stage_a_s, k_fin = (
        round(max(0.0, time.perf_counter() - t0 - neural_s), 2),
        max(1, min(6, int(finalist_k))),
    )
    ranked_aud = sorted(aud_by_name.values(), key=_rank_key, reverse=True)
    if use_neural:
        if not neural_by_name:
            pick_f = ranked_aud[:k_fin]
            if anchor_rec["name"] not in {c["name"] for c in pick_f}:
                pick_f = [*pick_f[: max(0, k_fin - 1)], anchor_rec]
            _eval_neural(pick_f)
        elif unscored := [c for c in ranked_aud if c["name"] not in neural_by_name][
            : max(1, min(3, k_fin - len(neural_by_name) + 2))
        ]:
            _eval_neural(unscored)
        # Strict audited-only eligibility: NO unaudited candidate may ever win
        audited_neural = [r for r in neural_by_name.values() if bool(r.get("int6_audited", False))]
        fin = sorted(audited_neural or ranked_aud[:k_fin], key=_rank_key, reverse=True)
        # Never let nuclear rescue (int6_deep_safe, 0.40x faders / 0.45x EQ) override a clean sub==0 mix
        non_rescue_clean = [
            r
            for r in fin
            if ("int6_deep_safe" not in str(r.get("name", "")))
            and int(r.get("sub_clip_flags", 0)) == 0
        ]
        if non_rescue_clean:
            fin = non_rescue_clean

        # Prefer non-crushed candidates (adaptive_dual_limiter input_drive_db <= +1.4 dB) when available
        def _lim_drive_db(r: Mapping[str, Any]) -> float:
            for o in r.get("ops") or ():
                if (
                    o.get("op") == "insert_jsfx"
                    and int(o.get("track", -1)) == 0
                    and "limiter" in str(o.get("js_path", "")).lower()
                ):
                    v = get_slider_val(
                        "alchemist/adaptive_dual_limiter", o.get("sliders"), "input_drive_db"
                    )
                    if v is not None:
                        return float(v)
            return 0.0

        un_crushed = [r for r in fin if _lim_drive_db(r) <= 1.4]
        if un_crushed:
            fin = un_crushed
        anchor_eval = neural_by_name.get(anchor_rec["name"], anchor_rec)
        if not bool(anchor_eval.get("int6_audited", False)):
            anchor_eval = anchor_rec
    else:
        fin, anchor_eval = ranked_aud[:k_fin], anchor_rec
    win = fin[0] if _rank_key(fin[0]) >= _rank_key(anchor_eval) else anchor_eval
    win_verify_info: dict[str, Any] | None = None
    if verify_winner_all_sections and all_secs and len(all_secs) > len(secs):
        win, win_verify_info = _verify_winner_all_sections(
            win,
            anchor_eval,
            all_secs,
            secs,
            auds_pool,
            g_raw=g_raw,
            g_ref=(g_ref if g_ref is not None else g_raw),
            cache_map=(x0_cache if x0_cache is not None else dict(skw.get("base_auds") or {})),
            pe_fn=pe_fn,
            sr=sr,
            ref_paths=ref_paths,
            skw=skw,
            use_neural=use_neural,
            use_fast_shm=use_shm_eff,
            ref_profile=ref_profile,
            vol_envelopes=ve_list,
            max_workers=scbo_w,
        )
    win_ops = win["ops"]
    if bool(skw.get("sub_808_heavy", False)) and (
        int(win.get("asym_pin_flags", 0)) > 0 or int(win.get("bass_sat_flags", 0)) > 0
    ):
        win_ops = [
            set_slider_vals(
                copy.deepcopy(dict(o)), {"mid_triode_pct": 0.0, "side_pentode_pct": 0.0}
            )
            if (
                o.get("op") == "insert_jsfx"
                and int(o.get("track", -1)) == 0
                and "ms_tube" in str(o.get("js_path", "")).lower()
            )
            else o
            for o in win_ops
        ]
    return win_ops, {
        "enabled": True,
        "two_stage": True,
        "solver": solver_used,
        "two_tr_active": bool(two_tr_active),
        "scale_mult": scale_mult,
        "stage_a_int6_deferred": True,
        "int6_audited_cands": len(aud_by_name),
        "int6_audited": bool(win.get("int6_audited", False)),
        "vol_envelopes_preserved": True,
        "n_vol_envelopes_eval": len(ve_list),
        "subspace_source": basis.source,
        "subspace_dim": basis.dim,
        "subspace_fallback_error": getattr(basis, "fallback_error", None),
        "premaster_trim_triggered": bool(pretrim_triggered),
        "kp3_relax_triggered": bool(kp3_relax_triggered),
        "int6_safety_triggered": bool(int6_safety_triggered),
        "lufs_match_triggered": bool(lufs_match_triggered),
        "early_exit": bool(early_exit),
        "early_exit_wave": early_exit_wave,
        "waves_ran": waves_ran,
        "kp3_margin": kp3_margin,
        "mf_residual_active": bool(mf_gp.resid_active),
        "stage_a_windows": len(secs),
        "stage_a_cands": y_tot,
        "stage_b_finalists": len(fin),
        "stage_b_neural_inram": bool(b_neural_any),
        "stage_b_score_combined": bool(b_neural_any and not use_shm_eff),
        "stage_b_fast_shm": bool(use_shm_eff and b_neural_any),
        "stage_b_zero_disk_wav": bool(use_shm_eff and b_neural_any),
        "winner_all_sections_verified": bool(win_verify_info),
        "winner_verify_sections": (len(all_secs) if (win_verify_info and all_secs) else len(secs)),
        **({"winner_verify": win_verify_info} if win_verify_info else {}),
        "neural_evals": len(neural_by_name),
        "stage_a_wall_s": stage_a_s,
        "stage_b_wall_s": round(neural_s, 2),
        "winner": win["name"],
        "anchor_sel_score": float(anchor_eval["sel_score"]),
        "zero_regression_ok": _rank_key(win) >= _rank_key(anchor_eval),
        "ops_added": len(win["ops"]) - len(base_ops),
        "bus_clarity_added": bus_added,
        "wall_s": round(time.perf_counter() - t0, 2),
        "msv1": win["msv1"],
        "pq": win["pq"],
        "v2": win["v2"],
        "era": win["era"],
        "feasible": win["feasible"],
        "ms_floor": ms_floor,
        "ms_ceil": ms_ceil_eff,
        "lufs": win["lufs"],
        "max_lufs": win["max_lufs"],
        "lufs_offset": lufs_off,
        "tp": win["tp"],
        "kp3": win["kp3"],
        "kp3_25ms_delta": win.get("kp3_25ms_delta", 0.0),
        "kp3_hp160_delta": win.get("kp3_hp160_delta", 0.0),
        "kp3_hp160_mean": win.get("kp3_hp160_mean", 0.0),
        "kp3_failures": list(win.get("kp3_failures") or []),
        "kp3_pass": win["kp3_pass"],
        "int6_total": win["int6_total"],
        "int6_crit": win["int6_crit"],
        "sub_clip_flags": win["sub_clip_flags"],
        "bass_sat_flags": win["bass_sat_flags"],
        "asym_pin_flags": win["asym_pin_flags"],
        "yield_n": y_tot,
        "yield_feas": y_feas,
        "yield_rate_pct": round(100.0 * y_feas / max(1, y_tot), 1),
        "wave1_top": champ_w0["name"],
        "master_waves": n_waves,
        "finalists": [
            {k: v for k, v in f.items() if k != "ops" and not k.startswith("_")} for f in fin
        ],
    }
