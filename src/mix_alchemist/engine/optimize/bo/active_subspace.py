"""Active-subspace parameter table, Jacobian SVD basis, and latent-to-ops decoding."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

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
