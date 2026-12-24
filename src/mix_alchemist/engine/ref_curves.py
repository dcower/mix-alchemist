"""Reference-Driven Macro-Dynamic Arc Curve Compiler for Stage 4 (`auto_curves.py`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from mix_alchemist.engine.auto_curves import ParamCurveSpec, VolRideSpec


def _extract_song_lufs_span(traj: Mapping[str, Any]) -> float:
    """Measure active song quiet-to-peak LUFS span (p95 - p10) from musical state trajectory."""
    raw = traj.get("raw") if isinstance(traj, Mapping) else None
    if isinstance(raw, Mapping) and raw.get("lufs_db") is not None:
        lu = np.asarray(raw["lufs_db"], dtype=np.float64)
        lu = lu[np.isfinite(lu)]
        if len(lu) >= 4:
            p95 = float(np.percentile(lu, 95))
            act = lu[lu > max(-52.0, p95 - 24.0)]
            if len(act) >= 4:
                return max(0.0, float(np.percentile(act, 95) - np.percentile(act, 10)))
    phi = np.asarray(traj.get("phi", []), dtype=np.float64)
    if phi.ndim == 2 and len(phi) >= 4:
        return max(0.0, 10.0 * float(np.percentile(phi[:, 0], 95) - np.percentile(phi[:, 0], 10)))
    return 6.0


def _read_ref_arc_and_tol(ref_profile: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    if ref_profile is None:
        return {}, {}
    if isinstance(ref_profile, Mapping):
        arc = dict(ref_profile.get("song_arc_ref") or {})
        tol = dict(ref_profile.get("adaptive_tolerances") or {})
        return arc, tol
    arc = dict(getattr(ref_profile, "song_arc_ref", None) or {})
    tol = dict(getattr(ref_profile, "adaptive_tolerances", None) or {})
    return arc, tol


def build_ref_driven_curve_specs(
    traj: Mapping[str, Any],
    ref_profile: Any,
    opt_ops: Sequence[Mapping[str, Any]],
    *,
    role_tracks: Mapping[str, int] | None = None,
) -> tuple[list[ParamCurveSpec], list[VolRideSpec], dict[str, Any]]:
    """Build macro-arc-driven, slew-capped (<=0.15 dB/s) Stage-4 ParamCurveSpec / VolRideSpec.

    Strictly phase-safe: never modulates Wet/Mix % on IIR or STFT FX. Uses only sample-accurate
    `Alchemist:master_auto_drive@master` (`utility/volume`) and `ms_tube` slider 5 (`cohesion_corr`).
    """
    del role_tracks
    arc, tol = _read_ref_arc_and_tol(ref_profile)
    delta_l_song = _extract_song_lufs_span(traj)
    dl_ref = float(arc.get("delta_l_p95_p10", arc.get("delta_l_ref", 6.5)))
    arc_conf = bool(arc.get("arc_confident", False))
    high_dr = bool(tol.get("high_dr", False) or str(tol.get("regime", "")) == "high_dr_acoustic")
    ms_swing = float(np.clip(float(arc.get("ms_swing_db", 0.0)), -1.0, 3.0))
    ms_hi_swing = float(np.clip(float(arc.get("ms_high_swing_db", ms_swing)), -2.5, 3.0))

    dl_lo = max(2.0, dl_ref - 1.5)
    dl_hi = max(dl_lo + 1.5, dl_ref + 1.5)

    # 1) Pre-limiter master_auto_drive (sample-accurate utility/volume)
    mode = "neutral"
    if high_dr or (arc_conf and delta_l_song < dl_lo - 1.0):
        # High-DR or flat song -> macro expansion (NEVER positive quiet compression lift!)
        gap = max(0.0, dl_lo - delta_l_song)
        w_climax = (
            float(np.clip(0.30 * gap, 0.20, 0.90))
            if arc_conf
            else float(np.clip(0.20 * gap, 0.0, 0.35))
        )
        theta0 = -min(0.35, 0.50 * w_climax) if w_climax > 0.0 else 0.0
        w_lufs, drv_lo, drv_hi = 0.0, -0.50, max(0.35, w_climax)
        mode = "macro_expand"
    elif delta_l_song > dl_hi + 1.0:
        # Song wider than ref -> gentle quiet lift, strictly capped <=0.35 dB if unconfident
        cap = 1.25 if arc_conf else 0.35
        w_quiet = float(np.clip(0.25 * (delta_l_song - dl_hi), 0.0, cap))
        theta0, w_lufs, w_climax = w_quiet, -w_quiet, 0.0
        drv_lo, drv_hi = -0.35, cap
        mode = "quiet_lift"
    else:
        cap = 0.25 if arc_conf else 0.20
        theta0, w_lufs, w_climax = (0.0, 0.0, 0.0) if not arc_conf else (0.15, -0.15, 0.0)
        drv_lo, drv_hi = -cap, cap
        mode = "corridor_transparent"

    if not arc_conf:
        # Strict safety rail when ref is short/flat (<60s or quiet fallback)
        theta0 = float(np.clip(theta0, -0.35, 0.35))
        w_lufs = float(np.clip(w_lufs, -0.35, 0.35))
        w_climax = float(np.clip(w_climax, -0.35, 0.35))
        drv_lo, drv_hi = max(drv_lo, -0.35), min(drv_hi, 0.35)

    has_drv = any(
        o.get("op") == "insert_jsfx"
        and "master_auto_drive" in str(o.get("custom_name", "")).lower()
        for o in opt_ops
    )
    ps: list[ParamCurveSpec] = []
    if has_drv:
        ps.append(
            ParamCurveSpec(
                0,
                "Alchemist:master_auto_drive@master",
                0,
                "Adjustment (dB)",
                -12.0,
                6.0,
                0.0,
                round(theta0, 4),
                (round(w_lufs, 4), 0.0, 0.0, round(w_climax, 4)),
                round(drv_lo, 4),
                round(drv_hi, 4),
                0.15,
                0.02,
                True,
            )
        )

    # 2) High-freq cohesion / width swing on ms_tube slider 5 (cohesion_corr)
    coh_info: dict[str, Any] = {"enabled": False}
    for op in opt_ops:
        if (
            op.get("op") == "insert_jsfx"
            and str(op.get("js_path", "")) == "alchemist/ms_tube_side_sculpt"
            and int(op.get("track", 0)) == 0
            and len(op.get("sliders") or ()) >= 6
        ):
            opt_c = max(0.45, min(0.80, float(op["sliders"][5])))
            # Negative ms_high_swing -> ref tightens highs in climax (higher cohesion_corr in climax)
            # Positive ms_high_swing -> ref opens highs in climax (lower cohesion_corr in climax)
            scale = 1.0 if arc_conf else 0.45
            if ms_hi_swing < 0.0:
                q_c = max(0.42, opt_c - min(0.24, (0.12 + 0.06 * abs(ms_hi_swing)) * scale))
                w_c_lufs, w_c_clim = opt_c - q_c, min(0.06, 0.03 * abs(ms_hi_swing) * scale)
                c_lo, c_hi = min(q_c, opt_c), min(0.82, opt_c + w_c_clim)
            elif ms_hi_swing > 0.5:
                q_c = min(0.78, opt_c + min(0.14, 0.05 * ms_hi_swing * scale))
                w_c_lufs, w_c_clim = opt_c - q_c, -min(0.08, 0.03 * ms_hi_swing * scale)
                c_lo, c_hi = max(0.40, opt_c + w_c_clim), max(q_c, opt_c)
            else:
                q_c = max(0.42, opt_c - 0.12 * scale)
                w_c_lufs, w_c_clim = opt_c - q_c, 0.0
                c_lo, c_hi = min(q_c, opt_c), max(q_c, opt_c)
            ps.append(
                ParamCurveSpec(
                    0,
                    str(op.get("custom_name") or "Alchemist:ms_tube@master"),
                    5,
                    "MS Tube >6k Cohesion Corr",
                    0.15,
                    0.85,
                    0.50,
                    round(q_c, 4),
                    (round(w_c_lufs, 4), 0.0, 0.0, round(w_c_clim, 4)),
                    round(c_lo, 4),
                    round(c_hi, 4),
                    0.10,
                    0.01,
                    False,
                )
            )
            coh_info = {
                "enabled": True,
                "quiet_c": round(q_c, 4),
                "opt_c": round(opt_c, 4),
                "w_lufs": round(w_c_lufs, 4),
                "w_climax": round(w_c_clim, 4),
            }
            break

    diag = {
        "mode": mode,
        "arc_confident": arc_conf,
        "high_dr": high_dr,
        "delta_l_song": round(delta_l_song, 3),
        "delta_l_ref": round(dl_ref, 3),
        "ms_swing_db": round(ms_swing, 3),
        "ms_high_swing_db": round(ms_hi_swing, 3),
        "drive_theta0_db": round(theta0, 4),
        "drive_w_lufs_db": round(w_lufs, 4),
        "drive_w_climax_db": round(w_climax, 4),
        "cohesion": coh_info,
    }
    return ps, [], diag
