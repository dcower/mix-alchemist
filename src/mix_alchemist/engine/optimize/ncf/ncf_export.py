"""Control-channel spec builders and REAPER `<VOLENV2>`/`<PARMENV>` compiler."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from mix_alchemist.engine import auto_curves as ac
from mix_alchemist.engine import ref_curves as rc
from mix_alchemist.engine.dsp_plugin_spec import get_slider_val, slider_idx0
from mix_alchemist.engine.optimize.ncf.ncf_model import (
    CONTROL_FIELD_SLEW_CAP_DB_S,
    CompiledControlField,
    ControlChannelSpec,
    NeuralMixControlField,
    Trajectory8D,
)
from mix_alchemist.engine.optimize.ncf.ncf_train import (
    _is_phase_safe_channel,
    _resolve_ride_track_map,
)


def build_control_channel_specs(
    base_ops: Sequence[Mapping[str, Any]],
    *,
    role_tracks: Mapping[str, int] | None = None,
    ref_profile: Any = None,
    traj: Trajectory8D | Mapping[str, Any] | None = None,
    protected_vol_tracks: Sequence[int] = (),
    max_slew_db_s: float = CONTROL_FIELD_SLEW_CAP_DB_S,
) -> tuple[list[ControlChannelSpec], dict[str, Any]]:
    """Build phase-safe, seam-free control channels present in `base_ops` & `role_tracks`.

    Strictly excludes IIR elliptical crossover FX, STFT de-harsh FX, Wet/Mix % sliders,
    protected artist FX, and Master VOLENV2.
    """
    slew = min(float(max_slew_db_s), CONTROL_FIELD_SLEW_CAP_DB_S)
    prot_vol = {int(t) for t in protected_vol_tracks}
    rc_diag: dict[str, Any] = {}
    drv_t0, drv_w_lu, drv_w_cl, drv_lo, drv_hi = 0.0, 0.0, 0.0, -0.35, 0.35
    coh_t0, coh_w_lu, coh_w_cl, coh_lo, coh_hi = 0.50, 0.08, 0.0, 0.40, 0.82
    if traj is not None:
        tr_dict = traj.to_auto_curves_dict() if isinstance(traj, Trajectory8D) else traj
        rc_ps, _, rc_diag = rc.build_ref_driven_curve_specs(tr_dict, ref_profile, base_ops)
        for pspec in rc_ps:
            if "master_auto_drive" in pspec.fx_match.lower():
                drv_t0 = float(pspec.theta0)
                drv_w_lu, drv_w_cl = float(pspec.weights[0]), float(pspec.weights[3])
                drv_lo = float(pspec.clip_lo if pspec.clip_lo is not None else -0.5)
                drv_hi = float(pspec.clip_hi if pspec.clip_hi is not None else 0.5)
            elif "ms_tube" in pspec.fx_match.lower() and int(pspec.param_idx) == slider_idx0(
                "alchemist/ms_tube_side_sculpt", "cohesion_corr"
            ):
                coh_t0 = float(pspec.theta0)
                coh_w_lu, coh_w_cl = float(pspec.weights[0]), float(pspec.weights[3])
                coh_lo = float(pspec.clip_lo if pspec.clip_lo is not None else 0.40)
                coh_hi = float(pspec.clip_hi if pspec.clip_hi is not None else 0.82)

    channels: list[ControlChannelSpec] = []
    seen_keys: set[str] = set()

    def _add(ch: ControlChannelSpec) -> None:
        if ch.key not in seen_keys and _is_phase_safe_channel(ch):
            if ch.theta0 < ch.clip_lo or ch.theta0 > ch.clip_hi:
                ch = replace(ch, theta0=round(min(ch.clip_hi, max(ch.clip_lo, ch.theta0)), 6))
            seen_keys.add(ch.key)
            channels.append(ch)

    rt_all = {
        str(k).lower(): int(v)
        for k, v in (role_tracks or {}).items()
        if v is not None and int(v) > 0
    }
    gtr_ms_tracks = {
        int(op.get("track", 0))
        for op in base_ops
        if op.get("op") == "insert_jsfx"
        and str(op.get("js_path", "")).lower() == "alchemist/banded_ms_stage"
        and (
            "gtr_ms_stage" in str(op.get("custom_name") or "").lower()
            or "guitar" in str(op.get("custom_name") or "").lower()
            or int(op.get("track", 0))
            in {
                rt_all[k]
                for k in ("guitars", "guitar", "rhythm_guitars", "rhythm_gtr")
                if k in rt_all
            }
        )
    }

    for op in base_ops:
        if op.get("op") != "insert_jsfx":
            continue
        tr, jp, cn, sl = (
            int(op.get("track", 0)),
            str(op.get("js_path", "")).lower(),
            str(op.get("custom_name") or op.get("js_path", "")),
            list(op.get("sliders") or ()),
        )
        if tr == 0 and "master_auto_drive" in cn.lower():
            _add(
                ControlChannelSpec(
                    "master_auto_drive_db",
                    "parmenv",
                    0,
                    cn,
                    0,
                    "Adjustment (dB)",
                    -12.0,
                    6.0,
                    0.0,
                    drv_t0,
                    drv_lo,
                    drv_hi,
                    slew,
                    True,
                    0.02,
                    (drv_w_lu, 0.0, 0.0, drv_w_cl, 0.0, 0.0, 0.0, 0.0),
                )
            )
        elif tr == 0 and jp == "alchemist/ms_tube_side_sculpt":
            _c_v = get_slider_val(jp, sl, "cohesion_corr", 0.58)
            _t_v = get_slider_val(jp, sl, "max_side_tuck_db", 2.4)
            _d_v = get_slider_val(jp, sl, "side_deess_cut_db", 1.4)
            opt_c = float(0.58 if _c_v is None else _c_v)
            opt_tuck = float(2.4 if _t_v is None else _t_v)
            opt_deess = float(1.4 if _d_v is None else _d_v)
            c_lo_eff = max(0.35, min(coh_lo, opt_c - 0.06))
            c_hi_eff = min(0.84, max(coh_hi, opt_c + 0.14, c_lo_eff + 0.12))
            c_t0_eff = (
                min(c_hi_eff - 0.02, max(c_lo_eff + 0.02, coh_t0))
                if (c_hi_eff - c_lo_eff) > 0.06
                else 0.5 * (c_lo_eff + c_hi_eff)
            )
            tuck_lo = max(0.20, opt_tuck - 0.8)
            tuck_hi = min(4.2, max(tuck_lo + 0.4, opt_tuck + 1.0))
            tuck_t0 = min(tuck_hi - 0.05, max(tuck_lo + 0.05, opt_tuck))
            _add(
                ControlChannelSpec(
                    "master_cohesion_corr",
                    "parmenv",
                    0,
                    cn,
                    slider_idx0(jp, "cohesion_corr"),
                    "MS Tube >6k Cohesion Corr",
                    0.20,
                    0.85,
                    0.50,
                    round(c_t0_eff, 4),
                    round(c_lo_eff, 4),
                    round(c_hi_eff, 4),
                    0.10,
                    False,
                    0.01,
                    (coh_w_lu, 0.0, 0.0, coh_w_cl, -0.05, 0.12, 0.0, 0.06),
                )
            )
            _add(
                ControlChannelSpec(
                    "master_max_side_tuck_db",
                    "parmenv",
                    0,
                    cn,
                    slider_idx0(jp, "max_side_tuck_db"),
                    "MS Tube >6k Max Side Tuck (dB)",
                    0.0,
                    10.0,
                    4.0,
                    round(tuck_t0, 4),
                    round(tuck_lo, 4),
                    round(tuck_hi, 4),
                    slew,
                    True,
                    0.02,
                    (-0.30, 0.0, 0.0, -0.15, -0.20, 0.65, 0.0, 0.45),
                )
            )
            _add(
                ControlChannelSpec(
                    "master_side_deess_cut_db",
                    "parmenv",
                    0,
                    cn,
                    slider_idx0(jp, "side_deess_cut_db"),
                    "MS Tube Side De-Ess Max Cut (dB)",
                    0.0,
                    6.0,
                    2.0,
                    max(0.4, opt_deess - 0.4),
                    0.0,
                    min(4.2, opt_deess + 1.2),
                    slew,
                    True,
                    0.02,
                    (0.25, 0.0, 0.0, 0.35, 0.0, 0.15, 0.15, 0.85),
                )
            )
        elif tr == 0 and jp == "alchemist/spectral_tilt_microeq_v2":
            opt_sat = float(get_slider_val(jp, sl, "side_air_tilt_db", 0.60) if sl else 0.60)
            _add(
                ControlChannelSpec(
                    "master_side_air_tilt_db",
                    "parmenv",
                    0,
                    cn,
                    slider_idx0(jp, "side_air_tilt_db"),
                    "Side Air Tilt (dB @ 3.2kHz)",
                    -2.0,
                    2.5,
                    0.0,
                    opt_sat,
                    max(-2.0, opt_sat - 1.2),
                    min(2.5, opt_sat + 1.5),
                    slew,
                    True,
                    0.02,
                    (0.35, 0.0, 0.0, 0.75, 0.0, -0.25, 0.0, -0.20),
                )
            )
        elif tr == 0 and jp == "alchemist/auditory_unmask_eq":
            opt_tame = float(get_slider_val(jp, sl, "unmask_tame_pct", 30.0) if sl else 30.0)
            _add(
                ControlChannelSpec(
                    "master_unmask_tame_pct",
                    "parmenv",
                    0,
                    cn,
                    slider_idx0(jp, "unmask_tame_pct"),
                    "Unmask EQ Tame (%)",
                    0.0,
                    100.0,
                    30.0,
                    max(10.0, opt_tame - 6.0),
                    max(8.0, opt_tame - 12.0),
                    min(62.0, opt_tame + 14.0),
                    3.5,
                    False,
                    0.25,
                    (4.0, 0.0, 0.0, 5.0, 0.0, 0.0, 4.0, 11.0),
                )
            )
        elif tr == 0 and jp == "alchemist/adaptive_dual_limiter":
            opt_rel = float(get_slider_val(jp, sl, "sust_rel_ms", 125.0) if sl else 125.0)
            _add(
                ControlChannelSpec(
                    "master_lim_sust_rel_ms",
                    "parmenv",
                    0,
                    cn,
                    slider_idx0(jp, "sust_rel_ms"),
                    "Adaptive Sustain Release (ms)",
                    60.0,
                    220.0,
                    115.0,
                    opt_rel,
                    max(110.0, opt_rel - 10.0),
                    min(180.0, opt_rel + 25.0),
                    6.0,
                    False,
                    0.5,
                    (4.0, 6.0, 0.0, 10.0, 0.0, 0.0, 4.0, 6.0),
                )
            )
        elif tr > 0 and jp == "alchemist/banded_ms_stage":
            if gtr_ms_tracks and tr not in gtr_ms_tracks:
                continue
            opt_wt = float(get_slider_val(jp, sl, "wide_trim", 0.0) if sl else 0.0)
            opt_sp = float(get_slider_val(jp, sl, "s_pres", -1.0) if sl else -1.0)
            _add(
                ControlChannelSpec(
                    "gtr_ms_wide_trim_db",
                    "parmenv",
                    tr,
                    cn,
                    slider_idx0(jp, "wide_trim"),
                    "Wide Broadband Side Trim (dB)",
                    -6.0,
                    4.0,
                    0.0,
                    opt_wt,
                    max(-4.0, opt_wt - 2.2),
                    min(2.5, opt_wt + 2.0),
                    slew,
                    True,
                    0.02,
                    (0.45, 0.0, 0.0, 0.85, 0.0, -0.40, 0.0, -0.20),
                )
            )
            _add(
                ControlChannelSpec(
                    "gtr_ms_side_pres_db",
                    "parmenv",
                    tr,
                    cn,
                    slider_idx0(jp, "s_pres"),
                    "Side Presence 2.5kHz (dB)",
                    -8.0,
                    4.0,
                    -2.0,
                    opt_sp,
                    max(-5.5, opt_sp - 1.4),
                    min(1.5, opt_sp + 0.8),
                    slew,
                    True,
                    0.02,
                    (0.0, 0.0, 0.0, -0.25, 0.0, -0.25, 0.0, -0.90),
                )
            )
        elif tr > 0 and jp == "alchemist/fdn_depth":
            opt_wet = float(get_slider_val(jp, sl, "wet_db", 0.0) if sl else 0.0)
            fdn_t0 = max(-6.0, min(0.0, opt_wet - 1.5))
            _add(
                ControlChannelSpec(
                    "fdn_depth_bloom_db",
                    "parmenv",
                    tr,
                    cn,
                    slider_idx0(jp, "wet_db"),
                    "Wet Gain (dB)",
                    -40.0,
                    0.0,
                    -12.0,
                    fdn_t0,
                    max(-12.0, fdn_t0 - 3.5),
                    min(0.0, fdn_t0 + 2.5),
                    slew,
                    True,
                    0.02,
                    (-1.2, -0.4, 0.0, -1.6, 0.0, 0.0, 0.0, 0.0),
                )
            )

    ride_map = _resolve_ride_track_map(role_tracks, protected_vol_tracks=prot_vol)
    if (tid := ride_map.get("rhythm_gtr")) is not None:
        _add(
            ControlChannelSpec(
                "bus_vol_guitars_db",
                "volenv2",
                tid,
                "",
                0,
                f"T{tid}_guitars_ctrl_vol",
                -2.0,
                2.0,
                0.0,
                0.0,
                -1.8,
                1.5,
                slew,
                True,
                0.003,
                (0.25, 0.0, -0.45, 0.65, 0.0, 0.0, 0.0, -0.20),
            )
        )
    if (tid := ride_map.get("lead_gtr")) is not None:
        _add(
            ControlChannelSpec(
                "bus_vol_lead_db",
                "volenv2",
                tid,
                "",
                0,
                f"T{tid}_lead_ctrl_vol",
                -2.0,
                2.0,
                0.0,
                0.0,
                -0.5,
                2.0,
                slew,
                True,
                0.003,
                (0.0, 0.0, 0.65, 0.20, 0.0, 0.0, 0.0, 0.0),
            )
        )
    if (tid := ride_map.get("drums")) is not None:
        _add(
            ControlChannelSpec(
                "bus_vol_drums_db",
                "volenv2",
                tid,
                "",
                0,
                f"T{tid}_drums_ctrl_vol",
                -2.0,
                2.0,
                0.0,
                0.0,
                -1.2,
                1.5,
                slew,
                True,
                0.003,
                (0.15, 0.10, 0.0, 0.45, 0.0, 0.0, 0.0, 0.0),
            )
        )
    if (tid := ride_map.get("bass")) is not None:
        _add(
            ControlChannelSpec(
                "bus_vol_bass_db",
                "volenv2",
                tid,
                "",
                0,
                f"T{tid}_bass_ctrl_vol",
                -2.0,
                2.0,
                0.0,
                0.0,
                -1.5,
                2.0,
                slew,
                True,
                0.003,
                (0.35, 0.15, 0.0, 0.70, 0.15, 0.0, 0.0, 0.0),
            )
        )
    if (tid := ride_map.get("kick")) is not None:
        _add(
            ControlChannelSpec(
                "bus_vol_kick_db",
                "volenv2",
                tid,
                "",
                0,
                f"T{tid}_kick_ctrl_vol",
                -2.0,
                2.0,
                0.0,
                0.0,
                -1.5,
                1.8,
                slew,
                True,
                0.003,
                (0.15, 0.10, -0.10, 0.45, 0.15, 0.0, 0.0, 0.0),
            )
        )
    if (tid := ride_map.get("snare")) is not None:
        _add(
            ControlChannelSpec(
                "bus_vol_snare_db",
                "volenv2",
                tid,
                "",
                0,
                f"T{tid}_snare_ctrl_vol",
                -2.0,
                2.0,
                0.0,
                0.0,
                -1.5,
                1.8,
                slew,
                True,
                0.003,
                (0.10, 0.15, -0.10, 0.40, 0.0, 0.0, 0.0, -0.10),
            )
        )
    if (tid := ride_map.get("clean_gtr")) is not None:
        _add(
            ControlChannelSpec(
                "bus_vol_clean_gtr_db",
                "volenv2",
                tid,
                "",
                0,
                f"T{tid}_clean_gtr_ctrl_vol",
                -2.0,
                2.0,
                0.0,
                0.0,
                -1.8,
                2.0,
                slew,
                True,
                0.003,
                (-0.55, -0.35, 0.0, -0.45, 0.0, 0.25, 0.0, 0.0),
            )
        )
    if (tid := ride_map.get("synths")) is not None:
        _add(
            ControlChannelSpec(
                "bus_vol_synths_db",
                "volenv2",
                tid,
                "",
                0,
                f"T{tid}_synths_ctrl_vol",
                -2.0,
                2.0,
                0.0,
                0.0,
                -1.8,
                2.0,
                slew,
                True,
                0.003,
                (-0.30, -0.15, 0.35, 0.15, 0.0, 0.25, -0.15, 0.0),
            )
        )

    return channels, rc_diag


def build_stage3_control_channel_specs(
    *,
    role_tracks: Mapping[str, int] | None = None,
    protected_vol_tracks: Sequence[int] = (),
    max_slew_db_s: float = CONTROL_FIELD_SLEW_CAP_DB_S,
) -> list[ControlChannelSpec]:
    """Build full Stage-3 differentiable channel set (10 PARMENV + up to 8 core unprotected VOLENV2 rides)."""
    slew = min(float(max_slew_db_s), CONTROL_FIELD_SLEW_CAP_DB_S)
    prot_vol = {int(t) for t in protected_vol_tracks}
    chs: list[ControlChannelSpec] = [
        ControlChannelSpec(
            "master_auto_drive_db",
            "parmenv",
            0,
            "Alchemist:master_auto_drive@master",
            0,
            "Adjustment (dB)",
            -12.0,
            6.0,
            0.0,
            0.0,
            -1.5,
            1.5,
            slew,
            True,
            0.02,
            (-0.35, 0.0, 0.0, 0.90, 0.0, 0.0, 0.0, 0.0),
        ),
        ControlChannelSpec(
            "master_side_air_tilt_db",
            "parmenv",
            0,
            "Alchemist:spectral_tilt_microeq_v2@master",
            slider_idx0("alchemist/spectral_tilt_microeq_v2", "side_air_tilt_db"),
            "Side Air Tilt (dB @ 3.2kHz)",
            -2.0,
            2.5,
            0.0,
            0.0,
            -1.2,
            1.5,
            slew,
            True,
            0.02,
            (0.35, 0.0, 0.0, 0.75, 0.0, -0.25, 0.0, -0.20),
        ),
        ControlChannelSpec(
            "master_cohesion_corr",
            "parmenv",
            0,
            "Alchemist:ms_tube@master",
            slider_idx0("alchemist/ms_tube_side_sculpt", "cohesion_corr"),
            "MS Tube >6k Cohesion Corr",
            0.20,
            0.85,
            0.50,
            0.56,
            0.38,
            0.82,
            0.10,
            False,
            0.01,
            (0.04, 0.0, 0.0, 0.0, -0.05, 0.10, 0.0, 0.05),
        ),
        ControlChannelSpec(
            "master_max_side_tuck_db",
            "parmenv",
            0,
            "Alchemist:ms_tube@master",
            slider_idx0("alchemist/ms_tube_side_sculpt", "max_side_tuck_db"),
            "MS Tube >6k Max Side Tuck (dB)",
            0.0,
            10.0,
            4.0,
            2.4,
            1.2,
            4.0,
            slew,
            True,
            0.02,
            (-0.25, 0.0, 0.0, -0.30, -0.15, 0.55, 0.0, 0.35),
        ),
        ControlChannelSpec(
            "master_side_deess_cut_db",
            "parmenv",
            0,
            "Alchemist:ms_tube@master",
            slider_idx0("alchemist/ms_tube_side_sculpt", "side_deess_cut_db"),
            "MS Tube Side De-Ess Max Cut (dB)",
            0.0,
            6.0,
            2.0,
            1.4,
            0.2,
            3.8,
            slew,
            True,
            0.02,
            (0.20, 0.0, 0.0, 0.30, 0.0, 0.10, 0.10, 0.70),
        ),
        ControlChannelSpec(
            "master_unmask_tame_pct",
            "parmenv",
            0,
            "Alchemist:unmask_eq@master",
            slider_idx0("alchemist/auditory_unmask_eq", "unmask_tame_pct"),
            "Unmask EQ Tame (%)",
            0.0,
            100.0,
            30.0,
            26.0,
            12.0,
            56.0,
            3.5,
            False,
            0.25,
            (3.0, 0.0, 0.0, 4.0, 0.0, 0.0, 3.0, 9.0),
        ),
        ControlChannelSpec(
            "master_lim_sust_rel_ms",
            "parmenv",
            0,
            "Alchemist:adaptive_dual_limiter@master",
            slider_idx0("alchemist/adaptive_dual_limiter", "sust_rel_ms"),
            "Adaptive Sustain Release (ms)",
            60.0,
            220.0,
            115.0,
            125.0,
            112.0,
            165.0,
            6.0,
            False,
            0.5,
            (3.0, 4.0, 0.0, 8.0, 0.0, 0.0, 3.0, 4.0),
        ),
        ControlChannelSpec(
            "gtr_ms_wide_trim_db",
            "parmenv",
            1,
            "AMX:gtr_ms_stage",
            slider_idx0("alchemist/banded_ms_stage", "wide_trim"),
            "Wide Broadband Side Trim (dB)",
            -6.0,
            4.0,
            0.0,
            0.0,
            -2.2,
            2.0,
            slew,
            True,
            0.02,
            (0.45, 0.0, 0.0, 0.85, 0.0, -0.40, 0.0, -0.20),
        ),
        ControlChannelSpec(
            "gtr_ms_side_pres_db",
            "parmenv",
            1,
            "AMX:gtr_ms_stage",
            slider_idx0("alchemist/banded_ms_stage", "s_pres"),
            "Side Presence 2.5kHz (dB)",
            -8.0,
            4.0,
            -2.0,
            -1.0,
            -3.0,
            0.8,
            slew,
            True,
            0.02,
            (0.0, 0.0, 0.0, -0.20, 0.0, -0.20, 0.0, -0.75),
        ),
        ControlChannelSpec(
            "fdn_depth_bloom_db",
            "parmenv",
            1,
            "AMX:fdn_depth_aux",
            slider_idx0("alchemist/fdn_depth", "wet_db"),
            "Wet Gain (dB)",
            -40.0,
            0.0,
            -12.0,
            -1.5,
            -5.0,
            2.5,
            slew,
            True,
            0.02,
            (-1.2, -0.4, 0.0, -1.6, 0.0, 0.0, 0.0, 0.0),
        ),
    ]
    ride_map = _resolve_ride_track_map(role_tracks, protected_vol_tracks=prot_vol)
    for key, role_k, suffix, t0_db, lo, hi, pw8 in (
        (
            "bus_vol_guitars_db",
            "rhythm_gtr",
            "guitars",
            0.0,
            -1.8,
            1.5,
            (0.25, 0.0, -0.45, 0.65, 0.0, 0.0, 0.0, -0.20),
        ),
        (
            "bus_vol_lead_db",
            "lead_gtr",
            "lead",
            0.0,
            -0.5,
            2.0,
            (0.0, 0.0, 0.65, 0.20, 0.0, 0.0, 0.0, 0.0),
        ),
        (
            "bus_vol_drums_db",
            "drums",
            "drums",
            0.0,
            -1.2,
            1.5,
            (0.15, 0.10, 0.0, 0.45, 0.0, 0.0, 0.0, 0.0),
        ),
        (
            "bus_vol_bass_db",
            "bass",
            "bass",
            0.0,
            -1.5,
            2.0,
            (0.35, 0.15, 0.0, 0.70, 0.15, 0.0, 0.0, 0.0),
        ),
        (
            "bus_vol_kick_db",
            "kick",
            "kick",
            0.0,
            -1.5,
            1.8,
            (0.15, 0.10, -0.10, 0.45, 0.15, 0.0, 0.0, 0.0),
        ),
        (
            "bus_vol_snare_db",
            "snare",
            "snare",
            0.0,
            -1.5,
            1.8,
            (0.10, 0.15, -0.10, 0.40, 0.0, 0.0, 0.0, -0.10),
        ),
        (
            "bus_vol_clean_gtr_db",
            "clean_gtr",
            "clean_gtr",
            0.0,
            -1.8,
            2.0,
            (-0.55, -0.35, 0.0, -0.45, 0.0, 0.25, 0.0, 0.0),
        ),
        (
            "bus_vol_synths_db",
            "synths",
            "synths",
            0.0,
            -1.8,
            2.0,
            (-0.30, -0.15, 0.35, 0.15, 0.0, 0.25, -0.15, 0.0),
        ),
    ):
        tid = ride_map.get(role_k)
        if tid is not None:
            chs.append(
                ControlChannelSpec(
                    key,
                    "volenv2",
                    int(tid),
                    "",
                    0,
                    f"T{tid}_{suffix}_ctrl_vol",
                    -2.0,
                    2.0,
                    0.0,
                    t0_db,
                    lo,
                    hi,
                    slew,
                    True,
                    0.003,
                    pw8,
                )
            )
    return chs


def _compress_with_slew_guarantee(
    times_proj: np.ndarray,
    values: np.ndarray,
    tol: float,
    max_slew: float,
    *,
    is_linear_gain: bool,
) -> tuple[list[tuple[float, float, int]], float]:
    """RDP-compress envelope while strictly guaranteeing post-RDP slew `<= max_slew`."""
    cur_tol = max(1e-6, float(tol))
    pts = list(ac.rdp_compress_envelope(times_proj, values, tol=cur_tol))
    slew = ac.measure_envelope_max_slew(pts, is_linear_gain=is_linear_gain)
    for _ in range(4):
        if max_slew <= 0.0 or slew <= max_slew + 1e-5:
            break
        cur_tol *= 0.35
        pts = list(ac.rdp_compress_envelope(times_proj, values, tol=cur_tol))
        slew = ac.measure_envelope_max_slew(pts, is_linear_gain=is_linear_gain)
    return pts, slew


def compile_control_field_to_ops(
    field: NeuralMixControlField,
    traj: Trajectory8D,
    base_ops: Sequence[Mapping[str, Any]],
    *,
    max_slew_db_s: float = CONTROL_FIELD_SLEW_CAP_DB_S,
    protected_fx: Sequence[Mapping[str, Any]] | None = None,
    protected_vol_tracks: Sequence[int] | None = None,
    src_rpp: str | Path | None = None,
    song_t0_rpp: float | None = None,
    song_name: str | None = None,
    zero_artist_fx_touches: bool = True,
    recipe_label: str = "Alchemist 2.0 Neural Control Field",
) -> CompiledControlField:
    """Compile `NeuralMixControlField` over `Trajectory8D` into native `<VOLENV2>` & `<PARMENV>`."""
    t_s = np.asarray(traj.times_s, dtype=np.float64)
    phi_8d = np.asarray(traj.phi_8d, dtype=np.float64)
    if phi_8d.ndim != 2 or phi_8d.shape[1] != 8 or len(phi_8d) != len(t_s):
        raise ValueError(
            f"Expected phi_8d (T, 8) matching times_s (T,), got {phi_8d.shape} vs {t_s.shape}."
        )
    t0 = float(traj.song_t0_rpp if song_t0_rpp is None else song_t0_rpp)
    t_proj = t_s + t0
    slew_cap = (
        min(float(max_slew_db_s), CONTROL_FIELD_SLEW_CAP_DB_S)
        if max_slew_db_s > 0
        else CONTROL_FIELD_SLEW_CAP_DB_S
    )

    prot_slots: set[tuple[int, int]] = set()
    prot_names: set[tuple[int, str]] = set()
    for pfx in list(protected_fx or ()) + (
        ac.discover_protected_fx_from_rpp(src_rpp) if src_rpp else []
    ):
        pt = int(pfx.get("track", pfx.get("track_idx", -1)))
        if pfx.get("slot") is not None or pfx.get("fx_slot") is not None:
            prot_slots.add((pt, int(pfx.get("slot", pfx.get("fx_slot")))))
        for nk in ("name", "fx", "fx_name", "custom_name"):
            if pfx.get(nk):
                prot_names.add((pt, str(pfx[nk]).strip().lower()))
    prot_vol = {int(t) for t in (protected_vol_tracks or ())}

    new_ops = [copy.deepcopy(dict(o)) for o in base_ops]
    if zero_artist_fx_touches:
        filtered: list[dict[str, Any]] = []
        for op2 in new_ops:
            if op2.get("op") == "set_fx_bypass":
                bt, bfl = int(op2.get("track", -1)), str(op2.get("fx", "")).strip().lower()
                bsl = int(bfl[1:]) if bfl.startswith("#") and bfl[1:].isdigit() else None
                if (bt, bfl) in prot_names or (bsl is not None and (bt, bsl) in prot_slots):
                    continue
            filtered.append(op2)
        new_ops = filtered

    inserted = [
        (
            int(o.get("track", 0)),
            str(o.get("custom_name", "")).lower(),
            str(o.get("js_path", "")).lower(),
        )
        for o in new_ops
        if o.get("op") == "insert_jsfx"
    ]
    curves = field.evaluate_trajectory_np(phi_8d)

    vol_envs: list[dict[str, Any]] = []
    skipped_flat_volenv2: list[dict[str, Any]] = []
    parmenv_ops: list[dict[str, Any]] = []
    max_db_slew = 0.0
    min_volenv2_dyn_range_db = 0.15

    for ch in field.channels:
        if not _is_phase_safe_channel(ch):
            raise ac.ArtistFXProtectionError(
                f"Refusing unsafe automation channel {ch.key} ({ch.fx_match}:{ch.label})."
            )
        raw_v = curves[ch.key]
        if ch.kind == "volenv2":
            if int(ch.track) == 0 or int(ch.track) in prot_vol:
                raise ac.ArtistFXProtectionError(
                    f"Refusing VOLENV2 on protected/master track T{ch.track} ({ch.label})."
                )
            r = min(float(ch.max_rate_per_s), slew_cap) if ch.max_rate_per_s > 0 else slew_cap
            # Enforce zero-mean dynamic rides: subtract song-wide mean DC offset per track
            raw_arr = np.asarray(raw_v, dtype=np.float64)
            raw_centered = raw_arr - (float(np.mean(raw_arr)) if len(raw_arr) else 0.0)
            db_c = np.clip(
                ac.slew_limit_curve(t_s, np.clip(raw_centered, ch.clip_lo, ch.clip_hi), r * 0.94),
                ch.clip_lo,
                ch.clip_hi,
            )
            if len(db_c):
                db_c = np.clip(db_c - float(np.mean(db_c)), ch.clip_lo, ch.clip_hi)
            dyn_range_db = float(np.max(db_c) - np.min(db_c)) if len(db_c) else 0.0
            if dyn_range_db < min_volenv2_dyn_range_db:
                skipped_flat_volenv2.append(
                    {
                        "key": ch.key,
                        "track": int(ch.track),
                        "dynamic_range_db": round(dyn_range_db, 4),
                    }
                )
                continue
            pts, so = _compress_with_slew_guarantee(
                t_proj, 10.0 ** (db_c / 20.0), ch.rdp_tol, r, is_linear_gain=True
            )
            if t0 > 0.0 and pts:
                p_in = max(4.0, abs(float(db_c[0])) / (r * 0.92) + 0.5)
                p_out = max(4.0, abs(float(db_c[-1])) / (r * 0.92) + 0.5)
                if pts[0][0] > p_in + 0.1:
                    pts = [(0.0, 1.0, 0), (round(pts[0][0] - p_in, 3), 1.0, 0), *pts]
                pts.append((round(pts[-1][0] + p_out, 3), 1.0, 0))
                so = ac.measure_envelope_max_slew(pts, is_linear_gain=True)
            max_db_slew = max(max_db_slew, so)
            vol_envs.append(
                {
                    "key": ch.key,
                    "track": int(ch.track),
                    "label": ch.label,
                    "points": pts,
                    "n_points": len(pts),
                    "db_min": round(float(np.min(db_c)), 4),
                    "db_max": round(float(np.max(db_c)), 4),
                    "db_mean": round(float(np.mean(db_c)), 4),
                    "dynamic_range_db": round(dyn_range_db, 4),
                    "max_slew_db_s": round(so, 5),
                }
            )
            new_ops.append(
                {
                    "op": "insert_vol_automation",
                    "track": int(ch.track),
                    "env_tag": "VOLENV2",
                    "points": pts,
                    "note": f"NeuralControlField VOLENV2 ({ch.label}, slew<={r:.2f}dB/s, {len(pts)} pts)",
                }
            )
        else:
            ps_guard = ac.ParamCurveSpec(
                ch.track,
                ch.fx_match,
                ch.param_idx,
                ch.label,
                ch.min_v,
                ch.max_v,
                ch.mid_v,
                ch.theta0,
                (0.0, 0.0, 0.0, 0.0),
                ch.clip_lo,
                ch.clip_hi,
                ch.max_rate_per_s,
                ch.rdp_tol,
                ch.is_db,
                ch.slot_num,
            )
            if not ac._guard_artist_fx(ps_guard, inserted, prot_slots, prot_names):
                continue
            lo, hi = max(ch.min_v, ch.clip_lo), min(ch.max_v, ch.clip_hi)
            r = (
                min(ch.max_rate_per_s, slew_cap)
                if (ch.is_db and ch.max_rate_per_s > 0)
                else (slew_cap if ch.is_db else ch.max_rate_per_s)
            )
            v_c = (
                np.clip(ac.slew_limit_curve(t_s, np.clip(raw_v, lo, hi), r * 0.94), lo, hi)
                if r > 0
                else np.clip(raw_v, lo, hi)
            )
            pts, so = _compress_with_slew_guarantee(
                t_proj, v_c, ch.rdp_tol, r if ch.is_db else 0.0, is_linear_gain=False
            )
            if ch.is_db:
                max_db_slew = max(max_db_slew, so)
            parmenv_ops.append(
                {
                    "op": "insert_parmenv",
                    "key": ch.key,
                    "track": int(ch.track),
                    "fx_match": ch.fx_match,
                    "param_idx": int(ch.param_idx),
                    "label": ch.label,
                    "min_v": float(ch.min_v),
                    "max_v": float(ch.max_v),
                    "mid_v": float(ch.mid_v),
                    "points": pts,
                    "n_points": len(pts),
                    "val_min": round(float(np.min(v_c)), 4),
                    "val_max": round(float(np.max(v_c)), 4),
                    "is_db": bool(ch.is_db),
                    "max_slew_per_s": round(so, 5),
                }
            )
    recipe = {
        "iteration": "alchemist2_neural_control_field",
        "label": recipe_label,
        **({"song": song_name} if song_name else {}),
        "ops": new_ops,
    }
    telemetry = {
        "enabled": True,
        "backend": "neural_control_field_r4",
        "rank": int(field.rank),
        "phi_dim": int(field.in_dim),
        "tau_s": float(traj.tau_s),
        "max_db_slew_observed": round(max_db_slew, 5),
        "slew_cap_db_s": slew_cap,
        "slew_bound_ok": bool(max_db_slew <= slew_cap + 1e-4),
        "phi_slope_bound_ok": bool(traj.max_slope_bound_ok),
        "n_volenv2": len(vol_envs),
        "skipped_flat_volenv2": skipped_flat_volenv2,
        "n_parmenv": len(parmenv_ops),
        "channels": [ch.key for ch in field.channels],
    }
    return CompiledControlField(
        ops=new_ops,
        parmenv_ops=parmenv_ops,
        vol_envelopes=vol_envs,
        recipe=recipe,
        telemetry=telemetry,
    )
