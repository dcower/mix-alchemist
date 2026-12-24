"""Recipe compiler & strict op-budget pruner for `DiffMixGraph` pruned states.

Converts a locked/pruned `DiffMixGraph` state dict into `<= max_ops`
`rpp_splicer`-valid, artist-FX-safe recipe ops without dropping Track-0
mastering plugins or leaving orphaned `add_send` routing ops.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mix_alchemist.engine import diff_master_chain as dmc
from mix_alchemist.engine.dsp_plugin_spec import (
    DSP_PLUGIN_SPECS,
    evaluate_dead_fx,
    get_slider_val,
    validate_recipe_ops_sliders,
)

CLEAN_MASTER_JSFX: tuple[str, ...] = (
    "alchemist/elliptical_ms_eq",
    "alchemist/spectral_tilt_microeq_v2",
    "alchemist/auditory_unmask_eq",
    "alchemist/ms_tube_side_sculpt",
    "alchemist/sub_contour",
    "alchemist/adaptive_dual_limiter",
)
DEHARSH_JSFX_PATH = "alchemist/spectral_deharsh"
STEM_ALIGN_JSFX = "alchemist/stem_trim_align"
FDN_JSFX_PATH = "alchemist/fdn_depth"
LFO_STABILIZER_JSFX = "alchemist/sub_lfo_stabilizer"
DEFAULT_MAX_OPS_FLOOR: int = 88
_PAIRED_JSFX = frozenset(
    {
        "alchemist/sub_pocket_sc",
        "alchemist/bark_unmask_eq",
        FDN_JSFX_PATH,
    }
)


def default_max_ops_for_nodes(n_nodes: int) -> int:
    """Scale default creative op budget with active node count (88 for <=17, 114 for 26, 135 for 33)."""
    return max(DEFAULT_MAX_OPS_FLOOR, 3 * max(0, int(n_nodes)) + 36)


def default_max_room_sends_for_nodes(n_nodes: int) -> int:
    """Scale FDN room-send fan-in cap softly with node count (2 for <=23, 3 for 26, 4 for 33, max 6)."""
    return max(2, min(6, max(0, int(n_nodes)) // 8))


def is_raw_strip_bypass_op(op: Mapping[str, Any]) -> bool:
    """Return True if `op` is a `raw_strip` FX bypass (excluded from creative `max_ops` cap)."""
    return (
        str(op.get("op", "")) in ("set_fx_bypass", "bypass_fx")
        and "raw_strip" in str(op.get("note", "")).lower()
    )


def clean_master_params_to_ops(
    params: Mapping[str, float],
    *,
    safe_ceiling_dbtp: float = -1.02,
    fast_screen: bool = False,
) -> list[dict[str, Any]]:
    """Compile CleanMasterRackV2 parameters to the 6 clean non-reactive Track-0 JSFX ops."""

    def _g(*ns, d=0.0):
        return next((float(params[n]) for n in ns if n in params), float(d))

    ceil = round(
        max(
            -1.35,
            min(
                _g(
                    "tp_ceiling_db",
                    "master_adaptive_limiter.tp_ceiling_db",
                    d=min(safe_ceiling_dbtp, -1.02),
                ),
                float(safe_ceiling_dbtp),
                -1.02,
            ),
        ),
        4,
    )
    svf = [
        round(_g(nm, f"master_microeq.{nm}", d=(_g("low_shelf_db", d=0.0) if i < 2 else 0.0)), 3)
        for i, nm in enumerate(dmc._SVF10_NAMES)
    ]
    svf[0], svf[9] = min(svf[0], 2.2), min(svf[9], 1.5)
    ellip_loud = max(0.0, min(100.0, _g("ellip_mono_pct", d=38.0)))
    svf_kw = dict(zip(dmc._SVF10_NAMES, svf, strict=False))
    specs = (
        (
            CLEAN_MASTER_JSFX[0],
            "Alchemist:elliptical_ms@master",
            DSP_PLUGIN_SPECS[CLEAN_MASTER_JSFX[0]].pack_sliders(
                mono_below_hz=round(
                    _g("mono_below_hz", "master_elliptical.mono_below_hz", d=122.0), 1
                ),
                ellip_mono_pct=round(ellip_loud, 1),
                phase_guard_corr=0.0,
                side_lmid_240_db=round(_g("side_lmid_240_db", d=0.0), 3),
                mid_clar_550_db=round(_g("mid_clar_550_db", d=0.0), 3),
                mid_pres_2k8_db=round(_g("mid_pres_2k8_db", d=0.0), 3),
                side_air_4k_db=round(
                    _g("side_air_4k_db", "master_elliptical.side_air_4k_db", d=0.0), 3
                ),
                side_width_db=round(
                    _g("side_width_db", "master_elliptical.side_width_db", d=0.0), 3
                ),
                mix_pct=100.0,
                width_mode=0.0,
            ),
        ),
        (
            CLEAN_MASTER_JSFX[1],
            "Alchemist:microeq_v2@master",
            DSP_PLUGIN_SPECS[CLEAN_MASTER_JSFX[1]].pack_sliders(
                **svf_kw,
                curve_scale_pct=100.0,
                mid_tilt_db=round(_g("mid_tilt_db", "master_microeq.mid_tilt_db", d=0.0), 3),
                side_air_tilt_db=round(
                    _g("side_air_tilt_db", "master_microeq.side_air_tilt_db", d=0.0), 3
                ),
                quiet_guard_pct=100.0,
                out_trim_db=0.0,
                quiet_bypass_db=-27.0,
                loud_active_db=-19.0,
            ),
        ),
        (
            CLEAN_MASTER_JSFX[2],
            "Alchemist:unmask_eq@master",
            DSP_PLUGIN_SPECS[CLEAN_MASTER_JSFX[2]].pack_sliders(
                unmask_tame_pct=round(_g("unmask_tame_pct", "master_unmask.tame_pct", d=30.0), 1),
                unmask_recover_pct=round(
                    max(18.0, _g("unmask_recover_pct", "master_unmask.recover_pct", d=30.0)), 1
                ),
                unmask_bright_tilt_db=round(
                    _g("unmask_bright_tilt_db", "master_unmask.bright_tilt_db", d=0.25), 3
                ),
                low_limit_hz=95.0,
                high_limit_hz=14000.0,
                unmask_max_move_db=round(
                    _g("unmask_max_move_db", "master_unmask.max_move_db", d=2.5), 2
                ),
                quiet_guard_db=-24.0,
                wet_pct=100.0,
            ),
        ),
        (
            CLEAN_MASTER_JSFX[3],
            "Alchemist:ms_tube@master",
            DSP_PLUGIN_SPECS[CLEAN_MASTER_JSFX[3]].pack_sliders(
                mid_triode_pct=round(_g("mid_triode_pct", "master_tube.mid_triode_pct", d=14.0), 1),
                mid_even_bias_pct=22.0,
                side_pentode_pct=round(
                    min(10.0, _g("side_pentode_pct", "master_tube.side_pentode_pct", d=4.5)), 1
                ),
                side_deess_thresh_db=round(
                    _g("side_deess_thresh_db", "master_tube.side_deess_thresh_db", d=-17.5), 1
                ),
                side_deess_cut_db=round(
                    min(4.5, _g("side_deess_cut_db", "master_tube.side_deess_cut_db", d=1.4)), 2
                ),
                cohesion_corr=round(_g("cohesion_corr", "master_tube.cohesion_corr", d=0.58), 3),
                max_side_tuck_db=round(
                    min(4.5, _g("max_side_tuck_db", "master_tube.max_side_tuck_db", d=2.4)), 2
                ),
                soft_clip_ceil_db=6.0,
                wet_pct=100.0,
                os_mode=1.0 if fast_screen else 0.0,
            ),
        ),
        (
            CLEAN_MASTER_JSFX[4],
            "Alchemist:sub_contour@master",
            DSP_PLUGIN_SPECS[CLEAN_MASTER_JSFX[4]].pack_sliders(
                sub_contrast_pct=round(
                    _g("sub_contrast_pct", "master_sub_contour.contrast_pct", d=18.0), 1
                ),
                mode=0.0,
                sub_gain_db=round(_g("sub_gain_db", "master_sub_contour.gain_db", d=0.45), 3),
                sub_low_hz=20.0,
                sub_high_hz=round(_g("sub_high_hz", "master_sub_contour.high_freq_hz", d=160.0), 1),
                channel_mode=0.0,
                side_contrast_pct=0.0,
                side_mode=0.0,
                monitor=0.0,
                mix_pct=100.0,
            ),
        ),
        (
            CLEAN_MASTER_JSFX[5],
            "Alchemist:adaptive_dual_limiter@master",
            DSP_PLUGIN_SPECS[CLEAN_MASTER_JSFX[5]].pack_sliders(
                input_drive_db=round(
                    _g("input_drive_db", "master_adaptive_limiter.input_drive_db", d=2.4), 3
                ),
                opto_gr_cap_db=round(
                    _g("opto_gr_cap_db", "master_adaptive_limiter.opto_gr_cap_db", d=0.75), 3
                ),
                sub_shave_db=round(
                    min(
                        0.50,
                        max(
                            0.0, _g("sub_shave_db", "master_adaptive_limiter.sub_shave_db", d=0.05)
                        ),
                    ),
                    3,
                ),
                trans_rel_ms=round(
                    _g("trans_rel_ms", "master_adaptive_limiter.trans_rel_ms", d=8.5), 2
                ),
                sust_rel_ms=round(
                    max(115.0, _g("sust_rel_ms", "master_adaptive_limiter.sust_rel_ms", d=125.0)), 1
                ),
                chan_link_pct=92.0,
                tp_ceiling_db=ceil,
                wet_pct=100.0,
                bb_clip_amt=round(
                    min(
                        1.0,
                        max(0.0, _g("bb_clip_amt", "master_adaptive_limiter.bb_clip_amt", d=0.0)),
                    ),
                    3,
                ),
                ms_link_pct=round(
                    min(
                        100.0,
                        max(
                            55.0, _g("ms_link_pct", "master_adaptive_limiter.ms_link_pct", d=100.0)
                        ),
                    ),
                    1,
                ),
            ),
        ),
    )
    ops = [
        {"op": "insert_jsfx", "track": 0, "js_path": jp, "custom_name": cn, "sliders": sl}
        for jp, cn, sl in specs
    ]
    return ops


def _is_dead_noop_jsfx_op(op: Mapping[str, Any]) -> bool:
    """Return True if an `insert_jsfx` op is configured at neutral/no-op settings via shared `evaluate_dead_fx`."""
    return evaluate_dead_fx(op) is not None


def _reaeq_magnitude(op: Mapping[str, Any]) -> float:
    return sum(
        abs(float(b.get("gain_db", 0.0))) + (1.5 if b.get("type") in ("HPF", "LPF") else 0.0)
        for b in (op.get("bands") or ())
    )


def _find_lowest_impact_op(
    ops: Sequence[Mapping[str, Any]],
    root_tids: set[int],
    vols: Mapping[int, float],
) -> int | None:
    """Select the next non-master, unpaired creative op to prune by ascending impact."""
    # Tier 1: non-inverting stem_trim_align micro-trims
    ci, cm = None, 1e9
    for idx_o, o in enumerate(ops):
        if is_raw_strip_bypass_op(o):
            continue
        if o.get("op") == "insert_jsfx" and o.get("js_path") == STEM_ALIGN_JSFX:
            pol_v = get_slider_val(STEM_ALIGN_JSFX, o.get("sliders"), "polarity", 0.0)
            if float(pol_v or 0.0) == 0.0:
                bal_v = float(
                    get_slider_val(STEM_ALIGN_JSFX, o.get("sliders"), "bal_db", 0.0) or 0.0
                )
                dly_v = float(
                    get_slider_val(STEM_ALIGN_JSFX, o.get("sliders"), "delay_ms", 0.0) or 0.0
                )
                m = abs(bal_v) + 2.0 * abs(dly_v)
                if m < cm:
                    cm, ci = m, idx_o
    if ci is not None:
        return ci

    # Tier 2: leaf set_track_vol
    for idx_o, o in enumerate(ops):
        if is_raw_strip_bypass_op(o):
            continue
        if o.get("op") == "set_track_vol" and int(o["track"]) not in root_tids:
            m = abs(float(o["vol_db"]) - float(vols.get(int(o["track"]), 0.0)))
            if m < cm:
                cm, ci = m, idx_o
    if ci is not None:
        return ci

    # Tier 3: leaf insert_reaeq
    for idx_o, o in enumerate(ops):
        if is_raw_strip_bypass_op(o):
            continue
        if o.get("op") == "insert_reaeq" and int(o.get("track", 0)) not in root_tids:
            m = _reaeq_magnitude(o)
            if m < cm:
                cm, ci = m, idx_o
    if ci is not None:
        return ci

    # Tier 4: unpaired non-master DMG JSFX (leaf before root bus)
    for idx_o, o in enumerate(ops):
        if is_raw_strip_bypass_op(o):
            continue
        if (
            o.get("op") == "insert_jsfx"
            and int(o.get("track", 0)) != 0
            and o.get("js_path") not in _PAIRED_JSFX
            and str(o.get("custom_name", "")).startswith("AMX:")
        ):
            m = (0.0 if int(o["track"]) not in root_tids else 10.0) + float(idx_o) * 1e-4
            if m < cm:
                cm, ci = m, idx_o
    if ci is not None:
        return ci

    # Tier 5: root-bus set_track_vol (never Track 0)
    for idx_o, o in enumerate(ops):
        if is_raw_strip_bypass_op(o):
            continue
        if o.get("op") == "set_track_vol" and int(o.get("track", 0)) != 0:
            m = abs(float(o["vol_db"]) - float(vols.get(int(o["track"]), 0.0)))
            if m < cm:
                cm, ci = m, idx_o
    if ci is not None:
        return ci

    # Tier 6: root-bus insert_reaeq (never Track 0)
    for idx_o, o in enumerate(ops):
        if is_raw_strip_bypass_op(o):
            continue
        if o.get("op") == "insert_reaeq" and int(o.get("track", 0)) != 0:
            m = _reaeq_magnitude(o)
            if m < cm:
                cm, ci = m, idx_o
    return ci


def _prune_ops_to_budget(
    ops: list[dict[str, Any]],
    *,
    max_ops: int,
    root_tids: set[int],
    vols: Mapping[int, float],
) -> None:
    """In-place strict budget pruner preserving Track-0 master FX and atomic send pairs."""
    creative_count = sum(1 for o in ops if not is_raw_strip_bypass_op(o))
    while creative_count > int(max_ops):
        ci = _find_lowest_impact_op(ops, root_tids, vols)
        if ci is not None:
            ops.pop(ci)
            creative_count -= 1
            continue

        # Last resort (never drops Track-0 master FX): atomically pop paired (add_send, insert_jsfx)
        pair_popped = False
        for idx_o in range(len(ops) - 1, -1, -1):
            o = ops[idx_o]
            if (
                o.get("op") == "insert_jsfx"
                and int(o.get("track", 0)) != 0
                and o.get("js_path") in _PAIRED_JSFX
            ):
                dt_p = int(o["track"])
                if o.get("js_path") == FDN_JSFX_PATH:
                    drop_idxs = [idx_o] + [
                        j
                        for j, o2 in enumerate(ops)
                        if o2.get("op") == "add_send" and int(o2.get("track", -1)) == dt_p
                    ]
                else:
                    drop_idxs = [idx_o]
                    k_prev = idx_o - 1
                    while (
                        k_prev >= 0
                        and ops[k_prev].get("op") == "add_send"
                        and int(ops[k_prev].get("track", -1)) == dt_p
                    ):
                        drop_idxs.append(k_prev)
                        k_prev -= 1
                for j in sorted(set(drop_idxs), reverse=True):
                    if not is_raw_strip_bypass_op(ops[j]):
                        creative_count -= 1
                    ops.pop(j)
                pair_popped = True
                break
        if not pair_popped:
            break


def compile_to_recipe_ops(
    pruned_state: Mapping[str, Any],
    *,
    base_ops: Sequence[Mapping[str, Any]] | None = None,
    base_vols: Mapping[int, float] | None = None,
    aux_track: int | None = None,
    include_master: bool = True,
    fast_screen: bool = False,
    src_rpp: str | Path | None = None,
    strict_lint: bool = False,
    max_ops: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compile a pruned `DiffMixGraph` state dict into `<= max_ops` `rpp_splicer`-valid, artist-FX-safe ops."""
    specs: Sequence[Any] = pruned_state["specs"]
    eff_max_ops = default_max_ops_for_nodes(len(specs)) if max_ops is None else int(max_ops)
    sparse_tids: set[int] = {int(t) for t in (pruned_state.get("sparse_quiet_tracks") or ())}
    edges: Sequence[Any] = pruned_state.get("edges") or ()
    p = pruned_state["params"]
    ops: list[dict[str, Any]] = [copy.deepcopy(dict(o)) for o in (base_ops or ())]
    vol_op_idx = {int(o["track"]): i for i, o in enumerate(ops) if o.get("op") == "set_track_vol"}
    vols = dict(base_vols or {})

    delays = np.asarray(p["delay_ms"], dtype=np.float64).copy()
    if len(delays) and float(np.min(delays)) < -1e-4:
        md = np.array([s.delay_ok for s in specs], dtype=bool)
        delays[md] = np.clip(delays[md] - float(np.min(delays)), 0.0, 4.0)

    active_eq: list[dict[str, Any]] = []
    pruned_eq: list[str] = []
    active_align: list[dict[str, Any]] = []
    active_room: list[dict[str, Any]] = []
    eq_specs = (
        (
            ("g_lm", "f_lm", 0.95, "Band"),
            ("g_mid", "f_mid", 0.90, "Band"),
            ("g_pr", "f_pr", 1.00, "Band"),
            ("g_air", "f_air", 1.20, "HighShelf"),
        )
        if pruned_state.get("n_eq_bands") == 5
        else (
            ("g_lm", "f_lm", 1.05, "Band"),
            ("g_pr", "f_pr", 1.00, "Band"),
            ("g_air", "f_air", 1.20, "HighShelf"),
        )
    )

    for i, sp in enumerate(specs):
        t, fdb = sp.track_idx, float(p["fader_db"][i])
        if abs(fdb) >= 0.05:
            op_v = {
                "op": "set_track_vol",
                "track": t,
                "vol_db": round(float(vols.get(t, 0.0)) + fdb, 3),
                "note": f"DiffMixGraph fader {sp.name} ({fdb:+.2f} dB)",
            }
            if t in vol_op_idx:
                ops[vol_op_idx[t]] = op_v
            else:
                ops.append(op_v)
        bal, dms, inv = (
            float(p["pan_db"][i]),
            float(max(0.0, delays[i])),
            (1 if float(p["pol"][i]) < 0.0 else 0),
        )
        if t in sparse_tids:
            bal, dms = 0.0, 0.0
        if abs(bal) >= 0.05 or dms >= 0.02 or inv == 1:
            ops.append(
                {
                    "op": "insert_jsfx",
                    "track": t,
                    "js_path": STEM_ALIGN_JSFX,
                    "sliders": DSP_PLUGIN_SPECS[STEM_ALIGN_JSFX].pack_sliders(
                        bal_db=round(bal, 3),
                        delay_ms=round(dms, 3),
                        polarity=float(inv),
                    ),
                    "custom_name": f"AMX:align@{sp.name}",
                }
            )
            active_align.append(
                {
                    "track": t,
                    "name": sp.name,
                    "bal_db": round(bal, 2),
                    "delay_ms": round(dms, 3),
                    "invert": bool(inv),
                }
            )
        bands = (
            [
                {
                    "type": "HPF",
                    "freq_hz": round(float(p["f_hp"][i]), 1),
                    "gain_db": 0.0,
                    "bw_oct": 1.41,
                    "enabled": True,
                }
            ]
            if float(p["hpf_g"][i]) >= 0.5
            else []
        )
        bands += [
            {
                "type": bt,
                "freq_hz": round(float(p[fk][i]), 1),
                "gain_db": round(float(p[gk][i]), 2),
                "bw_oct": bw,
                "enabled": True,
            }
            for gk, fk, bw, bt in eq_specs
            if abs(float(p[gk][i])) >= 0.12
        ]
        if "lpf_g" in p and float(p["lpf_g"][i]) >= 0.5:
            bands.append(
                {
                    "type": "LPF",
                    "freq_hz": round(float(p["f_lpf"][i]), 1),
                    "gain_db": 0.0,
                    "bw_oct": 1.41,
                    "enabled": True,
                }
            )
        if bands:
            ops.append(
                {
                    "op": "insert_reaeq",
                    "track": t,
                    "custom_name": f"AMX:eq@{sp.name}",
                    "bands": bands,
                }
            )
            active_eq.append({"track": t, "name": sp.name, "bands": bands})
        else:
            pruned_eq.append(sp.name)
        if (rs_i := float(p["room_s"][i])) >= 0.015:
            active_room.append(
                {
                    "track": t,
                    "name": sp.name,
                    "send_lin": round(rs_i, 4),
                    "send_db": round(20.0 * math.log10(rs_i), 2),
                }
            )

    pruned_dead_fx = 0
    for o in pruned_state.get("leaf_ops") or ():
        if (
            o.get("op") == "insert_jsfx"
            and o.get("js_path") == LFO_STABILIZER_JSFX
            and int(o.get("track", -1)) in sparse_tids
        ):
            continue
        if _is_dead_noop_jsfx_op(o):
            pruned_dead_fx += 1
            continue
        ops.append(copy.deepcopy(o))

    es = np.asarray(p["edge_sig"], dtype=np.float64)
    mid_groups: dict[tuple[int, float, float, str], list[tuple[int, int, Any]]] = {}
    mid_order: list[tuple[int, float, float, str]] = []
    for ei, edge in enumerate(edges):
        st, dt = specs[edge.src_idx].track_idx, specs[edge.dst_idx].track_idx
        if edge.kind == "sub_pocket" and float(4.5 * es[ei, 0]) >= 0.20:
            w_val = round(float(24.0 * es[ei, 2]), 1) if specs[edge.dst_idx].role == "bass" else 0.0
            ops += [
                {
                    "op": "add_send",
                    "track": dt,
                    "src_track": st,
                    "vol_db": 0.0,
                    "mode": 3,
                    "src_chan": 0,
                    "dst_chan": 2,
                },
                {
                    "op": "insert_jsfx",
                    "track": dt,
                    "js_path": "alchemist/sub_pocket_sc",
                    "sliders": DSP_PLUGIN_SPECS["alchemist/sub_pocket_sc"].pack_sliders(
                        xover_hz=round(float(85.0 + 95.0 * es[ei, 1]), 1),
                        sc_thresh_db=-20.0,
                        max_duck_db=round(float(4.5 * es[ei, 0]), 2),
                        att_ms=1.0,
                        rel_ms=22.0,
                        warmth_pct=w_val,
                        sub_mono_force=1.0,
                    ),
                    "custom_name": f"AMX:sub_pocket_T{st}_T{dt}",
                },
            ]
        elif edge.kind == "mid_unmask" and float(4.5 * es[ei, 0]) >= 0.25:
            gkey = (dt, round(float(edge.lo_hz), 1), round(float(edge.hi_hz), 1), str(edge.mode))
            if gkey not in mid_groups:
                mid_groups[gkey] = []
                mid_order.append(gkey)
            mid_groups[gkey].append((ei, st, edge))
    for gkey in mid_order:
        dt, lo_hz, hi_hz, mode_s = gkey
        grp = mid_groups[gkey]
        sent_srcs: list[int] = []
        for _ei, st, _edge in grp:
            if st not in sent_srcs:
                sent_srcs.append(st)
                ops.append(
                    {
                        "op": "add_send",
                        "track": dt,
                        "src_track": st,
                        "vol_db": 0.0,
                        "mode": 3,
                        "src_chan": 0,
                        "dst_chan": 2,
                    }
                )
        _best_ei, _best_st, best_edge = max(grp, key=lambda item: float(es[item[0], 0]))
        max_cut = max(float(4.5 * es[ei, 0]) for ei, _, _ in grp)
        max_dep = max(float(80.0 * es[ei, 1]) for ei, _, _ in grp)
        src_tag = "+".join(f"T{st}" for st in sent_srcs)
        ops.append(
            {
                "op": "insert_jsfx",
                "track": dt,
                "js_path": "alchemist/bark_unmask_eq",
                "sliders": DSP_PLUGIN_SPECS["alchemist/bark_unmask_eq"].pack_sliders(
                    min_hz=lo_hz,
                    max_hz=hi_hz,
                    max_cut_db=round(max_cut, 2),
                    depth_pct=round(max_dep, 1),
                    margin_db=4.0,
                    att_ms=round(float(getattr(best_edge, "att_ms", 5.0)), 1),
                    rel_ms=round(float(getattr(best_edge, "rel_ms", 55.0)), 1),
                    mid_focus_pct=90.0 if mode_s == "mid_only" else 0.0,
                    zero_sum_pct=50.0,
                    sc_gate_db=round(float(getattr(best_edge, "sc_gate_db", -52.0)), 1),
                    wet_pct=100.0,
                    transient_trig_pct=round(
                        float(getattr(best_edge, "transient_trig_pct", 0.0)), 1
                    ),
                ),
                "custom_name": f"AMX:unmask_{src_tag}_T{dt}",
            }
        )

    for o in pruned_state.get("bus_ops") or ():
        if _is_dead_noop_jsfx_op(o):
            pruned_dead_fx += 1
            continue
        ops.append(copy.deepcopy(o))

    if (sp_raw := pruned_state.get("deharsh_params")) and (
        sl_s := (
            list(sp_raw["sliders"]) if isinstance(sp_raw, Mapping) and "sliders" in sp_raw else []
        )
    ):
        ops += [
            {
                "op": "insert_jsfx",
                "track": int(tid),
                "js_path": DEHARSH_JSFX_PATH,
                "sliders": sl_s,
                "custom_name": f"AMX:spectral_deharsh@T{tid}",
            }
            for tid in (pruned_state.get("deharsh_tracks") or ())
        ]

    for o in pruned_state.get("post_deharsh_ops") or ():
        if _is_dead_noop_jsfx_op(o):
            pruned_dead_fx += 1
            continue
        ops.append(copy.deepcopy(o))

    fdn_sl = DSP_PLUGIN_SPECS[FDN_JSFX_PATH].pack_sliders(
        pre_delay_ms=round(float(p["fdn_pd"]), 2),
        decay_s=round(float(p["fdn_t60"]), 3),
        hf_damp_hz=round(float(p["fdn_damp"]), 1),
        lf_hp_hz=round(float(p["fdn_hp"]), 1),
        stereo_width=round(float(p["fdn_w"]), 3),
        wet_db=0.0,
        fdn_lpf_hz=round(float(p.get("fdn_lpf", 20000.0)), 1),
        er_db=round(float(p.get("fdn_er_db", -60.0)), 2),
    )
    if aux_track is not None and active_room:
        max_room_sends = default_max_room_sends_for_nodes(len(specs))
        active_room = sorted(active_room, key=lambda r: r["send_db"], reverse=True)[:max_room_sends]
        ops.append(
            {
                "op": "insert_jsfx",
                "track": int(aux_track),
                "js_path": FDN_JSFX_PATH,
                "sliders": fdn_sl,
                "custom_name": "AMX:fdn_depth_aux",
            }
        )
        ops += [
            {
                "op": "add_send",
                "track": int(aux_track),
                "src_track": int(r["track"]),
                "vol_db": float(r["send_db"]),
                "mode": 0,
                "src_chan": 0,
                "dst_chan": 0,
            }
            for r in active_room
        ]

    if include_master:
        if pruned_state.get("master_glue_op"):
            ops.append(copy.deepcopy(pruned_state["master_glue_op"]))
        if pruned_state.get("master_mb_op"):
            ops.append(copy.deepcopy(pruned_state["master_mb_op"]))
        ops.extend(
            clean_master_params_to_ops(
                pruned_state.get("master_params") or {},
                safe_ceiling_dbtp=float(pruned_state.get("safe_ceiling_dbtp", -0.82)),
                fast_screen=fast_screen,
            )
        )

    root_tids = {s.track_idx for s in specs if s.parent_idx is None} | (
        {int(aux_track)} if aux_track is not None else set()
    )
    _prune_ops_to_budget(ops, max_ops=eff_max_ops, root_tids=root_tids, vols=vols)

    slider_errors = validate_recipe_ops_sliders(ops, require_registered=False)
    if slider_errors:
        raise ValueError(
            f"DiffMixGraph compiled recipe emitted invalid JSFX sliders: {slider_errors}"
        )

    lint_report = None
    if src_rpp is not None or strict_lint:
        from reaper_kit.rpp.linter import lint_recipe

        lint_report = lint_recipe({"iteration": "dmg_compiled", "ops": ops}, src_rpp=src_rpp)
        if strict_lint and lint_report.get("errors"):
            raise ValueError(f"DiffMixGraph compiled recipe failed lint: {lint_report['errors']}")

    raw_strip_count = sum(1 for o in ops if is_raw_strip_bypass_op(o))
    surviving_eq_tracks = {
        int(o["track"])
        for o in ops
        if o.get("op") == "insert_reaeq" and str(o.get("custom_name", "")).startswith("AMX:eq@")
    }
    surviving_active_eq = sum(1 for sp in specs if sp.track_idx in surviving_eq_tracks)
    surviving_pruned_eq = max(0, len(specs) - surviving_active_eq)
    return ops, {
        "n_stems": len(specs),
        "active_eq_count": surviving_active_eq,
        "pruned_eq_count": surviving_pruned_eq,
        "pruned_dead_fx_count": pruned_dead_fx,
        "pruned_eq_pct": round(100.0 * surviving_pruned_eq / max(1, len(specs)), 1),
        "active_align": active_align,
        "fdn_aux_sliders": fdn_sl,
        "fdn_aux_sends": active_room,
        "op_count": len(ops),
        "creative_op_count": len(ops) - raw_strip_count,
        "raw_strip_op_count": raw_strip_count,
        "effective_max_ops": eff_max_ops,
        "lint_report": lint_report,
        **(
            {"cab_ir_selection": pruned_state["cab_ir_selection"]}
            if pruned_state.get("cab_ir_selection")
            else {}
        ),
    }
