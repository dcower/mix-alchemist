"""Bus role resolution, master/bus parameter mutation, and clarity insertion for Stage-3B."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

from reaper_kit.render import renderer as hfm

from mix_alchemist.engine.dsp_plugin_spec import DSP_PLUGIN_SPECS, get_slider_val, set_slider_vals
from mix_alchemist.engine.polish.bus_extract import (
    _MASTER_SPEC,
    _clamp,
)
from mix_alchemist.engine.track_topology import TrackTopology


def _find_op(
    ops: list[dict[str, Any]], op_type: str, track: int, match: str | None = None
) -> dict[str, Any] | None:
    return next(
        (
            o
            for o in ops
            if o.get("op") == op_type
            and int(o.get("track", -1)) == int(track)
            and (
                match is None
                or match in str(o.get("js_path", ""))
                or match in str(o.get("custom_name", ""))
            )
        ),
        None,
    )


def apply_master_vec(
    base_ops: Sequence[Mapping[str, Any]], vec: Mapping[str, float], *, safe_limiter: bool = False
) -> list[dict[str, Any]]:
    """Apply clamped delta updates to Track-0 CleanMasterRackV2 JSFX sliders (strictly 0 new ops)."""
    ops = [copy.deepcopy(dict(o)) for o in base_ops]
    for k, dv in vec.items():
        if k in _MASTER_SPEC:
            jp, skey, lo, hi, _ = _MASTER_SPEC[k]
            if (op := _find_op(ops, "insert_jsfx", 0, jp)) is not None and (
                cur := get_slider_val(jp, op.get("sliders"), skey)
            ) is not None:
                set_slider_vals(op, {skey: round(_clamp(cur + float(dv), lo, hi), 4)})
    if (
        safe_limiter
        and (lm := _find_op(ops, "insert_jsfx", 0, "alchemist/adaptive_dual_limiter")) is not None
        and len(lm_sl := lm.get("sliders") or ()) >= 7
    ):
        jp_l = "alchemist/adaptive_dual_limiter"

        def _gv(k, d):
            return float(get_slider_val(jp_l, lm_sl, k, d) or d)

        upd = {
            "sub_shave_db": round(min(_gv("sub_shave_db", 0.0), 0.10), 4),
            "sust_rel_ms": round(max(_gv("sust_rel_ms", 115.0), 115.0), 2),
            "chan_link_pct": round(max(_gv("chan_link_pct", 92.0), 92.0), 1),
            "tp_ceiling_db": round(_clamp(_gv("tp_ceiling_db", -1.32), -1.32, -1.02), 4),
        }
        if len(lm_sl) >= 9:
            upd["bb_clip_amt"] = round(min(_gv("bb_clip_amt", 0.0), 0.03), 4)
        if len(lm_sl) >= 10:
            upd["ms_link_pct"] = round(max(_gv("ms_link_pct", 98.5), 98.5), 1)
        set_slider_vals(lm, upd)
    return ops


def _apply_bus_delta(
    base_ops: Sequence[Mapping[str, Any]], delta: Mapping[str, Any]
) -> list[dict[str, Any]]:
    ops = apply_master_vec(
        base_ops, delta.get("master") or {}, safe_limiter=bool(delta.get("safe_limiter", False))
    )
    for t, dv in (delta.get("vol") or {}).items():
        if t is not None and (op := _find_op(ops, "set_track_vol", int(t))) is not None:
            op["vol_db"] = round(_clamp(float(op["vol_db"]) + float(dv), -24.0, 12.0), 3)
    for (t, match), sd in (delta.get("js") or {}).items():
        if t is not None and (op := _find_op(ops, "insert_jsfx", int(t), match)) is not None:
            sl = list(op.get("sliders") or [])
            for k, v in sd.items():
                if 0 <= (idx := int(k) - 1) < len(sl):
                    sl[idx] = round(
                        max(0.0, float(sl[idx]) + float(v))
                        if ("unmask_eq" in str(match) and int(k) == 1)
                        else float(sl[idx]) + float(v),
                        4,
                    )
            op["sliders"] = sl
    return ops


def _ensure_stage3b_topology(
    sess: Any, g_raw: hfm.Graph | None = None, topology: TrackTopology | None = None
) -> TrackTopology:
    if topology is not None:
        return topology
    if (
        bg := g_raw if g_raw is not None else getattr(sess, "base_graph", None)
    ) is not None and getattr(bg, "tracks", None):
        return TrackTopology.from_stage1(bg, sess, ())
    return TrackTopology.from_stem_specs(
        [
            {"track_idx": int(k), "name": f"T{k}", "role": str(v)}
            for k, v in (getattr(sess, "role_map", None) or {}).items()
            if str(k).lstrip("-").isdigit()
        ]
    )


def _track_duty_fraction(tr_orig: int, sess: Any, topo: TrackTopology) -> float | None:
    secs = (
        list(sess.all_sections()) if callable(getattr(sess, "all_sections", None)) else []
    ) or list(getattr(sess, "sections_opt", None) or ())
    if with_stems := [s for s in secs if getattr(s, "active_stems", None)]:
        tgt = {int(tr_orig), *topo.descendants(int(tr_orig))}
        return float(
            sum(
                1
                for s in with_stems
                if any(int(t) in tgt for t in (getattr(s, "active_stems", None) or ()))
            )
        ) / float(len(with_stems))
    return (
        float(t_info.active_frac)
        if (
            (t_info := topo.by_tid.get(int(tr_orig))) is not None and t_info.active_frac is not None
        )
        else None
    )


def _resolve_stage3b_roles(
    ops: Sequence[Mapping[str, Any]],
    sess: Any,
    g_raw: hfm.Graph | None = None,
    *,
    topology: TrackTopology | None = None,
) -> dict[str, int | None]:
    topo = _ensure_stage3b_topology(sess, g_raw, topology)
    bt, sbt = getattr(sess, "bus_tracks", {}) or {}, getattr(sess, "sub_bus_tracks", {}) or {}
    vol_ts = {
        int(o["track"])
        for o in ops
        if o.get("op") == "set_track_vol" and o.get("track") is not None
    }

    def _pick(bk, fallback_tid):
        return (
            int(bt[bk])
            if (bt.get(bk) is not None and int(bt[bk]) in vol_ts)
            else (
                fallback_tid
                if (fallback_tid is not None and fallback_tid in vol_ts)
                else (int(bt[bk]) if bt.get(bk) is not None else fallback_tid)
            )
        )

    roles: dict[str, int | None] = {
        "guitars": _pick(
            "guitars",
            topo.rhythm_guitar_target()
            or topo.stereo_bus_for(("guitar", "rhythm_gtr"), allow_graph_only=False),
        ),
        "drums": _pick("drums", topo.stereo_bus_for("drums", allow_graph_only=False)),
        "bass": _pick("bass", topo.stereo_bus_for("bass", allow_graph_only=False)),
        "kick": sbt.get("kick")
        or bt.get("kick")
        or topo.stereo_bus_for("kick", prefer_bus=False, allow_graph_only=False),
        "snare": sbt.get("snare")
        or bt.get("snare")
        or topo.stereo_bus_for("snare", prefer_bus=False, allow_graph_only=False),
        "cymbals": sbt.get("cymbals")
        or topo.cymbal_deharsh_target()
        or topo.stereo_bus_for("cymbals", prefer_bus=False, allow_graph_only=False),
        "overheads": sbt.get("overheads")
        or topo.stereo_bus_for("overheads", prefer_bus=False, allow_graph_only=False),
        "other": _pick(
            "other",
            topo.synth_bus()
            or topo.stereo_bus_for(("synth", "pad", "other"), allow_graph_only=False),
        ),
    }
    for o in ops:
        if o.get("op") == "insert_jsfx" and (tr := int(o.get("track", -1))) > 0:
            jp = str(o.get("js_path", ""))
            rk = (
                "drums"
                if "shell_authority" in jp
                else (
                    "guitars"
                    if "banded_ms_stage" in jp
                    else ("bass" if "band_loudness_shaper" in jp else None)
                )
            )
            if rk is None:
                continue
            t_info, duty_tr = topo.by_tid.get(tr), _track_duty_fraction(tr, sess, topo)
            if duty_tr is not None and duty_tr < 0.25:
                continue
            cur = roles.get(rk)
            if cur is not None and cur != tr:
                c_info = topo.by_tid.get(int(cur))
                cur_bus = (bt.get(rk) is not None and int(cur) == int(bt[rk])) or bool(
                    c_info and c_info.is_bus
                )
                if cur_bus and not bool(t_info and t_info.is_bus):
                    continue
                duty_cur = _track_duty_fraction(int(cur), sess, topo)
                if (duty_tr is not None and duty_tr < 0.40) or (
                    duty_cur is not None and duty_tr is not None and duty_tr < duty_cur
                ):
                    continue
            roles[rk] = tr
    return roles


def insert_generic_bus_clarity(
    base_ops: Sequence[Mapping[str, Any]],
    sess: Any,
    g_raw: hfm.Graph | None = None,
    *,
    max_ops: int | None = None,
    topology: TrackTopology | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Optional 100%-generic role-based bus clarity insertion before master (respects creative `ops <= max_ops`)."""
    from mix_alchemist.engine.diff_recipe_compiler import (
        default_max_ops_for_nodes,
        is_raw_strip_bypass_op,
    )

    topo = _ensure_stage3b_topology(sess, g_raw, topology)
    n_nodes = len(getattr(g_raw, "tracks", ())) if g_raw is not None else len(topo.tracks)
    eff_max_ops = default_max_ops_for_nodes(n_nodes) if max_ops is None else int(max_ops)
    ops, roles = (
        [copy.deepcopy(dict(o)) for o in base_ops],
        _resolve_stage3b_roles(base_ops, sess, g_raw, topology=topo),
    )
    m_idx = next(
        (
            i
            for i, o in enumerate(ops)
            if o.get("op") == "insert_jsfx" and int(o.get("track", -1)) == 0
        ),
        len(ops),
    )
    specs = (
        (
            roles.get("drums"),
            "dyn_punch",
            "alchemist/dyn_punch_deharsh",
            DSP_PLUGIN_SPECS["alchemist/dyn_punch_deharsh"].pack_sliders(
                low_punch_db=0.4,
                snap_db=0.5,
                onset_thresh_db=3.2,
                deharsh_max_cut_db=0.6,
                wet_pct=100.0,
            ),
        ),
        (
            roles.get("guitars"),
            "auditory_unmask",
            "alchemist/auditory_unmask_eq",
            DSP_PLUGIN_SPECS["alchemist/auditory_unmask_eq"].pack_sliders(
                unmask_tame_pct=34.0,
                unmask_recover_pct=28.0,
                unmask_bright_tilt_db=0.12,
                low_limit_hz=180.0,
                high_limit_hz=11000.0,
                unmask_max_move_db=2.1,
                quiet_guard_db=-28.0,
                wet_pct=100.0,
            ),
        ),
        (
            roles.get("cymbals"),
            "ms_tube",
            "alchemist/ms_tube_side_sculpt",
            DSP_PLUGIN_SPECS["alchemist/ms_tube_side_sculpt"].pack_sliders(
                mid_triode_pct=0.0,
                mid_even_bias_pct=0.0,
                side_pentode_pct=0.0,
                side_deess_thresh_db=-18.0,
                side_deess_cut_db=1.0,
                cohesion_corr=0.45,
                max_side_tuck_db=1.8,
                soft_clip_ceil_db=6.0,
                wet_pct=100.0,
            ),
        ),
        (
            roles.get("overheads"),
            "ms_tube",
            "alchemist/ms_tube_side_sculpt",
            DSP_PLUGIN_SPECS["alchemist/ms_tube_side_sculpt"].pack_sliders(
                mid_triode_pct=0.0,
                mid_even_bias_pct=0.0,
                side_pentode_pct=0.0,
                side_deess_thresh_db=-18.0,
                side_deess_cut_db=1.0,
                cohesion_corr=0.45,
                max_side_tuck_db=1.8,
                soft_clip_ceil_db=6.0,
                wet_pct=100.0,
            ),
        ),
    )
    inserted = 0
    for tr, sub, jp, sl in specs:
        if tr is None or _find_op(ops, "insert_jsfx", int(tr), sub) is not None:
            continue
        t_info, duty = topo.by_tid.get(int(tr)), _track_duty_fraction(int(tr), sess, topo)
        if duty is not None and duty < 0.25 and not bool(t_info and t_info.is_bus):
            continue
        if sum(1 for o in ops if not is_raw_strip_bypass_op(o)) >= eff_max_ops:
            trims = [
                (
                    abs(
                        float(
                            get_slider_val(
                                "alchemist/stem_trim_align", o.get("sliders"), "bal_db", 0.0
                            )
                            or 0.0
                        )
                    )
                    + 2.0
                    * abs(
                        float(
                            get_slider_val(
                                "alchemist/stem_trim_align", o.get("sliders"), "delay_ms", 0.0
                            )
                            or 0.0
                        )
                    ),
                    i,
                )
                for i, o in enumerate(ops)
                if o.get("op") == "insert_jsfx" and "stem_trim_align" in str(o.get("js_path", ""))
            ]
            if not trims:
                break
            pi = min(trims)[1]
            ops.pop(pi)
            m_idx -= int(pi < m_idx)
        ops.insert(m_idx, {"op": "insert_jsfx", "track": int(tr), "js_path": jp, "sliders": sl})
        m_idx += 1
        inserted += 1
    return ops, inserted
