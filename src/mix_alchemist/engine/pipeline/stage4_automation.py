"""Stage 4: continuous automation curve synthesis and compiled graph assembly."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mix_alchemist.engine.contracts import (
    Stage1Context,
    Stage4Output,
)
from mix_alchemist.engine.pipeline.types import Alchemist2Config
from mix_alchemist.engine.pipeline.windowing import (
    _lazy,
    _safe_apply_ops,
)


def _stage4_auto_curves(
    cfg: Alchemist2Config,
    s1: Stage1Context | Mapping[str, Any],
    opt_ops: list[dict[str, Any]],
    *,
    traj: Any = None,
    control_field_state: Mapping[str, Any] | None = None,
) -> Stage4Output:
    if not cfg.use_auto_curves:
        return Stage4Output(
            ops=list(opt_ops),
            parmenv_ops=[],
            vol_envelopes=[],
            traj=None,
            telemetry={"enabled": False},
        )
    ac, dmg_m, sess = _lazy("auto_curves"), _lazy("diff_mix_graph"), s1["session"]
    t0_rpp = float(getattr(sess.base_graph, "song_t0", 0.0) or 0.0)
    # Zero-seam tau=4.5s AutoCurves: NEVER automate IIR elliptical_ms or STFT spectral_deharsh; use sample-accurate utility/volume + ms_tube/unmask/limiter/banded_ms!
    ops_out = list(opt_ops)
    has_drv = any(
        o.get("op") == "insert_jsfx"
        and "master_auto_drive" in str(o.get("custom_name", "")).lower()
        for o in ops_out
    )
    lim_i = next(
        (
            i
            for i, o in enumerate(ops_out)
            if o.get("op") == "insert_jsfx"
            and int(o.get("track", -1)) == 0
            and "adaptive_" in str(o.get("js_path", ""))
        ),
        None,
    )
    if not has_drv and lim_i is not None:
        eff_s4_cap = dmg_m.default_max_ops_for_nodes(len(s1.get("items") or ()))
        if sum(1 for o in ops_out if not dmg_m.is_raw_strip_bypass_op(o)) >= eff_s4_cap:
            dps = _lazy("dsp_plugin_spec")
            ti = next(
                (
                    i
                    for i, o in enumerate(ops_out)
                    if o.get("op") == "insert_jsfx"
                    and "stem_trim_align" in str(o.get("js_path", ""))
                    and float(
                        dps.get_slider_val(
                            "alchemist/stem_trim_align", o.get("sliders"), "polarity", 0.0
                        )
                        or 0.0
                    )
                    == 0.0
                ),
                None,
            )
            if ti is not None:
                ops_out.pop(ti)
                lim_i -= int(ti < lim_i)
        ops_out.insert(
            lim_i,
            {
                "op": "insert_jsfx",
                "track": 0,
                "js_path": "utility/volume",
                "sliders": [0.0, 24.0],
                "custom_name": "Alchemist:master_auto_drive@master",
            },
        )
    ref_meta = s1.get("ref_meta")
    ref_prof = ref_meta.get("ref_profile") if ref_meta is not None else None
    if (
        cfg.use_neural_control_field
        and (ncf := _lazy("neural_control_field", required=False)) is not None
    ):
        h_s4 = (
            1.0
            if (cfg.mode == "fast" and float(getattr(sess, "duration_s", 0.0) or 0.0) > 300.0)
            else (
                0.50
                if (cfg.mode == "fast" and float(getattr(sess, "duration_s", 0.0) or 0.0) > 180.0)
                else 0.25
            )
        )
        trj8 = (
            traj
            if isinstance(traj, ncf.Trajectory8D)
            else ncf.extract_8d_musical_state_trajectory(
                s1["curves_input"],
                sr=sess.sr,
                hop_s=h_s4,
                tau_s=4.5,
                max_slope_per_s=ncf.CONTROL_FIELD_SLEW_CAP_DB_S,
                song_t0_rpp=t0_rpp,
            )
        )
        bg = sess.base_graph
        tid2orig = {int(v): int(k) for k, v in (getattr(bg, "orig_to_tid", {}) or {}).items()}
        prot_vol = {
            int(tid2orig.get(int(tid), int(tid)))
            for tid, tr in (getattr(bg, "tracks", {}) or {}).items()
            if tr.get("volenv") is not None
        }
        role_tracks_s4 = ncf.resolve_unprotected_control_role_tracks(
            sess, s1.get("items") or (), sorted(prot_vol), topology=s1.get("topology")
        )
        chs, rc_diag = ncf.build_control_channel_specs(
            ops_out,
            role_tracks=role_tracks_s4,
            ref_profile=ref_prof,
            traj=trj8,
            protected_vol_tracks=sorted(prot_vol),
            max_slew_db_s=ncf.CONTROL_FIELD_SLEW_CAP_DB_S,
        )
        field = ncf.NeuralMixControlField(chs, rank=ncf.DEFAULT_RANK, device="cpu")
        load_info = (
            field.load_trained_state(control_field_state)
            if (control_field_state is not None and hasattr(field, "load_trained_state"))
            else {"loaded": False, "matched_keys": []}
        )
        comp8 = ncf.compile_control_field_to_ops(
            field,
            trj8,
            ops_out,
            max_slew_db_s=ncf.CONTROL_FIELD_SLEW_CAP_DB_S,
            protected_fx=s1["protected_fx"],
            protected_vol_tracks=sorted(prot_vol),
            song_t0_rpp=t0_rpp,
            song_name=sess.song_name,
        )
        return Stage4Output(
            ops=ops_out,
            parmenv_ops=list(comp8.parmenv_ops),
            vol_envelopes=list(comp8.vol_envelopes),
            traj=trj8,
            telemetry=dict(
                comp8.telemetry,
                tau_s=trj8.tau_s,
                max_slope_ok=trj8.max_slope_bound_ok,
                n_parmenvs=len(comp8.parmenv_ops),
                ref_curves=rc_diag,
                trained_state_loaded=bool(load_info["loaded"]),
                trained_channels_loaded=list(load_info["matched_keys"]),
            ),
        )
    trj = (
        traj
        if (traj is not None and isinstance(traj, Mapping))
        else ac.extract_musical_state_trajectory(
            s1["curves_input"], sr=sess.sr, tau_s=4.5, song_t0_rpp=t0_rpp
        )
    )
    ps, vr, rc_diag = _lazy("ref_curves").build_ref_driven_curve_specs(trj, ref_prof, ops_out)
    comp = ac.compile_context_automation_ops(
        trj["phi"],
        trj["times_s"],
        {"param_specs": ps, "vol_rides": vr},
        ops_out,
        song_t0_rpp=t0_rpp,
        zero_artist_fx_touches=True,
        protected_fx=s1["protected_fx"],
        song_name=sess.song_name,
    )
    return Stage4Output(
        ops=ops_out,
        parmenv_ops=list(comp["parmenv_ops"]),
        vol_envelopes=list(comp.get("vol_envelopes", [])),
        traj=trj,
        telemetry=dict(
            comp.get("telemetry", {}),
            enabled=True,
            tau_s=trj["tau_s"],
            max_slope_ok=trj["max_slope_bound_ok"],
            n_parmenvs=len(comp["parmenv_ops"]),
            ref_curves=rc_diag,
        ),
    )


def _build_compiled_graph(sess: Any, s4: Mapping[str, Any]) -> Any:
    ac, g_probe = _lazy("auto_curves", required=False), sess.base_graph.clone()
    valid_ops = _safe_apply_ops(g_probe, s4["ops"])
    return (
        ac.apply_compiled_to_graph(
            sess.base_graph,
            {
                "recipe": {"ops": valid_ops},
                "vol_envelopes": list(s4.get("vol_envelopes", ())),
                "parmenvs": list(s4["parmenv_ops"]),
            },
        )
        if (ac and hasattr(ac, "apply_compiled_to_graph"))
        else g_probe
    )
