"""Stage 3: unified differentiable mix-graph optimization and ASHA/soup multi-branch search."""

from __future__ import annotations

import dataclasses
import inspect
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mix_alchemist.engine.contracts import (
    Stage1Context,
    Stage3Output,
)
from mix_alchemist.engine.pipeline.stage2_warmstart import (
    _resample_opt_tensor,
    _select_checkpoint_steps,
)
from mix_alchemist.engine.pipeline.stage4_automation import _build_compiled_graph
from mix_alchemist.engine.pipeline.types import Alchemist2Config
from mix_alchemist.engine.pipeline.windowing import (
    _lazy,
    _load_user_pref_vec,
    _make_stratified_minibatch_sampler,
    _select_stratified_window_indices,
)


def compute_stage3_step_budget(
    n_steps: int,
    *,
    n_windows: int,
    mb_bs: int,
    k_accum: int,
    full_batch_polish: bool,
    polish_steps: int | None = None,
) -> tuple[int, int]:
    """Compute effective (steps_a, steps_b_eff) for Stage-3 without a hard polish cap."""
    raw_sa = max(1, (int(n_steps) * 2) // 3)
    raw_b = max(1, int(n_steps) - raw_sa)
    sa = max(8, int(round(raw_sa / float(k_accum)))) if (k_accum > 1 and raw_sa >= 12) else raw_sa
    if polish_steps is not None:
        steps_b_eff = max(2, int(polish_steps))
    elif full_batch_polish and n_windows >= 8 and raw_b > 8:
        denom = max(6.0, float(n_windows) * 0.60)
        steps_b_eff = min(raw_b, max(6, int(round(raw_b * max(2, mb_bs) / denom))))
    else:
        steps_b_eff = raw_b
    return sa, steps_b_eff


def _stage3_unified_optimize(
    cfg: Alchemist2Config,
    s1: Stage1Context | Mapping[str, Any],
    warm: Mapping[str, Any],
    *,
    opt_sr_override: int | None = None,
    steps_override: int | None = None,
    seed_delta: Mapping[str, Any] | None = None,
    seed_override: int | None = None,
) -> Stage3Output:
    if seed_override is not None:
        np.random.seed(int(seed_override))
        torch.manual_seed(int(seed_override))
    dj, dmg_m, fdn_m = (
        _lazy("diff_judge"),
        _lazy("diff_mix_graph"),
        _lazy("diff_fdn", required=False),
    )
    sess, items = s1["session"], s1["items"]
    names = [str(it["name"]) for it in items]
    dev = (
        torch.device("cpu")
        if (cfg.dry_run or cfg.device == "cpu")
        else torch.device(
            "mps"
            if (cfg.device in ("auto", "mps") and torch.backends.mps.is_available())
            else "cpu"
        )
    )
    has_vst_opt = bool(cfg.vst_nodes or (s1.get("vst_unlock") or {}).get("enabled"))
    if opt_sr_override is not None:
        opt_sr = int(opt_sr_override) if not has_vst_opt else int(sess.sr)
    else:
        opt_sr = (
            24000
            if (cfg.mode == "fast" and not cfg.dry_run and not has_vst_opt and int(sess.sr) > 24000)
            else int(sess.sr)
        )
    target_lufs = float(s1["ref_meta"]["ref_lufs"])
    lufs_off = (
        0.0
        if cfg.dry_run
        else _lazy("stage3b_polish")._estimate_lufs_offset(
            sess,
            s1.get("stripped_graph") or sess.base_graph,
            sess.all_sections() or sess.sections_opt,
            float(getattr(sess, "duration_s", 0.0) or 0.0),
        )
    )
    max_crop = min(-5.5, target_lufs + 1.50 + max(0.0, lufs_off))
    tgt_crop = dmg_m.calibrate_crop_lufs_targets(
        s1["crop_lufs_0"],
        s1["section_lufs_0"],
        target_full_lufs=target_lufs + max(0.0, lufs_off),
        max_crop_lufs=max_crop,
        device=dev,
    )
    user_vec = _load_user_pref_vec(cfg.user_pref_path)
    steering_compiled = None
    st_path = cfg.steering_path or cfg.brief_path
    if st_path is not None:
        hs = _lazy("human_steering")
        steering_compiled = hs.compile_steering(
            hs.load_steering(st_path, allow_studio_fader_range=True),
            topology=s1.get("topology"),
        )
    explicit_critiques = (
        _lazy("mix_critique").load_critiques(cfg.critiques, cfg.critique_file)
        if (cfg.critiques or cfg.critique_file is not None)
        else []
    )
    memory_critiques = (
        _lazy("mix_critique").load_critique_memory(cfg.critique_memory_path)
        if cfg.critique_memory_path is not None
        else []
    )
    steering_critiques = list(steering_compiled.critiques) if steering_compiled is not None else []
    explicit_keys = {(c.stem, c.band) for c in explicit_critiques}
    steering_keys = {(c.stem, c.band) for c in steering_critiques}
    parsed_critiques = (
        [c for c in memory_critiques if (c.stem, c.band) not in explicit_keys | steering_keys]
        + [c for c in steering_critiques if (c.stem, c.band) not in explicit_keys]
        + list(explicit_critiques)
    )
    floor_cfg = dj.FloorConfig.from_ref_profile(
        s1["ref_meta"].get("ref_profile") or s1["ref_meta"].get("adaptive_tolerances"),
        lufs_target=float(tgt_crop.mean().item()),
        lufs_peak_cap=min(-5.5, float(tgt_crop.max().item()) + 0.35),
    )
    j_weights = dj.JudgeWeights(w_pq=12.0, w_ce=1.5, w_bt=0.45, w_ood=6.0)
    if steering_compiled is not None:
        floor_cfg, j_weights = _lazy("human_steering").apply_steering_to_floor_and_weights(
            steering_compiled, floor_cfg, j_weights
        )
    dj_init_kw: dict[str, Any] = {
        "sr": opt_sr,
        "device": dev,
        "use_audiobox": not cfg.dry_run,
        "use_bt7": not cfg.dry_run,
        "use_dac": (not cfg.dry_run and cfg.mode == "release"),
        "floor_cfg": floor_cfg,
        "weights": j_weights,
        "user_pref_vec": user_vec,
        "critiques": parsed_critiques,
        "stem_anchor_shifts_db": (
            steering_compiled.stem_anchor_shifts_db if steering_compiled is not None else None
        ),
        "song_has_vocals": s1.get("song_has_vocals"),
        "is_raw_multitrack": bool(s1.get("is_raw_multitrack", False)),
        "is_neutral_stems": bool(s1.get("is_neutral_stems", False)),
    }
    if (
        "ref_bundle" in inspect.signature(dj.DiffJudge.__init__).parameters
        and s1["ref_meta"].get("diff_ref_bundle") is not None
    ):
        dj_init_kw["ref_bundle"] = s1["ref_meta"]["diff_ref_bundle"]
    judge = dj.DiffJudge(**dj_init_kw)
    # Keep full stems_4d & residual on CPU; slice only active mini-batches to MPS per step to avoid 29 GiB spikes.
    stems_4d: Any = _resample_opt_tensor(
        torch.from_numpy(np.ascontiguousarray(s1["stems_4d"])), int(sess.sr), opt_sr
    )
    res_t: Any = (
        _resample_opt_tensor(
            torch.from_numpy(np.ascontiguousarray(s1["res_other"])), int(sess.sr), opt_sr
        )
        if s1.get("res_other") is not None
        else None
    )
    base_mix_4d: Any = (stems_4d.sum(dim=0) + (res_t if res_t is not None else 0.0)).unsqueeze(0)
    base_mix_np = base_mix_4d[0, 0].detach().cpu().numpy()
    strata = (
        _lazy("song_session").calibrate_premaster_strata(s1["section_lufs_0"])
        if len(s1.get("section_lufs_0") or ()) >= 2
        else list(s1.get("strata") or ["peak"] * int(stems_4d.shape[1]))
    )
    loud_mask = torch.tensor(
        [0.0 if st == "quiet" else 1.0 for st in strata], dtype=torch.float32, device=dev
    )
    era_mask = torch.tensor(
        [1.0 if st in ("peak", "climax") else (0.35 if st != "quiet" else 0.0) for st in strata],
        dtype=torch.float32,
        device=dev,
    )
    gtr_mask = (
        loud_mask.clone() if float(loud_mask.sum().item()) > 0.0 else torch.ones_like(loud_mask)
    )
    eff_steps = (
        int(steps_override)
        if steps_override is not None
        else (int(cfg.steps) if cfg.steps is not None else (24 if cfg.mode == "fast" else 36))
    )
    n_steps = min(eff_steps, 4) if cfg.dry_run else max(2, eff_steps)
    g: Any = None
    phi_win_8d: Any = None
    try:
        with torch.no_grad():
            if s1.get("orig_ms") is not None:
                orig_ms_ref = torch.tensor(s1["orig_ms"], dtype=torch.float32, device=dev)
            else:
                orig_ms_ref = judge.extract_physical(base_mix_4d.to(dev))["ms_ratio_db"][0]
        specs = dmg_m.stem_specs_from_names(
            names,
            roles=[it["role"] for it in items],
            track_idxs=[it["orig"] for it in items],
            parent_map=s1.get("parent_map"),
            pol_allowed=s1.get("pol_allowed"),
        )
        use_fdn_eff = bool(cfg.use_fdn)
        fdn_aux = (
            fdn_m.DiffFDNDepth(sr=opt_sr, device=dev)
            if (use_fdn_eff and fdn_m and hasattr(fdn_m, "DiffFDNDepth"))
            else None
        )
        live_vst_nodes: dict[int, Any] | None = None
        vst_mount_info: dict[str, Any] = {"mounted": []}
        if cfg.vst_nodes or (s1.get("vst_unlock") or {}).get("enabled"):
            live_vst_nodes, vst_mount_info = _lazy("vst_live_node").mount_live_vst_nodes(
                s1.get("vst_unlock") or {},
                items,
                s1["stems_4d"],
                sr=sess.sr,
                device=dev,
                seed=int(cfg.seed),
                prebuilt_nodes=cfg.vst_nodes,
                max_slots=2,
                n_probes=12,
                fit_steps=120,
                max_calib_s=120.0,
                use_remote_batch=(not cfg.dry_run and cfg.vst_nodes is None),
            )
        ctrl_field = None
        if (
            cfg.use_neural_control_field
            and cfg.use_auto_curves
            and (ncf := _lazy("neural_control_field", required=False)) is not None
        ):
            phi_win_8d = ncf.extract_window_phi_8d(
                base_mix_4d[0].to(dev), sr=opt_sr, loud_mask=loud_mask, device=dev
            )
            bg_s3 = getattr(sess, "base_graph", None)
            t2o_s3 = {int(v): int(k) for k, v in (getattr(bg_s3, "orig_to_tid", {}) or {}).items()}
            prot_vol_s3 = {
                int(t2o_s3.get(int(tid), int(tid)))
                for tid, tr in (getattr(bg_s3, "tracks", {}) or {}).items()
                if tr.get("volenv") is not None
            }
            role_tracks_s3 = ncf.resolve_unprotected_control_role_tracks(
                sess, specs, sorted(prot_vol_s3), topology=s1.get("topology")
            )
            stage3_ch_specs = ncf.build_stage3_control_channel_specs(
                role_tracks=role_tracks_s3, protected_vol_tracks=sorted(prot_vol_s3)
            )
            ctrl_field = ncf.NeuralMixControlField(
                stage3_ch_specs, rank=ncf.DEFAULT_RANK, device=dev
            )
        cab_simplex = None
        if cfg.cab_ir_bank is not None:
            dci = _lazy("diff_cab_ir")
            cab_bank = dci.build_cab_ir_bank_from_dir(cfg.cab_ir_bank, target_sr=opt_sr)
            cab_simplex = dci.DiffAsymmetricCabSimplex(cab_bank, device=dev)
        g = dmg_m.DiffMixGraph(
            specs,
            compiled_plan=s1["director_plan"],
            sr=opt_sr,
            safe_ceiling_dbtp=(-1.18 if cfg.mode == "fast" else -1.04),
            eq_lim_db=(4.0 if cfg.mode == "fast" else dmg_m.DEFAULT_EQ_LIM_DB),
            use_bleed_expander=(cfg.mode != "fast"),
            target_full_lufs=target_lufs,
            fdn_aux=fdn_aux,
            vst_nodes=(live_vst_nodes or None),
            deharsh_tracks=(
                s1["deharsh_tracks"]
                if (
                    cfg.use_deharsh
                    or (
                        steering_compiled is not None and steering_compiled.avoid_harsher_upper_mids
                    )
                )
                else None
            ),
            use_fdn=use_fdn_eff,
            use_unmask=cfg.use_unmask,
            use_bus_fx=not cfg.dry_run,
            extended_bus_fx=cfg.extended_bus_fx,
            control_field=ctrl_field,
            cab_ir_simplex=cab_simplex,
            pol_allowed=s1.get("pol_allowed"),
            has_native_room=s1.get("has_native_room"),
            master_rails=s1["ref_meta"].get("master_rails"),
            topology=s1.get("topology"),
            device=dev,
        )
        warm_idx = _select_stratified_window_indices(strata, max_windows=4)
        warm_applied = (
            _lazy("hypernet_bridge").apply_warmstart_to_graph(
                g,
                warm,
                stems_4d=stems_4d[:, warm_idx].to(dev),
                is_raw_multitrack=bool(s1.get("is_raw_multitrack", False)),
                pre_gain=float(s1.get("pre_gain", 1.0)),
                residual_mix=(res_t[warm_idx].to(dev) if res_t is not None else None),
            )
            if warm.get("enabled")
            else {"applied": False, "reason": warm.get("reason", "disabled")}
        )
        if seed_delta:
            _lazy("mix_soup").apply_archetype_seed_delta(g, seed_delta)
        steering_warm_info: dict[str, Any] | None = None
        if steering_compiled is not None:
            steering_warm_info = _lazy("human_steering").apply_steering_warmstart(
                g, steering_compiled
            )
        j_kw: dict[str, Any] = {
            "orig_ms_ref": orig_ms_ref,
            "loud_mask": loud_mask,
            "gtr_bearing_mask": gtr_mask,
            "era_win_mask": era_mask,
            "target_crop_lufs": tgt_crop,
        }
        if s1.get("kick_peaks") is not None:
            j_kw["kick_peaks"] = s1["kick_peaks"]
        for k_s1, k_j in (
            ("orig_gtr_rel", "orig_gtr_rel"),
            ("orig_other_vs_gtr", "orig_other_vs_gtr"),
            ("orig_drums_rel", "orig_drums_rel"),
            ("orig_bass_rel", "orig_bass_rel"),
        ):
            if s1.get(k_s1) is not None:
                j_kw[k_j] = torch.tensor(s1[k_s1], dtype=torch.float32, device=dev)
        eff_lr = float(cfg.lr) * 1.20 if (cfg.mode == "fast" and n_steps <= 24) else float(cfg.lr)
        mb_bs = 2 if (cfg.mode == "fast" or (dev.type == "mps" and len(items) >= 24)) else 4
        k_accum = 2 if (not cfg.dry_run and mb_bs == 2 and len(strata) >= 4) else 1
        use_full_batch_polish = not cfg.dry_run
        # Preserve window-pass Stage-3 budget when grad_accum_steps > 1 / full_batch_polish=True
        pol_override = (
            cfg.polish_steps
            if (steps_override is None or int(steps_override) == int(cfg.steps or 0))
            else None
        )
        sa, steps_b_eff = compute_stage3_step_budget(
            n_steps,
            n_windows=len(strata),
            mb_bs=mb_bs,
            k_accum=k_accum,
            full_batch_polish=use_full_batch_polish,
            polish_steps=pol_override,
        )
        n_steps_eff = sa + steps_b_eff
        eff_asam_k = 3 if (use_full_batch_polish and len(strata) >= 8) else 2
        eff_lbfgs_steps = (
            2 if cfg.mode == "fast" else (3 if (use_full_batch_polish and len(strata) >= 8) else 4)
        )
        mb_fn = (
            None
            if cfg.dry_run
            else _make_stratified_minibatch_sampler(
                strata,
                batch_size=mb_bs,
                seed=int(seed_override if seed_override is not None else cfg.seed),
            )
        )
        eff_max_ops = dmg_m.default_max_ops_for_nodes(len(items))
        stereo_unmask_loss = _lazy("diff_unmask").DiffStereoUnmaskLoss(sr=opt_sr).to(dev)
        ref_stem_match_loss = None
        valid_ref_paths = [
            Path(p)
            for p in (s1["ref_meta"].get("ref_paths") or cfg.ref_paths or ())
            if Path(p).exists()
        ]
        if valid_ref_paths and not cfg.dry_run:
            rsp_mod = _lazy("ref_stem_profile", required=False)
            if rsp_mod is not None:
                ref_stem_prof = rsp_mod.compute_or_load_ref_stem_profile(
                    valid_ref_paths, sr=int(sess.sr), allow_compute=True
                )
                if ref_stem_prof is not None and ref_stem_prof.n_refs > 0:
                    ref_stem_match_loss = rsp_mod.DiffRefStemMatchLoss(
                        ref_stem_prof, sr=opt_sr, song_has_vocals=s1.get("song_has_vocals")
                    ).to(dev)
        ysfx_calibrator = None
        if not cfg.dry_run and s1.get("train_sec_ids"):
            _sec_by_id = {
                str(sc_o.id): sc_o
                for sc_o in (list(sess.all_sections() or ()) + list(sess.sections_opt or ()))
            }
            _train_sids = list(s1.get("train_sec_ids") or ())
            _crop_s_eff = float(s1["stems_4d"].shape[-1]) / float(max(1, int(sess.sr)))
            _sess_sr = int(sess.sr)

            def _ysfx_calibrator(payload: Mapping[str, Any]) -> dict[str, float] | None:
                hfm_c = _lazy("renderer", pkg="reaper_kit.render", required=False)
                du_c = _lazy("dsp_utils", required=False)
                if hfm_c is None or du_c is None:
                    return None
                win_idxs = list(payload.get("window_indices") or ())
                lu_t_map = payload.get("torch_lufs_by_idx") or {}
                tp_t_map = payload.get("torch_tp_by_idx") or {}
                jobs_c: list[dict[str, Any]] = []
                g_mid = _build_compiled_graph(
                    sess,
                    {"ops": list(payload.get("ops") or ()), "vol_envelopes": [], "parmenv_ops": []},
                )
                for wi_c in win_idxs:
                    if wi_c < 0 or wi_c >= len(_train_sids):
                        continue
                    sc_obj = _sec_by_id.get(str(_train_sids[wi_c]))
                    if sc_obj is None:
                        continue
                    dur_c = min(float(sc_obj.dur_s), _crop_s_eff)
                    t0_c = float(sc_obj.start_s) + max(0.0, 0.5 * (float(sc_obj.dur_s) - dur_c))
                    jobs_c.append(
                        {
                            "graph": g_mid,
                            "t0_s": t0_c,
                            "dur_s": dur_c,
                            "return_premaster": False,
                            "_wi": int(wi_c),
                        }
                    )
                if not jobs_c:
                    return None
                ren_c = hfm_c.Renderer(cache_mb=256)
                try:
                    outs_c = ren_c.render_batch(jobs_c, workers=min(8, len(jobs_c)))
                finally:
                    ren_c.close()
                d_lus: list[float] = []
                d_tps: list[float] = []
                for jb_c, out_c in zip(jobs_c, outs_c, strict=False):
                    wi_k = jb_c["_wi"]
                    aud_c = du_c.ensure_stereo_f32(out_c["mix"])
                    dm_c = du_c.extract_window_dsp(aud_c, sr=_sess_sr)
                    if wi_k in lu_t_map and math.isfinite(float(dm_c["lufs"])):
                        d_lus.append(float(dm_c["lufs"]) - float(lu_t_map[wi_k]))
                    if wi_k in tp_t_map and math.isfinite(float(dm_c["true_peak_dbtp"])):
                        d_tps.append(float(dm_c["true_peak_dbtp"]) - float(tp_t_map[wi_k]))
                if not d_lus and not d_tps:
                    return None
                return {
                    "delta_lufs": float(np.mean(d_lus)) if d_lus else 0.0,
                    "delta_tp_dbtp": float(np.mean(d_tps)) if d_tps else 0.0,
                    "delta_kp3_db": 0.0,
                }

            ysfx_calibrator = _ysfx_calibrator
        traj_steps: list[int] | None = None
        traj_prune_step = max(0, sa - 1)
        traj_snaps: list[dict[str, Any]] | None = None
        traj_path: list[dict[str, Any]] | None = None
        traj_grad_steps: list[int] | None = None
        if not cfg.dry_run:
            traj_steps, traj_prune_step = _select_checkpoint_steps(n_steps_eff, sa_override=sa)
            traj_snaps = []
            traj_path = []
            traj_grad_steps = sorted(
                {0, min(4, max(0, sa - 1)), max(0, sa - 2), max(0, sa - 1), max(0, n_steps_eff - 1)}
            )
        res = g.optimize(
            stems_4d,
            judge,
            steps_a=sa,
            steps_b=steps_b_eff,
            lr=eff_lr,
            lam_eq=cfg.lasso_lam,
            crop_lufs_0=s1["crop_lufs_0"],
            section_lufs_0=s1["section_lufs_0"],
            target_full_lufs=target_lufs,
            max_crop_lufs=max_crop,
            loud_mask=loud_mask,
            residual_mix=res_t,
            pre_gain=float(s1.get("pre_gain", 1.0)),
            base_ops=s1["director_ops"],
            base_vols=s1["base_vols"],
            aux_track=(s1["aux_track"] if (use_fdn_eff and g.fdn_aux is not None) else None),
            judge_kwargs=j_kw,
            max_ops=eff_max_ops,
            window_batch_fn=mb_fn,
            phi_8d=phi_win_8d,
            stereo_unmask_loss=stereo_unmask_loss,
            ref_stem_match_loss=ref_stem_match_loss,
            grad_accum_steps=k_accum,
            full_batch_polish=use_full_batch_polish,
            scale_polish_steps=False,
            ysfx_calibrator=ysfx_calibrator,
            asam_k=eff_asam_k,
            lbfgs_steps=eff_lbfgs_steps,
            trajectory_steps=traj_steps,
            trajectory_out=traj_snaps,
            trajectory_path_out=traj_path,
            trajectory_grad_steps=traj_grad_steps,
        )
        traj_snapshot_path: str | None = None
        graph_state_path: str | None = None
        if cfg.out_dir is not None:
            snap_dir = Path(cfg.out_dir).expanduser().resolve()
            snap_dir.mkdir(parents=True, exist_ok=True)
            me_mod = _lazy("mix_explorer")
            g_state_file = snap_dir / "graph_state.pt"
            torch.save(
                {
                    "version": me_mod.GRAPH_STATE_VERSION,
                    "direction": "current",
                    "song_name": str(sess.song_name),
                    "state_dict": {
                        k: v.detach().cpu().clone()
                        for k, v in g.state_dict().items()
                        if not k.startswith("control_field.")
                    },
                    "graph_init": me_mod.serialize_graph_init(g),
                    "bus_metrics": {},
                    "mix_metrics": {},
                    "compile_meta": {
                        "base_ops": list(s1["director_ops"]),
                        "base_vols": {int(k): float(v) for k, v in s1["base_vols"].items()},
                        "aux_track": (
                            s1["aux_track"] if (use_fdn_eff and g.fdn_aux is not None) else None
                        ),
                        "max_ops": int(eff_max_ops),
                    },
                    "profile": None,
                },
                str(g_state_file),
            )
            graph_state_path = str(g_state_file)
        if (
            not cfg.dry_run
            and cfg.out_dir is not None
            and traj_snaps is not None
            and traj_path is not None
        ):
            snap_dir = Path(cfg.out_dir).expanduser().resolve()
            snap_dir.mkdir(parents=True, exist_ok=True)
            snap_file = snap_dir / "trajectory_snapshot.pt"
            torch.save(
                {
                    "trajectory_snaps": traj_snaps,
                    "trajectory_path": traj_path,
                    "graph_state_dict": {k: v.detach().cpu() for k, v in g.state_dict().items()},
                    "n_steps": int(n_steps_eff),
                    "prune_step": int(traj_prune_step),
                    "opt_sr": int(opt_sr),
                    "lr": float(eff_lr),
                    "lr_history": list(res.diagnostics.get("lr_history") or []),
                    "target_lufs": float(target_lufs),
                },
                str(snap_file),
            )
            traj_snapshot_path = str(snap_file)
        vst_muts, vst_exp_info = (
            _lazy("vst_live_node").finalize_live_vst_tr_ara(
                live_vst_nodes,
                s1.get("vst_unlock") or {},
                vst_mount_info,
                sr=sess.sr,
                device=dev,
                seed=int(cfg.seed),
                use_remote_oracle=(
                    not cfg.dry_run
                    and cfg.vst_nodes is None
                    and int(vst_mount_info.get("probe_launches", 0)) > 0
                ),
                allow_local_fallback=(cfg.dry_run or cfg.vst_nodes is not None),
            )
            if live_vst_nodes
            else ([], {"exported": 0, "tr_ara_ran": 0, "reamp_trim_ops": []})
        )
        out_ops = list(res.recipe_ops)
        for tr_op in vst_exp_info.get("reamp_trim_ops") or ():
            tid_t, dv_t = int(tr_op["track"]), float((tr_op.get("sliders") or [0.0])[0])
            ex_vol = next(
                (
                    o
                    for o in out_ops
                    if o.get("op") == "set_track_vol"
                    and o.get("track") is not None
                    and int(o["track"]) == tid_t
                ),
                None,
            )
            if ex_vol is not None:
                ex_vol["vol_db"] = round(max(-6.0, min(6.0, float(ex_vol["vol_db"]) + dv_t)), 3)
            elif sum(1 for o in out_ops if not dmg_m.is_raw_strip_bypass_op(o)) < eff_max_ops:
                m_i = next(
                    (
                        i
                        for i, o in enumerate(out_ops)
                        if o.get("op") == "insert_jsfx" and int(o.get("track", -1)) == 0
                    ),
                    len(out_ops),
                )
                out_ops.insert(m_i, dict(tr_op))
        vst_mount_pub = {k: v for k, v in vst_mount_info.items() if not str(k).startswith("_")}
        with torch.no_grad():
            opt_mix_np = (
                g.forward(
                    stems_4d[:, :1].to(dev),
                    pre_gain=float(s1.get("pre_gain", 1.0)),
                    loud_mask=loud_mask[:1],
                    residual_mix=(res_t[:1].to(dev) if res_t is not None else None),
                    phi_8d=(phi_win_8d[:1] if phi_win_8d is not None else None),
                )[0][0, 0]
                .detach()
                .cpu()
                .numpy()
            )
        sub_basis = None
        if (
            not cfg.dry_run
            and str(cfg.polish_solver).lower() == "scbo"
            and (sbo := _lazy("subspace_bo_polish", required=False)) is not None
        ):
            jas_idx = _select_stratified_window_indices(
                strata, max_windows=(2 if cfg.mode == "fast" else 4)
            )
            jas_stems = stems_4d[:, jas_idx].to(dev)
            jas_res = res_t[jas_idx].to(dev) if res_t is not None else None
            sub_basis = sbo.extract_jacobian_active_subspace(
                g,
                judge,
                jas_stems,
                d=6,
                extra_kwargs={
                    "pre_gain": float(s1.get("pre_gain", 1.0)),
                    "loud_mask": loud_mask[jas_idx],
                    "residual_mix": jas_res,
                },
            )
            del jas_stems, jas_res
        trace = res.diagnostics.get("trace") or []
        final_loss = float(trace[-1]["loss"]) if trace else 0.0
        ctrl_state = (
            ctrl_field.export_state()
            if (ctrl_field is not None and hasattr(ctrl_field, "export_state"))
            else None
        )
        return Stage3Output(
            recipe_ops=out_ops,
            opt_mix_stereo=opt_mix_np,
            base_mix_stereo=base_mix_np,
            target_full_lufs=target_lufs,
            diff_judge_loss=round(final_loss, 4),
            subspace_basis=sub_basis,
            vst_mutations=vst_muts,
            control_field_state=ctrl_state,
            diagnostics={
                **dict(res.summary),
                "backend": "diff_mix_graph_v2",
                "steps": n_steps_eff,
                "opt_sr": opt_sr,
                "device": str(dev),
                "grad_accum_steps": int(res.diagnostics.get("grad_accum_steps", k_accum)),
                "full_batch_polish": bool(
                    res.diagnostics.get("full_batch_polish", use_full_batch_polish)
                ),
                "used_ema": bool(res.diagnostics.get("used_ema", False)),
                "s2r_calib": res.diagnostics.get("s2r_calib", {"applied": False}),
                "imp_waves": res.diagnostics.get("imp_waves", []),
                "n_train_windows": int(stems_4d.shape[1]),
                "target_full_lufs": target_lufs,
                "target_crop_lufs": list(res.target_crop_lufs),
                "diff_judge_loss": round(final_loss, 4),
                "fdn_active": bool(use_fdn_eff and g.fdn_aux is not None),
                "has_native_room": bool(s1.get("has_native_room")),
                "native_room_families": sorted(g.native_room_families),
                "deharsh_active": bool(cfg.use_deharsh and g.deharsh_node is not None),
                "deharsh_tracks": list(g.deharsh_tracks),
                "unmask_active": bool(cfg.use_unmask and len(g.edges) > 0),
                "n_unmask_edges": len(g.edges),
                "extended_bus_fx": bool(cfg.extended_bus_fx),
                "user_pref_active": user_vec is not None,
                "critiques": [c.to_dict() for c in parsed_critiques],
                "n_critiques": len(parsed_critiques),
                "critique_memory_path": (
                    str(Path(cfg.critique_memory_path).expanduser().resolve())
                    if cfg.critique_memory_path is not None
                    else None
                ),
                "n_memory_critiques": len(memory_critiques),
                "vst_live_mounted": vst_mount_pub.get("mounted", []),
                "vst_live_info": vst_mount_pub,
                "vst_tr_ara_export": vst_exp_info,
                "is_raw_multitrack": bool(s1.get("is_raw_multitrack", False)),
                "hypernet_applied": warm_applied,
                "zero_point_parity_db": s1.get("zero_point_parity_db", {}),
                "lfo_stabilizer_tracks": sorted(g.lfo_active_tracks),
                "sparse_quiet_tracks": sorted(g.sparse_quiet_tracks),
                "hard_panned_tracks": sorted(g.hard_panned_tracks),
                "gtr_ms_target": g.bus_slots.get("gtr_ms_target"),
                "effective_max_ops": eff_max_ops,
                "neural_control_field_active": ctrl_field is not None,
                "ref_stem_match_active": ref_stem_match_loss is not None,
                "trajectory_snapshot_path": traj_snapshot_path,
                "graph_state_path": graph_state_path,
                "steering_applied": steering_warm_info,
                "neural_profile": str(cfg.neural_profile),
                **(
                    {
                        "cab_ir_bank_dir": str(Path(cfg.cab_ir_bank).expanduser().resolve()),
                        "cab_ir_tracks": list(g.cab_ir_tracks),
                        "cab_ir_mode": g.cab_ir_mode,
                        "cab_ir_selection": res.pruned_state.get("cab_ir_selection"),
                    }
                    if cab_simplex is not None
                    else {}
                ),
            },
        )
    finally:
        if judge is not None:
            judge.release_memory()
        g = None
        judge = None
        stems_4d = None
        res_t = None
        base_mix_4d = None
        phi_win_8d = None
        dj.release_mps()


def _stage3_asha_soup_optimize(
    cfg: Alchemist2Config, s1: Stage1Context | Mapping[str, Any], warm: Mapping[str, Any]
) -> Stage3Output:
    """T2-5: 4-start archetype-diverse 2-rung ASHA + safe physical-space greedy model soup."""
    ms_mod, dmg_m = _lazy("mix_soup"), _lazy("diff_mix_graph")
    sess, items = s1["session"], s1["items"]
    names = [str(it["name"]) for it in items]
    specs = dmg_m.stem_specs_from_names(
        names,
        roles=[it["role"] for it in items],
        track_idxs=[it["orig"] for it in items],
        parent_map=s1.get("parent_map"),
        pol_allowed=s1.get("pol_allowed"),
    )
    seed_deltas = ms_mod.build_archetype_seed_deltas(specs, n_starts=4)
    base_steps = int(cfg.steps) if cfg.steps is not None else (24 if cfg.mode == "fast" else 36)
    r0_steps = min(base_steps, 3) if cfg.dry_run else max(6, min(14, base_steps // 2))
    r0_sr = int(sess.sr) if cfg.dry_run else min(24000, int(sess.sr))
    target_lufs = float(s1["ref_meta"]["ref_lufs"])

    def _run_start(
        sd: Mapping[str, Any], *, rung: int, sr: int, prev_result: Any = None
    ) -> Stage3Output:
        s_idx = next((i for i, d in enumerate(seed_deltas) if d.get("name") == sd.get("name")), 0)
        return _stage3_unified_optimize(
            cfg,
            s1,
            warm,
            opt_sr_override=(r0_sr if rung == 0 else int(sr)),
            steps_override=(r0_steps if rung == 0 else base_steps),
            seed_delta=sd,
            seed_override=int(cfg.seed) + (17 * s_idx) + (100 if rung == 1 else 0),
        )

    def _eval_oracle(ops: list[dict[str, Any]]) -> tuple[bool, float]:
        if cfg.dry_run:
            n_vol = sum(1 for o in ops if o.get("op") == "set_track_vol")
            n_eq = sum(1 for o in ops if o.get("op") == "insert_reaeq")
            dps = _lazy("dsp_plugin_spec")
            lim_drv = next(
                (
                    float(
                        dps.get_slider_val(
                            "alchemist/adaptive_dual_limiter",
                            o.get("sliders"),
                            "input_drive_db",
                            0.0,
                        )
                        or 0.0
                    )
                    for o in ops
                    if o.get("op") == "insert_jsfx"
                    and "adaptive_dual_limiter" in str(o.get("js_path", ""))
                ),
                0.0,
            )
            return True, round(50.0 + 0.1 * n_vol + 0.05 * n_eq - 0.5 * abs(lim_drv - 2.4), 4)
        hfm_e = _lazy("renderer", pkg="reaper_kit.render", required=False)
        du_e = _lazy("dsp_utils", required=False)
        secs = list(sess.sections_opt or sess.all_sections() or ())
        if hfm_e is None or du_e is None or not secs:
            return True, 0.0
        idxs = _select_stratified_window_indices(
            [str(getattr(sc, "stratum", "mid")) for sc in secs], max_windows=4
        )
        g_cand = _build_compiled_graph(sess, {"ops": ops, "vol_envelopes": [], "parmenv_ops": []})
        jobs = [
            {
                "graph": g_cand,
                "t0_s": float(secs[i].start_s),
                "dur_s": min(6.0, float(secs[i].dur_s)),
            }
            for i in idxs
        ]
        ren = hfm_e.Renderer(cache_mb=256)
        try:
            outs = ren.render_batch(jobs, workers=min(8, len(jobs)))
        finally:
            ren.close()
        dsps = [
            du_e.extract_window_dsp(du_e.ensure_stereo_f32(o["mix"]), sr=int(sess.sr)) for o in outs
        ]
        tp_max = max(float(d["true_peak_dbtp"]) for d in dsps)
        lufs_mean = float(np.mean([float(d["lufs"]) for d in dsps]))
        clips = sum(int(np.sum(np.abs(du_e.ensure_stereo_f32(o["mix"])) >= 0.9999)) for o in outs)
        feas = (clips == 0) and (tp_max <= -0.8)
        score = (
            80.0
            - 4.0 * abs(lufs_mean - target_lufs)
            - max(0.0, tp_max + 1.0) * 10.0
            - 2.0 * float(clips)
        )
        return bool(feas), round(float(score), 4)

    asha_res = ms_mod.run_two_rung_asha_soup(
        seed_deltas,
        _run_start,
        _eval_oracle,
        promote_k=2,
        sr=int(sess.sr),
        rung0_sr=r0_sr,
        base_vols=s1.get("base_vols"),
    )
    lead: Stage3Output = asha_res.winner_payload
    lead_diag = dict(lead.diagnostics)
    lead_diag["asha_soup"] = asha_res.to_dict()
    return dataclasses.replace(lead, recipe_ops=list(asha_res.winner_ops), diagnostics=lead_diag)
