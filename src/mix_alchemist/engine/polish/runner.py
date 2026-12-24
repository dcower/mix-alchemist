"""Stage-3B v3 polish runner orchestrating bus extraction, Stage-A DSP, and Stage-B neural."""

from __future__ import annotations

import copy
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from reaper_kit.render import renderer as hfm

from mix_alchemist.engine.dsp_utils import ensure_stereo_f32, extract_window_dsp
from mix_alchemist.engine.polish.bus_extract import (
    _LOG,
    MASTER_DIMS_31,
)
from mix_alchemist.engine.polish.roles_and_clarity import (
    _apply_bus_delta,
    _ensure_stage3b_topology,
    _resolve_stage3b_roles,
    apply_master_vec,
    insert_generic_bus_clarity,
)
from mix_alchemist.engine.polish.stage_a_dsp import (
    _audit_int6_finalists,
    _estimate_lufs_offset,
    _extract_steady_kick_refs,
    _score_stage_a_dsp_batch,
    _select_stage_a_windows,
)
from mix_alchemist.engine.polish.stage_b_neural import (
    _score_stage_b_neural_inram,
    _verify_winner_all_sections,
)
from mix_alchemist.engine.track_topology import TrackTopology


def run_stage3b_polish(
    base_ops: Sequence[Mapping[str, Any]],
    parmenv_ops: Sequence[Mapping[str, Any]],
    sess: Any,
    ref_paths: Sequence[Path] = (),
    *,
    base_graph: hfm.Graph | None = None,
    ref_orig_graph: hfm.Graph | None = None,
    max_workers: int = 12,
    use_neural: bool = True,
    target_lufs: float = -11.5,
    orig_ms: Sequence[float] | None = None,
    ms_ceil: float | None = None,
    insert_bus_clarity: bool = False,
    master_waves: int | None = None,
    seed: int = 42,
    parmenv_builder: Any = None,
    max_ops: int | None = None,
    finalist_k: int = 5,
    stage_a_windows: int = 14,
    genre_tolerances: Mapping[str, Any] | None = None,
    ref_profile: Any = None,
    x0_cache: dict[str, np.ndarray] | None = None,
    polish_solver: str = "scbo",
    subspace_basis: Any = None,
    diff_graph: Any = None,
    diff_judge: Any = None,
    diff_stems: Any = None,
    fast_mode: bool = False,
    use_fast_shm_neural: bool | None = None,
    verify_winner_all_sections: bool = False,
    vol_envelopes: Sequence[Mapping[str, Any]] | None = None,
    topology: TrackTopology | None = None,
    neural_profile: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fast 2-Stage Real-Oracle Polish (`scbo` Active-Subspace Constrained MF-GP default | `legacy` macro+NES)."""
    from mix_alchemist.audit import neural_client as nc
    from mix_alchemist.engine import auto_curves as ac

    eff_profile = (
        str(neural_profile).strip().lower()
        if neural_profile is not None
        else ("auto" if use_neural else "dsp-only")
    )
    eff_mode, eff_nstatus = nc.resolve_neural_profile(eff_profile)
    eff_use_neural = bool(use_neural) and (eff_mode == "require")
    if (
        eff_mode == "require"
        and eff_profile == "full"
        and not nc.ensure_daemon_running()
        and not nc.has_neural_extras()
    ):
        raise nc.NeuralWorkerUnavailableError(
            "Neural scoring required (--profile full), but bundled worker failed to start. "
            "Install 'mix-alchemist[neural]' or rerun with --profile dsp-only."
        )

    t0, g_raw, sr = (
        time.perf_counter(),
        (base_graph if base_graph is not None else sess.base_graph),
        int(sess.sr),
    )
    g_ref = ref_orig_graph if ref_orig_graph is not None else g_raw
    all_secs = (list(sess.all_sections()) or list(sess.sections_opt))[:16]
    if not all_secs:
        return [copy.deepcopy(dict(o)) for o in base_ops], {
            "enabled": False,
            "reason": "no_sections",
        }
    secs = _select_stage_a_windows(all_secs, max_win=max(1, int(stage_a_windows)))
    rng, dur_tot = np.random.default_rng(int(seed)), float(getattr(sess, "duration_s", 0.0) or 0.0)
    full_d, lufs_off = (
        (dur_tot if (0.0 < dur_tot <= 60.0) else 0.0),
        _estimate_lufs_offset(sess, g_ref, secs, dur_tot),
    )
    cache_map = x0_cache if x0_cache is not None else {}
    b_jobs = [
        {
            "graph": g_ref,
            "t0_s": float(s.start_s),
            "dur_s": float(s.dur_s),
            "return_premaster": False,
            "_sid": str(s.id),
        }
        for s in secs
        if str(s.id) not in cache_map
    ] + (
        [
            {
                "graph": g_ref,
                "t0_s": 0.0,
                "dur_s": full_d,
                "return_premaster": False,
                "_sid": "__full__",
            }
        ]
        if (full_d > 0.0 and "__full__" not in cache_map)
        else []
    )
    if b_jobs:
        ren_b = hfm.Renderer(preroll_s=3.0, cache_mb=512.0, volatile=())
        try:
            for jb, r in zip(
                b_jobs,
                ren_b.render_batch(b_jobs, workers=min(int(max_workers), len(b_jobs))),
                strict=False,
            ):
                cache_map[jb["_sid"]] = ensure_stereo_f32(r["mix"])
        finally:
            ren_b.close()
    base_auds = {str(s.id): cache_map[str(s.id)] for s in secs} | (
        {"__full__": cache_map["__full__"]} if full_d > 0.0 and "__full__" in cache_map else {}
    )
    b_dsp = [(s, extract_window_dsp(base_auds[str(s.id)], sr=sr)) for s in secs]
    orig_ms_map = {str(s.id): float(d["ms_ratio_db"]) for s, d in b_dsp}
    tol = dict(genre_tolerances or getattr(ref_profile, "adaptive_tolerances", None) or {})
    b_ms_mean = float(
        np.mean(
            [
                float(d["ms_ratio_db"])
                for s, d in b_dsp
                if getattr(s, "stratum", "") != "quiet" and float(d["lufs"]) > -28.0
            ]
            or [float(d["ms_ratio_db"]) for _, d in b_dsp]
        )
    )
    orig_ms_mean = (
        max(float(np.mean([float(v) for v in orig_ms])), b_ms_mean)
        if (orig_ms is not None and len(orig_ms) > 0)
        else b_ms_mean
    )
    from mix_alchemist.engine.reference_profiler import resolve_relative_ms_floor

    ms_floor = round(
        resolve_relative_ms_floor(float(tol.get("ms_floor_db", -5.5)), orig_ms_mean), 2
    )
    ms_ceil_eff = round(
        float(
            ms_ceil
            if ms_ceil is not None
            else tol.get("ms_ceil_db", max(-3.6, min(-2.5, orig_ms_mean + 1.0)))
        ),
        2,
    )
    plr_min, plr_max, sub_min, punch_min, sub_808 = (
        float(tol.get("plr_min_db", 8.4)),
        float(tol.get("plr_max_db", 15.0)),
        float(tol.get("sub_mono_min", 0.85)),
        float(tol.get("punch_min_db", 2.4)),
        bool(tol.get("sub_808_heavy", False)),
    )
    kp3_lim = float(tol.get("kp3_max_db", 2.55))
    loud_ranked = sorted(
        [s for s in secs if getattr(s, "stratum", "") != "quiet"] or list(secs),
        key=lambda s: float(getattr(s, "rms_db", -60.0)) + 0.01 * float(s.start_s),
        reverse=True,
    )
    era_sids, int6_sids, base_ctxs = (
        {str(s.id) for s in loud_ranked[: (2 if fast_mode else 4)]},
        {str(s.id) for s in loud_ranked[:4]},
        {},
    )
    use_full_int6 = (full_d > 0.0) and (not fast_mode)
    try:
        from mix_alchemist.audit.full_song_integrity_audit import precompute_reference_context

        base_ctxs = (
            {"__full__": precompute_reference_context(base_auds["__full__"], sr=sr)}
            if use_full_int6
            else {
                sid: precompute_reference_context(base_auds[sid], sr=sr)
                for sid in int6_sids
                if sid in base_auds
            }
        )
    except (ImportError, ValueError, RuntimeError) as exc:
        _LOG.warning(
            "precompute_reference_context unavailable (%s); falling back to raw audio audit", exc
        )
    topo = _ensure_stage3b_topology(sess, g_raw, topology)
    seed_ops, bus_added = (
        insert_generic_bus_clarity(base_ops, sess, g_raw, max_ops=max_ops, topology=topo)
        if insert_bus_clarity
        else ([copy.deepcopy(dict(o)) for o in base_ops], 0)
    )
    rt = _resolve_stage3b_roles(seed_ops, sess, g_raw, topology=topo)
    gt, dr, ba, ki, ot = rt["guitars"], rt["drums"], rt["bass"], rt["kick"], rt["other"]
    kick_stems, orig_kp3_ref = _extract_steady_kick_refs(
        g_ref, base_auds, secs, ki, sr, max_workers
    )
    ve_list = [copy.deepcopy(dict(v)) for v in (vol_envelopes or ())]

    def _pe(o):
        return list(parmenv_builder(o)) if callable(parmenv_builder) else list(parmenv_ops)

    skw = {
        "target_lufs": target_lufs,
        "lufs_offset": lufs_off,
        "ms_floor": ms_floor,
        "ms_ceil": ms_ceil_eff,
        "plr_min": plr_min,
        "plr_max": plr_max,
        "sub_min": sub_min,
        "punch_min": punch_min,
        "sub_808_heavy": sub_808,
        "kp3_lim": kp3_lim,
        "era_sids": era_sids,
        "int6_sids": int6_sids,
        "kick_stems": kick_stems,
        "orig_kp3_ref": orig_kp3_ref,
        "orig_ms_map": orig_ms_map,
        "base_auds": base_auds,
        "base_ctxs": base_ctxs,
        "max_workers": max_workers,
        "run_int6": False,
        "bal_ref_ops": list(base_ops),
        "bal_roles": rt,
    }
    if (s_req := str(polish_solver).lower()) in ("scbo", "sep_cma", "auto"):
        from mix_alchemist.engine.subspace_bo_polish import run_scbo_polish

        pol_ops, pol_info = run_scbo_polish(
            base_ops,
            seed_ops,
            sess,
            ref_paths,
            secs=secs,
            g_raw=g_raw,
            rt=rt,
            pe_fn=_pe,
            skw=skw,
            full_d=full_d,
            lufs_off=lufs_off,
            ms_floor=ms_floor,
            ms_ceil_eff=ms_ceil_eff,
            bus_added=bus_added,
            max_workers=max_workers,
            use_neural=eff_use_neural,
            master_waves=master_waves,
            finalist_k=finalist_k,
            seed=seed,
            ref_profile=ref_profile,
            t0=t0,
            subspace_basis=subspace_basis,
            diff_graph=diff_graph,
            diff_judge=diff_judge,
            diff_stems=diff_stems,
            fast_mode=fast_mode,
            use_fast_shm_neural=use_fast_shm_neural,
            all_secs=all_secs,
            verify_winner_all_sections=verify_winner_all_sections,
            g_ref=g_ref,
            x0_cache=cache_map,
            vol_envelopes=ve_list,
            solver_req=s_req,
        )
        b_ok = bool(pol_info.get("stage_b_neural_inram", False))
        pol_info["neural_profile"] = eff_profile
        pol_info["neural_status"] = (
            ("active_daemon" if b_ok else eff_nstatus) if eff_use_neural else eff_nstatus
        )
        return pol_ops, pol_info

    p1_deltas = (
        ("s3_base", {"safe_limiter": True}),
        (
            "p1_bal_clean",
            {
                "vol": {gt: 0.35, dr: -0.25},
                "master": {
                    "el_s240": 0.25,
                    "el_width": -0.15,
                    "eq_2k2": -0.7,
                    "eq_13k5": 0.3,
                    "lim_drv": -0.15,
                },
                "safe_limiter": True,
            },
        ),
        (
            "p1_v2_coh",
            {
                "vol": {gt: 0.40, ba: 0.30, dr: -0.25},
                "master": {
                    "eq_70": 0.6,
                    "eq_2k2": -0.9,
                    "tb_coh": 0.06,
                    "tb_tuck": 0.8,
                    "el_width": -0.20,
                    "sc_pct": 10.0,
                },
                "safe_limiter": True,
            },
        ),
        (
            "p1_pq_snap",
            {
                "vol": {gt: 0.45, dr: -0.25, ot: -0.5},
                "master": {
                    "eq_560": -0.4,
                    "eq_4k2": 0.5,
                    "um_rec": 10.0,
                    "el_s240": 0.6,
                    "el_s4k": 0.5,
                    "el_width": 0.55,
                    "eq_stilt": 0.65,
                },
                "safe_limiter": True,
            },
        ),
        (
            "p1_warm_punch",
            {
                "vol": {gt: 0.30, ba: 0.35, ki: -0.25},
                "master": {
                    "eq_35": -0.5,
                    "eq_70": 0.7,
                    "eq_140": 0.5,
                    "sc_pct": 12.0,
                    "lim_drv": -0.10,
                },
                "safe_limiter": True,
            },
        ),
        (
            "p1_safe_headroom",
            {
                "vol": {ki: -0.35, dr: -0.25, ba: -0.20},
                "master": {
                    "eq_2k2": -0.7,
                    "el_width": -0.25,
                    "eq_stilt": -0.35,
                    "um_tame": -10.0,
                    "lim_drv": -0.55,
                    "lim_opto": -0.15,
                },
                "safe_limiter": True,
            },
        ),
    )
    p1_cands = [(nm, _apply_bus_delta(seed_ops, d)) for nm, d in p1_deltas]
    g1 = [
        ac.apply_compiled_to_graph(
            g_raw, {"recipe": {"ops": ops}, "vol_envelopes": ve_list, "parmenvs": _pe(ops)}
        )
        for _, ops in p1_cands
    ]
    j1 = [
        {
            "graph": g,
            "t0_s": float(s.start_s),
            "dur_s": float(s.dur_s),
            "return_premaster": False,
            "_ci": ci,
            "_sid": str(s.id),
        }
        for ci, g in enumerate(g1)
        for s in secs
    ]
    ren1 = hfm.Renderer(
        preroll_s=(1.5 if fast_mode else 3.0),
        cache_mb=768.0,
        volatile=tuple(sorted({0} | {int(t) for t in rt.values() if t is not None})),
    )
    try:
        outs1 = ren1.render_batch(j1, workers=min(int(max_workers), len(j1)))
    finally:
        ren1.close()
    a1: list[dict[str, np.ndarray]] = [{} for _ in p1_cands]
    for jb, r in zip(j1, outs1, strict=False):
        a1[jb["_ci"]][jb["_sid"]] = ensure_stereo_f32(r["mix"])
    p1_res = _score_stage_a_dsp_batch(p1_cands, a1, secs, sr, ref_paths, **skw)
    auds_pool: dict[str, dict[str, np.ndarray]] = {
        p1_cands[ci][0]: a1[ci] for ci in range(len(p1_cands))
    }
    champ_b = sorted(p1_res, key=lambda x: x["sel_score"], reverse=True)[0]
    y_tot, y_feas = len(p1_res), sum(1 for r in p1_res if r["feasible"])

    n_waves = max(1, int(master_waves)) if master_waves is not None else (3 if use_neural else 2)
    sec_map = {str(s.id): {"start_s": float(s.start_s), "dur_s": float(s.dur_s)} for s in secs}
    g_base_m = ac.apply_compiled_to_graph(
        g_raw,
        {
            "recipe": {"ops": champ_b["ops"]},
            "vol_envelopes": ve_list,
            "parmenvs": _pe(champ_b["ops"]),
        },
    )
    ren_m = hfm.Renderer(preroll_s=(1.5 if fast_mode else 3.0), cache_mb=768.0, volatile=(0,))
    msess = ren_m.prepare_master_session(
        g_base_m,
        sec_map,
        preroll_s=(1.5 if fast_mode else 3.0),
        workers=min(8, max(1, int(max_workers)), len(sec_map)),
    )
    m_macros = (
        (
            "m0_warm_v2",
            {
                "eq_35": -0.9,
                "eq_70": 0.8,
                "eq_140": 0.7,
                "eq_2k2": -1.1,
                "eq_4k2": 0.6,
                "eq_13k5": -0.4,
                "um_rec": 12.0,
                "tb_coh": 0.04,
                "tb_tuck": 0.8,
                "sc_gain": 0.15,
            },
        ),
        (
            "m0_era_tilt",
            {
                "eq_35": -1.0,
                "eq_70": 0.9,
                "eq_140": 0.7,
                "eq_280": -0.4,
                "eq_560": -0.5,
                "eq_2k2": -1.1,
                "eq_4k2": 0.7,
                "eq_13k5": -0.8,
                "el_width": -0.15,
                "tb_coh": 0.04,
            },
        ),
        (
            "m0_pq_open",
            {
                "eq_35": -0.7,
                "eq_70": 0.6,
                "eq_2k2": -0.8,
                "eq_4k2": 0.7,
                "eq_7k8": 0.4,
                "um_rec": 14.0,
                "el_s240": 0.5,
                "el_s4k": 0.4,
                "el_width": 0.45,
                "eq_stilt": 0.45,
            },
        ),
        (
            "m0_v2_coh",
            {
                "eq_35": -0.8,
                "eq_70": 0.8,
                "eq_2k2": -1.2,
                "el_width": -0.25,
                "eq_stilt": -0.30,
                "tb_coh": 0.07,
                "tb_tuck": 1.1,
                "tb_deess": 0.4,
                "sc_pct": 14.0,
                "sc_gain": 0.18,
            },
        ),
        (
            "m0_synergy",
            {
                "eq_35": -0.8,
                "eq_70": 0.7,
                "eq_140": 0.6,
                "eq_560": -0.4,
                "eq_2k2": -1.0,
                "eq_4k2": 0.6,
                "um_rec": 12.0,
                "tb_coh": 0.05,
                "sc_pct": 12.0,
                "el_width": -0.10,
            },
        ),
        (
            "m0_headroom",
            {
                "eq_35": -0.7,
                "eq_70": 0.6,
                "eq_560": -0.4,
                "eq_2k2": -0.9,
                "el_width": -0.30,
                "eq_stilt": -0.40,
                "sc_pct": 14.0,
                "lim_drv": -0.45,
                "lim_opto": -0.15,
                "lim_srel": 10.0,
            },
        ),
    )
    champ, pool_all, grad = champ_b, list(p1_res), {}
    try:
        for w in range(n_waves):
            cands_w, dirs_w = [], []
            if w == 0:
                cands_w = [
                    (nm, apply_master_vec(champ["ops"], mv, safe_limiter=True))
                    for nm, mv in m_macros
                ]
            else:
                sh = 0.82 ** (w - 1)
                for p_i, (k_sub, sc) in enumerate([(7, 0.95), (len(MASTER_DIMS_31), 0.42)]):
                    z = {
                        MASTER_DIMS_31[j][0]: float(rng.normal(0.0, MASTER_DIMS_31[j][1] * sh * sc))
                        for j in rng.choice(len(MASTER_DIMS_31), size=k_sub, replace=False)
                    }
                    cands_w.extend(
                        [
                            (f"m{w}_p{p_i}p", apply_master_vec(champ["ops"], z, safe_limiter=True)),
                            (
                                f"m{w}_p{p_i}m",
                                apply_master_vec(
                                    champ["ops"], {k: -v for k, v in z.items()}, safe_limiter=True
                                ),
                            ),
                        ]
                    )
                    dirs_w.append((len(cands_w) - 2, z))
                cands_w.append(
                    (f"m{w}_nes", apply_master_vec(champ["ops"], grad, safe_limiter=True))
                    if grad
                    else (
                        f"m{w}_ex",
                        apply_master_vec(
                            champ["ops"],
                            {
                                MASTER_DIMS_31[j][0]: float(
                                    rng.normal(0.0, MASTER_DIMS_31[j][1] * sh * 0.75)
                                )
                                for j in rng.choice(len(MASTER_DIMS_31), size=7, replace=False)
                            },
                            safe_limiter=True,
                        ),
                    )
                )
                elites_now = sorted(pool_all, key=lambda x: x["sel_score"], reverse=True)[:4]
                if len(elites_now) >= 2:
                    b_ops = copy.deepcopy(elites_now[0]["ops"])
                    for o0, o1 in zip(b_ops, elites_now[1]["ops"], strict=False):
                        if (
                            o0.get("op") == "insert_jsfx"
                            and int(o0.get("track", -1)) == 0
                            and o0.get("js_path") == o1.get("js_path")
                        ):
                            o0["sliders"] = [
                                round(0.65 * float(a) + 0.35 * float(b), 4)
                                for a, b in zip(o0["sliders"], o1["sliders"], strict=False)
                            ]
                    cands_w.append((f"m{w}_blend", apply_master_vec(b_ops, {}, safe_limiter=True)))
                else:
                    cands_w.append(
                        (
                            f"m{w}_drv",
                            apply_master_vec(
                                champ["ops"], {"lim_drv": -0.20 * sh}, safe_limiter=True
                            ),
                        )
                    )
            m_gs = [
                ac.apply_compiled_to_graph(
                    g_raw, {"recipe": {"ops": ops}, "vol_envelopes": ve_list, "parmenvs": _pe(ops)}
                )
                for _, ops in cands_w
            ]
            m_auds = msess.render_master_batch(
                m_gs, workers=min(int(max_workers), len(m_gs) * len(sec_map))
            )
            res_w = _score_stage_a_dsp_batch(cands_w, m_auds, secs, sr, ref_paths, **skw)
            for (cn, _), ma in zip(cands_w, m_auds, strict=False):
                auds_pool[cn] = ma
            y_tot += len(res_w)
            y_feas += sum(1 for r in res_w if r["feasible"])
            if dirs_w:
                g_acc: dict[str, float] = {}
                for idx_p, z in dirs_w:
                    wst = float(
                        np.clip(
                            (
                                float(res_w[idx_p]["sel_score"])
                                - float(res_w[idx_p + 1]["sel_score"])
                            )
                            / 1.2,
                            -1.0,
                            1.0,
                        )
                    )
                    for k, v in z.items():
                        g_acc[k] = g_acc.get(k, 0.0) + 0.65 * wst * v
                grad = {
                    k: 0.45 * grad.get(k, 0.0) + g_acc.get(k, 0.0) for k in set(grad) | set(g_acc)
                }
            pool_all.extend(res_w)
            champ = sorted(pool_all, key=lambda x: x["sel_score"], reverse=True)[0]
    finally:
        msess.close()
        ren_m.close()
    t_b = time.perf_counter()
    stage_a_s = round(t_b - t0, 2)
    uniq = {c["name"]: c for c in pool_all}
    top6_pre = sorted(
        uniq.values(), key=lambda x: (bool(x["feasible"]), float(x["sel_score"])), reverse=True
    )[:6]
    top6_aud = _audit_int6_finalists(
        top6_pre,
        auds_pool,
        int6_sids=int6_sids,
        base_auds=base_auds,
        base_ctxs=base_ctxs,
        sr=sr,
        sub_808_heavy=sub_808,
        full_d=full_d,
        use_full_int6=use_full_int6,
        g_raw=g_raw,
        pe_fn=_pe,
        vol_envelopes=ve_list,
        max_workers=max_workers,
    )
    top_fin = sorted(
        top6_aud,
        key=lambda x: (
            bool(x.get("int6_audited", False)) and bool(x["feasible"]),
            bool(x["feasible"]),
            int(x.get("int6_crit", 0)) == 0,
            float(x["sel_score"]),
        ),
        reverse=True,
    )[: max(1, min(6, int(finalist_k)))]
    use_shm_eff = bool(fast_mode) if use_fast_shm_neural is None else bool(use_fast_shm_neural)
    neural_status_out: dict[str, Any] = {
        "neural_profile": eff_profile,
        "neural_status": eff_nstatus,
        "stage_b_neural_inram": False,
    }
    fin, b_neural = (
        _score_stage_b_neural_inram(
            top_fin,
            auds_pool,
            secs,
            sr,
            ref_profile=ref_profile,
            fast_mode=bool(fast_mode),
            use_fast_shm=use_shm_eff,
            neural_profile=eff_profile,
            neural_status_out=neural_status_out,
        )
        if eff_use_neural
        else (top_fin, False)
    )
    fin = sorted(
        fin,
        key=lambda x: (
            bool(x.get("int6_audited", False)) and bool(x["feasible"]),
            bool(x["feasible"]),
            int(x.get("int6_crit", 0)) == 0,
            float(x["sel_score"]),
        ),
        reverse=True,
    )
    stage_b_s, win = round(time.perf_counter() - t_b, 2), fin[0]
    win_verify_info: dict[str, Any] | None = None
    if verify_winner_all_sections and len(all_secs) > len(secs):
        win, win_verify_info = _verify_winner_all_sections(
            win,
            p1_res[0],
            all_secs,
            secs,
            auds_pool,
            g_raw=g_raw,
            g_ref=g_ref,
            cache_map=cache_map,
            pe_fn=_pe,
            sr=sr,
            ref_paths=ref_paths,
            skw=skw,
            use_neural=eff_use_neural,
            use_fast_shm=use_shm_eff,
            ref_profile=ref_profile,
            vol_envelopes=ve_list,
            max_workers=max_workers,
            neural_profile=eff_profile,
        )
    return win["ops"], {
        "enabled": True,
        "two_stage": True,
        "solver": "legacy",
        "stage_a_int6_deferred": True,
        "int6_audited_cands": len(top6_aud),
        "int6_audited": bool(win.get("int6_audited", False)),
        "vol_envelopes_preserved": True,
        "n_vol_envelopes_eval": len(ve_list),
        "stage_a_windows": len(secs),
        "stage_a_cands": y_tot,
        "stage_b_finalists": len(top_fin),
        "stage_b_neural_inram": bool(b_neural),
        "neural_profile": neural_status_out["neural_profile"],
        "neural_status": neural_status_out["neural_status"],
        "stage_b_zero_disk_wav": bool(use_shm_eff and b_neural),
        "winner_all_sections_verified": bool(win_verify_info),
        "winner_verify_sections": (len(all_secs) if win_verify_info else len(secs)),
        **({"winner_verify": win_verify_info} if win_verify_info else {}),
        "stage_a_wall_s": stage_a_s,
        "stage_b_wall_s": stage_b_s,
        "winner": win["name"],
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
        "wave1_top": champ_b["name"],
        "master_waves": n_waves,
        "finalists": [
            {k: v for k, v in f.items() if k != "ops" and not k.startswith("_")} for f in fin
        ],
    }
