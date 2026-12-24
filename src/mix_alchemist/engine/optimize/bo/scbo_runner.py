"""End-to-end Active-Subspace Constrained Multi-Fidelity GP Polish (SCBO) runner."""

from __future__ import annotations

import copy
import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import qmc

from mix_alchemist.engine.dsp_plugin_spec import get_slider_val, set_slider_vals
from mix_alchemist.engine.optimize.bo.active_subspace import (
    SubspaceBasis,
    apply_global_premaster_trim,
    build_int6_safety_ops,
    build_kp3_relaxation_ops,
    build_lufs_target_ops,
    decode_latent_to_ops,
    extract_jacobian_active_subspace,
)
from mix_alchemist.engine.optimize.bo.gp_surrogate import (
    MultiFidelityResidualGP,
    SepCMAES,
    extract_constraint_margins,
    propose_scbo_batch,
)

_LOG = logging.getLogger(__name__)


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


def compute_min_constraint_slack(
    rec: Mapping[str, Any],
    *,
    target_lufs: float = -11.5,
    ms_floor: float = -5.5,
    ms_ceil: float = -2.5,
    plr_min: float = 8.0,
    sub_min: float = 0.85,
    sub_808_heavy: bool = False,
    kp3_lim: float = 2.55,
    lufs_offset: float = 0.0,
) -> tuple[float, float]:
    """Return `(min_slack, sum_violation)` from constraint margins (`min_slack >= 0` iff feasible)."""
    c = extract_constraint_margins(
        rec,
        target_lufs=float(target_lufs),
        ms_floor=float(ms_floor),
        ms_ceil=float(ms_ceil),
        plr_min=float(plr_min),
        sub_min=float(sub_min),
        sub_808_heavy=bool(sub_808_heavy),
        kp3_lim=float(kp3_lim),
        lufs_offset=float(lufs_offset),
    )
    return float(-np.max(c)), float(np.sum(np.maximum(0.0, c)))


def _rank_key(
    rec: Mapping[str, Any],
    *,
    ckw: Mapping[str, Any] | None = None,
    phase1_active: bool = False,
) -> tuple[bool, bool, bool, float, float, float]:
    audited = bool(rec.get("int6_audited", False))
    feas = bool(rec.get("feasible", False))
    crit_ok = int(rec.get("int6_crit", 0)) == 0
    score = float(rec.get("sel_score", -1e9))
    if feas or not phase1_active:
        return (audited and feas, feas, crit_ok, 0.0, 0.0, score)
    # Phase-I Feasibility Restoration: maximize min constraint slack (minimize total violation) before objective.
    if ckw is not None:
        min_slack, sum_viol = compute_min_constraint_slack(rec, **ckw)
    else:
        min_slack = -float(rec.get("constraint_viol", 0.0))
        sum_viol = float(rec.get("constraint_viol", 0.0))
    return (
        audited and feas,
        feas,
        crit_ok,
        round(float(min_slack), 5),
        -round(float(sum_viol), 5),
        score,
    )


def phase1_rank_key(
    rec: Mapping[str, Any],
    *,
    ckw: Mapping[str, Any] | None = None,
) -> tuple[bool, bool, bool, float, float, float]:
    """Public Phase-I feasibility-restoration ranking key (maximizes min slack when infeasible)."""
    return _rank_key(rec, ckw=ckw, phase1_active=True)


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
    anchor_rec = res0[0]
    anchor_min_slack, _anchor_sum_viol = compute_min_constraint_slack(anchor_rec, **ckw)
    phase1_active = bool(anchor_min_slack < 0.0 or (not bool(anchor_rec["feasible"])))

    def _rk(r: Mapping[str, Any]) -> tuple[bool, bool, bool, float, float, float]:
        return _rank_key(r, ckw=ckw, phase1_active=phase1_active)

    champ_w0 = max(res0, key=_rk)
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
    if phase1_active and float(champ_w0.get("sub", 1.0)) < float(skw["sub_min"]):
        from mix_alchemist.engine.stage3b_polish import apply_master_vec

        t_cands.append(
            (
                "scbo_w0_sub_mono_fix",
                apply_master_vec(
                    champ_w0["ops"],
                    {"el_mono_hz": 40.0, "el_mono_pct": 45.0, "el_width": -0.30, "tb_coh": 0.15},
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
        champ_w0 = max(pool_all, key=_rk)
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
        _rk(champ_w0),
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
                best_now = max(pool_all, key=_rk)
                cur_best = _rk(best_now)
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
                        {c["name"]: c for c in pool_all}.values(), key=_rk, reverse=True
                    )[:k_mid]
                    if anchor_rec["name"] not in {c["name"] for c in pick_m}:
                        pick_m = [*pick_m[: max(0, k_mid - 1)], anchor_rec]
                    _eval_neural(pick_m)
        finally:
            msess.close()
            ren_m.close()
    # Deferred `_audit_int6`: audit Top-6 finalists + anchor + ALL already neural-scored Wave-1 candidates!
    by_name_pre = {c["name"]: c for c in pool_all}
    top6_pre = sorted(by_name_pre.values(), key=_rk, reverse=True)[:6]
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
    ranked_aud = sorted(aud_by_name.values(), key=_rk, reverse=True)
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
        fin = sorted(audited_neural or ranked_aud[:k_fin], key=_rk, reverse=True)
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
    win = fin[0] if _rk(fin[0]) >= _rk(anchor_eval) else anchor_eval
    win_min_slack, _win_sum_viol = compute_min_constraint_slack(win, **ckw)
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
        "phase1_restoration_active": bool(phase1_active),
        "anchor_min_slack": round(anchor_min_slack, 4),
        "winner_min_slack": round(win_min_slack, 4),
        "anchor_sel_score": float(anchor_eval["sel_score"]),
        "zero_regression_ok": _rk(win) >= _rk(anchor_eval),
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
