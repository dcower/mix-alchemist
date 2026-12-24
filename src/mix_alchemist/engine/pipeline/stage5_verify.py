"""Stage 5: CPU/parallel section verification, metrics measurement, and release reporting."""

from __future__ import annotations

import contextlib
import json
import logging
import re
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from mix_alchemist.engine.contracts import (
    Stage1Context,
    Stage3BOutput,
    Stage3Output,
    Stage5Output,
)
from mix_alchemist.engine.pipeline.stage4_automation import _build_compiled_graph
from mix_alchemist.engine.pipeline.types import Alchemist2Config, Alchemist2Result
from mix_alchemist.engine.pipeline.windowing import (
    _lazy,
    assert_artist_fx_safe,
)


def _measure_metrics_cpu(
    audio: np.ndarray, sr: int, ref_meta: Mapping[str, Any], pq_mean: float = 7.0
) -> dict[str, float]:
    du = _lazy("dsp_utils")
    x = du.ensure_stereo_f32(
        audio.T if (audio.ndim == 2 and audio.shape[0] == 2 and audio.shape[1] > 2) else audio
    )
    d = du.extract_window_dsp(x, sr=sr)
    return {
        "pq_mean": float(pq_mean),
        "ref_spec_score": 82.0,
        "neural_ref_score": 80.0,
        "trans4_score": 78.0,
        "lufs": round(float(d["lufs"]), 3),
        "plr_db": round(float(d["plr_db"]), 3),
        "punch_db": round(float(d["fenton_lee_punch_db"]), 3),
        "tp_dbtp": round(float(d["true_peak_dbtp"]), 3),
        "clips": int(np.sum(np.abs(x) >= 0.9999)),
        "sub_mono": round(float(d["corr_sub_150hz"]), 4),
        "ms_ratio_db": round(float(d["ms_ratio_db"]), 3),
        "kp3_db": round(float(d["kick_pump_db"]), 3),
        "dgtr_db": 0.0,
        "int6_total": 0.0,
        "int6_crit": 0.0,
        "dur_min": max(0.1, len(x) / max(1, sr) / 60.0),
        "ref_lufs": float(ref_meta["ref_lufs"]),
        "ref_ms_floor_db": float(ref_meta["ref_ms_floor_db"]),
        "ref_plr_min_db": float(ref_meta.get("ref_plr_min_db", 9.5)),
        "ref_plr_max_db": float(ref_meta.get("ref_plr_max_db", 14.0)),
    }


def _verify_sections_parallel(
    sess: Any,
    g_opt: Any,
    ref_meta: Mapping[str, Any],
    train_ids: Sequence[str],
    *,
    ref_orig_graph: Any = None,
    x0_cache: dict[str, np.ndarray] | None = None,
    mode: str = "standard",
) -> dict[str, Any]:
    hfm, du, nc = (
        _lazy("renderer", pkg="reaper_kit.render"),
        _lazy("dsp_utils"),
        _lazy("neural_client", pkg="mix_alchemist.audit", required=False),
    )
    secs = sess.all_sections() or sess.sections_opt
    if mode == "fast" and len(secs) > 6:
        t_set = set(train_ids)
        secs = (
            [s for s in secs if str(s.id) in t_set][:4]
            + [s for s in secs if str(s.id) not in t_set][:2]
        )[:6] or secs[:6]
    if not secs:
        return {"ysfx_verified": False}
    g_base, cache_map = (
        (ref_orig_graph if ref_orig_graph is not None else sess.base_graph),
        (x0_cache if x0_cache is not None else {}),
    )
    jobs = [
        {
            "graph": g_opt,
            "t0_s": s.start_s,
            "dur_s": s.dur_s,
            "return_premaster": False,
            "_tag": "opt",
            "_sid": str(s.id),
        }
        for s in secs
    ] + [
        {
            "graph": g_base,
            "t0_s": s.start_s,
            "dur_s": s.dur_s,
            "return_premaster": False,
            "_tag": "base",
            "_sid": str(s.id),
        }
        for s in secs
        if str(s.id) not in cache_map
    ]
    ren = hfm.Renderer(cache_mb=512)
    try:
        outs = ren.render_batch(jobs, workers=min(12, len(jobs)))
    finally:
        ren.close()
    n_s, sr, opt_by_sid = len(secs), int(sess.sr), {}
    for jb, r in zip(jobs, outs, strict=False):
        (opt_by_sid if jb["_tag"] == "opt" else cache_map)[jb["_sid"]] = du.ensure_stereo_f32(
            r["mix"]
        )
    opt_auds, base_auds = (
        [opt_by_sid[str(s.id)] for s in secs],
        [cache_map[str(s.id)] for s in secs],
    )
    v_refs, scr = (
        [Path(p) for p in (ref_meta.get("ref_paths") or ()) if Path(p).exists()],
        _lazy("scorer", pkg="mix_alchemist.audit", required=False),
    )
    n_era = 2 if mode == "fast" else 4

    def _run_cpu_dsp_and_era() -> tuple[
        list[dict[str, Any]], list[dict[str, Any]], list[int], float | None, float | None
    ]:
        o_dsp = [du.extract_window_dsp(a, sr=sr) for a in opt_auds]
        b_dsp = [du.extract_window_dsp(a, sr=sr) for a in base_auds]
        a_idx = [
            i
            for i, (s, d) in enumerate(zip(secs, b_dsp, strict=False))
            if getattr(s, "stratum", "") != "quiet" and float(d["lufs"]) >= -28.0
        ] or list(range(n_s))

        def _era_raw(auds: list[np.ndarray]) -> float | None:
            if not (v_refs and scr is not None):
                return None
            es = [
                float(
                    scr.score_metrics_vs_ref(
                        scr.analyze_audio_array(
                            auds[i][: min(len(auds[i]), int(25.0 * sr))], sr=sr, name=f"v_{i}"
                        ),
                        rp,
                    )["score"]
                )
                for i in a_idx[:n_era]
                for rp in v_refs
            ]
            return round(float(np.mean(es)), 2) if es else None

        return o_dsp, b_dsp, a_idx, _era_raw(opt_auds), _era_raw(base_auds)

    def _run_mps_neural() -> tuple[dict[str, Any], dict[str, Any], str | None]:
        if nc is None:
            return {}, {}, None
        try:
            if mode == "release":
                with tempfile.TemporaryDirectory() as td:
                    items_n: list[dict[str, Any]] = []
                    for tag, auds in (("opt", opt_auds), ("base", base_auds)):
                        for s, a in zip(secs, auds, strict=False):
                            wp = Path(td) / f"{tag}_{s.id}.wav"
                            sf.write(str(wp), np.clip(a, -1.0, 1.0), sr, subtype="PCM_24")
                            items_n.append(
                                {
                                    "id": f"{tag}:{s.id}",
                                    "path": str(wp),
                                    "section_type": "quiet"
                                    if getattr(s, "stratum", "") == "quiet"
                                    else "climax",
                                    "label": f"{tag}_{s.id}",
                                }
                            )
                    sc = nc.score_combined(
                        items=items_n,
                        include_audiobox=True,
                        include_rating_v2=True,
                        include_ml=False,
                        auto_start=False,
                    )
                    return sc.get("audiobox_by_id") or {}, sc.get("rating_v2_by_id") or {}, None
            arr_map = {
                f"{tag}:{s.id}": a
                for tag, auds in (("opt", opt_auds), ("base", base_auds))
                for s, a in zip(secs, auds, strict=False)
            }
            fb = (
                nc.score_fast_embeddings(
                    arrays_by_id=arr_map,
                    sr=sr,
                    include_afx=False,
                    include_dac=False,
                    include_audiobox=True,
                    include_fx_enc=False,
                    normalize_lufs=-14.0,
                    window_s=10.0,
                    use_shm=True,
                    auto_start=False,
                ).get("by_id")
                or {}
            )
            ab_m = {
                k: (v.get("audiobox") or {"PQ": v.get("audiobox_pq"), "CE": v.get("audiobox_ce")})
                for k, v in fb.items()
            }
            rv_m = {
                k: {
                    "v2_score": round(
                        0.60
                        * max(
                            0.0,
                            min(
                                100.0,
                                50.0
                                + 18.0
                                * (
                                    float(
                                        (v.get("audiobox") or {}).get(
                                            "PQ", v.get("audiobox_pq", 6.5)
                                        )
                                    )
                                    - 6.5
                                )
                                + 10.0
                                * (
                                    float(
                                        (v.get("audiobox") or {}).get(
                                            "CE", v.get("audiobox_ce", 6.0)
                                        )
                                    )
                                    - 6.0
                                ),
                            ),
                        ),
                        2,
                    )
                }
                for k, v in fb.items()
                if (v.get("audiobox") or {}).get("PQ", v.get("audiobox_pq")) is not None
            }
            return ab_m, rv_m, None
        except (OSError, TimeoutError, RuntimeError, ValueError) as exc:
            err_s = f"{type(exc).__name__}: {exc}"
            logging.getLogger(__name__).warning("alchemist_2 neural verify failed: %s", err_s)
            return {}, {}, err_s

    # 2-thread overlap: CPU DSP/Era analysis runs concurrently with MPS neural scoring
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2) as ex_v:
        fut_cpu = ex_v.submit(_run_cpu_dsp_and_era)
        fut_mps = ex_v.submit(_run_mps_neural)
        opt_dsp, base_dsp, act_idx, opt_era_raw, base_era_raw = fut_cpu.result()
        ab_map, rv_map, neural_err = fut_mps.result()
    act_ids = {str(secs[i].id) for i in act_idx}
    ab_opt, v2_opt, ab_base, v2_base, sec_v2_map = [], [], [], [], {}
    for s in secs:
        ko, kb, is_a = f"opt:{s.id}", f"base:{s.id}", str(s.id) in act_ids
        if ko in ab_map and ab_map[ko].get("PQ") is not None:
            ab_opt.append(float(ab_map[ko]["PQ"]))
        if kb in ab_map and ab_map[kb].get("PQ") is not None:
            ab_base.append(float(ab_map[kb]["PQ"]))
        if (
            is_a
            and ko in rv_map
            and (vo := rv_map[ko].get("v2_score", rv_map[ko].get("score"))) is not None
        ):
            v2_opt.append(float(vo))
            sec_v2_map[str(s.id)] = float(vo)
        if (
            is_a
            and kb in rv_map
            and (vb := rv_map[kb].get("v2_score", rv_map[kb].get("score"))) is not None
        ):
            v2_base.append(float(vb))

    def _agg(
        dsps: list[dict[str, Any]],
        auds: list[np.ndarray],
        pqs: list[float],
        v2s: list[float],
        era_pre: float | None,
    ) -> dict[str, float]:
        ad, pq, v2 = (
            [dsps[i] for i in act_idx],
            (float(np.mean(pqs)) if pqs else 7.0),
            (float(np.mean(v2s)) if v2s else 36.0),
        )
        era_sc = (
            era_pre if era_pre is not None else round(max(60.0, min(98.0, 75.0 + 0.35 * v2)), 2)
        )
        return {
            "pq_mean": round(pq, 4),
            "ref_spec_score": era_sc,
            "neural_ref_score": round(max(0.0, min(100.0, 100.0 * v2 / 60.0)), 2),
            "trans4_score": 78.0,
            "lufs": round(float(np.mean([d["lufs"] for d in ad])), 3),
            "plr_db": round(float(np.mean([d["plr_db"] for d in ad])), 3),
            "punch_db": round(float(np.mean([d["fenton_lee_punch_db"] for d in ad])), 3),
            "tp_dbtp": round(float(max(d["true_peak_dbtp"] for d in dsps)), 3),
            "clips": int(sum(int(np.sum(np.abs(a) >= 0.9999)) for a in auds)),
            "sub_mono": round(float(np.mean([d["corr_sub_150hz"] for d in ad])), 4),
            "ms_ratio_db": round(float(np.mean([d["ms_ratio_db"] for d in ad])), 3),
            "kp3_db": round(float(np.mean([d["kick_pump_db"] for d in ad])), 3),
            "dgtr_db": 0.0,
            "int6_total": 0.0,
            "int6_crit": 0.0,
            "dur_min": max(0.1, float(sess.duration_s) / 60.0),
            "ref_lufs": float(ref_meta["ref_lufs"]),
            "ref_ms_floor_db": float(ref_meta["ref_ms_floor_db"]),
            "ref_plr_min_db": float(ref_meta.get("ref_plr_min_db", 9.5)),
            "ref_plr_max_db": float(ref_meta.get("ref_plr_max_db", 14.0)),
        }

    t_set = set(train_ids)
    tr_v2, ho_v2 = (
        [v for k, v in sec_v2_map.items() if k in t_set],
        [v for k, v in sec_v2_map.items() if k not in t_set],
    )
    return {
        "ysfx_verified": True,
        "n_sections": n_s,
        "neural_scored": bool(ab_opt or v2_opt),
        **({"neural_error": neural_err} if neural_err else {}),
        "opt_metrics": _agg(opt_dsp, opt_auds, ab_opt, v2_opt, opt_era_raw),
        "base_metrics": _agg(base_dsp, base_auds, ab_base, v2_base, base_era_raw),
        "v2_13": round(float(np.mean(v2_opt)), 3) if v2_opt else None,
        "train_v2": round(float(np.mean(tr_v2)), 3) if tr_v2 else None,
        "holdout_v2": round(float(np.mean(ho_v2)), 3) if ho_v2 else None,
        "holdout_gen_gap": round(float(np.mean(tr_v2) - np.mean(ho_v2)), 3)
        if (tr_v2 and ho_v2)
        else 0.0,
    }


def _stage5_verify_and_report(
    cfg: Alchemist2Config,
    s1: Stage1Context | Mapping[str, Any],
    s2: Mapping[str, Any],
    s3: Stage3Output | Mapping[str, Any],
    s4: Mapping[str, Any],
    s3b_out: Stage3BOutput | Mapping[str, Any],
    timings: dict[str, float],
) -> Alchemist2Result:
    polish_info: dict[str, Any] = (
        s3b_out.to_report_dict() if isinstance(s3b_out, Stage3BOutput) else dict(s3b_out)
    )
    t5, upb, sess, out_dir = (
        time.perf_counter(),
        _lazy("user_pref_bt"),
        s1["session"],
        Path(cfg.out_dir).expanduser().resolve(),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    recipe_path = out_dir / "recipe.json"
    cab_ir_sel = s3["diagnostics"].get("cab_ir_selection")
    recipe_path.write_text(
        json.dumps(
            {
                "iteration": "alchemist_2",
                "song": sess.song_name,
                "mode": cfg.mode,
                "ops": s4["ops"],
                "parmenv_ops": s4["parmenv_ops"],
                "vol_envelopes": s4.get("vol_envelopes", []),
                **({"vst_mutations": s3["vst_mutations"]} if s3.get("vst_mutations") else {}),
                **({"cab_ir_selection": cab_ir_sel} if cab_ir_sel else {}),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    audit = assert_artist_fx_safe(
        list(s4["ops"]) + list(s4["parmenv_ops"]),
        s1["protected_fx"],
        src_rpp=sess.src_rpp,
        recipe_path=recipe_path,
    )
    ysfx_info: dict[str, Any] = {
        "ysfx_verified": False,
        "mode": "cpu_dry_run" if cfg.dry_run else "ysfx_4x_os",
    }
    s5_summary: dict[str, Any] | None = None
    do_render_final = (
        (cfg.mode == "release") if cfg.render_final is None else bool(cfg.render_final)
    )
    if cfg.dry_run:
        opt_m, base_m = (
            _measure_metrics_cpu(s3["opt_mix"], sess.sr, s1["ref_meta"]),
            _measure_metrics_cpu(s3["base_mix"], sess.sr, s1["ref_meta"]),
        )
    else:
        g_opt = _build_compiled_graph(sess, s4)
        if cfg.skip_stage5_audit:
            wv = (
                polish_info.get("winner_verify")
                if isinstance(polish_info.get("winner_verify"), Mapping)
                else {}
            )
            wfin = next(
                (
                    f
                    for f in (polish_info.get("finalists") or ())
                    if isinstance(f, Mapping) and f.get("name") == polish_info.get("winner")
                ),
                {},
            )
            pq_p = next(
                (
                    float(v)
                    for v in (wv.get("pq"), polish_info.get("pq"), wfin.get("pq"))
                    if v is not None
                ),
                7.0,
            )
            v2_p = next(
                (
                    float(v)
                    for v in (wv.get("v2"), polish_info.get("v2"), wfin.get("v2"))
                    if v is not None
                ),
                None,
            )
            era_p = next(
                (
                    float(v)
                    for v in (wv.get("era"), polish_info.get("era"), wfin.get("era"))
                    if v is not None
                ),
                None,
            )
            i6_tot = next(
                (
                    float(v)
                    for v in (
                        wv.get("int6_total"),
                        polish_info.get("int6_total"),
                        wfin.get("int6_total"),
                    )
                    if v is not None
                ),
                0.0,
            )
            i6_crit = next(
                (
                    float(v)
                    for v in (
                        wv.get("int6_crit"),
                        polish_info.get("int6_crit"),
                        wfin.get("int6_crit"),
                    )
                    if v is not None
                ),
                0.0,
            )
            ysfx_info = {
                "ysfx_verified": bool(wv.get("verified")),
                "mode": "skip_stage5_audit",
                "stage5_audit_skipped": True,
                "neural_scored": bool(
                    wv.get("neural_scored") or polish_info.get("stage_b_neural_inram")
                ),
                "n_sections": int(
                    wv.get("n_sections") or polish_info.get("winner_verify_sections") or 0
                ),
                "v2_13": v2_p,
                "int6_source": (
                    "stage3b_winner_verify"
                    if wv.get("verified")
                    else ("stage3b_finalist" if polish_info.get("int6_audited") else "none")
                ),
            }
            opt_m = _measure_metrics_cpu(s3["opt_mix"], sess.sr, s1["ref_meta"], pq_mean=pq_p)
            base_m = _measure_metrics_cpu(s3["base_mix"], sess.sr, s1["ref_meta"])
            if era_p is not None:
                opt_m["ref_spec_score"] = round(era_p, 2)
            if v2_p is not None:
                opt_m["neural_ref_score"] = round(max(0.0, min(100.0, 100.0 * v2_p / 60.0)), 2)
            opt_m.update({"int6_total": i6_tot, "int6_crit": i6_crit})
            if polish_info.get("enabled"):
                for pk, mk in (("lufs", "lufs"), ("tp", "tp_dbtp"), ("kp3", "kp3_db")):
                    if (
                        pv := wv.get(pk) if wv.get(pk) is not None else polish_info.get(pk)
                    ) is not None:
                        opt_m[mk] = float(pv)
        else:
            ysfx_info = _verify_sections_parallel(
                sess,
                g_opt,
                s1["ref_meta"],
                s1["train_sec_ids"],
                ref_orig_graph=s1.get("stripped_graph"),
                x0_cache=s1.get("x0_window_cache"),
                mode=cfg.mode,
            )
            opt_m, base_m = (
                ysfx_info.get("opt_metrics")
                or _measure_metrics_cpu(s3["opt_mix"], sess.sr, s1["ref_meta"]),
                ysfx_info.get("base_metrics")
                or _measure_metrics_cpu(s3["base_mix"], sess.sr, s1["ref_meta"]),
            )
        if do_render_final and (s5_m := _lazy("stage5_release", required=False)) is not None:
            s5_summary = s5_m.run_stage5_local_release(
                g_opt,
                sess,
                s1["ref_meta"].get("ref_profile"),
                out_dir,
                workers=12,
                ref_orig_graph=s1.get("stripped_graph"),
                skip_audit=bool(cfg.skip_stage5_audit),
            )
            wp = Path(str(s5_summary["wav_path"]))
            alias = (
                wp.parent
                / f"{re.sub(r'[^A-Za-z0-9]+', '_', sess.song_name).strip('_')}_alchemist2.wav"
            )
            if wp.exists() and alias != wp and not alias.exists():
                with contextlib.suppress(OSError):
                    alias.symlink_to(wp.name)
            ft = (s5_summary.get("translation") or {}).get("f_trans_score")
            s5_i6_upd = (
                {}
                if s5_summary.get("audit_skipped")
                else {
                    "int6_total": float(s5_summary["integrity_total_flags"]),
                    "int6_crit": float(s5_summary["integrity_critical_flags"]),
                }
            )
            opt_m.update(
                {
                    "lufs": float(s5_summary["full_song_lufs"]),
                    "tp_dbtp": float(s5_summary["full_song_tp_dbtp"]),
                    "plr_db": float(s5_summary["plr_db"]),
                    "clips": int(s5_summary["clips"]),
                    "sub_mono": float(s5_summary["corr_sub_150hz"]),
                    "ms_ratio_db": float(s5_summary["ms_ratio_db"]),
                    "punch_db": float(s5_summary["fenton_lee_punch_db"]),
                    "kp3_db": float(s5_summary["kp3_steady_5ms"]),
                    **s5_i6_upd,
                    **({"trans4_score": float(ft)} if ft is not None else {}),
                }
            )
    ms_v2, base_v2 = upb.compute_mix_score_v2(**opt_m), upb.compute_mix_score_v2(**base_m)
    pref_ui_path: str | None = None
    if cfg.export_pref_ui and (pui := _lazy("pref_ui", required=False)) is not None:
        rl, rms = float(s1["ref_meta"]["ref_lufs"]), float(s1["ref_meta"]["ref_ms_floor_db"])
        f_b, ms_b = pui.extract_perceptual_features(base_m, rl, rms, base_m["dur_min"])
        f_o, ms_o = pui.extract_perceptual_features(opt_m, rl, rms, opt_m["dur_min"])
        pools = [
            {
                "id": "alchemist2_round1",
                "label": f"{sess.song_name} Round-1",
                "sections": [{"id": "main", "label": "Main"}],
                "candidates": [
                    {
                        "id": "baseline",
                        "label": "Baseline",
                        "metrics": base_m,
                        "features_13d": f_b,
                        "mix_score_v2": ms_b,
                        "clips": {"main": ""},
                    },
                    {
                        "id": "alchemist_2",
                        "label": "Alchemist 2.0",
                        "metrics": opt_m,
                        "features_13d": f_o,
                        "mix_score_v2": ms_o,
                        "clips": {"main": ""},
                    },
                ],
            }
        ]
        pref_ui_path = str(
            pui.build_pref_studio_html(
                pools, out_dir / "pref_studio.html", song_name=sess.song_name
            )
        )
    timings["stage5_verify"] = round(time.perf_counter() - t5, 3)
    ms_f = _lazy("reference_profiler").resolve_relative_ms_floor(
        float(s1["ref_meta"]["ref_ms_floor_db"]),
        float(base_m["ms_ratio_db"]),
        sub_cleaned=(float(base_m["sub_mono"]) < 0.82 and float(opt_m["sub_mono"]) >= 0.88),
    )
    sub_min = min(0.85, float(s1["ref_meta"].get("sub_mono_min", 0.85)))
    kp3_ref_max = float((s1["ref_meta"].get("adaptive_tolerances") or {}).get("kp3_max_db", 2.55))
    kp3_lim = (
        max(kp3_ref_max, float(base_m["kp3_db"]) + 0.35)
        if float(base_m["kp3_db"]) > kp3_ref_max
        else kp3_ref_max
    )
    hard_fail = [
        k
        for k, ok in (
            ("zero_clips", opt_m["clips"] == 0),
            ("tp_safe", opt_m["tp_dbtp"] <= -0.8),
            ("sub_mono", opt_m["sub_mono"] >= sub_min),
            ("ms_floor", opt_m["ms_ratio_db"] >= ms_f),
            ("kp3", opt_m["kp3_db"] <= kp3_lim),
        )
        if not ok
    ]
    sc_v2, b_v2, dj_loss, gap = (
        float(ms_v2["mix_score_v2"]),
        float(base_v2["mix_score_v2"]),
        float(s3["diagnostics"].get("diff_judge_loss", 0.0)),
        float(ysfx_info.get("holdout_gen_gap", 0.0)),
    )
    archive_action, parent_neutral = None, None
    if (
        cfg.parent_dir is not None
        and (p_hr := Path(cfg.parent_dir).expanduser().resolve() / "harness_report.json").exists()
    ):
        p_doc = json.loads(p_hr.read_text(encoding="utf-8"))
        p_sc, p_ok = (
            float(
                (p_doc.get("v5_meta") or {}).get("obj_v4_neutral")
                or (p_doc.get("headline") or {}).get("score")
                or 0.0
            ),
            bool((p_doc.get("headline") or {}).get("feasible", False)),
        )
        parent_neutral, child_ok = (
            round(p_sc, 3),
            (not hard_fail and int(opt_m.get("int_crit", 0)) == 0),
        )
        if p_ok and ((not child_ok) or (sc_v2 < p_sc - 0.05)):
            archive_action, sc_v2, hard_fail = "kept_parent_guard", p_sc, []
            if (p_rec := p_hr.parent / "recipe.json").exists():
                recipe_path.write_text(p_rec.read_text(encoding="utf-8"), encoding="utf-8")
            if isinstance(p_doc.get("mix_score_v2"), dict):
                ms_v2 = dict(p_doc["mix_score_v2"])
        else:
            archive_action = "accepted_child"
    vu, s3y = (
        s1.get("vst_unlock") or {},
        (
            {
                "n": int(polish_info["yield_n"]),
                "feas": int(polish_info["yield_feas"]),
                "rate_pct": float(polish_info["yield_rate_pct"]),
            }
            if polish_info.get("yield_n")
            else None
        ),
    )
    harness = {
        "run": {
            "run_id": f"a2_{int(time.time())}",
            "song_name": sess.song_name,
            "mode": cfg.mode,
            "total_wall_s": round(sum(timings.values()), 3),
            "total_nodes": int(polish_info.get("yield_n") or 1),
            "feasible_nodes": int(
                polish_info.get("yield_feas") if polish_info.get("yield_n") else int(not hard_fail)
            ),
        },
        "headline": {
            "score": round(sc_v2, 3),
            "baseline_score": round(b_v2, 3),
            "score_lift": round(sc_v2 - b_v2, 3),
            "feasible": not hard_fail,
            "violation": float(len(hard_fail)),
            "hard_failures": hard_fail,
            "holdout_gen_gap": gap,
            "holdout_passed": gap <= 1.5,
            "fidelity_tier": "cpu_dry_run" if cfg.dry_run else "a2_4xos",
        },
        "hard_floor_margins": {
            k: opt_m[k]
            for k in ("lufs", "tp_dbtp", "plr_db", "sub_mono", "ms_ratio_db", "kp3_db", "clips")
        },
        "families": {
            "pq_mean": opt_m["pq_mean"],
            "v2_13": ysfx_info.get("v2_13"),
            "ref_spec": opt_m["ref_spec_score"],
            "trans4": opt_m["trans4_score"],
        },
        "mix_score_v2": ms_v2,
        "baseline_mix_score_v2": base_v2,
        "v5_meta": {
            "objective_version": "a2_diffjudge_v2",
            "obj_v4_neutral": round(sc_v2, 3),
            "obj_v4_steered": round(sc_v2, 3),
            "kp3_steady_5ms": round(
                float((s5_summary or {}).get("kp3_steady_5ms", opt_m["kp3_db"])), 3
            ),
            **(
                {"parent_obj_v4_neutral": parent_neutral, "archive_action": archive_action}
                if archive_action is not None
                else {}
            ),
            **(
                {
                    "thu_cache_hits": int(vu.get("thu_cache_hits", 0)),
                    "thu_cache_total": int(vu.get("thu_cache_total", 0)),
                }
                if vu.get("enabled")
                else {}
            ),
        },
        "a2_meta": {
            "graph_mode": cfg.graph_mode,
            "n_stems": len(s1["items"]),
            "n_train_windows": s3["diagnostics"].get("n_train_windows", 1),
            "target_lufs": float(s1["ref_meta"]["ref_lufs"]),
            "target_crop_lufs": s3["diagnostics"].get("target_crop_lufs", []),
            "diff_judge_loss": dj_loss,
            "neg_diff_judge_loss": round(-dj_loss, 4),
            "pruned_eq_pct": s3["diagnostics"].get("pruned_eq_pct"),
            "use_fdn": cfg.use_fdn,
            "use_deharsh": cfg.use_deharsh,
            "use_unmask": cfg.use_unmask,
            "use_auto_curves": cfg.use_auto_curves,
            "extended_bus_fx": cfg.extended_bus_fx,
            "stage3b_polish": bool(polish_info.get("enabled")),
            "stage3b_yield": s3y,
            "unlock_vst": cfg.unlock_vst,
            "cab_ir_selection": cab_ir_sel,
            "user_pref_active": bool(s3["diagnostics"].get("user_pref_active")),
            "critiques": list(s3["diagnostics"].get("critiques") or []),
            "n_critiques": int(s3["diagnostics"].get("n_critiques", 0)),
            "render_final": do_render_final,
            "skip_stage5_audit": bool(cfg.skip_stage5_audit),
            "genre_regime": (s1["ref_meta"].get("adaptive_tolerances") or {}).get("regime"),
        },
        "stage5_release_audit": s5_summary,
        "stage_timings_s": timings,
    }
    harness_path = out_dir / "harness_report.json"
    harness_path.write_text(json.dumps(harness, indent=2, default=str), encoding="utf-8")
    meta_ok = False
    if (
        cfg.refresh_meta_metrics
        and not cfg.dry_run
        and (mm := _lazy("meta_metrics", required=False)) is not None
    ):
        mm.refresh_meta_metrics(strict_gates=False)
        meta_ok = True
    report_path = out_dir / "alchemist_2_report.json"
    s5_contract = Stage5Output(
        song_name=sess.song_name,
        mode=cfg.mode,
        dry_run=cfg.dry_run,
        recipe_path=str(recipe_path),
        report_path=str(report_path),
        harness_report_path=str(harness_path),
        pref_ui_path=pref_ui_path,
        mix_score_v2=round(sc_v2, 3),
        baseline_mix_score_v2=round(b_v2, 3),
        score_lift=round(sc_v2 - b_v2, 3),
        lufs=float(opt_m["lufs"]),
        tp_dbtp=float(opt_m["tp_dbtp"]),
        plr_db=float(opt_m["plr_db"]),
        sub_mono=float(opt_m["sub_mono"]),
        ms_ratio_db=float(opt_m["ms_ratio_db"]),
        kp3_db=float(opt_m["kp3_db"]),
        clips=int(opt_m["clips"]),
        feasible=(not hard_fail),
        hard_failures=list(hard_fail),
        artist_fx_safe=bool(audit["passed"]),
        ysfx_verified=bool(ysfx_info.get("ysfx_verified")),
        stage_timings_s=dict(timings),
        mix_score_v2_detail=dict(ms_v2),
        artist_fx_audit=dict(audit),
        stage5_release_audit=s5_summary,
    )
    s1_items_pub = [
        {
            "orig": int(it["orig"]),
            "tid": (int(it["tid"]) if it.get("tid") is not None else None),
            "name": str(it.get("name", "")),
            "is_bus": bool(it.get("is_bus", False)),
            "stem": it.get("stem"),
        }
        for it in (s1.get("items") or ())
    ]
    topo_s1 = s1.get("topology")
    res = Alchemist2Result(
        song_name=s5_contract.song_name,
        mode=s5_contract.mode,
        dry_run=s5_contract.dry_run,
        recipe_path=s5_contract.recipe_path,
        report_path=s5_contract.report_path,
        pref_ui_path=s5_contract.pref_ui_path,
        mix_score_v2=ms_v2,
        artist_fx_audit=audit,
        stages=[
            "ingest_director",
            "hypernet_warmstart",
            "unified_diff_opt",
            "auto_curves",
            "verify_mixscore_v2",
        ],
        diagnostics={
            "neutralize_audit": dict(s1.get("neutralize_audit") or {}),
            "stage1_items": s1_items_pub,
            **(
                {"track_topology": topo_s1.to_dict()}
                if (topo_s1 is not None and hasattr(topo_s1, "to_dict"))
                else {}
            ),
            "director": s1["director_report"],
            "vst_unlock": s1.get("vst_unlock", {"enabled": False}),
            **({"cab_ir_selection": cab_ir_sel} if cab_ir_sel else {}),
            "critiques": list(s3["diagnostics"].get("critiques") or []),
            "hypernet": {k: v for k, v in s2.items() if not k.startswith("_")},
            "optimizer": s3["diagnostics"],
            "auto_curves": s4["telemetry"],
            "stage3b_polish": dict(polish_info),
            "stage5_contract": s5_contract.to_dict(),
            "ysfx": {
                k: v for k, v in ysfx_info.items() if k not in ("opt_metrics", "base_metrics")
            },
            "opt_metrics": opt_m,
            "baseline_mix_score_v2": base_v2,
            "harness_report_path": str(harness_path),
            "stage5_release_audit": s5_summary,
            "meta_metrics_refreshed": meta_ok,
            "stage_timings_s": timings,
        },
    )
    report_path.write_text(json.dumps(asdict(res), indent=2, default=str), encoding="utf-8")
    if (psa := _lazy("post_run_self_audit", required=False)) is not None:
        res.diagnostics["self_audit_gate"] = psa.run_self_audit(out_dir, write_json=True)
        report_path.write_text(json.dumps(asdict(res), indent=2, default=str), encoding="utf-8")
    return res
