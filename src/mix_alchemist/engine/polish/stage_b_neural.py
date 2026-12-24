"""Stage-B in-RAM neural scoring and full-section winner verification for Stage-3B."""

from __future__ import annotations

import copy
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from reaper_kit.render import renderer as hfm

from mix_alchemist.engine.dsp_utils import ensure_stereo_f32, extract_window_dsp
from mix_alchemist.engine.polish.bus_extract import _LOG
from mix_alchemist.engine.polish.stage_a_dsp import (
    _compute_stage_a_entry,
)


def _score_stage_b_neural_inram(
    finalists: Sequence[dict[str, Any]],
    auds_by_name: Mapping[str, Mapping[str, np.ndarray]],
    secs: Sequence[Any],
    sr: int,
    *,
    ref_profile: Any = None,
    fast_mode: bool = False,
    use_fast_shm: bool | None = None,
    neural_profile: str = "auto",
    socket_path: str | Path | None = None,
    neural_status_out: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Stage-B neural finalist scoring honoring ``neural_profile`` (`auto|full|dsp-only`).

    - ``dsp-only``: skips neural scoring explicitly (``skipped_by_profile``).
    - ``full``: auto-starts the bundled worker and raises ``NeuralWorkerUnavailableError``
      if unavailable or scoring fails (never silently drops Stage-B).
    - ``auto``: uses a running daemon or installed neural extras (loudly failing on crash);
      skips with a single warning and ``unavailable_missing_extras`` when extras are absent.
    """
    from mix_alchemist.audit import neural_client as nc

    sp: str | Path = socket_path if socket_path is not None else nc.DEFAULT_SOCKET
    mode, status = nc.resolve_neural_profile(neural_profile, socket_path=sp)
    if neural_status_out is not None:
        neural_status_out.update(
            {
                "neural_profile": str(neural_profile),
                "neural_status": status,
                "stage_b_neural_inram": False,
            }
        )
    if mode == "skip":
        if status == "unavailable_missing_extras":
            _LOG.warning(
                "Stage-B neural scoring skipped (neural extras not installed); "
                "install 'mix-alchemist[neural]' or pass --profile dsp-only to silence."
            )
        return [dict(f) for f in finalists], False
    if not finalists:
        return [], False
    pairs = [
        (ci, f, s, ensure_stereo_f32(auds_by_name[f["name"]][str(s.id)]))
        for ci, f in enumerate(finalists)
        for s in secs
        if f["name"] in auds_by_name and str(s.id) in auds_by_name[f["name"]]
    ]
    if not pairs:
        return [dict(f) for f in finalists], False
    use_shm_path = bool(fast_mode) if use_fast_shm is None else bool(use_fast_shm)
    ab_by_id: dict[str, Any] = {}
    rv2_by_id: dict[str, Any] = {}
    try:
        if not nc.ensure_daemon_running(sp) and not nc.has_neural_extras():
            raise nc.NeuralWorkerUnavailableError(
                "Could not start bundled neural worker on "
                f"{sp}. Install 'mix-alchemist[neural]' or rerun with --profile dsp-only."
            )
        health = nc.health_check(sp) or {}
        if use_shm_path:
            arr_map = {f"f{ci}_{s.id}": arr for ci, f, s, arr in pairs}
            fb = (
                nc.score_fast_embeddings(
                    arrays_by_id=arr_map,
                    sr=int(sr),
                    include_afx=False,
                    include_dac=False,
                    include_audiobox=True,
                    include_fx_enc=False,
                    normalize_lufs=-14.0,
                    window_s=10.0,
                    use_shm=True,
                    socket_path=sp,
                    auto_start=True,
                ).get("by_id")
                or {}
            )
            ab_by_id = {
                k: (v.get("audiobox") or {"PQ": v.get("audiobox_pq"), "CE": v.get("audiobox_ce")})
                for k, v in fb.items()
            }
            rv2_by_id = {
                k: {
                    "v2_score": round(
                        0.60
                        * max(
                            0.0,
                            min(
                                100.0,
                                50.0
                                + 18.0 * (float(ab.get("PQ", 6.5)) - 6.5)
                                + 10.0 * (float(ab.get("CE", 6.0)) - 6.0),
                            ),
                        ),
                        2,
                    )
                }
                for k, ab in ab_by_id.items()
                if ab.get("PQ") is not None
            }
        else:
            with tempfile.TemporaryDirectory(prefix="scbo_stageb_") as td:
                items: list[dict[str, Any]] = []
                for ci, f, s, arr in pairs:
                    wid = f"f{ci}_{s.id}"
                    wp = Path(td) / f"{wid}.wav"
                    sf.write(str(wp), arr, int(sr), subtype="FLOAT")
                    st_type = "quiet" if getattr(s, "stratum", "") == "quiet" else "climax"
                    items.append(
                        {
                            "id": wid,
                            "path": str(wp),
                            "section_type": st_type,
                            "label": f"{f['name']}_{s.id}",
                        }
                    )
                sc = nc.score_combined(
                    items=items,
                    include_audiobox=True,
                    include_rating_v2=True,
                    include_ml=False,
                    normalize_lufs=-14.0,
                    window_s=10.0,
                    socket_path=sp,
                    auto_start=True,
                )
                ab_by_id = sc.get("audiobox_by_id") or {}
                rv2_by_id = sc.get("rating_v2_by_id") or {}
        scored_ok = bool(ab_by_id or rv2_by_id)
        if neural_status_out is not None:
            neural_status_out.update(
                {
                    "neural_profile": str(neural_profile),
                    "neural_status": (
                        "active_daemon_mock" if health.get("mock") else "active_daemon"
                    )
                    if scored_ok
                    else "empty_response",
                    "stage_b_neural_inram": scored_ok,
                }
            )
    except nc.NeuralWorkerUnavailableError:
        raise
    except (ImportError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
        raise nc.NeuralWorkerUnavailableError(
            f"Stage-B neural scoring failed ({exc}). "
            "Check neural worker health (`mix-alchemist neural status`) or rerun with --profile dsp-only."
        ) from exc

    def _c01(v):
        return max(0.0, min(1.0, float(v)))

    out: list[dict[str, Any]] = []
    for ci, f in enumerate(finalists):
        rec_f, pqs, v2s = dict(f), [], []
        for s in secs:
            wid = f"f{ci}_{s.id}"
            ab = ab_by_id.get(wid) if isinstance(ab_by_id.get(wid), Mapping) else {}
            rv = rv2_by_id.get(wid) if isinstance(rv2_by_id.get(wid), Mapping) else {}
            pq_v = ab.get("PQ", ab.get("audiobox_pq"))
            v2_v = rv.get("v2_score", rv.get("score"))
            if pq_v is not None:
                pqs.append(float(pq_v))
            if v2_v is not None:
                v2s.append(float(v2_v))
        if pqs or v2s:
            pq_m = round(float(np.mean(pqs)), 4) if pqs else float(rec_f.get("pq", 7.0))
            v2_m = round(float(np.mean(v2s)), 2) if v2s else float(rec_f.get("v2", 36.0))
            msv1 = round(
                0.35 * 100.0 * _c01((pq_m - 6.0) / 1.5)
                + 0.25 * float(rec_f["era"])
                + 0.25 * 100.0 * _c01(v2_m / 60.0)
                + 0.15 * float(rec_f.get("dyn_sc", 80.0)),
                2,
            )
            rec_f.update(
                {
                    "pq": pq_m,
                    "v2": v2_m,
                    "msv1": msv1,
                    "sel_score": round(msv1 - float(rec_f.get("pen", 0.0)), 2),
                    "neural_scored": True,
                }
            )
        out.append(rec_f)
    return sorted(out, key=lambda x: x["sel_score"], reverse=True), bool(ab_by_id or rv2_by_id)


def _verify_winner_all_sections(
    win: dict[str, Any],
    anchor_rec: dict[str, Any],
    all_secs: Sequence[Any],
    screened_secs: Sequence[Any],
    auds_pool: dict[str, dict[str, np.ndarray]],
    *,
    g_raw: hfm.Graph,
    g_ref: hfm.Graph,
    cache_map: dict[str, np.ndarray],
    pe_fn: Any,
    sr: int,
    ref_paths: Sequence[Path],
    skw: Mapping[str, Any],
    use_neural: bool,
    use_fast_shm: bool,
    ref_profile: Any = None,
    vol_envelopes: Sequence[Mapping[str, Any]] | None = None,
    max_workers: int = 8,
    neural_profile: str = "auto",
    socket_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify the winning candidate once across all sections (e.g. 13), falling back to anchor on hard safety fail."""
    from mix_alchemist.engine import auto_curves as ac

    t_v = time.perf_counter()
    ve_list = [copy.deepcopy(dict(v)) for v in (vol_envelopes or ())]
    screened_ids = {str(s.id) for s in screened_secs}
    all_ids = [str(s.id) for s in all_secs]
    win_auds = dict(auds_pool.get(win["name"]) or {})
    missing_win = [s for s in all_secs if str(s.id) not in win_auds]
    missing_base = [s for s in all_secs if str(s.id) not in cache_map]
    g_win = ac.apply_compiled_to_graph(
        g_raw,
        {
            "recipe": {"ops": list(win["ops"])},
            "vol_envelopes": ve_list,
            "parmenvs": pe_fn(win["ops"]),
        },
    )
    jobs = [
        {
            "graph": g_win,
            "t0_s": float(s.start_s),
            "dur_s": float(s.dur_s),
            "return_premaster": False,
            "_tag": "win",
            "_sid": str(s.id),
        }
        for s in missing_win
    ] + [
        {
            "graph": g_ref,
            "t0_s": float(s.start_s),
            "dur_s": float(s.dur_s),
            "return_premaster": False,
            "_tag": "base",
            "_sid": str(s.id),
        }
        for s in missing_base
    ]
    if jobs:
        ren_v = hfm.Renderer(preroll_s=3.0, cache_mb=512.0, volatile=())
        try:
            outs_v = ren_v.render_batch(jobs, workers=min(int(max_workers), len(jobs)))
        finally:
            ren_v.close()
        for jb, r in zip(jobs, outs_v, strict=False):
            arr = ensure_stereo_f32(r["mix"])
            if jb["_tag"] == "win":
                win_auds[jb["_sid"]] = arr
            else:
                cache_map[jb["_sid"]] = arr
    auds_pool[win["name"]] = win_auds
    base_all = {sid: cache_map[sid] for sid in all_ids if sid in cache_map}
    orig_ms_all = dict(skw.get("orig_ms_map") or {})
    for s in missing_base:
        sid = str(s.id)
        if sid in base_all and sid not in orig_ms_all:
            orig_ms_all[sid] = float(extract_window_dsp(base_all[sid], sr=sr)["ms_ratio_db"])
    loud_all = sorted(
        [s for s in all_secs if getattr(s, "stratum", "") != "quiet"] or list(all_secs),
        key=lambda s: float(getattr(s, "rms_db", -60.0)) + 0.01 * float(s.start_s),
        reverse=True,
    )
    era_all = {str(s.id) for s in loud_all[:4]}
    int6_all = {str(s.id) for s in loud_all[:4]}
    base_ctxs_all = dict(skw.get("base_ctxs") or {})
    try:
        from mix_alchemist.audit.full_song_integrity_audit import precompute_reference_context

        for sid in int6_all:
            if sid not in base_ctxs_all and sid in base_all:
                base_ctxs_all[sid] = precompute_reference_context(base_all[sid], sr=sr)
    except (ImportError, ValueError, RuntimeError) as exc:
        _LOG.warning("precompute_reference_context failed during winner verify (%s)", exc)
    valid_refs = [Path(p) for p in ref_paths if Path(p).exists()]
    skw_v = {k: v for k, v in skw.items() if k != "max_workers"}
    skw_v.update(
        {
            "era_sids": era_all,
            "int6_sids": int6_all,
            "orig_ms_map": orig_ms_all,
            "base_auds": base_all,
            "base_ctxs": base_ctxs_all,
            "run_int6": True,
        }
    )
    ver_rec = _compute_stage_a_entry(
        0, win["name"], list(win["ops"]), win_auds, all_secs, sr, valid_refs, **skw_v
    )
    ver_neural_ok = False
    if use_neural:
        scored_v, ver_neural_ok = _score_stage_b_neural_inram(
            [ver_rec],
            {win["name"]: win_auds},
            all_secs,
            sr,
            ref_profile=ref_profile,
            fast_mode=use_fast_shm,
            use_fast_shm=use_fast_shm,
            neural_profile=neural_profile,
            socket_path=socket_path,
        )
        if scored_v:
            ver_rec = scored_v[0]
    win_hard_ok = (
        (int(ver_rec["clips"]) == 0)
        and (int(ver_rec["int6_crit"]) == 0)
        and (float(ver_rec["tp"]) <= -1.02)
    )
    fell_back = False
    final_rec = ver_rec
    if (not win_hard_ok) and (win["name"] != anchor_rec["name"]):
        anc_auds = dict(auds_pool.get(anchor_rec["name"]) or {})
        miss_a = [s for s in all_secs if str(s.id) not in anc_auds]
        if miss_a:
            g_anc = ac.apply_compiled_to_graph(
                g_raw,
                {
                    "recipe": {"ops": list(anchor_rec["ops"])},
                    "vol_envelopes": ve_list,
                    "parmenvs": pe_fn(anchor_rec["ops"]),
                },
            )
            ren_a = hfm.Renderer(preroll_s=3.0, cache_mb=512.0, volatile=())
            try:
                outs_a = ren_a.render_batch(
                    [
                        {
                            "graph": g_anc,
                            "t0_s": float(s.start_s),
                            "dur_s": float(s.dur_s),
                            "return_premaster": False,
                        }
                        for s in miss_a
                    ],
                    workers=min(int(max_workers), len(miss_a)),
                )
            finally:
                ren_a.close()
            for s, r in zip(miss_a, outs_a, strict=False):
                anc_auds[str(s.id)] = ensure_stereo_f32(r["mix"])
        anc_ver = _compute_stage_a_entry(
            1,
            anchor_rec["name"],
            list(anchor_rec["ops"]),
            anc_auds,
            all_secs,
            sr,
            valid_refs,
            **skw_v,
        )
        if use_neural:
            sa_v, _ = _score_stage_b_neural_inram(
                [anc_ver],
                {anchor_rec["name"]: anc_auds},
                all_secs,
                sr,
                ref_profile=ref_profile,
                fast_mode=use_fast_shm,
                use_fast_shm=use_fast_shm,
                neural_profile=neural_profile,
                socket_path=socket_path,
            )
            if sa_v:
                anc_ver = sa_v[0]
        if (
            (int(anc_ver["clips"]) == 0)
            and (int(anc_ver["int6_crit"]) == 0)
            and (float(anc_ver["tp"]) <= -1.02)
        ):
            final_rec = anc_ver
            fell_back = True
    return final_rec, {
        "verified": True,
        "n_sections": len(all_secs),
        "screened_sections": len(screened_ids),
        "extra_rendered_sections": len(missing_win),
        "neural_scored": bool(ver_neural_ok),
        "fell_back_to_anchor": fell_back,
        "wall_s": round(time.perf_counter() - t_v, 2),
        "winner": final_rec["name"],
        "lufs": final_rec["lufs"],
        "tp": final_rec["tp"],
        "clips": final_rec["clips"],
        "int6_total": final_rec["int6_total"],
        "int6_crit": final_rec["int6_crit"],
        "int6_audited": bool(final_rec.get("int6_audited", True)),
        "pq": final_rec["pq"],
        "v2": final_rec["v2"],
        "era": final_rec["era"],
        "msv1": final_rec["msv1"],
        "feasible": final_rec["feasible"],
    }
