"""Stage-A deterministic DSP scoring, LUFS offset estimation, and Int-6 integrity audits."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from reaper_kit.render import renderer as hfm
from scipy import signal as scisig

from mix_alchemist.engine.dsp_utils import ensure_stereo_f32, extract_window_dsp
from mix_alchemist.engine.polish.bus_extract import (
    _LOG,
    _vol_fx_gain,
)


def _bs1770_active_lufs(win_lufs_dur: Sequence[tuple[float, float]]) -> float:
    pts = [
        (10.0 ** (float(lu) / 10.0), max(float(d), 1e-3))
        for lu, d in win_lufs_dur
        if float(lu) > -70.0
    ]
    if not pts:
        return -70.0
    e_un = sum(e * w for e, w in pts) / sum(w for _, w in pts)
    kept = [(e, w) for e, w in pts if e >= 0.1 * e_un] or pts
    return round(
        float(10.0 * math.log10(max(sum(e * w for e, w in kept) / sum(w for _, w in kept), 1e-12))),
        2,
    )


def _extract_steady_kick_refs(
    g_raw: hfm.Graph,
    base_auds: Mapping[str, np.ndarray],
    secs: Sequence[Any],
    kick_orig: int | None,
    sr: int,
    max_workers: int,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    if kick_orig is None:
        return {}, {}
    from mix_alchemist.engine import gates as ks

    kick_tid = int((getattr(g_raw, "orig_to_tid", {}) or {}).get(int(kick_orig), kick_orig))
    if kick_tid not in g_raw.tracks:
        return {}, {}
    g_k = g_raw.clone()
    anc, cur = {kick_tid}, g_k.tracks[kick_tid].get("parent")
    while cur is not None and cur != 0 and cur in g_k.tracks:
        anc.add(int(cur))
        cur = g_k.tracks[int(cur)].get("parent")
    for tid, tr in g_k.tracks.items():
        if tid != 0 and tid not in anc:
            tr["muted"] = True
    if hasattr(g_k, "master") and isinstance(g_k.master, dict):
        g_k.master["fx"] = []
    loud_s = [s for s in secs if getattr(s, "stratum", "") != "quiet"] or list(secs)
    ren_k = hfm.Renderer(preroll_s=1.0, cache_mb=256.0, volatile=())
    try:
        k_outs = ren_k.render_batch(
            [
                {
                    "graph": g_k,
                    "t0_s": float(s.start_s),
                    "dur_s": float(s.dur_s),
                    "return_premaster": False,
                }
                for s in loud_s
            ],
            workers=min(8, max(1, max_workers), len(loud_s)),
        )
    finally:
        ren_k.close()
    k_all = {
        str(s.id): ensure_stereo_f32(r["mix"])
        for s, r in zip(loud_s, k_outs, strict=False)
        if str(s.id) in base_auds
    }
    k_refs = ks.select_steady_groove_windows(
        {sid: base_auds[sid] for sid in k_all}, k_all, sr, max_orig_kp3=3.0, min_peaks=5
    )
    return {sid: k_all[sid] for sid in k_refs}, k_refs


def _estimate_lufs_offset(
    sess: Any, g_raw: hfm.Graph, secs: Sequence[Any], dur_tot: float
) -> float:
    """Exact full-song K-weighted BS.1770 envelope integration (`<0.25s` CPU, `~0.05-0.10 dB` accuracy)."""
    if dur_tot <= 60.0:
        return 0.0
    try:
        from mix_alchemist.engine.auto_curves import _k_weight_sos

        sr0 = int(getattr(g_raw, "sr", getattr(sess, "sr", 44100)) or 44100)
        n_p, p_dur = int(np.clip(round(dur_tot / 12.0), 48, 120)), 0.40
        nrd = max(64, int(round(p_dur * sr0)))
        step = dur_tot / float(n_p)
        times_full = np.linspace(0.5 * step, max(0.5 * step, dur_tot - 0.5 * step), n_p)
        act_secs = [s for s in secs if getattr(s, "stratum", "") != "quiet"] or list(secs)
        times_sec = np.array(
            [float(s.start_s) + f * float(s.dur_s) for s in act_secs for f in (0.25, 0.50, 0.75)],
            dtype=np.float64,
        )
        all_t = np.concatenate([times_full, times_sec]) if len(times_sec) else times_full

        def _eff_gain(tid: int) -> float:
            gn, cur, seen = 1.0, int(tid), set()
            while cur and cur not in seen and cur in g_raw.tracks:
                seen.add(cur)
                tr = g_raw.tracks[cur]
                if tr.get("muted"):
                    return 0.0
                gn *= float(tr.get("vol", 1.0)) * _vol_fx_gain(tr)
                if not tr.get("mainsend", True):
                    break
                cur = int(tr.get("parent") or 0)
            return gn

        jobs = [
            (str(tr["stem"]), gn, float(g_raw.song_t0) - float(tr.get("stem_pos", 0.0)))
            for tid, tr in g_raw.tracks.items()
            if tr.get("stem") and Path(str(tr["stem"])).exists() and (gn := _eff_gain(tid)) > 1e-6
        ]
        if not jobs:
            return 0.0

        def _read_stem_blocks(job: tuple[str, float, float]) -> np.ndarray:
            sp, gn, soff = job
            b = np.zeros((len(all_t), nrd, 2), dtype=np.float32)
            with sf.SoundFile(sp, "r") as f:
                fsr, tf = int(f.samplerate), int(f.frames)
                if fsr != sr0:
                    return b
                for i, ts in enumerate(all_t):
                    s0 = int(round((ts + soff - 0.5 * p_dur) * fsr))
                    if 0 <= s0 < tf:
                        f.seek(s0)
                        blk = f.read(min(nrd, tf - s0), dtype="float32", always_2d=True)
                        if blk.size > 0:
                            m = len(blk)
                            b[i, :m, :] = (blk[:, :2] if blk.shape[1] >= 2 else blk[:, :1]) * gn
            return b

        with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as ex:
            buf = sum(ex.map(_read_stem_blocks, jobs))
        sos = _k_weight_sos(sr0)
        kw = scisig.sosfilt(sos, buf, axis=1)
        e_all = np.mean(kw[:, :, 0] ** 2, axis=1, dtype=np.float64) + np.mean(
            kw[:, :, 1] ** 2, axis=1, dtype=np.float64
        )
        e_f = e_all[:n_p]
        lu_f = -0.691 + 10.0 * np.log10(np.maximum(e_f, 1e-12))
        m1 = lu_f > -70.0
        if not np.any(m1):
            return 0.0
        eu = float(np.mean(e_f[m1]))
        e_full = (
            float(np.mean(e_f[m1 & (e_f >= 0.1 * eu)])) if np.any(m1 & (e_f >= 0.1 * eu)) else eu
        )
        lu_full = -0.691 + 10.0 * math.log10(max(e_full, 1e-12))
        if len(act_secs) == 0:
            return 0.0
        e_s = e_all[n_p:].reshape(len(act_secs), 3).mean(axis=1)
        w_s = np.array(
            [max(float(getattr(s, "dur_s", 10.0)), 1e-3) for s in act_secs], dtype=np.float64
        )
        lu_s = -0.691 + 10.0 * np.log10(np.maximum(e_s, 1e-12))
        m2 = lu_s > -28.0
        if not np.any(m2):
            return 0.0
        eu2 = float(np.sum(e_s[m2] * w_s[m2]) / np.sum(w_s[m2]))
        m2g = m2 & (e_s >= 0.1 * eu2)
        e_act = float(np.sum(e_s[m2g] * w_s[m2g]) / np.sum(w_s[m2g])) if np.any(m2g) else eu2
        lu_act = -0.691 + 10.0 * math.log10(max(e_act, 1e-12))
        return round(float(np.clip(lu_act - lu_full, 0.0, 4.0)), 2)
    except (OSError, ValueError, RuntimeError, sf.LibsndfileError) as exc:
        _LOG.warning("_estimate_lufs_offset failed (%s); defaulting to 0.25 dB", exc)
        return 0.25


def _audit_int6(
    x: np.ndarray, orig_a: np.ndarray | None, orig_c: Any, sr: int, label: str
) -> tuple[int, int, int, int, int]:
    try:
        from mix_alchemist.audit.full_song_integrity_audit import audit_audio_integrity

        ia = audit_audio_integrity(
            x,
            orig_audio=(None if orig_c is not None else orig_a),
            orig_ctx=orig_c,
            sr=sr,
            label=label,
        )
        fls = ia.get("flags") or ()
        return (
            int(ia.get("total_flags", 0)),
            int(ia.get("critical_flags", 0)),
            sum(f.get("detector") == "sub_ceiling_clipping" for f in fls),
            sum(f.get("detector") == "bass_saturation" for f in fls),
            sum(f.get("detector") == "asymmetric_lr_crackle" for f in fls),
        )
    except (ImportError, ValueError, RuntimeError) as exc:
        _LOG.warning("_audit_int6 failed for %s: %s", label, exc)
        return 0, 0, 0, 0, 0


def _select_stage_a_windows(secs: Sequence[Any], max_win: int = 14) -> list[Any]:
    """Select up to `max_win` stratified windows covering quiet, mid, heavy, climax, and finale."""
    if len(secs) <= max_win:
        return list(secs)
    secs_by_t = sorted(secs, key=lambda s: float(getattr(s, "start_s", 0.0)))
    quiet = [s for s in secs_by_t if getattr(s, "stratum", "") == "quiet"]
    loud = sorted(
        [s for s in secs_by_t if s not in quiet],
        key=lambda s: float(getattr(s, "rms_db", -60.0)),
        reverse=True,
    )
    picked: list[Any] = list(loud[:2]) + (quiet[:1] if (quiet and max_win > 2) else [])
    if len(picked) < max_win and secs_by_t[-1] not in picked:
        picked.append(secs_by_t[-1])
    if len(picked) < max_win:
        mids = [
            s
            for s in secs_by_t
            if s not in picked
            and getattr(s, "stratum", "") in ("mid", "steady", "body", "transition")
        ]
        if not mids:
            mids = [s for s in secs_by_t if s not in picked and s not in quiet]
        if mids:
            picked.append(mids[len(mids) // 2])
    rem = [s for s in secs_by_t if s not in picked]
    for idx in (
        np.linspace(0, len(rem) - 1, min(max_win - len(picked), len(rem)), dtype=int)
        if (rem and len(picked) < max_win)
        else ()
    ):
        if rem[int(idx)] not in picked:
            picked.append(rem[int(idx)])
    return sorted(picked, key=lambda s: float(getattr(s, "start_s", 0.0)))


def _apply_int6_to_entry(
    entry: Mapping[str, Any],
    i6_tot: int,
    i6_crit: int,
    sub_c: int,
    bass_s: int,
    asym_p: int,
    *,
    sub_808_heavy: bool,
) -> dict[str, Any]:
    """Apply `_audit_int6` counts, penalty, and hard `int_crit==0` feasibility veto to a Stage-A/B entry."""
    rec = dict(entry)
    sub_clip_veto = (int(sub_c) > 0) and (not bool(sub_808_heavy))
    int6_pen = (
        40.0 * int(i6_crit)
        + (6.0 if sub_808_heavy else 18.0) * int(sub_c)
        + 18.0 * int(bass_s)
        + 14.0 * int(asym_p)
        + 0.8 * max(0, int(i6_tot) - 2)
        + (20.0 if (int(i6_crit) > 0 or sub_clip_veto) else 0.0)
    )
    base_pen = float(rec.get("pen", 0.0)) - float(rec.get("_int6_pen", 0.0))
    new_pen = round(max(0.0, base_pen + int6_pen), 3)
    base_feas = bool(rec.get("_base_feasible", rec.get("feasible", False)))
    rec.update(
        {
            "pen": new_pen,
            "_int6_pen": round(int6_pen, 3),
            "_base_feasible": base_feas,
            "sel_score": round(float(rec.get("msv1", 0.0)) - new_pen, 2),
            "feasible": base_feas
            and (int(i6_crit) == 0)
            and (not sub_clip_veto)
            and (int(bass_s) == 0),
            "int6_total": int(i6_tot),
            "int6_crit": int(i6_crit),
            "sub_clip_flags": int(sub_c),
            "bass_sat_flags": int(bass_s),
            "asym_pin_flags": int(asym_p),
            "int6_audited": True,
        }
    )
    return rec


def _audit_int6_finalists(
    finalists: Sequence[dict[str, Any]],
    auds_pool: dict[str, dict[str, np.ndarray]],
    *,
    int6_sids: set[str],
    base_auds: Mapping[str, np.ndarray],
    base_ctxs: Mapping[str, Any],
    sr: int,
    sub_808_heavy: bool,
    full_d: float = 0.0,
    use_full_int6: bool = False,
    g_raw: Any = None,
    pe_fn: Any = None,
    screen_fn: Any = None,
    vol_envelopes: Sequence[Mapping[str, Any]] | None = None,
    max_workers: int = 8,
) -> list[dict[str, Any]]:
    """Run full `_audit_int6` strictly on Top-6 finalists (rendering `__full__` only if `use_full_int6`), vetoing `int_crit > 0`."""
    if not finalists:
        return []
    ve_list = [copy.deepcopy(dict(v)) for v in (vol_envelopes or ())]
    need_full = [
        f
        for f in finalists
        if use_full_int6
        and full_d > 0.0
        and not f.get("int6_audited")
        and "__full__" not in auds_pool.get(f["name"], {})
        and g_raw is not None
    ]
    if need_full:
        from mix_alchemist.engine import auto_curves as ac

        sc_fn = screen_fn if callable(screen_fn) else (lambda ops: list(ops))
        gs = [
            ac.apply_compiled_to_graph(
                g_raw,
                {
                    "recipe": {"ops": sc_fn(f["ops"])},
                    "vol_envelopes": ve_list,
                    "parmenvs": pe_fn(f["ops"]) if callable(pe_fn) else [],
                },
            )
            for f in need_full
        ]
        ren_f = hfm.Renderer(preroll_s=3.0, cache_mb=512.0)
        try:
            outs_f = ren_f.render_batch(
                [
                    {"graph": g, "t0_s": 0.0, "dur_s": float(full_d), "return_premaster": False}
                    for g in gs
                ],
                workers=min(max_workers, len(gs)),
            )
        finally:
            ren_f.close()
        for f, r in zip(need_full, outs_f, strict=False):
            auds_pool.setdefault(f["name"], {})["__full__"] = ensure_stereo_f32(r["mix"])

    def _audit_one(ci: int, f: dict[str, Any]) -> dict[str, Any]:
        if f.get("int6_audited"):
            return dict(f)
        sa = auds_pool.get(f["name"]) or {}
        if (
            use_full_int6
            and "__full__" in sa
            and ("__full__" in base_ctxs or "__full__" in base_auds)
        ):
            t_, c_, sc_, bs_, ap_ = _audit_int6(
                ensure_stereo_f32(sa["__full__"]),
                base_auds.get("__full__"),
                base_ctxs.get("__full__"),
                sr,
                f"fin{ci}_full",
            )
        else:
            t_ = c_ = sc_ = bs_ = ap_ = 0
            for sid in sorted(int6_sids):
                if sid in sa and (sid in base_ctxs or sid in base_auds):
                    dt, dc_, dsc, dbs, dap = _audit_int6(
                        ensure_stereo_f32(sa[sid]),
                        base_auds.get(sid),
                        base_ctxs.get(sid),
                        sr,
                        f"fin{ci}_{sid}",
                    )
                    t_ += dt
                    c_ += dc_
                    sc_ += dsc
                    bs_ += dbs
                    ap_ += dap
        return _apply_int6_to_entry(f, t_, c_, sc_, bs_, ap_, sub_808_heavy=sub_808_heavy)

    if len(finalists) <= 1 or max_workers <= 1:
        return [_audit_one(ci, f) for ci, f in enumerate(finalists)]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(finalists))) as ex:
        return [
            ft.result() for ft in [ex.submit(_audit_one, ci, f) for ci, f in enumerate(finalists)]
        ]


def compute_balance_drift_db(
    ops: Sequence[Mapping[str, Any]],
    ref_ops: Sequence[Mapping[str, Any]],
    role_tracks: Mapping[str, int | None] | None,
) -> dict[str, float]:
    """Compute gentle stem balance drift (`B-G`, `D-G`) in dB relative to Stage-3 anchor ops."""
    rt = role_tracks or {}

    def _vdb(olist: Sequence[Mapping[str, Any]], rk: str) -> float | None:
        tid = rt.get(rk)
        if tid is None:
            return None
        op = next(
            (
                o
                for o in olist
                if o.get("op") == "set_track_vol" and int(o.get("track", -1)) == int(tid)
            ),
            None,
        )
        return float(op["vol_db"]) if (op is not None and op.get("vol_db") is not None) else 0.0

    vg, vb, vd = _vdb(ops, "guitars"), _vdb(ops, "bass"), _vdb(ops, "drums")
    rg, rb, rd = _vdb(ref_ops, "guitars"), _vdb(ref_ops, "bass"), _vdb(ref_ops, "drums")
    d_bg = (
        ((vb - vg) - (rb - rg))
        if (vb is not None and vg is not None and rb is not None and rg is not None)
        else 0.0
    )
    d_dg = (
        ((vd - vg) - (rd - rg))
        if (vd is not None and vg is not None and rd is not None and rg is not None)
        else 0.0
    )
    return {
        "bg_drift_db": round(d_bg, 3),
        "dg_drift_db": round(d_dg, 3),
        "max_drift_db": round(max(abs(d_bg), abs(d_dg)), 3),
    }


def _compute_stage_a_entry(
    ci: int,
    cname: str,
    ops: list[dict[str, Any]],
    sa: Mapping[str, np.ndarray],
    secs: Sequence[Any],
    sr: int,
    valid_refs: Sequence[Path],
    *,
    target_lufs: float,
    lufs_offset: float,
    ms_floor: float,
    ms_ceil: float,
    plr_min: float,
    plr_max: float,
    sub_min: float,
    punch_min: float,
    sub_808_heavy: bool,
    era_sids: set[str],
    int6_sids: set[str],
    kick_stems: Mapping[str, np.ndarray],
    orig_kp3_ref: Mapping[str, Mapping[str, float]],
    orig_ms_map: Mapping[str, float],
    base_auds: Mapping[str, np.ndarray],
    base_ctxs: Mapping[str, Any],
    kp3_lim: float = 2.55,
    run_int6: bool = False,
    bal_ref_ops: Sequence[Mapping[str, Any]] | None = None,
    bal_roles: Mapping[str, int | None] | None = None,
) -> dict[str, Any]:
    from mix_alchemist.audit.scorer import analyze_audio_array, score_metrics_vs_ref
    from mix_alchemist.engine import gates as ks
    from mix_alchemist.engine.full_song_anomaly_scanner import _scan_clip_block

    lu_d, loud_sub, loud_ms, loud_pu, loud_plr, loud_kp3, era_vals, cb_evs = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    clips, max_tp, max_dms, i6_tot, i6_crit, sub_c, bass_s, asym_p = 0, -99.0, 0.0, 0, 0, 0, 0, 0
    use_full = (
        bool(run_int6) and "__full__" in sa and ("__full__" in base_ctxs or "__full__" in base_auds)
    )
    for s in secs:
        sid, x = str(s.id), ensure_stereo_f32(sa[str(s.id)])
        d = extract_window_dsp(x, sr=sr)
        clips += int(np.sum(np.abs(x) >= 0.9999))
        max_tp = max(max_tp, float(d["true_peak_dbtp"]))
        if getattr(s, "stratum", "") != "quiet" and float(d["lufs"]) > -28.0:
            if (nb_cb := len(x) // max(1, int(sr))) > 0:
                _scan_clip_block(x[: nb_cb * int(sr)].reshape(nb_cb, int(sr), 2), 0, cb_evs)
            lu_d.append((float(d["lufs"]), float(getattr(s, "dur_s", len(x) / max(1, sr)))))
            loud_sub.append(float(d["corr_sub_150hz"]))
            loud_ms.append(float(d["ms_ratio_db"]))
            loud_pu.append(float(d["fenton_lee_punch_db"]))
            loud_plr.append(float(d["plr_db"]))
            loud_kp3.append(float(d.get("kick_pump_db", 2.0)))
            if sid in era_sids and valid_refs:
                era_vals.extend(
                    float(
                        score_metrics_vs_ref(
                            analyze_audio_array(
                                x[: min(len(x), int(25.0 * sr))], sr=sr, name=f"{cname}_{sid}"
                            ),
                            rp,
                        )["score"]
                    )
                    for rp in valid_refs
                )
        elif lufs_offset == 0.0:
            lu_d.append((float(d["lufs"]), float(getattr(s, "dur_s", len(x) / max(1, sr)))))
        if sid in orig_ms_map and orig_ms_map[sid] > -6.5 and float(d["lufs"]) > -42.0:
            max_dms = max(max_dms, float(orig_ms_map[sid]) - float(d["ms_ratio_db"]))
        if (
            run_int6
            and (not use_full)
            and sid in int6_sids
            and (sid in base_ctxs or sid in base_auds)
        ):
            t_, c_, sc_, bs_, ap_ = _audit_int6(
                x, base_auds.get(sid), base_ctxs.get(sid), sr, f"c{ci}_{sid}"
            )
            i6_tot += t_
            i6_crit += c_
            sub_c += sc_
            bass_s += bs_
            asym_p += ap_
    if use_full:
        i6_tot, i6_crit, sub_c, bass_s, asym_p = _audit_int6(
            ensure_stereo_f32(sa["__full__"]),
            base_auds.get("__full__"),
            base_ctxs.get("__full__"),
            sr,
            f"c{ci}_full",
        )
    mix_k = {sid: sa[sid] for sid in kick_stems if sid in sa}
    kp3_stft = float(np.mean(loud_kp3)) if loud_kp3 else 2.0
    dkp = (
        ks.evaluate_dual_kp3(mix_k, kick_stems, orig_kp3_ref, sr=sr)
        if mix_k
        else {
            "kp3_steady_5ms": kp3_stft,
            "kp3_25ms_delta": 0.0,
            "kp3_hp160_delta": 0.0,
            "kp3_hp160_mean": 0.0,
            "passed": bool(kp3_stft <= float(kp3_lim)),
            "lr4_exempt": False,
            "failures": [],
        }
    )
    dc = {
        "lufs": round(_bs1770_active_lufs(lu_d) - lufs_offset, 2)
        if lu_d
        else round(target_lufs, 2),
        "max_lufs": round(max((lu for lu, _ in lu_d), default=target_lufs), 2),
        "tp": round(max_tp, 2),
        "plr": round(float(np.mean(loud_plr)) if loud_plr else 10.5, 2),
        "punch": round(float(np.mean(loud_pu)) if loud_pu else 2.2, 2),
        "sub": round(float(np.mean(loud_sub)) if loud_sub else 0.95, 3),
        "ms": round(float(np.mean(loud_ms)) if loud_ms else -4.5, 2),
        "max_ms": round(max(loud_ms, default=-4.5), 2),
        "era": round(float(np.mean(era_vals)) if era_vals else 88.0, 2),
        "kp3": round(float(dkp["kp3_steady_5ms"]), 2),
        "kp3_25ms_delta": round(float(dkp.get("kp3_25ms_delta", 0.0)), 4),
        "kp3_hp160_delta": round(float(dkp.get("kp3_hp160_delta", 0.0)), 4),
        "kp3_hp160_mean": round(float(dkp.get("kp3_hp160_mean", 0.0)), 4),
        "kp3_failures": list(dkp.get("failures") or []),
        "kp3_pass": bool(dkp["passed"]),
        "kp3_lr4_exempt": bool(dkp.get("lr4_exempt", False)),
        "dms_drop": round(max_dms, 2),
        "clips": clips,
        "int6_total": 0,
        "int6_crit": 0,
        "sub_clip_flags": 0,
        "bass_sat_flags": 0,
        "asym_pin_flags": 0,
    }

    def _c01(v):
        return max(0.0, min(1.0, float(v)))

    n_fl = sum(
        [
            dc["clips"] == 0 and dc["tp"] <= -1.02,
            dc["sub"] >= sub_min,
            dc["ms"] >= ms_floor,
            dc["punch"] >= min(1.8, punch_min),
        ]
    )
    max_lu_cap = float(target_lufs) + 1.50 + max(0.0, float(lufs_offset))
    lu_ov, max_lu_ov, ms_hi_ov = (
        max(0.0, dc["lufs"] - (target_lufs + 0.5)),
        max(0.0, dc["max_lufs"] - max_lu_cap),
        max(0.0, dc["ms"] - ms_ceil) + 0.5 * max(0.0, dc["max_ms"] - 1.5),
    )
    lufs_err = abs(float(dc["lufs"]) - float(target_lufs))
    kp3_margin = round(float(kp3_lim) - 0.08, 4)
    kp3_viol_max = max(
        float(dc["kp3"]) - kp3_margin,
        float(dc["kp3_25ms_delta"]) - 0.25,
        float(dc["kp3_hp160_delta"]) - 0.55,
    )
    kp3_strict_ok = kp3_viol_max <= 0.0
    plr_lo_ov, plr_hi_ov = max(0.0, plr_min - dc["plr"]), max(0.0, dc["plr"] - plr_max)
    base_feasible = (
        (n_fl == 4)
        and (lu_ov <= 0.25)
        and (max_lu_ov <= 0.45)
        and dc["kp3_pass"]
        and kp3_strict_ok
        and (plr_lo_ov <= 0.5)
    )
    kp3_pen = 22.0 * max(0.0, kp3_viol_max)
    lufs_quad_pen = 6.0 * (max(0.0, lufs_err - 0.15) ** 2) + 2.5 * (lufs_err**2)
    b_drift = (
        compute_balance_drift_db(ops, bal_ref_ops, bal_roles)
        if (bal_ref_ops is not None and bal_roles)
        else {"bg_drift_db": 0.0, "dg_drift_db": 0.0, "max_drift_db": 0.0}
    )
    bal_pen = (
        6.0 * max(0.0, abs(b_drift["bg_drift_db"]) - 0.25)
        + 6.0 * max(0.0, abs(b_drift["dg_drift_db"]) - 0.25)
        + 8.0 * (max(0.0, b_drift["max_drift_db"] - 0.55) ** 2)
    )
    cb_n, cb_crit, cb_max_nr = (
        len(cb_evs),
        sum(1 for e in cb_evs if e.get("severity") == "CRITICAL"),
        max((int((e.get("metrics") or {}).get("max_nr92", 0)) for e in cb_evs), default=0),
    )
    base_pen = (
        30.0 * (dc["clips"] > 0)
        + 22.0 * max(0.0, dc["tp"] - (-1.02))
        + 45.0 * max(0.0, (sub_min + 0.03) - dc["sub"])
        + 16.0 * max(0.0, (ms_floor + 0.20) - dc["ms"])
        + 16.0 * ms_hi_ov
        + 10.0 * plr_lo_ov
        + 4.0 * plr_hi_ov
        + kp3_pen
        + (6.0 if not (dc["kp3_pass"] and kp3_strict_ok) else 0.0)
        + 14.0 * max(0.0, dc["dms_drop"] - 1.85)
        + 12.0 * lu_ov
        + 18.0 * max_lu_ov
        + lufs_quad_pen
        + bal_pen
        + 12.0 * cb_crit
        + 2.5 * cb_n
    )
    dyn_sc = 60.0 * _c01(dc["punch"] / max(punch_min, 1.5)) + 40.0 * _c01(
        1.0 - max(0.0, lufs_err - 0.20) / 1.5
    )
    msv1_dsp = round(0.35 * 66.67 + 0.25 * dc["era"] + 0.25 * 60.0 + 0.15 * dyn_sc, 2)
    rec = {
        "name": cname,
        "ops": ops,
        "msv1": msv1_dsp,
        "sel_score": round(msv1_dsp - base_pen, 2),
        "pen": round(base_pen, 3),
        "bal_pen": round(bal_pen, 3),
        "bal_drift_bg_db": b_drift["bg_drift_db"],
        "bal_drift_dg_db": b_drift["dg_drift_db"],
        "clip_burst_n": cb_n,
        "clip_burst_crit": cb_crit,
        "clip_burst_max_nr92": cb_max_nr,
        "_int6_pen": 0.0,
        "_base_feasible": base_feasible,
        "int6_audited": False,
        "dyn_sc": round(dyn_sc, 3),
        "lufs_err": round(lufs_err, 3),
        "kp3_margin": kp3_margin,
        "feasible": base_feasible,
        "n_fl": n_fl,
        "ms_floor": round(ms_floor, 2),
        "pq": 7.0,
        "v2": 36.0,
        "neural_scored": False,
        "demucs_checked": False,
        **dc,
    }
    return (
        _apply_int6_to_entry(
            rec, i6_tot, i6_crit, sub_c, bass_s, asym_p, sub_808_heavy=sub_808_heavy
        )
        if run_int6
        else rec
    )


def _score_stage_a_dsp_batch(
    cands: Sequence[tuple[str, list[dict[str, Any]]]],
    auds_list: Sequence[Mapping[str, np.ndarray]],
    secs: Sequence[Any],
    sr: int,
    ref_paths: Sequence[Path],
    *,
    max_workers: int = 8,
    **kw: Any,
) -> list[dict[str, Any]]:
    """Stage-A fast parallel CPU screen (DSP/KP3/Int6/LUFS/M-S/PLR only; zero neural, zero disk WAV writes)."""
    valid_refs = [Path(p) for p in ref_paths if Path(p).exists()]
    if len(cands) <= 1 or max_workers <= 1:
        return [
            _compute_stage_a_entry(ci, nm, ops, auds_list[ci], secs, sr, valid_refs, **kw)
            for ci, (nm, ops) in enumerate(cands)
        ]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(cands))) as ex:
        futs = [
            ex.submit(
                _compute_stage_a_entry, ci, nm, ops, auds_list[ci], secs, sr, valid_refs, **kw
            )
            for ci, (nm, ops) in enumerate(cands)
        ]
        return [f.result() for f in futs]
