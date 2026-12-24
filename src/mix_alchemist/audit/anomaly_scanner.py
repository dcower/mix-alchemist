"""Full-song streaming waveform anomaly scanner (zero PyTorch, zero upward imports).

Detects five time-localized pathologies missed by section-averaged scorers:
  1. narrowband_phase_dip (150-420 Hz, requires ref)
  2. stereo_side_collapse (1.0 s M/S ratio drop, requires ref)
  3. lr_whip_and_phase_flip (L/R correlation flip & balance whip, requires ref)
  4. sub_aligned_ducking (30-180 Hz sub-triggered dip, requires ref)
  5. sub_ceiling_clipping_burst (standalone or with ref, -4.5..-0.80 dBFS)

Streams 30 s float32 chunks with persistent SOS state (<20 MB peak RAM).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import ndimage, signal

SCHEMA_VERSION = "full_song_anomalies_v1"
DETECTOR_KINDS = (
    "narrowband_phase_dip",
    "stereo_side_collapse",
    "lr_whip_and_phase_flip",
    "sub_aligned_ducking",
    "sub_ceiling_clipping_burst",
)
_EPS = 1e-12


def _fmt_mmss(t_s: float) -> str:
    t = max(0.0, float(t_s))
    m = int(t // 60)
    return f"{m:02d}:{t - 60 * m:05.2f}"


def _to_stereo_f32(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 1:
        return np.stack([x, x], axis=1)
    if x.ndim != 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {x.shape}")
    if x.shape[0] in (1, 2) and x.shape[1] > 4:
        x = x.T
    return np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x[:, :2]


def _sustained_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    out = np.zeros_like(mask, dtype=bool)
    if mask.size == 0:
        return out
    d = np.diff(np.concatenate(([False], mask, [False])).astype(np.int8))
    for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=False):
        if e - s >= min_len:
            out[s:e] = True
    return out


def _merge_spans(mask: np.ndarray, max_gap: int) -> list[tuple[int, int]]:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    spans, s, p = [], int(idx[0]), int(idx[0])
    for iv in (int(v) for v in idx[1:]):
        if iv - p <= max_gap:
            p = iv
        else:
            spans.append((s, p))
            s = p = iv
    spans.append((s, p))
    return spans


def _read_slice(src: sf.SoundFile | np.ndarray, pos: int, n: int) -> np.ndarray:
    if isinstance(src, sf.SoundFile):
        src.seek(pos)
        return _to_stereo_f32(src.read(n, dtype="float32", always_2d=True))
    return src[pos : pos + n]


def _estimate_lag_samples(
    mix_src: sf.SoundFile | np.ndarray,
    ref_src: sf.SoundFile | np.ndarray,
    sr: int,
    max_lag: int = 32,
) -> int:
    n = min(len(mix_src), len(ref_src))
    probe = min(n, int(round(5.0 * sr)))
    if probe <= max_lag * 4:
        return 0
    max_start = max(0, n - probe)
    fracs = (0.15, 0.30, 0.50, 0.70, 0.05) if max_start > 0 else (0.0,)
    best_pos, best_e = 0, -1.0
    for frac in fracs:
        pos = int(round(frac * max_start))
        seg = _read_slice(ref_src, pos, probe)
        e = float(np.einsum("ij,ij->", seg, seg))
        if e > best_e:
            best_e, best_pos = e, pos
    xm, xr = _read_slice(mix_src, best_pos, probe), _read_slice(ref_src, best_pos, probe)
    m, r = (xm[:, 0] + xm[:, 1]).astype(np.float64), (xr[:, 0] + xr[:, 1]).astype(np.float64)
    m -= m.mean()
    r -= r.mean()
    if np.dot(r, r) < _EPS or np.dot(m, m) < _EPS:
        return 0
    length, best_lag, best_c = len(m), 0, -1.0
    for lag in range(-max_lag, max_lag + 1):
        c = float(
            np.dot(m[lag:], r[: length - lag]) if lag >= 0 else np.dot(m[: length + lag], r[-lag:])
        )
        if c > best_c:
            best_c, best_lag = c, lag
    return best_lag


def _make_bp_sos(sr: int, f_lo: float, f_hi: float) -> np.ndarray:
    hi = min(f_hi, 0.5 * sr * 0.95)
    return signal.butter(
        4, [max(10.0, min(f_lo, hi * 0.5)), hi], btype="bandpass", fs=sr, output="sos"
    )


def _scan_clip_block(s_blk: np.ndarray, sec_idx: int, out: list[dict[str, Any]]) -> None:
    abs_b = np.abs(s_blk)
    pk_l, pk_r = np.max(abs_b[:, :, 0], axis=1), np.max(abs_b[:, :, 1], axis=1)
    pk_db = 20.0 * np.log10(np.maximum(pk_l, pk_r) + _EPS)
    for bi in np.flatnonzero((pk_db >= -4.5) & (pk_db <= -0.80)):
        nl = int(np.count_nonzero(abs_b[bi, :, 0] >= max(0.50, 0.92 * float(pk_l[bi]))))
        nr = int(np.count_nonzero(abs_b[bi, :, 1] >= max(0.50, 0.92 * float(pk_r[bi]))))
        mx_n, mn_n = max(nl, nr), min(nl, nr)
        ratio = mx_n / max(mn_n, 1)
        if mx_n >= 220 or (mx_n >= 90 and ratio >= 2.5):
            t0 = float(sec_idx + bi)
            crit = mx_n >= 250 or (mx_n >= 150 and ratio >= 3.5)
            out.append(
                {
                    "kind": "sub_ceiling_clipping_burst",
                    "severity": "CRITICAL" if crit else "WARN",
                    "t_start_s": round(t0, 2),
                    "t_end_s": round(t0 + 1.0, 2),
                    "mmss": _fmt_mmss(t0),
                    "metrics": {
                        "pk_db": round(float(pk_db[bi]), 3),
                        "nr92_l": nl,
                        "nr92_r": nr,
                        "max_nr92": mx_n,
                        "asym_ratio": round(float(ratio), 2),
                    },
                }
            )


def _hop_stats(xh: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    left, right = xh[:, :, 0], xh[:, :, 1]
    inv = 1.0 / left.shape[1]
    el = (np.einsum("ij,ij->i", left, left) * inv).astype(np.float64)
    er = (np.einsum("ij,ij->i", right, right) * inv).astype(np.float64)
    dlr = (np.einsum("ij,ij->i", left, right) * inv).astype(np.float64)
    return el, er, dlr, dlr / (np.sqrt(el * er) + _EPS)


def _ev(kind: str, crit: bool, t0: float, t1: float, metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": kind,
        "severity": "CRITICAL" if crit else "WARN",
        "t_start_s": t0,
        "t_end_s": t1,
        "mmss": _fmt_mmss(t0),
        "metrics": metrics,
    }


def _read_stream(
    mix_src: sf.SoundFile | np.ndarray,
    ref_src: sf.SoundFile | np.ndarray | None,
    sr: int,
    lag: int,
    chunk_s: float = 30.0,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], float]:
    hop = max(1, int(round(0.1 * sr)))
    chunk_n = max(10, (int(round(chunk_s / 0.1)) // 10) * 10) * hop
    has_ref = ref_src is not None
    m_off, r_off = max(0, lag), max(0, -lag)
    total_n = max(0, len(mix_src) - m_off)
    if has_ref and ref_src is not None:
        total_n = min(total_n, max(0, len(ref_src) - r_off))
    if isinstance(mix_src, sf.SoundFile):
        mix_src.seek(m_off)
    if isinstance(ref_src, sf.SoundFile):
        ref_src.seek(r_off)
    sos_lo = _make_bp_sos(sr, 150.0, 420.0) if has_ref else None
    sos_sub = _make_bp_sos(sr, 30.0, 180.0) if has_ref else None
    zi_lm = np.zeros((sos_lo.shape[0], 2)) if sos_lo is not None else None
    zi_lr = np.zeros((sos_lo.shape[0], 2)) if sos_lo is not None else None
    zi_sm = np.zeros((sos_sub.shape[0], 2)) if sos_sub is not None else None
    acc: dict[str, list[np.ndarray]] = {
        k: []
        for k in ("em_l", "em_r", "em_dot", "cm", "er_l", "er_r", "er_dot", "cr", "lo_c", "sub_m")
    }
    clip_events: list[dict[str, Any]] = []
    sec_buf = np.empty((0, 2), dtype=np.float32)
    sec_idx = pos = 0
    while pos < total_n:
        take = min(chunk_n, total_n - pos)
        xm = (
            _to_stereo_f32(mix_src.read(take, dtype="float32", always_2d=True))
            if isinstance(mix_src, sf.SoundFile)
            else mix_src[m_off + pos : m_off + pos + take]
        )
        if xm.shape[0] == 0:
            break
        cm_blk = np.concatenate((sec_buf, xm), axis=0) if sec_buf.shape[0] else xm
        n_sec = cm_blk.shape[0] // sr
        if n_sec > 0:
            _scan_clip_block(cm_blk[: n_sec * sr].reshape(n_sec, sr, 2), sec_idx, clip_events)
            sec_idx += n_sec
        sec_buf = cm_blk[n_sec * sr :].copy()
        if has_ref and ref_src is not None:
            xr = (
                _to_stereo_f32(ref_src.read(xm.shape[0], dtype="float32", always_2d=True))
                if isinstance(ref_src, sf.SoundFile)
                else ref_src[r_off + pos : r_off + pos + xm.shape[0]]
            )
            nh = min(xm.shape[0], xr.shape[0]) // hop
            if nh > 0:
                u = nh * hop
                eml, emr, emd, cm = _hop_stats(xm[:u].reshape(nh, hop, 2))
                erl, err, erd, cr = _hop_stats(xr[:u].reshape(nh, hop, 2))
                for k, v in (
                    ("em_l", eml),
                    ("em_r", emr),
                    ("em_dot", emd),
                    ("cm", cm),
                    ("er_l", erl),
                    ("er_r", err),
                    ("er_dot", erd),
                    ("cr", cr),
                ):
                    acc[k].append(v)
                mm, rm = xm[:u, 0] + xm[:u, 1], xr[:u, 0] + xr[:u, 1]
                lo_m, zi_lm = signal.sosfilt(sos_lo, mm, zi=zi_lm)
                lo_r, zi_lr = signal.sosfilt(sos_lo, rm, zi=zi_lr)
                sub_m, zi_sm = signal.sosfilt(sos_sub, mm, zi=zi_sm)
                lmh, lrh, sh = lo_m.reshape(nh, hop), lo_r.reshape(nh, hop), sub_m.reshape(nh, hop)
                den = np.sqrt(np.einsum("ij,ij->i", lmh, lmh) * np.einsum("ij,ij->i", lrh, lrh))
                acc["lo_c"].append(np.einsum("ij,ij->i", lmh, lrh) / (den + _EPS))
                acc["sub_m"].append(np.einsum("ij,ij->i", sh, sh) / hop)
        pos += xm.shape[0]
    return (
        {k: (np.concatenate(v) if v else np.empty(0, dtype=np.float64)) for k, v in acc.items()},
        clip_events,
        float(total_n) / float(sr),
    )


def _detect_ref_anomalies(f: dict[str, np.ndarray]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    timeline: list[dict[str, Any]] = []
    nh = f["em_l"].size
    stats = {"side_collapsed_total_s": 0.0, "worst_phase_dip_db": 0.0, "worst_dsm_1s_db": 0.0}
    if nh == 0:
        return timeline, stats
    em_tot, er_tot = 0.5 * (f["em_l"] + f["em_r"]), 0.5 * (f["er_l"] + f["er_r"])
    rms_r = 10.0 * np.log10(er_tot + _EPS)
    gain_db = 10.0 * np.log10(em_tot + _EPS) - rms_r
    rel_dip = gain_db - ndimage.median_filter(gain_db, size=51, mode="nearest")
    sub_db = 10.0 * np.log10(f["sub_m"] + _EPS)
    sub_spike = sub_db - ndimage.median_filter(sub_db, size=31, mode="nearest")
    d_lr = 10.0 * np.log10((f["em_l"] + _EPS) / (f["em_r"] + _EPS)) - 10.0 * np.log10(
        (f["er_l"] + _EPS) / (f["er_r"] + _EPS)
    )
    diff_dlr = np.zeros_like(d_lr)
    if nh > 1:
        diff_dlr[1:] = np.abs(np.diff(d_lr))
    lo_c = f["lo_c"]

    pd_mask = (rms_r > -38.0) & (((rel_dip < -3.0) & (lo_c < -0.20)) | (rel_dip < -5.5))
    if np.any(pd_mask):
        stats["worst_phase_dip_db"] = round(float(np.min(rel_dip[pd_mask])), 3)
    for s, e in _merge_spans(pd_mask, 5):
        idx = np.flatnonzero(pd_mask[s : e + 1]) + s
        min_dip, min_c = float(np.min(rel_dip[idx])), float(np.min(lo_c[idx]))
        crit = min_dip <= -5.5 or bool(np.any((rel_dip[idx] <= -4.0) & (lo_c[idx] <= -0.50)))
        timeline.append(
            _ev(
                "narrowband_phase_dip",
                crit,
                round(s * 0.1, 2),
                round((e + 1) * 0.1, 2),
                {
                    "min_rel_dip_db": round(min_dip, 3),
                    "min_lo_corr": round(min_c, 3),
                    "frames": int(idx.size),
                },
            )
        )

    ns = nh // 10
    if ns > 0:
        n10 = ns * 10
        r_rms_1s = 10.0 * np.log10(np.mean(er_tot[:n10].reshape(ns, 10), axis=1) + _EPS)
        emt, emd = (
            np.sum(em_tot[:n10].reshape(ns, 10), axis=1),
            np.sum(f["em_dot"][:n10].reshape(ns, 10), axis=1),
        )
        ert, erd = (
            np.sum(er_tot[:n10].reshape(ns, 10), axis=1),
            np.sum(f["er_dot"][:n10].reshape(ns, 10), axis=1),
        )
        sm_m = 10.0 * np.log10(
            (np.maximum(0.0, 0.5 * (emt - emd)) + _EPS)
            / (np.maximum(0.0, 0.5 * (emt + emd)) + _EPS)
        )
        sm_r = 10.0 * np.log10(
            (np.maximum(0.0, 0.5 * (ert - erd)) + _EPS)
            / (np.maximum(0.0, 0.5 * (ert + erd)) + _EPS)
        )
        d_sm = sm_m - sm_r
        sc_mask = (r_rms_1s > -45.0) & (sm_r > -18.0) & (d_sm < -2.5)
        total_sc = float(np.count_nonzero(sc_mask))
        stats["side_collapsed_total_s"] = total_sc
        if np.any(sc_mask):
            stats["worst_dsm_1s_db"] = round(float(np.min(d_sm[sc_mask])), 3)
        for s, e in _merge_spans(sc_mask, 1):
            min_dsm = float(np.min(d_sm[s : e + 1]))
            timeline.append(
                _ev(
                    "stereo_side_collapse",
                    min_dsm <= -6.0 or total_sc > 15.0,
                    float(s),
                    float(e + 1),
                    {"dur_s": float(e - s + 1), "min_dsm_db": round(min_dsm, 3)},
                )
            )

    flip_mask = (rms_r > -38.0) & (f["cm"] < -0.20) & (f["cr"] > 0.10)
    lr_mask = flip_mask | (
        (rms_r > -38.0) & ((diff_dlr > 4.0) | _sustained_runs(np.abs(d_lr) > 3.5, 3))
    )
    for s, e in _merge_spans(lr_mask, 5):
        idx = np.flatnonzero(lr_mask[s : e + 1]) + s
        max_abs_dlr = float(np.max(np.abs(d_lr[idx])))
        crit = bool(np.any((f["cm"][idx] <= -0.40) & (f["cr"][idx] > 0.10))) or max_abs_dlr >= 5.0
        timeline.append(
            _ev(
                "lr_whip_and_phase_flip",
                crit,
                round(s * 0.1, 2),
                round((e + 1) * 0.1, 2),
                {
                    "min_corr_mix": round(float(np.min(f["cm"][idx])), 3),
                    "max_abs_dlr_db": round(max_abs_dlr, 3),
                    "phase_flip_frames": int(np.count_nonzero(flip_mask[idx])),
                    "frames": int(idx.size),
                },
            )
        )

    sd_mask = (
        (rms_r > -36.0) & (rel_dip < -2.2) & ((sub_spike > 3.0) | (np.abs(d_lr) > 2.5)) & (~pd_mask)
    )
    for s, e in _merge_spans(sd_mask, 5):
        idx = np.flatnonzero(sd_mask[s : e + 1]) + s
        crit = bool(np.any((rel_dip[idx] <= -3.5) & (sub_spike[idx] >= 4.0)))
        timeline.append(
            _ev(
                "sub_aligned_ducking",
                crit,
                round(s * 0.1, 2),
                round((e + 1) * 0.1, 2),
                {
                    "min_rel_dip_db": round(float(np.min(rel_dip[idx])), 3),
                    "max_sub_spike_db": round(float(np.max(sub_spike[idx])), 3),
                    "frames": int(idx.size),
                },
            )
        )
    return timeline, stats


def _build_report(
    timeline: list[dict[str, Any]],
    ref_stats: dict[str, Any],
    *,
    wav_path: str | None,
    ref_path: str | None,
    sr: int,
    duration_s: float,
    elapsed_s: float,
    lag_samples: int,
    out_json: str | Path | None,
) -> dict[str, Any]:
    timeline.sort(key=lambda ev: (float(ev["t_start_s"]), str(ev["kind"])))
    counts, crit_counts = dict.fromkeys(DETECTOR_KINDS, 0), dict.fromkeys(DETECTOR_KINDS, 0)
    worst_nr92 = 0
    for ev in timeline:
        k = str(ev["kind"])
        counts[k] = counts.get(k, 0) + 1
        crit_counts[k] = crit_counts.get(k, 0) + (1 if ev["severity"] == "CRITICAL" else 0)
        if k == "sub_ceiling_clipping_burst":
            worst_nr92 = max(worst_nr92, int(ev["metrics"]["max_nr92"]))
    sc_total = float(ref_stats.get("side_collapsed_total_s", 0.0))
    status = (
        "FAIL"
        if (sum(crit_counts.values()) > 0 or sc_total > 15.0)
        else ("WARN" if sum(counts.values()) > 0 else "PASS")
    )
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "wav_path": str(wav_path) if wav_path else None,
        "ref_path": str(ref_path) if ref_path else None,
        "sr": int(sr),
        "duration_s": round(float(duration_s), 3),
        "elapsed_s": round(float(elapsed_s), 3),
        "lag_samples": int(lag_samples),
        "status": status,
        "counts": counts,
        "critical_counts": crit_counts,
        "summary_stats": {
            "side_collapsed_total_s": sc_total,
            "worst_phase_dip_db": float(ref_stats.get("worst_phase_dip_db", 0.0)),
            "worst_dsm_1s_db": float(ref_stats.get("worst_dsm_1s_db", 0.0)),
            "worst_asym_nr92": int(worst_nr92),
        },
        "timeline": timeline,
    }
    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def scan_waveform_arrays(
    x_mix: np.ndarray,
    sr: int = 44100,
    *,
    x_ref: np.ndarray | None = None,
    mix_path: str | None = None,
    ref_path: str | None = None,
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    xm, xr = _to_stereo_f32(x_mix), (_to_stereo_f32(x_ref) if x_ref is not None else None)
    lag = _estimate_lag_samples(xm, xr, sr) if xr is not None else 0
    feats, clip_events, dur_s = _read_stream(xm, xr, sr, lag)
    ref_events, ref_stats = _detect_ref_anomalies(feats) if xr is not None else ([], {})
    return _build_report(
        ref_events + clip_events,
        ref_stats,
        wav_path=mix_path,
        ref_path=ref_path,
        sr=sr,
        duration_s=dur_s,
        elapsed_s=time.perf_counter() - t0,
        lag_samples=lag,
        out_json=out_json,
    )


def scan_full_song_anomalies(
    mix_wav_or_arr: str | Path | np.ndarray,
    sr: int = 44100,
    *,
    ref_wav_or_arr: str | Path | np.ndarray | None = None,
    mix_path: str | None = None,
    ref_path: str | None = None,
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    if isinstance(mix_wav_or_arr, np.ndarray):
        xr = ref_wav_or_arr if isinstance(ref_wav_or_arr, np.ndarray) else None
        if ref_wav_or_arr is not None and xr is None:
            with sf.SoundFile(str(ref_wav_or_arr)) as rf:
                xr = rf.read(dtype="float32", always_2d=True)
            ref_path = ref_path or str(ref_wav_or_arr)
        return scan_waveform_arrays(
            mix_wav_or_arr, sr, x_ref=xr, mix_path=mix_path, ref_path=ref_path, out_json=out_json
        )
    t0, mp = time.perf_counter(), str(mix_wav_or_arr)
    rp = (
        str(ref_wav_or_arr)
        if (ref_wav_or_arr is not None and not isinstance(ref_wav_or_arr, np.ndarray))
        else None
    )
    with sf.SoundFile(mp) as mf:
        fsr = int(mf.samplerate)
        rf = sf.SoundFile(rp) if rp is not None else None
        try:
            ref_obj = (
                rf
                if rf is not None
                else (
                    _to_stereo_f32(ref_wav_or_arr)
                    if isinstance(ref_wav_or_arr, np.ndarray)
                    else None
                )
            )
            lag = _estimate_lag_samples(mf, ref_obj, fsr) if ref_obj is not None else 0
            feats, clip_events, dur_s = _read_stream(mf, ref_obj, fsr, lag)
            ref_events, ref_stats = (
                _detect_ref_anomalies(feats) if ref_obj is not None else ([], {})
            )
        finally:
            if rf is not None:
                rf.close()
    return _build_report(
        ref_events + clip_events,
        ref_stats,
        wav_path=mix_path or mp,
        ref_path=ref_path or rp,
        sr=fsr,
        duration_s=dur_s,
        elapsed_s=time.perf_counter() - t0,
        lag_samples=lag,
        out_json=out_json,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Streaming full-song waveform anomaly scanner")
    ap.add_argument("--wav", required=True)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    rep = scan_full_song_anomalies(args.wav, ref_wav_or_arr=args.ref, out_json=args.out)
    print(
        f"status={rep['status']} dur={rep['duration_s']:.1f}s elapsed={rep['elapsed_s']:.2f}s lag={rep['lag_samples']}"
    )
    print("counts=" + " ".join(f"{k}:{v}" for k, v in rep["counts"].items()))
    print("crit=" + " ".join(f"{k}:{v}" for k, v in rep["critical_counts"].items()))
    print(f"stats={rep['summary_stats']}")
    for ev in rep["timeline"][:5]:
        print(f"  [{ev['severity']}] {ev['mmss']} {ev['kind']} {ev['metrics']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
