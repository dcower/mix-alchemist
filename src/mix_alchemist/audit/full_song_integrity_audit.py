#!/usr/bin/env python3
"""100%-Coverage Full-Song Audio Integrity Auditor (Zero Hardcoded Timestamps).

Compares ANY full-length mixed/mastered WAV against an unprocessed reference WAV
across 100% of its duration using 6 strictly general, zero-hardcoded physical signal-processing detectors:

  1. `seam_discontinuity`    — Abrupt gain steps (|dG/dt|) or M/S shocks not backed by a real transition in orig.
  2. `phase_vdip_hole`       — 1-6s V-shaped destructive phase-cancellation / comb-filter holes where mix RMS,
                               mix peak, AND mix-vs-orig gain drop symmetrically while orig stays steady.
  3. `sub_ceiling_clipping`  — Sub-ceiling & upstream clipping/crackle walls: near-peak sample pile-up (even at
                               -2.9..-5 dBFS!), consecutive flat-top plateaus, crest collapse (dCF), & >7 kHz bursts.
  4. `bass_saturation`       — Bass-dominant upper-mid harmonic fuzz + 2nd-derivative knee sharpening, AND severe
                               low-end/low-mid blowout with stereo M/S collapse.
  5. `quiet_instability`     — Abnormal 50ms/250ms (mix - orig) gain swings, weird ducking, M/S pumping, and
                               ambient-floor collapse inside all quiet passages (orig < -34 dB).
  6. `asymmetric_lr_crackle` — Per-channel L/R independent crackle & asymmetric pinning: single-channel >8 kHz
                               impulsive d² bursts, single-channel near-peak pinning, and same-channel L/R skew.

Usage (always via uv + project venv):
  python -m mix_alchemist.audit.full_song_integrity_audit --validate-all6
  python -m mix_alchemist.audit.full_song_integrity_audit --wav path/to/mix.wav [--ref path/to/baseline.wav] [--out report.json]
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage, signal

from mix_alchemist.audit.integrity_core import (
    compute_crossband_5ms_envelopes,
    detect_crossband_delta_seams_from_envelopes,
    detect_standalone_micro_clicks,
)

WORK_DIR = Path.home() / ".cache" / "mix_alchemist" / "workspace"
DEFAULT_REF_WAV = WORK_DIR / "raw_baseline" / "renders" / "raw_baseline_multitrack_mix.wav"
DEFAULT_OUT_JSON = WORK_DIR / "integrity_audit.json"
DEFAULT_VALIDATE_ITERS: tuple[str, ...] = ()
DEFAULT_REF_CACHE_DIR = Path.home() / ".cache" / "mix_alchemist" / "integrity_ref"
REF_CACHE_VERSION = 2
SR_DEFAULT = 44100

# Optional external listening benchmark moments: (label, start_s, end_s, detectors).
# Never referenced by any detector; pass explicitly via `evaluate_recall_vs_benchmark`.
_VALIDATION_BENCHMARK: tuple[tuple[str, float, float, tuple[str, ...]], ...] = ()

DETECTOR_NAMES = (
    "seam_discontinuity",
    "phase_vdip_hole",
    "sub_ceiling_clipping",
    "bass_saturation",
    "quiet_instability",
    "asymmetric_lr_crackle",
)


def fmt_mmss(sec: float) -> str:
    sec = max(0.0, float(sec))
    return f"{int(sec // 60):02d}:{sec % 60:05.2f}"


def _make_filters(sr: int) -> dict[str, np.ndarray]:
    return {
        "lo": signal.butter(4, [35.0, 220.0], btype="band", fs=sr, output="sos"),
        "bm": signal.butter(4, [220.0, 1200.0], btype="band", fs=sr, output="sos"),
        "um": signal.butter(4, [1200.0, 5000.0], btype="band", fs=sr, output="sos"),
        "hi7k": signal.butter(4, 7000.0, btype="high", fs=sr, output="sos"),
        "hi8k": signal.butter(4, 8000.0, btype="high", fs=sr, output="sos"),
    }


def _frame_stats(x: np.ndarray, sr: int, hop_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized (rms_db, peak_db, ms_db) at hop_s resolution over stereo (N, 2) audio."""
    h = max(1, int(round(hop_s * sr)))
    n = len(x) // h
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()
    blk = x[: n * h].reshape(n, h, 2)
    p = np.empty(n, dtype=np.float64)
    pk_lin = np.empty(n, dtype=np.float64)
    pm = np.empty(n, dtype=np.float64)
    ps = np.empty(n, dtype=np.float64)
    chunk_frames = max(1, (8 * 1024 * 1024) // max(1, h * 2))
    for i0 in range(0, n, chunk_frames):
        i1 = min(n, i0 + chunk_frames)
        b = blk[i0:i1].astype(np.float64)
        p[i0:i1] = np.mean(b * b, axis=(1, 2))
        pk_lin[i0:i1] = np.max(np.abs(b), axis=(1, 2))
        m = 0.5 * (b[:, :, 0] + b[:, :, 1])
        s = 0.5 * (b[:, :, 0] - b[:, :, 1])
        pm[i0:i1] = np.mean(m * m, axis=1)
        ps[i0:i1] = np.mean(s * s, axis=1)
    rms = 10.0 * np.log10(np.maximum(p, 1e-12))
    pk = 20.0 * np.log10(np.maximum(pk_lin, 1e-12))
    ms = 10.0 * np.log10(np.maximum(ps, 1e-12) / np.maximum(pm, 1e-12))
    return rms, pk, ms


def _frame_stats_all(
    x: np.ndarray, sr: int
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]:
    """Compute (0.25s, 0.05s, 1.0s) frame stats in ONE single pass over `x`."""
    h05 = max(1, int(round(0.05 * sr)))
    h25 = max(1, int(round(0.25 * sr)))
    h1s = max(1, int(round(1.0 * sr)))
    if h25 % h05 != 0 or h1s % h25 != 0:
        return _frame_stats(x, sr, 0.25), _frame_stats(x, sr, 0.05), _frame_stats(x, sr, 1.0)

    k25 = h25 // h05
    k1s = h1s // h25
    n05 = len(x) // h05
    n25 = len(x) // h25
    n1 = len(x) // h1s
    if n05 == 0:
        empty = np.empty(0, dtype=np.float64)
        return (
            (empty, empty.copy(), empty.copy()),
            (empty.copy(), empty.copy(), empty.copy()),
            (empty.copy(), empty.copy(), empty.copy()),
        )

    blk = x[: n05 * h05].reshape(n05, h05, 2)
    p05 = np.empty(n05, dtype=np.float64)
    pk_lin05 = np.empty(n05, dtype=np.float64)
    pm05 = np.empty(n05, dtype=np.float64)
    ps05 = np.empty(n05, dtype=np.float64)
    chunk_frames = max(1, (8 * 1024 * 1024) // max(1, h05 * 2))
    for i0 in range(0, n05, chunk_frames):
        i1 = min(n05, i0 + chunk_frames)
        b = blk[i0:i1].astype(np.float64)
        p05[i0:i1] = np.mean(b * b, axis=(1, 2))
        pk_lin05[i0:i1] = np.max(np.abs(b), axis=(1, 2))
        m = 0.5 * (b[:, :, 0] + b[:, :, 1])
        s = 0.5 * (b[:, :, 0] - b[:, :, 1])
        pm05[i0:i1] = np.mean(m * m, axis=1)
        ps05[i0:i1] = np.mean(s * s, axis=1)

    r_05 = 10.0 * np.log10(np.maximum(p05, 1e-12))
    pk_05 = 20.0 * np.log10(np.maximum(pk_lin05, 1e-12))
    ms_05 = 10.0 * np.log10(np.maximum(ps05, 1e-12) / np.maximum(pm05, 1e-12))

    if n25 > 0:
        p25 = p05[: n25 * k25].reshape(n25, k25).mean(axis=1)
        pk_lin25 = pk_lin05[: n25 * k25].reshape(n25, k25).max(axis=1)
        pm25 = pm05[: n25 * k25].reshape(n25, k25).mean(axis=1)
        ps25 = ps05[: n25 * k25].reshape(n25, k25).mean(axis=1)
        r_25 = 10.0 * np.log10(np.maximum(p25, 1e-12))
        pk_25 = 20.0 * np.log10(np.maximum(pk_lin25, 1e-12))
        ms_25 = 10.0 * np.log10(np.maximum(ps25, 1e-12) / np.maximum(pm25, 1e-12))
    else:
        empty = np.empty(0, dtype=np.float64)
        r_25, pk_25, ms_25 = empty, empty.copy(), empty.copy()

    if n1 > 0:
        p1 = p25[: n1 * k1s].reshape(n1, k1s).mean(axis=1)
        pk_lin1 = pk_lin25[: n1 * k1s].reshape(n1, k1s).max(axis=1)
        pm1 = pm25[: n1 * k1s].reshape(n1, k1s).mean(axis=1)
        ps1 = ps25[: n1 * k1s].reshape(n1, k1s).mean(axis=1)
        r_1s = 10.0 * np.log10(np.maximum(p1, 1e-12))
        pk_1s = 20.0 * np.log10(np.maximum(pk_lin1, 1e-12))
        ms_1s = 10.0 * np.log10(np.maximum(ps1, 1e-12) / np.maximum(pm1, 1e-12))
    else:
        empty = np.empty(0, dtype=np.float64)
        r_1s, pk_1s, ms_1s = empty, empty.copy(), empty.copy()

    return (r_25, pk_25, ms_25), (r_05, pk_05, ms_05), (r_1s, pk_1s, ms_1s)


def _fast_abs_percentile_axis12(
    arr_3d: np.ndarray, q: float = 99.95, executor: ThreadPoolExecutor | None = None
) -> np.ndarray:
    """Exact O(N) partition-based percentile over axis=(1, 2) of |arr_3d|, threaded for large arrays."""
    n = arr_3d.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)
    flat = arr_3d.reshape(n, -1)
    m = flat.shape[1]
    idx_f = (q / 100.0) * (m - 1)
    lo = int(math.floor(idx_f))
    hi = int(math.ceil(idx_f))
    frac = idx_f - lo

    def _chunk(sl: slice) -> np.ndarray:
        a = np.abs(flat[sl])
        p = np.partition(a, [lo, hi], axis=1)
        return p[:, lo] + frac * (p[:, hi] - p[:, lo])

    if n < 64:
        return _chunk(slice(0, n))

    step = max(1, (n + 7) // 8)
    slices = [slice(i, min(n, i + step)) for i in range(0, n, step)]
    if executor is not None:
        return np.concatenate(list(executor.map(_chunk, slices)))
    with ThreadPoolExecutor(max_workers=min(8, len(slices))) as ex:
        return np.concatenate(list(ex.map(_chunk, slices)))


def _compute_1s_and_d2k_stats(
    x: np.ndarray, n1: int, sr: int, executor: ThreadPoolExecutor | None = None
) -> dict[str, np.ndarray]:
    """Compute per-1s clipping, channel, power, and d2-kurtosis features in cache-friendly chunks."""
    nr97 = np.empty(n1, dtype=np.int64)
    nr95 = np.empty(n1, dtype=np.int64)
    fl2 = np.empty(n1, dtype=np.int64)
    nr92_ch = np.empty((n1, 2), dtype=np.int64)
    p_tot = np.empty(n1, dtype=np.float64)
    rms1_ch_db = np.empty((n1, 2), dtype=np.float64)
    pk1_ch_lin = np.empty((n1, 2), dtype=np.float64)
    pk1_lin = np.empty(n1, dtype=np.float64)
    k_d2 = np.empty(n1, dtype=np.float64)
    if n1 == 0:
        return {
            "nr97": nr97,
            "nr95": nr95,
            "fl2": fl2,
            "nr92_ch": nr92_ch,
            "p_tot": p_tot,
            "rms1_ch_db": rms1_ch_db,
            "pk1_ch_lin": pk1_ch_lin,
            "pk1_lin": pk1_lin,
            "k_d2": k_d2,
        }

    x_trim = x[: n1 * sr]
    x1_32 = x_trim.reshape(n1, sr, 2)
    chunk_s = 64 if n1 >= 128 else n1

    def _do_chunk(bounds: tuple[int, int]) -> None:
        s0, s1 = bounds
        b64 = x1_32[s0:s1].astype(np.float64)
        ax = np.abs(b64)
        pk_c = np.maximum(np.max(ax, axis=(1, 2)), 1e-9)
        pk1_lin[s0:s1] = pk_c
        nr97[s0:s1] = np.sum(ax >= (0.97 * pk_c[:, None, None]), axis=(1, 2))
        nr95[s0:s1] = np.sum(ax >= (0.95 * pk_c[:, None, None]), axis=(1, 2))
        dx = np.abs(np.diff(b64, axis=1))
        fw = (dx < (0.0012 * pk_c[:, None, None])) & (ax[:, :-1, :] > (0.45 * pk_c[:, None, None]))
        fl2[s0:s1] = np.sum(fw[:, :-1, :] & fw[:, 1:, :], axis=(1, 2))
        p_tot[s0:s1] = np.mean(b64 * b64, axis=(1, 2))
        rms1_ch_db[s0:s1] = 10.0 * np.log10(np.maximum(np.mean(b64 * b64, axis=1), 1e-12))
        pk_ch_c = np.maximum(np.max(ax, axis=1), 1e-9)
        pk1_ch_lin[s0:s1] = pk_ch_c
        nr92_ch[s0:s1] = np.sum(ax >= (0.92 * pk_ch_c[:, None, :]), axis=1)

        ext = x_trim[s0 * sr : min(n1 * sr, s1 * sr + 2)]
        d2 = np.diff(ext, n=2, axis=0).astype(np.float64)
        if s1 == n1:
            d2 = np.concatenate([d2, np.zeros((2, 2), dtype=np.float64)], axis=0)
        d2_r = d2.reshape(s1 - s0, sr, 2)
        sq = d2_r * d2_r
        m2 = np.mean(sq, axis=(1, 2))
        m4 = np.mean(sq * sq, axis=(1, 2))
        k_d2[s0:s1] = m4 / (m2 * m2 + 1e-18)

    ranges = [(i, min(n1, i + chunk_s)) for i in range(0, n1, chunk_s)]
    if executor is not None and len(ranges) > 1:
        list(executor.map(_do_chunk, ranges))
    else:
        for r in ranges:
            _do_chunk(r)

    return {
        "nr97": nr97,
        "nr95": nr95,
        "fl2": fl2,
        "nr92_ch": nr92_ch,
        "p_tot": p_tot,
        "rms1_ch_db": rms1_ch_db,
        "pk1_ch_lin": pk1_ch_lin,
        "pk1_lin": pk1_lin,
        "k_d2": k_d2,
    }


def _merge_mask_events(
    mask: np.ndarray,
    scores: np.ndarray,
    hop_s: float,
    merge_gap_s: float,
    split_long_s: float | None = None,
    min_peak_sep_s: float = 9.0,
) -> list[tuple[int, int, int, float]]:
    """Merge nearby True bins into (i0, i1, peak_i, peak_score), optionally splitting long spans by local maxima."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    gap_bins = max(1, int(round(merge_gap_s / hop_s)))
    groups: list[list[int]] = [[int(idx[0])]]
    for k in idx[1:]:
        ki = int(k)
        if ki - groups[-1][-1] <= gap_bins:
            groups[-1].append(ki)
        else:
            groups.append([ki])

    events: list[tuple[int, int, int, float]] = []
    for g in groups:
        i0, i1 = g[0], g[-1]
        dur_s = (i1 - i0 + 1) * hop_s
        if split_long_s is not None and dur_s > split_long_s:
            sub = scores[i0 : i1 + 1]
            dist = max(1, int(round(min_peak_sep_s / hop_s)))
            pks, _ = signal.find_peaks(sub, distance=dist, prominence=0.3)
            if len(pks) >= 2:
                # Partition span at midpoints between detected local peaks
                bounds = [0]
                for a, b in itertools.pairwise(pks):
                    bounds.append((int(a) + int(b)) // 2)
                bounds.append(len(sub) - 1)
                for p_rel, b0, b1 in zip(pks, bounds[:-1], bounds[1:], strict=False):
                    pi = i0 + int(p_rel)
                    events.append((i0 + b0, i0 + b1, pi, float(scores[pi])))
                continue
        sub = scores[i0 : i1 + 1]
        pi = i0 + int(np.argmax(sub))
        events.append((i0, i1, pi, float(scores[pi])))
    return events


def _run_parallel_sosfilt(
    flts: dict[str, np.ndarray],
    x_trim: np.ndarray,
    x_h8: np.ndarray,
    executor: ThreadPoolExecutor | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run all 5 independent Butterworth sosfilt passes concurrently (scipy releases the GIL)."""
    if executor is not None:
        f_lo = executor.submit(signal.sosfilt, flts["lo"], x_trim, 0)
        f_bm = executor.submit(signal.sosfilt, flts["bm"], x_trim, 0)
        f_um = executor.submit(signal.sosfilt, flts["um"], x_trim, 0)
        f_h7 = executor.submit(signal.sosfilt, flts["hi7k"], x_trim, 0)
        f_h8 = executor.submit(signal.sosfilt, flts["hi8k"], x_h8, 0)
        return f_lo.result(), f_bm.result(), f_um.result(), f_h7.result(), f_h8.result()

    with ThreadPoolExecutor(max_workers=5) as ex:
        f_lo = ex.submit(signal.sosfilt, flts["lo"], x_trim, 0)
        f_bm = ex.submit(signal.sosfilt, flts["bm"], x_trim, 0)
        f_um = ex.submit(signal.sosfilt, flts["um"], x_trim, 0)
        f_h7 = ex.submit(signal.sosfilt, flts["hi7k"], x_trim, 0)
        f_h8 = ex.submit(signal.sosfilt, flts["hi8k"], x_h8, 0)
        return f_lo.result(), f_bm.result(), f_um.result(), f_h7.result(), f_h8.result()


def _b25_ch_stats(x: np.ndarray, m25: int, hop25: int) -> tuple[np.ndarray, np.ndarray]:
    """Chunked per-channel RMS and peak at 0.25s hop without 1GB float64 allocation."""
    rms25_ch = np.empty((m25, 2), dtype=np.float64)
    pk25_ch = np.empty((m25, 2), dtype=np.float64)
    if m25 == 0:
        return rms25_ch, pk25_ch
    blk = x[: m25 * hop25].reshape(m25, hop25, 2)
    chunk_m = max(1, (8 * 1024 * 1024) // max(1, hop25 * 2))
    for i0 in range(0, m25, chunk_m):
        i1 = min(m25, i0 + chunk_m)
        b = blk[i0:i1].astype(np.float64)
        rms25_ch[i0:i1] = np.sqrt(np.maximum(np.mean(b * b, axis=1), 1e-12))
        pk25_ch[i0:i1] = np.max(np.abs(b), axis=1)
    return rms25_ch, pk25_ch


def _hi8k_d2_stats(h8_flat: np.ndarray, m25: int, hop25: int) -> tuple[np.ndarray, np.ndarray]:
    """Chunked per-channel >8kHz 2nd-derivative max and RMS at 0.25s hop."""
    hd2_max = np.empty((m25, 2), dtype=np.float64)
    hd2_rms = np.empty((m25, 2), dtype=np.float64)
    if m25 == 0:
        return hd2_max, hd2_rms
    h8 = h8_flat[: m25 * hop25].reshape(m25, hop25, 2)
    chunk_m = max(1, (4 * 1024 * 1024) // max(1, hop25 * 2))
    for i0 in range(0, m25, chunk_m):
        i1 = min(m25, i0 + chunk_m)
        bd2 = np.abs(np.diff(h8[i0:i1], n=2, axis=1))
        hd2_max[i0:i1] = np.max(bd2, axis=1)
        hd2_rms[i0:i1] = np.sqrt(np.maximum(np.mean(bd2 * bd2, axis=1), 1e-18))
    return hd2_max, hd2_rms


def _band_power_1s(arr_flat: np.ndarray, n1: int, sr: int) -> np.ndarray:
    """Chunked 1s mean-square power over (n1*sr, 2) array."""
    out = np.empty(n1, dtype=np.float64)
    if n1 == 0:
        return out
    b = arr_flat[: n1 * sr].reshape(n1, sr, 2)
    chunk_s = max(1, (8 * 1024 * 1024) // max(1, sr * 2))
    for s0 in range(0, n1, chunk_s):
        s1 = min(n1, s0 + chunk_s)
        c = b[s0:s1].astype(np.float64, copy=False)
        out[s0:s1] = np.mean(c * c, axis=(1, 2))
    return out


def _stream_band_power_1s(
    sos: np.ndarray, x: np.ndarray, n1: int, sr: int, block_s: int = 60
) -> np.ndarray:
    """Bit-exact streaming sosfilt -> 1s mean-square power (~40 MB vs 1.03 GiB peak RAM)."""
    out = np.empty(n1, dtype=np.float64)
    if n1 == 0:
        return out
    zi = np.zeros((sos.shape[0], 2, 2), dtype=np.float64)
    for s0 in range(0, n1, block_s):
        s1 = min(n1, s0 + block_s)
        blk = x[s0 * sr : s1 * sr]
        y, zi = signal.sosfilt(sos, blk, axis=0, zi=zi)
        b = y.reshape(s1 - s0, sr, 2)
        out[s0:s1] = np.mean(b * b, axis=(1, 2))
    return out


def _stream_hi7k_stats_1s(
    sos: np.ndarray, x: np.ndarray, n1: int, sr: int, block_s: int = 60
) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact streaming >7kHz sosfilt -> (p99.95, rms) per 1s frame (~40 MB vs 1.03 GiB)."""
    p999 = np.empty(n1, dtype=np.float64)
    rms = np.empty(n1, dtype=np.float64)
    if n1 == 0:
        return p999, rms
    zi = np.zeros((sos.shape[0], 2, 2), dtype=np.float64)
    for s0 in range(0, n1, block_s):
        s1 = min(n1, s0 + block_s)
        blk = x[s0 * sr : s1 * sr]
        y, zi = signal.sosfilt(sos, blk, axis=0, zi=zi)
        b = y.reshape(s1 - s0, sr, 2)
        p999[s0:s1] = _fast_abs_percentile_axis12(b, 99.95)
        rms[s0:s1] = np.sqrt(np.maximum(np.mean(b * b, axis=(1, 2)), 1e-12))
    return p999, rms


def _stream_hi8k_d2_stats(
    sos: np.ndarray, x: np.ndarray, m25: int, hop25: int, block_m: int = 240
) -> tuple[np.ndarray, np.ndarray]:
    """Bit-exact streaming >8kHz sosfilt -> 0.25s per-channel d2 max & RMS (~40 MB vs 1.03 GiB)."""
    hd2_max = np.empty((m25, 2), dtype=np.float64)
    hd2_rms = np.empty((m25, 2), dtype=np.float64)
    if m25 == 0:
        return hd2_max, hd2_rms
    zi = np.zeros((sos.shape[0], 2, 2), dtype=np.float64)
    for i0 in range(0, m25, block_m):
        i1 = min(m25, i0 + block_m)
        blk = x[i0 * hop25 : i1 * hop25]
        y, zi = signal.sosfilt(sos, blk, axis=0, zi=zi)
        h8 = y.reshape(i1 - i0, hop25, 2)
        bd2 = np.abs(np.diff(h8, n=2, axis=1))
        hd2_max[i0:i1] = np.max(bd2, axis=1)
        hd2_rms[i0:i1] = np.sqrt(np.maximum(np.mean(bd2 * bd2, axis=1), 1e-18))
    return hd2_max, hd2_rms


def _compute_d3_block_max_25ms(x: np.ndarray, sr: int, block_s: int = 60) -> np.ndarray:
    """Streaming 25 ms block max of 3rd-order FIR difference |(1 - z^-1)^3 mono|."""
    blk = max(64, int(round(0.025 * sr)))
    n_blk = max(0, (len(x) - 3) // blk)
    out = np.empty(n_blk, dtype=np.float32)
    if n_blk == 0:
        return out
    blks_per_chunk = max(64, int(round(block_s / 0.025)))
    for b0 in range(0, n_blk, blks_per_chunk):
        b1 = min(n_blk, b0 + blks_per_chunk)
        seg = x[b0 * blk : b1 * blk + 3]
        mono = 0.5 * (seg[:, 0].astype(np.float64) + seg[:, 1].astype(np.float64))
        d3 = np.abs(np.diff(mono, n=3)).reshape(b1 - b0, blk)
        out[b0:b1] = np.max(d3, axis=1).astype(np.float32)
    return out


def _downsample_4b_5ms_to_25s(b4_5ms: np.ndarray, sr: int, n25_target: int) -> np.ndarray:
    """Average 5 ms 4-band log-RMS envelopes onto 0.25 s hop grid (50 frames per 0.25 s bin)."""
    hop5 = max(16, int(round(0.005 * sr)))
    hop25 = max(1, int(round(0.25 * sr)))
    k = max(1, int(round(hop25 / hop5)))
    n25 = min(n25_target, b4_5ms.shape[1] // k)
    if n25 <= 0:
        return np.empty((b4_5ms.shape[0], 0), dtype=np.float64)
    return np.mean(b4_5ms[:, : n25 * k].astype(np.float64).reshape(b4_5ms.shape[0], n25, k), axis=2)


def precompute_reference_context(orig_audio: np.ndarray, sr: int = SR_DEFAULT) -> dict[str, Any]:
    """Precompute multi-scale reference features on the unprocessed WAV once (reused across all candidates)."""
    x0 = np.asarray(orig_audio, dtype=np.float32)
    if x0.ndim == 1:
        x0 = np.stack([x0, x0], axis=1)
    flts = _make_filters(sr)

    hop25 = max(1, int(round(0.25 * sr)))
    n25 = len(x0) // hop25
    n1 = len(x0) // sr
    x0_trim = x0[: n1 * sr]
    x0_h8 = x0[: n25 * hop25]

    with ThreadPoolExecutor(max_workers=8) as ex:
        f_lo = ex.submit(_stream_band_power_1s, flts["lo"], x0_trim, n1, sr)
        f_bm = ex.submit(_stream_band_power_1s, flts["bm"], x0_trim, n1, sr)
        f_um = ex.submit(_stream_band_power_1s, flts["um"], x0_trim, n1, sr)
        f_h7 = ex.submit(_stream_hi7k_stats_1s, flts["hi7k"], x0_trim, n1, sr)
        f_h8 = ex.submit(_stream_hi8k_d2_stats, flts["hi8k"], x0_h8, n25, hop25)
        f_4b = ex.submit(compute_crossband_5ms_envelopes, x0, sr)
        f_d3 = ex.submit(_compute_d3_block_max_25ms, x0, sr)

        (r0_25, pk0_25, ms0_25), (r0_05, _, _), (r0_1s, pk0_1s, ms0_1s) = _frame_stats_all(x0, sr)
        st1 = _compute_1s_and_d2k_stats(x0, n1, sr)
        rms0_25_ch, _ = _b25_ch_stats(x0, n25, hop25)

        p_lo0 = f_lo.result()
        p_bm0 = f_bm.result()
        p_um0 = f_um.result()
        hi0_p999, hi0_rms = f_h7.result()
        hd2_max0_25, hd2_rms0_25 = f_h8.result()
        b4_0_5ms, rms0_5ms = f_4b.result()
        d3_max0_25ms = f_d3.result()

    p_tot0 = st1["p_tot"]
    hi0_cf = 20.0 * np.log10(np.maximum(hi0_p999, 1e-12) / hi0_rms)

    return {
        "sr": sr,
        "duration_s": round(len(x0) / sr, 2),
        "n_samples": len(x0),
        "filters": flts,
        "r0_25": r0_25,
        "pk0_25": pk0_25,
        "ms0_25": ms0_25,
        "r0_05": r0_05,
        "r0_1s": r0_1s,
        "pk0_1s": pk0_1s,
        "ms0_1s": ms0_1s,
        "cf0_1s": pk0_1s - r0_1s,
        "p_tot0": p_tot0,
        "p_lo0": p_lo0,
        "p_bm0": p_bm0,
        "p_um0": p_um0,
        "bass_share0": p_lo0 / np.maximum(p_tot0, 1e-12),
        "hi0_cf": hi0_cf,
        "nr95_0": st1["nr95"],
        "fl2_0": st1["fl2"],
        "k_d2_0": st1["k_d2"],
        "rms0_25_ch": rms0_25_ch,
        "hd2_max0_25": hd2_max0_25,
        "hd2_rms0_25": hd2_rms0_25,
        "rms0_1s_ch": st1["rms1_ch_db"],
        "nr92_0_ch": st1["nr92_ch"],
        "b4_0_5ms": b4_0_5ms,
        "rms0_5ms": rms0_5ms,
        "d3_max0_25ms": d3_max0_25ms,
    }


_REF_CTX_ARRAY_KEYS = (
    "r0_25",
    "pk0_25",
    "ms0_25",
    "r0_05",
    "r0_1s",
    "pk0_1s",
    "ms0_1s",
    "cf0_1s",
    "p_tot0",
    "p_lo0",
    "p_bm0",
    "p_um0",
    "bass_share0",
    "hi0_cf",
    "nr95_0",
    "fl2_0",
    "k_d2_0",
    "rms0_25_ch",
    "hd2_max0_25",
    "hd2_rms0_25",
    "rms0_1s_ch",
    "nr92_0_ch",
    "b4_0_5ms",
    "rms0_5ms",
    "d3_max0_25ms",
)
_REF_CTX_FILTER_KEYS = ("lo", "bm", "um", "hi7k", "hi8k")


def load_or_build_reference_context(
    ref_wav: Path,
    sr: int = SR_DEFAULT,
    cache_dir: Path = DEFAULT_REF_CACHE_DIR,
) -> dict[str, Any]:
    """Load precomputed reference context from atomic `.npz` cache, or build and persist it."""
    ref_path = Path(ref_wav).expanduser().resolve()
    st = ref_path.stat()
    file_size = int(st.st_size)
    mtime_ns = int(st.st_mtime_ns)
    key_str = f"{ref_path}|{file_size}|{mtime_ns}|{int(sr)}|v{REF_CACHE_VERSION}"
    digest = hashlib.blake2b(key_str.encode("utf-8"), digest_size=16).hexdigest()
    cache_path = Path(cache_dir) / f"{ref_path.stem}_sr{int(sr)}_v{REF_CACHE_VERSION}_{digest}.npz"

    if cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as npz:
                meta_ok = (
                    str(npz["meta_ref_path"].item()) == str(ref_path)
                    and int(npz["meta_file_size"].item()) == file_size
                    and int(npz["meta_mtime_ns"].item()) == mtime_ns
                    and int(npz["meta_sr"].item()) == int(sr)
                    and int(npz["meta_cache_ver"].item()) == REF_CACHE_VERSION
                )
                if meta_ok:
                    flts = {fk: np.array(npz[f"flt_{fk}"]) for fk in _REF_CTX_FILTER_KEYS}
                    ctx: dict[str, Any] = {
                        "sr": int(npz["meta_sr"].item()),
                        "duration_s": float(npz["meta_duration_s"].item()),
                        "n_samples": int(npz["meta_n_samples"].item()),
                        "filters": flts,
                    }
                    for ak in _REF_CTX_ARRAY_KEYS:
                        ctx[ak] = np.array(npz[ak])
                    return ctx
        except Exception:
            pass

    x0, sr0 = sf.read(str(ref_path), dtype="float32", always_2d=True)
    if sr0 != sr:
        raise RuntimeError(f"Sample rate mismatch vs {ref_path.name}: {sr} != {sr0}")
    ctx = precompute_reference_context(x0, sr=sr)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    save_dict: dict[str, Any] = {
        "meta_ref_path": np.array(str(ref_path)),
        "meta_file_size": np.array(file_size, dtype=np.int64),
        "meta_mtime_ns": np.array(mtime_ns, dtype=np.int64),
        "meta_sr": np.array(int(sr), dtype=np.int64),
        "meta_cache_ver": np.array(REF_CACHE_VERSION, dtype=np.int64),
        "meta_duration_s": np.array(float(ctx["duration_s"]), dtype=np.float64),
        "meta_n_samples": np.array(int(ctx["n_samples"]), dtype=np.int64),
    }
    for fk in _REF_CTX_FILTER_KEYS:
        save_dict[f"flt_{fk}"] = ctx["filters"][fk]
    for ak in _REF_CTX_ARRAY_KEYS:
        save_dict[ak] = ctx[ak]

    try:
        with open(tmp_path, "wb") as f:
            np.savez(f, **save_dict)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, cache_path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass
    return ctx


def audit_audio_integrity(
    mix_audio: np.ndarray,
    orig_audio: np.ndarray | None = None,
    sr: int = SR_DEFAULT,
    orig_ctx: dict[str, Any] | None = None,
    label: str = "mix",
    orig_wav_path: str | Path | None = None,
    mix_wav_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run all 6 physical full-song integrity detectors across 100% of `mix_audio` vs `orig_audio`/`orig_ctx`."""
    t0 = time.perf_counter()
    x = np.asarray(mix_audio, dtype=np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)

    x0: np.ndarray | None = None
    if orig_audio is not None:
        x0 = np.asarray(orig_audio, dtype=np.float32)
        if x0.ndim == 1:
            x0 = np.stack([x0, x0], axis=1)

    if orig_ctx is not None:
        ctx = orig_ctx
    elif x0 is not None:
        ctx = precompute_reference_context(x0, sr=sr)
    elif orig_wav_path is not None:
        ctx = load_or_build_reference_context(Path(orig_wav_path), sr=sr)
    else:
        raise ValueError("audit_audio_integrity requires orig_audio, orig_ctx, or orig_wav_path")

    n_ref = len(x0) if x0 is not None else int(ctx["n_samples"])
    n_samp = min(len(x), n_ref)
    x = x[:n_samp]
    dur_s = round(n_samp / sr, 2)

    def _zero_flag_result() -> dict[str, Any]:
        return {
            "label": label,
            "duration_s": dur_s,
            "sr": sr,
            "coverage_pct": 100.0,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "total_flags": 0,
            "critical_flags": 0,
            "high_flags": 0,
            "counts_by_detector": dict.fromkeys(DETECTOR_NAMES, 0),
            "flags": [],
        }

    # Exact identity short-circuit: self-comparison MUST always produce 0 flags
    if mix_wav_path is not None and orig_wav_path is not None:
        try:
            if (
                Path(mix_wav_path).expanduser().resolve()
                == Path(orig_wav_path).expanduser().resolve()
            ):
                return _zero_flag_result()
        except Exception:
            pass
    if (
        x0 is not None
        and x.shape == x0[:n_samp].shape
        and np.max(np.abs(x[: min(sr, n_samp)] - x0[: min(sr, n_samp)])) == 0.0
    ) and np.array_equal(x, x0[:n_samp]):
        return _zero_flag_result()

    flts = ctx["filters"]
    r0_25, ms0_25 = ctx["r0_25"], ctx["ms0_25"]
    r0_05 = ctx["r0_05"]
    r0_1s, ms0_1s, cf0_1s = ctx["r0_1s"], ctx["ms0_1s"], ctx["cf0_1s"]

    hop25 = max(1, int(round(0.25 * sr)))
    n25_raw = len(x) // hop25
    n1_raw = len(x) // sr
    n25 = min(n25_raw, len(r0_25))
    n1 = min(n1_raw, len(r0_1s))
    m25 = min(n25, len(ctx["rms0_25_ch"]))

    x_trim = x[: n1 * sr]
    x_h8 = x[: m25 * hop25]

    with ThreadPoolExecutor(max_workers=8) as ex:
        f_lo = ex.submit(_stream_band_power_1s, flts["lo"], x_trim, n1, sr)
        f_bm = ex.submit(_stream_band_power_1s, flts["bm"], x_trim, n1, sr)
        f_um = ex.submit(_stream_band_power_1s, flts["um"], x_trim, n1, sr)
        f_h7 = ex.submit(_stream_hi7k_stats_1s, flts["hi7k"], x_trim, n1, sr)
        f_h8 = ex.submit(_stream_hi8k_d2_stats, flts["hi8k"], x_h8, m25, hop25)
        f_4b = ex.submit(compute_crossband_5ms_envelopes, x, sr)
        f_clicks = ex.submit(detect_standalone_micro_clicks, x, sr)
        f_d3m = ex.submit(_compute_d3_block_max_25ms, x, sr)

        (r_25, pk_25, ms_25), (r_05, _, _), (r_1s, pk_1s, ms_1s) = _frame_stats_all(x, sr)
        n25 = min(len(r_25), len(r0_25))
        n05 = min(len(r_05), len(r0_05))
        n1 = min(len(r_1s), len(r0_1s))
        m25 = min(n25, len(ctx["rms0_25_ch"]))

        g25 = r_25[:n25] - r0_25[:n25]
        dms25 = ms_25[:n25] - ms0_25[:n25]
        g05 = r_05[:n05] - r0_05[:n05]
        cf_1s = pk_1s[:n1] - r_1s[:n1]
        dcf_1s = cf_1s - cf0_1s[:n1]
        dms_1s = ms_1s[:n1] - ms0_1s[:n1]

        flags: list[dict[str, Any]] = []

        mix_4b_5ms, mix_rms_5ms = f_4b.result()
        click_events = f_clicks.result()
        d3_max_mix = f_d3m.result()

        # =====================================================================
        # DETECTOR 1: Unified Int-v3 Cross-Band 40 ms Seam & Click (`seam_discontinuity`)
        # =====================================================================
        # Uses the exact vectorized 40 ms 4-band (250-4000 Hz) cross-band coherent plateau
        # detector from mix_score_v3_integrity.py (immune to <200 Hz IIR phase shifts &
        # static fader deltas while catching real synthetic seams and clicks 100%).
        seam_ev = detect_crossband_delta_seams_from_envelopes(
            mix_4b_5ms,
            ctx["b4_0_5ms"],
            mix_rms_5ms,
            ctx["rms0_5ms"],
            sr=sr,
            win_frames=8,
            min_step_db=0.25,
            min_sep_s=0.50,
        )
        # Filter standalone 1-sample clicks so only NEW clicks (not already in orig) fire
        d3_max0 = ctx["d3_max0_25ms"]
        new_click_ev = []
        for ev in click_events:
            bi = int(round(ev.time_s / 0.025))
            if (
                bi < len(d3_max_mix)
                and bi < len(d3_max0)
                and float(d3_max_mix[bi]) < 2.5 * max(float(d3_max0[bi]), 1e-6)
            ):
                continue
            new_click_ev.append(ev)

        combined_seam_ev = sorted(seam_ev + new_click_ev, key=lambda e: e.time_s)
        # Merge nearby seam/click events within 1.5s into unified flags
        merged_seams: list[list[Any]] = []
        for ev in combined_seam_ev:
            if merged_seams and (ev.time_s - merged_seams[-1][-1].time_s) <= 1.5:
                merged_seams[-1].append(ev)
            else:
                merged_seams.append([ev])

        for grp in merged_seams:
            best = max(grp, key=lambda e: e.severity)
            t_pk = float(best.time_s)
            t_start = max(0.0, float(grp[0].time_s) - 0.05)
            t_end = min(dur_s, float(grp[-1].time_s) + 0.05)
            is_click = best.kind == "micro_click_standalone"
            is_crit = (best.metric_val >= 1.0) if not is_click else (best.metric_val >= 11.0)
            flags.append(
                {
                    "detector": "seam_discontinuity",
                    "severity": "critical" if is_crit else "high",
                    "score": round(float(best.severity), 2),
                    "peak_s": round(t_pk, 2),
                    "start_s": round(t_start, 2),
                    "end_s": round(t_end, 2),
                    "time_mmss": fmt_mmss(t_pk),
                    "metrics": {
                        "submode": best.kind,
                        "step_or_impulse": round(float(best.metric_val), 3),
                        "crossband_40ms_unified": True,
                        "cluster_events": len(grp),
                    },
                    "reason": best.detail,
                }
            )

        # =====================================================================
        # DETECTOR 2: Phase-Cancellation / V-Dip Hole (`phase_vdip_hole`)
        # =====================================================================
        mix_4b_25 = _downsample_4b_5ms_to_25s(mix_4b_5ms, sr, n25)
        orig_4b_25 = _downsample_4b_5ms_to_25s(ctx["b4_0_5ms"], sr, n25)
        n25_4b = min(n25, mix_4b_25.shape[1], orig_4b_25.shape[1])

        vdip_score = np.zeros(n25)
        vdip_gsym = np.zeros(n25)
        vdip_rsym = np.zeros(n25)
        vdip_pksym = np.zeros(n25)
        vdip_ospk = np.zeros(n25)
        vdip_r0c = np.zeros(n25)
        vdip_4b_med = np.zeros(n25)
        vdip_dms_shift = np.zeros(n25)
        if n25 > 24 and n25_4b > 24:
            ks, ke = 12, n25_4b - 12
            r0_sl = r0_25[:n25_4b]
            r0_c = (r0_sl[ks - 1 : ke - 1] + r0_sl[ks:ke] + r0_sl[ks + 1 : ke + 1]) / 3.0
            sw_r0_8 = sliding_window_view(r0_sl, 8)
            r0_l = np.median(sw_r0_8[ks - 11 : ke - 11], axis=-1)
            r0_r = np.median(sw_r0_8[ks + 4 : ke + 4], axis=-1)
            orig_spk = r0_c - 0.5 * (r0_l + r0_r)

            g_sl = g25[:n25_4b]
            g_c = (g_sl[ks - 1 : ke - 1] + g_sl[ks:ke] + g_sl[ks + 1 : ke + 1]) / 3.0
            sw_g_8 = sliding_window_view(g_sl, 8)
            g_l = np.median(sw_g_8[ks - 11 : ke - 11], axis=-1)
            g_r = np.median(sw_g_8[ks + 4 : ke + 4], axis=-1)
            g_sym = np.minimum(g_l - g_c, g_r - g_c)

            # Cross-band 250-4000 Hz V-dip coherence (rejects <200 Hz sub/fader-only dips)
            g4_sl = mix_4b_25[:, :n25_4b] - orig_4b_25[:, :n25_4b]
            g4_sym_all = np.empty((4, ke - ks), dtype=np.float64)
            for bi in range(4):
                gb = g4_sl[bi]
                gb_c = (gb[ks - 1 : ke - 1] + gb[ks:ke] + gb[ks + 1 : ke + 1]) / 3.0
                sw_gb = sliding_window_view(gb, 8)
                gb_l = np.median(sw_gb[ks - 11 : ke - 11], axis=-1)
                gb_r = np.median(sw_gb[ks + 4 : ke + 4], axis=-1)
                g4_sym_all[bi] = np.minimum(gb_l - gb_c, gb_r - gb_c)
            g4_sym_med = np.median(g4_sym_all, axis=0)
            g4_sym_min = np.min(g4_sym_all, axis=0)

            # Stereo M/S phase shift at V-dip center vs flanks
            dms_sl = dms25[:n25_4b]
            dms_c = (dms_sl[ks - 1 : ke - 1] + dms_sl[ks:ke] + dms_sl[ks + 1 : ke + 1]) / 3.0
            sw_dms_8 = sliding_window_view(dms_sl, 8)
            dms_l = np.median(sw_dms_8[ks - 11 : ke - 11], axis=-1)
            dms_r = np.median(sw_dms_8[ks + 4 : ke + 4], axis=-1)
            dms_shift = np.abs(dms_c - 0.5 * (dms_l + dms_r))

            r_sl = r_25[:n25_4b]
            rm_c = (r_sl[ks - 1 : ke - 1] + r_sl[ks:ke] + r_sl[ks + 1 : ke + 1]) / 3.0
            sw_rm_8 = sliding_window_view(r_sl, 8)
            rm_l = np.median(sw_rm_8[ks - 11 : ke - 11], axis=-1)
            rm_r = np.median(sw_rm_8[ks + 4 : ke + 4], axis=-1)
            mix_r_sym = np.minimum(rm_l - rm_c, rm_r - rm_c)

            pk_sl = pk_25[:n25_4b]
            pm_c = (pk_sl[ks - 1 : ke - 1] + pk_sl[ks:ke] + pk_sl[ks + 1 : ke + 1]) / 3.0
            sw_pm_8 = sliding_window_view(pk_sl, 8)
            pm_l = np.median(sw_pm_8[ks - 11 : ke - 11], axis=-1)
            pm_r = np.median(sw_pm_8[ks + 4 : ke + 4], axis=-1)
            mix_pk_sym = np.minimum(pm_l - pm_c, pm_r - pm_c)

            coherent_or_phase = ((g4_sym_med >= 1.55) & (g4_sym_min >= 0.40)) | (dms_shift >= 2.4)
            ok = (
                (r0_c >= -35.5)
                & (orig_spk <= 0.8)
                & (np.abs(r0_l - r0_r) < 4.5)
                & (g_sym >= 1.75)
                & (mix_r_sym >= 1.65)
                & (mix_pk_sym >= 1.65)
                & coherent_or_phase
            )
            sc_v = np.minimum(np.minimum(g_sym, mix_r_sym), mix_pk_sym)
            vdip_score[ks:ke] = np.where(ok, sc_v, 0.0)
            vdip_gsym[ks:ke] = g_sym
            vdip_rsym[ks:ke] = mix_r_sym
            vdip_pksym[ks:ke] = mix_pk_sym
            vdip_ospk[ks:ke] = orig_spk
            vdip_r0c[ks:ke] = r0_c
            vdip_4b_med[ks:ke] = g4_sym_med
            vdip_dms_shift[ks:ke] = dms_shift

        for i0, i1, pi, ps in _merge_mask_events(
            vdip_score >= 1.65, vdip_score, 0.25, merge_gap_s=1.5
        ):
            t_pk = pi * 0.25
            m_info = {
                "sym_gain_dip_db": round(float(vdip_gsym[pi]), 2),
                "sym_mix_rms_dip_db": round(float(vdip_rsym[pi]), 2),
                "sym_mix_peak_dip_db": round(float(vdip_pksym[pi]), 2),
                "crossband_4b_dip_med_db": round(float(vdip_4b_med[pi]), 2),
                "stereo_ms_shift_db": round(float(vdip_dms_shift[pi]), 2),
                "orig_spike_db": round(float(vdip_ospk[pi]), 2),
                "orig_rms_db": round(float(vdip_r0c[pi]), 1),
            }
            is_vdip_crit = (ps >= 2.2) and ((vdip_4b_med[pi] >= 2.0) or (vdip_dms_shift[pi] >= 3.2))
            flags.append(
                {
                    "detector": "phase_vdip_hole",
                    "severity": "critical" if is_vdip_crit else "high",
                    "score": round(ps, 2),
                    "peak_s": round(t_pk, 2),
                    "start_s": round(i0 * 0.25, 2),
                    "end_s": round(i1 * 0.25, 2),
                    "time_mmss": fmt_mmss(t_pk),
                    "metrics": m_info,
                    "reason": (
                        f"V-shaped phase/comb hole: gain dipped -{m_info['sym_gain_dip_db']:.2f} dB (4-band -{m_info['crossband_4b_dip_med_db']:.2f} dB, "
                        f"M/S shift {m_info['stereo_ms_shift_db']:.2f} dB) while orig stayed steady ({m_info['orig_spike_db']:+.2f} dB)."
                    ),
                }
            )

        # Compute chunked 1s stats & L/R 0.25s stats while sosfilt workers finish
        st1 = _compute_1s_and_d2k_stats(x, n1, sr)
        rms25_ch, pk25_ch = _b25_ch_stats(x, m25, hop25)

        p_lo_x = f_lo.result()
        p_bm_x = f_bm.result()
        p_um_x = f_um.result()
        hi_p999, hi_rms = f_h7.result()
        hd2_max, hd2_rms = f_h8.result()

    # =========================================================================
    # DETECTOR 3: Sub-Ceiling & Upstream Clipping / Crackle (`sub_ceiling_clipping`)
    # =========================================================================
    pk_lin = st1["pk1_lin"]
    audible1 = (pk_lin > 0.08) & (r0_1s[:n1] > -48.0)
    nr97 = np.where(audible1, st1["nr97"], 0)
    nr95 = np.where(audible1, st1["nr95"], 0)
    fl2 = np.where(audible1, st1["fl2"], 0)
    ex_nr95 = np.maximum(0, nr95 - ctx["nr95_0"][:n1])
    ex_fl2 = np.maximum(0, fl2 - ctx["fl2_0"][:n1])

    hi_cf_d = (20.0 * np.log10(np.maximum(hi_p999, 1e-12) / hi_rms)) - ctx["hi0_cf"][:n1]

    clip_evidence = (ex_fl2 >= 12) | (hi_cf_d >= 1.0) | (pk_lin >= 0.995)
    wall_hit = (ex_nr95 >= 80) & (nr97 >= 34) & (dcf_1s <= -3.5) & audible1 & clip_evidence
    wall_sustained = wall_hit & (
        np.concatenate([[False], wall_hit[:-1]]) | np.concatenate([wall_hit[1:], [False]])
    )

    clip_score = np.zeros(n1, dtype=np.float64)
    c_wall = (
        ((ex_nr95 >= 145) & (nr97 >= 34) & (dcf_1s <= -3.5) & clip_evidence)
        | ((ex_nr95 >= 120) & (nr97 >= 34) & (dcf_1s <= -4.5) & clip_evidence)
        | wall_sustained
    )
    clip_score = np.where(
        audible1 & c_wall, np.maximum(clip_score, ex_nr95.astype(np.float64) / 75.0), clip_score
    )
    c_flat = (ex_fl2 >= 18) & (dcf_1s <= -6.0)
    clip_score = np.where(
        audible1 & c_flat,
        np.maximum(
            clip_score, ex_fl2.astype(np.float64) / 18.0 + np.maximum(0.0, -dcf_1s - 6.0) * 0.3
        ),
        clip_score,
    )
    c_crush = (dcf_1s <= -8.5) & (
        (ex_fl2 >= 10) | (hi_cf_d >= 2.5) | ((ex_nr95 >= 60) & (pk_lin >= 0.99))
    )
    clip_score = np.where(
        audible1 & c_crush, np.maximum(clip_score, (-dcf_1s - 7.0) * 0.75), clip_score
    )

    for i0, i1, pi, ps in _merge_mask_events(clip_score >= 1.15, clip_score, 1.0, merge_gap_s=5.0):
        flags.append(
            {
                "detector": "sub_ceiling_clipping",
                "severity": "critical"
                if (ps >= 2.5 or int(nr95[pi]) >= 220 or int(ex_fl2[pi]) >= 35)
                else "high",
                "score": round(ps, 2),
                "peak_s": float(pi),
                "start_s": float(i0),
                "end_s": float(i1 + 1),
                "time_mmss": fmt_mmss(float(pi)),
                "metrics": {
                    "peak_dbfs": round(float(pk_1s[pi]), 2),
                    "near_peak_95_cnt": int(nr95[pi]),
                    "near_peak_97_cnt": int(nr97[pi]),
                    "excess_flat_plateaus": int(ex_fl2[pi]),
                    "delta_cf_db": round(float(dcf_1s[pi]), 2),
                    "hf_crackle_cf_delta_db": round(float(hi_cf_d[pi]), 2),
                },
                "reason": (
                    f"Sub-ceiling/upstream clipping wall at {pk_1s[pi]:.2f} dBFS: {int(nr95[pi])} near-peak samples, "
                    f"{int(ex_fl2[pi])} excess flat plateaus, crest crushed {dcf_1s[pi]:+.2f} dB."
                ),
            }
        )

    # =========================================================================
    # DETECTOR 4: Bass / Low-Mid Over-Saturation & Blowout (`bass_saturation`)
    # =========================================================================
    p_tot_x = st1["p_tot"]

    g_tot1 = 10.0 * np.log10(np.maximum(p_tot_x, 1e-12) / np.maximum(ctx["p_tot0"][:n1], 1e-12))
    lo_ex = (
        10.0 * np.log10(np.maximum(p_lo_x, 1e-12) / np.maximum(ctx["p_lo0"][:n1], 1e-12)) - g_tot1
    )
    bm_ex = (
        10.0 * np.log10(np.maximum(p_bm_x, 1e-12) / np.maximum(ctx["p_bm0"][:n1], 1e-12)) - g_tot1
    )
    um_srg = 10.0 * np.log10(
        np.maximum(p_um_x, 1e-12) / np.maximum(p_lo_x, 1e-12)
    ) - 10.0 * np.log10(np.maximum(ctx["p_um0"][:n1], 1e-12) / np.maximum(ctx["p_lo0"][:n1], 1e-12))

    k_d2_x = st1["k_d2"]
    d2k_ratio = k_d2_x / np.maximum(ctx["k_d2_0"][:n1], 1e-6)

    bsh_3s = ndimage.uniform_filter1d(ctx["bass_share0"][:n1], size=3)
    ums_3s = ndimage.uniform_filter1d(um_srg, size=3)
    d2k_5s = ndimage.maximum_filter1d(ndimage.uniform_filter1d(d2k_ratio, size=3), size=5)
    lo_ex_3s = ndimage.uniform_filter1d(lo_ex, size=3)
    bm_ex_3s = ndimage.uniform_filter1d(bm_ex, size=3)
    dms_3s = ndimage.uniform_filter1d(dms_1s, size=3)

    r0_1s_sl = r0_1s[:n1]
    aud_bass = r0_1s_sl >= -42.0
    m_sat = aud_bass & (bsh_3s >= 0.58) & (ums_3s >= 1.80) & (d2k_5s >= 1.85)
    sc_sat = np.where(m_sat, (ums_3s - 1.0) * 0.75 + (d2k_5s - 1.3) * 0.70, 0.0)
    m_blow = (
        aud_bass & (r0_1s_sl > -36.0) & (dms_3s <= -7.5) & (lo_ex_3s >= 2.5) & (bm_ex_3s >= 3.5)
    )
    sc_blow = np.where(m_blow, (-dms_3s - 5.0) * 0.35 + bm_ex_3s * 0.45, 0.0)
    use_blow = (sc_blow >= sc_sat) & (sc_blow > 0.0)
    use_sat = (~use_blow) & (sc_sat > 0.0)
    bass_score = np.where(use_blow, sc_blow, np.where(use_sat, sc_sat, 0.0))

    for i0, i1, pi, ps in _merge_mask_events(bass_score >= 1.35, bass_score, 1.0, merge_gap_s=6.0):
        mode = (
            "bass_blowout_ms_collapse"
            if use_blow[pi]
            else ("bass_mid_oversaturation" if use_sat[pi] else "bass_saturation")
        )
        flags.append(
            {
                "detector": "bass_saturation",
                "severity": "critical"
                if (mode == "bass_blowout_ms_collapse" or ps >= 2.6)
                else "high",
                "score": round(ps, 2),
                "peak_s": float(pi),
                "start_s": float(i0),
                "end_s": float(i1 + 1),
                "time_mmss": fmt_mmss(float(pi)),
                "metrics": {
                    "submode": mode,
                    "orig_bass_share": round(float(bsh_3s[pi]), 3),
                    "upper_mid_surge_db": round(float(ums_3s[pi]), 2),
                    "d2_kurt_ratio_5s": round(float(d2k_5s[pi]), 2),
                    "low_excess_db": round(float(lo_ex_3s[pi]), 2),
                    "bass_mid_excess_db": round(float(bm_ex_3s[pi]), 2),
                    "delta_ms_3s_db": round(float(dms_3s[pi]), 2),
                },
                "reason": (
                    f"Severe bass blowout & stereo collapse (dMS={dms_3s[pi]:+.1f} dB, low+{lo_ex_3s[pi]:.1f} / bass-mid+{bm_ex_3s[pi]:.1f} dB)."
                    if mode == "bass_blowout_ms_collapse"
                    else f"Bass-dominant mid over-saturation (bass share {bsh_3s[pi] * 100:.0f}%, upper-mid harmonic surge {ums_3s[pi]:+.2f} dB, d2k={d2k_5s[pi]:.2f}x)."
                ),
            }
        )

    # =========================================================================
    # DETECTOR 5: Quiet-Passage Dynamic Stability / Weird Ducking (`quiet_instability`)
    # =========================================================================
    quiet_score = np.zeros(n1)
    quiet_sw50 = np.zeros(n1)
    quiet_ms_sw = np.zeros(n1)
    if n1 > 6:
        med_r0_arr = np.median(sliding_window_view(r0_1s[:n1], 5), axis=-1)
        cand_ks = np.flatnonzero((med_r0_arr[1:-1] > -64.0) & (med_r0_arr[1:-1] < -34.0)) + 3
        for k_np in cand_ks:
            k = int(k_np)
            j0, j1 = (k - 3) * 20, (k + 3) * 20
            if j1 > n05:
                continue
            sub_g = g05[j0:j1]
            valid = r0_05[j0:j1] > -70.0
            if int(np.sum(valid)) < 50:
                continue
            p99, p01 = np.percentile(sub_g[valid], (99, 1))
            sw50 = float(p99 - p01)
            m0, m1 = (k - 3) * 4, (k + 3) * 4
            ms_sw = float(np.max(dms25[m0:m1]) - np.min(dms25[m0:m1])) if m1 <= n25 else 0.0
            quiet_sw50[k] = sw50
            quiet_ms_sw[k] = ms_sw
            if sw50 >= 14.2 or (sw50 >= 12.2 and ms_sw >= 12.0) or (sw50 >= 8.5 and ms_sw >= 15.2):
                quiet_score[k] = max(sw50, 0.9 * ms_sw) + 0.15 * max(0.0, ms_sw - 8.0)

    for i0, i1, pi, ps in _merge_mask_events(
        quiet_score >= 13.8,
        quiet_score,
        1.0,
        merge_gap_s=4.0,
        split_long_s=13.0,
        min_peak_sep_s=8.0,
    ):
        flags.append(
            {
                "detector": "quiet_instability",
                "severity": "critical" if quiet_sw50[pi] >= 16.0 else "high",
                "score": round(ps, 2),
                "peak_s": float(pi),
                "start_s": float(i0),
                "end_s": float(i1 + 1),
                "time_mmss": fmt_mmss(float(pi)),
                "metrics": {
                    "quiet_50ms_swing_p99_p1_db": round(float(quiet_sw50[pi]), 2),
                    "quiet_ms_swing_db": round(float(quiet_ms_sw[pi]), 2),
                    "orig_rms_db": round(float(r0_1s[pi]), 1),
                },
                "reason": (
                    f"Quiet-passage dynamic instability / weird ducking: 50ms gain swing {quiet_sw50[pi]:.1f} dB "
                    f"(M/S swing {quiet_ms_sw[pi]:.1f} dB) at orig={r0_1s[pi]:.1f} dBFS."
                ),
            }
        )

    # =========================================================================
    # DETECTOR 6: Per-Channel Asymmetric L/R Crackle & Peak Pinning (`asymmetric_lr_crackle`)
    # =========================================================================

    rms0_25_ch = ctx["rms0_25_ch"][:m25]
    hd2_max0_25 = ctx["hd2_max0_25"][:m25]
    hd2_rms0_25 = ctx["hd2_rms0_25"][:m25]
    r_hd2 = (hd2_max / np.maximum(rms25_ch, 1e-9)) / np.maximum(
        hd2_max0_25 / np.maximum(rms0_25_ch, 1e-9), 1e-9
    )
    cf_hd2_r = (hd2_max / np.maximum(hd2_rms, 1e-12)) / np.maximum(
        hd2_max0_25 / np.maximum(hd2_rms0_25, 1e-12), 1e-9
    )

    rms1_ch = st1["rms1_ch_db"]
    pk1_ch = st1["pk1_ch_lin"]
    pk1_ch_db = 20.0 * np.log10(pk1_ch)
    nr92_ch = st1["nr92_ch"]
    ex92_ch = np.maximum(0, nr92_ch - ctx["nr92_0_ch"][:n1])
    rms0_1s_ch = ctx["rms0_1s_ch"][:n1]
    lr_skew_1s = (rms1_ch[:, 1] - rms0_1s_ch[:, 1]) - (rms1_ch[:, 0] - rms0_1s_ch[:, 0])

    asym_score = np.zeros(m25)
    asym_meta: dict[int, dict[str, Any]] = {}

    if m25 > 0:
        c_arr = np.where(r_hd2[:, 1] >= r_hd2[:, 0], 1, 0)
        o_arr = 1 - c_arr
        idx_k = np.arange(m25)
        rc_arr = r_hd2[idx_k, c_arr]
        ro_arr = r_hd2[idx_k, o_arr]
        cfc_arr = cf_hd2_r[idx_k, c_arr]
        pk_c_arr = pk25_ch[idx_k, c_arr]
        hd2_c_arr = hd2_max[idx_k, c_arr]
        asym_r_arr = rc_arr / np.maximum(ro_arr, 0.25)
        mask_6a = (
            (np.max(rms0_25_ch, axis=1) >= 0.008)
            & (pk_c_arr >= 0.30)
            & (hd2_c_arr >= 0.0025)
            & (rc_arr >= 2.6)
            & (cfc_arr >= 1.75)
            & ((asym_r_arr >= 2.0) | (rc_arr >= 3.8))
        )
        for k_np in np.flatnonzero(mask_6a):
            k = int(k_np)
            c = int(c_arr[k])
            rc, ro, cfc = float(rc_arr[k]), float(ro_arr[k]), float(cfc_arr[k])
            asym_r = float(asym_r_arr[k])
            sc_a = rc * min(cfc / 1.75, 2.5) * (1.2 if asym_r >= 2.5 else 1.0)
            asym_score[k] = sc_a
            s_idx = min(n1 - 1, k // 4)
            s_ex = np.sum(ex92_ch[max(0, s_idx - 1) : min(n1, s_idx + 2)], axis=0)
            asym_meta[k] = {
                "submode": "hf_d2_crackle",
                "channel": "R" if c == 1 else "L",
                "hf8k_d2_ratio_ch": round(rc, 2),
                "hf8k_d2_ratio_other": round(ro, 2),
                "hf8k_impulse_cf_ratio": round(cfc, 2),
                "channel_peak_dbfs": round(float(20.0 * np.log10(max(pk25_ch[k, c], 1e-9))), 2),
                "hf8k_d2_max": round(float(hd2_max[k, c]), 5),
                "ex_nr92_3s_lr": [int(s_ex[0]), int(s_ex[1])],
                "lr_gain_skew_db": round(float(lr_skew_1s[s_idx]), 2),
            }

    if n1 > 2:
        s_ex_all = ex92_ch[:-2] + ex92_ch[1:-1] + ex92_ch[2:]
        c_s = np.where(s_ex_all[:, 1] >= s_ex_all[:, 0], 1, 0)
        o_s = 1 - c_s
        idx_s = np.arange(n1 - 2)
        s_c = s_ex_all[idx_s, c_s].astype(np.float64)
        s_o = s_ex_all[idx_s, o_s].astype(np.float64)
        ratio_s = s_c / np.maximum(s_o, 1.0)
        sk_dir_s = np.where(c_s == 1, lr_skew_1s[1:-1], -lr_skew_1s[1:-1])
        pk1_c = pk1_ch[1:-1][idx_s, c_s]
        pk1_db_c = pk1_ch_db[1:-1][idx_s, c_s]
        pk1_db_o = pk1_ch_db[1:-1][idx_s, o_s]
        hot_ch_s = (pk1_c >= 0.66) & (pk1_db_c >= pk1_db_o - 0.3)
        aud_s = (np.max(rms0_1s_ch[1:-1], axis=1) >= -38.0) & (np.max(pk1_ch[1:-1], axis=1) >= 0.65)
        mask_6b = aud_s & (
            (hot_ch_s & (s_c >= 65) & (ratio_s >= 6.0) & (sk_dir_s >= 0.75))
            | ((s_c >= 200) & (ratio_s >= 4.0) & (pk1_c >= 0.66))
        )
        for s_off in np.flatnonzero(mask_6b):
            s = int(s_off) + 1
            c = int(c_s[s_off])
            o = 1 - c
            s_ex = s_ex_all[s_off]
            sk_dir = float(sk_dir_s[s_off])
            sc_b = float(s_ex[c]) / 25.0 + max(0.0, sk_dir)
            k = min(m25 - 1, s * 4)
            if sc_b > asym_score[k]:
                asym_score[k] = sc_b
                sl_k = slice(k, min(m25, k + 4))
                asym_meta[k] = {
                    "submode": "asym_peak_pinning",
                    "channel": "R" if c == 1 else "L",
                    "hf8k_d2_ratio_ch": round(float(np.max(r_hd2[sl_k, c])), 2),
                    "hf8k_d2_ratio_other": round(float(np.max(r_hd2[sl_k, o])), 2),
                    "hf8k_impulse_cf_ratio": round(float(np.max(cf_hd2_r[sl_k, c])), 2),
                    "channel_peak_dbfs": round(float(pk1_ch_db[s, c]), 2),
                    "hf8k_d2_max": round(float(np.max(hd2_max[sl_k, c])), 5),
                    "ex_nr92_3s_lr": [int(s_ex[0]), int(s_ex[1])],
                    "lr_gain_skew_db": round(float(lr_skew_1s[s]), 2),
                }

    for i0, i1, pi, ps in _merge_mask_events(asym_score >= 3.2, asym_score, 0.25, merge_gap_s=6.0):
        m_info = asym_meta[pi]
        t_pk = pi * 0.25
        is_crit = (
            (ps >= 12.0)
            or (m_info["hf8k_d2_ratio_ch"] >= 5.0)
            or (max(m_info["ex_nr92_3s_lr"]) >= 240)
        )
        ch = m_info["channel"]
        flags.append(
            {
                "detector": "asymmetric_lr_crackle",
                "severity": "critical" if is_crit else "high",
                "score": round(ps, 2),
                "peak_s": round(t_pk, 2),
                "start_s": round(i0 * 0.25, 2),
                "end_s": round((i1 + 1) * 0.25, 2),
                "time_mmss": fmt_mmss(t_pk),
                "metrics": m_info,
                "reason": (
                    f"{ch}-channel asymmetric >8 kHz impulsive crackle ({m_info['hf8k_d2_ratio_ch']:.2f}x vs "
                    f"other {m_info['hf8k_d2_ratio_other']:.2f}x, impulse CF {m_info['hf8k_impulse_cf_ratio']:.2f}x, "
                    f"pk={m_info['channel_peak_dbfs']:.1f} dBFS, 3s ex92 L/R={m_info['ex_nr92_3s_lr']})."
                    if m_info["submode"] == "hf_d2_crackle"
                    else f"{ch}-channel asymmetric peak pinning (3s ex92 L/R={m_info['ex_nr92_3s_lr']}, "
                    f"L/R skew {m_info['lr_gain_skew_db']:+.2f} dB, pk={m_info['channel_peak_dbfs']:.1f} dBFS)."
                ),
            }
        )

    flags.sort(key=lambda f: (f["peak_s"], f["detector"]))
    counts = dict.fromkeys(DETECTOR_NAMES, 0)
    for f in flags:
        counts[f["detector"]] += 1

    return {
        "label": label,
        "duration_s": dur_s,
        "sr": sr,
        "coverage_pct": 100.0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "total_flags": len(flags),
        "critical_flags": sum(1 for f in flags if f["severity"] == "critical"),
        "high_flags": sum(1 for f in flags if f["severity"] == "high"),
        "counts_by_detector": counts,
        "flags": flags,
    }


def evaluate_recall_vs_user_15(
    audit_res: dict[str, Any],
    benchmark: tuple[tuple[str, float, float, tuple[str, ...]], ...] = _VALIDATION_BENCHMARK,
) -> dict[str, Any]:
    """External recall check against optional user-supplied labeled moments (validation harness only)."""
    flags = audit_res["flags"]
    matched_rows = []
    missed = []
    for name, a, b, dets in benchmark:
        hits = [
            f for f in flags if f["detector"] in dets and not (f["end_s"] < a or f["start_s"] > b)
        ]
        if hits:
            best = max(hits, key=lambda h: h["score"])
            matched_rows.append(
                {
                    "moment": name,
                    "matched_detector": best["detector"],
                    "peak_mmss": best["time_mmss"],
                    "span_s": [best["start_s"], best["end_s"]],
                    "score": best["score"],
                    "severity": best["severity"],
                    "metrics": best["metrics"],
                }
            )
        else:
            missed.append(name)
    total = len(benchmark)
    return {
        "recalled_count": len(matched_rows),
        "total_moments": total,
        "recall_pct": round(100.0 * len(matched_rows) / total, 1) if total else 0.0,
        "missed": missed,
        "matched_details": matched_rows,
    }


def validate_six_masters(
    iters: tuple[str, ...] = DEFAULT_VALIDATE_ITERS,
    ref_wav: Path = DEFAULT_REF_WAV,
    out_json: Path = DEFAULT_OUT_JSON,
) -> dict[str, Any]:
    """Run 100%-coverage integrity audit across full-song candidate WAVs and save structured report."""
    t0 = time.perf_counter()
    sr = SR_DEFAULT
    orig_ctx = load_or_build_reference_context(ref_wav, sr=sr)

    per_iter: dict[str, Any] = {}
    summary_table: list[dict[str, Any]] = []
    for it in iters:
        wav_p = WORK_DIR / f"{it}.wav"
        x, sr_i = sf.read(str(wav_p), dtype="float32", always_2d=True)
        assert sr_i == sr, f"Sample rate mismatch for {it}: {sr_i} != {sr}"
        res = audit_audio_integrity(
            x, None, sr=sr, orig_ctx=orig_ctx, label=it, orig_wav_path=ref_wav, mix_wav_path=wav_p
        )
        rec_eval = evaluate_recall_vs_user_15(res)
        res["wav_path"] = str(wav_p)
        res["validation_recall"] = rec_eval
        per_iter[it] = res
        summary_table.append(
            {
                "iteration": it,
                "total_flags": res["total_flags"],
                "critical_flags": res["critical_flags"],
                "high_flags": res["high_flags"],
                "seam_discontinuity": res["counts_by_detector"]["seam_discontinuity"],
                "phase_vdip_hole": res["counts_by_detector"]["phase_vdip_hole"],
                "sub_ceiling_clipping": res["counts_by_detector"]["sub_ceiling_clipping"],
                "bass_saturation": res["counts_by_detector"]["bass_saturation"],
                "quiet_instability": res["counts_by_detector"]["quiet_instability"],
                "asymmetric_lr_crackle": res["counts_by_detector"]["asymmetric_lr_crackle"],
                "benchmark_hits": f"{rec_eval['recalled_count']}/{rec_eval['total_moments']}",
            }
        )

    payload = {
        "version": 1,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "reference_wav": str(ref_wav),
        "duration_s": orig_ctx["duration_s"],
        "coverage": "100% (full duration, zero hardcoded timestamps)",
        "detectors": list(DETECTOR_NAMES),
        "summary_table": summary_table,
        "iter_ref_recall_audit": per_iter["iter_ref"]["validation_recall"]
        if "iter_ref" in per_iter
        else None,
        "iterations": per_iter,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def print_validation_summary(payload: dict[str, Any]) -> None:
    print(
        "======================================================================================================"
    )
    print("  100%-COVERAGE FULL-SONG INTEGRITY AUDIT (FULL DURATION, ZERO HARDCODED TIMESTAMPS)")
    print(
        "======================================================================================================"
    )
    print(
        f"{'Iter':7s} | {'Total':>5s} {'Crit':>4s} {'High':>4s} | {'Seam':>4s} {'VDip':>4s} {'Clip':>4s} {'Bass':>4s} {'Quiet':>5s} {'AsymLR':>6s} | {'Benchmark':>10s}"
    )
    print("-" * 98)
    for r in payload["summary_table"]:
        print(
            f"{r['iteration']:7s} | {r['total_flags']:5d} {r['critical_flags']:4d} {r['high_flags']:4d} | "
            f"{r['seam_discontinuity']:4d} {r['phase_vdip_hole']:4d} {r['sub_ceiling_clipping']:4d} "
            f"{r['bass_saturation']:4d} {r['quiet_instability']:5d} {r['asymmetric_lr_crackle']:6d} | "
            f"{r['benchmark_hits']:>10s}"
        )

    rec = payload.get("iter_ref_recall_audit")
    if rec and rec.get("total_moments"):
        print(
            f"\nBenchmark Recall: {rec['recalled_count']}/{rec['total_moments']} ({rec['recall_pct']}%) | Missed: {rec['missed']}"
        )
        for m in rec["matched_details"]:
            print(
                f"  [HIT] {m['moment']:17s} -> {m['matched_detector']:20s} @ {m['peak_mmss']} (span {m['span_s'][0]:.1f}..{m['span_s'][1]:.1f}s, sc={m['score']:.2f}, {m['severity']})"
            )

    iter_ref = payload["iterations"].get("iter_ref")
    if iter_ref:
        print(f"\n--- All {iter_ref['total_flags']} Flags on iter_ref (full duration) ---")
        for f in iter_ref["flags"]:
            print(
                f"  [{f['severity'][:4].upper()}] {f['time_mmss']} ({f['start_s']:6.1f}..{f['end_s']:6.1f}s) | {f['detector']:20s} | sc={f['score']:5.2f} | {f['reason']}"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="100%-Coverage Full-Song Audio Integrity Auditor")
    ap.add_argument(
        "--validate-all6",
        action="store_true",
        help="Audit configured candidate WAVs and save JSON report",
    )
    ap.add_argument("--wav", type=Path, help="Single full-song WAV to audit against --ref")
    ap.add_argument(
        "--ref", type=Path, default=DEFAULT_REF_WAV, help="Reference unprocessed WAV (baseline)"
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON, help="Output JSON report path")
    args = ap.parse_args()

    if args.wav:
        x, sr1 = sf.read(str(args.wav), dtype="float32", always_2d=True)
        orig_ctx = load_or_build_reference_context(args.ref, sr=sr1)
        res = audit_audio_integrity(
            x,
            None,
            sr=sr1,
            orig_ctx=orig_ctx,
            label=args.wav.stem,
            orig_wav_path=args.ref,
            mix_wav_path=args.wav,
        )
        print(json.dumps(res, indent=2))
        return

    # Default or --validate-all6
    payload = validate_six_masters(out_json=args.out, ref_wav=args.ref)
    print_validation_summary(payload)
    print(f"\nSaved full audit -> {args.out}")


if __name__ == "__main__":
    main()
