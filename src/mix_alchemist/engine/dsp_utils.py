#!/usr/bin/env python3
"""Shared DSP, loudness, neural-daemon, and serialization utilities for `mix_alchemist.engine`."""

from __future__ import annotations

import json
import logging
import math
import re
import shutil
import tempfile
import threading
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyloudnorm as pyln
import scipy.signal as sig
import soundfile as sf

from mix_alchemist.audit import neural_client as nc
from mix_alchemist.audit.rating_v2 import (
    _erb_scale_edges,
    _flat_top_clip_pct,
    _lufs_normalize,
    compute_master_key,
)
from mix_alchemist.audit.scorer import _compute_bs1770, _compute_true_peak_dbtp
from mix_alchemist.audit.translation import _high_shelf_sos as rbj_high_shelf_sos
from mix_alchemist.audit.translation import _low_shelf_sos as rbj_low_shelf_sos
from mix_alchemist.audit.translation import _peaking_sos as rbj_peaking_sos

_LOG = logging.getLogger(__name__)

SR_DEFAULT = 44100
CANONICAL_STEMS: tuple[str, ...] = ("drums", "bass", "guitar", "vocals", "piano", "other")
STRATA_NAMES: tuple[str, ...] = ("quiet", "mid", "peak")
PLAYBACK_SYSTEMS_4: tuple[str, ...] = ("studio_flat", "phone_mono", "car_cabin", "earbuds_harman")
BANDS_9: tuple[tuple[str, float, float], ...] = (
    ("sub", 20.0, 60.0),
    ("low", 60.0, 120.0),
    ("low_mid", 120.0, 250.0),
    ("mud", 250.0, 500.0),
    ("mid", 500.0, 1000.0),
    ("upper_mid", 1000.0, 2500.0),
    ("presence", 2500.0, 5000.0),
    ("brilliance", 5000.0, 10000.0),
    ("air", 10000.0, 18000.0),
)
MS_BANDS_5: tuple[tuple[str, float, float], ...] = (
    ("low_mid", 150.0, 400.0),
    ("mid", 400.0, 1000.0),
    ("upper_mid", 1000.0, 2500.0),
    ("presence", 2500.0, 6000.0),
    ("air", 6000.0, 16000.0),
)
_ISO226_FREQ_HZ = np.array(
    [
        20,
        25,
        31.5,
        40,
        50,
        63,
        80,
        100,
        125,
        160,
        200,
        250,
        315,
        400,
        500,
        630,
        800,
        1000,
        1250,
        1600,
        2000,
        2500,
        3150,
        4000,
        5000,
        6300,
        8000,
        10000,
        12500,
        16000,
    ],
    dtype=np.float64,
)
_ISO226_60PHON_DB = np.array(
    [
        109.5,
        104.2,
        99.1,
        94.1,
        89.4,
        85.0,
        80.9,
        77.2,
        73.9,
        70.9,
        68.3,
        66.0,
        64.0,
        62.3,
        61.0,
        60.1,
        59.8,
        60.0,
        61.5,
        62.4,
        59.8,
        56.5,
        55.2,
        56.2,
        59.3,
        64.4,
        70.6,
        72.5,
        70.3,
        74.0,
    ],
    dtype=np.float64,
)
_ISO226_85PHON_DB = np.array(
    [
        122.4,
        118.1,
        113.8,
        109.6,
        105.7,
        102.0,
        98.5,
        95.3,
        92.6,
        90.2,
        88.2,
        86.5,
        85.2,
        84.3,
        83.8,
        83.6,
        84.0,
        85.0,
        87.0,
        88.0,
        85.0,
        81.2,
        79.8,
        81.1,
        84.7,
        90.3,
        96.9,
        98.6,
        95.5,
        98.5,
    ],
    dtype=np.float64,
)
_ISO226_DIFF_60_VS_85_DB = (_ISO226_85PHON_DB - 85.0) - (_ISO226_60PHON_DB - 60.0)
_PLAYBACK_H2_CACHE: dict[tuple[int, int], dict[str, np.ndarray]] = {}
_PLAYBACK_H2_LOCK = threading.Lock()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def json_default(obj: Any) -> Any:
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return obj.to_dict()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj) if math.isfinite(float(obj)) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, frozenset, tuple)):
        return list(obj)
    return str(obj)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=json_default)


def ensure_stereo_f32(audio: np.ndarray) -> np.ndarray:
    """Return contiguous (N, 2) float32 stereo array."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    elif x.ndim == 2 and x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    elif x.ndim == 2 and x.shape[1] > 2:
        x = x[:, :2]
    return np.ascontiguousarray(x, dtype=np.float32)


def measure_lufs(audio: np.ndarray, sr: int = SR_DEFAULT) -> float:
    """Fast integrated BS.1770 LUFS with RMS fallback on <0.45s clips."""
    arr = ensure_stereo_f32(audio)
    if len(arr) < int(0.45 * sr):
        return round(
            20.0 * math.log10(math.sqrt(float(np.mean(arr.astype(np.float64) ** 2)) + 1e-18))
            - 0.691,
            3,
        )
    try:
        lu = float(pyln.Meter(sr).integrated_loudness(arr.astype(np.float64)))
        return round(lu, 3) if np.isfinite(lu) else -70.0
    except ValueError as exc:
        _LOG.debug("BS.1770 LUFS meter failed (%s); returning -70.0 LUFS", exc)
        return -70.0


def compute_fast_true_peak_dbtp(audio: np.ndarray) -> float:
    """Exact 4x oversampled True Peak in dBTP using local peak neighborhoods (~1-2 ms on 10s)."""
    arr = ensure_stereo_f32(audio)
    abs_x = np.abs(arr)
    peak = float(np.max(abs_x))
    if peak < 1e-9:
        return -180.0
    cand_rows = np.flatnonzero(np.max(abs_x, axis=1) >= (0.72 * peak))
    n = len(arr)
    if len(cand_rows) == 0:
        return round(20.0 * math.log10(peak), 3)
    pad, segs = 32, []
    cur_s, cur_e = max(0, int(cand_rows[0]) - pad), min(n, int(cand_rows[0]) + pad + 1)
    for idx_np in cand_rows[1:]:
        idx = int(idx_np)
        if idx - pad <= cur_e:
            cur_e = min(n, idx + pad + 1)
        else:
            segs.append((cur_s, cur_e))
            cur_s, cur_e = max(0, idx - pad), min(n, idx + pad + 1)
    segs.append((cur_s, cur_e))
    if sum(e - s for s, e in segs) > n // 2:
        return float(_compute_true_peak_dbtp(arr))
    for s0, e0 in segs:
        peak = max(peak, float(np.max(np.abs(sig.resample_poly(arr[s0:e0], 4, 1, axis=0)))))
    return round(20.0 * math.log10(max(peak, 1e-9)), 3)


def iso226_60spl_gain_db(freqs_hz: np.ndarray) -> np.ndarray:
    f_c = np.clip(np.asarray(freqs_hz, dtype=np.float64), _ISO226_FREQ_HZ[0], _ISO226_FREQ_HZ[-1])
    return np.interp(np.log2(f_c), np.log2(_ISO226_FREQ_HZ), _ISO226_DIFF_60_VS_85_DB)


def smooth_third_octave_erb(erb_db: np.ndarray, centers_hz: np.ndarray) -> np.ndarray:
    vals = np.asarray(erb_db, dtype=np.float64)
    c_oct = np.log2(np.maximum(np.asarray(centers_hz, dtype=np.float64), 1.0))
    W = np.exp(-0.5 * ((c_oct[:, None] - c_oct[None, :]) / ((1.0 / 3.0) / 2.354820045)) ** 2)
    return ((W / np.maximum(np.sum(W, axis=1, keepdims=True), 1e-12)) @ vals).astype(np.float64)


def get_playback_power_responses(
    freqs_hz: np.ndarray, sr: int = SR_DEFAULT
) -> dict[str, np.ndarray]:
    key = (int(sr), len(freqs_hz))
    with _PLAYBACK_H2_LOCK:
        if key in _PLAYBACK_H2_CACHE:
            return _PLAYBACK_H2_CACHE[key]

    def _h2(sos):
        return (np.abs(sig.sosfreqz(sos, worN=freqs_hz, fs=sr)[1]) ** 2).astype(np.float64)

    res = {
        "phone_mono": _h2(sig.butter(4, 260.0, btype="high", fs=sr, output="sos"))
        * _h2(sig.butter(2, 5200.0, btype="low", fs=sr, output="sos"))
        * _h2(rbj_peaking_sos(2200.0, 2.5, 1.4, sr)),
        "car_cabin": _h2(rbj_peaking_sos(65.0, 5.5, 1.1, sr))
        * _h2(rbj_high_shelf_sos(7000.0, -2.0, 0.707, sr)),
        "earbuds_harman": _h2(rbj_low_shelf_sos(60.0, 2.5, 0.707, sr))
        * _h2(rbj_peaking_sos(4200.0, 3.0, 1.2, sr)),
        "iso226_60spl": (10.0 ** (iso226_60spl_gain_db(freqs_hz) / 10.0)).astype(np.float64),
    }
    with _PLAYBACK_H2_LOCK:
        _PLAYBACK_H2_CACHE[key] = res
    return res


def _sharpness_from_psd(freqs: np.ndarray, p_arr: np.ndarray, sr: int) -> float:
    m = (freqs >= 40.0) & (freqs <= min(16000.0, 0.48 * sr))
    f = freqs[m]
    z = 13.0 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500.0) ** 2)
    g = np.where(z <= 15.8, 1.0, 0.066 * np.exp(0.171 * z))
    mag = np.sqrt(np.maximum(p_arr[m], 1e-24))
    return float(0.11 * np.sum(mag * g * z) / (np.sum(mag) + 1e-24))


def compute_translation_targets_from_psd(
    freqs: np.ndarray,
    psd_mono: np.ndarray,
    p_stereo_rms2: float,
    p_mono_rms2: float,
    sr: int = SR_DEFAULT,
) -> dict[str, Any]:
    """Analytical 4-system RBJ + ISO-226 60 dB SPL translation from shared Welch PSD."""
    p_m = np.maximum(np.asarray(psd_mono, dtype=np.float64), 1e-24)
    h2 = get_playback_power_responses(freqs, sr=sr)

    def _bp(pa, lo, hi):
        return (
            max(float(np.sum(pa[m])), 1e-24)
            if np.any(m := (freqs >= lo) & (freqs < min(hi, 0.49 * sr)))
            else 1e-24
        )

    p_phone, p_car, p_ear, p_iso60 = (
        p_m * h2["phone_mono"],
        p_m * h2["car_cabin"],
        p_m * h2["earbuds_harman"],
        p_m * h2["iso226_60spl"],
    )
    mid6_raw = np.array(
        [
            10.0 * math.log10(_bp(p_phone, lo, hi))
            for lo, hi in (
                (250, 400),
                (400, 700),
                (700, 1200),
                (1200, 2200),
                (2200, 3600),
                (3600, 5200),
            )
        ],
        dtype=np.float64,
    )
    phone_mid6 = mid6_raw - float(np.mean(mid6_raw))
    mono_drop = 10.0 * math.log10(max(p_mono_rms2, 1e-18) / max(p_stereo_rms2, 1e-18))
    phone_drop = (
        10.0 * math.log10(max(float(np.sum(p_phone)), 1e-24) / max(float(np.sum(p_m)), 1e-24))
        + mono_drop
    )
    p_mid_60, p_sub_60, p_low_60 = (
        _bp(p_iso60, 250.0, 2500.0),
        _bp(p_iso60, 40.0, 100.0),
        _bp(p_iso60, 100.0, 250.0),
    )
    low_to_mid_60 = 10.0 * math.log10(_bp(p_iso60, 40.0, 250.0) / p_mid_60)
    low_to_mid_85 = 10.0 * math.log10(_bp(p_m, 40.0, 250.0) / _bp(p_m, 250.0, 2500.0))
    return {
        "studio_flat": {"rms_db": round(10.0 * math.log10(max(p_stereo_rms2, 1e-18)), 3)},
        "phone_mono": {
            "mono_drop_db": round(mono_drop, 3),
            "phone_level_drop_db": round(phone_drop, 3),
            "mid6_profile_db": [round(float(v), 3) for v in phone_mid6],
        },
        "car_cabin": {
            "boom_50_120_vs_mid_db": round(
                10.0 * math.log10(_bp(p_car, 50.0, 120.0) / _bp(p_car, 250.0, 2000.0)), 3
            )
        },
        "earbuds_harman": {
            "harsh_3k_6k_vs_mid_db": round(
                10.0 * math.log10(_bp(p_ear, 3000.0, 6000.0) / _bp(p_ear, 250.0, 2000.0)), 3
            ),
            "sharpness_proxy": round(_sharpness_from_psd(freqs, p_ear, sr), 4),
        },
        "iso226_60spl": {
            "low_to_mid_60spl_db": round(low_to_mid_60, 3),
            "harmonic_2f_to_mid_60spl_db": round(10.0 * math.log10(p_low_60 / p_mid_60), 3),
            "sub_to_2f_60spl_db": round(10.0 * math.log10(p_sub_60 / p_low_60), 3),
            "low_survival_drop_db": round(low_to_mid_60 - low_to_mid_85, 3),
        },
    }


def extract_window_dsp(audio: np.ndarray, sr: int = SR_DEFAULT) -> dict[str, Any]:
    """Single-pass full-SR DSP extraction sharing ONE Welch PSD & ONE STFT (< 60 ms on 10s)."""
    x32 = ensure_stereo_f32(audio)
    n = len(x32)
    l_ch, r_ch = x32[:, 0], x32[:, 1]
    mid, side = 0.5 * (l_ch + r_ch), 0.5 * (l_ch - r_ch)

    loud, tp, ft = (
        _compute_bs1770(x32, sr),
        compute_fast_true_peak_dbtp(x32),
        float(_flat_top_clip_pct(x32)),
    )
    sum_ll, sum_rr = float(np.dot(l_ch, l_ch)), float(np.dot(r_ch, r_ch))
    sum_lr, sum_mm, sum_ss = (
        float(np.dot(l_ch, r_ch)),
        float(np.dot(mid, mid)),
        float(np.dot(side, side)),
    )
    corr_full = float(np.clip(sum_lr / math.sqrt(max(sum_ll * sum_rr, 1e-24)), -1.0, 1.0))
    ms_ratio_db = 10.0 * math.log10(max(sum_ss, 1e-18) / max(sum_mm, 1e-18))
    p_stereo_rms2, p_mono_rms2 = 0.5 * (sum_ll + sum_rr) / max(n, 1), sum_mm / max(n, 1)
    mono_drop_db = 10.0 * math.log10(max(p_mono_rms2, 1e-18) / max(p_stereo_rms2, 1e-18))

    nfft = min(4096, max(1024, 1 << int(math.floor(math.log2(max(1024, n))))))
    freqs, pm_32 = sig.welch(mid, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
    _, ps_32 = sig.welch(side, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
    pm, ps = (
        np.maximum(pm_32.astype(np.float64), 1e-24),
        np.maximum(ps_32.astype(np.float64), 1e-24),
    )
    p_avg, tot_m, tot_avg = (
        pm + ps,
        max(float(np.sum(pm)), 1e-24),
        max(float(np.sum(pm + ps)), 1e-24),
    )

    m_sub = (freqs >= 15.0) & (freqs <= 150.0)
    if np.any(m_sub):
        pm_s, ps_s = float(np.sum(pm[m_sub])), float(np.sum(ps[m_sub]))
        corr_sub_150hz = float(np.clip((pm_s - ps_s) / max(pm_s + ps_s, 1e-24), -1.0, 1.0))
        sub_rel_db = 10.0 * math.log10(max(pm_s + ps_s, 1e-24) / tot_avg)
    else:
        corr_sub_150hz, sub_rel_db = corr_full, -60.0

    edges = _erb_scale_edges(32, 40.0, min(16000.0, 0.45 * sr))
    centers = np.sqrt(edges[:-1] * edges[1:])
    erb_db = np.array(
        [
            10.0
            * math.log10(
                max(
                    (
                        float(np.sum(pm[m]))
                        if np.any(m := (freqs >= edges[i]) & (freqs < edges[i + 1]))
                        else float(pm[int(np.argmin(np.abs(freqs - centers[i])))])
                    )
                    / tot_m,
                    1e-12,
                )
            )
            for i in range(32)
        ],
        dtype=np.float64,
    )
    erb_smooth_db = smooth_third_octave_erb(erb_db, centers)
    bands9 = {
        b: round(
            10.0
            * math.log10(
                max(
                    (
                        float(np.sum(p_avg[m]))
                        if np.any(m := (freqs >= lo) & (freqs < min(hi, 0.49 * sr)))
                        else 1e-18
                    )
                    / tot_avg,
                    1e-12,
                )
            ),
            3,
        )
        for b, lo, hi in BANDS_9
    }
    m_tilt = (centers >= 60.0) & (centers <= min(16000.0, 0.45 * sr))
    erb_psd_db = erb_smooth_db - 10.0 * np.log10(np.maximum(edges[1:] - edges[:-1], 1.0))
    tilt = (
        float(np.polyfit(np.log2(centers[m_tilt]), erb_psd_db[m_tilt], 1)[0])
        if np.sum(m_tilt) >= 2
        else 0.0
    )

    def _z(lo, hi):
        return (
            10.0 * math.log10(max(float(np.sum(pm[m])) / tot_m, 1e-12))
            if np.any(m := (freqs >= lo) & (freqs < min(hi, 0.49 * sr)))
            else -60.0
        )

    z_lo, z_mid, z_hi = _z(20.0, 200.0), _z(200.0, 2500.0), _z(2500.0, 16000.0)
    ms5 = {
        b: round(
            10.0
            * math.log10(
                max(
                    float(np.sum(ps[m]))
                    if np.any(m := (freqs >= lo) & (freqs < min(hi, 0.49 * sr)))
                    else 1e-18,
                    1e-18,
                )
                / max(float(np.sum(pm[m])) if np.any(m) else 1e-18, 1e-18)
            ),
            3,
        )
        for b, lo, hi in MS_BANDS_5
    }
    sharpness_proxy = _sharpness_from_psd(freqs, pm, sr)

    w_edges = 1000.0 * (2.0 ** (np.arange(0, 50) / 12.0))
    w_edges = w_edges[w_edges <= min(14500.0, 0.47 * sr)]
    bw_pairs = [
        (10.0 * math.log10(float(np.mean(p_avg[m])) + 1e-18), 0.5 * (w_edges[i] + w_edges[i + 1]))
        for i in range(len(w_edges) - 1)
        if np.any(m := (freqs >= w_edges[i]) & (freqs < w_edges[i + 1]))
    ]
    b_arr_w = np.array([p[0] for p in bw_pairs], dtype=np.float64)
    whis_db, whis_hz = 0.0, 0.0
    for i in range(len(b_arr_w)):
        idx_w = np.array(
            [j for j in range(max(0, i - 6), min(len(b_arr_w), i + 7)) if abs(j - i) >= 3]
        )
        if len(idx_w) >= 4:
            coef = np.polyfit(idx_w, b_arr_w[idx_w], 1)
            pr = float(b_arr_w[i] - (coef[0] * i + coef[1]))
            if pr > whis_db:
                whis_db, whis_hz = pr, float(bw_pairs[i][1])
    lp_cb = np.log(p_avg[(freqs >= 200.0) & (freqs <= min(10000.0, 0.47 * sr))] + 1e-18)
    if len(lp_cb) >= 64:
        k_med = min(33, len(lp_cb) if len(lp_cb) % 2 == 1 else len(lp_cb) - 1)
        cep = np.abs(
            np.fft.rfft((lp_cb - sig.medfilt(lp_cb, kernel_size=k_med)) * np.hanning(len(lp_cb)))
        )
        q_ms = np.arange(len(cep)) / (len(lp_cb) * float(freqs[1] - freqs[0])) * 1000.0
        qm = (q_ms >= 1.5) & (q_ms <= 15.0)
        comb_ratio = float(np.max(cep[qm]) / (np.median(cep[qm]) + 1e-9)) if np.any(qm) else 1.0
    else:
        comb_ratio = 1.0
    trans = compute_translation_targets_from_psd(freqs, pm, p_stereo_rms2, p_mono_rms2, sr=sr)
    mid_norm = mid * np.float32(0.10 / max(math.sqrt(max(p_mono_rms2, 1e-18)), 1e-7))
    f_st, _, Z = sig.stft(mid_norm, fs=sr, nperseg=1024, noverlap=768)
    mag_st = np.abs(Z).astype(np.float64)
    pow_st = mag_st * mag_st
    de_ad = np.diff(
        np.mean(
            np.log1p(10.0 * mag_st[(f_st >= 150.0) & (f_st <= min(12000.0, 0.47 * sr)), :]), axis=0
        )
    )
    pos_ad, neg_ad = de_ad[de_ad > 0], -de_ad[de_ad < 0]
    att_dec = (
        float(np.percentile(pos_ad, 98) / (np.percentile(neg_ad, 98) + 1e-9))
        if (len(pos_ad) >= 10 and len(neg_ad) >= 10)
        else 1.0
    )

    def _bpunch(flo: float, fhi: float) -> float:
        m_p = (f_st >= flo) & (f_st <= fhi)
        if not np.any(m_p):
            return 0.0
        edb = 20.0 * np.log10(np.sqrt(np.mean(pow_st[m_p, :], axis=0) + 1e-12) + 1e-7)
        return float(
            np.percentile(
                edb - np.convolve(edb, np.ones(35, dtype=np.float64) / 35.0, mode="same"), 95
            )
        )

    punch_lo, punch_hi = _bpunch(60.0, 250.0), _bpunch(1000.0, 5000.0)
    punch_fl = 0.55 * punch_lo + 0.45 * punch_hi
    m_klo, m_kmd = (
        (f_st >= 40.0) & (f_st <= 130.0),
        (f_st >= 300.0) & (f_st <= min(4000.0, 0.45 * sr)),
    )
    kp3_stft, kp3_npk, kp3_dens = 0.0, 0, 0.0
    if np.any(m_klo) and np.any(m_kmd) and pow_st.shape[1] >= 60:
        ek_lo, ek_md = (
            10.0 * np.log10(np.mean(pow_st[m_klo, :], axis=0) + 1e-12),
            10.0 * np.log10(np.mean(pow_st[m_kmd, :], axis=0) + 1e-12),
        )
        pk_k, _ = sig.find_peaks(
            ek_lo, height=float(np.percentile(ek_lo, 88)), prominence=4.0, distance=30
        )
        kp3_npk = int(len(pk_k))
        kp3_dens = round(kp3_npk / max(n / float(max(sr, 1)), 1e-3), 3)
        # Steady-kick density filter: sparse pop/EDM drops (<4 hits or <0.65 Hz) are musical rests, not bus pumping
        if (
            kp3_npk >= 4
            and kp3_dens >= 0.65
            and (
                dips_k := [
                    max(
                        0.0,
                        float(np.median(ek_md[p - 10 : p - 2]))
                        - float(np.percentile(ek_md[p + 2 : p + 13], 25)),
                    )
                    for p in pk_k
                    if p >= 10 and p + 14 < len(ek_md)
                ]
            )
        ):
            kp3_stft = round(float(np.median(dips_k)), 3)
    mps_edges = np.geomspace(200.0, min(8000.0, 0.45 * sr), 21)
    env_rows = [
        (ev := np.sqrt(np.mean(pow_st[m_b, :], axis=0) + 1e-12)) / (np.mean(ev) + 1e-9) - 1.0
        for i in range(20)
        if np.any(m_b := (f_st >= mps_edges[i]) & (f_st < mps_edges[i + 1]))
    ]
    if env_rows:
        E_mat = np.stack(env_rows, axis=0)
        fm_m, Pm_m = sig.welch(E_mat, fs=sr / 256.0, nperseg=min(256, E_mat.shape[1]), axis=1)
        mps_4_32, roughness_proxy = (
            float(np.mean(np.sum(Pm_m[:, (fm_m >= 4.0) & (fm_m <= 32.0)], axis=1))),
            float(np.mean(np.sum(Pm_m[8:, (fm_m >= 30.0) & (fm_m <= 80.0)], axis=1))),
        )
    else:
        mps_4_32, roughness_proxy = 0.0, 0.0
    h1, n1 = max(1, int(sr)), n // max(1, int(sr))
    if n1 >= 1:
        blk1 = x32[: n1 * h1].reshape(n1, h1, 2)
        rms1 = np.sqrt(np.mean(blk1 * blk1, axis=(1, 2), dtype=np.float64) + 1e-18)
        pk1 = np.maximum(np.max(np.abs(blk1), axis=(1, 2)).astype(np.float64), 1e-12)
        cf1 = (
            20.0 * np.log10(pk1[rms1 > 1e-4] / rms1[rms1 > 1e-4])
            if np.any(rms1 > 1e-4)
            else np.array([10.0])
        )
        med_1s_crest, p10_1s_crest = float(np.median(cf1)), float(np.percentile(cf1, 10))
    else:
        med_1s_crest = p10_1s_crest = 10.0
    lufs = float(loud["integrated_lufs"])
    fp_vec = np.concatenate(
        [
            erb_smooth_db / 15.0,
            np.array([ms5[b[0]] / 10.0 for b in MS_BANDS_5], dtype=np.float64),
            np.array(
                [
                    punch_fl / 5.0,
                    punch_lo / 5.0,
                    punch_hi / 5.0,
                    math.log1p(max(0.0, mps_4_32) * 10.0),
                    sharpness_proxy / 2.5,
                    math.log1p(max(0.0, roughness_proxy) * 50.0),
                    math.log(max(att_dec, 0.2)),
                    whis_db / 6.0,
                    math.log1p(max(0.0, comb_ratio - 1.0)) / 3.0,
                    med_1s_crest / 15.0,
                    min(ft * 20.0, 5.0),
                ],
                dtype=np.float64,
            ),
        ]
    ).astype(np.float64)

    return {
        "erb32_db": erb_db,
        "erb32_smooth_db": erb_smooth_db,
        "erb32_centers_hz": centers,
        "bands9_db": bands9,
        "tilt_db_per_oct": round(tilt, 3),
        "tilt_3zone": {
            "low_db": round(z_lo, 3),
            "mid_db": round(z_mid, 3),
            "high_db": round(z_hi, 3),
            "low_minus_mid_db": round(z_lo - z_mid, 3),
            "high_minus_mid_db": round(z_hi - z_mid, 3),
        },
        "ms5_db": ms5,
        "ms_ratio_db": round(ms_ratio_db, 3),
        "corr_full": round(corr_full, 4),
        "corr_sub_150hz": round(corr_sub_150hz, 4),
        "sub_rel_db": round(sub_rel_db, 3),
        "mono_drop_db": round(mono_drop_db, 3),
        "lufs": round(lufs, 3),
        "lra_lu": round(float(loud["lra_lu"]), 3),
        "true_peak_dbtp": round(tp, 3),
        "flat_top_clip_pct": round(ft, 5),
        "plr_db": round(tp - lufs, 3) if lufs > -69.0 else 12.0,
        "med_1s_crest_db": round(med_1s_crest, 3),
        "p10_1s_crest_db": round(p10_1s_crest, 3),
        "fenton_lee_punch_db": round(punch_fl, 3),
        "punch_low_60_250_db": round(punch_lo, 3),
        "punch_snap_1k_5k_db": round(punch_hi, 3),
        "erb_mps_4_32hz": round(mps_4_32, 5),
        "sharpness_proxy": round(sharpness_proxy, 4),
        "roughness_proxy": round(roughness_proxy, 5),
        "attack_decay_asymmetry": round(att_dec, 4),
        "whistle_prom_db": round(whis_db, 3),
        "whistle_hz": round(whis_hz, 1),
        "comb_cepstrum_ratio": round(comb_ratio, 3),
        "kick_pump_db": kp3_stft,
        "kick_pump_density_hz": kp3_dens,
        "kick_pump_n_peaks": kp3_npk,
        "translation_targets": trans,
        "dsp_fp_vec": fp_vec,
    }


def _lookup_l3raw_cached(crop_f32: np.ndarray, sr: int = SR_DEFAULT) -> dict[str, Any] | None:
    try:
        from mix_alchemist.audit.rating_v2 import (
            V2_DISK_CACHE_DIR,
            _safe_cache_stem,
            _safe_pickle_load,
        )
    except ImportError:
        return None
    cands = [crop_f32]
    try:
        cands.insert(0, ensure_stereo_f32(_lufs_normalize(crop_f32, sr=sr, target_lufs=-14.0)))
    except ValueError as exc:
        _LOG.debug("LUFS normalize skipped in l3raw lookup: %s", exc)
    for arr in cands:
        try:
            disk = _safe_pickle_load(
                V2_DISK_CACHE_DIR / f"l3raw_{_safe_cache_stem(compute_master_key(arr, sr=sr))}.pkl"
            )
            if isinstance(disk, dict) and "fx_afx" in disk and "dac_v" in disk:
                return disk
        except (OSError, ValueError, EOFError) as exc:  # noqa: PERF203
            _LOG.debug("Failed reading l3raw cache entry: %s", exc)
            continue
    return None


def query_neural_daemon(
    windows_by_id: Mapping[str, np.ndarray],
    sr: int = SR_DEFAULT,
    *,
    include_demucs: bool = False,
    include_rating_v2: bool = False,
    auto_start_daemon: bool = False,
    include_fast_embeddings: bool = True,
    include_fx_enc: bool = False,
) -> dict[str, Any]:
    """Query persistent `neural_daemon` via `neural_client.py` on deterministic center 10s crops."""
    empty = {
        "available": False,
        "used_shm": False,
        "fast_embeddings": False,
        "audiobox": {},
        "demucs": {},
        "rating_v2": {},
        "l3raw": {},
        "by_id": {},
    }
    if not windows_by_id:
        return empty
    if auto_start_daemon and not nc.is_daemon_alive():
        nc.ensure_daemon_running()
    if not (health := nc.health_check()):
        return empty
    crops_by_id = {
        str(wid): np.ascontiguousarray(
            (a := ensure_stereo_f32(arr_raw))[
                (off := max(0, (len(a) - (w10 := min(len(a), 10 * sr))) // 2)) : off + w10
            ],
            dtype=np.float32,
        )
        for wid, arr_raw in windows_by_id.items()
    }
    has_fast = bool(
        include_fast_embeddings and "fast_embeddings_shm" in (health.get("capabilities") or [])
    )
    ab_by_id, rv2_by_id, demucs_by_id, l3raw_by_id, by_id, used_shm = (
        {},
        {},
        {},
        {},
        {wid: {} for wid in crops_by_id},
        False,
    )
    try:
        if has_fast:
            fres = nc.score_fast_embeddings(
                arrays_by_id=crops_by_id,
                sr=sr,
                include_afx=True,
                include_dac=True,
                include_audiobox=True,
                include_fx_enc=include_fx_enc,
                normalize_lufs=-14.0,
                window_s=10.0,
                use_shm=True,
                auto_start=False,
            )
            used_shm = bool(fres.get("used_shm", False))
            for wid, rec in (fres.get("by_id") or {}).items():
                entry, fx_afx = by_id.setdefault(wid, {}), {}
                if isinstance(rec.get("audiobox"), dict):
                    ab_by_id[wid] = entry["audiobox"] = rec["audiobox"]
                    entry["audiobox_pq"], entry["audiobox_ce"] = (
                        rec.get("audiobox_pq"),
                        rec.get("audiobox_ce"),
                    )
                for rk, fk, ek in (
                    ("afx_rep_mid", "afx_mid_mean", "afx_rep_mid"),
                    ("afx_rep_side", "afx_side_mean", "afx_rep_side"),
                    ("fx_enc_vec", "fx_mean", "fx_enc_vec"),
                ):
                    if rec.get(rk) is not None:
                        fx_afx[fk] = entry[ek] = np.asarray(rec[rk], dtype=np.float64)
                dac_v = (
                    np.asarray(rec["dac_latent_mean"], dtype=np.float64)
                    if rec.get("dac_latent_mean") is not None
                    else None
                )
                if fx_afx:
                    entry["fx_afx"] = fx_afx
                if dac_v is not None:
                    entry["dac_v"] = entry["dac_latent_mean"] = dac_v
                if fx_afx or dac_v is not None:
                    l3raw_by_id[wid] = {"fx_afx": fx_afx, "dac_v": dac_v}
        if (not has_fast) or include_rating_v2 or include_demucs:
            tmp_dir = Path(tempfile.mkdtemp(prefix="hc_nd_"))
            try:
                items = []
                for wid, crop in crops_by_id.items():
                    wp = tmp_dir / f"{wid}.wav"
                    sf.write(str(wp), crop, sr, subtype="FLOAT")
                    items.append(
                        {
                            "id": wid,
                            "path": str(wp),
                            "section_type": "climax",
                            "label": wid,
                        }
                    )
                if include_rating_v2:
                    res = nc.score_combined(
                        items=items,
                        include_audiobox=not has_fast,
                        include_rating_v2=True,
                        include_ml=False,
                        demucs_ids=list(crops_by_id) if include_demucs else None,
                        normalize_lufs=-14.0,
                        window_s=10.0,
                        auto_start=False,
                    )
                    if not has_fast:
                        ab_by_id = res.get("audiobox_by_id", {})
                    rv2_by_id, demucs_by_id = (
                        res.get("rating_v2_by_id", {}),
                        res.get("demucs_results", {}),
                    )
                else:
                    if not has_fast:
                        ab_by_id = nc.score_audiobox_batch(
                            items=items, normalize_lufs=-14.0, window_s=10.0, auto_start=False
                        ).get("by_path", {})
                    if include_demucs:
                        demucs_by_id = nc.score_demucs_sections(items=items, auto_start=False).get(
                            "results", {}
                        )
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            for wid, crop in crops_by_id.items():
                entry = by_id.setdefault(wid, {})
                if not has_fast and wid in ab_by_id:
                    entry["audiobox"] = ab_by_id[wid]
                if wid in demucs_by_id:
                    entry["demucs"] = demucs_by_id[wid]
                if wid in rv2_by_id:
                    entry["rating_v2"] = rv2_by_id[wid]
                    l3_b = (
                        rv2_by_id[wid].get("layer3_foundation")
                        or rv2_by_id[wid].get("layer3_neural")
                        or {}
                    )
                    if (bt7 := (l3_b.get("bt_v7") or {}).get("score_0_100")) is not None:
                        entry.setdefault("fx_afx", {})["rv2_bt7_score"] = float(bt7)
                if not has_fast and (raw := _lookup_l3raw_cached(crop, sr=sr)) is not None:
                    l3raw_by_id[wid] = raw
                    entry["fx_afx"], entry["dac_v"] = raw["fx_afx"], raw["dac_v"]
        return {
            "available": True,
            "used_shm": used_shm,
            "fast_embeddings": has_fast,
            "audiobox": ab_by_id,
            "demucs": demucs_by_id,
            "rating_v2": rv2_by_id,
            "l3raw": l3raw_by_id,
            "by_id": by_id,
        }
    except (ImportError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
        _LOG.warning("query_neural_daemon failed: %s", exc)
        return {**empty, "error": str(exc)}


_SLIDER_RE = re.compile(
    r"^slider(?P<num>\d+)\s*:\s*(?:(?P<var>[A-Za-z_][A-Za-z0-9_.]*)\s*=\s*)?(?P<default>[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)?(?:<(?P<range>[^>]*)>)?(?P<label>.*)$"
)
_OS_TOKENS = ("oversampling", "1x os", "1x-os", "fast screen", "fast_screen", "os mode")
_EQ_TYPE_MAP = {
    "ls": "LowShelf",
    "lowshelf": "LowShelf",
    "low_shelf": "LowShelf",
    "hs": "HighShelf",
    "highshelf": "HighShelf",
    "high_shelf": "HighShelf",
    "lpf": "LPF",
    "lowpass": "LPF",
    "hpf": "HPF",
    "highpass": "HPF",
    "notch": "Notch",
    "bandpass": "BandPass",
    "band": "Band",
    "bell": "Band",
    "peak": "Band",
}
_HEADER_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


def inspect_jsfx_header(js_path: str) -> dict[str, Any]:
    """Parse `sliderN:` declarations from a JSFX file, dynamically discovering any OS slider."""
    from reaper_kit.render import renderer as hfm

    try:
        resolved = hfm.resolve_jsfx(js_path)
    except (FileNotFoundError, OSError):
        from mix_alchemist.engine.reaper_plugin_adapter import find_jsfx_root

        resolved = find_jsfx_root() / "alchemist" / js_path
    if not resolved.exists():
        return {
            "path": str(resolved),
            "exists": False,
            "desc": "",
            "sliders": {},
            "max_slider": 0,
            "os_slider_num": None,
            "os_default": None,
        }
    st = resolved.stat()
    ck = (str(resolved), int(st.st_mtime_ns), int(st.st_size))
    if ck in _HEADER_CACHE:
        return _HEADER_CACHE[ck]
    desc, sliders, os_num, os_def = "", {}, None, None
    with open(resolved, encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if line.startswith("@"):
                break
            if line.startswith("desc:"):
                desc = line[5:].strip()
                continue
            if not (m := _SLIDER_RE.match(line)):
                continue
            snum, def_v = (
                int(m.group("num")),
                (float(m.group("default")) if m.group("default") is not None else 0.0),
            )
            rng, label = m.group("range") or "", (m.group("label") or "").strip()
            min_v, max_v, step_v = def_v, def_v, None
            if rng:
                parts = [p.strip() for p in re.sub(r"\{[^}]*\}", "", rng).split(",") if p.strip()]
                try:
                    if len(parts) >= 2:
                        min_v, max_v = float(parts[0]), float(parts[1])
                    if len(parts) >= 3:
                        step_v = float(parts[2])
                except ValueError:
                    pass
            sliders[snum] = {
                "num": snum,
                "default": def_v,
                "min": min_v,
                "max": max_v,
                "step": step_v,
                "label": label,
                "range_raw": rng,
            }
            if any(tok in f"{rng} {label}".lower() for tok in _OS_TOKENS):
                os_num, os_def = snum, def_v
    _HEADER_CACHE[ck] = {
        "path": str(resolved),
        "exists": True,
        "desc": desc,
        "sliders": sliders,
        "max_slider": max(sliders) if sliders else 0,
        "os_slider_num": os_num,
        "os_default": os_def,
    }
    return _HEADER_CACHE[ck]


def apply_ops_to_graph(
    base_graph: Any, ops: Sequence[dict[str, Any]], *, clone: bool = True
) -> Any:
    """Apply declarative recipe ops idempotently to a `headless_frozen_mix.Graph`."""
    target = base_graph.clone() if clone else base_graph
    for op in ops:
        kind, trk = str(op.get("op", "")), int(op.get("track", 0))
        if kind == "insert_jsfx":
            if op.get("bypassed"):
                continue
            cname, sls, wet = (
                str(op.get("custom_name") or op["js_path"]),
                [float(v) for v in op.get("sliders", [])],
                float(op.get("wet", 1.0)),
            )
            found = next(
                (
                    f
                    for f in target.fx_list(trk)
                    if f.get("name") == cname and f.get("kind") == "js"
                ),
                None,
            )
            if found is not None:
                found["sliders"], found["wet"], found["bypassed"] = sls, wet, False
                fx_ref = found
            else:
                target.insert_js(trk, str(op["js_path"]), sls, cname, wet=wet)
                fx_ref = target.fx_list(trk)[-1]
            target._attach_wet_range(fx_ref, op)
        elif kind == "insert_reaeq":
            if op.get("bypassed"):
                continue
            cname = str(op.get("custom_name", "Alchemist EQ"))
            bands = [
                dict(
                    b,
                    type=_EQ_TYPE_MAP.get(str(b.get("type", "band")).lower(), "Band"),
                    enabled=True,
                )
                for b in op.get("bands", [])
                if b.get("enabled", True)
            ]
            found = next(
                (
                    f
                    for f in target.fx_list(trk)
                    if f.get("name") == cname and f.get("kind") == "reaeq"
                ),
                None,
            )
            if found is not None:
                found["bands"], found["inert"], found["bypassed"] = bands, False, False
                fx_ref = found
            else:
                target.insert_reaeq(trk, bands, cname)
                fx_ref = target.fx_list(trk)[-1]
            target._attach_wet_range(fx_ref, op)
        elif kind == "add_send":
            try:
                st, dt = target.tid(int(op["src_track"])), target.tid(trk)
            except (KeyError, ValueError) as exc:
                _LOG.warning("Skipping add_send op with unresolvable track (%s): %s", op, exc)
                continue
            dc = int(op.get("dst_chan", 0))
            if not any(
                not s.get("muted")
                and s["src"] == st
                and s["dst"] == dt
                and int(s["dst_chan"]) == dc
                for s in target.sends
            ):
                target.add_send(
                    int(op["src_track"]),
                    trk,
                    float(op.get("vol_db", 0.0)),
                    int(op.get("mode", 0)),
                    dc,
                )
        else:
            try:
                target.apply_ops([op])
            except (KeyError, ValueError, FileNotFoundError) as exc:
                _LOG.warning("Skipping invalid/optional op %s: %s", op.get("op"), exc)
    return target


def _read_stem_slice(
    path: str | Path, start_s: float, dur_s: float
) -> tuple[np.ndarray | None, int]:
    """Read a bounded stereo float32 slice `[start_s, start_s + dur_s]` from a stem audio file."""
    try:
        with sf.SoundFile(str(path), "r") as f:
            sr, total = int(f.samplerate), int(f.frames)
            if total <= 0:
                return None, sr
            s0 = max(0, min(total - 1, int(round(start_s * sr))))
            f.seek(s0)
            arr = f.read(
                max(1, min(total - s0, int(round(dur_s * sr)))), dtype="float32", always_2d=True
            )
            return (
                (ensure_stereo_f32(arr[:, :2] if arr.shape[1] >= 2 else arr[:, 0]), sr)
                if arr.shape[0] > 0
                else (None, sr)
            )
    except (OSError, RuntimeError, sf.LibsndfileError) as exc:
        _LOG.warning("Failed reading stem slice %s: %s", path, exc)
        return None, 44100


def compute_acoustic_fingerprint(
    audio_path: str | Path, duration_s: float | None = None, sr: int | None = None
) -> dict[str, float]:
    """Compute broadband level, crest, stereo width, band ratios, centroid, flatness & onset flux."""
    p = Path(audio_path)
    if not p.exists():
        return {}
    try:
        info = sf.info(str(p))
        file_sr, file_dur = int(info.samplerate), float(info.frames) / max(1, int(info.samplerate))
    except (OSError, RuntimeError, sf.LibsndfileError) as exc:
        _LOG.warning("Failed inspecting audio file %s: %s", p, exc)
        return {}
    pd = min(1.5, max(0.25, (duration_s if (duration_s and duration_s > 0) else file_dur) * 0.15))
    chunks = [
        (float(np.sqrt(np.mean(x * x))), x)
        for fr in (0.15, 0.32, 0.50, 0.68, 0.84)
        for x, file_sr in [
            _read_stem_slice(p, max(0.0, min(max(0.0, file_dur - pd), fr * file_dur)), pd)
        ]
        if x is not None and x.size > 0
    ]
    if not chunks:
        return {}
    chunks.sort(key=lambda it: it[0], reverse=True)
    if chunks[0][0] < 1e-6:
        return {"rms_db": -120.0}
    x = np.concatenate([c for r, c in chunks[:2] if r >= chunks[0][0] * 0.2], axis=0)
    mono, side = 0.5 * (x[:, 0] + x[:, 1]), 0.5 * (x[:, 0] - x[:, 1])
    rms = float(np.sqrt(np.mean(mono * mono)) + 1e-12)
    freqs, psd = sig.welch(mono, fs=file_sr, nperseg=min(2048, len(mono)))
    tot, psd_pos = float(np.sum(psd) + 1e-18), np.maximum(psd[freqs >= 40.0], 1e-18)
    hop = max(64, int(round(0.010 * file_sr)))
    nf = len(mono) // hop
    flux = (
        float(np.percentile(np.maximum(0.0, np.diff(f_r)), 95) / (np.mean(f_r) + 1e-9))
        if nf >= 4
        and (f_r := np.sqrt(np.mean(mono[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)).size
        else 0.0
    )

    def _b(lo, hi):
        return round(float(np.sum(psd[(freqs >= lo) & (freqs < hi)]) / tot), 4)

    return {
        "rms_db": round(20.0 * math.log10(rms), 2),
        "crest_db": round(20.0 * math.log10((float(np.max(np.abs(mono))) + 1e-12) / rms), 2),
        "stereo_width": round(float(np.sqrt(np.mean(side * side)) / rms), 3),
        "sub_ratio": _b(20.0, 120.0),
        "low_ratio": _b(60.0, 250.0),
        "mid_ratio": _b(250.0, 2500.0),
        "pres_ratio": _b(2000.0, 6000.0),
        "high_ratio": _b(4000.0, 18001.0),
        "centroid_hz": round(float(np.sum(freqs * psd) / tot), 1),
        "flatness": round(float(np.exp(np.mean(np.log(psd_pos))) / (np.mean(psd_pos) + 1e-18)), 4),
        "onset_flux": round(flux, 3),
    }


def compute_calibrated_bark_sharpness(
    seg: np.ndarray, sr: int = SR_DEFAULT, *, fast_mode: bool = False
) -> tuple[float, float]:
    """Return `(mosqito_sharp_acum, raw_bark_sharpness)` matching `DiffSpectralL1Module` 1:1."""
    xm = (
        seg.astype(np.float32, copy=False)
        if seg.ndim == 1
        else (0.5 * (seg[:, 0] + seg[:, 1])).astype(np.float32, copy=False)
    )
    n_fft, hop = 8192, 2048
    if len(xm) < n_fft:
        xm = np.pad(xm, (0, n_fft - len(xm)))
    win, n_fr, psd = (
        np.hanning(n_fft).astype(np.float32),
        max(1, 1 + (len(xm) - n_fft) // hop),
        np.zeros(n_fft // 2 + 1, dtype=np.float64),
    )
    for k in range(n_fr):
        sp = np.fft.rfft(xm[k * hop : k * hop + n_fft] * win)
        psd += sp.real * sp.real + sp.imag * sp.imag
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr)).astype(np.float32)
    z_all = 13.0 * np.arctan(0.00076 * freqs) + 3.5 * np.arctan((freqs / 7500.0) ** 2)
    b_mat, z_c = (
        np.zeros((24, len(freqs)), dtype=np.float32),
        np.arange(0.5, 24.5, 1.0, dtype=np.float32),
    )
    for b in range(24):
        b_mat[b, (z_all >= b) & (z_all < b + 1.0) & (freqs >= 20.0) & (freqs <= 18000.0)] = 1.0
    gz = np.where(z_c <= 15.8, 1.0, 0.15 * np.exp(0.42 * (z_c - 15.8)) + 0.85).astype(np.float32)
    bark_e = np.maximum(b_mat @ (psd / float(n_fr)).astype(np.float32), 1e-12)
    bark_n = np.power(bark_e / max(float(bark_e.sum()), 1e-12), 0.23)
    raw_sh = float(np.sum(bark_n * (0.11 * gz * z_c)) / max(float(bark_n.sum()), 1e-6))
    if not fast_mode:
        try:
            from mosqito.sq_metrics import loudness_zwtv, sharpness_din_from_loudness

            n4 = min(len(xm), 4 * sr)
            sl = xm[max(0, (len(xm) - n4) // 2) : max(0, (len(xm) - n4) // 2) + n4].astype(
                np.float64
            )
            m48 = (
                sig.resample_poly(sl, 48000 // (g := math.gcd(48000, sr)), sr // g)
                if sr != 48000
                else sl
            )
            n_tot, n_spec, _, t_ax = loudness_zwtv(
                m48 * (0.20 / math.sqrt(float(np.mean(m48**2)) + 1e-15)), 48000, field_type="free"
            )
            val = float(
                np.median(
                    sharpness_din_from_loudness(n_tot, n_spec, weighting="din")[
                        int(np.sum(t_ax < 0.2)) if len(t_ax) > 120 else 0 :
                    ]
                )
            )
            if math.isfinite(val) and 0.3 <= val <= 5.0:
                return val, raw_sh
        except (ImportError, ValueError, RuntimeError) as exc:
            _LOG.debug("MoSQITo sharpness unavailable (%s); falling back to Bark proxy", exc)
    return float(0.95 * raw_sh), raw_sh
