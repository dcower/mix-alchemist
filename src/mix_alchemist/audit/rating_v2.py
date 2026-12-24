"""Pure-DSP audio feature & cache helpers (decoupled from neural scorers)."""

from __future__ import annotations

import hashlib
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pyloudnorm as pyln
from scipy import signal as sig

SR = 44100
V2_CACHE_VERSION = 2
V2_DISK_CACHE_DIR = Path.home() / ".cache" / "mix_alchemist" / "rating_v2"

BANDS_9: list[tuple[str, float, float]] = [
    ("sub_20_60", 20.0, 60.0),
    ("bass_60_120", 60.0, 120.0),
    ("up_bass_120_250", 120.0, 250.0),
    ("low_mid_250_500", 250.0, 500.0),
    ("mid_500_1k", 500.0, 1000.0),
    ("up_mid_1k_2p5k", 1000.0, 2500.0),
    ("pres_2p5k_5k", 2500.0, 5000.0),
    ("brill_5k_10k", 5000.0, 10000.0),
    ("air_10k_18k", 10000.0, 18000.0),
]

MS_BANDS_5: list[tuple[str, float, float]] = [
    ("ms_lmid_150_400", 150.0, 400.0),
    ("ms_mid_400_1k", 400.0, 1000.0),
    ("ms_umid_1k_2p5k", 1000.0, 2500.0),
    ("ms_pres_2p5k_6k", 2500.0, 6000.0),
    ("ms_high_6k_16k", 6000.0, 16000.0),
]


OrthBTv7MLP: Any = None


def _ensure_torch() -> Any:
    global OrthBTv7MLP
    import torch
    import torch.nn as nn

    if OrthBTv7MLP is None:

        class _OrthBTv7MLP(nn.Module):
            """Orthogonalized Bradley-Terry MLP scorer."""

            def __init__(self, in_dim: int, z_clip: float = 3.5) -> None:
                super().__init__()
                self.z_clip = float(z_clip)
                self.net = nn.Sequential(
                    nn.LayerNorm(in_dim),
                    nn.Linear(in_dim, 48),
                    nn.GELU(),
                    nn.Dropout(0.20),
                    nn.Linear(48, 24),
                    nn.GELU(),
                    nn.Dropout(0.15),
                    nn.Linear(24, 1),
                )

            def forward(self, z: Any) -> Any:
                return self.net(torch.clamp(z, -self.z_clip, self.z_clip)).squeeze(-1)

        _OrthBTv7MLP.__name__ = "OrthBTv7MLP"
        _OrthBTv7MLP.__qualname__ = "OrthBTv7MLP"
        OrthBTv7MLP = _OrthBTv7MLP
    return torch


def _ensure_fast_mosqito() -> None:
    """No-op hook retained for optional MOSQITO acceleration."""


def _lufs_normalize(x: np.ndarray, sr: int = SR, target_lufs: float = -14.0) -> np.ndarray:
    """Loudness-normalize stereo audio to target_lufs with gentle peak safety (no hard clip)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    meter = pyln.Meter(sr)
    try:
        lufs = float(meter.integrated_loudness(arr))
    except Exception:
        lufs = -70.0
    if not np.isfinite(lufs) or lufs < -65.0:
        rms = float(np.sqrt(np.mean(arr**2) + 1e-12))
        if rms < 1e-7:
            return arr.astype(np.float32)
        gain = (10.0 ** (target_lufs / 20.0)) / rms
    else:
        gain = 10.0 ** ((target_lufs - lufs) / 20.0)
    y = arr * gain
    pk = float(np.max(np.abs(y)))
    if pk > 0.99:
        y = y * (0.99 / pk)
    return y.astype(np.float32)


def _flat_top_clip_pct(x: np.ndarray) -> float:
    """Detect pre-attenuated hard clipping via >=3-sample flat runs within 0.1 dB of p99.99."""
    worst = 0.0
    for c in range(x.shape[1]):
        ch = x[:, c].astype(np.float64)
        a = np.abs(ch)
        ceil = float(np.percentile(a, 99.99))
        if ceil < 1e-4:
            continue
        thresh = ceil * (10.0 ** (-0.1 / 20.0))
        near = a >= thresh
        slope_flat = np.abs(np.diff(ch, prepend=ch[0])) < (0.005 * ceil)
        hit = near & slope_flat
        run3 = hit & np.roll(hit, 1) & np.roll(hit, -1)
        run3[0] = False
        run3[-1] = False
        worst = max(worst, 100.0 * float(np.mean(run3)))
    return round(worst, 5)


def _attack_decay_asymmetry(x: np.ndarray, sr: int = SR) -> float:
    """STFT log-energy temporal asymmetry p98(dE+)/p98(-dE-): >1.25 forward, <0.80 reversed."""
    mono = 0.5 * (x[:, 0] + x[:, 1]).astype(np.float64)
    f, _, Z = sig.stft(mono, fs=sr, nperseg=512, noverlap=384)
    m = (f >= 150.0) & (f <= 12000.0)
    log_mag = np.log1p(10.0 * np.abs(Z[m, :]))
    e = np.mean(log_mag, axis=0)
    de = np.diff(e)
    pos = de[de > 0]
    neg = -de[de < 0]
    if len(pos) < 10 or len(neg) < 10:
        return 1.0
    return round(float(np.percentile(pos, 98) / (np.percentile(neg, 98) + 1e-9)), 4)


def _whistle_1_12_oct(x: np.ndarray, sr: int = SR) -> tuple[float, float]:
    """1/12-octave narrowband resonance prominence above linear log-f baseline (1-14.5 kHz)."""
    x64 = x.astype(np.float64)
    nperseg = min(16384, max(2048, len(x64) // 2))
    f, pL = sig.welch(x64[:, 0], fs=sr, nperseg=nperseg)
    _, pR = sig.welch(x64[:, 1], fs=sr, nperseg=nperseg)
    p = 0.5 * (pL + pR)
    edges = 1000.0 * (2.0 ** (np.arange(0, 50) / 12.0))
    edges = edges[edges <= 14500.0]
    b_db = []
    centers = []
    for i in range(len(edges) - 1):
        m = (f >= edges[i]) & (f < edges[i + 1])
        if np.any(m):
            b_db.append(10.0 * math.log10(float(np.mean(p[m])) + 1e-18))
            centers.append(0.5 * (edges[i] + edges[i + 1]))
    b_arr = np.array(b_db, dtype=np.float64)
    best_prom, best_hz = 0.0, 0.0
    for i in range(len(b_arr)):
        idx = np.array([j for j in range(max(0, i - 6), min(len(b_arr), i + 7)) if abs(j - i) >= 3])
        if len(idx) < 4:
            continue
        coef = np.polyfit(idx, b_arr[idx], 1)
        base = coef[0] * i + coef[1]
        pr = float(b_arr[i] - base)
        if pr > best_prom:
            best_prom, best_hz = pr, float(centers[i])
    return round(best_prom, 3), round(best_hz, 1)


def _comb_cepstrum_ratio(x: np.ndarray, sr: int = SR) -> float:
    """Cepstral periodicity peak-to-median ratio in quefrency 1.5-15 ms (catches comb phasing)."""
    x64 = x.astype(np.float64)
    nperseg = min(16384, max(2048, len(x64) // 2))
    f, pL = sig.welch(x64[:, 0], fs=sr, nperseg=nperseg)
    _, pR = sig.welch(x64[:, 1], fs=sr, nperseg=nperseg)
    p = 0.5 * (pL + pR)
    m = (f >= 200.0) & (f <= 10000.0)
    lp = np.log(p[m] + 1e-18)
    if len(lp) < 128:
        return 1.0
    lp = lp - sig.medfilt(lp, kernel_size=65)
    cep = np.abs(np.fft.rfft(lp * np.hanning(len(lp))))
    df = float(f[1] - f[0])
    q_ms = np.arange(len(cep)) / (len(lp) * df) * 1000.0
    qm = (q_ms >= 1.5) & (q_ms <= 15.0)
    if not np.any(qm):
        return 1.0
    return round(float(np.max(cep[qm]) / (np.median(cep[qm]) + 1e-9)), 3)


def _pumping_1_6hz(x: np.ndarray, sr: int = SR) -> tuple[float, float]:
    """1-6 Hz broadband envelope pumping PSD peak & peak-to-median ratio."""
    mono = 0.5 * (x[:, 0] + x[:, 1]).astype(np.float64)
    win = max(1, int(0.020 * sr))
    nf = len(mono) // win
    if nf < 64:
        return 0.0, 1.0
    env = np.sqrt(np.mean(mono[: nf * win].reshape(nf, win) ** 2, axis=1) + 1e-12)
    env_db = 20.0 * np.log10(np.maximum(env, 1e-5))
    env_db = env_db - np.mean(env_db)
    f, P = sig.welch(env_db, fs=50.0, nperseg=min(512, len(env_db)))
    m = (f >= 1.0) & (f <= 6.0)
    m_bg = (f >= 0.5) & (f <= 12.0)
    peak = float(np.max(P[m])) if np.any(m) else 0.0
    med = float(np.median(P[m_bg]) + 1e-9) if np.any(m_bg) else 1.0
    return round(peak, 3), round(peak / med, 2)


def _bass_di_amp_phase_250hz(
    bass_amp: np.ndarray, bass_di: np.ndarray, sr: int = SR
) -> dict[str, Any]:
    """4th-order zero-phase <250 Hz cross-correlation between Bass Amp and Bass DI."""
    a = 0.5 * (bass_amp[:, 0] + bass_amp[:, 1]).astype(np.float64)
    d = 0.5 * (bass_di[:, 0] + bass_di[:, 1]).astype(np.float64)
    n = min(len(a), len(d))
    a, d = a[:n], d[:n]
    sos = sig.butter(4, 250.0, btype="low", fs=sr, output="sos")
    a_lp = sig.sosfiltfilt(sos, a)
    d_lp = sig.sosfiltfilt(sos, d)
    na = float(np.sqrt(np.sum(a_lp**2)) + 1e-12)
    nd = float(np.sqrt(np.sum(d_lp**2)) + 1e-12)
    max_lag = int(round(0.010 * sr))
    nfft = 1 << (2 * n - 1).bit_length()
    cc = np.fft.irfft(np.fft.rfft(a_lp, nfft) * np.conj(np.fft.rfft(d_lp, nfft)), nfft)
    wcc = np.concatenate([cc[-max_lag:], cc[: max_lag + 1]]) / (na * nd)
    zero_corr = float(wcc[max_lag])
    bi = int(np.argmax(np.abs(wcc)))
    peak_lag_ms = (bi - max_lag) * 1000.0 / sr
    peak_corr = float(wcc[bi])
    rms_sum = math.sqrt(float(np.mean((a_lp + d_lp) ** 2)) + 1e-15)
    rms_dif = math.sqrt(float(np.mean((a_lp - d_lp) ** 2)) + 1e-15)
    pol_adv_db = 20.0 * math.log10(rms_sum / rms_dif)
    return {
        "zero_lag_corr_250hz": round(zero_corr, 4),
        "peak_corr_250hz": round(peak_corr, 4),
        "peak_lag_ms": round(peak_lag_ms, 3),
        "polarity_adv_db": round(pol_adv_db, 3),
    }


def _erb_scale_edges(n_bands: int = 32, f_lo: float = 40.0, f_hi: float = 16000.0) -> np.ndarray:
    """Moore & Glasberg (1983) ERB-rate spaced band edges."""

    def hz_to_erb(f):
        return 21.4 * np.log10(1.0 + 0.00437 * f)

    def erb_to_hz(e):
        return (10.0 ** (e / 21.4) - 1.0) / 0.00437

    erbs = np.linspace(hz_to_erb(f_lo), hz_to_erb(f_hi), n_bands + 1)
    return erb_to_hz(erbs)


def compute_master_key(master_f32: np.ndarray, sr: int = SR) -> str:
    """Compute full content-addressed blake2b key for stereo float32 audio + shape + sr + version."""
    arr = np.ascontiguousarray(master_f32, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    h = hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest()
    return f"v{V2_CACHE_VERSION}:{arr.shape[0]}x{arr.shape[1]}:{int(sr)}:{h}"


def _safe_cache_stem(mkey: str) -> str:
    return mkey.replace(":", "_")


def _safe_pickle_load(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def _compute_9band_and_ms5(
    x: np.ndarray, sr: int = SR
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute true-stereo energy 9-band spectral profile & 5-band Side-Mid width (dB)."""
    x64 = x.astype(np.float64)
    nperseg = min(8192, max(1024, len(x64) // 4))
    f, pL = sig.welch(x64[:, 0], fs=sr, nperseg=nperseg)
    _, pR = sig.welch(x64[:, 1], fs=sr, nperseg=nperseg)
    p_tot = 0.5 * (pL + pR)
    full_e = float(np.sum(p_tot[(f >= 20.0) & (f <= 18000.0)]) + 1e-18)
    b9: dict[str, float] = {}
    for name, flo, fhi in BANDS_9:
        m = (f >= flo) & (f < fhi)
        e = float(np.sum(p_tot[m])) if np.any(m) else 1e-18
        b9[name] = round(10.0 * math.log10(max(e, 1e-18) / full_e), 3)

    mid = 0.5 * (x64[:, 0] + x64[:, 1])
    side = 0.5 * (x64[:, 0] - x64[:, 1])
    _, pM = sig.welch(mid, fs=sr, nperseg=nperseg)
    _, pS = sig.welch(side, fs=sr, nperseg=nperseg)
    ms5: dict[str, float] = {}
    for name, flo, fhi in MS_BANDS_5:
        m = (f >= flo) & (f < fhi)
        em = float(np.sum(pM[m])) if np.any(m) else 1e-18
        es = float(np.sum(pS[m])) if np.any(m) else 1e-18
        ms5[name] = round(10.0 * math.log10(max(es, 1e-18) / max(em, 1e-18)), 3)
    return b9, ms5


def _median_1s_crest_db(x: np.ndarray, sr: int = SR) -> float:
    """Compute median 1-second mono crest factor in dB."""
    mono = 0.5 * (x[:, 0] + x[:, 1]).astype(np.float64)
    win = sr
    hop = max(1, sr // 2)
    vals = []
    for off in range(0, max(1, len(mono) - win + 1), hop):
        seg = mono[off : off + win]
        rms = math.sqrt(float(np.mean(seg**2)) + 1e-15)
        pk = float(np.max(np.abs(seg)) + 1e-15)
        if rms > 1e-5:
            vals.append(20.0 * math.log10(pk / rms))
    return round(float(np.median(vals)), 3) if vals else 0.0


def compute_punch_and_erb_mps(x: np.ndarray, sr: int = SR) -> dict[str, float]:
    """Compute Perceptual Punch + 4-32 Hz ERB Modulation Power Spectrum."""
    mono = 0.5 * (x[:, 0] + x[:, 1]).astype(np.float64)
    f, _, Z = sig.stft(mono, fs=sr, nperseg=1024, noverlap=768)
    fs_env = sr / 256.0
    mag = np.abs(Z)
    edges = np.geomspace(200.0, 8000.0, 21)
    mps_vals = []
    for i in range(20):
        m = (f >= edges[i]) & (f < edges[i + 1])
        if not np.any(m):
            continue
        env = np.sqrt(np.mean(mag[m, :] ** 2, axis=0) + 1e-12)
        env_n = env / (np.mean(env) + 1e-9)
        fm, Pm = sig.welch(env_n - 1.0, fs=fs_env, nperseg=min(256, len(env_n)))
        mps_vals.append(float(np.sum(Pm[(fm >= 4.0) & (fm <= 32.0)])))
    mps_4_32 = float(np.mean(mps_vals)) if mps_vals else 0.0

    def _band_punch(flo: float, fhi: float) -> float:
        m = (f >= flo) & (f <= fhi)
        if not np.any(m):
            return 0.0
        e = np.sqrt(np.mean(mag[m, :] ** 2, axis=0) + 1e-12)
        edb = 20.0 * np.log10(e + 1e-7)
        k = np.ones(35, dtype=np.float64) / 35.0
        slow = np.convolve(edb, k, mode="same")
        return float(np.percentile(edb - slow, 95))

    punch_lo = _band_punch(60.0, 250.0)
    punch_hi = _band_punch(1000.0, 5000.0)
    punch_fl = 0.55 * punch_lo + 0.45 * punch_hi
    return {
        "fenton_lee_punch_db": round(punch_fl, 3),
        "punch_low_60_250_db": round(punch_lo, 3),
        "punch_snap_1k_5k_db": round(punch_hi, 3),
        "erb_mps_4_32hz": round(mps_4_32, 5),
    }
