"""Pure-DSP playback translation filters & stress metrics (zero PyTorch, zero Bucket-3 imports).

Provides exact RBJ biquad helpers (`_peaking_sos`, `_low_shelf_sos`, `_high_shelf_sos`),
the 4 physical playback transfer functions (`studio_flat`, `phone_mono`, `car_cabin`,
`earbuds_harman`), and pure spectral/loudness helper functions.
"""

from __future__ import annotations

import math

import numpy as np
import pyloudnorm as pyln
from scipy import signal

DEFAULT_SR = 44100
SYSTEMS = ("studio_flat", "phone_mono", "car_cabin", "earbuds_harman")


def _peaking_sos(freq_hz: float, gain_db: float, q: float, sr: int = DEFAULT_SR) -> np.ndarray:
    """Exact RBJ peaking EQ biquad returned as a (1, 6) SOS array."""
    amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2.0 * q)
    b0, b1, b2 = 1.0 + alpha * amp, -2.0 * cw, 1.0 - alpha * amp
    a0, a1, a2 = 1.0 + alpha / amp, -2.0 * cw, 1.0 - alpha / amp
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _low_shelf_sos(
    freq_hz: float, gain_db: float, q: float = 0.707, sr: int = DEFAULT_SR
) -> np.ndarray:
    """Exact RBJ low-shelf EQ biquad returned as a (1, 6) SOS array."""
    amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2.0 * q)
    t_sa = 2.0 * math.sqrt(amp) * alpha
    b0 = amp * ((amp + 1.0) - (amp - 1.0) * cw + t_sa)
    b1 = 2.0 * amp * ((amp - 1.0) - (amp + 1.0) * cw)
    b2 = amp * ((amp + 1.0) - (amp - 1.0) * cw - t_sa)
    a0 = (amp + 1.0) + (amp - 1.0) * cw + t_sa
    a1 = -2.0 * ((amp - 1.0) + (amp + 1.0) * cw)
    a2 = (amp + 1.0) + (amp - 1.0) * cw - t_sa
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _high_shelf_sos(
    freq_hz: float, gain_db: float, q: float = 0.707, sr: int = DEFAULT_SR
) -> np.ndarray:
    """Exact RBJ high-shelf EQ biquad returned as a (1, 6) SOS array."""
    amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2.0 * q)
    t_sa = 2.0 * math.sqrt(amp) * alpha
    b0 = amp * ((amp + 1.0) + (amp - 1.0) * cw + t_sa)
    b1 = -2.0 * amp * ((amp - 1.0) + (amp + 1.0) * cw)
    b2 = amp * ((amp + 1.0) + (amp - 1.0) * cw - t_sa)
    a0 = (amp + 1.0) - (amp - 1.0) * cw + t_sa
    a1 = 2.0 * ((amp - 1.0) - (amp + 1.0) * cw)
    a2 = (amp + 1.0) - (amp - 1.0) * cw - t_sa
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


# Public aliases alongside legacy underscore names
peaking_sos = _peaking_sos
low_shelf_sos = _low_shelf_sos
high_shelf_sos = _high_shelf_sos


def apply_playback_system(audio: np.ndarray, system: str, sr: int = DEFAULT_SR) -> np.ndarray:
    """Apply exact physical playback transfer function to stereo audio (N, 2)."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)

    if system == "studio_flat":
        return x.astype(np.float32)

    if system == "phone_mono":
        # Mono sum + 24 dB/oct HPF @ 260 Hz + 12 dB/oct LPF @ 5.2 kHz + +2.5 dB @ 2.2 kHz Q=1.4
        mono = 0.5 * (x[:, 0] + x[:, 1])
        y = signal.sosfilt(signal.butter(4, 260.0, btype="high", fs=sr, output="sos"), mono)
        y = signal.sosfilt(signal.butter(2, 5200.0, btype="low", fs=sr, output="sos"), y)
        y = signal.sosfilt(_peaking_sos(2200.0, 2.5, q=1.4, sr=sr), y)
        return np.stack([y, y], axis=1).astype(np.float32)

    if system == "car_cabin":
        # Stereo + +5.5 dB @ 65 Hz Q=1.1 + -2.0 dB high-shelf @ 7 kHz
        y = signal.sosfilt(_peaking_sos(65.0, 5.5, q=1.1, sr=sr), x, axis=0)
        y = signal.sosfilt(_high_shelf_sos(7000.0, -2.0, q=0.707, sr=sr), y, axis=0)
        return y.astype(np.float32)

    if system == "earbuds_harman":
        # Stereo + +2.5 dB sub shelf @ 60 Hz + +3.0 dB presence/fatigue peak @ 4.2 kHz Q=1.2
        y = signal.sosfilt(_low_shelf_sos(60.0, 2.5, q=0.707, sr=sr), x, axis=0)
        y = signal.sosfilt(_peaking_sos(4200.0, 3.0, q=1.2, sr=sr), y, axis=0)
        return y.astype(np.float32)

    raise ValueError(f"Unknown playback system: {system}")


def safe_lufs(meter: pyln.Meter, x: np.ndarray, sr: int = DEFAULT_SR) -> float:
    """Measure integrated LUFS safely, returning -70.0 for short or non-finite inputs."""
    if len(x) < sr:
        return -70.0
    val = float(meter.integrated_loudness(x))
    return round(val, 2) if np.isfinite(val) else -70.0


def welch_psd_mono(x: np.ndarray, sr: int = DEFAULT_SR) -> tuple[np.ndarray, np.ndarray]:
    """Compute Welch PSD on mono sum of input audio."""
    mono = (
        0.5 * (x[:, 0].astype(np.float64) + x[:, 1].astype(np.float64))
        if x.ndim == 2
        else x.astype(np.float64)
    )
    freqs, psd = signal.welch(mono, fs=sr, nperseg=8192, noverlap=4096)
    return freqs, np.maximum(psd, 1e-24)


def band_db(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> float:
    """Integrate PSD over [lo, hi) Hz and return power in dB."""
    mask = (freqs >= lo) & (freqs < hi)
    if not np.any(mask):
        return -120.0
    if hasattr(np, "trapezoid"):
        power = float(np.trapezoid(psd[mask], freqs[mask]))
    else:
        power = float(np.trapz(psd[mask], freqs[mask]))  # type: ignore[attr-defined]
    return 10.0 * math.log10(max(power, 1e-24))


def midrange_band_profile(x: np.ndarray, sr: int = DEFAULT_SR) -> np.ndarray:
    """Normalized 6-band midrange profile (250 Hz - 5.2 kHz) for phone_mono spectral RMSE."""
    bands = ((250, 400), (400, 700), (700, 1200), (1200, 2200), (2200, 3600), (3600, 5200))
    freqs, psd = welch_psd_mono(x, sr)
    vals = np.array([band_db(freqs, psd, lo, hi) for lo, hi in bands], dtype=np.float64)
    return vals - float(np.mean(vals))


def spectral_sharpness_centroid(x: np.ndarray, sr: int = DEFAULT_SR) -> tuple[float, float]:
    """Compute perceptual sharpness proxy (Zwicker-inspired HF weighting) + centroid Hz."""
    freqs, psd = welch_psd_mono(x, sr)
    mask = (freqs >= 40.0) & (freqs <= 16000.0)
    f = freqs[mask]
    p = psd[mask]
    tot = float(np.sum(p)) + 1e-24
    centroid = float(np.sum(f * p) / tot)
    z = 13.0 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500.0) ** 2)
    g = np.where(z <= 15.8, 1.0, 0.066 * np.exp(0.171 * z))
    mag = np.sqrt(p)
    sharpness = float(0.11 * np.sum(mag * g * z) / (np.sum(mag) + 1e-24))
    return round(sharpness, 3), round(centroid, 1)


def normalize_to_lufs(x: np.ndarray, meter: pyln.Meter, target_lufs: float = -14.0) -> np.ndarray:
    """Gain-normalize audio to target LUFS with simple 0.99 sample-peak ceiling guard."""
    lu = float(meter.integrated_loudness(x))
    if not np.isfinite(lu) or lu < -65.0:
        return x.astype(np.float32)
    gain = 10.0 ** ((target_lufs - lu) / 20.0)
    y = x * gain
    pk = float(np.max(np.abs(y)))
    if pk > 0.99:
        y = y * (0.99 / pk)
    return y.astype(np.float32)
