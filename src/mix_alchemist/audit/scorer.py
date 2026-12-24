"""Reference-aware audio mix/master scorer & stem acoustic cross-correlator.

Implements:
- Multi-format audio loading (WAV/24-bit/32-bit/FLAC/MP3 via scipy + ffmpeg fallback)
- ITU-R BS.1770-4 Integrated LUFS, Short-Term LUFS, EBU R128 LRA
- 4x oversampled True Peak (dBTP), Sample Peak, Crest Factor / PLR
- 7-band spectral balance, spectral tilt & reference spectral distance (vs e.g. ref_a.flac)
- Low-end (<150 Hz) mono correlation, full-band correlation, L/R balance, Mid/Side ratio
- Stem-level phase/sample-delay alignment (e.g. Bass DI vs Bass Amp) & pairwise frequency masking
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import shutil
import subprocess
import threading
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal
from scipy.io import wavfile
from scipy.io.wavfile import WavFileWarning

_METRICS_CACHE_DIR = Path(__file__).resolve().parent / ".rpp_cache"
_METRICS_CACHE_VERSION = 1
_TEMP_PATH_PREFIXES = ("/tmp/", "/private/tmp/", "/var/folders/", "/private/var/folders/")
_REF_METRICS_MEM_CACHE: dict[tuple[str, int, int, int], dict[str, Any]] = {}
_REF_METRICS_LOCK = threading.Lock()

SPECTRAL_BANDS: list[tuple[str, float, float]] = [
    ("Sub", 20.0, 60.0),
    ("Bass", 60.0, 150.0),
    ("LowMid", 150.0, 400.0),
    ("Mid", 400.0, 1200.0),
    ("HiMid", 1200.0, 4000.0),
    ("Presence", 4000.0, 8000.0),
    ("Air", 8000.0, 16000.0),
]

MASKING_ZONES: list[tuple[str, float, float]] = [
    ("Sub/Low (40-150Hz)", 40.0, 150.0),
    ("LowMid Mud (150-450Hz)", 150.0, 450.0),
    ("UpperMid Bite (0.8-3.5kHz)", 800.0, 3500.0),
    ("Air/Fizz (5-14kHz)", 5000.0, 14000.0),
]


def load_audio(audio_path: str | Path, target_sr: int = 44100) -> tuple[np.ndarray, int]:
    """Load any audio file (WAV/FLAC/MP3/AIFF) into float32 stereo array shape (N, 2) in [-1, 1]."""
    p = Path(audio_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(p)

    # Fast native scipy path for standard 16-bit/32-bit WAV matching target_sr
    if p.suffix.lower() in (".wav", ".wave"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", WavFileWarning)
                sr, data = wavfile.read(str(p))
            if sr == target_sr and data.dtype in (np.int16, np.int32, np.float32, np.float64):
                if data.dtype == np.int16:
                    x = data.astype(np.float32) / 32768.0
                elif data.dtype == np.int32:
                    x = data.astype(np.float32) / 2147483648.0
                else:
                    x = data.astype(np.float32)
                if x.ndim == 1:
                    x = np.stack([x, x], axis=1)
                elif x.shape[1] > 2:
                    x = x[:, :2]
                return x, sr
        except Exception:
            pass  # Fall through to ffmpeg (handles 24-bit WAV, RF64, non-standard headers)

    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    if not Path(ffmpeg).exists():
        raise RuntimeError(f"ffmpeg not found; needed to decode {p.name}")
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(p),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "2",
        "-ar",
        str(target_sr),
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    n_frames = len(raw) // 2
    if n_frames == 0:
        raise ValueError(f"Decoded 0 audio frames from {p}")
    return raw[: n_frames * 2].reshape(n_frames, 2).copy(), target_sr


def _k_weighting_filters(
    sr: int,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Compute exact ITU-R BS.1770-4 Stage 1 (pre-filter shelf) & Stage 2 (RLB HPF) biquads for sr."""
    # Stage 1: +4 dB high-shelf at 1681.97445 Hz, Q = 0.7071752369554196
    f0 = 1681.974450955533
    G = 3.999843853973347
    Q = 0.7071752369554196
    K = math.tan(math.pi * f0 / sr)
    Vh = 10.0 ** (G / 20.0)
    Vb = Vh**0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    b1 = np.array(
        [(Vh + Vb * K / Q + K * K) / a0, 2.0 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0],
        dtype=np.float64,
    )
    a1 = np.array([1.0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0], dtype=np.float64)

    # Stage 2: RLB 2nd-order high-pass at 38.13547 Hz, Q = 0.5003270373238773
    f0_2 = 38.13547087602444
    Q_2 = 0.5003270373238773
    K2 = math.tan(math.pi * f0_2 / sr)
    a0_2 = 1.0 + K2 / Q_2 + K2 * K2
    b2 = np.array([1.0, -2.0, 1.0], dtype=np.float64) / a0_2
    a2 = np.array(
        [1.0, 2.0 * (K2 * K2 - 1.0) / a0_2, (1.0 - K2 / Q_2 + K2 * K2) / a0_2], dtype=np.float64
    )
    return (b1, a1), (b2, a2)


def _compute_bs1770(x: np.ndarray, sr: int) -> dict[str, float]:
    """Compute ITU-R BS.1770-4 Integrated LUFS, Short-Term p95/max LUFS, and EBU R128 LRA (chunked low-RAM)."""
    (b1, a1), (b2, a2) = _k_weighting_filters(sr)
    n = len(x)
    sq = np.empty(n, dtype=np.float64)
    zi1 = np.zeros((max(len(a1), len(b1)) - 1, 2), dtype=np.float64)
    zi2 = np.zeros((max(len(a2), len(b2)) - 1, 2), dtype=np.float64)
    chunk = 480000
    for off in range(0, n, chunk):
        end = min(n, off + chunk)
        seg = x[off:end].astype(np.float64, copy=False)
        y1, zi1 = signal.lfilter(b1, a1, seg, axis=0, zi=zi1)
        y2, zi2 = signal.lfilter(b2, a2, y1, axis=0, zi=zi2)
        sq[off:end] = y2[:, 0] * y2[:, 0] + y2[:, 1] * y2[:, 1]

    # 400 ms momentary blocks with 75% overlap (100 ms hop) for Integrated LUFS
    win400 = max(1, int(round(0.4 * sr)))
    hop100 = max(1, int(round(0.1 * sr)))
    if len(sq) < win400:
        ms = max(float(np.mean(sq)), 1e-12)
        lufs = -0.691 + 10.0 * math.log10(ms)
        return {
            "integrated_lufs": round(lufs, 2),
            "short_term_p95_lufs": round(lufs, 2),
            "short_term_max_lufs": round(lufs, 2),
            "lra_lu": 0.0,
        }

    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(sq, out=csum[1:])
    starts = np.arange(0, len(sq) - win400 + 1, hop100)
    z400 = (csum[starts + win400] - csum[starts]) / win400
    l400 = -0.691 + 10.0 * np.log10(np.maximum(z400, 1e-12))

    # Absolute gate: -70 LUFS
    g1 = z400[l400 > -70.0]
    if len(g1) == 0:
        return {
            "integrated_lufs": -70.0,
            "short_term_p95_lufs": -70.0,
            "short_term_max_lufs": -70.0,
            "lra_lu": 0.0,
        }
    l_abs = -0.691 + 10.0 * math.log10(float(np.mean(g1)))
    # Relative gate: l_abs - 10 LU
    g2 = z400[l400 > (l_abs - 10.0)]
    integ = -0.691 + 10.0 * math.log10(float(np.mean(g2))) if len(g2) else l_abs

    # 3s short-term loudness (100ms hop) + EBU R128 LRA
    win3s = max(1, int(round(3.0 * sr)))
    if len(sq) >= win3s:
        s3 = np.arange(0, len(sq) - win3s + 1, hop100)
        z3 = (csum[s3 + win3s] - csum[s3]) / win3s
        l3 = -0.691 + 10.0 * np.log10(np.maximum(z3, 1e-12))
        st_max = float(np.max(l3))
        l3_abs = l3[l3 > -70.0]
        if len(l3_abs):
            l3_mean = -0.691 + 10.0 * math.log10(float(np.mean(z3[l3 > -70.0])))
            l3_rel = l3[l3 > (l3_mean - 20.0)]
            if len(l3_rel) >= 2:
                st_p95 = float(np.percentile(l3_rel, 95))
                lra = float(np.percentile(l3_rel, 95) - np.percentile(l3_rel, 10))
            else:
                st_p95, lra = st_max, 0.0
        else:
            st_p95, lra = -70.0, 0.0
    else:
        st_p95, st_max, lra = integ, integ, 0.0

    return {
        "integrated_lufs": round(integ, 2),
        "short_term_p95_lufs": round(st_p95, 2),
        "short_term_max_lufs": round(st_max, 2),
        "lra_lu": round(lra, 2),
    }


def _compute_true_peak_dbtp(x: np.ndarray) -> float:
    """4x oversampled True Peak in dBTP (processed in overlap-padded chunks for low peak RAM)."""
    peak = float(np.max(np.abs(x)))
    chunk, pad = 262144, 64
    n = len(x)
    for off in range(0, n, chunk):
        end = min(n, off + chunk)
        if float(np.max(np.abs(x[off:end]))) < peak * 0.7:
            continue  # Cannot exceed current true peak
        p0, p1 = max(0, off - pad), min(n, end + pad)
        up = signal.resample_poly(x[p0:p1], 4, 1, axis=0)
        tp = float(np.max(np.abs(up[4 * (off - p0) : 4 * (end - p0)])))
        if tp > peak:
            peak = tp
    return round(20.0 * math.log10(max(peak, 1e-9)), 2)


def _compute_spectral_profile(x: np.ndarray, sr: int) -> dict[str, Any]:
    """Compute RMS-normalized 7-band spectral balance (dB), tilt (dB/oct), and centroid (Hz) (chunked low-RAM)."""
    n = len(x)
    nperseg = min(8192, max(1024, n // 4))
    chunk = max(nperseg * 32, 480000)  # ~10s chunks -> <20 MiB RAM vs ~2.5 GiB all-at-once welch
    if n <= chunk:
        mono = 0.5 * (x[:, 0] + x[:, 1])
        freqs, psd = signal.welch(mono, fs=sr, nperseg=nperseg, scaling="spectrum")
    else:
        psd_acc = None
        w_acc = 0.0
        freqs = None
        for off in range(0, n, chunk):
            end = min(n, off + chunk)
            if end - off < nperseg:
                break
            seg = x[off:end]
            mono = 0.5 * (seg[:, 0] + seg[:, 1])
            f_c, p_c = signal.welch(mono, fs=sr, nperseg=nperseg, scaling="spectrum")
            w = float(end - off)
            if psd_acc is None:
                freqs = f_c
                psd_acc = p_c * w
            else:
                psd_acc += p_c * w
            w_acc += w
        assert psd_acc is not None
        psd = psd_acc / max(w_acc, 1.0)
    total_pow = max(float(np.sum(psd)), 1e-18)

    bands_db: dict[str, float] = {}
    band_centers: list[float] = []
    band_vals: list[float] = []
    for name, flo, fhi in SPECTRAL_BANDS:
        mask = (freqs >= flo) & (freqs < fhi)
        bp = float(np.sum(psd[mask])) if np.any(mask) else 1e-18
        db_rel = round(10.0 * math.log10(max(bp / total_pow, 1e-12)), 2)
        bands_db[name] = db_rel
        if flo >= 60.0 and fhi <= 16000.0:
            band_centers.append(math.log2(math.sqrt(flo * fhi)))
            band_vals.append(db_rel)

    # Spectral tilt (dB per octave across 60 Hz - 16 kHz)
    slope = float(np.polyfit(band_centers, band_vals, 1)[0]) if len(band_centers) >= 2 else 0.0

    # Spectral centroid (Hz)
    mask_aud = (freqs >= 20.0) & (freqs <= 20000.0)
    aud_p = max(float(np.sum(psd[mask_aud])), 1e-18)
    centroid = float(np.sum(freqs[mask_aud] * psd[mask_aud]) / aud_p)

    return {
        "bands_db": bands_db,
        "tilt_db_per_oct": round(slope, 2),
        "centroid_hz": round(centroid, 1),
    }


def _compute_stereo_metrics(x: np.ndarray, sr: int) -> dict[str, float]:
    """Compute full-band correlation, <150 Hz low-end mono correlation, L/R balance & M/S ratio (chunked)."""
    sos = signal.butter(4, 150.0, btype="low", fs=sr, output="sos")
    zi_l = np.zeros((sos.shape[0], 2), dtype=np.float64)
    zi_r = np.zeros((sos.shape[0], 2), dtype=np.float64)
    sum_ll = 0.0
    sum_rr = 0.0
    sum_lr = 0.0
    sum_mm = 0.0
    sum_ss = 0.0
    lo_ll = 0.0
    lo_rr = 0.0
    lo_lr = 0.0
    n = len(x)
    chunk = 480000
    for off in range(0, n, chunk):
        end = min(n, off + chunk)
        left = x[off:end, 0].astype(np.float64, copy=False)
        right = x[off:end, 1].astype(np.float64, copy=False)
        sll = float(np.dot(left, left))
        srr = float(np.dot(right, right))
        slr = float(np.dot(left, right))
        sum_ll += sll
        sum_rr += srr
        sum_lr += slr
        # Exact algebra: |0.5*(l+r)|^2 = 0.25*(l^2 + r^2 + 2lr), |0.5*(l-r)|^2 = 0.25*(l^2 + r^2 - 2lr)
        sum_mm += 0.25 * (sll + srr + 2.0 * slr)
        sum_ss += 0.25 * (sll + srr - 2.0 * slr)
        l_lo, zi_l = signal.sosfilt(sos, left, zi=zi_l)
        r_lo, zi_r = signal.sosfilt(sos, right, zi=zi_r)
        lo_ll += float(np.dot(l_lo, l_lo))
        lo_rr += float(np.dot(r_lo, r_lo))
        lo_lr += float(np.dot(l_lo, r_lo))

    rms_l = math.sqrt(max(sum_ll / max(n, 1), 1e-18))
    rms_r = math.sqrt(max(sum_rr / max(n, 1), 1e-18))
    lr_bal = round(20.0 * math.log10(rms_l / rms_r), 2)
    denom = math.sqrt(max(sum_ll * sum_rr, 1e-18))
    corr_full = round(float(sum_lr / denom), 3)
    rms_m = math.sqrt(max(sum_mm / max(n, 1), 1e-18))
    rms_s = math.sqrt(max(sum_ss / max(n, 1), 1e-18))
    ms_ratio = round(20.0 * math.log10(rms_s / rms_m), 2)
    d_lo = math.sqrt(max(lo_ll * lo_rr, 1e-18))
    corr_lo = round(float(lo_lr / d_lo), 3)

    return {
        "corr_full": corr_full,
        "corr_sub_150hz": corr_lo,
        "lr_balance_db": lr_bal,
        "ms_ratio_db": ms_ratio,
    }


def _compute_transient_punch(x: np.ndarray, sr: int) -> float:
    """Measure transient punch (p95 fast-5ms vs slow-150ms RMS envelope contrast in dB, chunked)."""
    hop = max(1, int(round(0.005 * sr)))
    n_hops = len(x) // hop
    if n_hops < 40:
        return 0.0
    fast = np.empty(n_hops, dtype=np.float64)
    hops_per_chunk = max(1, 480000 // hop)
    for h0 in range(0, n_hops, hops_per_chunk):
        h1 = min(n_hops, h0 + hops_per_chunk)
        seg = x[h0 * hop : h1 * hop].astype(np.float64, copy=False)
        msq = 0.5 * (seg[:, 0] * seg[:, 0] + seg[:, 1] * seg[:, 1])
        fast[h0:h1] = msq.reshape(h1 - h0, hop).mean(axis=1)
    k = np.ones(30, dtype=np.float64) / 30.0  # 150 ms
    slow = np.convolve(fast, k, mode="same")
    active = slow > (np.max(slow) * 1e-3)
    if not np.any(active):
        return 0.0
    ratio_db = 10.0 * np.log10(np.maximum(fast[active], 1e-12) / np.maximum(slow[active], 1e-12))
    return round(float(np.percentile(ratio_db, 95)), 2)


def _is_temp_path(p: Path) -> bool:
    return str(p).startswith(_TEMP_PATH_PREFIXES)


def _metrics_cache_path(p: Path, st: os.stat_result, target_sr: int) -> Path:
    key = json.dumps(
        [str(p), int(st.st_mtime_ns), int(st.st_size), _METRICS_CACHE_VERSION, int(target_sr)]
    )
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
    return _METRICS_CACHE_DIR / f"ref_metrics_{digest}.json"


def analyze_audio_array(
    audio: np.ndarray,
    sr: int = 44100,
    name: str = "<memory>",
    file_label: str | None = None,
) -> dict[str, Any]:
    """Compute complete objective mix/master metrics directly from an in-memory audio array."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    elif x.ndim != 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {x.shape}")
    elif x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    elif x.shape[1] > 2:
        x = x[:, :2]
    if len(x) == 0:
        raise ValueError(f"Empty audio array for {name}")

    sr_i = int(sr)
    dur_s = round(len(x) / float(sr_i), 2)
    sample_peak = float(np.max(np.abs(x)))
    sample_peak_dbfs = round(20.0 * math.log10(max(sample_peak, 1e-9)), 2)
    clipped_samples = int(np.sum(np.abs(x) >= 0.9999))
    sum_sq = 0.0
    for off in range(0, len(x), 480000):
        seg = x[off : min(len(x), off + 480000)].astype(np.float64, copy=False)
        sum_sq += float(np.sum(seg * seg))
    rms = math.sqrt(max(sum_sq / max(x.size, 1), 1e-18))
    rms_dbfs = round(20.0 * math.log10(rms), 2)

    loud = _compute_bs1770(x, sr_i)
    tp = _compute_true_peak_dbtp(x)
    plr = round(tp - loud["integrated_lufs"], 2)
    crest = round(sample_peak_dbfs - rms_dbfs, 2)
    spec = _compute_spectral_profile(x, sr_i)
    stereo = _compute_stereo_metrics(x, sr_i)
    punch = _compute_transient_punch(x, sr_i)

    return {
        "file": file_label if file_label is not None else name,
        "name": name,
        "duration_s": dur_s,
        "samplerate": sr_i,
        **loud,
        "true_peak_dbtp": tp,
        "sample_peak_dbfs": sample_peak_dbfs,
        "clipped_samples": clipped_samples,
        "rms_dbfs": rms_dbfs,
        "plr_db": plr,
        "crest_db": crest,
        "transient_punch_db": punch,
        **stereo,
        **spec,
    }


def analyze_audio_metrics(
    audio_path: str | Path,
    target_sr: int = 44100,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Compute complete objective mix/master metrics for a single audio file (with disk cache)."""
    is_file_path = isinstance(audio_path, (str, Path))
    if not is_file_path:
        raise TypeError(
            f"analyze_audio_metrics expects a file path (str | Path), got {type(audio_path).__name__}"
        )
    p = Path(audio_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(p)

    can_cache = bool(use_cache and is_file_path and not _is_temp_path(p))
    cache_file: Path | None = None
    if can_cache:
        try:
            st = p.stat()
            cache_file = _metrics_cache_path(p, st, target_sr)
            if cache_file.exists():
                with cache_file.open("r", encoding="utf-8") as f:
                    cached = json.load(f)
                if (
                    cached.get("_cache_version") == _METRICS_CACHE_VERSION
                    and cached.get("_mtime_ns") == st.st_mtime_ns
                    and cached.get("_size") == st.st_size
                    and cached.get("samplerate") == target_sr
                    and cached.get("file") == str(p)
                    and float(cached.get("duration_s", 0.0)) >= 60.0
                ):
                    return {k: v for k, v in cached.items() if not k.startswith("_")}
        except Exception:
            cache_file = None

    x, sr = load_audio(p, target_sr=target_sr)
    result = analyze_audio_array(x, sr=sr, name=p.name, file_label=str(p))
    dur_s = result["duration_s"]
    if can_cache and cache_file is not None and dur_s >= 60.0:
        tmp: Path | None = None
        try:
            _METRICS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            st = p.stat()
            payload = {
                **result,
                "_cache_version": _METRICS_CACHE_VERSION,
                "_mtime_ns": st.st_mtime_ns,
                "_size": st.st_size,
            }
            tmp = cache_file.with_name(
                f"{cache_file.name}.tmp.{os.getpid()}.{threading.get_ident()}"
            )
            with tmp.open("w", encoding="utf-8") as f:
                json.dump(payload, f)
            os.replace(tmp, cache_file)
        except Exception:
            if tmp is not None:
                with contextlib.suppress(Exception):
                    tmp.unlink(missing_ok=True)
    return result


def _get_ref_metrics_cached(ref_path: str | Path, target_sr: int = 44100) -> dict[str, Any]:
    """Return reference metrics with in-memory memoization on top of the disk cache."""
    p = Path(ref_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(p)
    st = p.stat()
    key = (str(p), int(st.st_mtime_ns), int(st.st_size), int(target_sr))
    with _REF_METRICS_LOCK:
        hit = _REF_METRICS_MEM_CACHE.get(key)
        if hit is not None:
            return hit
    res = analyze_audio_metrics(p, target_sr=target_sr)
    with _REF_METRICS_LOCK:
        _REF_METRICS_MEM_CACHE[key] = res
    return res


def score_metrics_vs_ref(
    cand_metrics: dict[str, Any],
    ref_metrics: dict[str, Any] | str | Path | None = None,
    target_lufs: float = -10.5,
    target_tp_max: float = -0.8,
) -> dict[str, Any]:
    """Score precomputed audio metrics (0-100) against optional reference metrics or ref path."""
    m = cand_metrics
    if isinstance(ref_metrics, (str, Path)):
        ref_m: dict[str, Any] | None = _get_ref_metrics_cached(
            ref_metrics, target_sr=int(m.get("samplerate", 44100))
        )
    else:
        ref_m = ref_metrics

    flags: list[str] = []

    # 1. Headroom / True-Peak score (0-20)
    if m["true_peak_dbtp"] > 0.0:
        s_headroom = max(0.0, 12.0 - 4.0 * m["true_peak_dbtp"])
        flags.append(
            f"TRUE-PEAK CLIPPING: {m['true_peak_dbtp']:+.2f} dBTP (>0 dBTP, {m['clipped_samples']} clipped samples)"
        )
    elif m["true_peak_dbtp"] > target_tp_max:
        s_headroom = 17.0
        flags.append(
            f"Hot true peak: {m['true_peak_dbtp']:+.2f} dBTP (recommend <= {target_tp_max:+.1f} dBTP)"
        )
    else:
        s_headroom = 20.0

    # 2. Loudness target score (0-20)
    tgt_lufs = ref_m["integrated_lufs"] if ref_m else target_lufs
    lufs_err = abs(m["integrated_lufs"] - tgt_lufs)
    s_loudness = max(0.0, 20.0 - 2.5 * max(0.0, lufs_err - 0.5))
    if lufs_err > 2.5:
        flags.append(
            f"Loudness offset: {m['integrated_lufs']:.1f} LUFS vs target {tgt_lufs:.1f} LUFS ({m['integrated_lufs'] - tgt_lufs:+.1f} LU)"
        )

    # 3. Dynamics / PLR score (0-20) — prog-metal sweet spot PLR 8..13 dB
    if m["plr_db"] < 6.5:
        s_dyn = max(0.0, 20.0 - 4.0 * (6.5 - m["plr_db"]))
        flags.append(f"Over-crushed dynamics: PLR={m['plr_db']:.1f} dB (<6.5 dB)")
    elif m["plr_db"] > 15.0:
        s_dyn = max(8.0, 20.0 - 1.5 * (m["plr_db"] - 15.0))
        flags.append(f"Very wide/unmastered dynamics: PLR={m['plr_db']:.1f} dB")
    else:
        s_dyn = 20.0

    # 4. Stereo & Low-End Mono Safety score (0-20)
    s_stereo = 20.0
    if m["corr_sub_150hz"] < 0.70:
        s_stereo -= min(10.0, (0.70 - m["corr_sub_150hz"]) * 25.0)
        flags.append(f"Low-end (<150Hz) mono phase risk: corr={m['corr_sub_150hz']:+.2f}")
    if m["corr_full"] < 0.15:
        s_stereo -= 6.0
        flags.append(f"Wide/phasey full-band stereo: corr={m['corr_full']:+.2f}")
    if abs(m["lr_balance_db"]) > 0.8:
        s_stereo -= min(5.0, (abs(m["lr_balance_db"]) - 0.8) * 3.0)
        flags.append(
            f"L/R tilt: {m['lr_balance_db']:+.2f} dB ({'Left' if m['lr_balance_db'] > 0 else 'Right'} heavy)"
        )
    s_stereo = max(0.0, s_stereo)

    # 5. Spectral Balance score (0-20) — vs reference track if provided, else prog-metal slope target (-1.5..-0.4 dB/oct)
    ref_cmp: dict[str, Any] | None = None
    if ref_m:
        deltas = {
            k: round(m["bands_db"][k] - ref_m["bands_db"][k], 2) for k, _, _ in SPECTRAL_BANDS
        }
        rmse = round(math.sqrt(sum(v * v for v in deltas.values()) / len(deltas)), 2)
        s_spec = max(0.0, 20.0 - 3.0 * max(0.0, rmse - 1.0))
        for bname, dv in deltas.items():
            if abs(dv) >= 2.5:
                flags.append(f"Spectral vs {ref_m['name']}: {bname} {dv:+.1f} dB")
        ref_cmp = {
            "ref_name": ref_m["name"],
            "ref_integrated_lufs": ref_m["integrated_lufs"],
            "ref_plr_db": ref_m["plr_db"],
            "ref_ms_ratio_db": ref_m["ms_ratio_db"],
            "band_deltas_db": deltas,
            "spectral_rmse_db": rmse,
            "lufs_delta": round(m["integrated_lufs"] - ref_m["integrated_lufs"], 2),
            "plr_delta": round(m["plr_db"] - ref_m["plr_db"], 2),
        }
    else:
        # Target reasonable tonal balance without harshness or mud
        tilt_err = abs(m["tilt_db_per_oct"] - (-1.0))
        s_spec = max(0.0, 20.0 - 4.0 * max(0.0, tilt_err - 0.7))
        if m["tilt_db_per_oct"] > 0.2:
            flags.append(f"Bright/thin spectral tilt: {m['tilt_db_per_oct']:+.2f} dB/oct")
        elif m["tilt_db_per_oct"] < -2.3:
            flags.append(f"Dark/muddy spectral tilt: {m['tilt_db_per_oct']:+.2f} dB/oct")

    total_score = round(s_headroom + s_loudness + s_dyn + s_stereo + s_spec, 1)
    return {
        "score": total_score,
        "subscores": {
            "headroom": round(s_headroom, 1),
            "loudness": round(s_loudness, 1),
            "dynamics": round(s_dyn, 1),
            "stereo_mono": round(s_stereo, 1),
            "spectral": round(s_spec, 1),
        },
        "metrics": m,
        "reference_comparison": ref_cmp,
        "flags": flags,
    }


def score_audio(
    audio_path: str | Path,
    ref_path: str | Path | None = None,
    target_lufs: float = -10.5,
    target_tp_max: float = -0.8,
) -> dict[str, Any]:
    """Score a rendered mix/master (0-100) with optional reference track comparison & flags."""
    m = analyze_audio_metrics(audio_path)
    ref_m = (
        _get_ref_metrics_cached(ref_path, target_sr=int(m.get("samplerate", 44100)))
        if ref_path
        else None
    )
    return score_metrics_vs_ref(m, ref_m, target_lufs=target_lufs, target_tp_max=target_tp_max)


def score_audio_vs_refs(
    arr_or_path: np.ndarray | str | Path,
    sr: int | None = None,
    ref_paths: Sequence[str | Path] = (),
    target_lufs: float = -10.5,
    target_tp_max: float = -0.8,
) -> dict[str, Any]:
    """Analyze audio ONCE (in-memory array or file path) and score against multiple reference tracks."""
    if isinstance(arr_or_path, np.ndarray):
        eff_sr = int(sr or 44100)
        m = analyze_audio_array(arr_or_path, sr=eff_sr)
    else:
        eff_sr = int(sr or 44100)
        m = analyze_audio_metrics(arr_or_path, target_sr=eff_sr)

    by_ref: dict[str, dict[str, Any]] = {}
    scores: dict[str, float] = {}
    for rp in ref_paths:
        key = str(rp)
        res = score_metrics_vs_ref(m, rp, target_lufs=target_lufs, target_tp_max=target_tp_max)
        by_ref[key] = res
        scores[key] = float(res["score"])

    mean_score = round(sum(scores.values()) / len(scores), 2) if scores else None
    return {
        "mean_score": mean_score,
        "scores": scores,
        "by_ref": by_ref,
        "metrics": m,
    }


# ---------------------------------------------------------------------------
# Stem-Level Acoustic Cross-Correlation (Phase Alignment & Frequency Masking)
# ---------------------------------------------------------------------------


def analyze_stems_acoustic(stem_paths: list[str | Path], target_sr: int = 44100) -> dict[str, Any]:
    """Analyze rendered pre-master stems for headroom, pairwise phase alignment & frequency masking."""
    paths: list[Path] = []
    for sp in stem_paths:
        p = Path(sp).expanduser().resolve()
        if p.is_dir():
            paths.extend(
                sorted(
                    x for x in p.iterdir() if x.suffix.lower() in (".wav", ".flac", ".aif", ".aiff")
                )
            )
        elif p.exists():
            paths.append(p)
    if not paths:
        raise ValueError("No audio stem files found.")

    stems: list[dict[str, Any]] = []
    monos: dict[str, np.ndarray] = {}
    psds: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for p in paths:
        x, sr = load_audio(p, target_sr=target_sr)
        mono = 0.5 * (x[:, 0] + x[:, 1]).astype(np.float64)
        tp = _compute_true_peak_dbtp(x)
        rms = math.sqrt(max(float(np.mean(x.astype(np.float64) ** 2)), 1e-18))
        rms_db = round(20.0 * math.log10(rms), 2)
        loud = _compute_bs1770(x, sr)
        stereo = _compute_stereo_metrics(x, sr)
        nperseg = min(8192, max(1024, len(mono) // 4))
        freqs, psd = signal.welch(mono, fs=sr, nperseg=nperseg, scaling="spectrum")
        monos[p.stem] = mono
        psds[p.stem] = (freqs, psd)
        stems.append(
            {
                "name": p.stem,
                "file": p.name,
                "duration_s": round(len(x) / float(sr), 2),
                "integrated_lufs": loud["integrated_lufs"],
                "true_peak_dbtp": tp,
                "rms_dbfs": rms_db,
                "crest_db": round(tp - rms_db, 2),
                "corr_sub_150hz": stereo["corr_sub_150hz"],
                "ms_ratio_db": stereo["ms_ratio_db"],
            }
        )

    names = [s["name"] for s in stems]
    # 1. Pairwise Phase / Sample-Delay Alignment (within +/- 15 ms on loudest 15s window)
    max_lag = int(round(0.015 * target_sr))
    phase_checks: list[dict[str, Any]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = monos[names[i]], monos[names[j]]
            n = min(len(a), len(b))
            if n < max_lag * 4:
                continue
            # Use up to 15s from the highest-energy region of a*b
            seg_len = min(n, 15 * target_sr)
            a_seg, b_seg = a[:seg_len], b[:seg_len]
            if n > seg_len:
                step = target_sr
                best_off = 0
                best_e = -1.0
                for off in range(0, n - seg_len + 1, step):
                    e = float(
                        np.mean(a[off : off + seg_len] ** 2) * np.mean(b[off : off + seg_len] ** 2)
                    )
                    if e > best_e:
                        best_e, best_off = e, off
                a_seg, b_seg = a[best_off : best_off + seg_len], b[best_off : best_off + seg_len]

            na = math.sqrt(max(float(np.sum(a_seg * a_seg)), 1e-18))
            nb = math.sqrt(max(float(np.sum(b_seg * b_seg)), 1e-18))
            if na < 1e-4 or nb < 1e-4:
                continue

            # FFT cross-correlation
            nfft = 1 << (2 * len(a_seg) - 1).bit_length()
            cc = np.fft.irfft(np.fft.rfft(a_seg, nfft) * np.conj(np.fft.rfft(b_seg, nfft)), nfft)
            # Gather lags [-max_lag .. +max_lag]
            lags_neg = cc[-max_lag:]
            lags_pos = cc[: max_lag + 1]
            window_cc = np.concatenate([lags_neg, lags_pos]) / (na * nb)
            zero_corr = float(window_cc[max_lag])
            best_idx = int(np.argmax(np.abs(window_cc)))
            best_lag = best_idx - max_lag
            best_corr = float(window_cc[best_idx])
            if abs(best_corr) >= 0.15:
                # Check sum RMS gain if polarity flipped or time-aligned
                sum_orig = math.sqrt(float(np.mean((a_seg + b_seg) ** 2)))
                sum_inv = math.sqrt(float(np.mean((a_seg - b_seg) ** 2)))
                inv_gain_db = round(
                    20.0 * math.log10(max(sum_inv, 1e-12) / max(sum_orig, 1e-12)), 2
                )
                phase_checks.append(
                    {
                        "stem_a": names[i],
                        "stem_b": names[j],
                        "zero_lag_corr": round(zero_corr, 3),
                        "peak_corr": round(best_corr, 3),
                        "best_lag_samples": best_lag,
                        "best_lag_ms": round(best_lag * 1000.0 / target_sr, 2),
                        "polarity_inverted": best_corr < -0.15,
                        "flip_polarity_gain_db": inv_gain_db,
                    }
                )
    phase_checks.sort(key=lambda x: -abs(x["peak_corr"]))

    # 2. Pairwise Frequency Masking Matrix across critical conflict zones
    masking_conflicts: list[dict[str, Any]] = []
    for zname, flo, fhi in MASKING_ZONES:
        zone_e: dict[str, float] = {}
        for nm in names:
            freqs, psd = psds[nm]
            m_z = (freqs >= flo) & (freqs < fhi)
            zone_e[nm] = float(np.sum(psd[m_z])) if np.any(m_z) else 0.0
        tot_z = max(sum(zone_e.values()), 1e-18)
        shares = {nm: zone_e[nm] / tot_z for nm in names}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                sa, sb = shares[names[i]], shares[names[j]]
                # Masking intensity = geometric mean of shares (both stems dominate the same band!)
                overlap_pct = round(100.0 * 2.0 * min(sa, sb), 1)
                if overlap_pct >= 25.0:
                    masking_conflicts.append(
                        {
                            "zone": zname,
                            "stem_a": names[i],
                            "stem_b": names[j],
                            "share_a_pct": round(100.0 * sa, 1),
                            "share_b_pct": round(100.0 * sb, 1),
                            "masking_overlap_pct": overlap_pct,
                        }
                    )
    masking_conflicts.sort(key=lambda x: -x["masking_overlap_pct"])

    return {
        "stem_count": len(stems),
        "stems": stems,
        "phase_alignment": phase_checks[:15],
        "masking_conflicts": masking_conflicts[:15],
    }
