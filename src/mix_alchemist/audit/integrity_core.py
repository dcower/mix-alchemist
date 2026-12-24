"""Pure-DSP integrity primitives (zero PyTorch, zero upward engine imports).

Extracted downward from `mix_score_v3_integrity.py` so Bucket-2 auditors
(`full_song_integrity_audit.py`) have zero upward imports into `mix_alchemist.engine`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import scipy.signal as sp_sig

SR_DEFAULT = 44100

CROSSBAND_OCTAVE_EDGES: tuple[tuple[float, float], ...] = (
    (250.0, 500.0),
    (500.0, 1000.0),
    (1000.0, 2000.0),
    (2000.0, 4000.0),
)


def ensure_stereo_f32(audio: np.ndarray) -> np.ndarray:
    """Coerce 1D/2D audio array to contiguous stereo float32 `(N, 2)`."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    elif x.ndim == 2 and x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    elif x.ndim == 2 and x.shape[1] > 2:
        x = x[:, :2]
    elif x.ndim != 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {x.shape}")
    return np.ascontiguousarray(x, dtype=np.float32)


@dataclass
class IntegrityEvent:
    """Single detected integrity defect."""

    kind: str
    time_s: float
    severity: float
    metric_val: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_crossband_5ms_envelopes(
    audio_stereo: np.ndarray,
    sr: int = SR_DEFAULT,
    block_s: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Streaming 5 ms 4-band (250-4000 Hz) log-RMS envelopes + broadband mono RMS.

    Bit-exact to full-buffer sosfilt while capping peak RAM at ~40 MB on 24-min WAVs.
    Returns `(band_db: float32 (4, nf), mono_rms: float32 (nf,))`.
    """
    x = ensure_stereo_f32(audio_stereo)
    hop5 = max(16, int(round(0.005 * sr)))
    nf = len(x) // hop5
    if nf == 0:
        return np.empty((len(CROSSBAND_OCTAVE_EDGES), 0), dtype=np.float32), np.empty(
            0, dtype=np.float32
        )

    sos_list = [
        sp_sig.butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
        for lo, hi in CROSSBAND_OCTAVE_EDGES
    ]
    zi_list = [np.zeros((sos.shape[0], 2), dtype=np.float64) for sos in sos_list]
    band_db = np.empty((len(CROSSBAND_OCTAVE_EDGES), nf), dtype=np.float32)
    mono_rms = np.empty(nf, dtype=np.float32)

    frames_per_blk = max(64, int(round(block_s / 0.005)))
    for f0 in range(0, nf, frames_per_blk):
        f1 = min(nf, f0 + frames_per_blk)
        seg = x[f0 * hop5 : f1 * hop5]
        m = 0.5 * (seg[:, 0].astype(np.float64) + seg[:, 1].astype(np.float64))
        mono_rms[f0:f1] = np.sqrt(np.mean(m.reshape(f1 - f0, hop5) ** 2, axis=1) + 1e-12).astype(
            np.float32
        )
        for bi, sos in enumerate(sos_list):
            y, zi_list[bi] = sp_sig.sosfilt(sos, m, zi=zi_list[bi])
            rm_b = np.sqrt(np.mean(y.reshape(f1 - f0, hop5) ** 2, axis=1) + 1e-12)
            band_db[bi, f0:f1] = (20.0 * np.log10(np.maximum(rm_b, 1e-9))).astype(np.float32)
    return band_db, mono_rms


def detect_crossband_delta_seams_from_envelopes(
    mix_4b_db: np.ndarray,
    orig_4b_db: np.ndarray,
    mix_rms: np.ndarray,
    orig_rms: np.ndarray,
    sr: int = SR_DEFAULT,
    *,
    win_frames: int = 8,
    min_step_db: float = 0.24,
    min_sep_s: float = 0.15,
) -> list[IntegrityEvent]:
    """Vectorized 40 ms 4-band (250-4000 Hz) cross-band coherent plateau seam detector.

    Immune to <200 Hz IIR phase shifts, static fader deltas, and natural compression ramps
    while catching unbacked gain steps (>= min_step_db) across all 4 octave bands.
    """
    events: list[IntegrityEvent] = []
    hop5 = max(16, int(round(0.005 * sr)))
    nf = min(mix_4b_db.shape[1], orig_4b_db.shape[1], len(mix_rms), len(orig_rms))
    win = int(win_frames)
    if nf < 2 * win + 4:
        return events

    g_bands = mix_4b_db[:, :nf].astype(np.float64) - orig_4b_db[:, :nf].astype(np.float64)
    rms_mix = mix_rms[:nf].astype(np.float64)
    rms_orig = orig_rms[:nf].astype(np.float64)

    active = rms_orig > (0.04 * float(np.median(rms_orig)) + 1e-6)
    g_mean = np.mean(g_bands, axis=0)

    # Chunk sliding window median scan to stay cache-friendly on 24-minute songs (~290k frames)
    n_pos = nf - 2 * win
    cand_list: list[np.ndarray] = []
    l_gm_all = np.empty(n_pos, dtype=np.float64)
    r_gm_all = np.empty(n_pos, dtype=np.float64)
    chunk_p = 32768
    for p0 in range(0, n_pos, chunk_p):
        p1 = min(n_pos, p0 + chunk_p)
        act_sl = np.lib.stride_tricks.sliding_window_view(active[p0 : p1 + 2 * win - 1], 2 * win)
        act_ok = np.all(act_sl, axis=1)
        gm_w = np.lib.stride_tricks.sliding_window_view(g_mean[p0 : p1 + 2 * win - 1], 2 * win)
        l_gm = np.median(gm_w[:, :win], axis=1)
        r_gm = np.median(gm_w[:, win:], axis=1)
        l_gm_all[p0:p1] = l_gm
        r_gm_all[p0:p1] = r_gm
        step_m = np.abs(r_gm - l_gm)
        l_mad = np.median(np.abs(gm_w[:, :win] - l_gm[:, None]), axis=1)
        r_mad = np.median(np.abs(gm_w[:, win:] - r_gm[:, None]), axis=1)
        mad_cap = np.minimum(0.30 * step_m, 0.22)
        hit = np.flatnonzero(
            act_ok & (step_m >= min_step_db) & (np.maximum(l_mad, r_mad) < mad_cap)
        )
        if hit.size:
            cand_list.append(hit + p0 + win)

    if not cand_list:
        return events

    cand_idxs = np.concatenate(cand_list)
    last_t = -1.0
    for idx_np in cand_idxs:
        i = int(idx_np)
        mean_d = float(r_gm_all[i - win] - l_gm_all[i - win])
        step = abs(mean_d)
        b_jump = float(
            np.median(g_mean[i + 1 : min(nf, i + 3)])
            - np.median(g_mean[max(0, i - 3) : max(1, i - 1)])
        )
        if (b_jump * mean_d <= 0.0) or (abs(b_jump) < 0.65 * step):
            continue
        pre_b = np.median(g_bands[:, i - win : i], axis=1)
        post_b = np.median(g_bands[:, i : i + win], axis=1)
        d_bands = post_b - pre_b
        if not (bool(np.all(d_bands > 0.16)) or bool(np.all(d_bands < -0.16))):
            continue
        if (
            float(np.std(d_bands)) > max(0.14, 0.22 * step)
            or float(np.min(np.abs(d_bands))) < 0.55 * step
        ):
            continue
        b_lmad = np.median(np.abs(g_bands[:, i - win : i] - pre_b[:, None]), axis=1)
        b_rmad = np.median(np.abs(g_bands[:, i : i + win] - post_b[:, None]), axis=1)
        if float(np.median(np.maximum(b_lmad, b_rmad))) > min(0.32 * step, 0.26):
            continue
        d_orig = 20.0 * math.log10(
            max(float(np.mean(rms_orig[i : i + win])), 1e-9)
            / max(float(np.mean(rms_orig[i - win : i])), 1e-9)
        )
        d_mix = 20.0 * math.log10(
            max(float(np.mean(rms_mix[i : i + win])), 1e-9)
            / max(float(np.mean(rms_mix[i - win : i])), 1e-9)
        )
        if abs(d_orig) >= 6.0 and (d_mix * d_orig > 0.0) and (0.35 <= d_mix / d_orig <= 1.05):
            continue
        t_s = i * hop5 / float(sr)
        if t_s - last_t >= min_sep_s:
            sev = float(np.clip(0.55 + 1.8 * step, 0.5, 6.0))
            events.append(
                IntegrityEvent(
                    kind="seam_step_delta",
                    time_s=round(t_s, 3),
                    severity=round(sev, 3),
                    metric_val=round(step, 3),
                    detail=f"Unbacked {step:.2f} dB 4-band coherent gain step at {t_s:.3f}s",
                )
            )
            last_t = t_s
    return events


def detect_standalone_micro_clicks(
    audio_stereo: np.ndarray,
    sr: int = SR_DEFAULT,
    *,
    min_impulsiveness: float = 7.5,
    min_sep_s: float = 0.15,
    block_s: int = 60,
) -> list[IntegrityEvent]:
    """Streaming zero-ringing 3rd-order FIR (1 - z^-1)^3 1-sample click detector."""
    x = ensure_stereo_f32(audio_stereo)
    blk = max(64, int(round(0.025 * sr)))
    n_blk = max(0, (len(x) - 3) // blk)
    if n_blk < 8:
        return []

    b_max = np.empty(n_blk, dtype=np.float64)
    top10 = np.empty(n_blk, dtype=np.float64)
    blks_per_chunk = max(64, int(round(block_s / 0.025)))
    for b0 in range(0, n_blk, blks_per_chunk):
        b1 = min(n_blk, b0 + blks_per_chunk)
        seg = x[b0 * blk : b1 * blk + 3]
        mono = 0.5 * (seg[:, 0].astype(np.float64) + seg[:, 1].astype(np.float64))
        d3 = np.abs(np.diff(mono, n=3)).reshape(b1 - b0, blk)
        b_max[b0:b1] = np.max(d3, axis=1)
        top10[b0:b1] = np.partition(d3, blk - 10, axis=1)[:, blk - 10] + 1e-9

    impulsiveness = b_max / top10
    med_max = float(np.median(b_max)) + 1e-9
    events: list[IntegrityEvent] = []
    last_t = -1.0
    for bi in range(2, n_blk - 2):
        nbr = max(float(b_max[bi - 1]), float(b_max[bi + 1]), 1e-9)
        if (
            impulsiveness[bi] >= min_impulsiveness
            and b_max[bi] > 3.0 * nbr
            and b_max[bi] > 3.0 * med_max
        ):
            jump_ratio = float(impulsiveness[bi])
            t_s = bi * blk / float(sr)
            if t_s - last_t >= min_sep_s:
                sev = float(np.clip(0.55 + 0.45 * math.log1p(jump_ratio), 0.5, 5.5))
                events.append(
                    IntegrityEvent(
                        kind="micro_click_standalone",
                        time_s=round(t_s, 3),
                        severity=round(sev, 3),
                        metric_val=round(jump_ratio, 2),
                        detail=f"Standalone 1-sample click (impulsiveness={jump_ratio:.1f}x) at {t_s:.3f}s",
                    )
                )
                last_t = t_s
    return events
