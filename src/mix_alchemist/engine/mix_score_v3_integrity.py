"""Standalone + Transition-Aware Int-v3 Integrity, Physical Safety & Stratum-Aware Song-Arc (Pillar 5).

Part of the strictly firewalled MixScore v3 held-out evaluator domain. Implements:
  - Standalone + compression-aware delta micro-click & seam-step detection (>= 0.25 dB at 5 ms hop)
  - Digital clipping wall, flat-top plateau & saturation ceiling detection
  - Standalone + delta L+R phase-comb hole detection
  - Smooth multiplicative S_safety * S_integrity survival factors (rate + peak severity)
  - Automatic quiet/mid/loud energy stratification, softmin aggregation & quiet-passage decoupling
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np
import scipy.signal as sp_sig

from mix_alchemist.engine.mix_score_v3_dsp import (
    GENRE_CORRIDORS,
    SR_DEFAULT,
    _corridor_dev,
    ensure_stereo_f32,
    measure_lufs_bs1770,
    measure_true_peak_dbtp,
)


@dataclass
class IntegrityEvent:
    """Single detected integrity defect in Int-v3."""

    kind: str
    time_s: float
    severity: float
    metric_val: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class IntegrityV3Report:
    """Standalone + transition-aware Int-v3 & physical safety report."""

    s_safety: float
    s_integrity: float
    d_eff: float
    n_events: int
    max_severity: float
    true_peak_dbtp: float
    clip_count: int
    flat_top_pct: float
    ceiling_sat_index: float
    events: list[IntegrityEvent] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["events"] = [e.to_dict() for e in self.events]
        return d


def _detect_clips_and_saturation(x: np.ndarray, sr: int) -> tuple[int, float, float]:
    """Detect digital clip runs, flat-top plateaus, and hard/soft-clip ceiling crowding."""
    ax = np.abs(x)
    n_tot = max(1, x.size)
    clip_mask = ax >= 0.997
    clip_runs = int(np.sum(clip_mask[:-1] & clip_mask[1:]))
    dx = np.abs(np.diff(x, axis=0))
    flat_step = (dx < 1.5e-4) & (ax[:-1] > 0.65)
    flat_runs = flat_step[:-1] & flat_step[1:]
    flat_top_pct = 100.0 * float(np.sum(flat_runs)) / float(n_tot)

    mono = 0.5 * (x[:, 0].astype(np.float64) + x[:, 1].astype(np.float64))
    p999 = float(np.percentile(ax, 99.9))
    p990 = float(np.percentile(ax, 99.0))
    p950 = float(np.percentile(ax, 95.0))
    # Exempt clean sustained low-frequency 808/EDM sub drops (>55% energy below 120 Hz with 0 digital clips)
    sos_sub = sp_sig.butter(2, 120.0, btype="low", fs=sr, output="sos")
    sub_share = float(np.mean(sp_sig.sosfilt(sos_sub, mono) ** 2)) / max(
        float(np.mean(mono**2)), 1e-18
    )
    sos_hf = sp_sig.butter(2, 2000.0, btype="high", fs=sr, output="sos")
    y_hf = sp_sig.sosfilt(sos_hf, mono)
    hf_share = float(np.mean(y_hf**2)) / max(float(np.mean(mono**2)), 1e-18)
    ratio_top_db = 20.0 * math.log10(max(p999, 1e-6) / max(p990, 1e-6))
    ratio_body_db = 20.0 * math.log10(max(p999, 1e-6) / max(p950, 1e-6))
    sat_idx = 0.0
    if p999 > 0.68 and hf_share > 0.012 and not (sub_share > 0.55 and clip_runs == 0):
        sat_idx = max(0.0, (0.95 - ratio_top_db) * 2.1) + max(0.0, (2.4 - ratio_body_db) * 0.85)
    return clip_runs, flat_top_pct, sat_idx


CROSSBAND_OCTAVE_EDGES: tuple[tuple[float, float], ...] = (
    (250.0, 500.0),
    (500.0, 1000.0),
    (1000.0, 2000.0),
    (2000.0, 4000.0),
)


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


def _detect_micro_clicks_and_seams(
    x: np.ndarray,
    sr: int,
    orig: np.ndarray | None = None,
) -> list[IntegrityEvent]:
    """Standalone + compression-aware delta micro-click & seam-step detector (>= 0.25 dB at 5 ms hop)."""
    events: list[IntegrityEvent] = []
    n = len(x)
    hop5 = max(16, int(round(0.005 * sr)))
    if n < hop5 * 16:
        return events

    # A) Delta mode (cross-band coherent, plateau-verified, compression-aware gain step at 5 ms hop)
    if orig is not None:
        xo = ensure_stereo_f32(orig)
        n_m = min(len(x), len(xo))
        mix_4b, mix_rms = compute_crossband_5ms_envelopes(x[:n_m], sr=sr)
        orig_4b, orig_rms = compute_crossband_5ms_envelopes(xo[:n_m], sr=sr)
        return detect_crossband_delta_seams_from_envelopes(
            mix_4b, orig_4b, mix_rms, orig_rms, sr=sr
        )

    # B) Standalone mode (zero orig required):
    # B1. Zero-ringing 3rd-order FIR difference (1 - z^-1)^3 directly on mono (exact 4-sample support).
    events.extend(detect_standalone_micro_clicks(x, sr=sr))

    # B2. Standalone cross-band coherent abrupt gain-step detector (rejects smooth LFOs/wahs).
    mono = 0.5 * (x[:, 0].astype(np.float64) + x[:, 1].astype(np.float64))
    nf = n // hop5
    if nf >= 24:
        b_env = np.empty((len(CROSSBAND_OCTAVE_EDGES), nf), dtype=np.float64)
        for bi, (lo, hi) in enumerate(CROSSBAND_OCTAVE_EDGES):
            sos = sp_sig.butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
            yb = sp_sig.sosfilt(sos, mono)
            b_env[bi] = 10.0 * np.log10(
                np.mean(yb[: nf * hop5].reshape(nf, hop5) ** 2, axis=1) + 1e-12
            )
        m_env = np.mean(b_env, axis=0)
        win = 8
        last_t = -1.0
        for i in range(win, nf - win):
            pre_med = np.median(b_env[:, i - win : i], axis=1)
            post_med = np.median(b_env[:, i : i + win], axis=1)
            d_bands = post_med - pre_med
            mean_d = float(np.mean(d_bands))
            abs_d = abs(mean_d)
            if abs_d < 0.25 or abs_d > 4.5:
                continue
            std_d = float(np.std(d_bands))
            same_sign = bool(np.all(d_bands > 0.18) or np.all(d_bands < -0.18))
            if not (same_sign and std_d < 0.10):
                continue
            b_jump = float(m_env[min(nf - 1, i + 1)] - m_env[max(0, i - 1)])
            pre_drift = float(np.max(np.abs(np.diff(m_env[i - win : i]))))
            post_drift = float(np.max(np.abs(np.diff(m_env[i + 1 : i + win])))) if win > 2 else 0.0
            if (
                (b_jump * mean_d > 0.0)
                and (abs(b_jump) >= 0.65 * abs_d)
                and (max(pre_drift, post_drift) < 0.45 * abs_d)
            ):
                pre_std = float(np.std(m_env[i - win : i]))
                post_std = float(np.std(m_env[i + 1 : i + win])) if win > 2 else 0.0
                if max(pre_std, post_std) < 0.35:
                    t_s = i * hop5 / float(sr)
                    if t_s - last_t >= 0.20:
                        sev = float(np.clip(0.55 + 1.7 * abs_d, 0.5, 6.0))
                        events.append(
                            IntegrityEvent(
                                kind="seam_step_standalone",
                                time_s=round(t_s, 3),
                                severity=round(sev, 3),
                                metric_val=round(abs_d, 3),
                                detail=f"Standalone coherent {abs_d:.2f} dB cross-band gain step at {t_s:.3f}s",
                            )
                        )
                        last_t = t_s
    return events


def compute_integrity_v3(
    audio_stereo: np.ndarray,
    sr: int = SR_DEFAULT,
    orig_stereo: np.ndarray | None = None,
    *,
    is_quiet: bool = False,
) -> IntegrityV3Report:
    """Compute standalone + transition-aware Int-v3 survival factors (S_safety, S_integrity)."""
    x = ensure_stereo_f32(audio_stereo)
    dur_min = max(1.0 / 60.0, len(x) / float(sr * 60.0))
    tp = measure_true_peak_dbtp(x)
    clip_runs, flat_top_pct, sat_idx = _detect_clips_and_saturation(x, sr)

    clip_rate = float(clip_runs) / max(1.0, dur_min)
    g_clip = math.exp(-0.08 * math.log1p(clip_rate) - 0.16 * flat_top_pct - 0.18 * sat_idx)
    if tp <= -1.0:
        g_tp = 1.0
    elif tp <= 0.5:
        g_tp = 1.0 - 0.015 * ((tp + 1.0) / 1.5)
    else:
        g_tp = 0.985 * math.exp(-0.28 * ((tp - 0.5) ** 2))
    s_safety = float(np.clip(g_clip * g_tp, 0.05, 1.0))

    events = _detect_micro_clicks_and_seams(x, sr, orig=orig_stereo)
    if clip_runs >= 10 or flat_top_pct >= 0.05:
        c_sev = float(np.clip(0.8 + 0.65 * math.log1p(clip_runs) + 2.0 * flat_top_pct, 0.8, 7.0))
        events.append(
            IntegrityEvent(
                kind="clipping_wall",
                time_s=0.0,
                severity=round(c_sev, 3),
                metric_val=round(flat_top_pct, 4),
                detail=f"Digital clip runs={clip_runs}, flat_top={flat_top_pct:.3f}%",
            )
        )
    elif sat_idx >= 0.75:
        s_sev = float(np.clip(0.7 + 1.2 * sat_idx, 0.7, 5.5))
        events.append(
            IntegrityEvent(
                kind="ceiling_saturation",
                time_s=0.0,
                severity=round(s_sev, 3),
                metric_val=round(sat_idx, 3),
                detail=f"Hard/soft-clip ceiling saturation index={sat_idx:.2f}",
            )
        )

    if not is_quiet:
        l_ch, r_ch = x[:, 0].astype(np.float64), x[:, 1].astype(np.float64)
        mono = 0.5 * (l_ch + r_ch)
        nfft = min(4096, max(1024, 1 << int(math.floor(math.log2(max(1024, len(x)))))))
        freqs, pl = sp_sig.welch(l_ch, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
        _, pr = sp_sig.welch(r_ch, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
        _, pm = sp_sig.welch(mono, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
        m_c = (freqs >= 150.0) & (freqs <= 8000.0)
        comb_dip_db = (
            float(
                np.percentile(
                    10.0
                    * np.log10(
                        np.maximum(0.5 * (pl[m_c] + pr[m_c]), 1e-24) / np.maximum(pm[m_c], 1e-24)
                    ),
                    90,
                )
            )
            if np.any(m_c)
            else 0.0
        )
        orig_comb_db = 0.0
        if orig_stereo is not None:
            xo = ensure_stereo_f32(orig_stereo)
            lo_c, ro_c = xo[:, 0].astype(np.float64), xo[:, 1].astype(np.float64)
            _, plo = sp_sig.welch(lo_c, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
            _, pro = sp_sig.welch(ro_c, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
            _, pmo = sp_sig.welch(
                0.5 * (lo_c + ro_c), fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum"
            )
            orig_comb_db = (
                float(
                    np.percentile(
                        10.0
                        * np.log10(
                            np.maximum(0.5 * (plo[m_c] + pro[m_c]), 1e-24)
                            / np.maximum(pmo[m_c], 1e-24)
                        ),
                        90,
                    )
                )
                if np.any(m_c)
                else 0.0
            )
        comb_excess = comb_dip_db - max(5.5, orig_comb_db + 1.5)
        if comb_excess > 0.0:
            p_sev = float(np.clip(0.9 + 0.65 * comb_excess, 0.9, 6.5))
            events.append(
                IntegrityEvent(
                    kind="phase_comb_hole",
                    time_s=0.0,
                    severity=round(p_sev, 3),
                    metric_val=round(comb_dip_db, 3),
                    detail=f"Severe L+R mono comb cancellation p90={comb_dip_db:.2f} dB",
                )
            )

    if events:
        sum_s = sum(e.severity for e in events)
        max_s = max(e.severity for e in events)
        d_eff = 0.60 * (sum_s / max(1.0, dur_min)) + 0.40 * max_s
        s_integrity = float(math.exp(-0.085 * d_eff))
    else:
        d_eff, max_s, s_integrity = 0.0, 0.0, 1.0

    return IntegrityV3Report(
        s_safety=round(s_safety, 5),
        s_integrity=round(s_integrity, 5),
        d_eff=round(d_eff, 4),
        n_events=len(events),
        max_severity=round(max_s, 3),
        true_peak_dbtp=round(tp, 3),
        clip_count=int(clip_runs),
        flat_top_pct=round(flat_top_pct, 4),
        ceiling_sat_index=round(sat_idx, 3),
        events=events,
    )


def stratify_song_windows(
    audio_stereo: np.ndarray,
    sr: int = SR_DEFAULT,
    window_s: float = 4.0,
    max_windows: int = 8,
) -> list[dict[str, Any]]:
    """Segment audio into non-overlapping quiet/mid/loud windows (zero hardcoded timestamps)."""
    x = ensure_stereo_f32(audio_stereo)
    n = len(x)
    win_n = min(n, max(int(1.0 * sr), int(round(window_s * sr))))
    if n <= int(1.5 * win_n):
        lu = measure_lufs_bs1770(x, sr)
        stratum = "quiet" if lu < -23.5 else "loud"
        return [{"start": 0, "end": n, "time_s": 0.0, "lufs": round(lu, 2), "stratum": stratum}]

    step = max(win_n, n // max_windows)
    raw_wins: list[dict[str, Any]] = []
    for i0 in range(0, n - win_n + 1, step):
        seg = x[i0 : i0 + win_n]
        lu = measure_lufs_bs1770(seg, sr)
        raw_wins.append(
            {
                "start": i0,
                "end": i0 + win_n,
                "time_s": round(i0 / float(sr), 2),
                "lufs": round(lu, 2),
            }
        )
        if len(raw_wins) >= max_windows:
            break

    lufs_vals = [w["lufs"] for w in raw_wins]
    p90 = float(np.percentile(lufs_vals, 90))
    for w in raw_wins:
        if w["lufs"] < min(-22.5, p90 - 8.0) or (p90 - w["lufs"] >= 8.0):
            w["stratum"] = "quiet"
        elif p90 - w["lufs"] >= 3.5:
            w["stratum"] = "mid"
        else:
            w["stratum"] = "loud"
    return raw_wins


def softmin_aggregate(scores: Sequence[float], tau: float = 8.0) -> float:
    """Smooth log-sum-exp softmin (eliminates binary cliff drops from a single weak window)."""
    arr = np.asarray([float(s) for s in scores], dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if arr.size == 1:
        return float(arr[0])
    m = float(np.min(arr))
    return float(m - tau * math.log(float(np.mean(np.exp(-(arr - m) / tau)))))


def compute_macro_arc_pillar(
    audio_stereo: np.ndarray,
    sr: int = SR_DEFAULT,
    genre: str = "universal",
    orig_stereo: np.ndarray | None = None,
    window_scores: Sequence[tuple[str, float]] | None = None,
) -> tuple[float, dict[str, Any]]:
    """Compute Pillar 5: Stratum-aware Song-Arc & Softmin Continuity (quiet passages NEVER score 0.0)."""
    corr = GENRE_CORRIDORS.get(genre, GENRE_CORRIDORS["universal"])
    x = ensure_stereo_f32(audio_stereo)
    wins = stratify_song_windows(x, sr=sr)
    lufs_arr = np.array([w["lufs"] for w in wins if w["lufs"] > -65.0], dtype=np.float64)
    lra = (
        float(np.percentile(lufs_arr, 95) - np.percentile(lufs_arr, 10))
        if lufs_arr.size >= 3
        else 4.5
    )

    if orig_stereo is not None:
        o_wins = stratify_song_windows(orig_stereo, sr=sr)
        o_arr = np.array([w["lufs"] for w in o_wins if w["lufs"] > -65.0], dtype=np.float64)
        o_lra = (
            float(np.percentile(o_arr, 95) - np.percentile(o_arr, 10)) if o_arr.size >= 3 else lra
        )
        arc_dev = max(0.0, abs(lra - o_lra) - 2.5)
    else:
        arc_dev = (
            0.0 if (len(x) < int(10.0 * sr)) else _corridor_dev(lra, corr.lra_lo_lu, corr.lra_hi_lu)
        )
    s_arc = float(np.clip(97.5 - 6.0 * arc_dev, 40.0, 98.5))

    if window_scores:
        act = [s for st, s in window_scores if st != "quiet"]
        qui = [s for st, s in window_scores if st == "quiet"]
        if act and qui:
            p_cont = (
                0.65 * float(np.mean(act))
                + 0.25 * softmin_aggregate(act, tau=8.0)
                + 0.10 * float(np.mean(qui))
            )
        elif act:
            p_cont = 0.72 * float(np.mean(act)) + 0.28 * softmin_aggregate(act, tau=8.0)
        else:
            p_cont = float(np.mean(qui))
        p_macro = 0.55 * s_arc + 0.45 * p_cont
    else:
        p_macro = s_arc

    n_quiet = sum(1 for w in wins if w["stratum"] == "quiet")
    return float(np.clip(p_macro, 0.0, 100.0)), {
        "n_windows": len(wins),
        "n_quiet_windows": n_quiet,
        "lra_lu": round(lra, 2),
        "s_arc": round(s_arc, 2),
    }


def score_quiet_passage_cleanliness(audio_stereo: np.ndarray, sr: int = SR_DEFAULT) -> float:
    """Quiet-stratum decoupled score: evaluates cleanliness & noise floor only (NEVER returns 0.0!)."""
    integ = compute_integrity_v3(audio_stereo, sr=sr, is_quiet=True)
    x = ensure_stereo_f32(audio_stereo)
    l_ch, r_ch = x[:, 0].astype(np.float64), x[:, 1].astype(np.float64)
    sos_hiss = sp_sig.butter(2, min(10000.0, 0.40 * sr), btype="high", fs=sr, output="sos")
    e_hi = float(np.mean(sp_sig.sosfilt(sos_hiss, 0.5 * (l_ch + r_ch)) ** 2))
    e_all = max(float(np.mean((0.5 * (l_ch + r_ch)) ** 2)), 1e-18)
    hiss_db = 10.0 * math.log10(max(e_hi, 1e-18) / e_all)
    hiss_pen = 3.0 * max(0.0, hiss_db - (-8.0))
    base = float(np.clip(90.0 - hiss_pen, 65.0, 94.0))
    return float(np.clip(base * integ.s_safety * integ.s_integrity, 40.0, 95.0))
