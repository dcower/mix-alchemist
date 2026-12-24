"""Safe Physical-Space Model Souping & 2-Rung ASHA Multi-Start (`T2-5`).

Combines K >= 2 compiled Alchemist 2.0 `recipe_ops` lists in decoded physical
space while guarding all 4 non-convex failure modes:
  1. EQ Frequency Alignment / Log-Magnitude Transfer-Function Refit (RBJ biquads
     over 64 log-spaced frequencies via fast `scipy.optimize.least_squares`).
  2. Polarity Majority Vote (`set_track_phase` / `stem_trim_align` slider3).
  3. Delay Coherence Guard (average only when `max(d) - min(d) <= 0.20 ms`,
     otherwise keep top-weighted donor's delay).
  4. Shared Support & Physical Slider Averaging (linear dB averaging for vol,
     pan, send; discrete JSFX mode sliders via weighted majority vote; active
     EQ count capped at `max_eq`).

Also provides deterministic archetype-diverse seed perturbations (`neutral`,
`guitar_forward`, `bass_tight`, `drum_punch`), `greedy_real_oracle_soup`
(guaranteed `>= max(individual)`), and `run_two_rung_asha_soup`.

Note: Intentionally does NOT import `alchemist_2` or `mix_explorer` to prevent
circular imports.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from scipy.optimize import least_squares

from mix_alchemist.engine.dsp_plugin_spec import DSP_PLUGIN_SPECS, get_slider_val

STEM_ALIGN_JSFX = "alchemist/stem_trim_align"
DEFAULT_DELAY_COHERENCE_MS = 0.20
DEFAULT_LOG_MAG_N_FREQS = 64
DEFAULT_MAX_EQ_BANDS = 5

_DISCRETE_KEY_TOKENS: tuple[str, ...] = (
    "mode",
    "polarity",
    "invert",
    "monitor",
    "force",
    "topology",
    "switch",
    "enable",
    "bypass",
)

_BAND_TYPES = (
    "Band",
    "Peak",
    "Peaking",
    "LowShelf",
    "HighShelf",
    "HPF",
    "HighPass",
    "LPF",
    "LowPass",
    "Notch",
)

_FAMILY_ALIASES: dict[str, str] = {
    "kick": "drums",
    "snare": "drums",
    "drums": "drums",
    "drum": "drums",
    "cymbals": "drums",
    "overheads": "drums",
    "oh": "drums",
    "room": "drums",
    "tom": "drums",
    "toms": "drums",
    "perc": "drums",
    "bass": "bass",
    "sub": "bass",
    "808": "bass",
    "guitar": "guitars",
    "guitars": "guitars",
    "rhythm_gtr": "guitars",
    "rhythm_guitars": "guitars",
    "lead_guitar": "guitars",
    "lead_guitars": "guitars",
    "lead": "guitars",
    "vocal": "vocals",
    "vocals": "vocals",
    "lead_vocal": "vocals",
    "lead_vocals": "vocals",
    "bg_vocals": "vocals",
    "backing_vocals": "vocals",
    "synth": "other",
    "pad": "other",
    "keys": "other",
    "sfx": "other",
    "other": "other",
}


def _discrete_slider_indices(js_path: str) -> frozenset[int]:
    """Return 0-based slider indices that represent discrete modes/switches/polarity."""
    spec = DSP_PLUGIN_SPECS.get(str(js_path).strip())
    if spec is None:
        return frozenset({2}) if js_path == STEM_ALIGN_JSFX else frozenset()
    out: set[int] = set()
    for i, sl in enumerate(spec.sliders):
        k = sl.key.lower()
        if k == "os_mode" or any(tok in k for tok in _DISCRETE_KEY_TOKENS):
            out.add(i)
    return frozenset(out)


def _normalize_weights(weights: Sequence[float] | None, n: int) -> list[float]:
    if n <= 0:
        raise ValueError("Need at least 1 recipe to soup")
    if weights is None:
        return [1.0 / float(n)] * n
    if len(weights) != n:
        raise ValueError(f"weights length {len(weights)} != number of recipes {n}")
    arr = np.asarray([float(w) for w in weights], dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("weights must be finite and non-negative")
    tot = float(arr.sum())
    if tot <= 0.0:
        raise ValueError("weights must have positive sum")
    return [float(x / tot) for x in arr]


def _weighted_majority_vote(values: Sequence[float], weights: Sequence[float]) -> float:
    """Return the discrete value with the largest total donor weight (tie -> first/highest-weighted)."""
    buckets: dict[float, float] = {}
    first_order: dict[float, tuple[float, int]] = {}
    for idx, (val, w) in enumerate(zip(values, weights, strict=False)):
        key = float(round(float(val), 6))
        buckets[key] = buckets.get(key, 0.0) + float(w)
        if key not in first_order or float(w) > first_order[key][0]:
            first_order[key] = (float(w), -idx)
    winner = max(
        buckets.keys(), key=lambda k: (round(buckets[k], 12), first_order[k][0], first_order[k][1])
    )
    return float(winner)


def _weighted_mean(values: Sequence[float], weights: Sequence[float]) -> float:
    w_sum = sum(float(w) for w in weights)
    if w_sum <= 0.0:
        return float(values[0]) if values else 0.0
    return float(sum(float(v) * float(w) for v, w in zip(values, weights, strict=False)) / w_sum)


def _is_raw_strip_bypass(op: Mapping[str, Any]) -> bool:
    return (
        str(op.get("op", "")) in ("set_fx_bypass", "bypass_fx")
        and "raw_strip" in str(op.get("note", "")).lower()
    )


def _canonical_band_type(raw_type: Any) -> str:
    s = str(raw_type or "Band").strip()
    low = s.lower()
    if low in ("hpf", "highpass", "high_pass", "hipass"):
        return "HPF"
    if low in ("lpf", "lowpass", "low_pass", "lopass"):
        return "LPF"
    if low in ("highshelf", "high_shelf", "hshelf"):
        return "HighShelf"
    if low in ("lowshelf", "low_shelf", "lshelf"):
        return "LowShelf"
    if low == "notch":
        return "Notch"
    return "Band"


# ---------------------------------------------------------------------------
# 1. RBJ Biquad Log-Magnitude Transfer-Function Evaluation & Refit
# ---------------------------------------------------------------------------


def log_spaced_freqs(sr: int = 44100, n_freqs: int = DEFAULT_LOG_MAG_N_FREQS) -> np.ndarray:
    """Return `n_freqs` log-spaced frequencies spanning `[25 Hz, min(18 kHz, 0.45*sr)]`."""
    f_hi = min(18000.0, 0.45 * float(sr))
    f_lo = min(25.0, 0.25 * f_hi)
    return np.geomspace(f_lo, f_hi, max(8, int(n_freqs)), dtype=np.float64)


def _rbj_biquad_mag_sq(
    btype: str,
    freq_hz: float,
    gain_db: float,
    bw_oct: float,
    w: np.ndarray,
    sr: float,
) -> np.ndarray:
    """Evaluate exact RBJ biquad `|H(e^{jw})|^2` across radian frequencies `w`."""
    f_nyq = 0.495 * sr
    fc = float(np.clip(freq_hz, 12.0, f_nyq))
    w0 = 2.0 * math.pi * fc / sr
    cos_w0 = math.cos(w0)
    sin_w0 = max(1e-7, math.sin(w0))
    bw = float(np.clip(bw_oct, 0.08, 4.0))
    bt = _canonical_band_type(btype)

    if bt == "Band":
        g = float(np.clip(gain_db, -24.0, 24.0))
        if abs(g) < 1e-6:
            return np.ones_like(w)
        amp = 10.0 ** (g / 40.0)
        arg = np.clip(0.5 * math.log(2.0) * bw * w0 / sin_w0, 1e-5, 6.0)
        alpha = sin_w0 * math.sinh(float(arg))
        b0, b1, b2 = 1.0 + alpha * amp, -2.0 * cos_w0, 1.0 - alpha * amp
        a0, a1, a2 = 1.0 + alpha / amp, -2.0 * cos_w0, 1.0 - alpha / amp
    elif bt == "HPF":
        q = 1.0 / max(1e-4, 2.0 * math.sinh(0.5 * math.log(2.0) * bw))
        alpha = sin_w0 / (2.0 * q)
        b0, b1, b2 = 0.5 * (1.0 + cos_w0), -(1.0 + cos_w0), 0.5 * (1.0 + cos_w0)
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha
    elif bt == "LPF":
        q = 1.0 / max(1e-4, 2.0 * math.sinh(0.5 * math.log(2.0) * bw))
        alpha = sin_w0 / (2.0 * q)
        b0, b1, b2 = 0.5 * (1.0 - cos_w0), 1.0 - cos_w0, 0.5 * (1.0 - cos_w0)
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha
    elif bt in ("LowShelf", "HighShelf"):
        g = float(np.clip(gain_db, -24.0, 24.0))
        if abs(g) < 1e-6:
            return np.ones_like(w)
        amp = 10.0 ** (g / 40.0)
        slope = float(np.clip(1.0 / max(bw, 0.25), 0.35, 2.5))
        radicand = max(1e-6, (amp + 1.0 / amp) * (1.0 / slope - 1.0) + 2.0)
        alpha = 0.5 * sin_w0 * math.sqrt(radicand)
        two_sa = 2.0 * math.sqrt(amp) * alpha
        if bt == "LowShelf":
            b0 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 + two_sa)
            b1 = 2.0 * amp * ((amp - 1.0) - (amp + 1.0) * cos_w0)
            b2 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 - two_sa)
            a0 = (amp + 1.0) + (amp - 1.0) * cos_w0 + two_sa
            a1 = -2.0 * ((amp - 1.0) + (amp + 1.0) * cos_w0)
            a2 = (amp + 1.0) + (amp - 1.0) * cos_w0 - two_sa
        else:
            b0 = amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 + two_sa)
            b1 = -2.0 * amp * ((amp - 1.0) + (amp + 1.0) * cos_w0)
            b2 = amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 - two_sa)
            a0 = (amp + 1.0) - (amp - 1.0) * cos_w0 + two_sa
            a1 = 2.0 * ((amp - 1.0) - (amp + 1.0) * cos_w0)
            a2 = (amp + 1.0) - (amp - 1.0) * cos_w0 - two_sa
    elif bt == "Notch":
        q = 1.0 / max(1e-4, 2.0 * math.sinh(0.5 * math.log(2.0) * bw))
        alpha = sin_w0 / (2.0 * q)
        b0, b1, b2 = 1.0, -2.0 * cos_w0, 1.0
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha
    else:
        return np.ones_like(w)

    cw = np.cos(w)
    sw = np.sin(w)
    c2w = 2.0 * cw * cw - 1.0
    s2w = 2.0 * sw * cw
    num_re = b0 + b1 * cw + b2 * c2w
    num_im = -b1 * sw - b2 * s2w
    den_re = a0 + a1 * cw + a2 * c2w
    den_im = -a1 * sw - a2 * s2w
    return (num_re * num_re + num_im * num_im) / np.maximum(
        den_re * den_re + den_im * den_im, 1e-18
    )


def reaeq_log_mag_db(
    bands: Sequence[Mapping[str, Any]],
    freqs_hz: np.ndarray,
    *,
    sr: int = 44100,
) -> np.ndarray:
    """Compute cumulative RBJ log-magnitude response `20 log10|H(f)|` in dB."""
    sr_f = float(sr)
    w = 2.0 * math.pi * np.asarray(freqs_hz, dtype=np.float64) / sr_f
    total_db = np.zeros_like(w, dtype=np.float64)
    for b in bands:
        if b.get("enabled", True) is False:
            continue
        bt = _canonical_band_type(b.get("type", "Band"))
        fc = float(b.get("freq_hz", 1000.0))
        g = float(b.get("gain_db", 0.0))
        bw = float(b.get("bw_oct", 1.41 if bt in ("HPF", "LPF") else 1.0))
        mag_sq = _rbj_biquad_mag_sq(bt, fc, g, bw, w, sr_f)
        total_db += 10.0 * np.log10(np.maximum(mag_sq, 1e-12))
    return total_db


def _bands_aligned(
    band_sets: Sequence[Sequence[Mapping[str, Any]]], rel_tol: float = 0.015
) -> bool:
    """Return True if all donor band sets share identical types & frequencies within `rel_tol`."""
    if not band_sets:
        return True
    active_sets = [[b for b in bs if b.get("enabled", True) is not False] for bs in band_sets]
    n0 = len(active_sets[0])
    if n0 == 0 or any(len(s) != n0 for s in active_sets[1:]):
        return False
    for bi in range(n0):
        t0 = _canonical_band_type(active_sets[0][bi].get("type", "Band"))
        f0 = float(active_sets[0][bi].get("freq_hz", 1000.0))
        for s in active_sets[1:]:
            if _canonical_band_type(s[bi].get("type", "Band")) != t0:
                return False
            fi = float(s[bi].get("freq_hz", 1000.0))
            if abs(fi - f0) / max(1.0, f0) > rel_tol:
                return False
    return True


def _extract_consensus_filter(
    band_sets: Sequence[Sequence[Mapping[str, Any]]],
    weights: Sequence[float],
    ftype: str,
) -> dict[str, Any] | None:
    """Consensus majority-vote HPF/LPF filter with log-frequency averaging when coherent."""
    present: list[tuple[float, float, float]] = []
    tot_w = 0.0
    for bs, w in zip(band_sets, weights, strict=False):
        for b in bs:
            if b.get("enabled", True) is False:
                continue
            if _canonical_band_type(b.get("type", "Band")) == ftype:
                fc = float(b.get("freq_hz", 80.0 if ftype == "HPF" else 14000.0))
                bw = float(b.get("bw_oct", 1.41))
                present.append((float(w), fc, bw))
                tot_w += float(w)
                break
    if not present or tot_w < 0.5 - 1e-9:
        return None
    fcs = [p[1] for p in present]
    ws = [p[0] for p in present]
    bws = [p[2] for p in present]
    if max(fcs) / max(1.0, min(fcs)) <= 1.35:
        log_fc = _weighted_mean([math.log(max(12.0, f)) for f in fcs], ws)
        fc_out = math.exp(log_fc)
        bw_out = _weighted_mean(bws, ws)
    else:
        win = max(range(len(present)), key=lambda i: (present[i][0], -i))
        fc_out = fcs[win]
        bw_out = bws[win]
    return {
        "type": ftype,
        "freq_hz": round(float(fc_out), 1),
        "gain_db": 0.0,
        "bw_oct": round(float(np.clip(bw_out, 0.25, 3.0)), 2),
        "enabled": True,
    }


def _seed_cluster_bands(
    band_sets: Sequence[Sequence[Mapping[str, Any]]],
    weights: Sequence[float],
    max_param: int,
) -> list[tuple[str, float, float, float]]:
    """Cluster nearby parametric donor bands (within 0.18 oct) into up to `max_param` seeds."""
    clusters: list[dict[str, Any]] = []
    for bs, w in zip(band_sets, weights, strict=False):
        for b in bs:
            if b.get("enabled", True) is False:
                continue
            bt = _canonical_band_type(b.get("type", "Band"))
            if bt in ("HPF", "LPF"):
                continue
            fc = max(20.0, float(b.get("freq_hz", 1000.0)))
            g = float(b.get("gain_db", 0.0))
            bw = float(b.get("bw_oct", 0.9))
            if abs(g) < 0.05:
                continue
            log2_f = math.log2(fc)
            matched = None
            best_d = 0.18
            for cl in clusters:
                if cl["type"] != bt:
                    continue
                d = abs(log2_f - cl["log2_f"])
                if d < best_d:
                    best_d = d
                    matched = cl
            if matched is None:
                clusters.append(
                    {
                        "type": bt,
                        "log2_f": log2_f,
                        "w_freq": float(w) * abs(g),
                        "log2_f_sum": log2_f * float(w) * abs(g),
                        "g_sum": g * float(w),
                        "bw_sum": bw * float(w) * abs(g),
                        "w_bw": float(w) * abs(g),
                    }
                )
            else:
                wt = max(1e-6, float(w) * abs(g))
                matched["log2_f_sum"] += log2_f * wt
                matched["w_freq"] += wt
                matched["log2_f"] = matched["log2_f_sum"] / matched["w_freq"]
                matched["g_sum"] += g * float(w)
                matched["bw_sum"] += bw * wt
                matched["w_bw"] += wt
    clusters.sort(key=lambda cl: abs(cl["g_sum"]), reverse=True)
    seeds: list[tuple[str, float, float, float]] = []
    for cl in clusters[:max_param]:
        fc = float(2.0 ** cl["log2_f"])
        bw = float(np.clip(cl["bw_sum"] / max(1e-6, cl["w_bw"]), 0.2, 2.5))
        g = float(np.clip(cl["g_sum"], -12.0, 12.0))
        seeds.append((cl["type"], fc, g, bw))
    return seeds


def _seed_residual_bands(
    target_db: np.ndarray,
    freqs_hz: np.ndarray,
    max_param: int,
    *,
    sr: int = 44100,
    prefer_high_shelf: bool = False,
    prefer_low_shelf: bool = False,
) -> list[tuple[str, float, float, float]]:
    """Greedy residual matching-pursuit seeding for shifted peaks/notches."""
    resid = target_db.copy()
    w = 2.0 * math.pi * freqs_hz / float(sr)
    seeds: list[tuple[str, float, float, float]] = []
    n_f = len(freqs_hz)
    for _ in range(max_param):
        idx = int(np.argmax(np.abs(resid)))
        g_pk = float(resid[idx])
        if abs(g_pk) < 0.12:
            break
        fc = float(freqs_hz[idx])
        if idx <= 2 and prefer_low_shelf:
            bt, bw = "LowShelf", 1.1
        elif idx >= n_f - 3 and prefer_high_shelf:
            bt, bw = "HighShelf", 1.1
        else:
            bt = "Band"
            half = 0.5 * abs(g_pk)
            sgn = 1.0 if g_pk >= 0.0 else -1.0
            lo_i = idx
            while lo_i > 0 and sgn * resid[lo_i] > half:
                lo_i -= 1
            hi_i = idx
            while hi_i < n_f - 1 and sgn * resid[hi_i] > half:
                hi_i += 1
            bw_est = math.log2(
                max(freqs_hz[hi_i], freqs_hz[lo_i] * 1.08) / max(1.0, freqs_hz[lo_i])
            )
            bw = float(np.clip(bw_est, 0.25, 1.8))
        g_clamped = float(np.clip(g_pk, -12.0, 12.0))
        seeds.append((bt, fc, g_clamped, bw))
        mag_sq = _rbj_biquad_mag_sq(bt, fc, g_clamped, bw, w, float(sr))
        resid -= 10.0 * np.log10(np.maximum(mag_sq, 1e-12))
    return seeds


def _fit_parametric_bands_lsq(
    target_db: np.ndarray,
    freqs_hz: np.ndarray,
    seeds: Sequence[tuple[str, float, float, float]],
    *,
    sr: int = 44100,
    max_nfev: int = 75,
) -> tuple[list[dict[str, Any]], float]:
    """Refit parametric RBJ band `(log_freq, gain_db, bw_oct)` via bounded `least_squares`."""
    if not seeds:
        return [], float(np.sqrt(np.mean(target_db**2)))
    sr_f = float(sr)
    f_lo = float(max(20.0, freqs_hz[0] * 0.8))
    f_hi = float(min(20000.0, 0.45 * sr_f))
    ln_lo, ln_hi = math.log(f_lo), math.log(f_hi)
    w = 2.0 * math.pi * freqs_hz / sr_f
    btypes = [s[0] for s in seeds]
    m = len(seeds)

    x0 = np.empty(3 * m, dtype=np.float64)
    lb = np.empty(3 * m, dtype=np.float64)
    ub = np.empty(3 * m, dtype=np.float64)
    for j, (_bt, fc, g, bw) in enumerate(seeds):
        x0[3 * j] = float(np.clip(math.log(max(f_lo, fc)), ln_lo, ln_hi))
        x0[3 * j + 1] = float(np.clip(g, -12.0, 12.0))
        x0[3 * j + 2] = float(np.clip(bw, 0.15, 3.0))
        lb[3 * j], ub[3 * j] = ln_lo, ln_hi
        lb[3 * j + 1], ub[3 * j + 1] = -12.0, 12.0
        lb[3 * j + 2], ub[3 * j + 2] = 0.15, 3.0

    def _residual(x: np.ndarray) -> np.ndarray:
        pred = np.zeros_like(target_db)
        for j, bt in enumerate(btypes):
            fc_j = math.exp(float(x[3 * j]))
            g_j = float(x[3 * j + 1])
            bw_j = float(x[3 * j + 2])
            mag_sq = _rbj_biquad_mag_sq(bt, fc_j, g_j, bw_j, w, sr_f)
            pred += 10.0 * np.log10(np.maximum(mag_sq, 1e-12))
        return pred - target_db

    res = least_squares(
        _residual,
        x0,
        bounds=(lb, ub),
        method="trf",
        ftol=1e-4,
        xtol=1e-4,
        gtol=1e-4,
        max_nfev=int(max_nfev),
    )
    rmse = float(np.sqrt(np.mean(res.fun**2)))
    fitted: list[dict[str, Any]] = []
    for j, bt in enumerate(btypes):
        fc_j = math.exp(float(res.x[3 * j]))
        g_j = float(res.x[3 * j + 1])
        bw_j = float(res.x[3 * j + 2])
        fitted.append(
            {
                "type": bt,
                "freq_hz": round(fc_j, 1),
                "gain_db": round(g_j, 2),
                "bw_oct": round(bw_j, 2),
                "enabled": True,
            }
        )
    return fitted, rmse


def refit_reaeq_bands_safe(
    band_sets: Sequence[Sequence[Mapping[str, Any]]],
    weights: Sequence[float],
    *,
    sr: int = 44100,
    n_freqs: int = DEFAULT_LOG_MAG_N_FREQS,
    max_bands: int = DEFAULT_MAX_EQ_BANDS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Combine donor ReaEQ band lists safely via log-magnitude TF averaging + RBJ refit."""
    wn = _normalize_weights(weights, len(band_sets))
    active_any = any(any(b.get("enabled", True) is not False for b in bs) for bs in band_sets)
    if not active_any:
        return [], {"method": "empty", "rmse_db": 0.0}

    # Fast exact path: aligned frequencies and identical layout across all donors.
    if _bands_aligned(band_sets):
        active_sets = [[b for b in bs if b.get("enabled", True) is not False] for bs in band_sets]
        out_bands: list[dict[str, Any]] = []
        for bi in range(len(active_sets[0])):
            bt = _canonical_band_type(active_sets[0][bi].get("type", "Band"))
            f_avg = math.exp(
                _weighted_mean(
                    [math.log(max(12.0, float(s[bi].get("freq_hz", 1000.0)))) for s in active_sets],
                    wn,
                )
            )
            g_avg = (
                0.0
                if bt in ("HPF", "LPF")
                else _weighted_mean([float(s[bi].get("gain_db", 0.0)) for s in active_sets], wn)
            )
            bw_avg = _weighted_mean(
                [
                    float(s[bi].get("bw_oct", 1.41 if bt in ("HPF", "LPF") else 1.0))
                    for s in active_sets
                ],
                wn,
            )
            if bt not in ("HPF", "LPF") and abs(g_avg) < 0.06:
                continue
            out_bands.append(
                {
                    "type": bt,
                    "freq_hz": round(f_avg, 1),
                    "gain_db": round(g_avg, 2),
                    "bw_oct": round(bw_avg, 2),
                    "enabled": True,
                }
            )
        return out_bands[:max_bands], {"method": "aligned_linear", "rmse_db": 0.0}

    # General non-convex path: average log-magnitude transfer functions & refit RBJ bands.
    freqs = log_spaced_freqs(sr=sr, n_freqs=n_freqs)
    target_db = np.zeros_like(freqs)
    for bs, w in zip(band_sets, wn, strict=False):
        if bs:
            target_db += float(w) * reaeq_log_mag_db(bs, freqs, sr=sr)

    fixed_filters: list[dict[str, Any]] = []
    hpf = _extract_consensus_filter(band_sets, wn, "HPF")
    lpf = _extract_consensus_filter(band_sets, wn, "LPF")
    if hpf is not None and len(fixed_filters) < max_bands:
        fixed_filters.append(hpf)
    if lpf is not None and len(fixed_filters) < max_bands:
        fixed_filters.append(lpf)

    fixed_db = (
        reaeq_log_mag_db(fixed_filters, freqs, sr=sr) if fixed_filters else np.zeros_like(freqs)
    )
    resid_target = target_db - fixed_db
    max_param = max(0, int(max_bands) - len(fixed_filters))

    has_hs = any(_canonical_band_type(b.get("type")) == "HighShelf" for bs in band_sets for b in bs)
    has_ls = any(_canonical_band_type(b.get("type")) == "LowShelf" for bs in band_sets for b in bs)

    if max_param == 0 or float(np.max(np.abs(resid_target))) < 0.06:
        rmse0 = float(np.sqrt(np.mean(resid_target**2)))
        return fixed_filters, {"method": "log_mag_fixed_only", "rmse_db": round(rmse0, 4)}

    seeds_a = _seed_cluster_bands(band_sets, wn, max_param)
    best_bands, best_rmse = _fit_parametric_bands_lsq(resid_target, freqs, seeds_a, sr=sr)

    # Always run residual peak seeding if cluster fit RMSE exceeds 0.15 dB or fewer than max_param bands.
    if best_rmse > 0.15 or not seeds_a:
        seeds_b = _seed_residual_bands(
            resid_target,
            freqs,
            max_param,
            sr=sr,
            prefer_high_shelf=has_hs,
            prefer_low_shelf=has_ls,
        )
        if seeds_b:
            cand_b, rmse_b = _fit_parametric_bands_lsq(resid_target, freqs, seeds_b, sr=sr)
            if rmse_b < best_rmse:
                best_bands, best_rmse = cand_b, rmse_b

    # Drop negligible parametric bands if total response barely changes.
    pruned_param = [b for b in best_bands if abs(float(b["gain_db"])) >= 0.08]
    if len(pruned_param) < len(best_bands):
        resp_p = reaeq_log_mag_db(pruned_param, freqs, sr=sr)
        rmse_p = float(np.sqrt(np.mean((resp_p - resid_target) ** 2)))
        if rmse_p <= max(0.25, best_rmse * 1.15):
            best_bands, best_rmse = pruned_param, rmse_p

    best_bands.sort(key=lambda b: float(b["freq_hz"]))
    merged = ([hpf] if hpf is not None else []) + best_bands + ([lpf] if lpf is not None else [])
    full_resp = reaeq_log_mag_db(merged, freqs, sr=sr)
    full_rmse = float(np.sqrt(np.mean((full_resp - target_db) ** 2)))
    return merged[:max_bands], {
        "method": "log_mag_refit",
        "rmse_db": round(full_rmse, 4),
        "n_bands": len(merged[:max_bands]),
    }


# ---------------------------------------------------------------------------
# 2. Safe Physical-Space Recipe Souping
# ---------------------------------------------------------------------------


def _clamp_jsfx_sliders(js_path: str, sliders: list[float]) -> list[float]:
    spec = DSP_PLUGIN_SPECS.get(str(js_path).strip())
    if spec is None or len(sliders) != len(spec.sliders):
        return sliders
    return [
        float(np.clip(v, s.min_val, s.max_val)) for v, s in zip(sliders, spec.sliders, strict=False)
    ]


def _soup_stem_align_group(
    ops_by_donor: Sequence[Mapping[str, Any] | None],
    weights: Sequence[float],
    track: int,
    *,
    delay_coherence_ms: float = DEFAULT_DELAY_COHERENCE_MS,
) -> dict[str, Any] | None:
    """Soup `alchemist/stem_trim_align`: linear pan, coherent delay guard, majority-vote polarity."""
    present = [(op, w) for op, w in zip(ops_by_donor, weights, strict=False) if op is not None]
    if not present:
        return None
    bals: list[float] = []
    delays: list[float] = []
    pols: list[float] = []
    for op in ops_by_donor:
        if op is None:
            bals.append(0.0)
            delays.append(0.0)
            pols.append(0.0)
        else:
            sl = list(op.get("sliders") or DSP_PLUGIN_SPECS[STEM_ALIGN_JSFX].default_sliders())
            bals.append(float(get_slider_val(STEM_ALIGN_JSFX, sl, "bal_db", 0.0)))
            delays.append(float(get_slider_val(STEM_ALIGN_JSFX, sl, "delay_ms", 0.0)))
            pols.append(
                1.0 if float(get_slider_val(STEM_ALIGN_JSFX, sl, "polarity", 0.0)) >= 0.5 else 0.0
            )

    bal_out = _weighted_mean(bals, weights)
    if (max(delays) - min(delays)) <= float(delay_coherence_ms) + 1e-9:
        delay_out = _weighted_mean(delays, weights)
    else:
        top_idx = max(range(len(weights)), key=lambda i: (weights[i], -i))
        delay_out = delays[top_idx]
    pol_out = 1.0 if _weighted_majority_vote(pols, weights) >= 0.5 else 0.0

    if abs(bal_out) < 0.05 and abs(delay_out) < 0.02 and pol_out < 0.5:
        return None

    donor_name = next(
        (
            str(op.get("custom_name"))
            for op, _ in sorted(present, key=lambda p: -p[1])
            if op.get("custom_name")
        ),
        f"AMX:align@T{track}",
    )
    sl_out = _clamp_jsfx_sliders(STEM_ALIGN_JSFX, [round(bal_out, 3), round(delay_out, 3), pol_out])
    return {
        "op": "insert_jsfx",
        "track": int(track),
        "js_path": STEM_ALIGN_JSFX,
        "sliders": sl_out,
        "custom_name": donor_name,
    }


def _extract_recipe_ops(item: Any) -> list[dict[str, Any]]:
    if isinstance(item, Mapping):
        if "ops" in item and isinstance(item["ops"], Sequence):
            return [dict(o) for o in item["ops"]]
        if "recipe_ops" in item and isinstance(item["recipe_ops"], Sequence):
            return [dict(o) for o in item["recipe_ops"]]
    if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
        return [dict(o) for o in item]
    raise TypeError(f"Expected recipe ops sequence or dict with 'ops', got {type(item).__name__}")


def soup_recipes_safe(
    recipes: Sequence[Sequence[Mapping[str, Any]] | Mapping[str, Any]],
    weights: Sequence[float] | None = None,
    *,
    sr: int = 44100,
    max_eq: int | None = None,
    delay_coherence_ms: float = DEFAULT_DELAY_COHERENCE_MS,
    base_vols: Mapping[int, float] | None = None,
) -> list[dict[str, Any]]:
    """Combine `K >= 1` Alchemist 2.0 `recipe_ops` safely in decoded physical space.

    Guards all 4 non-convex failure modes:
      1. `insert_reaeq`: log-magnitude transfer-function averaging + RBJ refit.
      2. `set_track_phase` & `stem_trim_align.polarity`: weighted majority vote.
      3. `delay_ms`: averaged only when `max(d) - min(d) <= delay_coherence_ms` (0.20 ms);
         otherwise keeps top-weighted donor's delay.
      4. Shared support, discrete JSFX mode majority vote, physical linear averaging,
         and active non-master EQ cap (`max_eq`).
    """
    n = len(recipes)
    if n == 0:
        raise ValueError("soup_recipes_safe requires at least 1 recipe")
    rec_list = [_extract_recipe_ops(r) for r in recipes]
    if n == 1:
        return [copy.deepcopy(o) for o in rec_list[0]]
    wn = _normalize_weights(weights, n)
    top_donor_idx = max(range(n), key=lambda i: (wn[i], -i))

    # Index ops per donor by semantic key
    raw_bypasses: dict[tuple[int, str], tuple[float, dict[str, Any]]] = {}
    vols: dict[int, list[dict[str, Any] | None]] = {}
    pans: dict[int, list[dict[str, Any] | None]] = {}
    phases: dict[int, list[dict[str, Any] | None]] = {}
    delays: dict[int, list[dict[str, Any] | None]] = {}
    aligns: dict[int, list[dict[str, Any] | None]] = {}
    reaeqs: dict[tuple[int, str], list[dict[str, Any] | None]] = {}
    sends: dict[tuple[int, int, int, int, int], list[dict[str, Any] | None]] = {}
    jsfx_groups: dict[tuple[int, str, str], list[dict[str, Any] | None]] = {}
    other_ops: list[tuple[int, float, dict[str, Any]]] = []
    donor_eq_counts: list[int] = []

    for k, ops in enumerate(rec_list):
        eq_cnt_k = 0
        seen_jsfx_k: dict[tuple[int, str, str], int] = {}
        for op in ops:
            kind = str(op.get("op", ""))
            t = int(op.get("track", 0)) if op.get("track") is not None else 0
            if kind in ("set_fx_bypass", "bypass_fx"):
                key_b = (t, str(op.get("fx", op.get("fx_name", ""))).strip().lower())
                prev_w, _ = raw_bypasses.get(key_b, (-1.0, {}))
                if wn[k] > prev_w:
                    raw_bypasses[key_b] = (wn[k], copy.deepcopy(op))
            elif kind == "set_track_vol":
                vols.setdefault(t, [None] * n)[k] = op
            elif kind == "set_track_pan":
                pans.setdefault(t, [None] * n)[k] = op
            elif kind == "set_track_phase":
                phases.setdefault(t, [None] * n)[k] = op
            elif kind == "set_track_delay":
                delays.setdefault(t, [None] * n)[k] = op
            elif kind == "insert_reaeq":
                cn = str(op.get("custom_name", "")).strip()
                key_eq = (t, cn if t == 0 else "")
                reaeqs.setdefault(key_eq, [None] * n)[k] = op
                if t != 0:
                    eq_cnt_k += 1
            elif kind == "add_send":
                key_s = (
                    t,
                    int(op.get("src_track", -1)),
                    int(op.get("src_chan", 0)),
                    int(op.get("dst_chan", 0)),
                    int(op.get("mode", 0)),
                )
                sends.setdefault(key_s, [None] * n)[k] = op
            elif kind == "insert_jsfx":
                jp = str(op.get("js_path", "")).strip()
                if jp == STEM_ALIGN_JSFX:
                    aligns.setdefault(t, [None] * n)[k] = op
                else:
                    cn = str(op.get("custom_name", "")).strip()
                    base_key = (t, jp, cn if t == 0 else jp)
                    occ = seen_jsfx_k.get(base_key, 0)
                    seen_jsfx_k[base_key] = occ + 1
                    full_key = (t, jp, f"{base_key[2]}#{occ}")
                    jsfx_groups.setdefault(full_key, [None] * n)[k] = op
            else:
                other_ops.append((k, wn[k], copy.deepcopy(op)))
        donor_eq_counts.append(eq_cnt_k)

    out_ops: list[dict[str, Any]] = []

    # 0. Bypass ops (e.g. raw_strip)
    for _k_b, (_w, op_b) in sorted(raw_bypasses.items()):
        out_ops.append(op_b)

    # 1. Track volumes (linear dB average)
    for t in sorted(vols):
        arr = vols[t]
        if base_vols is not None and t in base_vols:
            v_vals = [float(op["vol_db"]) if op is not None else float(base_vols[t]) for op in arr]
            v_ws = wn
        else:
            pres = [
                (float(op["vol_db"]), w) for op, w in zip(arr, wn, strict=False) if op is not None
            ]
            if sum(w for _, w in pres) < 0.5 - 1e-9 and len(pres) < n:
                continue
            v_vals = [p[0] for p in pres]
            v_ws = [p[1] for p in pres]
        v_avg = _weighted_mean(v_vals, v_ws)
        ref_op = next(op for op in arr if op is not None)
        out_ops.append(
            {**copy.deepcopy(ref_op), "op": "set_track_vol", "track": t, "vol_db": round(v_avg, 3)}
        )

    # 2. Track pan (linear average)
    for t in sorted(pans):
        arr = pans[t]
        p_vals = [
            float(op.get("pan_db", op.get("pan", 0.0))) if op is not None else 0.0 for op in arr
        ]
        p_avg = _weighted_mean(p_vals, wn)
        ref_op = next(op for op in arr if op is not None)
        pan_key = "pan_db" if "pan_db" in ref_op else "pan"
        out_ops.append(
            {**copy.deepcopy(ref_op), "op": "set_track_pan", "track": t, pan_key: round(p_avg, 4)}
        )

    # 3. Track phase (STRICT weighted majority vote — never interpolate 0/1 to 0.5!)
    for t in sorted(phases):
        arr = phases[t]
        ref_op = next(op for op in arr if op is not None)
        phase_key = next((k for k in ("phase", "invert", "polarity") if k in ref_op), "phase")
        use_bool = isinstance(ref_op.get(phase_key), bool)
        p_vals = [
            (1.0 if bool(op.get(phase_key)) else 0.0) if op is not None else 0.0 for op in arr
        ]
        p_vote = 1 if _weighted_majority_vote(p_vals, wn) >= 0.5 else 0
        out_ops.append(
            {
                **copy.deepcopy(ref_op),
                "op": "set_track_phase",
                "track": t,
                phase_key: bool(p_vote) if use_bool else int(p_vote),
            }
        )

    # 4. Track delay (coherence guard: <= 0.20 ms -> average, else top-weighted donor)
    for t in sorted(delays):
        arr = delays[t]
        d_vals = [float(op.get("delay_ms", 0.0)) if op is not None else 0.0 for op in arr]
        if (max(d_vals) - min(d_vals)) <= float(delay_coherence_ms) + 1e-9:
            d_out = _weighted_mean(d_vals, wn)
        else:
            d_out = d_vals[top_donor_idx]
        ref_op = next(op for op in arr if op is not None)
        out_ops.append(
            {
                **copy.deepcopy(ref_op),
                "op": "set_track_delay",
                "track": t,
                "delay_ms": round(d_out, 3),
            }
        )

    # 5. stem_trim_align (linear pan, coherent delay guard, majority-vote polarity)
    for t in sorted(aligns):
        merged_a = _soup_stem_align_group(aligns[t], wn, t, delay_coherence_ms=delay_coherence_ms)
        if merged_a is not None:
            out_ops.append(merged_a)

    # 6. insert_reaeq (log-magnitude TF refit + max_eq budget cap)
    eff_max_eq = max(donor_eq_counts) if max_eq is None else int(max_eq)
    freqs_eval = log_spaced_freqs(sr=sr, n_freqs=DEFAULT_LOG_MAG_N_FREQS)
    eq_master_ops: list[dict[str, Any]] = []
    eq_stem_cands: list[tuple[float, float, dict[str, Any]]] = []
    for (t, _cn), arr in sorted(reaeqs.items()):
        band_sets = [list(op.get("bands") or ()) if op is not None else [] for op in arr]
        fitted_bands, _meta = refit_reaeq_bands_safe(
            band_sets, wn, sr=sr, n_freqs=DEFAULT_LOG_MAG_N_FREQS, max_bands=DEFAULT_MAX_EQ_BANDS
        )
        if not fitted_bands:
            continue
        best_pres_idx = max(
            (i for i, op in enumerate(arr) if op is not None), key=lambda i: (wn[i], -i)
        )
        cname = str(arr[best_pres_idx].get("custom_name") or f"AMX:eq@T{t}")
        eq_op = {"op": "insert_reaeq", "track": int(t), "custom_name": cname, "bands": fitted_bands}
        if t == 0:
            eq_master_ops.append(eq_op)
        else:
            support_w = sum(wn[i] for i, op in enumerate(arr) if op is not None)
            resp_l2 = float(
                np.sqrt(np.mean(reaeq_log_mag_db(fitted_bands, freqs_eval, sr=sr) ** 2))
            )
            eq_stem_cands.append((support_w, resp_l2, eq_op))

    eq_stem_cands.sort(key=lambda item: (item[0], item[1]), reverse=True)
    for _sw, _l2, eq_op in eq_stem_cands[: max(0, eff_max_eq)]:
        out_ops.append(eq_op)
    out_ops.extend(eq_master_ops)

    # 7. add_send (shared/majority support, linear dB average)
    active_jsfx_tracks: set[int] = set()
    jsfx_out_nonmaster: list[dict[str, Any]] = []
    jsfx_out_master: list[dict[str, Any]] = []
    for (t, jp, _tag), arr in sorted(
        jsfx_groups.items(), key=lambda kv: (kv[0][0] == 0, kv[0][0], kv[0][1], kv[0][2])
    ):
        pres = [(i, op, wn[i]) for i, op in enumerate(arr) if op is not None]
        sup_w = sum(w for _, _, w in pres)
        if t != 0 and sup_w < 0.5 - 1e-9:
            continue
        _best_i, best_op, _ = max(pres, key=lambda item: (item[2], -item[0]))
        n_sl = len(best_op.get("sliders") or ())
        if n_sl == 0:
            continue
        valid_pres = [(i, op, w) for i, op, w in pres if len(op.get("sliders") or ()) == n_sl]
        if not valid_pres:
            continue
        disc = _discrete_slider_indices(jp)
        sl_ws = [w for _, _, w in valid_pres]
        sl_out: list[float] = []
        for si in range(n_sl):
            vals_si = [float(op["sliders"][si]) for _, op, _ in valid_pres]
            if si in disc:
                sl_out.append(_weighted_majority_vote(vals_si, sl_ws))
            else:
                sl_out.append(round(_weighted_mean(vals_si, sl_ws), 4))
        sl_out = _clamp_jsfx_sliders(jp, sl_out)
        merged_js = copy.deepcopy(best_op)
        merged_js["sliders"] = sl_out
        if "quiet_ellip_mono_pct" in best_op:
            q_vals = [
                float(op["quiet_ellip_mono_pct"])
                for _, op, _ in valid_pres
                if "quiet_ellip_mono_pct" in op
            ]
            q_ws = [w for _, op, w in valid_pres if "quiet_ellip_mono_pct" in op]
            if q_vals:
                merged_js["quiet_ellip_mono_pct"] = round(_weighted_mean(q_vals, q_ws), 1)
        if t == 0:
            jsfx_out_master.append(merged_js)
        else:
            jsfx_out_nonmaster.append(merged_js)
            active_jsfx_tracks.add(int(t))

    for (t, src_t, src_c, dst_c, mode_s), arr in sorted(sends.items()):
        pres = [(op, w) for op, w in zip(arr, wn, strict=False) if op is not None]
        if sum(w for _, w in pres) < 0.5 - 1e-9:
            continue
        # Keep sidechain/aux sends only when destination track carries active JSFX or is audio send (mode==0).
        if mode_s != 0 and int(t) not in active_jsfx_tracks:
            continue
        v_db = _weighted_mean(
            [float(op.get("vol_db", 0.0)) for op, _ in pres], [w for _, w in pres]
        )
        out_ops.append(
            {
                "op": "add_send",
                "track": int(t),
                "src_track": int(src_t),
                "vol_db": round(v_db, 3),
                "mode": int(mode_s),
                "src_chan": int(src_c),
                "dst_chan": int(dst_c),
            }
        )

    out_ops.extend(jsfx_out_nonmaster)
    # Preserve top-donor Track-0 ordering if present
    master_order = {
        (str(o.get("js_path", "")), str(o.get("custom_name", ""))): idx
        for idx, o in enumerate(rec_list[top_donor_idx])
        if o.get("op") == "insert_jsfx" and int(o.get("track", -1)) == 0
    }
    jsfx_out_master.sort(
        key=lambda o: master_order.get(
            (str(o.get("js_path", "")), str(o.get("custom_name", ""))), 999
        )
    )
    out_ops.extend(jsfx_out_master)

    # Carry forward unrecognized non-conflicting ops from top-weighted donor only
    for k, _w, op in other_ops:
        if k == top_donor_idx:
            out_ops.append(op)

    return out_ops


# ---------------------------------------------------------------------------
# 3. Greedy Real-Oracle Model Soup
# ---------------------------------------------------------------------------


def _parse_eval_result(raw: Any) -> tuple[bool, float]:
    """Normalize `eval_fn(ops)` return into `(feasible: bool, score: float)`."""
    if isinstance(raw, tuple) and len(raw) == 2:
        a, b = raw
        if isinstance(a, bool):
            return bool(a), float(b)
        return bool(b), float(a)
    if isinstance(raw, Mapping):
        feas = bool(raw.get("feasible", True))
        for k in ("score", "mix_score_v2", "mix_score", "obj"):
            if k in raw and raw[k] is not None:
                return feas, float(raw[k])
        raise ValueError(f"eval_fn mapping missing score key: {sorted(raw.keys())}")
    return True, float(raw)


@dataclass
class GreedySoupResult:
    """Typed output of `greedy_real_oracle_soup`."""

    ops: list[dict[str, Any]]
    score: float
    feasible: bool
    selected_indices: list[int]
    individual_scores: list[dict[str, Any]]
    trace: list[dict[str, Any]]
    best_individual_score: float
    best_individual_feasible: bool
    improved_over_best_single: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": round(float(self.score), 4),
            "feasible": bool(self.feasible),
            "selected_indices": list(self.selected_indices),
            "individual_scores": list(self.individual_scores),
            "trace": list(self.trace),
            "best_individual_score": round(float(self.best_individual_score), 4),
            "best_individual_feasible": bool(self.best_individual_feasible),
            "improved_over_best_single": bool(self.improved_over_best_single),
        }


def greedy_real_oracle_soup(
    candidates: Sequence[Sequence[Mapping[str, Any]] | Mapping[str, Any]],
    eval_fn: Callable[[list[dict[str, Any]]], Any],
    *,
    sr: int = 44100,
    max_eq: int | None = None,
    delay_coherence_ms: float = DEFAULT_DELAY_COHERENCE_MS,
    base_vols: Mapping[int, float] | None = None,
) -> GreedySoupResult:
    """Greedy Model Soup sorted by real `eval_fn(ops)` score (`>= max(individual)` guaranteed)."""
    if not candidates:
        raise ValueError("greedy_real_oracle_soup requires at least 1 candidate")

    scored: list[dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        ops_c = _extract_recipe_ops(cand)
        feas, sc = _parse_eval_result(eval_fn(copy.deepcopy(ops_c)))
        if not math.isfinite(sc):
            feas, sc = False, -1e9
        scored.append({"idx": idx, "ops": ops_c, "feasible": feas, "score": sc})

    scored.sort(key=lambda item: (item["feasible"], item["score"], -item["idx"]), reverse=True)
    ind_summary = [
        {
            "idx": int(it["idx"]),
            "feasible": bool(it["feasible"]),
            "score": round(float(it["score"]), 4),
        }
        for it in scored
    ]

    best = scored[0]
    active_ops_list: list[list[dict[str, Any]]] = [best["ops"]]
    selected: list[int] = [int(best["idx"])]
    best_ops = [copy.deepcopy(o) for o in best["ops"]]
    best_key = (bool(best["feasible"]), float(best["score"]))
    trace: list[dict[str, Any]] = [
        {
            "step": 0,
            "added_idx": int(best["idx"]),
            "accepted": True,
            "feasible": best_key[0],
            "score": round(best_key[1], 4),
            "soup_size": 1,
        }
    ]

    for step_i, cand in enumerate(scored[1:], start=1):
        trial_ops = soup_recipes_safe(
            [*active_ops_list, cand["ops"]],
            sr=sr,
            max_eq=max_eq,
            delay_coherence_ms=delay_coherence_ms,
            base_vols=base_vols,
        )
        t_feas, t_sc = _parse_eval_result(eval_fn(copy.deepcopy(trial_ops)))
        t_key = (bool(t_feas), float(t_sc)) if math.isfinite(t_sc) else (False, -1e9)
        accepted = t_key > best_key
        if accepted:
            active_ops_list.append(cand["ops"])
            selected.append(int(cand["idx"]))
            best_ops = trial_ops
            best_key = t_key
        trace.append(
            {
                "step": step_i,
                "added_idx": int(cand["idx"]),
                "accepted": accepted,
                "feasible": t_key[0],
                "score": round(t_key[1], 4),
                "soup_size": len(active_ops_list),
            }
        )

    orig_best_key = (bool(best["feasible"]), float(best["score"]))
    return GreedySoupResult(
        ops=best_ops,
        score=float(best_key[1]),
        feasible=bool(best_key[0]),
        selected_indices=selected,
        individual_scores=ind_summary,
        trace=trace,
        best_individual_score=float(orig_best_key[1]),
        best_individual_feasible=bool(orig_best_key[0]),
        improved_over_best_single=(best_key > orig_best_key),
    )


# ---------------------------------------------------------------------------
# 4. Archetype-Diverse Seed Perturbations & 2-Rung ASHA Soup
# ---------------------------------------------------------------------------


def _spec_field(sp: Any, key: str, default: Any = None) -> Any:
    if isinstance(sp, Mapping):
        return sp.get(key, default)
    return getattr(sp, key, default)


def _spec_family(sp: Any) -> str:
    role = str(_spec_field(sp, "role", "other")).strip().lower()
    if role in _FAMILY_ALIASES:
        return _FAMILY_ALIASES[role]
    name = str(_spec_field(sp, "name", "")).strip().lower()
    for tok, fam in (
        ("kick", "drums"),
        ("snare", "drums"),
        ("drum", "drums"),
        ("cym", "drums"),
        ("oh", "drums"),
        ("tom", "drums"),
        ("bass", "bass"),
        ("sub", "bass"),
        ("808", "bass"),
        ("gtr", "guitars"),
        ("guitar", "guitars"),
        ("lead", "guitars"),
        ("vox", "vocals"),
        ("vocal", "vocals"),
    ):
        if tok in name:
            return fam
    return "other"


_ARCHETYPE_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "name": "neutral",
        "label": "Neutral Anchor",
        "description": "Zero-perturbation anchor preserving the baseline / HyperNet warmstart.",
        "fader_db": {},
        "eq_db": {},
        "pan_db": {},
        "room_send": 0.0,
    },
    {
        "name": "guitar_forward",
        "label": "Guitar-Forward / Carved Bass Mid",
        "description": "Guitars +1.8 dB & slightly wider; bass mids -1.5 dB for riff clarity; drums -0.5 dB.",
        "fader_db": {"guitars": 1.8, "bass": -0.2, "drums": -0.5},
        "eq_db": {"bass": {"g_mid": -1.5, "g_lm": -0.4}, "guitars": {"g_pr": 0.8, "g_air": 0.5}},
        "pan_db": {"guitars": 0.6},
        "room_send": 0.0,
    },
    {
        "name": "bass_tight",
        "label": "Bass-Tight / Low-Mid Articulation",
        "description": "Bass +1.8 dB with +1.4 dB mid articulation; guitars tucked -0.8 dB with -1.0 dB low-mid carve.",
        "fader_db": {"bass": 1.8, "guitars": -0.8, "drums": -0.2},
        "eq_db": {"bass": {"g_mid": 1.4, "g_pr": 0.6}, "guitars": {"g_lm": -1.0}},
        "pan_db": {},
        "room_send": 0.0,
    },
    {
        "name": "drum_punch",
        "label": "Drum-Punch / Open Pocket",
        "description": "Drums +1.6 dB with +1.0 dB presence / +0.6 dB air and +0.06 room send boost.",
        "fader_db": {"drums": 1.6, "guitars": -0.6, "bass": -0.4},
        "eq_db": {"drums": {"g_pr": 1.0, "g_air": 0.6}},
        "pan_db": {},
        "room_send": 0.06,
    },
)


def build_archetype_seed_deltas(
    specs: Sequence[Any],
    n_starts: int = 4,
) -> list[dict[str, Any]]:
    """Produce deterministic complementary archetype starting perturbations aligned to `specs`."""
    count = max(1, int(n_starts))
    fams = [_spec_family(sp) for sp in specs]
    tids = [
        int(_spec_field(sp, "track_idx", _spec_field(sp, "orig", i))) for i, sp in enumerate(specs)
    ]
    room_oks = [
        bool(_spec_field(sp, "room_ok", fams[i] in ("drums", "guitars", "vocals")))
        for i, sp in enumerate(specs)
    ]
    pan_oks = [bool(_spec_field(sp, "pan_ok", True)) for i, sp in enumerate(specs)]

    templates: list[dict[str, Any]] = [copy.deepcopy(t) for t in _ARCHETYPE_TEMPLATES[:count]]
    # Deterministically extend beyond 4 archetypes using golden-ratio quasi-random macro offsets
    for extra_i in range(len(templates), count):
        phi = (extra_i * 0.61803398875) % 1.0
        g_off = round(2.2 * (math.sin(2.0 * math.pi * phi)), 2)
        b_off = round(2.0 * (math.cos(2.0 * math.pi * phi)), 2)
        d_off = round(1.5 * (math.sin(4.0 * math.pi * phi + 0.7)), 2)
        templates.append(
            {
                "name": f"explore_{extra_i}",
                "label": f"Quasi-Random Macro Seed {extra_i}",
                "description": f"Deterministic macro perturbation (gtr={g_off:+.2f}, bass={b_off:+.2f}, drm={d_off:+.2f} dB).",
                "fader_db": {"guitars": g_off, "bass": b_off, "drums": d_off},
                "eq_db": {
                    "bass": {"g_mid": round(0.7 * b_off, 2)},
                    "guitars": {"g_pr": round(0.4 * g_off, 2)},
                },
                "pan_db": {},
                "room_send": round(max(0.0, 0.04 * (0.5 + 0.5 * math.cos(3.0 * math.pi * phi))), 3),
            }
        )

    out: list[dict[str, Any]] = []
    for tpl in templates:
        f_map = tpl["fader_db"]
        e_map = tpl["eq_db"]
        p_map = tpl["pan_db"]
        r_boost = float(tpl["room_send"])
        fader_vec = [round(float(f_map.get(fam, 0.0)), 3) for fam in fams]
        eq_vecs: dict[str, list[float]] = {
            bk: [round(float((e_map.get(fam) or {}).get(bk, 0.0)), 3) for fam in fams]
            for bk in ("g_lm", "g_mid", "g_pr", "g_air")
        }
        pan_vec = [
            round(float(p_map.get(fam, 0.0)) if pan_oks[i] else 0.0, 3)
            for i, fam in enumerate(fams)
        ]
        room_vec = [
            round(r_boost if (room_oks[i] and fams[i] == "drums") else 0.0, 4)
            for i in range(len(specs))
        ]
        out.append(
            {
                "name": str(tpl["name"]),
                "label": str(tpl["label"]),
                "description": str(tpl["description"]),
                "fader_delta_db": fader_vec,
                "fader_by_track": {
                    tids[i]: fader_vec[i] for i in range(len(tids)) if abs(fader_vec[i]) > 1e-6
                },
                "eq_delta_db": eq_vecs,
                "pan_delta_db": pan_vec,
                "room_send_delta": room_vec,
            }
        )
    return out


def apply_archetype_seed_delta(graph: Any, seed_delta: Mapping[str, Any] | None) -> bool:
    """Apply an archetype perturbation safely in-place to a `DiffMixGraph` under `no_grad`."""
    if not seed_delta:
        return False

    f_vec = seed_delta.get("fader_delta_db") or ()
    eq_vecs = seed_delta.get("eq_delta_db") or {}
    r_vec = seed_delta.get("room_send_delta") or ()
    if not f_vec:
        return False

    with torch.no_grad():
        n = min(len(f_vec), int(graph.fader_db.shape[0]))
        dev = graph.fader_db.device
        dt = graph.fader_db.dtype
        df = torch.tensor(f_vec[:n], dtype=dt, device=dev)
        lo = graph.fader_lo[:n]
        hi = graph.fader_lim[:n]
        graph.fader_db[:n].copy_(torch.clamp(graph.fader_db[:n] + df, lo, hi))

        if hasattr(graph, "eq_block") and hasattr(graph, "eq_lim"):
            eq_lim = graph.eq_lim[:n].clamp(min=1e-6)
            has_eq = graph.eq_lim[:n] > 1e-4
            n_cols = int(graph.eq_block.shape[1]) - 1
            col_keys = (
                ("g_lm", "g_mid", "g_pr", "g_air") if n_cols == 4 else ("g_lm", "g_pr", "g_air")
            )
            for ci, bk in enumerate(col_keys, start=1):
                vals = eq_vecs.get(bk) or ()
                if not vals:
                    continue
                dv = torch.tensor(vals[:n], dtype=dt, device=dev)
                if float(dv.abs().max().item()) <= 1e-6:
                    continue
                scale = eq_lim
                if bk == "g_air" and hasattr(graph, "g_air_hi"):
                    scale = torch.where(dv >= 0.0, graph.g_air_hi[:n].clamp(min=1e-6), eq_lim)
                delta_norm = torch.where(has_eq, dv / scale, torch.zeros_like(dv))
                graph.eq_block[:n, ci].copy_(
                    torch.clamp(graph.eq_block[:n, ci] + delta_norm, -1.0, 1.0)
                )

        if r_vec and hasattr(graph, "room_send") and hasattr(graph, "room_send_cap"):
            dr = torch.tensor(r_vec[:n], dtype=dt, device=dev)
            if float(dr.abs().max().item()) > 1e-6:
                rm = graph.room_mask[:n] if hasattr(graph, "room_mask") else torch.ones_like(dr)
                rcap = graph.room_send_cap[:n]
                graph.room_send[:n].copy_(
                    torch.clamp(graph.room_send[:n] + dr * rm, torch.zeros_like(rcap), rcap)
                )
    return True


@dataclass
class AshaSoupResult:
    """Typed output of `run_two_rung_asha_soup`."""

    winner_ops: list[dict[str, Any]]
    winner_score: float
    winner_feasible: bool
    promoted_names: list[str]
    rung0_summary: list[dict[str, Any]]
    rung1_summary: list[dict[str, Any]]
    soup_result: GreedySoupResult
    winner_payload: Any = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "winner_score": round(float(self.winner_score), 4),
            "winner_feasible": bool(self.winner_feasible),
            "promoted_names": list(self.promoted_names),
            "rung0": list(self.rung0_summary),
            "rung1": list(self.rung1_summary),
            "soup": self.soup_result.to_dict(),
        }


def _unpack_run_output(raw: Any) -> tuple[list[dict[str, Any]], Any]:
    if isinstance(raw, Mapping) and "ops" in raw:
        return [dict(o) for o in raw["ops"]], raw
    if hasattr(raw, "recipe_ops"):
        return [dict(o) for o in raw.recipe_ops], raw
    return _extract_recipe_ops(raw), raw


def run_two_rung_asha_soup(
    seed_deltas: Sequence[Mapping[str, Any]],
    run_start_fn: Callable[..., Any],
    eval_fn: Callable[[list[dict[str, Any]]], Any],
    *,
    promote_k: int = 2,
    sr: int = 44100,
    rung0_sr: int = 24000,
    max_eq: int | None = None,
    delay_coherence_ms: float = DEFAULT_DELAY_COHERENCE_MS,
    base_vols: Mapping[int, float] | None = None,
) -> AshaSoupResult:
    """2-Rung ASHA multi-start search followed by Safe Physical-Space Greedy Model Soup.

    Rung 0 runs all `M` archetype-diverse starts at `rung0_sr` (default 24 kHz),
    screens via `eval_fn(ops)`, promotes top `promote_k` (default 2) to Rung 1 at
    full `sr`, then runs `greedy_real_oracle_soup` over promoted finalists.
    """
    if not seed_deltas:
        raise ValueError("run_two_rung_asha_soup requires at least 1 seed_delta")

    k_prom = max(1, min(int(promote_k), len(seed_deltas)))
    r0_records: list[dict[str, Any]] = []
    for idx, sd in enumerate(seed_deltas):
        raw = run_start_fn(sd, rung=0, sr=int(rung0_sr))
        ops, payload = _unpack_run_output(raw)
        feas, sc = _parse_eval_result(eval_fn(copy.deepcopy(ops)))
        r0_records.append(
            {
                "idx": idx,
                "name": str(sd.get("name", f"start_{idx}")),
                "seed_delta": sd,
                "ops": ops,
                "payload": payload,
                "feasible": bool(feas),
                "score": float(sc) if math.isfinite(sc) else -1e9,
            }
        )

    r0_sorted = sorted(
        r0_records, key=lambda r: (r["feasible"], r["score"], -r["idx"]), reverse=True
    )
    promoted = r0_sorted[:k_prom]
    promoted_names = [r["name"] for r in promoted]

    r1_records: list[dict[str, Any]] = []
    for rec in promoted:
        raw1 = run_start_fn(rec["seed_delta"], rung=1, sr=int(sr), prev_result=rec["payload"])
        ops1, payload1 = _unpack_run_output(raw1)
        feas1, sc1 = _parse_eval_result(eval_fn(copy.deepcopy(ops1)))
        r1_records.append(
            {
                "idx": rec["idx"],
                "name": rec["name"],
                "ops": ops1,
                "payload": payload1,
                "feasible": bool(feas1),
                "score": float(sc1) if math.isfinite(sc1) else -1e9,
            }
        )

    soup_res = greedy_real_oracle_soup(
        [r["ops"] for r in r1_records],
        eval_fn,
        sr=sr,
        max_eq=max_eq,
        delay_coherence_ms=delay_coherence_ms,
        base_vols=base_vols,
    )
    lead_payload = r1_records[soup_res.selected_indices[0]]["payload"]

    r0_summary = [
        {
            "idx": r["idx"],
            "name": r["name"],
            "feasible": r["feasible"],
            "score": round(r["score"], 4),
            "promoted": r["name"] in promoted_names,
        }
        for r in r0_sorted
    ]
    r1_summary = [
        {
            "idx": r["idx"],
            "name": r["name"],
            "feasible": r["feasible"],
            "score": round(r["score"], 4),
        }
        for r in r1_records
    ]
    return AshaSoupResult(
        winner_ops=soup_res.ops,
        winner_score=soup_res.score,
        winner_feasible=soup_res.feasible,
        promoted_names=promoted_names,
        rung0_summary=r0_summary,
        rung1_summary=r1_summary,
        soup_result=soup_res,
        winner_payload=lead_payload,
    )


__all__ = [
    "DEFAULT_DELAY_COHERENCE_MS",
    "DEFAULT_LOG_MAG_N_FREQS",
    "DEFAULT_MAX_EQ_BANDS",
    "AshaSoupResult",
    "GreedySoupResult",
    "apply_archetype_seed_delta",
    "build_archetype_seed_deltas",
    "greedy_real_oracle_soup",
    "log_spaced_freqs",
    "reaeq_log_mag_db",
    "refit_reaeq_bands_safe",
    "run_two_rung_asha_soup",
    "soup_recipes_safe",
]
