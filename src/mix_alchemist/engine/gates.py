#!/usr/bin/env python3
"""Layer-A physical & anti-Goodhart hard invariant gates, KP3 rhythm checks & raw-strip helper."""

from __future__ import annotations

import hashlib
import math
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import scipy.signal as sig

from mix_alchemist.audit.full_song_integrity_audit import (
    audit_audio_integrity,
    precompute_reference_context,
)
from mix_alchemist.audit.rating_v2 import (
    _attack_decay_asymmetry,
    _bass_di_amp_phase_250hz,
    _comb_cepstrum_ratio,
    _flat_top_clip_pct,
    _pumping_1_6hz,
    _whistle_1_12_oct,
)
from mix_alchemist.audit.scorer import _compute_stereo_metrics
from mix_alchemist.engine.dsp_utils import (
    SR_DEFAULT,
    compute_fast_true_peak_dbtp,
    ensure_stereo_f32,
    extract_window_dsp,
    measure_lufs,
)

HOLDOUT_REGRESS_MARGIN_V5, GUITAR_MEAN_DRIFT_LIMIT_DB, GUITAR_WINDOW_SOFT_LIMIT_DB = (
    1.50,
    1.45,
    1.75,
)
_MIX_JS_TOKENS, _CREATIVE_TOKENS = (
    ("alchemist/", "sstillwell/", "loser/"),
    (
        "distortion",
        "reverb",
        "delay",
        "chorus",
        "phaser",
        "flanger",
        "amp_sim",
        "plate_verb",
        "amp",
        "cab",
    ),
)
_CACHE_LOCK, _CACHE_MAX = threading.Lock(), 24
_ORIG_CTX_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_ORIG_DSP_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_ORIG_PUMP_CACHE: OrderedDict[str, tuple[float, float]] = OrderedDict()
_ORIG_KP3_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_ORIG_INT_FLAGS_CACHE: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()


def _lru_get_or_set(
    cache: OrderedDict[str, Any], prefix: str, orig: np.ndarray, sr: int, fn: Any
) -> Any:
    x0 = ensure_stereo_f32(orig)
    key = f"{prefix}:{sr}:{x0.shape}:{hashlib.blake2b(x0[:: max(1, len(x0) // 16384)].tobytes(), digest_size=12).hexdigest()}"
    with _CACHE_LOCK:
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
    val = fn(x0)
    with _CACHE_LOCK:
        cache[key] = val
        if len(cache) > _CACHE_MAX:
            cache.popitem(last=False)
    return val


def _get_orig_dsp_cached(orig: np.ndarray, sr: int) -> dict[str, Any]:
    return _lru_get_or_set(
        _ORIG_DSP_CACHE, "dsp", orig, sr, lambda x0: extract_window_dsp(x0, sr=sr)
    )


def _get_orig_integrity_ctx(orig: np.ndarray, sr: int) -> dict[str, Any]:
    return _lru_get_or_set(
        _ORIG_CTX_CACHE, "ctx", orig, sr, lambda x0: precompute_reference_context(x0, sr=sr)
    )


def _get_orig_pump_cached(orig: np.ndarray, sr: int) -> tuple[float, float]:
    return _lru_get_or_set(_ORIG_PUMP_CACHE, "pump", orig, sr, lambda x0: _pumping_1_6hz(x0, sr=sr))


def _get_orig_kp3_detail_cached(orig: np.ndarray, sr: int) -> dict[str, Any]:
    return _lru_get_or_set(
        _ORIG_KP3_CACHE, "kp3d", orig, sr, lambda x0: compute_kick_pump_detail(x0, sr=sr, kick=None)
    )


def _get_orig_integrity_flags(orig: np.ndarray, sr: int) -> list[dict[str, Any]]:
    return _lru_get_or_set(
        _ORIG_INT_FLAGS_CACHE,
        "int_flags",
        orig,
        sr,
        lambda x0: (
            list(
                audit_audio_integrity(
                    x0, orig_audio=x0, sr=sr, orig_ctx=_get_orig_integrity_ctx(x0, sr), label="orig"
                ).get("flags", [])
            )
            if len(x0) / sr >= 6.5
            else []
        ),
    )


def compute_kick_pump_detail(
    mix: np.ndarray, sr: int = SR_DEFAULT, kick: np.ndarray | None = None
) -> dict[str, Any]:
    """Dual-mode `stem_meter`-exact KP3 (`5 ms`, phase-invariant `25 ms` RMS, `HPF 160 Hz`, peak density)."""
    z = {"kp3_5ms": 0.0, "kp3_25ms": 0.0, "kp3_hp160": 0.0, "n_peaks": 0, "density_hz": 0.0}
    x = ensure_stereo_f32(mix)
    mix_mono = 0.5 * (x[:, 0].astype(np.float64) + x[:, 1].astype(np.float64))
    step = max(1, int(0.005 * sr))
    n_blk = len(mix_mono) // step
    if len(mix_mono) < sr or n_blk < 30:
        return z
    if kick is not None:
        xk = ensure_stereo_f32(kick)
        n_blk = min(n_blk, len(xk) // step)
        if n_blk < 30:
            return z
        mix_m, k_sig = (
            mix_mono[: n_blk * step],
            np.abs(
                0.5
                * (
                    xk[: n_blk * step, 0].astype(np.float64)
                    + xk[: n_blk * step, 1].astype(np.float64)
                )
            ),
        )
    else:
        mix_m = mix_mono[: n_blk * step]
        k_sig = np.abs(
            sig.sosfilt(
                sig.butter(3, [45.0, min(115.0, 0.45 * sr)], btype="bandpass", fs=sr, output="sos"),
                mix_m,
            )
        )
    if float(np.max(k_sig)) < 1e-3:
        return z
    k_env = np.max(k_sig.reshape(n_blk, step), axis=1)
    thr = max(float(np.percentile(k_env, 92)) * 0.65, 1e-3)
    peaks, _ = sig.find_peaks(
        np.concatenate(([0.0], k_env)), height=thr, distance=int(0.14 / 0.005)
    )
    peaks = peaks - 1
    n_pk, dens = int(len(peaks)), round(len(peaks) / max(len(x) / float(sr), 1e-3), 3)
    if n_pk < 3:
        return {
            "kp3_5ms": 0.0,
            "kp3_25ms": 0.0,
            "kp3_hp160": 0.0,
            "n_peaks": n_pk,
            "density_hz": dens,
        }

    def _dips(env: np.ndarray) -> float:
        dips = [
            -d
            for p in peaks
            if p >= 6
            and p + 16 < len(env)
            and (pre := float(np.mean(env[p - 6 : p - 1]))) > 1e-4
            and (d := 20.0 * math.log10(max(float(np.min(env[p + 2 : p + 14])) / pre, 1e-4))) < 0.0
        ]
        return round(float(np.mean(dips)), 3) if dips else 0.0

    t_sq = np.mean((mix_m**2).reshape(n_blk, step), axis=1)
    env5 = np.sqrt(np.maximum(t_sq, 1e-12))
    cs25 = np.concatenate(([0.0], np.cumsum(np.pad(t_sq, (2, 2), mode="edge"))))
    env25 = np.sqrt(np.maximum((cs25[5:] - cs25[:-5]) / 5.0, 1e-12))
    hp_m = sig.sosfilt(
        sig.butter(4, min(160.0, 0.45 * sr), btype="highpass", fs=sr, output="sos"), mix_m
    )
    env_hp = np.sqrt(np.maximum(np.mean((hp_m**2).reshape(n_blk, step), axis=1), 1e-12))
    return {
        "kp3_5ms": _dips(env5),
        "kp3_25ms": _dips(env25),
        "kp3_hp160": _dips(env_hp),
        "n_peaks": n_pk,
        "density_hz": dens,
    }


def compute_kick_pump_db(
    mix: np.ndarray, sr: int = SR_DEFAULT, kick: np.ndarray | None = None
) -> float:
    """Measure exact `stem_meter.py`-compatible fullband kick-pump depth (KP3, dB)."""
    return float(compute_kick_pump_detail(mix, sr=sr, kick=kick)["kp3_5ms"])


def discover_steady_groove_probes(
    x0_full: np.ndarray, kick_stem: np.ndarray | None, sr: int, n_probes: int = 3
) -> list[dict[str, float]]:
    """Song-agnostic steady-groove KP3 probe discovery (0 hardcodes; `n_probes<=0` returns all clean)."""
    x0, xk = (
        ensure_stereo_f32(x0_full),
        (ensure_stereo_f32(kick_stem) if kick_stem is not None else None),
    )
    n = min(len(x0), len(xk)) if xk is not None else len(x0)
    dur_s = n / float(max(sr, 1))
    if n < sr:
        return []
    if dur_s >= 90.0:
        win_s, hop_s, t0, t_end = 25.0, 30.0, 10.0, dur_s - 5.0
    else:
        np_eff = max(float(n_probes if n_probes > 0 else 3), 1.0)
        win_s = min(dur_s, min(12.0, max(4.0, dur_s / np_eff)))
        hop_s = (
            max(2.0, min(win_s, (dur_s - win_s) / max(np_eff * 2.0, 3.0)))
            if dur_s > win_s + 0.5
            else win_s
        )
        t0, t_end = 0.0, dur_s
    cands: list[dict[str, float]] = []
    t = t0
    while t + win_s <= t_end + 1e-6:
        i0, i1 = int(round(t * sr)), min(n, int(round((t + win_s) * sr)))
        if i1 - i0 >= sr and (lu := float(measure_lufs(x0[i0:i1], sr=sr))) > -50.0:
            det = compute_kick_pump_detail(
                x0[i0:i1], sr=sr, kick=(xk[i0:i1] if xk is not None else None)
            )
            cands.append(
                {
                    "start_s": round(float(t), 3),
                    "dur_s": round((i1 - i0) / float(sr), 3),
                    "orig_kp3_5ms": float(det["kp3_5ms"]),
                    "orig_kp3_25ms": float(det["kp3_25ms"]),
                    "orig_kp3_hp160": float(det["kp3_hp160"]),
                    "lufs": round(lu, 3),
                    "density_hz": float(det["density_hz"]),
                    "n_peaks": float(det["n_peaks"]),
                }
            )
        t += hop_s
        if hop_s <= 0.0 or t0 == t_end:
            break
    if not cands:
        det = compute_kick_pump_detail(x0[:n], sr=sr, kick=(xk[:n] if xk is not None else None))
        return [
            {
                "start_s": 0.0,
                "dur_s": round(dur_s, 3),
                "orig_kp3_5ms": float(det["kp3_5ms"]),
                "orig_kp3_25ms": float(det["kp3_25ms"]),
                "orig_kp3_hp160": float(det["kp3_hp160"]),
                "lufs": round(float(measure_lufs(x0[:n], sr=sr)), 3),
            }
        ]
    pk_lu = max(c["lufs"] for c in cands)
    clean = (
        [
            c
            for c in cands
            if c["lufs"] >= pk_lu - 4.5 and c["density_hz"] >= 1.0 and c["orig_kp3_5ms"] <= 3.3
        ]
        or [
            c
            for c in cands
            if c["lufs"] >= pk_lu - 6.0 and c["density_hz"] >= 0.6 and c["orig_kp3_5ms"] <= 3.8
        ]
        or [c for c in cands if c["n_peaks"] >= 3]
        or cands
    )
    if n_probes <= 0 or len(clean) <= n_probes:
        return sorted(clean, key=lambda c: c["start_s"])

    def _sc(c):
        return float(c["lufs"] - 0.8 * c["orig_kp3_5ms"])

    picked, used = [], set()
    for bi in range(n_probes):
        lo, hi = bi * dur_s / float(n_probes), (bi + 1) * dur_s / float(n_probes)
        if pool := [c for c in clean if lo <= c["start_s"] < hi and c["start_s"] not in used]:
            best = max(pool, key=_sc)
            picked.append(best)
            used.add(best["start_s"])
    for c in sorted(clean, key=_sc, reverse=True):
        if len(picked) >= n_probes:
            break
        if c["start_s"] not in used:
            picked.append(c)
            used.add(c["start_s"])
    return sorted(picked, key=lambda c: c["start_s"])


def select_steady_groove_windows(
    win_auds: Mapping[str, np.ndarray],
    kick_wins: Mapping[str, np.ndarray] | None,
    sr: int,
    *,
    max_orig_kp3: float = 3.0,
    min_peaks: int = 5,
) -> dict[str, dict[str, float]]:
    """Filter candidate section windows to steady-groove KP3 probes (`density>=1.0`, `lufs>=pk-4.5`, `orig_kp3<=3.0`)."""
    cands: list[tuple[str, dict[str, float]]] = []
    for wid, arr in win_auds.items():
        if (lu := float(measure_lufs(arr, sr=sr))) <= -50.0:
            continue
        det = compute_kick_pump_detail(arr, sr=sr, kick=(kick_wins.get(wid) if kick_wins else None))
        if int(det["n_peaks"]) >= 3:
            cands.append(
                (
                    str(wid),
                    {
                        "orig_kp3_5ms": float(det["kp3_5ms"]),
                        "orig_kp3_25ms": float(det["kp3_25ms"]),
                        "orig_kp3_hp160": float(det["kp3_hp160"]),
                        "lufs": round(lu, 3),
                        "density_hz": float(det["density_hz"]),
                        "n_peaks": float(det["n_peaks"]),
                    },
                )
            )
    if not cands:
        return {}
    pk_lu = max(d["lufs"] for _, d in cands)
    clean = [
        (w, d)
        for w, d in cands
        if d["lufs"] >= pk_lu - 4.5
        and d["density_hz"] >= 1.0
        and d["n_peaks"] >= min_peaks
        and d["orig_kp3_5ms"] <= float(max_orig_kp3)
    ]
    if not clean:
        clean = [
            (w, d)
            for w, d in cands
            if d["lufs"] >= pk_lu - 6.0
            and d["density_hz"] >= 0.65
            and d["n_peaks"] >= 4
            and d["orig_kp3_5ms"] <= float(max_orig_kp3) + 0.5
        ]
    if not clean:
        clean = [
            (w, d)
            for w, d in cands
            if d["density_hz"] >= 0.65
            and d["n_peaks"] >= 4
            and d["orig_kp3_5ms"] <= float(max_orig_kp3) + 0.8
        ]
    return dict(clean)


def evaluate_dual_kp3(
    mix_wins: Mapping[str, np.ndarray],
    kick_wins: Mapping[str, np.ndarray],
    orig_ref: Mapping[str, Mapping[str, float]],
    sr: int = SR_DEFAULT,
) -> dict[str, Any]:
    """LR4-immune Dual-KP3 referee evaluated on aggregate steady-kick groove windows (`density>=0.65 Hz`, `n_peaks>=4`)."""
    k5_clean, k5_all, d5_dirty, d25_l, dhp_l, khp_l, ohp_l, fails = [], [], [], [], [], [], [], []
    for wid, marr in mix_wins.items():
        det = compute_kick_pump_detail(
            marr, sr=sr, kick=(kick_wins.get(wid) if kick_wins else None)
        )
        if int(det["n_peaks"]) < 4 or float(det["density_hz"]) < 0.65:
            continue
        k5, k25, khp, oref = (
            float(det["kp3_5ms"]),
            float(det["kp3_25ms"]),
            float(det["kp3_hp160"]),
            ((orig_ref or {}).get(wid) or {}),
        )
        o5, o25, ohp = (
            oref.get("orig_kp3_5ms", oref.get("kp3_5ms")),
            oref.get("orig_kp3_25ms", oref.get("kp3_25ms")),
            oref.get("orig_kp3_hp160", oref.get("kp3_hp160")),
        )
        k5_all.append(k5)
        khp_l.append(khp)
        if o5 is None or float(o5) <= 3.3:
            k5_clean.append(k5)
        else:
            d5_dirty.append(k5 - float(o5))
        if ohp is not None:
            ohp_l.append(float(ohp))
            dhp_l.append(khp - float(ohp))
        if o25 is not None:
            d25_l.append(k25 - float(o25))
    if not k5_all:
        return {
            "kp3_steady_5ms": 0.0,
            "kp3_25ms_delta": 0.0,
            "kp3_hp160_delta": 0.0,
            "kp3_hp160_mean": 0.0,
            "kp3_hp160_max": 0.0,
            "lr4_exempt": False,
            "passed": True,
            "failures": [],
        }
    kp3_steady = round(float(np.mean(k5_clean or k5_all)), 4)
    kp3_d25, kp3_dhp = (
        (round(float(np.mean(d25_l)), 4) if d25_l else 0.0),
        (round(float(np.mean(dhp_l)), 4) if dhp_l else 0.0),
    )
    kp3_hp_mean, kp3_hp_max = (
        (round(float(np.mean(khp_l)), 4) if khp_l else 0.0),
        (round(float(max(khp_l)), 4) if khp_l else 0.0),
    )
    hp_lim_agg = max(2.85, float(np.mean(ohp_l)) + 0.45) if ohp_l else 2.85
    if khp_l and kp3_hp_mean > hp_lim_agg:
        fails.append(f"kp3_hp160:{kp3_hp_mean:.2f}>{hp_lim_agg:.2f}")
    if dhp_l and kp3_dhp > 0.55:
        fails.append(f"kp3_hp160_delta:{kp3_dhp:+.2f}>+0.55")
    if d25_l and kp3_d25 > 0.25:
        fails.append(f"kp3_25ms_delta:{kp3_d25:+.2f}>+0.25")
    lr4_exempt = bool(
        dhp_l
        and d25_l
        and kp3_dhp <= 0.25
        and kp3_d25 <= 0.20
        and (not khp_l or kp3_hp_mean <= hp_lim_agg)
    )
    if k5_clean and kp3_steady > 2.55 and not lr4_exempt:
        fails.append(f"kp3_steady_5ms:{kp3_steady:.2f}>2.55")
    elif (not k5_clean) and d5_dirty and float(np.mean(d5_dirty)) > 0.35 and not lr4_exempt:
        fails.append(f"kp3_steady_delta:{float(np.mean(d5_dirty)):+.2f}>+0.35")
    return {
        "kp3_steady_5ms": kp3_steady,
        "kp3_25ms_delta": kp3_d25,
        "kp3_hp160_delta": kp3_dhp,
        "kp3_hp160_mean": kp3_hp_mean,
        "kp3_hp160_max": kp3_hp_max,
        "lr4_exempt": lr4_exempt,
        "passed": len(fails) == 0,
        "failures": fails,
    }


def evaluate_section_kp3_gate(
    mix: np.ndarray,
    *,
    orig: np.ndarray | None = None,
    kick: np.ndarray | None = None,
    orig_kick: np.ndarray | None = None,
    dsp: Mapping[str, Any] | None = None,
    orig_dsp: Mapping[str, Any] | None = None,
    sr: int = SR_DEFAULT,
    cand_lufs: float = -12.0,
    is_quiet: bool = False,
    is_sparse_quiet: bool = False,
    legacy_reacomp_active: bool = False,
    kick_pump_db: float | None = None,
    orig_detail_cache_fn: Any = None,
) -> tuple[list[str], float, dict[str, Any]]:
    """Per-section dual-mode KP3 gate (dense `5 ms` w/ LR4 phase exemption; sparse `HP160` + `25 ms`)."""
    is_dense_lufs, fails, viol = (cand_lufs > -16.5) and (not is_quiet), [], 0.0
    if kick_pump_db is not None:
        kp3_src, kp3_5, cdet = (
            "override",
            float(kick_pump_db),
            compute_kick_pump_detail(mix, sr=sr, kick=kick),
        )
        odet = (
            (
                compute_kick_pump_detail(orig, sr=sr, kick=orig_kick)
                if orig_kick is not None
                else (
                    orig_detail_cache_fn(orig, sr)
                    if orig_detail_cache_fn
                    else compute_kick_pump_detail(orig, sr=sr, kick=None)
                )
            )
            if orig is not None
            else None
        )
        kp3_25, kp3_hp, n_pk, dens = (
            float(cdet["kp3_25ms"]),
            float(cdet["kp3_hp160"]),
            int(cdet["n_peaks"]),
            float(cdet["density_hz"]),
        )
        o5 = (
            float(orig_dsp["kick_pump_db"])
            if (orig_dsp and "kick_pump_db" in orig_dsp)
            else (float(odet["kp3_5ms"]) if odet is not None else None)
        )
        o25, ohp = (
            (float(odet["kp3_25ms"]) if odet is not None else None),
            (float(odet["kp3_hp160"]) if odet is not None else None),
        )
        kp3_base = 2.20 if legacy_reacomp_active else 2.35
        kp3_lim = kp3_base if (o5 is None or is_dense_lufs) else round(max(kp3_base, o5 + 0.35), 3)
        if (not is_sparse_quiet) and kp3_5 > kp3_lim:
            fails.append(f"kick_pump_kp3:{kp3_5:.2f}>{kp3_lim:.2f}")
            viol += 4.0 + 6.0 * (kp3_5 - kp3_lim)
    else:
        if kick is not None:
            kp3_src, cdet = "stem", compute_kick_pump_detail(mix, sr=sr, kick=kick)
            odet = (
                compute_kick_pump_detail(
                    orig, sr=sr, kick=(orig_kick if orig_kick is not None else kick)
                )
                if orig is not None
                else None
            )
        else:
            kp3_src = "dsp" if (dsp and "kick_pump_db" in dsp) else "mono"
            cdet = compute_kick_pump_detail(mix, sr=sr, kick=None)
            odet = (
                (
                    orig_detail_cache_fn(orig, sr)
                    if orig_detail_cache_fn
                    else compute_kick_pump_detail(orig, sr=sr, kick=None)
                )
                if orig is not None
                else None
            )
        kp3_5 = (
            float(dsp["kick_pump_db"])
            if (kp3_src == "dsp" and dsp and "kick_pump_db" in dsp)
            else float(cdet["kp3_5ms"])
        )
        kp3_25, kp3_hp, n_pk, dens = (
            float(cdet["kp3_25ms"]),
            float(cdet["kp3_hp160"]),
            int(cdet["n_peaks"]),
            float(cdet["density_hz"]),
        )
        o5 = (
            float(orig_dsp["kick_pump_db"])
            if (kp3_src == "dsp" and orig_dsp and "kick_pump_db" in orig_dsp)
            else (float(odet["kp3_5ms"]) if odet is not None else None)
        )
        o25, ohp = (
            (float(odet["kp3_25ms"]) if odet is not None else None),
            (float(odet["kp3_hp160"]) if odet is not None else None),
        )
        kp3_base = 2.20 if legacy_reacomp_active else (2.48 if kp3_src == "stem" else 2.35)
        is_dense_kick, is_steady_kick = (
            (n_pk >= 16) and (dens >= 1.30),
            (n_pk >= 4) and (dens >= 0.65),
        )
        kp3_lim = (
            (
                round(o5 + 0.12, 3)
                if (kp3_src == "stem" and o5 is not None and o5 > kp3_base)
                else kp3_base
            )
            if (is_dense_lufs and is_dense_kick)
            else (round(max(kp3_base, o5 + 0.35), 3) if o5 is not None else kp3_base)
        )
        if (not is_sparse_quiet) and is_steady_kick:
            if is_dense_lufs and is_dense_kick:
                if kp3_5 > kp3_lim and not (
                    odet is not None
                    and ohp is not None
                    and o25 is not None
                    and (kp3_hp - ohp) <= 0.25
                    and (kp3_25 - o25) <= 0.15
                    and kp3_hp <= (max(2.85, ohp + 0.45) if ohp is not None else 2.85)
                ):
                    fails.append(f"kick_pump_kp3:{kp3_5:.2f}>{kp3_lim:.2f}")
                    viol += 4.0 + 6.0 * (kp3_5 - kp3_lim)
            else:
                hp_lim = round(max(2.85, ohp + 0.45), 3) if ohp is not None else 2.85
                if kp3_hp > hp_lim or (ohp is not None and (kp3_hp - ohp) > 0.55):
                    fails.append(f"kick_pump_hp160:{kp3_hp:.2f}>{hp_lim:.2f}")
                    viol += 4.0 + 6.0 * max(
                        kp3_hp - hp_lim, (kp3_hp - ohp - 0.55) if ohp is not None else 0.0
                    )
                if (
                    o25 is not None
                    and (kp3_25 - o25) > 0.25
                    and (ohp is None or kp3_hp > ohp + 0.15)
                ):
                    fails.append(f"kick_pump_25ms:{kp3_25:.2f}>{(o25 + 0.25):.2f}")
                    viol += 4.0 + 6.0 * (kp3_25 - o25 - 0.25)
    return (
        fails,
        viol,
        {
            "kick_pump_db": round(kp3_5, 3),
            "kick_pump_limit_db": kp3_lim,
            "kick_pump_25ms_db": round(kp3_25, 3),
            "kick_pump_hp160_db": round(kp3_hp, 3),
            "kick_pump_orig_db": round(o5, 3) if o5 is not None else None,
            "kick_pump_orig_25ms_db": round(o25, 3) if o25 is not None else None,
            "kick_pump_orig_hp160_db": round(ohp, 3) if ohp is not None else None,
            "kick_pump_n_peaks": n_pk,
            "kick_pump_density_hz": dens,
            "kick_pump_steady": bool(n_pk >= 4 and dens >= 0.65),
            "kick_pump_active": bool(is_dense_lufs),
        },
    )


def has_guitar_ops(
    ops: Sequence[Mapping[str, Any]] | None,
    guitar_track_ids: Sequence[int] | set[int] | None = None,
) -> bool:
    """Return True if any non-strip recipe op targets a guitar bus/sub-track."""
    if not ops:
        return False
    gtr_tids = {int(t) for t in (guitar_track_ids or ()) if int(t) > 0}
    for op in ops:
        note = str(op.get("note", "")).lower()
        if note.startswith(("raw_strip:", "replace_master:")):
            continue
        trk = int(op.get("track", 0))
        if trk != 0 and (
            (gtr_tids and trk in gtr_tids)
            or any(
                tok in f"{str(op.get('custom_name', '')).lower()} {note}"
                for tok in ("guitar", "@guitars", "gtr_rhythm")
            )
        ):
            return True
    return False


_has_guitar_ops = has_guitar_ops


def build_raw_strip_ops_impl(session: Any) -> list[dict[str, Any]]:
    """Bypass non-protected mixing/mastering FX on core buses & Master (leaving automated/creative/leaf FX untouched)."""
    prot_slots = {
        (int(p["track"]), int(p["slot"]) - 1)
        for p in (session.protected_fx or [])
        if isinstance(p, dict) and p.get("slot") is not None
    }
    prot_names = {
        (int(p["track"]), str(p.get("fx_name", "")))
        for p in (session.protected_fx or [])
        if isinstance(p, dict) and p.get("fx_name")
    }
    prot_by_tr: dict[int, list[str]] = {}
    for t_id, p_nm in prot_names:
        prot_by_tr.setdefault(t_id, []).append(p_nm.lower())
    core_ids, t2a = (
        {a for a in session.core_bus_track_ids() if a != 0},
        {int(tid): int(addr) for addr, tid in session.base_graph.orig_to_tid.items()},
    )
    targets: list[tuple[int, bool, list[dict[str, Any]]]] = [
        (0, True, list(session.base_graph.master.get("fx") or []))
    ]
    for tid, tr in sorted(session.base_graph.tracks.items()):
        addr = int(t2a.get(int(tid), int(tid)))
        if session.role_map.get(addr) not in (
            "reverb_drums",
            "fx_return",
            "reverb",
            "delay",
        ) and not any(tok in str(tr.get("name", "")).lower() for tok in ("reverb", "delay")):
            targets.append((addr, addr in core_ids, list(tr.get("fx") or [])))
    ops: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for addr, is_core, fxl in targets:
        p_lows = prot_by_tr.get(addr, [])
        for i, fx in enumerate(fxl):
            if (
                fx.get("bypassed")
                or fx.get("offline")
                or fx.get("param_envs")
                or fx.get("wet_env")
                or fx.get("byp_env")
            ):
                continue
            nm, low = (
                str(fx.get("name", "")),
                f"{fx.get('name', '')} {fx.get('path', '')} {fx.get('js_path', '')}".lower(),
            )
            is_mix_js = any(tok in low for tok in _MIX_JS_TOKENS)
            if (
                (not is_core and not is_mix_js)
                or (not is_mix_js and ((addr, i) in prot_slots or (addr, nm) in prot_names))
                or not nm
                or (addr, nm) in seen
            ):
                continue
            if (
                "utility/volume" in low
                or any(tok in low for tok in _CREATIVE_TOKENS)
                or (
                    fx.get("kind") in ("reaeq", "reacomp")
                    and any(fx.get("kind") in pn for pn in p_lows)
                )
            ):
                continue
            seen.add((addr, nm))
            ops.append(
                {
                    "op": "set_fx_bypass",
                    "track": addr,
                    "fx": nm,
                    "bypassed": True,
                    "optional": True,
                    "note": f"raw_strip: bypass prior FX on T{addr}",
                }
            )
    return ops


def _sev_rank(sev: str) -> int:
    return {"low": 0, "medium": 1, "high": 2, "critical": 3}.get(str(sev).lower(), 2)


def _is_preexisting_orig_flag(
    fl: Mapping[str, Any],
    orig_flags: Sequence[Mapping[str, Any]],
    time_tol_s: float = 1.5,
    *,
    orig_clipped: bool = False,
) -> bool:
    det, pk = str(fl.get("detector", "")), float(fl.get("peak_s", 0.0))
    s0, s1 = float(fl.get("start_s", pk)), float(fl.get("end_s", pk))
    sev_r, sc, fm = (
        _sev_rank(str(fl.get("severity", "high"))),
        float(fl.get("score", 0.0)),
        (fl.get("metrics") or {}),
    )
    for ofl in orig_flags:
        if str(ofl.get("detector", "")) != det:
            continue
        osev_r, osc = _sev_rank(str(ofl.get("severity", "high"))), float(ofl.get("score", 0.0))
        if det == "asymmetric_lr_crackle":
            ofm = ofl.get("metrics") or {}
            if "hf8k_d2_ratio_ch" in fm and "hf8k_d2_ratio_ch" in ofm:
                cr, orat, mult = (
                    float(fm["hf8k_d2_ratio_ch"]),
                    float(ofm["hf8k_d2_ratio_ch"]),
                    (1.65 if orig_clipped else 1.35),
                )
                if (
                    (cr <= mult * orat)
                    if orat >= 0.1
                    else (
                        cr <= (1.85 if orig_clipped else 1.5) and sc <= max(osc + 0.15, osc * mult)
                    )
                ) and sev_r <= osev_r:
                    return True
        opk = float(ofl.get("peak_s", -1e9))
        os0, os1 = float(ofl.get("start_s", opk)), float(ofl.get("end_s", opk))
        if abs(opk - pk) > time_tol_s and not (os0 <= s1 + 0.5 and s0 <= os1 + 0.5):
            continue
        if osev_r > sev_r or (osev_r == sev_r and osc >= sc - 0.15):
            return True
    return False


def _map_stems_to_canonical_groups(stems: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Map arbitrary DAW stem/bus names into canonical stem groups without double-counting."""
    exact_map = (
        ("drums", ("drums", "drum_bus")),
        ("bass", ("bass", "all_bass")),
        ("guitar", ("guitar", "guitars", "all_guitars")),
        ("vocals", ("vocals", "lead_vocal", "vox", "all_vocals")),
        ("piano", ("piano", "keys")),
        ("other", ("other", "synths", "synths_pads", "synths_leads")),
    )
    used_roles, out, groups = set(), {}, {}
    for cname, aliases in exact_map:
        for al in aliases:
            if al in stems:
                out[cname] = ensure_stereo_f32(stems[al])
                used_roles.add(cname)
                break
    role_tokens = (
        ("drums", ("kick", "snare", "tom", "hat", "cymb", "oh", "drum", "perc")),
        ("bass", ("bass",)),
        ("guitar", ("gtr", "guitar", "rhythm", "solo")),
        ("vocals", ("vox", "vocal", "voice", "sing")),
        ("piano", ("piano", "keys", "rhodes", "organ")),
        ("other", ("synth", "pad", "lead", "string", "fx", "other")),
    )
    for k, arr in stems.items():
        if (kl := k.lower()) == "master":
            continue
        for cname, toks in role_tokens:
            if cname not in used_roles and any(t in kl for t in toks):
                groups.setdefault(cname, []).append(ensure_stereo_f32(arr))
                break
    for cname, arrs in groups.items():
        if cname not in out and arrs:
            min_n = min(len(a) for a in arrs)
            out[cname] = sum(
                (a[:min_n].astype(np.float64) for a in arrs), np.zeros((min_n, 2), dtype=np.float64)
            ).astype(np.float32)
    return out


def _sum_group_lufs(
    groups: Mapping[str, np.ndarray], sr: int, fallback: float, min_groups: int = 2
) -> float:
    if len(groups) < min_groups:
        return fallback
    arrs = list(groups.values())
    min_n = min(len(a) for a in arrs)
    if min_n <= 0:
        return fallback
    acc = np.zeros((min_n, 2), dtype=np.float32)
    for a in arrs:
        acc += a[:min_n]
    return lu if (lu := measure_lufs(acc, sr=sr)) > -69.0 else fallback


def evaluate_holdout_gate(
    opt_score: float,
    holdout_score: float,
    base_opt_score: float,
    base_holdout_score: float,
    *,
    max_gap: float = 2.5,
    regress_margin: float = HOLDOUT_REGRESS_MARGIN_V5,
    has_holdout_layer_a_failures: bool = False,
    opt_neutral: float | None = None,
    holdout_neutral: float | None = None,
    base_opt_neutral: float | None = None,
    base_holdout_neutral: float | None = None,
) -> dict[str, Any]:
    """Evaluate holdout generalization & non-regression on stationary `obj_v4_neutral` when available (margin -1.50)."""
    use_n = all(
        v is not None
        for v in (opt_neutral, holdout_neutral, base_opt_neutral, base_holdout_neutral)
    )
    o_s, h_s = (
        (float(opt_neutral), float(holdout_neutral))
        if use_n
        else (float(opt_score), float(holdout_score))
    )
    bo_s, bh_s = (
        (float(base_opt_neutral), float(base_holdout_neutral))
        if use_n
        else (float(base_opt_score), float(base_holdout_score))
    )
    gain_opt, gain_hold = o_s - bo_s, h_s - bh_s
    delta_gen, m_eff = gain_opt - gain_hold, float(regress_margin)
    holdout_ok, gap_failed = h_s >= bh_s - m_eff, delta_gen >= float(max_gap)
    regressed_veto = (not holdout_ok) and (delta_gen > 0.5 or has_holdout_layer_a_failures)
    return {
        "delta_gen": round(delta_gen, 4),
        "gain_opt": round(gain_opt, 4),
        "gain_holdout": round(gain_hold, 4),
        "max_gap": float(max_gap),
        "regress_margin": m_eff,
        "used_neutral": use_n,
        "holdout_non_regressing": holdout_ok,
        "gap_failed": gap_failed,
        "holdout_regressed": regressed_veto,
        "passed": (not gap_failed) and (not regressed_veto),
    }


def evaluate_song_guitar_drift_gate(
    sec_layer_a_map: Mapping[str, Mapping[str, Any]],
    strata_by_sec: Mapping[str, str] | None = None,
    *,
    mean_limit_db: float = GUITAR_MEAN_DRIFT_LIMIT_DB,
    window_soft_limit_db: float = GUITAR_WINDOW_SOFT_LIMIT_DB,
) -> tuple[list[str], float, dict[str, Any]]:
    """Active-section mean guitar balance drift gate (`<=1.45 dB` mean, `<=1.75 dB` per-window soft ceiling)."""
    s_map, drifts, soft_warns, fails, viol = (strata_by_sec or {}), [], [], [], 0.0
    for sid, m in sec_layer_a_map.items():
        if (
            not isinstance(m, Mapping)
            or str(s_map.get(sid, "peak")).lower() == "quiet"
            or (dg := m.get("guitar_balance_drift_db")) is None
            or not math.isfinite(float(dg))
        ):
            continue
        val = float(dg)
        drifts.append(val)
        if abs(val) > float(window_soft_limit_db):
            fails.append(f"{sid}:guitar_balance_drift_win:{val:+.2f}dB>{window_soft_limit_db:.2f}")
            viol += 4.0 + 3.0 * (abs(val) - float(window_soft_limit_db))
        elif abs(val) > float(mean_limit_db):
            soft_warns.append(
                {
                    "section_id": sid,
                    "drift_db": round(val, 3),
                    "soft_limit_db": float(window_soft_limit_db),
                }
            )
    mean_abs, signed_mean = (
        (round(float(np.mean([abs(d) for d in drifts])), 4) if drifts else None),
        (round(float(np.mean(drifts)), 4) if drifts else None),
    )
    if mean_abs is not None and mean_abs > float(mean_limit_db):
        fails.append(f"song_guitar_balance_drift:{mean_abs:.2f}dB>{mean_limit_db:.2f}")
        viol += 4.0 + 4.0 * (mean_abs - float(mean_limit_db))
    return (
        fails,
        round(viol, 4),
        {
            "n_active": len(drifts),
            "mean_abs_drift_db": mean_abs,
            "mean_signed_drift_db": signed_mean,
            "mean_limit_db": float(mean_limit_db),
            "window_soft_limit_db": float(window_soft_limit_db),
            "soft_warnings": soft_warns,
        },
    )


def detect_adaptive_transition_overshoot(
    mix: np.ndarray, orig: np.ndarray, sr: int = SR_DEFAULT, threshold_db: float = 2.5
) -> dict[str, Any]:
    """Detect > +2.5 dB 0.5-1.5s loudness overshoot vs `orig` at quiet->loud musical entries."""
    xm, x0 = ensure_stereo_f32(mix), ensure_stereo_f32(orig)
    hop = max(1, int(round(0.25 * sr)))
    nf = min(len(xm), len(x0)) // hop
    if nf < 18:
        return {"detected": False, "max_overshoot_db": 0.0, "events": []}
    rm = 10.0 * np.log10(
        np.maximum(
            np.mean(xm[: nf * hop].reshape(nf, hop, 2).astype(np.float64) ** 2, axis=(1, 2)), 1e-12
        )
    )
    r0 = 10.0 * np.log10(
        np.maximum(
            np.mean(x0[: nf * hop].reshape(nf, hop, 2).astype(np.float64) ** 2, axis=(1, 2)), 1e-12
        )
    )
    g, events, max_ov, k = rm - r0, [], 0.0, 6
    while k < nf - 12:
        pre_r0, post_r0 = (
            float(np.median(r0[max(0, k - 8) : k])),
            float(np.median(r0[k : min(nf, k + 10)])),
        )
        step_r0 = post_r0 - pre_r0
        if step_r0 >= 5.5 and post_r0 >= -38.0:
            onset = next(
                (
                    j
                    for j in range(max(4, k - 2), min(nf - 10, k + 4))
                    if r0[j] >= pre_r0 + 0.5 * step_r0
                ),
                k,
            )
            b_end, s_start, s_end = min(nf, onset + 6), min(nf - 2, onset + 6), min(nf, onset + 16)
            if b_end - onset >= 2 and s_end - s_start >= 3:
                g_burst, g_steady = (
                    float(max(0.5 * (g[i] + g[i + 1]) for i in range(onset, b_end - 1))),
                    float(np.median(g[s_start:s_end])),
                )
                rm_b, r0_b = (
                    float(max(0.5 * (rm[i] + rm[i + 1]) for i in range(onset, b_end - 1))),
                    float(max(0.5 * (r0[i] + r0[i + 1]) for i in range(onset, b_end - 1))),
                )
                net_ov = min(
                    g_burst - g_steady,
                    (rm_b - float(np.median(rm[s_start:s_end])))
                    - (r0_b - float(np.median(r0[s_start:s_end]))),
                )
                max_ov = max(max_ov, net_ov)
                if net_ov > threshold_db:
                    events.append(
                        {
                            "onset_s": round(onset * 0.25, 2),
                            "overshoot_db": round(net_ov, 3),
                            "gain_burst_db": round(g_burst, 2),
                            "gain_steady_db": round(g_steady, 2),
                            "orig_entry_step_db": round(step_r0, 2),
                        }
                    )
                    k = onset + 10
                    continue
        k += 1
    return {
        "detected": len(events) > 0,
        "max_overshoot_db": round(max(0.0, max_ov), 3),
        "events": events,
    }


def _detect_short_clip_seam_step(
    mix: np.ndarray, orig: np.ndarray, sr: int = SR_DEFAULT, step_thresh_db: float = 2.8
) -> dict[str, Any]:
    """Deterministic unbacked abrupt mid-phrase gain step detector for clips >= 4s."""
    xm, x0 = ensure_stereo_f32(mix), ensure_stereo_f32(orig)
    hop = max(1, int(round(0.25 * sr)))
    nf = min(len(xm), len(x0)) // hop
    if nf < 16:
        return {"detected": False, "max_step_db": 0.0, "peak_s": 0.0}
    rm = 10.0 * np.log10(
        np.maximum(
            np.mean(xm[: nf * hop].reshape(nf, hop, 2).astype(np.float64) ** 2, axis=(1, 2)), 1e-12
        )
    )
    r0 = 10.0 * np.log10(
        np.maximum(
            np.mean(x0[: nf * hop].reshape(nf, hop, 2).astype(np.float64) ** 2, axis=(1, 2)), 1e-12
        )
    )
    g, win, max_step, best_t = rm - r0, 6, 0.0, 0.0
    for k in range(win + 1, nf - win - 1):
        if (
            float(np.median(r0[k - win : k + win])) < -55.0
            or abs(float(np.median(r0[k + 1 : k + 1 + win])) - float(np.median(r0[k - win : k])))
            >= 3.0
        ):
            continue
        dg, local_dg = (
            abs(float(np.median(g[k + 1 : k + 1 + win])) - float(np.median(g[k - win : k]))),
            abs(float(np.mean(g[k + 1 : k + 3])) - float(np.mean(g[k - 2 : k]))),
        )
        if dg >= step_thresh_db and local_dg >= 0.70 * dg and dg > max_step:
            max_step, best_t = dg, k * 0.25
    return {
        "detected": max_step >= step_thresh_db,
        "max_step_db": round(max_step, 3),
        "peak_s": round(best_t, 2),
    }


def run_integrity_hook(
    mix: np.ndarray,
    orig: np.ndarray | None,
    sr: int = SR_DEFAULT,
    label: str = "sec",
    orig_integrity_flags: Sequence[Mapping[str, Any]] | None = None,
    orig_clipped: bool = False,
    sub_ceiling_veto_score: float = 0.0,
) -> dict[str, Any]:
    """Run calibrated 6-detector delta-integrity audit reusing `full_song_integrity_audit.py`."""
    if orig is None:
        return {
            "available": False,
            "critical_flags": 0,
            "high_flags": 0,
            "total_flags": 0,
            "veto_flags": [],
            "flags": [],
            "ignored_orig_flags": 0,
        }
    xm, x0 = ensure_stereo_f32(mix), ensure_stereo_f32(orig)
    n = min(len(xm), len(x0))
    n_a = n - 256 if (6.5 <= n / sr <= 30.0 and n > 512) else n
    xm, x0 = xm[:n_a], x0[:n_a]
    audit = (
        audit_audio_integrity(
            xm, orig_audio=x0, sr=sr, orig_ctx=_get_orig_integrity_ctx(x0, sr), label=label
        )
        if (n_a / sr >= 6.5)
        else {"critical_flags": 0, "high_flags": 0, "total_flags": 0, "flags": []}
    )
    base_flags = (
        list(orig_integrity_flags)
        if orig_integrity_flags is not None
        else _get_orig_integrity_flags(x0, sr)
    )
    delta_flags, veto_flags, ignored_orig = [], [], 0
    for fl in audit.get("flags", []):
        if base_flags and _is_preexisting_orig_flag(fl, base_flags, orig_clipped=orig_clipped):
            ignored_orig += 1
            continue
        delta_flags.append(fl)
        det, sev, fsc = (
            str(fl.get("detector", "")),
            str(fl.get("severity", "high")),
            float(fl.get("score", 0.0)),
        )
        sub_veto = (det == "sub_ceiling_clipping") and (
            sub_ceiling_veto_score <= 0.0 or fsc >= sub_ceiling_veto_score
        )
        if (
            sev == "critical"
            or sub_veto
            or (det == "phase_vdip_hole" and fsc >= 1.70)
            or (
                det == "seam_discontinuity"
                and abs(float((fl.get("metrics") or {}).get("delta_gain_db", 0.0))) >= 2.8
                and abs(float((fl.get("metrics") or {}).get("orig_delta_db", 0.0))) < 3.0
            )
        ):
            veto_flags.append(fl)
    if (
        not any(f.get("detector") == "seam_discontinuity" for f in veto_flags)
        and (ss := _detect_short_clip_seam_step(xm, x0, sr=sr, step_thresh_db=2.8))["detected"]
    ):
        fl_s = {
            "detector": "seam_discontinuity",
            "severity": "critical",
            "score": round(ss["max_step_db"] * 1.4, 2),
            "peak_s": ss["peak_s"],
            "metrics": {"delta_gain_db": ss["max_step_db"]},
            "reason": f"Abrupt unbacked gain step ({ss['max_step_db']:.2f} dB at {ss['peak_s']:.2f}s).",
        }
        if base_flags and _is_preexisting_orig_flag(fl_s, base_flags):
            ignored_orig += 1
        else:
            veto_flags.append(fl_s)
            delta_flags.append(fl_s)
    return {
        "available": True,
        "critical_flags": sum(1 for f in delta_flags if str(f.get("severity", "")) == "critical"),
        "high_flags": sum(1 for f in delta_flags if str(f.get("severity", "")) == "high"),
        "total_flags": len(delta_flags),
        "veto_flags": veto_flags,
        "flags": delta_flags,
        "ignored_orig_flags": ignored_orig,
    }


def _profile_tol(profile: Any) -> dict[str, Any]:
    if isinstance(profile, Mapping):
        return dict(profile.get("adaptive_tolerances") or profile)
    if tol := getattr(profile, "adaptive_tolerances", None):
        return dict(tol)
    return (
        __import__(
            "mix_alchemist.engine.reference_profiler", fromlist=["infer_adaptive_tolerances"]
        ).infer_adaptive_tolerances(profile.strata, getattr(profile, "song_arc_ref", None))
        if getattr(profile, "strata", None)
        else {}
    )


def _has_master_elliptical(ops: Sequence[Mapping[str, Any]] | None) -> bool:
    return any(
        isinstance(o, Mapping)
        and o.get("op") == "insert_jsfx"
        and int(o.get("track", -1)) == 0
        and not o.get("bypassed")
        and (
            str(o.get("custom_name") or "").startswith("Alchemist:master_elliptical")
            or str(o.get("js_path") or "")
            in ("alchemist/elliptical_ms_eq", "alchemist/s2_quiet_elliptical_ms_eq")
        )
        for o in (ops or ())
    )


def evaluate_layer_a_gates(
    mix: np.ndarray,
    profile: Any,
    *,
    orig: np.ndarray | None = None,
    stems: Mapping[str, np.ndarray] | None = None,
    hygiene_stems: Mapping[str, np.ndarray] | None = None,
    hygiene_stem_rel_lufs: Mapping[str, float] | None = None,
    stratum: str = "peak",
    sr: int = SR_DEFAULT,
    sim_mode: bool = True,
    legacy_reacomp_active: bool = False,
    kick_pump_db: float | None = None,
    taste: Any | None = None,
    run_integrity: bool = True,
    precomputed_dsp: dict[str, Any] | None = None,
    orig_integrity_flags: Sequence[Mapping[str, Any]] | None = None,
    internal_float_buses: bool = False,
    section_id: str = "",
    is_holdout: bool | None = None,
    ops: Sequence[Mapping[str, Any]] | None = None,
    guitar_track_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Evaluate all Layer-A hard gates (absolute safety + anchor-relative composition gates)."""
    x, is_quiet, tol = ensure_stereo_f32(mix), (stratum == "quiet"), _profile_tol(profile)
    allow_agg, locked_roles = (
        bool(getattr(taste, "allow_aggressive_rebalance", False)),
        set(getattr(taste, "locked_roles", ()) or ()),
    )
    hard_failures: list[str] = []
    violation = 0.0

    def _fail(tag: str, dv: float) -> None:
        nonlocal violation
        hard_failures.append(tag)
        violation += dv

    dsp = precomputed_dsp
    tp = (
        float(dsp["true_peak_dbtp"])
        if (dsp and "true_peak_dbtp" in dsp)
        else compute_fast_true_peak_dbtp(x)
    )
    m_clips, m_flattop = (
        int(np.sum(np.abs(x) >= 0.9999)),
        float(dsp["flat_top_clip_pct"])
        if (dsp and "flat_top_clip_pct" in dsp)
        else float(_flat_top_clip_pct(x)),
    )
    cand_lufs = float(dsp["lufs"]) if (dsp and "lufs" in dsp) else measure_lufs(x, sr=sr)
    if dsp and "corr_full" in dsp:
        corr_full, corr_sub, ms_ratio, sub_rel_db = (
            float(dsp["corr_full"]),
            float(dsp["corr_sub_150hz"]),
            float(dsp["ms_ratio_db"]),
            float(dsp.get("sub_rel_db", 0.0)),
        )
    else:
        st_m = _compute_stereo_metrics(x, sr)
        corr_full, corr_sub, ms_ratio, sub_rel_db = (
            float(st_m["corr_full"]),
            float(st_m["corr_sub_150hz"]),
            float(st_m["ms_ratio_db"]),
            0.0,
        )
    orig_dsp = _get_orig_dsp_cached(orig, sr) if orig is not None else None
    tp_limit = -1.15 if sim_mode else -1.0
    if m_clips > 0:
        _fail(f"master_clips:{m_clips}", 5.0 + 2.0 * math.log1p(m_clips))
    if tp > tp_limit:
        _fail(f"master_true_peak:{tp:+.2f}>{tp_limit:+.2f}", 2.0 + 4.0 * (tp - tp_limit))
    if m_flattop >= 0.02:
        _fail(f"master_flat_top_clip:{m_flattop:.4f}%>=0.02%", 6.0 + 120.0 * (m_flattop - 0.02))
    cand_plr = (
        float(dsp["plr_db"])
        if (dsp and "plr_db" in dsp)
        else (round(tp - cand_lufs, 3) if cand_lufs > -69.0 else 12.0)
    )
    orig_plr, plr_floor_db = (
        (float(orig_dsp["plr_db"]) if (orig_dsp is not None and "plr_db" in orig_dsp) else None),
        None,
    )
    ref_plr_fl, is_hdr = float(tol.get("gate_plr_floor_db", 8.4)), bool(tol.get("high_dr", False))
    if (not is_quiet) and (
        (is_hdr and cand_lufs > -26.0)
        or (cand_lufs > -13.0 and orig_plr is not None and orig_plr >= ref_plr_fl + 0.4)
    ):
        plr_floor_db = round(
            min(ref_plr_fl, orig_plr - 0.5) if orig_plr is not None else ref_plr_fl, 3
        )
        if cand_plr < plr_floor_db:
            _fail(
                f"dense_plr_brickwall:{cand_plr:.2f}<{plr_floor_db:.2f}",
                5.0 + 4.0 * (plr_floor_db - cand_plr),
            )
    stem_clip_total, bass_phase_info, stem_tp_lim = 0, None, (1.5 if internal_float_buses else -0.5)
    if stems:
        for sname, sarr_raw in stems.items():
            if sname == "master":
                continue
            sarr = ensure_stereo_f32(sarr_raw)
            if 10.0 * math.log10(float(np.mean(sarr.astype(np.float64) ** 2)) + 1e-18) < -60.0:
                continue
            sc, stp, sft = (
                int(np.sum(np.abs(sarr) >= 0.9999)),
                compute_fast_true_peak_dbtp(sarr),
                float(_flat_top_clip_pct(sarr)),
            )
            if sc > 0:
                stem_clip_total += sc
                if not internal_float_buses:
                    _fail(f"stem_clips:{sname}:{sc}", 5.0 + 1.5 * math.log1p(sc))
            if stp > stem_tp_lim:
                _fail(
                    f"stem_true_peak:{sname}:{stp:+.2f}>{stem_tp_lim:+.2f}",
                    2.0 + 3.0 * (stp - stem_tp_lim),
                )
            if sft >= 0.05:
                _fail(f"stem_flat_top:{sname}:{sft:.4f}%>=0.05%", 4.0 + 60.0 * (sft - 0.05))
        if "bass_amp" in stems and "bass_di" in stems:
            ba, bd = ensure_stereo_f32(stems["bass_amp"]), ensure_stereo_f32(stems["bass_di"])
            if float(np.mean(ba**2)) > 1e-6 and float(np.mean(bd**2)) > 1e-6:
                bass_phase_info = _bass_di_amp_phase_250hz(ba, bd, sr=sr)
                zc = float(bass_phase_info["zero_lag_corr_250hz"])
                if zc < 0.0:
                    _fail(f"bass_di_amp_polarity_flip:corr={zc:+.3f}", 6.0 + 10.0 * abs(zc))
    orig_lufs, orig_corr = (
        (float(orig_dsp["lufs"]) if orig_dsp is not None else None),
        (float(orig_dsp["corr_full"]) if orig_dsp is not None else None),
    )
    is_sparse_quiet = is_quiet or (orig_lufs is not None and orig_lufs < -24.0)
    if is_sparse_quiet:
        corr_hi = (
            (
                0.93
                if orig_corr <= 0.90
                else (
                    min(0.995, orig_corr + 0.005)
                    if orig_corr >= 0.985
                    else min(0.985, max(0.93, orig_corr + 0.06))
                )
            )
            if orig_corr is not None
            else 0.97
        )
    else:
        corr_hi = max(0.93, orig_corr + 0.02) if orig_corr is not None else 0.93
    corr_lo = min(0.15, orig_corr - 0.05) if orig_corr is not None else 0.15
    if corr_full > corr_hi:
        _fail(
            f"mono_collapse:corr={corr_full:.4f}>{corr_hi:.2f}", 6.0 + 80.0 * (corr_full - corr_hi)
        )
    elif corr_full < corr_lo:
        _fail(
            f"stereo_phase_cancel:corr={corr_full:.4f}<{corr_lo:.2f}",
            6.0 + 20.0 * (corr_lo - corr_full),
        )
    if (not is_quiet) and (orig_lufs is None or orig_lufs >= -20.0) and sub_rel_db >= -28.0:
        sub_base = min(0.85, float(tol.get("sub_mono_min", 0.85)))
        sub_lim = (
            sub_base
            if (cand_lufs > -16.5 and _has_master_elliptical(ops))
            else (min(sub_base, float(orig_dsp["corr_sub_150hz"]) - 0.03) if orig_dsp else sub_base)
        )
        if corr_sub < sub_lim:
            _fail(
                f"sub_mono_unsafe:corr_150={corr_sub:.3f}<{sub_lim:.2f}",
                4.0 + 25.0 * (sub_lim - corr_sub),
            )
    att_dec = (
        float(dsp["attack_decay_asymmetry"])
        if (dsp and "attack_decay_asymmetry" in dsp)
        else float(_attack_decay_asymmetry(x, sr=sr))
    )
    if not is_quiet and cand_lufs >= -18.0:
        att_lim = (
            max(0.85, min(1.08, float(orig_dsp["attack_decay_asymmetry"]) * 0.92))
            if orig_dsp
            else 1.10
        )
        if att_dec < att_lim:
            _fail(
                f"attack_decay_asymmetry:{att_dec:.3f}<{att_lim:.2f}",
                8.0 + 25.0 * (att_lim - att_dec),
            )
    whis_db, whis_hz = (
        (float(dsp["whistle_prom_db"]), float(dsp["whistle_hz"]))
        if (dsp and "whistle_prom_db" in dsp)
        else _whistle_1_12_oct(x, sr=sr)
    )
    orig_clipped = bool(orig_dsp and float(orig_dsp.get("true_peak_dbtp", -1.0)) > 0.0)
    whis_floor, whis_pad = (
        (8.5, 2.0) if is_sparse_quiet else ((8.0, 2.0) if orig_clipped else (6.5, 1.0))
    )
    whis_lim = (
        max(whis_floor, float(orig_dsp["whistle_prom_db"]) + whis_pad) if orig_dsp else whis_floor
    )
    if whis_db > whis_lim:
        _fail(
            f"narrowband_whistle:+{whis_db:.2f}dB@{whis_hz:.0f}Hz>{whis_lim:.1f}",
            5.0 + 3.0 * (whis_db - whis_lim),
        )
    comb_ratio = (
        float(dsp["comb_cepstrum_ratio"])
        if (dsp and "comb_cepstrum_ratio" in dsp)
        else float(_comb_cepstrum_ratio(x, sr=sr))
    )
    comb_lim = (
        (max(18.0, float(orig_dsp["comb_cepstrum_ratio"]) * 1.40 + 2.0) if orig_dsp else 18.0)
        if is_sparse_quiet
        else (max(12.0, float(orig_dsp["comb_cepstrum_ratio"]) * 1.15) if orig_dsp else 12.0)
    )
    if comb_ratio > comb_lim:
        _fail(f"comb_cepstrum:{comb_ratio:.2f}>{comb_lim:.1f}", 5.0 + 0.5 * (comb_ratio - comb_lim))
    pump_pk, pump_ratio = _pumping_1_6hz(x, sr=sr)
    if cand_lufs >= -22.0 and pump_pk > 12.0 and pump_ratio > 60.0:
        pump_lim = (
            max(12.0, float(_get_orig_pump_cached(orig, sr)[0]) * 1.25)
            if orig is not None
            else 12.0
        )
        if pump_pk > pump_lim:
            _fail(
                f"bus_pumping_1_6hz:pk={pump_pk:.1f},ratio={pump_ratio:.1f}x>{pump_lim:.1f}",
                6.0 + 0.4 * (pump_pk - pump_lim),
            )
    okick = (
        hygiene_stems.get("kick")
        if (hygiene_stems and "kick" in hygiene_stems)
        else (stems.get("kick") if stems else None)
    )
    kp3_fails, kp3_viol, kp3_m = evaluate_section_kp3_gate(
        x,
        orig=orig,
        kick=(stems.get("kick") if stems else None),
        orig_kick=okick,
        dsp=dsp,
        orig_dsp=orig_dsp,
        sr=sr,
        cand_lufs=cand_lufs,
        is_quiet=is_quiet,
        is_sparse_quiet=is_sparse_quiet,
        legacy_reacomp_active=legacy_reacomp_active,
        kick_pump_db=kick_pump_db,
        orig_detail_cache_fn=_get_orig_kp3_detail_cached,
    )
    if kp3_fails:
        hard_failures.extend(kp3_fails)
        violation += kp3_viol
    delta_ms_db: float | None = None
    ms_ratio_floor_db: float | None = None
    if orig_dsp is not None:
        orig_ms, orig_lufs = float(orig_dsp["ms_ratio_db"]), float(orig_dsp["lufs"])
        delta_ms_db = round(ms_ratio - orig_ms, 3)
        if orig_lufs >= -24.0 and orig_ms > -18.0 and delta_ms_db < -2.5:
            _fail(
                f"stereo_side_collapse:dMS={delta_ms_db:+.2f}<-2.50",
                4.0 + 3.0 * (-2.5 - delta_ms_db),
            )
        ref_ms_fl = float(tol.get("ms_floor_db", -5.5))
        if (not is_quiet) and cand_lufs > -16.5 and orig_ms > -18.0:
            sub_clean = float(orig_dsp["corr_sub_150hz"]) < 0.82 and corr_sub >= 0.88
            ms_ratio_floor_db = __import__(
                "mix_alchemist.engine.reference_profiler", fromlist=["resolve_relative_ms_floor"]
            ).resolve_relative_ms_floor(ref_ms_fl, orig_ms, sub_cleaned=sub_clean)
            if ms_ratio < ms_ratio_floor_db:
                _fail(
                    f"dense_ms_width:{ms_ratio:+.2f}<{ms_ratio_floor_db:+.2f}",
                    4.0 + 3.0 * (ms_ratio_floor_db - ms_ratio),
                )
    stem_corridor_details: dict[str, Any] = {}
    guitar_drift_db: float | None = None
    master_only_dgtr_shift: dict[str, Any] | None = None
    hold_flag, gtr_locked = (
        (
            bool(is_holdout)
            if is_holdout is not None
            else str(section_id).lower().startswith("hold")
        ),
        (("guitars" in locked_roles) or ("guitar" in locked_roles)),
    )
    if stems:
        cand_groups, hyg_groups = (
            _map_stems_to_canonical_groups(stems),
            (_map_stems_to_canonical_groups(hygiene_stems) if hygiene_stems else {}),
        )
        cand_ref_lufs = _sum_group_lufs(cand_groups, sr, cand_lufs, min_groups=2)
        hyg_fb = (
            measure_lufs(hygiene_stems["master"], sr=sr)
            if (hygiene_stems and "master" in hygiene_stems)
            else (float(orig_dsp["lufs"]) if orig_dsp else cand_ref_lufs)
        )
        mix_lu_hyg, (floor_m, ceil_m) = (
            _sum_group_lufs(hyg_groups, sr, hyg_fb, min_groups=2),
            ((3.0, 4.0) if allow_agg else (2.0, 2.5)),
        )
        for role in sorted(cand_groups.keys()):
            cand_lu = measure_lufs(cand_groups[role], sr=sr)
            cand_rel = round(cand_lu - cand_ref_lufs, 3)
            h_key = (
                role
                if (hygiene_stem_rel_lufs and role in hygiene_stem_rel_lufs)
                else (
                    "guitars"
                    if (
                        role == "guitar"
                        and hygiene_stem_rel_lufs
                        and "guitars" in hygiene_stem_rel_lufs
                    )
                    else None
                )
            )
            h_c, h_lu = (float(hygiene_stem_rel_lufs[h_key]) if h_key is not None else None), None
            if role in hyg_groups:
                h_lu = measure_lufs(hyg_groups[role], sr=sr)
                if h_c is None and h_lu > mix_lu_hyg - 24.0 and h_lu > -55.0:
                    h_c = round(h_lu - mix_lu_hyg, 3)
            sp_ref = profile.stem_profiles.get(role)
            r_c = (
                float(sp_ref["rel_lufs_db"])
                if (sp_ref is not None and sp_ref.get("active", False))
                else None
            )
            if cand_lu <= cand_ref_lufs - 24.0 and h_c is None:
                continue
            if h_c is not None:
                ref_or_h = r_c if r_c is not None else h_c
                lo_b, hi_b = min(h_c, ref_or_h) - floor_m, max(h_c, ref_or_h) + ceil_m
            elif r_c is not None:
                lo_b, hi_b = r_c - (floor_m + 2.0), r_c + (ceil_m + 2.0)
            else:
                continue
            orig_lu = (
                h_lu if h_lu is not None else ((mix_lu_hyg + h_c) if h_c is not None else cand_lu)
            )
            orig_rel = (
                (h_lu - mix_lu_hyg) if h_lu is not None else (h_c if h_c is not None else cand_rel)
            )
            burial_active, tight_gtr = (
                (orig_lu > -42.0) and (orig_rel > -18.0),
                (role == "guitar")
                and (h_c is not None)
                and (h_c > -18.0)
                and (not allow_agg)
                and (r_c is None or h_c >= r_c - 3.0),
            )
            gtr_lim, gtr_hold_soft = (
                (GUITAR_WINDOW_SOFT_LIMIT_DB if hold_flag else GUITAR_MEAN_DRIFT_LIMIT_DB),
                bool(hold_flag),
            )
            if tight_gtr:
                zero_gtr = (
                    (not has_guitar_ops(ops, guitar_track_ids))
                    if ops is not None
                    else (h_lu is not None and abs(cand_lu - h_lu) <= 0.05)
                )
                if gtr_locked and zero_gtr:
                    gtr_lim, gtr_hold_soft = (
                        (GUITAR_WINDOW_SOFT_LIMIT_DB, True) if hold_flag else (1.50, False)
                    )
                lo_b, hi_b = max(lo_b, h_c - gtr_lim), min(hi_b, h_c + gtr_lim)
                guitar_drift_db = round(cand_rel - h_c, 3)
                if h_lu is not None and len(cand_groups) >= 2 and len(hyg_groups) >= 2:
                    c_r_lu, h_r_lu = (
                        _sum_group_lufs(
                            {k: v for k, v in cand_groups.items() if k != "guitar"},
                            sr,
                            -70.0,
                            min_groups=1,
                        ),
                        _sum_group_lufs(
                            {k: v for k, v in hyg_groups.items() if k != "guitar"},
                            sr,
                            -70.0,
                            min_groups=1,
                        ),
                    )
                    if h_r_lu > -55.0 and c_r_lu > -55.0 and h_r_lu > h_lu - 18.0:
                        guitar_drift_db = round((cand_lu - c_r_lu) - (h_lu - h_r_lu), 3)
            if role in locked_roles and h_c is not None and not gtr_hold_soft:
                lo_b, hi_b = max(lo_b, h_c - 1.0), min(hi_b, h_c + 1.0)
            status = "PASS"
            if tight_gtr and guitar_drift_db is not None and abs(guitar_drift_db) > gtr_lim:
                status = "VETO_BURIAL" if guitar_drift_db < 0.0 else "VETO_OVERRUN"
                _fail(
                    f"guitar_balance_drift:{guitar_drift_db:+.2f}dB",
                    4.0 + 3.0 * (abs(guitar_drift_db) - gtr_lim),
                )
            elif (
                tight_gtr
                and gtr_hold_soft
                and guitar_drift_db is not None
                and abs(guitar_drift_db) > GUITAR_MEAN_DRIFT_LIMIT_DB
            ):
                status = "WARN_HOLD_MASTER_ONLY"
                master_only_dgtr_shift = {
                    "drift_db": guitar_drift_db,
                    "limit_db": gtr_lim,
                    "warning_only": True,
                    "holdout": True,
                }
            elif cand_rel < lo_b or cand_rel > hi_b:
                is_low = cand_rel < lo_b
                if is_low and not burial_active:
                    status = "INACTIVE_EXEMPT"
                else:
                    status = "VETO_BURIAL" if is_low else "VETO_OVERRUN"
                    tag = (
                        f"guitar_balance_drift:{cand_rel - h_c:+.2f}dB"
                        if tight_gtr
                        else (
                            f"stem_corridor_burial:{role}:{cand_rel:+.2f}<{lo_b:+.2f}"
                            if is_low
                            else f"stem_corridor_overrun:{role}:{cand_rel:+.2f}>{hi_b:+.2f}"
                        )
                    )
                    _fail(tag, 4.0 + 3.0 * ((lo_b - cand_rel) if is_low else (cand_rel - hi_b)))
            stem_corridor_details[role] = {
                "cand_rel_lufs": cand_rel,
                "hyg_rel_lufs": h_c,
                "ref_rel_lufs": r_c,
                "floor_db": round(lo_b, 3),
                "ceil_db": round(hi_b, 3),
                "active": burial_active,
                "status": status,
            }
    overshoot_info = (
        detect_adaptive_transition_overshoot(x, orig, sr=sr, threshold_db=2.5)
        if orig is not None
        else {"detected": False, "max_overshoot_db": 0.0, "events": []}
    )
    if overshoot_info["detected"]:
        _fail(
            f"adaptive_transition_overshoot:+{float(overshoot_info['max_overshoot_db']):.2f}dB>2.50",
            5.0 + 3.0 * (float(overshoot_info["max_overshoot_db"]) - 2.5),
        )
    integrity_info = (
        run_integrity_hook(
            x,
            orig,
            sr=sr,
            orig_integrity_flags=orig_integrity_flags,
            orig_clipped=orig_clipped,
            sub_ceiling_veto_score=float(tol.get("sub_ceiling_veto_score", 0.0)),
        )
        if (run_integrity and orig is not None)
        else {
            "available": False,
            "critical_flags": 0,
            "high_flags": 0,
            "total_flags": 0,
            "veto_flags": [],
            "ignored_orig_flags": 0,
        }
    )
    for vf in integrity_info["veto_flags"]:
        _fail(
            f"integrity_{vf.get('detector', 'integrity')}@{vf.get('peak_s', 0.0)}s",
            5.0 + min(15.0, float(vf.get("score", 2.0))),
        )
    feasible = len(hard_failures) == 0
    return {
        "feasible": feasible,
        "violation": round(0.0 if feasible else violation, 4),
        "hard_failures": hard_failures,
        "metrics": {
            "master_clips": m_clips,
            "stem_clips_total": stem_clip_total,
            "true_peak_dbtp": round(tp, 3),
            "true_peak_limit_dbtp": tp_limit,
            "flat_top_clip_pct": round(m_flattop, 5),
            "plr_db": round(cand_plr, 3),
            "plr_floor_db": plr_floor_db,
            "corr_full": round(corr_full, 4),
            "corr_sub_150hz": round(corr_sub, 4),
            "ms_ratio_db": round(ms_ratio, 3),
            "ms_ratio_floor_db": ms_ratio_floor_db,
            "delta_ms_db": delta_ms_db,
            "guitar_balance_drift_db": guitar_drift_db,
            "master_only_dgtr_shift": master_only_dgtr_shift,
            "internal_float_buses": bool(internal_float_buses),
            "attack_decay_asymmetry": round(att_dec, 4),
            "whistle_prom_db": round(whis_db, 3),
            "whistle_hz": round(whis_hz, 1),
            "comb_cepstrum_ratio": round(comb_ratio, 3),
            "pumping_1_6hz_peak": round(pump_pk, 3),
            "pumping_1_6hz_ratio": round(pump_ratio, 2),
            **kp3_m,
            "bass_di_amp_250hz": bass_phase_info,
            "stem_corridor": stem_corridor_details,
            "transition_overshoot": overshoot_info,
            "integrity": {
                "available": integrity_info["available"],
                "critical_flags": integrity_info["critical_flags"],
                "high_flags": integrity_info["high_flags"],
                "total_flags": integrity_info["total_flags"],
                "veto_count": len(integrity_info["veto_flags"]),
                "ignored_orig_flags": int(integrity_info.get("ignored_orig_flags", 0)),
            },
        },
    }
