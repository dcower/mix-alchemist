"""Pure-DSP, Psychoacoustic (ECMA-418-2), Time-Domain Translation & Int-v3 Engine for MixScore v3.

Strictly self-contained inside the held-out evaluator domain (zero imports from optimizer
modules or legacy Rating_v2/MixScore_v1/v2). Implements:
  - 5-genre commercial pro-master feasible corridors (zero penalty inside [lo, hi])
  - 32-band ERB spectral balance + local spectral resonance spike detection
  - Authentic MOSQITO DIN 45692 Sharpness & ECMA-418-2 Sottek Roughness
  - 24-Bark IACC(z) & source-relative stereo width (never false-fails mono acoustic!)
  - True time-domain 4-system translation (phone_mono, car_cabin, earbuds_harman, iso226_60spl)
  - Stratum-aware quiet/mid/loud windowing & softmin song-arc aggregation
  - Standalone + transition-aware Int-v3 (5 ms micro-clicks, compression-aware seams,
    flat-top & saturation clipping walls, phase-hole comb detection)
"""

from __future__ import annotations

import logging
import math
import warnings
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import scipy.signal as sp_sig

_LOG = logging.getLogger(__name__)
SR_DEFAULT = 44100


@dataclass(frozen=True)
class GenreCorridor:
    """Feasible commercial pro-master corridor for one genre (0 penalty inside bounds)."""

    name: str
    lufs_lo: float
    lufs_hi: float
    plr_lo_db: float
    plr_hi_db: float
    sharpness_max_acum: float
    roughness_max_asper: float
    side_to_mid_lo_db: float
    side_to_mid_hi_db: float
    allow_mono: bool
    car_boom_max_db: float
    earbuds_sharp_max_acum: float
    earbuds_3k6k_max_db: float
    pumping_max_db: float
    sub_mono_min_corr: float
    lra_lo_lu: float
    lra_hi_lu: float
    erb_slope_lo_db_per_oct: float
    erb_slope_hi_db_per_oct: float
    harsh_prom_max_db: float = 3.6
    spike_max_db: float = 6.0
    micro_crest_min_db: float = 2.1
    # MixScore v3.1 inner pro-core bounds + 2 psychoacoustic physics axes
    sharpness_core_hi_acum: float = 1.68
    roughness_core_hi_asper: float = 0.45
    side_to_mid_core_lo_db: float = -10.5
    side_to_mid_core_hi_db: float = -5.5
    mud_to_pres_lo_db: float = -7.5
    mud_to_pres_hi_db: float = 13.5
    mud_to_pres_core_lo_db: float = -3.0
    mud_to_pres_core_hi_db: float = 7.0
    lm_decay_mtf_lo_db: float = -3.0
    lm_decay_mtf_hi_db: float = 7.5
    lm_decay_mtf_core_lo_db: float = 1.0
    lm_decay_mtf_core_hi_db: float = 4.8
    lm_mod_depth_lo_db: float = 2.6
    lm_mod_depth_hi_db: float = 9.0
    # MixScore v3.1 HTDemucs-6s active-window RMS stem-balance corridor (pro-manifold calibrated)
    drums_minus_guitars_lo_db: float = -8.0
    drums_minus_guitars_hi_db: float = 8.0
    drums_minus_guitars_core_hi_db: float = 6.0
    bass_minus_guitars_lo_db: float = -8.0
    bass_minus_guitars_hi_db: float = 8.0


GENRE_CORRIDORS: dict[str, GenreCorridor] = {
    "rock_metal": GenreCorridor(
        name="rock_metal",
        lufs_lo=-13.2,
        lufs_hi=-8.8,
        plr_lo_db=8.0,
        plr_hi_db=14.0,
        sharpness_max_acum=1.85,
        roughness_max_asper=0.95,
        side_to_mid_lo_db=-14.0,
        side_to_mid_hi_db=-2.5,
        allow_mono=False,
        car_boom_max_db=14.0,
        earbuds_sharp_max_acum=2.35,
        earbuds_3k6k_max_db=4.5,
        pumping_max_db=4.0,
        sub_mono_min_corr=0.80,
        lra_lo_lu=2.0,
        lra_hi_lu=12.0,
        erb_slope_lo_db_per_oct=-5.5,
        erb_slope_hi_db_per_oct=-1.2,
        sharpness_core_hi_acum=1.68,
        roughness_core_hi_asper=0.42,
        side_to_mid_core_lo_db=-9.6,
        side_to_mid_core_hi_db=-5.8,
        mud_to_pres_lo_db=-7.8,
        mud_to_pres_hi_db=14.0,
        mud_to_pres_core_lo_db=-3.0,
        mud_to_pres_core_hi_db=7.1,
        lm_decay_mtf_lo_db=-3.0,
        lm_decay_mtf_hi_db=7.5,
        lm_decay_mtf_core_lo_db=1.2,
        lm_decay_mtf_core_hi_db=4.7,
        lm_mod_depth_lo_db=2.7,
        lm_mod_depth_hi_db=8.8,
        drums_minus_guitars_lo_db=-5.5,
        drums_minus_guitars_hi_db=2.8,
        drums_minus_guitars_core_hi_db=1.8,
        bass_minus_guitars_lo_db=-4.5,
        bass_minus_guitars_hi_db=3.0,
    ),
    "pop_vocal": GenreCorridor(
        name="pop_vocal",
        lufs_lo=-14.2,
        lufs_hi=-8.0,
        plr_lo_db=7.5,
        plr_hi_db=15.0,
        sharpness_max_acum=1.95,
        roughness_max_asper=1.50,
        side_to_mid_lo_db=-19.0,
        side_to_mid_hi_db=-3.0,
        allow_mono=False,
        car_boom_max_db=11.5,
        earbuds_sharp_max_acum=2.45,
        earbuds_3k6k_max_db=4.8,
        pumping_max_db=3.8,
        sub_mono_min_corr=0.80,
        lra_lo_lu=2.5,
        lra_hi_lu=13.0,
        erb_slope_lo_db_per_oct=-5.8,
        erb_slope_hi_db_per_oct=-1.0,
        sharpness_core_hi_acum=1.78,
        roughness_core_hi_asper=0.85,
        side_to_mid_core_lo_db=-14.0,
        side_to_mid_core_hi_db=-5.0,
        mud_to_pres_lo_db=-6.5,
        mud_to_pres_hi_db=16.5,
        mud_to_pres_core_lo_db=-2.0,
        mud_to_pres_core_hi_db=10.5,
        lm_decay_mtf_lo_db=-4.0,
        lm_decay_mtf_hi_db=8.5,
        lm_decay_mtf_core_lo_db=-1.5,
        lm_decay_mtf_core_hi_db=5.5,
        lm_mod_depth_lo_db=2.8,
        lm_mod_depth_hi_db=22.0,
    ),
    "hiphop_808": GenreCorridor(
        name="hiphop_808",
        lufs_lo=-13.8,
        lufs_hi=-8.0,
        plr_lo_db=7.5,
        plr_hi_db=16.0,
        sharpness_max_acum=2.25,
        roughness_max_asper=0.60,
        side_to_mid_lo_db=-16.0,
        side_to_mid_hi_db=-3.0,
        allow_mono=False,
        car_boom_max_db=14.0,
        earbuds_sharp_max_acum=2.70,
        earbuds_3k6k_max_db=5.5,
        pumping_max_db=7.5,
        sub_mono_min_corr=0.82,
        lra_lo_lu=2.0,
        lra_hi_lu=14.0,
        erb_slope_lo_db_per_oct=-6.8,
        erb_slope_hi_db_per_oct=-1.2,
        sharpness_core_hi_acum=2.05,
        roughness_core_hi_asper=0.48,
        side_to_mid_core_lo_db=-13.0,
        side_to_mid_core_hi_db=-5.0,
        mud_to_pres_lo_db=-7.5,
        mud_to_pres_hi_db=11.0,
        mud_to_pres_core_lo_db=-3.8,
        mud_to_pres_core_hi_db=5.5,
        lm_decay_mtf_lo_db=-3.0,
        lm_decay_mtf_hi_db=10.0,
        lm_decay_mtf_core_lo_db=0.5,
        lm_decay_mtf_core_hi_db=7.5,
        lm_mod_depth_lo_db=3.5,
        lm_mod_depth_hi_db=18.5,
    ),
    "edm_electronic": GenreCorridor(
        name="edm_electronic",
        lufs_lo=-12.2,
        lufs_hi=-6.0,
        plr_lo_db=6.0,
        plr_hi_db=12.5,
        sharpness_max_acum=2.30,
        roughness_max_asper=1.10,
        side_to_mid_lo_db=-19.0,
        side_to_mid_hi_db=-3.0,
        allow_mono=False,
        car_boom_max_db=16.5,
        earbuds_sharp_max_acum=2.80,
        earbuds_3k6k_max_db=6.0,
        pumping_max_db=7.5,
        sub_mono_min_corr=0.85,
        lra_lo_lu=1.5,
        lra_hi_lu=12.0,
        erb_slope_lo_db_per_oct=-6.5,
        erb_slope_hi_db_per_oct=-0.8,
        sharpness_core_hi_acum=2.08,
        roughness_core_hi_asper=0.75,
        side_to_mid_core_lo_db=-14.0,
        side_to_mid_core_hi_db=-5.0,
        mud_to_pres_lo_db=-5.5,
        mud_to_pres_hi_db=13.5,
        mud_to_pres_core_lo_db=-1.0,
        mud_to_pres_core_hi_db=10.0,
        lm_decay_mtf_lo_db=-2.5,
        lm_decay_mtf_hi_db=9.5,
        lm_decay_mtf_core_lo_db=0.8,
        lm_decay_mtf_core_hi_db=6.0,
        lm_mod_depth_lo_db=3.5,
        lm_mod_depth_hi_db=23.0,
    ),
    "acoustic_jazz": GenreCorridor(
        name="acoustic_jazz",
        lufs_lo=-23.8,
        lufs_hi=-13.0,
        plr_lo_db=12.5,
        plr_hi_db=23.5,
        sharpness_max_acum=1.70,
        roughness_max_asper=0.75,
        side_to_mid_lo_db=-40.0,
        side_to_mid_hi_db=-3.0,
        allow_mono=True,
        car_boom_max_db=10.5,
        earbuds_sharp_max_acum=2.20,
        earbuds_3k6k_max_db=4.0,
        pumping_max_db=2.6,
        sub_mono_min_corr=0.50,
        lra_lo_lu=3.0,
        lra_hi_lu=20.0,
        erb_slope_lo_db_per_oct=-6.5,
        erb_slope_hi_db_per_oct=-1.2,
        sharpness_core_hi_acum=1.55,
        roughness_core_hi_asper=0.55,
        side_to_mid_core_lo_db=-40.0,
        side_to_mid_core_hi_db=-4.0,
        mud_to_pres_lo_db=2.0,
        mud_to_pres_hi_db=20.0,
        mud_to_pres_core_lo_db=6.0,
        mud_to_pres_core_hi_db=16.0,
        lm_decay_mtf_lo_db=-11.5,
        lm_decay_mtf_hi_db=5.5,
        lm_decay_mtf_core_lo_db=-9.5,
        lm_decay_mtf_core_hi_db=2.5,
        lm_mod_depth_lo_db=2.5,
        lm_mod_depth_hi_db=14.0,
    ),
    "universal": GenreCorridor(
        name="universal",
        lufs_lo=-18.0,
        lufs_hi=-8.0,
        plr_lo_db=7.0,
        plr_hi_db=20.0,
        sharpness_max_acum=2.15,
        roughness_max_asper=0.95,
        side_to_mid_lo_db=-20.0,
        side_to_mid_hi_db=-2.5,
        allow_mono=False,
        car_boom_max_db=9.5,
        earbuds_sharp_max_acum=2.60,
        earbuds_3k6k_max_db=5.5,
        pumping_max_db=3.5,
        sub_mono_min_corr=0.75,
        lra_lo_lu=2.0,
        lra_hi_lu=16.0,
        erb_slope_lo_db_per_oct=-6.5,
        erb_slope_hi_db_per_oct=-1.0,
        sharpness_core_hi_acum=1.85,
        roughness_core_hi_asper=0.60,
        side_to_mid_core_lo_db=-14.0,
        side_to_mid_core_hi_db=-4.5,
        mud_to_pres_lo_db=-7.5,
        mud_to_pres_hi_db=16.0,
        mud_to_pres_core_lo_db=-3.0,
        mud_to_pres_core_hi_db=10.0,
        lm_decay_mtf_lo_db=-6.0,
        lm_decay_mtf_hi_db=8.5,
        lm_decay_mtf_core_lo_db=-1.5,
        lm_decay_mtf_core_hi_db=5.5,
        lm_mod_depth_lo_db=2.5,
        lm_mod_depth_hi_db=16.0,
        drums_minus_guitars_lo_db=-8.0,
        drums_minus_guitars_hi_db=6.0,
        drums_minus_guitars_core_hi_db=4.5,
        bass_minus_guitars_lo_db=-8.0,
        bass_minus_guitars_hi_db=6.5,
    ),
}


def get_calibrated_genre_corridor(genre: str) -> GenreCorridor:
    """Return commercial GenreCorridor calibrated with any cached local reference manifold."""
    base = GENRE_CORRIDORS.get(genre, GENRE_CORRIDORS["universal"])
    from mix_alchemist.engine.mix_score_v3_manifold import (
        load_commercial_manifold,
    )

    man = load_commercial_manifold(genre)
    if man is None or not man.corridor_overrides:
        return base
    valid_fields = set(GenreCorridor.__dataclass_fields__.keys()) - {"name", "allow_mono"}
    updates = {k: float(v) for k, v in man.corridor_overrides.items() if k in valid_fields}
    return replace(base, **updates) if updates else base


def get_stem_balance_corridor(genre: str) -> dict[str, Any]:
    """Return the calibrated stem-balance corridor dict (pro manifold if present, else clean default)."""
    corr = get_calibrated_genre_corridor(genre)
    from mix_alchemist.engine.mix_score_v3_manifold import (
        load_commercial_manifold,
    )

    man = load_commercial_manifold(genre)
    from_manifold = bool(
        man is not None
        and isinstance(man.corridor_overrides, dict)
        and "drums_minus_guitars_hi_db" in man.corridor_overrides
    )
    return {
        "genre": corr.name,
        "source": "pro_manifold" if from_manifold else "default_corridor",
        "drums_minus_guitars_lo_db": round(float(corr.drums_minus_guitars_lo_db), 3),
        "drums_minus_guitars_hi_db": round(float(corr.drums_minus_guitars_hi_db), 3),
        "drums_minus_guitars_core_hi_db": round(float(corr.drums_minus_guitars_core_hi_db), 3),
        "bass_minus_guitars_lo_db": round(float(corr.bass_minus_guitars_lo_db), 3),
        "bass_minus_guitars_hi_db": round(float(corr.bass_minus_guitars_hi_db), 3),
    }


def compute_active_stem_balance_db(
    resolved_stems: dict[str, np.ndarray],
    sr: int = SR_DEFAULT,
) -> dict[str, Any]:
    """Compute active-window RMS drums-vs-guitars & bass-vs-guitars stem balance (dB)."""
    if not resolved_stems:
        return {
            "drums_minus_guitars_db": None,
            "bass_minus_guitars_db": None,
            "guitar_active": False,
        }

    stems_f64 = {k: ensure_stereo_f32(v).astype(np.float64) for k, v in resolved_stems.items()}
    n = min(len(v) for v in stems_f64.values())
    if n < 16:
        return {
            "drums_minus_guitars_db": None,
            "bass_minus_guitars_db": None,
            "guitar_active": False,
        }

    hop = max(1, int(round(0.05 * sr)))
    nf = n // hop
    mix_sum = sum(v[:n] for v in stems_f64.values())
    if nf >= 4:
        n_use = nf * hop
        e_mix_f = np.mean(mix_sum[:n_use].reshape(nf, hop, 2) ** 2, axis=(1, 2))
        peak_e = float(np.max(e_mix_f))
        act = e_mix_f >= max(peak_e * 1e-2, 1e-14)
        if not np.any(act):
            act = np.ones(nf, dtype=bool)

        def _active_energy(arr: np.ndarray) -> float:
            ef = np.mean(arr[:n_use].reshape(nf, hop, 2) ** 2, axis=(1, 2))
            return float(np.mean(ef[act]))

        e_mix_act = float(np.mean(e_mix_f[act]))
    else:

        def _active_energy(arr: np.ndarray) -> float:
            return float(np.mean(arr[:n] ** 2))

        e_mix_act = float(np.mean(mix_sum[:n] ** 2))

    gtr_key = "guitar" if "guitar" in stems_f64 else ("guitars" if "guitars" in stems_f64 else None)
    if gtr_key is None or e_mix_act <= 1e-14:
        return {
            "drums_minus_guitars_db": None,
            "bass_minus_guitars_db": None,
            "guitar_active": False,
        }

    e_gtr = _active_energy(stems_f64[gtr_key])
    gtr_rel_db = 10.0 * math.log10(max(e_gtr, 1e-18) / max(e_mix_act, 1e-18))
    guitar_active = bool(e_gtr > 1e-10 and gtr_rel_db > -30.0)
    gtr_db = 10.0 * math.log10(max(e_gtr, 1e-18))

    dg_db: float | None = None
    if "drums" in stems_f64:
        e_drm = _active_energy(stems_f64["drums"])
        if e_drm > 1e-10 and e_gtr > 1e-10:
            dg_db = round(10.0 * math.log10(e_drm) - gtr_db, 3)

    bg_db: float | None = None
    if "bass" in stems_f64:
        e_bas = _active_energy(stems_f64["bass"])
        if e_bas > 1e-10 and e_gtr > 1e-10:
            bg_db = round(10.0 * math.log10(e_bas) - gtr_db, 3)

    return {
        "drums_minus_guitars_db": dg_db,
        "bass_minus_guitars_db": bg_db,
        "guitar_active": guitar_active,
    }


def ensure_stereo_f32(audio: np.ndarray) -> np.ndarray:
    """Coerce 1-D or 2-D audio into contiguous float32 (N, 2) stereo."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    elif arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] != 2:
        arr = arr.T
    if arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    return np.ascontiguousarray(arr[:, :2], dtype=np.float32)


def _k_weighting_sos(sr: int) -> np.ndarray:
    """ITU-R BS.1770-4 K-weighting cascade (pre-shelf + 38 Hz RLB high-pass)."""
    # Exact RBJ high-shelf (+4 dB @ 1681.97 Hz, Q=0.7071) + 2nd-order 38 Hz HPF
    w0 = 2.0 * math.pi * 1681.974450955533 / float(sr)
    a_amp = 10.0 ** (4.0 / 40.0)
    alpha = math.sin(w0) / (2.0 * 0.7071752369554196)
    cw = math.cos(w0)
    sq = 2.0 * math.sqrt(a_amp) * alpha
    b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cw + sq)
    b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cw)
    b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cw - sq)
    a0 = (a_amp + 1.0) - (a_amp - 1.0) * cw + sq
    a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cw)
    a2 = (a_amp + 1.0) - (a_amp - 1.0) * cw - sq
    shelf = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    hpf = sp_sig.butter(2, 38.13547087602444, btype="high", fs=sr, output="sos")
    return np.vstack([shelf, hpf])


def measure_lufs_bs1770(audio_stereo: np.ndarray, sr: int = SR_DEFAULT) -> float:
    """Fast BS.1770-4 gated integrated loudness in LUFS."""
    x = ensure_stereo_f32(audio_stereo).astype(np.float64)
    if len(x) < max(64, int(0.05 * sr)):
        return -70.0
    sos = _k_weighting_sos(sr)
    xk = sp_sig.sosfilt(sos, x, axis=0)
    blk = max(1, int(round(0.4 * sr)))
    hop = max(1, int(round(0.1 * sr)))
    if len(xk) < blk:
        p = float(np.mean(xk[:, 0] ** 2 + xk[:, 1] ** 2))
        return float(-0.691 + 10.0 * math.log10(max(p, 1e-12)))
    # Vectorized block mean power via cumsum
    p_inst = xk[:, 0] ** 2 + xk[:, 1] ** 2
    cs = np.concatenate([[0.0], np.cumsum(p_inst)])
    idx = np.arange(0, len(xk) - blk + 1, hop)
    blk_p = (cs[idx + blk] - cs[idx]) / float(blk)
    blk_lufs = -0.691 + 10.0 * np.log10(np.maximum(blk_p, 1e-12))
    abs_mask = blk_lufs > -70.0
    if not np.any(abs_mask):
        return -70.0
    p_abs = float(np.mean(blk_p[abs_mask]))
    rel_thr = -0.691 + 10.0 * math.log10(max(p_abs, 1e-12)) - 10.0
    rel_mask = abs_mask & (blk_lufs > rel_thr)
    p_final = float(np.mean(blk_p[rel_mask])) if np.any(rel_mask) else p_abs
    return float(-0.691 + 10.0 * math.log10(max(p_final, 1e-12)))


def measure_true_peak_dbtp(audio_stereo: np.ndarray) -> float:
    """Fast 4x oversampled True Peak in dBTP using local peak neighborhood resampling."""
    x = ensure_stereo_f32(audio_stereo)
    if x.size == 0:
        return -120.0
    max_abs = float(np.max(np.abs(x)))
    if max_abs < 1e-9:
        return -120.0
    # Upsample top peak neighborhoods 4x for accurate inter-sample peak detection
    peak = max_abs
    n = len(x)
    for ch in range(2):
        col = x[:, ch]
        abs_c = np.abs(col)
        thr = max(0.50 * max_abs, 1e-6)
        cand = np.flatnonzero(abs_c >= thr)
        if cand.size == 0:
            continue
        # Take up to 12 highest peaks spaced by >= 64 samples
        order = cand[np.argsort(abs_c[cand])[::-1]]
        chosen: list[int] = []
        for idx in order:
            ii = int(idx)
            if all(abs(ii - c) >= 64 for c in chosen):
                chosen.append(ii)
                if len(chosen) >= 12:
                    break
        for c in chosen:
            lo, hi = max(0, c - 48), min(n, c + 48)
            seg = col[lo:hi].astype(np.float64)
            if len(seg) >= 8:
                up = sp_sig.resample_poly(seg, 4, 1)
                peak = max(peak, float(np.max(np.abs(up))))
    return float(20.0 * math.log10(max(peak, 1e-12)))


def _rbj_peaking_sos(freq_hz: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    w0 = 2.0 * math.pi * float(freq_hz) / float(sr)
    a_amp = 10.0 ** (float(gain_db) / 40.0)
    alpha = math.sin(w0) / (2.0 * float(q))
    cw = math.cos(w0)
    b0, b1, b2 = 1.0 + alpha * a_amp, -2.0 * cw, 1.0 - alpha * a_amp
    a0, a1, a2 = 1.0 + alpha / a_amp, -2.0 * cw, 1.0 - alpha / a_amp
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _rbj_low_shelf_sos(freq_hz: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    w0 = 2.0 * math.pi * float(freq_hz) / float(sr)
    a_amp = 10.0 ** (float(gain_db) / 40.0)
    alpha = math.sin(w0) / (2.0 * float(q))
    cw = math.cos(w0)
    sq = 2.0 * math.sqrt(a_amp) * alpha
    b0 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cw + sq)
    b1 = 2.0 * a_amp * ((a_amp - 1.0) - (a_amp + 1.0) * cw)
    b2 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cw - sq)
    a0 = (a_amp + 1.0) + (a_amp - 1.0) * cw + sq
    a1 = -2.0 * ((a_amp - 1.0) + (a_amp + 1.0) * cw)
    a2 = (a_amp + 1.0) + (a_amp - 1.0) * cw - sq
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _rbj_high_shelf_sos(freq_hz: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    w0 = 2.0 * math.pi * float(freq_hz) / float(sr)
    a_amp = 10.0 ** (float(gain_db) / 40.0)
    alpha = math.sin(w0) / (2.0 * float(q))
    cw = math.cos(w0)
    sq = 2.0 * math.sqrt(a_amp) * alpha
    b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cw + sq)
    b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cw)
    b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cw - sq)
    a0 = (a_amp + 1.0) - (a_amp - 1.0) * cw + sq
    a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cw)
    a2 = (a_amp + 1.0) - (a_amp - 1.0) * cw - sq
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def erb32_edges_hz(f_lo: float = 40.0, f_hi: float = 16000.0, n_bands: int = 32) -> np.ndarray:
    """Glasberg-Moore ERB-rate spaced band edges."""
    e_lo = 21.4 * math.log10(0.00437 * f_lo + 1.0)
    e_hi = 21.4 * math.log10(0.00437 * f_hi + 1.0)
    e_lin = np.linspace(e_lo, e_hi, n_bands + 1)
    return (10.0 ** (e_lin / 21.4) - 1.0) / 0.00437


def compute_erb32_profile(
    audio_stereo: np.ndarray, sr: int = SR_DEFAULT
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute 32-band ERB relative dB profile + (freqs, psd_energy, centers_hz)."""
    x = ensure_stereo_f32(audio_stereo).astype(np.float64)
    nfft = min(8192, max(1024, 1 << int(math.floor(math.log2(max(1024, len(x)))))))
    freqs, pl = sp_sig.welch(x[:, 0], fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
    _, pr = sp_sig.welch(x[:, 1], fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
    p_tot = np.maximum(0.5 * (pl + pr), 1e-24)
    tot_sum = max(float(np.sum(p_tot)), 1e-24)
    edges = erb32_edges_hz(40.0, min(16000.0, 0.46 * sr), 32)
    centers = np.sqrt(edges[:-1] * edges[1:])
    erb_db = np.empty(32, dtype=np.float64)
    for i in range(32):
        mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        val = (
            float(np.sum(p_tot[mask]))
            if np.any(mask)
            else float(p_tot[int(np.argmin(np.abs(freqs - centers[i])))])
        )
        erb_db[i] = 10.0 * math.log10(max(val / tot_sum, 1e-12))
    return erb_db, freqs, p_tot, centers


def _local_resonance_spike_db(
    freqs: np.ndarray, psd: np.ndarray, sr: int
) -> tuple[float, float, float]:
    """Measure local spectral resonance spike prominence (1/6-oct above 1-oct local baseline, 500 Hz..14 kHz)."""
    f_hi = min(14000.0, 0.45 * sr)
    # 1/6-octave grid (~30 bands from 500 Hz to 14 kHz)
    n_oct = math.log2(f_hi / 500.0)
    n_bins = max(12, int(round(n_oct * 6.0)))
    edges = 500.0 * (2.0 ** (np.linspace(0.0, n_oct, n_bins + 1)))
    centers = np.sqrt(edges[:-1] * edges[1:])
    b_db = np.empty(n_bins, dtype=np.float64)
    b_flat = np.empty(n_bins, dtype=np.float64)
    for i in range(n_bins):
        m = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if np.any(m):
            seg = np.maximum(psd[m], 1e-24)
            b_db[i] = 10.0 * math.log10(float(np.mean(seg)))
            # Spectral flatness inside band: pure vocal/flute harmonic is very peaky (<0.05); EQ resonance is broader
            gmean = float(np.exp(np.mean(np.log(seg))))
            amean = float(np.mean(seg))
            b_flat[i] = gmean / max(amean, 1e-24)
        else:
            idx = int(np.argmin(np.abs(freqs - centers[i])))
            b_db[i] = 10.0 * math.log10(max(float(psd[idx]), 1e-24))
            b_flat[i] = 0.5

    # 1/3-octave (2-bin) smoothed peak prominence vs +-0.8-octave linear tangent:
    # Flanks at i-6..i-4 & i+4..i+6 lie completely outside a Q=3.5 resonance skirt, capturing the FULL
    # +2/+4/+7 dB spike while 2-bin averaging suppresses narrow single-harmonic vocal/hi-hat peaks!
    b_sm = np.convolve(b_db, np.array([0.25, 0.50, 0.25]), mode="same")
    prom = np.zeros(n_bins, dtype=np.float64)
    for i in range(n_bins):
        if i >= 5 and i + 5 < n_bins:
            left_v = float(np.mean(b_db[max(0, i - 6) : i - 3]))
            right_v = float(np.mean(b_db[i + 4 : min(n_bins, i + 7)]))
            lin_base = 0.5 * (left_v + right_v)
            raw_prom = max(0.0, b_sm[i] - lin_base)
            # Suppress pure roll-off knees where right flank plunges > 10 dB below left flank
            if (left_v - right_v) > 10.0 and (b_sm[i] - left_v) < 0.8:
                raw_prom *= 0.20
            flat_w = float(np.clip((b_flat[i] - 0.02) / 0.10, 0.40, 1.0))
            prom[i] = raw_prom * flat_w

    pres_mask = (centers >= 2000.0) & (centers <= 7500.0)
    weighted_prom = np.where(pres_mask, prom * 1.25, prom)
    best_idx = int(np.argmax(weighted_prom))
    harsh_mask = (centers >= 2500.0) & (centers <= 6000.0)
    harsh_prom = float(np.max(prom[harsh_mask])) if np.any(harsh_mask) else 0.0
    return float(weighted_prom[best_idx]), float(centers[best_idx]), harsh_prom


def measure_mosqito_ecma(audio_stereo: np.ndarray, sr: int = SR_DEFAULT) -> dict[str, float]:
    """Measure authentic MOSQITO DIN 45692 Sharpness (acum) & ECMA-418-2 Sottek Roughness (asper)."""
    try:
        from mosqito.sq_metrics import roughness_ecma, sharpness_din_st
    except ImportError as exc:
        raise ImportError(
            "Optional dependency 'mosqito' is required for measure_mosqito_ecma(); "
            "install it with `pip install mosqito`."
        ) from exc

    x = ensure_stereo_f32(audio_stereo)
    mono = 0.5 * (x[:, 0].astype(np.float64) + x[:, 1].astype(np.float64))
    n2 = min(len(mono), int(2.0 * sr))
    off = max(0, (len(mono) - n2) // 2)
    sl = mono[off : off + n2]
    if sr != 48000:
        g = math.gcd(48000, sr)
        m48 = sp_sig.resample_poly(sl, 48000 // g, sr // g)
    else:
        m48 = sl.copy()
    rms = math.sqrt(float(np.mean(m48**2)) + 1e-15)
    if rms < 1e-8:
        return {"sharpness_acum": 0.0, "roughness_ecma_asper": 0.0}
    m48_pa = m48 * (0.20 / rms)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sharp = float(sharpness_din_st(m48_pa, 48000, weighting="din", field_type="free"))
        n1 = min(len(m48_pa), 48000)
        off1 = max(0, (len(m48_pa) - n1) // 2)
        r_val, r_time, _, _, _ = roughness_ecma(m48_pa[off1 : off1 + n1], 48000)
        rt = np.asarray(r_time, dtype=np.float64)
        rt = rt[np.isfinite(rt)]
        if rt.size >= 4:
            rough = float(0.5 * np.median(rt) + 0.5 * np.percentile(rt, 80))
        else:
            rough = float(r_val) if math.isfinite(float(r_val)) else 0.0
    if not math.isfinite(sharp):
        sharp = 1.5
    return {"sharpness_acum": round(sharp, 4), "roughness_ecma_asper": round(max(0.0, rough), 4)}


def _compute_4band_micro_crest_and_pumping(audio_stereo: np.ndarray, sr: int) -> dict[str, float]:
    """Compute 4-band 10ms vs 300ms RMS micro-crest (dB) and broadband 1..6 Hz pumping depth (dB)."""
    x = ensure_stereo_f32(audio_stereo).astype(np.float64)
    mono = 0.5 * (x[:, 0] + x[:, 1])
    n = len(mono)
    n10 = max(8, int(round(0.010 * sr)))
    n300 = max(n10 * 4, int(round(0.300 * sr)))
    if n < n300:
        return {"micro_crest_db": 4.0, "pumping_2hz_db": 0.0}

    bands = ((40.0, 200.0), (200.0, 1000.0), (1000.0, 4000.0), (4000.0, min(14000.0, 0.45 * sr)))
    crests: list[float] = []
    for lo, hi in bands:
        sos = sp_sig.butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
        y = sp_sig.sosfilt(sos, mono)
        y2 = y * y
        cs = np.concatenate([[0.0], np.cumsum(y2)])
        idx = np.arange(0, n - n300 + 1, n10)
        if len(idx) < 4:
            continue
        p300 = (cs[idx + n300] - cs[idx]) / float(n300)
        mid_off = (n300 - n10) // 2
        p10 = (cs[idx + mid_off + n10] - cs[idx + mid_off]) / float(n10)
        active = p300 > (0.05 * float(np.median(p300)) + 1e-12)
        if np.any(active):
            c_db = 10.0 * np.log10(np.maximum(p10[active], 1e-15) / np.maximum(p300[active], 1e-15))
            crests.append(float(np.percentile(c_db, 90)))
    micro_crest = float(np.mean(crests)) if crests else 4.0

    # Broadband 1..6 Hz tonal pumping depth on >160 Hz high-passed envelope:
    # Weights by narrowband tonal dominance (ratio of peak 1.2..4.5 Hz modulation power to total 0.5..15 Hz AC power)
    # so natural sparse strumming/drum hits (broadband rhythm) aren't false-flagged while 2 Hz bus pumping IS caught!
    sos_hp = sp_sig.butter(2, 160.0, btype="high", fs=sr, output="sos")
    y_hp = sp_sig.sosfilt(sos_hp, mono)
    hop = max(1, int(round(0.020 * sr)))  # 50 Hz envelope sample rate
    n_frames = n // hop
    if n_frames >= 32:
        env = np.sqrt(np.mean(y_hp[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-12)
        env_db = 20.0 * np.log10(np.maximum(env, 1e-8))
        env_c = env_db - float(np.mean(env_db))
        f_env = np.fft.rfftfreq(len(env_c), d=hop / float(sr))
        spec = np.abs(np.fft.rfft(env_c * np.hanning(len(env_c))))
        mag = (2.0 / len(env_c)) * spec
        m_pump = (f_env >= 1.2) & (f_env <= 5.0)
        m_tot = (f_env >= 0.5) & (f_env <= 15.0)
        if np.any(m_pump) and np.any(m_tot):
            pk_idx = int(np.argmax(mag[m_pump]))
            raw_pump = float(2.0 * mag[m_pump][pk_idx] / 0.5)
            # Local 3-bin peak power / total AC modulation power -> ~0.75-0.95 for 2 Hz pumping, ~0.12-0.30 for strums/drums
            pump_bins = np.flatnonzero(m_pump)
            pk_bin = int(pump_bins[pk_idx])
            lo_b, hi_b = max(1, pk_bin - 1), min(len(spec), pk_bin + 2)
            tonal_share = float(np.sum(spec[lo_b:hi_b] ** 2)) / max(
                float(np.sum(spec[m_tot] ** 2)), 1e-12
            )
            tonal_w = float(np.clip((tonal_share - 0.18) / 0.30, 0.15, 1.0))
            pumping_db = raw_pump * tonal_w
        else:
            pumping_db = 0.0
    else:
        pumping_db = 0.0

    return {"micro_crest_db": round(micro_crest, 3), "pumping_2hz_db": round(pumping_db, 3)}


def _compute_iacc_and_stereo(audio_stereo: np.ndarray, sr: int) -> dict[str, float]:
    """Compute 24-Bark interaural coherence IACC(z), sub-120 Hz mono corr, side/mid ratio & L/R balance."""
    x = ensure_stereo_f32(audio_stereo).astype(np.float64)
    l_ch, r_ch = x[:, 0], x[:, 1]
    mid, side = 0.5 * (l_ch + r_ch), 0.5 * (l_ch - r_ch)
    e_l, e_r = float(np.mean(l_ch**2)), float(np.mean(r_ch**2))
    e_m, e_s = float(np.mean(mid**2)), float(np.mean(side**2))
    lr_bal_db = 10.0 * math.log10(max(e_l, 1e-18) / max(e_r, 1e-18))
    side_to_mid_db = 10.0 * math.log10(max(e_s, 1e-18) / max(e_m, 1e-18))

    nfft = min(4096, max(1024, 1 << int(math.floor(math.log2(max(1024, len(x)))))))
    freqs, p_ll = sp_sig.welch(l_ch, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
    _, p_rr = sp_sig.welch(r_ch, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
    _, p_lr = sp_sig.csd(l_ch, r_ch, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
    p_tot = np.maximum(0.5 * (p_ll + p_rr), 1e-24)

    # Sub-120 Hz correlation & energy share
    m_sub = (freqs >= 25.0) & (freqs <= 120.0)
    if np.any(m_sub):
        re_lr = float(np.sum(np.real(p_lr[m_sub])))
        denom = math.sqrt(max(float(np.sum(p_ll[m_sub])) * float(np.sum(p_rr[m_sub])), 1e-24))
        sub_corr = float(np.clip(re_lr / denom, -1.0, 1.0))
        sub_share = float(np.sum(p_tot[m_sub]) / max(float(np.sum(p_tot)), 1e-24))
    else:
        sub_corr, sub_share = 1.0, 0.0

    # 24-Bark mid/high coherence (250 Hz..8 kHz)
    m_mid = (freqs >= 250.0) & (freqs <= 8000.0)
    if np.any(m_mid):
        re_m = float(np.sum(np.real(p_lr[m_mid])))
        denom_m = math.sqrt(max(float(np.sum(p_ll[m_mid])) * float(np.sum(p_rr[m_mid])), 1e-24))
        mid_corr = float(np.clip(re_m / denom_m, -1.0, 1.0))
    else:
        mid_corr = 1.0

    # Negative-phase band fraction across 24 Bark edges
    bark_edges = erb32_edges_hz(120.0, min(10000.0, 0.45 * sr), 24)
    neg_bands = 0
    for i in range(24):
        bm = (freqs >= bark_edges[i]) & (freqs < bark_edges[i + 1])
        if np.any(bm):
            c_b = float(np.sum(np.real(p_lr[bm]))) / math.sqrt(
                max(float(np.sum(p_ll[bm])) * float(np.sum(p_rr[bm])), 1e-24)
            )
            if c_b < -0.15:
                neg_bands += 1

    return {
        "side_to_mid_db": round(side_to_mid_db, 3),
        "lr_balance_db": round(lr_bal_db, 3),
        "sub_corr_120hz": round(sub_corr, 4),
        "sub_energy_share": round(sub_share, 4),
        "mid_corr_250_8k": round(mid_corr, 4),
        "neg_phase_bark_frac": round(neg_bands / 24.0, 4),
    }


def compute_mud_to_presence_db(freqs: np.ndarray, psd: np.ndarray) -> float:
    """Loudness-invariant Mud-to-Presence / Stuffiness Ratio: 200-500 Hz vs 2.5-6 kHz power (dB)."""
    e_mud = max(float(np.sum(psd[(freqs >= 200.0) & (freqs <= 500.0)])), 1e-24)
    e_pres = max(float(np.sum(psd[(freqs >= 2500.0) & (freqs <= 6000.0)])), 1e-24)
    return float(10.0 * math.log10(e_mud / e_pres))


def compute_lowmid_decay_cleanliness(
    audio_stereo: np.ndarray, sr: int = SR_DEFAULT
) -> dict[str, float]:
    """Measure 80-300 Hz inter-transient decay cleanliness via Schroeder MTF & stereo modulation depth.

    Uses true stereo power envelope 0.5*(L^2 + R^2) so stereo decorrelated room tails cannot cancel out:
      - `lowmid_decay_mtf_db`: 10*log10(P_env[3..15 Hz] / P_env[0.3..2.0 Hz]); drops sharply under boomy
        long-tail drum reverb smear, rises under overly dry/gated/choppy low-mid decay.
      - `lowmid_mod_depth_db`: median local 1s P90 - P15 modulation depth (dB) of 20 ms stereo energy.
    """
    x64 = ensure_stereo_f32(audio_stereo).astype(np.float64)
    sos = sp_sig.butter(4, [80.0, 300.0], btype="bandpass", fs=sr, output="sos")
    y = sp_sig.sosfilt(sos, x64, axis=0)
    p_inst = 0.5 * (y[:, 0] ** 2 + y[:, 1] ** 2)
    win = max(16, int(round(0.020 * sr)))
    hop = max(8, int(round(0.005 * sr)))
    if len(p_inst) < win + hop * 40:
        return {"lowmid_decay_mtf_db": 2.5, "lowmid_mod_depth_db": 5.0}

    cs = np.concatenate([[0.0], np.cumsum(p_inst)])
    idx = np.arange(0, len(p_inst) - win + 1, hop)
    e20 = np.maximum((cs[idx + win] - cs[idx]) / float(win), 1e-18)

    p_bb = 0.5 * (x64[:, 0] ** 2 + x64[:, 1] ** 2)
    csb = np.concatenate([[0.0], np.cumsum(p_bb)])
    ebb = (csb[idx + win] - csb[idx]) / float(win)
    act = ebb > (0.05 * float(np.median(ebb)) + 1e-12)
    if int(np.sum(act)) < 40:
        act = np.ones(len(idx), dtype=bool)

    edb = 10.0 * np.log10(e20)
    blk = 200  # 1.0 s at 200 Hz
    deps = [
        float(
            np.percentile(edb[b : b + blk][act[b : b + blk]], 90)
            - np.percentile(edb[b : b + blk][act[b : b + blk]], 15)
        )
        for b in range(0, len(idx) - blk // 2, blk // 2)
        if int(np.sum(act[b : b + blk])) >= 80
    ]
    mod_depth = (
        float(np.median(deps))
        if deps
        else float(np.percentile(edb[act], 90) - np.percentile(edb[act], 15))
    )

    ec = edb[act] - float(np.mean(edb[act]))
    spec = np.abs(np.fft.rfft(ec * np.hanning(len(ec)))) ** 2
    fm = np.fft.rfftfreq(len(ec), d=hop / float(sr))
    p_fast = float(np.sum(spec[(fm >= 3.0) & (fm <= 15.0)]))
    p_slow = max(float(np.sum(spec[(fm >= 0.3) & (fm <= 2.0)])), 1e-12)
    mtf_db = float(10.0 * math.log10(max(p_fast, 1e-12) / p_slow))
    return {
        "lowmid_decay_mtf_db": round(mtf_db, 3),
        "lowmid_mod_depth_db": round(mod_depth, 3),
    }


def _corridor_dev(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo - val
    if val > hi:
        return val - hi
    return 0.0


def _sigmoid(x: float) -> float:
    x_c = max(-40.0, min(40.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x_c))


def infer_genre_posterior(
    audio_stereo: np.ndarray, sr: int = SR_DEFAULT, *, temperature: float = 1.0
) -> dict[str, float]:
    """Smooth temperature-scaled posterior over the 5 commercial genre corridors.

    Avoids discontinuous loudness cliffs around -12..-14 LUFS when spectral balance
    strongly indicates a guitar-driven, sub-heavy, or high-DR acoustic profile.
    """
    lufs = measure_lufs_bs1770(audio_stereo, sr)
    tp = measure_true_peak_dbtp(audio_stereo)
    plr = tp - lufs
    erb_db, freqs, psd, _ = compute_erb32_profile(audio_stereo, sr)
    sub_e = float(np.sum(psd[(freqs >= 30.0) & (freqs <= 75.0)])) / max(float(np.sum(psd)), 1e-24)
    tilt = float(np.mean(erb_db[18:26])) - float(np.mean(erb_db[6:14]))

    # Smooth continuous evidence features (zero hard loudness cliff at -12.5 LUFS)
    quiet_dr = _sigmoid((-14.2 - lufs) / 1.2) * _sigmoid((plr - 12.8) / 1.4)
    sub_heavy = _sigmoid((sub_e - 0.28) / 0.06) * _sigmoid((lufs + 13.0) / 1.5)
    edm_vs_hh = _sigmoid((10.2 - plr) / 1.4)
    rock_tilt = _sigmoid((tilt + 6.0) / 1.8)
    rock_loud = _sigmoid((lufs + 14.5) / 1.8)  # gentle transition across -12..-16 LUFS

    logits = {
        "acoustic_jazz": 3.4 * quiet_dr - 1.4 * sub_heavy - 0.6,
        "edm_electronic": 3.2 * sub_heavy * edm_vs_hh - 0.8,
        "hiphop_808": 3.2 * sub_heavy * (1.0 - edm_vs_hh) - 0.8,
        "rock_metal": 2.4 * rock_tilt * rock_loud - 0.8 * sub_heavy - 0.2,
        "pop_vocal": 0.9 * (1.0 - rock_tilt) * (1.0 - sub_heavy) * (1.0 - quiet_dr) + 0.15,
    }
    inv_t = 1.0 / max(0.1, float(temperature))
    scaled = {k: v * inv_t for k, v in logits.items()}
    m = max(scaled.values())
    exps = {k: math.exp(v - m) for k, v in scaled.items()}
    z = sum(exps.values()) or 1.0
    return {k: float(v / z) for k, v in exps.items()}


def infer_genre_from_audio(audio_stereo: np.ndarray, sr: int = SR_DEFAULT) -> str:
    """Soft heuristic genre classifier across the 5 commercial corridors when genre='auto'."""
    post = infer_genre_posterior(audio_stereo, sr)
    return max(post, key=lambda k: post[k])


def compute_tonal_dyn_pillar(
    audio_stereo: np.ndarray,
    sr: int = SR_DEFAULT,
    genre: str = "universal",
    orig_stereo: np.ndarray | None = None,
    ref_erb_corridor: tuple[np.ndarray, np.ndarray] | None = None,
    ref_erb_core: tuple[np.ndarray, np.ndarray] | None = None,
    ref_is_single: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Compute Pillar 2 (Genre-Corridor Tonal, 2 Physics Axes, ECMA-418-2 Psychoacoustics, Micro-Dyn & IACC)."""
    corr = get_calibrated_genre_corridor(genre)
    x = ensure_stereo_f32(audio_stereo)
    lufs = measure_lufs_bs1770(x, sr)
    tp = measure_true_peak_dbtp(x)
    plr = tp - lufs

    erb_db, freqs, psd, centers = compute_erb32_profile(x, sr)
    spike_w_db, spike_hz, harsh_prom_db = _local_resonance_spike_db(freqs, psd, sr)
    mud_pres_db = compute_mud_to_presence_db(freqs, psd)
    lm_dec = compute_lowmid_decay_cleanliness(x, sr)
    mq = measure_mosqito_ecma(x, sr)
    mdyn = _compute_4band_micro_crest_and_pumping(x, sr)
    st = _compute_iacc_and_stereo(x, sr)

    # 1) 32-band ERB corridor + inner pro-core IQR gradient + local spectral resonance spike (28%)
    erb_mae = 0.0
    erb_core_mae = 0.0
    erb_peak_ex = 0.0
    if ref_erb_corridor is not None:
        lo_erb, hi_erb = ref_erb_corridor
        dev = np.maximum(0.0, np.maximum(lo_erb - erb_db, erb_db - hi_erb))
        erb_mae = float(np.mean(dev))
        if ref_erb_core is not None:
            c_lo, c_hi = ref_erb_core
            c_dev = np.maximum(0.0, np.maximum(c_lo - erb_db, erb_db - c_hi))
            erb_core_mae = float(np.mean(c_dev))
        if ref_is_single:
            hi_ex = np.where(
                (centers >= 250.0) & (centers <= 7500.0), np.maximum(0.0, erb_db - hi_erb), 0.0
            )
            hz_w = np.where((centers >= 2000.0) & (centers <= 7500.0), 1.6, 1.0)
            erb_peak_ex = float(np.max(hi_ex * hz_w))
        erb_core_pen = min(5.5, 1.9 * erb_core_mae)
        s_erb_bal = float(
            np.clip(98.5 - erb_core_pen - 12.0 * erb_mae - 9.5 * erb_peak_ex, 5.0, 99.0)
        )
    else:
        m_fit = (centers >= 80.0) & (centers <= 10000.0)
        oct_x = np.log2(centers[m_fit] / 1000.0)
        slope = float(np.polyfit(oct_x, erb_db[m_fit], 1)[0])
        slope_dev = _corridor_dev(slope, corr.erb_slope_lo_db_per_oct, corr.erb_slope_hi_db_per_oct)
        s_erb_bal = float(np.clip(97.5 - 12.0 * slope_dev, 20.0, 98.5))

    spike_excess = max(0.0, spike_w_db - corr.spike_max_db) + 2.4 * max(
        0.0, harsh_prom_db - corr.harsh_prom_max_db
    )
    s_erb = float(np.clip(s_erb_bal - 9.0 * spike_excess, 0.0, 99.0))

    # 2) Two General Psychoacoustic Physics Axes calibrated on 30-track pro manifold (18%)
    #    (a) Mud-to-Presence / Stuffiness Ratio (200-500 Hz vs 2.5-6 kHz): penalizes BOTH stuffy/muddy AND harsh/radio
    mud_core_dev = _corridor_dev(
        mud_pres_db, corr.mud_to_pres_core_lo_db, corr.mud_to_pres_core_hi_db
    )
    mud_outer_dev = _corridor_dev(mud_pres_db, corr.mud_to_pres_lo_db, corr.mud_to_pres_hi_db)
    s_mud_pres = float(
        np.clip(98.5 - min(7.0, 1.9 * mud_core_dev) - 4.8 * mud_outer_dev, 5.0, 98.5)
    )
    #    (b) Low-Mid Decay Cleanliness (80-300 Hz MTF & modulation depth): penalizes BOTH boomy reverb smear AND over-dry decay
    mtf_val = lm_dec["lowmid_decay_mtf_db"]
    mod_val = lm_dec["lowmid_mod_depth_db"]
    mtf_core_dev = _corridor_dev(
        mtf_val, corr.lm_decay_mtf_core_lo_db, corr.lm_decay_mtf_core_hi_db
    )
    mtf_outer_dev = _corridor_dev(mtf_val, corr.lm_decay_mtf_lo_db, corr.lm_decay_mtf_hi_db)
    mod_outer_dev = _corridor_dev(mod_val, corr.lm_mod_depth_lo_db, corr.lm_mod_depth_hi_db)
    s_lm_decay = float(
        np.clip(
            98.5 - min(7.0, 2.0 * mtf_core_dev) - 4.5 * mtf_outer_dev - 4.0 * mod_outer_dev,
            5.0,
            98.5,
        )
    )
    s_phys = 0.55 * s_mud_pres + 0.45 * s_lm_decay

    # 3) Authentic MOSQITO DIN Sharpness + ECMA-418-2 Sottek Roughness with bounded pro-core resolution (20%)
    sharp_lim = corr.sharpness_max_acum
    rough_lim = corr.roughness_max_asper
    sharp_core_hi = min(sharp_lim, corr.sharpness_core_hi_acum)
    rough_core_hi = min(rough_lim, corr.roughness_core_hi_asper)
    if orig_stereo is not None:
        mq_o = measure_mosqito_ecma(orig_stereo, sr)
        rough_lim = max(rough_lim, mq_o["roughness_ecma_asper"] + 0.12)
        sharp_lim = max(sharp_lim, mq_o["sharpness_acum"] + 0.15)
        rough_core_hi = max(rough_core_hi, mq_o["roughness_ecma_asper"])
        sharp_core_hi = max(sharp_core_hi, mq_o["sharpness_acum"])
    sh_core_ex = max(0.0, mq["sharpness_acum"] - sharp_core_hi)
    rg_core_ex = max(0.0, mq["roughness_ecma_asper"] - rough_core_hi)
    sh_ex = max(0.0, mq["sharpness_acum"] - sharp_lim)
    rg_ex = max(0.0, mq["roughness_ecma_asper"] - rough_lim)
    s_psycho = float(
        np.clip(
            98.5
            - min(5.5, 11.0 * sh_core_ex)
            - min(5.5, 10.0 * rg_core_ex)
            - 42.0 * sh_ex
            - 38.0 * rg_ex,
            10.0,
            98.5,
        )
    )

    # 4) Loudness & Micro-Dynamic Health (20%; bounded loudness swing so gain-only fails T2!)
    lufs_dev = _corridor_dev(lufs, corr.lufs_lo, corr.lufs_hi)
    plr_dev = _corridor_dev(plr, corr.plr_lo_db, corr.plr_hi_db)
    s_loud = float(np.clip(96.5 - 5.8 * lufs_dev, 18.0, 96.5))
    crest_pen = 18.0 * max(0.0, corr.micro_crest_min_db - mdyn["micro_crest_db"])
    crest_core_pen = min(
        4.5, 4.0 * max(0.0, (corr.micro_crest_min_db + 1.0) - mdyn["micro_crest_db"])
    )
    pump_pen = 22.0 * max(0.0, mdyn["pumping_2hz_db"] - (0.75 * corr.pumping_max_db))
    plr_pen = 10.5 * plr_dev
    s_dyn = float(np.clip(98.5 - plr_pen - crest_pen - crest_core_pen - pump_pen, 0.0, 98.5))
    s_loud_dyn = 0.45 * s_loud + 0.55 * s_dyn

    # 5) 24-Bark IACC(z) & Source-Relative Stereo Width with bounded pro-core resolution (14%)
    width_lo = corr.side_to_mid_lo_db
    if orig_stereo is not None:
        st_o = _compute_iacc_and_stereo(orig_stereo, sr)
        if st_o["side_to_mid_db"] < -24.0:
            width_lo = -60.0
        else:
            width_lo = max(width_lo, st_o["side_to_mid_db"] - 5.0)
    if corr.allow_mono and orig_stereo is None:
        width_pen = 0.0
        width_core_pen = 0.0
    else:
        w_dev = _corridor_dev(st["side_to_mid_db"], width_lo, corr.side_to_mid_hi_db)
        width_pen = min(75.0, 3.2 * w_dev)
        w_cdev = (
            _corridor_dev(
                st["side_to_mid_db"], corr.side_to_mid_core_lo_db, corr.side_to_mid_core_hi_db
            )
            if orig_stereo is None
            else 0.0
        )
        width_core_pen = min(5.0, 1.3 * w_cdev)
    sub_w = min(1.0, max(0.0, st["sub_energy_share"] - 0.08) / 0.18)
    sub_pen = 58.0 * max(0.0, corr.sub_mono_min_corr - st["sub_corr_120hz"]) * sub_w
    sub_core_pen = min(4.5, 16.0 * max(0.0, 0.95 - st["sub_corr_120hz"])) * sub_w
    bal_pen = 12.0 * max(0.0, abs(st["lr_balance_db"]) - 0.8)
    neg_pen = 60.0 * st["neg_phase_bark_frac"]
    s_stereo = float(
        np.clip(
            98.5 - width_pen - width_core_pen - sub_pen - sub_core_pen - bal_pen - neg_pen,
            0.0,
            98.5,
        )
    )

    p_tonal_dyn = (
        0.28 * s_erb + 0.18 * s_phys + 0.20 * s_psycho + 0.20 * s_loud_dyn + 0.14 * s_stereo
    )
    return float(np.clip(p_tonal_dyn, 0.0, 100.0)), {
        "lufs": round(lufs, 3),
        "true_peak_dbtp": round(tp, 3),
        "plr_db": round(plr, 3),
        "s_erb": round(s_erb, 2),
        "s_phys": round(s_phys, 2),
        "s_mud_pres": round(s_mud_pres, 2),
        "s_lm_decay": round(s_lm_decay, 2),
        "s_psycho": round(s_psycho, 2),
        "s_loud_dyn": round(s_loud_dyn, 2),
        "s_stereo": round(s_stereo, 2),
        "erb_corridor_mae_db": round(erb_mae, 3),
        "erb_core_mae_db": round(erb_core_mae, 3),
        "erb_corridor_peak_ex_db": round(erb_peak_ex, 3),
        "spike_weighted_db": round(spike_w_db, 3),
        "spike_freq_hz": round(spike_hz, 1),
        "harsh_prom_2k5_6k_db": round(harsh_prom_db, 3),
        "mud_to_presence_db": round(mud_pres_db, 3),
        "mud_to_pres_core_dev_db": round(mud_core_dev, 3),
        "mud_to_pres_outer_dev_db": round(mud_outer_dev, 3),
        "lm_decay_mtf_core_dev_db": round(mtf_core_dev, 3),
        "lm_decay_mtf_outer_dev_db": round(mtf_outer_dev, 3),
        **lm_dec,
        **mq,
        **mdyn,
        **st,
    }


def _fletcher_munson_quiet_sos(sr: int) -> np.ndarray:
    """Lightweight ISO-226 quiet-listening (~55-60 phon vs 85 phon) perceptual tilt filter."""
    return np.vstack(
        [
            _rbj_low_shelf_sos(140.0, -8.0, 0.65, sr),
            _rbj_peaking_sos(2800.0, 2.5, 0.90, sr),
            _rbj_high_shelf_sos(9000.0, -4.0, 0.707, sr),
        ]
    )


def _time_domain_playback_filters(sr: int) -> dict[str, np.ndarray]:
    """Exact time-domain SOS cascades for phone_mono (300-4k), car_cabin, earbuds_harman, quiet_fm."""
    phone = np.vstack(
        [
            sp_sig.butter(4, 300.0, btype="high", fs=sr, output="sos"),
            sp_sig.butter(2, 4000.0, btype="low", fs=sr, output="sos"),
            _rbj_peaking_sos(2200.0, 2.5, 1.4, sr),
        ]
    )
    car = np.vstack(
        [
            _rbj_peaking_sos(65.0, 5.5, 1.1, sr),
            _rbj_high_shelf_sos(7000.0, -2.0, 0.707, sr),
        ]
    )
    earbuds = np.vstack(
        [
            _rbj_low_shelf_sos(60.0, 2.5, 0.707, sr),
            _rbj_peaking_sos(4200.0, 3.0, 1.2, sr),
        ]
    )
    quiet_fm = _fletcher_munson_quiet_sos(sr)
    return {
        "phone_mono": phone,
        "car_cabin": car,
        "earbuds_harman": earbuds,
        "quiet_fm": quiet_fm,
    }


def compute_translation_pillar(
    audio_stereo: np.ndarray,
    sr: int = SR_DEFAULT,
    genre: str = "universal",
    stems: dict[str, np.ndarray] | None = None,
) -> tuple[float, dict[str, Any]]:
    """Compute Pillar 4: Time-Domain Playback Translation (mono, phone 300-4k, car/sub 30-100, quiet FM, earbuds)."""
    corr = get_calibrated_genre_corridor(genre)
    x = ensure_stereo_f32(audio_stereo).astype(np.float64)
    l_ch, r_ch = x[:, 0], x[:, 1]
    mono = 0.5 * (l_ch + r_ch)

    # 1) True time-domain Stereo-to-Mono Integrity (25%)
    e_stereo = max(0.5 * float(np.mean(l_ch**2 + r_ch**2)), 1e-18)
    e_mono = max(float(np.mean(mono**2)), 1e-18)
    mono_drop_db = 10.0 * math.log10(e_mono / e_stereo)

    nfft = min(4096, max(1024, 1 << int(math.floor(math.log2(max(1024, len(x)))))))
    freqs, pl = sp_sig.welch(l_ch, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
    _, pr = sp_sig.welch(r_ch, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
    _, pm = sp_sig.welch(mono, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
    p_esum = np.maximum(0.5 * (pl + pr), 1e-24)
    pm_c = np.maximum(pm, 1e-24)
    edges = erb32_edges_hz(80.0, min(12000.0, 0.45 * sr), 32)
    comb_diffs: list[float] = []
    for i in range(32):
        bm = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if np.any(bm):
            e_m_b = float(np.sum(pm_c[bm]))
            e_s_b = float(np.sum(p_esum[bm]))
            comb_diffs.append(max(0.0, 10.0 * math.log10(max(e_s_b, 1e-24) / max(e_m_b, 1e-24))))
    comb_rmse_db = float(np.sqrt(np.mean(np.square(comb_diffs)))) if comb_diffs else 0.0
    # Detect stereo collapse on stereo genres smoothly across [-20, -36] dB side/mid
    side_ratio_db = 10.0 * math.log10(
        max(float(np.mean((0.5 * (l_ch - r_ch)) ** 2)), 1e-18) / e_mono
    )
    mono_collapse_pen = (
        0.0 if corr.allow_mono else min(42.0, max(0.0, (-20.0 - side_ratio_db) * 2.6))
    )
    s_mono = float(
        np.clip(
            98.0
            - min(4.5, 2.8 * max(0.0, comb_rmse_db - 0.4))
            - min(4.0, 3.0 * max(0.0, abs(mono_drop_db) - 1.0))
            - 12.0 * max(0.0, abs(mono_drop_db) - 2.2)
            - 14.0 * max(0.0, comb_rmse_db - 2.0)
            - mono_collapse_pen,
            0.0,
            98.5,
        )
    )

    # Time-domain playback filtering across all consumer profiles
    sos_map = _time_domain_playback_filters(sr)
    y_phone = sp_sig.sosfilt(sos_map["phone_mono"], mono)
    y_car = sp_sig.sosfilt(sos_map["car_cabin"], mono)
    y_ear = sp_sig.sosfilt(sos_map["earbuds_harman"], mono)
    y_fm = sp_sig.sosfilt(sos_map["quiet_fm"], mono)

    # 2) Profile A: Phone Speaker (300 Hz - 4 kHz, mono-summed) + Bass-Harmonic Survival (22%)
    phone_surv_db = 10.0 * math.log10(max(float(np.mean(y_phone**2)), 1e-18) / e_stereo)
    e_sub_m = float(np.sum(pm_c[(freqs >= 35.0) & (freqs <= 110.0)]))
    e_bharm_m = float(np.sum(pm_c[(freqs >= 180.0) & (freqs <= 600.0)]))
    e_tot_m = max(float(np.sum(pm_c)), 1e-24)
    sub_share_m = e_sub_m / e_tot_m
    bass_harm_mix_db = (
        10.0 * math.log10(max(e_bharm_m, 1e-24) / max(e_sub_m, 1e-24))
        if sub_share_m > 0.02
        else 0.0
    )
    bharm_floor_db = -12.5 if genre in ("hiphop_808", "edm_electronic") else -9.5
    bharm_mix_pen = (
        4.2 * max(0.0, bharm_floor_db - bass_harm_mix_db) * min(1.0, sub_share_m / 0.12)
        if sub_share_m > 0.02
        else 0.0
    )
    if stems is not None and "bass" in stems:
        bass_m = 0.5 * (
            ensure_stereo_f32(stems["bass"])[:, 0] + ensure_stereo_f32(stems["bass"])[:, 1]
        ).astype(np.float64)
        bass_ph = sp_sig.sosfilt(sos_map["phone_mono"], bass_m)
        bass_surv_db = 10.0 * math.log10(
            max(float(np.mean(bass_ph**2)), 1e-18) / max(float(np.mean(bass_m**2)), 1e-18)
        )
        bass_pen = 5.0 * max(0.0, -14.0 - bass_surv_db)
    else:
        bass_surv_db, bass_pen = bass_harm_mix_db, 0.0
    phone_core_pen = min(4.5, 1.4 * max(0.0, -6.2 - phone_surv_db))
    s_phone = float(
        np.clip(
            98.0
            - phone_core_pen
            - 6.0 * max(0.0, -10.5 - phone_surv_db)
            - bass_pen
            - bharm_mix_pen,
            15.0,
            98.5,
        )
    )

    # 3) Profile B: Car / Sub (30 - 100 Hz) Boom Control & Sub Phase Lock (18%)
    _, p_car = sp_sig.welch(y_car, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
    e_boom = max(float(np.sum(p_car[(freqs >= 50.0) & (freqs <= 120.0)])), 1e-24)
    e_sub_car = max(float(np.sum(p_car[(freqs >= 30.0) & (freqs <= 100.0)])), 1e-24)
    e_mid_car = max(float(np.sum(p_car[(freqs >= 250.0) & (freqs <= 2000.0)])), 1e-24)
    car_boom_db = 10.0 * math.log10(e_boom / e_mid_car)
    car_sub_30_100_db = 10.0 * math.log10(e_sub_car / e_mid_car)
    sos_sub30 = sp_sig.butter(2, [30.0, 100.0], btype="bandpass", fs=sr, output="sos")
    sub_l = sp_sig.sosfilt(sos_sub30, l_ch)
    sub_r = sp_sig.sosfilt(sos_sub30, r_ch)
    e_sub_lr = 0.5 * float(np.mean(sub_l**2 + sub_r**2))
    car_sub_share = e_sub_lr / e_stereo
    if car_sub_share > 0.015:
        car_sub_corr = float(
            np.dot(sub_l, sub_r)
            / math.sqrt(max(float(np.dot(sub_l, sub_l) * np.dot(sub_r, sub_r)), 1e-24))
        )
    else:
        car_sub_corr = 1.0
    car_boom_ex = max(0.0, max(car_boom_db, car_sub_30_100_db) - corr.car_boom_max_db)
    car_boom_core_pen = min(4.5, 0.9 * max(0.0, car_boom_db - (corr.car_boom_max_db - 6.0)))
    car_sub_phase_pen = 42.0 * max(0.0, 0.70 - car_sub_corr) * min(1.0, car_sub_share / 0.08)
    car_sub_core_pen = min(4.0, 10.0 * max(0.0, 0.92 - car_sub_corr)) * min(
        1.0, car_sub_share / 0.08
    )
    s_car = float(
        np.clip(
            98.0 - car_boom_core_pen - car_sub_core_pen - 9.0 * car_boom_ex - car_sub_phase_pen,
            15.0,
            98.5,
        )
    )

    # 4) Profile C: Quiet Fletcher-Munson (ISO-226 ~55-60 phon) Translation (18%)
    _, p_fm = sp_sig.welch(y_fm, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
    p_fm_tot = max(float(np.sum(p_fm)), 1e-24)
    e_fm_mid = max(float(np.sum(p_fm[(freqs >= 300.0) & (freqs <= 2500.0)])), 1e-24)
    e_fm_pres = max(float(np.sum(p_fm[(freqs >= 2500.0) & (freqs <= 6000.0)])), 1e-24)
    e_fm_body = max(float(np.sum(p_fm[(freqs >= 300.0) & (freqs <= 2000.0)])), 1e-24)
    e_fm_bharm = max(float(np.sum(p_fm[(freqs >= 150.0) & (freqs <= 500.0)])), 1e-24)
    e_fm_sub = max(float(np.sum(p_fm[(freqs >= 35.0) & (freqs <= 110.0)])), 1e-24)
    fm_mid_body_db = 10.0 * math.log10(e_fm_mid / p_fm_tot)
    fm_presence_db = 10.0 * math.log10(e_fm_pres / e_fm_body)
    fm_bass_harm_db = 10.0 * math.log10(e_fm_bharm / e_fm_sub) if sub_share_m > 0.02 else 4.0
    fm_scoop_pen = 7.5 * max(0.0, -5.5 - fm_mid_body_db)
    fm_harsh_pen = 6.0 * max(0.0, fm_presence_db - (corr.earbuds_3k6k_max_db + 1.5))
    fm_bharm_floor = -3.0 if genre in ("hiphop_808", "edm_electronic") else 0.0
    fm_bharm_pen = (
        3.8 * max(0.0, fm_bharm_floor - fm_bass_harm_db) * min(1.0, sub_share_m / 0.12)
        if sub_share_m > 0.02
        else 0.0
    )
    fm_core_pen = min(4.5, 1.5 * max(0.0, -3.0 - fm_mid_body_db))
    s_quiet_fm = float(
        np.clip(98.0 - fm_core_pen - fm_scoop_pen - fm_harsh_pen - fm_bharm_pen, 15.0, 98.5)
    )

    # 5) Earbuds Harshness / Listener Fatigue (17%)
    _, p_ear = sp_sig.welch(y_ear, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
    e_3k6k = max(float(np.sum(p_ear[(freqs >= 3000.0) & (freqs <= 6000.0)])), 1e-24)
    e_mid_ear = max(float(np.sum(p_ear[(freqs >= 250.0) & (freqs <= 2000.0)])), 1e-24)
    ear_3k6k_db = 10.0 * math.log10(e_3k6k / e_mid_ear)
    ear_mq = measure_mosqito_ecma(np.stack([y_ear, y_ear], axis=-1).astype(np.float32), sr)
    ear_sharp = ear_mq["sharpness_acum"]
    _, _, ear_harsh_prom = _local_resonance_spike_db(freqs, p_ear, sr)
    ear_harsh_lim = max(3.4, corr.harsh_prom_max_db - 0.2)
    s_ear = float(
        np.clip(
            98.0
            - min(4.5, 10.0 * max(0.0, ear_sharp - (corr.earbuds_sharp_max_acum - 0.45)))
            - 30.0 * max(0.0, ear_sharp - corr.earbuds_sharp_max_acum)
            - 9.0 * max(0.0, ear_3k6k_db - corr.earbuds_3k6k_max_db)
            - min(4.0, 2.5 * max(0.0, ear_harsh_prom - max(2.4, ear_harsh_lim - 1.8)))
            - 10.5 * max(0.0, ear_harsh_prom - ear_harsh_lim),
            5.0,
            98.5,
        )
    )

    p_trans = 0.25 * s_mono + 0.22 * s_phone + 0.18 * s_car + 0.18 * s_quiet_fm + 0.17 * s_ear
    return float(np.clip(p_trans, 0.0, 100.0)), {
        "mono_drop_db": round(mono_drop_db, 3),
        "comb_erb_rmse_db": round(comb_rmse_db, 3),
        "phone_surv_db": round(phone_surv_db, 3),
        "bass_phone_surv_db": round(bass_surv_db, 3),
        "bass_harm_mix_db": round(bass_harm_mix_db, 3),
        "car_boom_db": round(car_boom_db, 3),
        "car_sub_30_100_db": round(car_sub_30_100_db, 3),
        "car_sub_corr_30_100": round(car_sub_corr, 4),
        "fm_mid_body_db": round(fm_mid_body_db, 3),
        "fm_presence_db": round(fm_presence_db, 3),
        "fm_bass_harm_db": round(fm_bass_harm_db, 3),
        "earbuds_3k6k_db": round(ear_3k6k_db, 3),
        "earbuds_sharp_acum": round(ear_sharp, 3),
        "s_mono": round(s_mono, 2),
        "s_phone": round(s_phone, 2),
        "s_car": round(s_car, 2),
        "s_quiet_fm": round(s_quiet_fm, 2),
        "s_ear": round(s_ear, 2),
        "p_trans_phone_speaker": round(s_phone, 2),
        "p_trans_car_sub": round(s_car, 2),
        "p_trans_quiet_fm": round(s_quiet_fm, 2),
    }
