"""MixScore v3: Anti-Goodharted, Genre-Universal Mix & Master Evaluation System.

Architecture:
  MixScore_v3 = S_safety * S_integrity * (
      0.30 * P_percept   +  # Held-out MERT-v1-95M (+ optional CLAP-PAM / EnCodec-48k)
      0.25 * P_tonal_dyn +  # 32-band ERB corridor + authentic MOSQITO ECMA-418-2 + IACC(z)
      0.20 * P_clarity   +  # Universal HTDemucs-6s blind stem wSNR & kick-bass lock
      0.15 * P_translate +  # True time-domain 4-system translation + phone-mono survival
      0.10 * P_macro_arc    # Stratum-aware softmin song-arc (quiet passages NEVER 0.0)
  )

Strictly firewalled from optimizer critics (enforced via AST gate MG8_FIREWALL_PURITY).
"""

from __future__ import annotations

import hashlib
import logging
import math
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as sp_sig
import soundfile as sf
import torch

from mix_alchemist.engine.eval_firewall import (
    compute_goodhart_drift_alarm,
    probe_heldout_backends,
)
from mix_alchemist.engine.eval_firewall_backends import HeldOutPerceptualHub
from mix_alchemist.engine.mix_score_v3_dsp import (
    GENRE_CORRIDORS,
    SR_DEFAULT,
    compute_active_stem_balance_db,
    compute_erb32_profile,
    compute_tonal_dyn_pillar,
    compute_translation_pillar,
    ensure_stereo_f32,
    erb32_edges_hz,
    get_calibrated_genre_corridor,
    get_stem_balance_corridor,
    infer_genre_posterior,
    measure_lufs_bs1770,
)
from mix_alchemist.engine.mix_score_v3_integrity import (
    IntegrityV3Report,
    compute_integrity_v3,
    compute_macro_arc_pillar,
    score_quiet_passage_cleanliness,
    softmin_aggregate,
    stratify_song_windows,
)
from mix_alchemist.engine.mix_score_v3_manifold import load_commercial_manifold

_LOG = logging.getLogger(__name__)
MIX_SCORE_VERSION = "3.1"

PILLAR_WEIGHTS: dict[str, float] = {
    "p_percept": 0.30,
    "p_tonal_dyn": 0.25,
    "p_clarity": 0.20,
    "p_translate": 0.15,
    "p_macro_arc": 0.10,
}

_DEMUCS_LOCK = threading.Lock()
_DEMUCS_MODEL: Any = None
_DEMUCS_DEVICE: str = "cpu"
_DEMUCS_CACHE: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
_DEMUCS_CACHE_MAX = 64


@dataclass(frozen=True)
class MixScoreV3Config:
    """Configuration for a MixScore v3 evaluation run."""

    genre: str = "auto"
    sr: int = SR_DEFAULT
    use_neural: bool = True
    use_demucs: bool = True
    max_demucs_duration_s: float = 6.0
    max_windows: int = 6
    has_vocals: bool | None = None


@dataclass(frozen=True)
class PillarScores:
    """Five bounded [0, 100] perceptual, tonal, clarity, translation & arc pillars."""

    p_percept: float
    p_tonal_dyn: float
    p_clarity: float
    p_translate: float
    p_macro_arc: float

    def weighted_sum(self) -> float:
        return (
            PILLAR_WEIGHTS["p_percept"] * self.p_percept
            + PILLAR_WEIGHTS["p_tonal_dyn"] * self.p_tonal_dyn
            + PILLAR_WEIGHTS["p_clarity"] * self.p_clarity
            + PILLAR_WEIGHTS["p_translate"] * self.p_translate
            + PILLAR_WEIGHTS["p_macro_arc"] * self.p_macro_arc
        )

    def to_dict(self) -> dict[str, float]:
        return {k: round(float(v), 3) for k, v in asdict(self).items()}


@dataclass
class MixScoreV3Result:
    """Typed output contract for MixScore v3."""

    mix_score_v3: float
    raw_weighted_score: float
    s_safety: float
    s_integrity: float
    pillars: PillarScores
    integrity: IntegrityV3Report
    genre_used: str
    is_quiet_passage: bool
    strata_summary: dict[str, Any] = field(default_factory=dict)
    heldout_backends: dict[str, dict[str, Any]] = field(default_factory=dict)
    stem_balance_db: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mix_score_v3": round(float(self.mix_score_v3), 3),
            "raw_weighted_score": round(float(self.raw_weighted_score), 3),
            "s_safety": round(float(self.s_safety), 5),
            "s_integrity": round(float(self.s_integrity), 5),
            "pillars": self.pillars.to_dict(),
            "integrity": self.integrity.to_dict(),
            "genre_used": self.genre_used,
            "is_quiet_passage": bool(self.is_quiet_passage),
            "strata_summary": self.strata_summary,
            "heldout_backends": self.heldout_backends,
            "stem_balance_db": self.stem_balance_db,
            "diagnostics": self.diagnostics,
        }


def _get_htdemucs_6s() -> tuple[Any, str]:
    """Lazily load locally cached HTDemucs-6s singleton (serialized via lock)."""
    global _DEMUCS_MODEL, _DEMUCS_DEVICE
    with _DEMUCS_LOCK:
        if _DEMUCS_MODEL is not None:
            return _DEMUCS_MODEL, _DEMUCS_DEVICE
        from demucs.pretrained import get_model

        model = get_model("htdemucs_6s")
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        model = model.to(dev).eval()
        _DEMUCS_MODEL = model
        _DEMUCS_DEVICE = dev
        return model, dev


def separate_stems_htdemucs6s(
    audio_stereo: np.ndarray,
    sr: int = SR_DEFAULT,
    max_duration_s: float = 6.0,
) -> dict[str, np.ndarray]:
    """Separate stereo audio into 6 stems via HTDemucs-6s with blake2b LRU caching."""
    x = ensure_stereo_f32(audio_stereo)
    n_max = int(round(max_duration_s * sr))
    if len(x) > n_max:
        i0 = (len(x) - n_max) // 2
        x = x[i0 : i0 + n_max]

    if sr != 44100:
        g = math.gcd(44100, sr)
        x44 = np.stack(
            [
                sp_sig.resample_poly(x[:, 0].astype(np.float64), 44100 // g, sr // g),
                sp_sig.resample_poly(x[:, 1].astype(np.float64), 44100 // g, sr // g),
            ],
            axis=-1,
        ).astype(np.float32)
    else:
        x44 = x

    key = hashlib.blake2b(x44.tobytes(), digest_size=16).hexdigest()
    with _DEMUCS_LOCK:
        cached = _DEMUCS_CACHE.get(key)
        if cached is not None:
            _DEMUCS_CACHE.move_to_end(key)
            return {k: v.copy() for k, v in cached.items()}

    from demucs.apply import apply_model

    model, dev = _get_htdemucs_6s()
    with _DEMUCS_LOCK, torch.no_grad():
        wav_t = torch.from_numpy(x44.T[None, :, :]).to(dev)
        est = apply_model(model, wav_t, shifts=0, split=True, overlap=0.25, progress=False)[0]
        est_np = est.detach().cpu().numpy()  # (6, 2, N)

    sources = list(
        getattr(model, "sources", ("drums", "bass", "other", "vocals", "guitar", "piano"))
    )
    out = {
        name: np.ascontiguousarray(est_np[idx].T, dtype=np.float32)
        for idx, name in enumerate(sources)
    }
    with _DEMUCS_LOCK:
        _DEMUCS_CACHE[key] = {k: v.copy() for k, v in out.items()}
        if len(_DEMUCS_CACHE) > _DEMUCS_CACHE_MAX:
            _DEMUCS_CACHE.popitem(last=False)
    return out


def _schroeder_erb_wsnr_db(
    target_stereo: np.ndarray,
    masker_stereo: np.ndarray,
    sr: int = SR_DEFAULT,
    f_lo: float = 800.0,
    f_hi: float = 5000.0,
) -> float:
    """Compute 32-band ERB Schroeder simultaneous-masking wSNR (dB) on target-active frames."""
    xt = ensure_stereo_f32(target_stereo).astype(np.float64)
    xm = ensure_stereo_f32(masker_stereo).astype(np.float64)
    n = min(len(xt), len(xm))
    mt = 0.5 * (xt[:n, 0] + xt[:n, 1])
    mm = 0.5 * (xm[:n, 0] + xm[:n, 1])

    nperseg = min(2048, max(512, 1 << int(math.floor(math.log2(max(512, n // 4))))))
    freqs, _, zt = sp_sig.stft(mt, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    _, _, zm = sp_sig.stft(mm, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    pt = np.abs(zt) ** 2
    pm = np.abs(zm) ** 2

    # Active target frames (> p60 target energy)
    frame_e = np.sum(pt, axis=0)
    thr = float(np.percentile(frame_e, 60)) if frame_e.size else 0.0
    act = frame_e >= max(thr, 1e-14)
    if not np.any(act):
        return -15.0
    pt_a = np.mean(pt[:, act], axis=1)
    pm_a = np.mean(pm[:, act], axis=1)

    edges = erb32_edges_hz(100.0, min(14000.0, 0.45 * sr), 32)
    centers = np.sqrt(edges[:-1] * edges[1:])
    e_t = np.zeros(32, dtype=np.float64)
    e_m = np.zeros(32, dtype=np.float64)
    for i in range(32):
        mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if np.any(mask):
            e_t[i] = float(np.sum(pt_a[mask]))
            e_m[i] = float(np.sum(pm_a[mask]))

    # Schroeder spreading across ERB bands (asymmetric upward spread)
    idx = np.arange(32, dtype=np.float64)
    dz = idx[:, None] - idx[None, :]
    spread_db = np.where(dz >= 0.0, -12.0 * dz, 25.0 * dz)
    spread_w = 10.0 ** (spread_db / 10.0)
    spread_w = spread_w / np.maximum(np.sum(spread_w, axis=1, keepdims=True), 1e-12)
    e_m_spread = spread_w @ e_m

    band_sel = (centers >= f_lo) & (centers <= f_hi)
    if not np.any(band_sel):
        band_sel = np.ones(32, dtype=bool)
    # Energy-weighted wSNR across foreground clarity bands
    w_band = e_t[band_sel] + 1e-15
    snr_band = 10.0 * np.log10(
        np.maximum(e_t[band_sel], 1e-18) / np.maximum(e_m_spread[band_sel], 1e-18)
    )
    return float(np.sum(w_band * snr_band) / max(float(np.sum(w_band)), 1e-15))


def _kick_bass_lock_score(
    drums: np.ndarray, bass: np.ndarray, sr: int
) -> tuple[float, dict[str, float]]:
    """Measure drums (<150 Hz) vs bass (<200 Hz) separation, sub phase lock & low-mid mud."""
    xd = ensure_stereo_f32(drums).astype(np.float64)
    xb = ensure_stereo_f32(bass).astype(np.float64)
    n = min(len(xd), len(xb))
    md = 0.5 * (xd[:n, 0] + xd[:n, 1])
    mb = 0.5 * (xb[:n, 0] + xb[:n, 1])

    sos_sub = sp_sig.butter(2, [30.0, 120.0], btype="bandpass", fs=sr, output="sos")
    ds = sp_sig.sosfilt(sos_sub, md)
    bs = sp_sig.sosfilt(sos_sub, mb)
    e_d, e_b = float(np.mean(ds**2)), float(np.mean(bs**2))
    # If track lacks significant low-end drums or bass (e.g., solo acoustic), return healthy neutral
    if min(e_d, e_b) < 1e-7:
        return 92.0, {"kb_sub_phase_corr": 1.0, "kb_mud_ratio_db": -6.0}

    # Sub zero-lag phase correlation (penalize out-of-phase kick/bass cancellation < -0.15)
    phase_corr = float(
        np.dot(ds, bs) / (math.sqrt(max(float(np.dot(ds, ds)) * float(np.dot(bs, bs)), 1e-24)))
    )
    # Low-mid mud ratio (180..350 Hz vs 45..140 Hz in drums+bass)
    sum_db = md + mb
    sos_mud = sp_sig.butter(2, [180.0, 350.0], btype="bandpass", fs=sr, output="sos")
    e_mud = float(np.mean(sp_sig.sosfilt(sos_mud, sum_db) ** 2))
    e_low = max(float(np.mean((ds + bs) ** 2)), 1e-15)
    mud_db = 10.0 * math.log10(max(e_mud, 1e-18) / e_low)

    phase_pen = 45.0 * max(0.0, -0.15 - phase_corr)
    phase_core_pen = 10.0 * max(0.0, 0.70 - phase_corr)
    mud_core_pen = 2.4 * max(0.0, mud_db - (-3.0))
    mud_pen = 6.5 * max(0.0, mud_db - 2.5)
    return float(np.clip(98.0 - phase_core_pen - phase_pen - mud_core_pen - mud_pen, 25.0, 98.5)), {
        "kb_sub_phase_corr": round(phase_corr, 4),
        "kb_mud_ratio_db": round(mud_db, 3),
    }


def _detect_real_vocals(
    resolved_stems: dict[str, np.ndarray],
    rel_db: dict[str, float],
    mix_sum: np.ndarray,
    sr: int,
    has_vocals: bool | None = None,
) -> tuple[bool, float | None, dict[str, Any]]:
    """Distinguish genuine vocal stems from HTDemucs-6s phantom bleed on instrumentals.

    Uses explicit `has_vocals` override when provided; otherwise applies energy,
    spectral-formant (250-3600 Hz), active-frame VAD, L/R coherence, and wSNR vs
    instrumental dominance criteria so distorted guitar/synth bleed is never promoted
    to `lead_stem`.
    """
    if "vocals" not in resolved_stems:
        return False, None, {"vocal_detect_mode": "no_vocal_stem", "vocal_detected": False}
    if has_vocals is False:
        return (
            False,
            None,
            {
                "vocal_detect_mode": "explicit_instrumental",
                "vocal_detected": False,
                "vocal_rel_db": round(float(rel_db["vocals"]), 2),
            },
        )

    v_sig = ensure_stereo_f32(resolved_stems["vocals"])
    v64 = v_sig.astype(np.float64)
    v_rel = float(rel_db["vocals"])
    inst_keys = [k for k in ("guitar", "piano", "other") if k in rel_db]
    max_inst_rel = max((float(rel_db[k]) for k in inst_keys), default=-60.0)
    v_minus_inst = v_rel - max_inst_rel

    # Compute stereo L/R correlation, formant-band (250..3600 Hz) share, 50ms VAD, and wSNR
    l_ch, r_ch = v64[:, 0], v64[:, 1]
    mono_v = 0.5 * (l_ch + r_ch)
    lr_corr = float(
        np.dot(l_ch, r_ch) / math.sqrt(max(float(np.dot(l_ch, l_ch) * np.dot(r_ch, r_ch)), 1e-24))
    )
    nfft = min(4096, max(1024, 1 << int(math.floor(math.log2(max(1024, len(mono_v)))))))
    freqs, psd = sp_sig.welch(mono_v, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
    m_form = (freqs >= 250.0) & (freqs <= 3600.0)
    formant_share = float(np.sum(psd[m_form])) / max(float(np.sum(psd)), 1e-24)

    hop = max(1, int(round(0.05 * sr)))
    n_m = min(len(mono_v), len(mix_sum))
    nf = n_m // hop
    if nf >= 4:
        frm_v = np.mean(mono_v[: nf * hop].reshape(nf, hop) ** 2, axis=1)
        mix_mono = 0.5 * (mix_sum[: nf * hop, 0] + mix_sum[: nf * hop, 1])
        frm_m = np.mean(mix_mono.reshape(nf, hop) ** 2, axis=1)
        frm_rel_db = 10.0 * np.log10(np.maximum(frm_v, 1e-18) / np.maximum(frm_m, 1e-18))
        vad_active_frac = float(np.mean(frm_rel_db > -18.0))
    else:
        vad_active_frac = 1.0 if v_rel > -15.5 else 0.0

    masker_sig = (mix_sum[: len(v64)] - v64).astype(np.float32)
    v_wsnr_db = _schroeder_erb_wsnr_db(v_sig, masker_sig, sr=sr, f_lo=800.0, f_hi=5000.0)

    diag: dict[str, Any] = {
        "vocal_rel_db": round(v_rel, 2),
        "vocal_minus_inst_db": round(v_minus_inst, 2),
        "vocal_wsnr_db": round(v_wsnr_db, 2),
        "vocal_formant_share": round(formant_share, 3),
        "vocal_vad_frac": round(vad_active_frac, 3),
        "vocal_lr_corr": round(lr_corr, 3),
    }

    if has_vocals is True:
        detected = v_rel > -28.0
        diag["vocal_detect_mode"] = "explicit_vocal"
        diag["vocal_detected"] = detected
        return detected, (v_wsnr_db if detected else None), diag

    energy_ok = v_rel > -15.5
    wsnr_ok = v_wsnr_db > -10.0
    formant_ok = formant_share >= 0.42
    vad_ok = (vad_active_frac >= 0.30) or (v_rel > -10.0 and vad_active_frac >= 0.20)
    phantom_bleed = (
        (max_inst_rel > -12.0)
        and (v_minus_inst < -7.5)
        and (vad_active_frac < 0.45 or v_wsnr_db < -3.0 or lr_corr < 0.75)
    )
    detected = bool(energy_ok and wsnr_ok and formant_ok and vad_ok and not phantom_bleed)
    diag["vocal_detect_mode"] = "auto_vocal" if detected else "auto_instrumental"
    diag["vocal_detected"] = detected
    return detected, (v_wsnr_db if detected else None), diag


def compute_stem_clarity_pillar(
    audio_stereo: np.ndarray,
    sr: int = SR_DEFAULT,
    stems: dict[str, np.ndarray] | None = None,
    orig_stems: dict[str, np.ndarray] | None = None,
    use_demucs: bool = True,
    max_demucs_duration_s: float = 6.0,
    has_vocals: bool | None = None,
    genre: str = "universal",
) -> tuple[float, dict[str, Any], dict[str, np.ndarray] | None]:
    """Compute Pillar 3: Universal HTDemucs-6s blind vocal/lead wSNR, kick-bass lock & stem balance."""
    x = ensure_stereo_f32(audio_stereo)
    resolved_stems = stems
    source_tag = "provided_stems"
    if resolved_stems is None and use_demucs:
        av = probe_heldout_backends()["htdemucs_6s"]
        if av.available:
            resolved_stems = separate_stems_htdemucs6s(
                x, sr=sr, max_duration_s=max_demucs_duration_s
            )
            source_tag = "htdemucs_6s"
        else:
            source_tag = f"skipped:{av.status}"
    elif resolved_stems is None:
        source_tag = "disabled"

    sb_corridor = get_stem_balance_corridor(genre)
    if not resolved_stems:
        # Explicit DSP-only fallback ONLY when Demucs disabled/unavailable (never silent!)
        _erb_db, freqs, psd, _ = compute_erb32_profile(x, sr)
        e_mid = max(float(np.sum(psd[(freqs >= 800.0) & (freqs <= 4000.0)])), 1e-24)
        e_mud = max(float(np.sum(psd[(freqs >= 200.0) & (freqs <= 500.0)])), 1e-24)
        clarity_db = 10.0 * math.log10(e_mid / e_mud)
        s_fallback = float(np.clip(93.5 - 3.0 * max(0.0, -14.0 - clarity_db), 45.0, 95.5))
        return (
            s_fallback,
            {
                "clarity_source": source_tag,
                "mid_to_mud_db": round(clarity_db, 3),
                "stem_balance_db": {
                    "drums_minus_guitars_db": None,
                    "bass_minus_guitars_db": None,
                    "corridor": sb_corridor,
                },
            },
            None,
        )

    # Compute stem RMS energies relative to mix sum
    mix_sum = sum(ensure_stereo_f32(v).astype(np.float64) for v in resolved_stems.values())
    e_mix = max(float(np.mean(mix_sum**2)), 1e-18)
    rel_db = {
        k: 10.0
        * math.log10(
            max(float(np.mean(ensure_stereo_f32(v).astype(np.float64) ** 2)), 1e-18) / e_mix
        )
        for k, v in resolved_stems.items()
    }

    # 1) Vocal / Foreground Lead Intelligibility via ERB-32 Schroeder wSNR (55%)
    vocal_detected, precomp_v_wsnr, v_diag = _detect_real_vocals(
        resolved_stems, rel_db, mix_sum, sr=sr, has_vocals=has_vocals
    )
    if vocal_detected:
        lead_key = "vocals"
    else:
        melodic = [k for k in ("guitar", "piano", "other") if k in resolved_stems]
        if melodic:
            lead_key = max(melodic, key=lambda k: rel_db[k])
        else:
            non_vocal = [k for k in rel_db if k != "vocals"]
            lead_key = (
                max(non_vocal, key=lambda k: rel_db[k])
                if non_vocal
                else max(rel_db, key=lambda k: rel_db[k])
            )

    lead_sig = ensure_stereo_f32(resolved_stems[lead_key])
    masker_sig = (mix_sum - lead_sig.astype(np.float64)).astype(np.float32)
    wsnr_db = (
        precomp_v_wsnr
        if (lead_key == "vocals" and precomp_v_wsnr is not None)
        else _schroeder_erb_wsnr_db(lead_sig, masker_sig, sr=sr, f_lo=800.0, f_hi=5000.0)
    )
    # v3.1 de-saturated monotonic lead clarity across [-8, +18] dB wSNR:
    # preserves steep drop on burial (<9.5 dB) while providing smooth top-end resolution up to 98.0!
    if wsnr_db <= 9.5:
        s_lead = float(np.clip(92.5 - 5.2 * (9.5 - wsnr_db), 5.0, 92.5))
    else:
        s_lead = float(np.clip(92.5 + 5.5 * math.tanh((wsnr_db - 9.5) / 6.5), 92.5, 98.0))
    lead_rel = rel_db[lead_key]
    if lead_rel < -6.5:
        s_lead = float(np.clip(s_lead - 5.8 * (-6.5 - lead_rel), 0.0, 98.0))

    # 2) Kick-Bass Low-End Lock (25%)
    if "drums" in resolved_stems and "bass" in resolved_stems:
        s_kb, kb_diag = _kick_bass_lock_score(
            resolved_stems["drums"], resolved_stems["bass"], sr=sr
        )
    else:
        s_kb, kb_diag = 94.0, {"kb_sub_phase_corr": 1.0, "kb_mud_ratio_db": -6.0}

    # 3) Arrangement Balance Fidelity (20%)
    if orig_stems:
        o_mix = sum(ensure_stereo_f32(v).astype(np.float64) for v in orig_stems.values())
        o_em = max(float(np.mean(o_mix**2)), 1e-18)
        drifts = []
        for k in resolved_stems:
            if k in orig_stems:
                o_rel = 10.0 * math.log10(
                    max(
                        float(np.mean(ensure_stereo_f32(orig_stems[k]).astype(np.float64) ** 2)),
                        1e-18,
                    )
                    / o_em
                )
                drifts.append(max(0.0, abs(rel_db[k] - o_rel) - 2.5))
        s_bal = float(np.clip(97.5 - 9.0 * (float(np.mean(drifts)) if drifts else 0.0), 25.0, 98.0))
    else:
        lead_bal_pen = 6.5 * max(0.0, -7.5 - lead_rel) + 4.0 * max(0.0, lead_rel - (-0.8))
        lead_core_pen = 1.6 * max(0.0, -5.5 - lead_rel) + 1.4 * max(0.0, lead_rel - (-2.0))
        s_bal = float(np.clip(97.5 - lead_core_pen - lead_bal_pen, 15.0, 98.0))

    # 4) Drums-vs-Guitars & Bass-vs-Guitars active-window RMS balance (ZERO extra model calls!)
    sb_raw = compute_active_stem_balance_db(resolved_stems, sr=sr)
    dg_db = sb_raw["drums_minus_guitars_db"]
    bg_db = sb_raw["bass_minus_guitars_db"]
    stem_balance_payload: dict[str, Any] = {
        "drums_minus_guitars_db": dg_db,
        "bass_minus_guitars_db": bg_db,
        "corridor": sb_corridor,
    }
    s_gtr_vs_drums: float | None = None
    if dg_db is not None and sb_raw["guitar_active"]:
        corr = get_calibrated_genre_corridor(genre)
        dg_core_ex = max(0.0, float(dg_db) - corr.drums_minus_guitars_core_hi_db)
        dg_outer_ex = max(0.0, float(dg_db) - corr.drums_minus_guitars_hi_db)
        bg_outer_ex = (
            max(0.0, float(bg_db) - corr.bass_minus_guitars_hi_db) if bg_db is not None else 0.0
        )
        s_gtr_vs_drums = float(
            np.clip(98.0 - 4.0 * dg_core_ex - 9.5 * dg_outer_ex - 4.0 * bg_outer_ex, 15.0, 98.0)
        )
        p_clarity = 0.45 * s_lead + 0.20 * s_kb + 0.15 * s_bal + 0.20 * s_gtr_vs_drums
    else:
        p_clarity = 0.55 * s_lead + 0.25 * s_kb + 0.20 * s_bal

    return (
        float(np.clip(p_clarity, 0.0, 100.0)),
        {
            "clarity_source": source_tag,
            "lead_stem": lead_key,
            "lead_rel_db": round(lead_rel, 3),
            "lead_wsnr_db": round(wsnr_db, 3),
            "s_lead": round(s_lead, 2),
            "s_kick_bass": round(s_kb, 2),
            "s_balance": round(s_bal, 2),
            "s_gtr_vs_drums": round(s_gtr_vs_drums, 2) if s_gtr_vs_drums is not None else None,
            "drums_minus_guitars_db": dg_db,
            "bass_minus_guitars_db": bg_db,
            "stem_balance_db": stem_balance_payload,
            "stem_rel_db": {k: round(v, 2) for k, v in rel_db.items()},
            **v_diag,
            **kb_diag,
        },
        resolved_stems,
    )


def _level_matched_dsp_perceptual_anchor(
    tonal_diag: dict[str, Any],
    trans_diag: dict[str, Any],
    clarity_score: float,
    genre: str,
) -> float:
    """Loudness-invariant (-14 LUFS equiv) perceptual naturalness anchor (ZERO optimizer models!)."""
    corr = get_calibrated_genre_corridor(genre)
    # Penalize resonant harshness, spectral imbalance, comb phasing, dynamic crushing, mono collapse, un-mono'd sub & buried lead
    spike_pen = 12.0 * max(
        0.0, float(tonal_diag.get("harsh_prom_2k5_6k_db", 0.0)) - corr.harsh_prom_max_db
    )
    erb_pen = (
        min(4.0, 1.4 * float(tonal_diag.get("erb_core_mae_db", 0.0)))
        + 10.0 * max(0.0, float(tonal_diag.get("erb_corridor_mae_db", 0.0)) - 1.0)
        + 9.0 * float(tonal_diag.get("erb_corridor_peak_ex_db", 0.0))
    )
    phys_pen = min(
        10.0,
        min(4.0, 1.0 * float(tonal_diag.get("mud_to_pres_core_dev_db", 0.0)))
        + 1.6 * float(tonal_diag.get("mud_to_pres_outer_dev_db", 0.0))
        + min(4.0, 1.0 * float(tonal_diag.get("lm_decay_mtf_core_dev_db", 0.0)))
        + 1.6 * float(tonal_diag.get("lm_decay_mtf_outer_dev_db", 0.0)),
    )
    comb_pen = min(
        3.5, 1.8 * max(0.0, float(trans_diag.get("comb_erb_rmse_db", 0.0)) - 0.5)
    ) + 8.5 * max(0.0, float(trans_diag.get("comb_erb_rmse_db", 0.0)) - 2.0)
    sh_pen = min(
        4.5,
        8.0 * max(0.0, float(tonal_diag.get("sharpness_acum", 1.5)) - corr.sharpness_core_hi_acum),
    ) + 22.0 * max(0.0, float(tonal_diag.get("sharpness_acum", 1.5)) - corr.sharpness_max_acum)
    rg_pen = min(
        4.5,
        7.0
        * max(
            0.0, float(tonal_diag.get("roughness_ecma_asper", 0.3)) - corr.roughness_core_hi_asper
        ),
    ) + 24.0 * max(
        0.0, float(tonal_diag.get("roughness_ecma_asper", 0.3)) - corr.roughness_max_asper
    )
    plr_val = float(tonal_diag.get("plr_db", corr.plr_lo_db))
    plr_crush_pen = 9.0 * max(0.0, corr.plr_lo_db - plr_val) + 10.0 * max(
        0.0, plr_val - corr.plr_hi_db
    )
    crest_pen = 14.0 * max(
        0.0, corr.micro_crest_min_db - float(tonal_diag.get("micro_crest_db", 4.0))
    )
    pump_pen = 18.0 * max(
        0.0, float(tonal_diag.get("pumping_2hz_db", 0.0)) - (0.75 * corr.pumping_max_db)
    )
    mono_pen = (
        0.0
        if corr.allow_mono
        else (22.0 if float(tonal_diag.get("side_to_mid_db", -10.0)) < -34.0 else 0.0)
    )
    sub_c = float(tonal_diag.get("sub_corr_120hz", 1.0))
    sub_sh = float(tonal_diag.get("sub_energy_share", 0.0))
    sub_w = min(1.0, max(0.0, sub_sh - 0.08) / 0.18)
    sub_pen = 65.0 * max(0.0, corr.sub_mono_min_corr - sub_c) * sub_w
    lead_pen = 0.65 * max(0.0, 92.0 - clarity_score)
    return float(
        np.clip(
            98.0
            - spike_pen
            - erb_pen
            - phys_pen
            - comb_pen
            - sh_pen
            - rg_pen
            - plr_crush_pen
            - crest_pen
            - pump_pen
            - mono_pen
            - sub_pen
            - lead_pen,
            5.0,
            98.5,
        )
    )


def resolve_genre_with_manifold(
    audio_stereo: np.ndarray,
    sr: int = SR_DEFAULT,
    *,
    requested_genre: str = "auto",
    manifold_loader: Any = None,
) -> tuple[str, dict[str, Any]]:
    """Resolve genre smoothly, avoiding discontinuous drops to a 0-ref cluster near -12..-14 LUFS."""
    if requested_genre != "auto":
        return requested_genre, {"mode": "explicit", "requested": requested_genre}
    loader = manifold_loader if manifold_loader is not None else load_commercial_manifold
    posterior = infer_genre_posterior(audio_stereo, sr)
    raw_top = max(posterior, key=lambda k: posterior[k])
    ref_counts: dict[str, int] = {}
    for g in posterior:
        man = loader(g)
        ref_counts[g] = int(getattr(man, "n_active_tracks", 0)) if man is not None else 0
    chosen = raw_top
    fallback_used = False
    if ref_counts.get(raw_top, 0) == 0:
        populated = [(g, p) for g, p in posterior.items() if ref_counts.get(g, 0) > 0]
        if populated:
            best_pop_g, best_pop_p = max(populated, key=lambda kv: kv[1])
            if best_pop_p >= 0.15:
                chosen = best_pop_g
                fallback_used = True
    return chosen, {
        "mode": "soft_posterior_populated" if fallback_used else "soft_posterior",
        "raw_top": raw_top,
        "chosen": chosen,
        "fallback_to_populated": fallback_used,
        "posterior": {k: round(float(v), 4) for k, v in posterior.items()},
        "manifold_refs": ref_counts,
    }


def score_mix_v3(
    audio_stereo: np.ndarray,
    sr: int = SR_DEFAULT,
    *,
    genre: str = "auto",
    orig_stereo: np.ndarray | None = None,
    ref_audios: Sequence[np.ndarray] | None = None,
    stems: dict[str, np.ndarray] | None = None,
    orig_stems: dict[str, np.ndarray] | None = None,
    use_neural: bool = True,
    use_demucs: bool = True,
    has_vocals: bool | None = None,
    config: MixScoreV3Config | None = None,
) -> MixScoreV3Result:
    """Evaluate a stereo audio buffer with Anti-Goodharted, Genre-Universal MixScore v3."""
    cfg = config or MixScoreV3Config(
        genre=genre, sr=sr, use_neural=use_neural, use_demucs=use_demucs, has_vocals=has_vocals
    )
    eff_has_vocals = has_vocals if has_vocals is not None else cfg.has_vocals
    x = ensure_stereo_f32(audio_stereo)
    sr_use = int(cfg.sr if sr == SR_DEFAULT else sr)

    wins = stratify_song_windows(x, sr=sr_use, max_windows=cfg.max_windows)
    overall_lufs = measure_lufs_bs1770(x, sr_use)
    genre_used, genre_routing = resolve_genre_with_manifold(x, sr_use, requested_genre=cfg.genre)
    # Quiet-passage shortcut applies ONLY to genuine ambient/quiet passages (genre='auto'/'universal' or <-34 LUFS),
    # NEVER bypassing explicit genre corridors (e.g. unmastered -26 LUFS rock_metal OR naturally quiet acoustic_jazz)!
    explicit_genre = cfg.genre in (
        "rock_metal",
        "pop_vocal",
        "hiphop_808",
        "edm_electronic",
        "acoustic_jazz",
    )
    all_quiet = (
        not explicit_genre
        and (all(w["stratum"] == "quiet" for w in wins) or (overall_lufs < -23.5))
    ) or (overall_lufs < -34.0)
    integ = compute_integrity_v3(x, sr=sr_use, orig_stereo=orig_stereo, is_quiet=all_quiet)
    cached_manifold = load_commercial_manifold(genre_used) if ref_audios is None else None
    manifold_refs = cached_manifold.neural_refs_dict() if cached_manifold is not None else None

    hub = HeldOutPerceptualHub(enable_neural=cfg.use_neural)
    backend_report = hub.availability_report()

    # Quiet / ambient / expressive passage path: smooth [68, 82], NEVER returns 0.0 and NEVER outscores commercial masters!
    if all_quiet:
        q_clean = min(80.0, score_quiet_passage_cleanliness(x, sr=sr_use) * 0.85)
        mert_s, mert_diag = hub.score_perceptual(
            x, sr=sr_use, ref_audios=ref_audios, manifold_refs=manifold_refs
        )
        p_percept = (
            float(0.65 * q_clean + 0.35 * min(82.0, mert_s)) if mert_s is not None else q_clean
        )
        pillars = PillarScores(
            p_percept=round(p_percept, 3),
            p_tonal_dyn=round(q_clean, 3),
            p_clarity=round(max(72.0, q_clean), 3),
            p_translate=round(max(74.0, q_clean), 3),
            p_macro_arc=round(max(75.0, q_clean), 3),
        )
        raw_w = pillars.weighted_sum()
        final = float(np.clip(raw_w * integ.s_safety * integ.s_integrity, 0.0, 100.0))
        return MixScoreV3Result(
            mix_score_v3=round(final, 3),
            raw_weighted_score=round(raw_w, 3),
            s_safety=integ.s_safety,
            s_integrity=integ.s_integrity,
            pillars=pillars,
            integrity=integ,
            genre_used=genre_used,
            is_quiet_passage=True,
            strata_summary={
                "n_windows": len(wins),
                "n_quiet": len(wins),
                "overall_lufs": round(overall_lufs, 2),
            },
            heldout_backends=backend_report,
            stem_balance_db={
                "drums_minus_guitars_db": None,
                "bass_minus_guitars_db": None,
                "corridor": get_stem_balance_corridor(genre_used),
            },
            diagnostics={
                "perceptual": mert_diag,
                "quiet_cleanliness": round(q_clean, 2),
                "genre_routing": genre_routing,
            },
        )

    # Select representative active window (highest-energy non-quiet window) for expensive neural/Demucs ops
    active_wins = [w for w in wins if w["stratum"] != "quiet"] or wins
    rep_w = max(active_wins, key=lambda w: w["lufs"])
    rep_seg = x[rep_w["start"] : rep_w["end"]]

    # Optional reference ERB corridor from ref_audios (single-ref exact spike guard vs multi-ref genre box)
    ref_erb_corridor: tuple[np.ndarray, np.ndarray] | None = None
    ref_erb_core: tuple[np.ndarray, np.ndarray] | None = None
    ref_is_single = False
    if ref_audios and len(ref_audios) >= 1:
        ref_erbs = np.stack([compute_erb32_profile(ra, sr_use)[0] for ra in ref_audios], axis=0)
        if len(ref_audios) == 1:
            ref_erb_corridor = (ref_erbs[0] - 1.0, ref_erbs[0] + 1.0)
            ref_is_single = True
        else:
            spread = np.max(ref_erbs, axis=0) - np.min(ref_erbs, axis=0)
            margin = np.maximum(4.5 if len(ref_audios) == 2 else 2.5, 0.65 * spread)
            ref_erb_corridor = (
                np.min(ref_erbs, axis=0) - margin,
                np.max(ref_erbs, axis=0) + margin,
            )
    elif cached_manifold is not None:
        ref_erb_corridor = cached_manifold.erb32_corridor_tuple()
        ref_erb_core = cached_manifold.erb32_core_tuple()

    # Pillar 3: Universal Blind Stem Clarity (HTDemucs-6s or pre-separated stems)
    p_clarity, clarity_diag, resolved_stems = compute_stem_clarity_pillar(
        rep_seg if stems is None else x,
        sr=sr_use,
        stems=stems,
        orig_stems=orig_stems,
        use_demucs=cfg.use_demucs,
        max_demucs_duration_s=cfg.max_demucs_duration_s,
        has_vocals=eff_has_vocals,
        genre=genre_used,
    )

    # Pillar 2 & 4 across stratified windows (softmin aggregation over active windows!)
    has_active_wins = any(w["stratum"] != "quiet" for w in wins)
    win_tonal_scores: list[tuple[str, float]] = []
    rep_tonal_diag: dict[str, Any] = {}
    for w in wins:
        seg = x[w["start"] : w["end"]]
        if w["stratum"] == "quiet" and has_active_wins:
            win_tonal_scores.append(("quiet", score_quiet_passage_cleanliness(seg, sr=sr_use)))
        else:
            orig_w = (
                ensure_stereo_f32(orig_stereo)[w["start"] : w["end"]]
                if orig_stereo is not None
                else None
            )
            sc_t, td = compute_tonal_dyn_pillar(
                seg,
                sr=sr_use,
                genre=genre_used,
                orig_stereo=orig_w,
                ref_erb_corridor=ref_erb_corridor,
                ref_erb_core=ref_erb_core,
                ref_is_single=ref_is_single,
            )
            win_tonal_scores.append((w["stratum"] if has_active_wins else "loud", sc_t))
            if w is rep_w:
                rep_tonal_diag = td

    act_t = [s for st, s in win_tonal_scores if st != "quiet"]
    p_tonal_dyn = (
        float(0.72 * np.mean(act_t) + 0.28 * softmin_aggregate(act_t, tau=8.0)) if act_t else 85.0
    )

    p_translate, trans_diag = compute_translation_pillar(
        rep_seg, sr=sr_use, genre=genre_used, stems=resolved_stems
    )
    p_macro_arc, arc_diag = compute_macro_arc_pillar(
        x, sr=sr_use, genre=genre_used, orig_stereo=orig_stereo, window_scores=win_tonal_scores
    )

    # Pillar 1: Held-out Perceptual Realism (CLAP-48k PAM-Mix 40% + MERT-v1-95M 35% + EnCodec-48k Stereo 25%)
    mert_s, mert_diag = hub.score_perceptual(
        rep_seg, sr=sr_use, ref_audios=ref_audios, manifold_refs=manifold_refs
    )
    dsp_anchor = _level_matched_dsp_perceptual_anchor(
        rep_tonal_diag, trans_diag, p_clarity, genre_used
    )
    if mert_s is not None:
        # Blend held-out 3/3 neural ensemble (55%) with loudness-invariant DSP perceptual anchor (45%)
        p_percept = float(np.clip(0.55 * mert_s + 0.45 * dsp_anchor, 0.0, 100.0))
    else:
        p_percept = dsp_anchor

    pillars = PillarScores(
        p_percept=round(p_percept, 3),
        p_tonal_dyn=round(p_tonal_dyn, 3),
        p_clarity=round(p_clarity, 3),
        p_translate=round(p_translate, 3),
        p_macro_arc=round(p_macro_arc, 3),
    )
    raw_w = pillars.weighted_sum()
    # Unmastered decay: extreme under-level (<-18.5 LUFS) + gain-invariant unmastered PLR bloat (> plr_hi + 1.5 dB).
    # Preserves T2 gain-only turnup bound (<= +5 pts) & 0 effect on commercial masters while preventing raw -26 LUFS bounces from scoring ~80+!
    corr_eff = get_calibrated_genre_corridor(genre_used)
    rep_lu = float(rep_tonal_diag.get("lufs", overall_lufs))
    rep_plr = float(rep_tonal_diag.get("plr_db", corr_eff.plr_hi_db))
    unmastered_lu_ex = (
        max(0.0, (corr_eff.lufs_lo - 4.0) - rep_lu) if genre_used != "acoustic_jazz" else 0.0
    )
    unmastered_plr_ex = (
        max(0.0, rep_plr - (corr_eff.plr_hi_db + 1.5)) if genre_used != "acoustic_jazz" else 0.0
    )
    s_unmastered = (
        math.exp(-0.015 * unmastered_lu_ex - 0.028 * unmastered_plr_ex)
        if (unmastered_lu_ex > 0.0 or unmastered_plr_ex > 0.0)
        else 1.0
    )
    final = float(np.clip(raw_w * integ.s_safety * integ.s_integrity * s_unmastered, 0.0, 100.0))

    return MixScoreV3Result(
        mix_score_v3=round(final, 3),
        raw_weighted_score=round(raw_w, 3),
        s_safety=integ.s_safety,
        s_integrity=integ.s_integrity,
        pillars=pillars,
        integrity=integ,
        genre_used=genre_used,
        is_quiet_passage=False,
        strata_summary={
            "n_windows": len(wins),
            "n_active": len(act_t),
            "n_quiet": sum(1 for st, _ in win_tonal_scores if st == "quiet"),
            "overall_lufs": round(overall_lufs, 2),
        },
        heldout_backends=backend_report,
        stem_balance_db=clarity_diag.get(
            "stem_balance_db",
            {
                "drums_minus_guitars_db": None,
                "bass_minus_guitars_db": None,
                "corridor": get_stem_balance_corridor(genre_used),
            },
        ),
        diagnostics={
            "version": MIX_SCORE_VERSION,
            "genre_routing": genre_routing,
            "perceptual": {
                **mert_diag,
                "neural_raw_score": round(mert_s, 2) if mert_s is not None else None,
                "mert_raw_score": round(mert_s, 2) if mert_s is not None else None,
                "dsp_anchor": round(dsp_anchor, 2),
                "manifold_used": cached_manifold.genre if cached_manifold is not None else None,
            },
            "tonal_dyn": rep_tonal_diag,
            "clarity": clarity_diag,
            "translate": trans_diag,
            "macro_arc": arc_diag,
        },
    )


def score_audio_file_v3(
    wav_path: Path | str,
    *,
    genre: str = "auto",
    orig_path: Path | str | None = None,
    ref_paths: Sequence[Path | str] | None = None,
    max_read_s: float = 30.0,
    use_neural: bool = True,
    use_demucs: bool = True,
    has_vocals: bool | None = None,
) -> MixScoreV3Result:
    """Convenience file-level entrypoint for MixScore v3 (windowed float32 reads)."""
    p = Path(wav_path)
    info = sf.info(str(p))
    sr = int(info.samplerate)
    n_frames = min(int(info.frames), int(round(max_read_s * sr)))
    start = max(0, (int(info.frames) - n_frames) // 2)
    x, _ = sf.read(str(p), start=start, frames=n_frames, dtype="float32", always_2d=True)

    orig_x: np.ndarray | None = None
    if orig_path is not None:
        op = Path(orig_path)
        o_info = sf.info(str(op))
        o_frames = min(int(o_info.frames), n_frames)
        orig_x, _ = sf.read(
            str(op),
            start=min(start, max(0, int(o_info.frames) - o_frames)),
            frames=o_frames,
            dtype="float32",
            always_2d=True,
        )

    ref_xs: list[np.ndarray] | None = None
    if ref_paths:
        ref_xs = []
        for rp in ref_paths:
            ri = sf.info(str(rp))
            rn = min(int(ri.frames), int(round(8.0 * ri.samplerate)))
            rs = max(0, (int(ri.frames) - rn) // 2)
            rx, _ = sf.read(str(rp), start=rs, frames=rn, dtype="float32", always_2d=True)
            ref_xs.append(ensure_stereo_f32(rx))

    return score_mix_v3(
        x,
        sr=sr,
        genre=genre,
        orig_stereo=orig_x,
        ref_audios=ref_xs,
        use_neural=use_neural,
        use_demucs=use_demucs,
        has_vocals=has_vocals,
    )


__all__ = [
    "GENRE_CORRIDORS",
    "PILLAR_WEIGHTS",
    "IntegrityV3Report",
    "MixScoreV3Config",
    "MixScoreV3Result",
    "PillarScores",
    "compute_goodhart_drift_alarm",
    "score_audio_file_v3",
    "score_mix_v3",
    "separate_stems_htdemucs6s",
]
