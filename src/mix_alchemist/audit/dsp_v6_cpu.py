#!/usr/bin/env python3
"""Pure-CPU (NumPy/SciPy/pyloudnorm) bit-exact DSP_v6 & windowing utilities.

Zero PyTorch / TorchAudio imports so `neural_daemon` ProcessPoolExecutor CPU workers
never load ~400-500 MiB/worker of PyTorch runtime just to extract 33-d DSP_v6 features.
"""

from __future__ import annotations

import numpy as np
import pyloudnorm as pyln
import scipy.signal as sig

SR = 44100
CHUNK_SEC = 10
TARGET_LUFS = -10.0

ENERGY_BANDS = [
    ("sub", 20, 60),
    ("bass", 60, 120),
    ("up_bass", 120, 250),
    ("low_mid", 250, 500),
    ("mid", 500, 1000),
    ("up_mid", 1000, 2500),
    ("pres", 2500, 5000),
    ("brill", 5000, 10000),
    ("air", 10000, 18000),
]

MS_BANDS_GT150 = [
    ("ms_lmid", 150, 400),
    ("ms_mid", 400, 1000),
    ("ms_umid", 1000, 2500),
    ("ms_pres", 2500, 6000),
    ("ms_high", 6000, 16000),
]

DSP_V2_FEATURE_NAMES = (
    [f"rel_{n}" for n, _, _ in ENERGY_BANDS]
    + [f"sm_{n}" for n, _, _ in MS_BANDS_GT150]
    + [
        "sub_lt120_corr",
        "hi_gt150_corr",
        "med_1s_crest_db",
        "p10_1s_crest_db",
        "trans_ratio_20ms_db",
        "fizz_gt8k_db",
        "sibil_5k10k_vs_pres_db",
        "harsh_2p5_5k_vs_mid_db",
        "hf_flatness_6k14k",
    ]
)

EXTRA_DSP_V4_NAMES = [
    "hf_flatness_mod_6k14k",
    "hf_trans_to_sustain_6k14k_db",
    "sub_oct_35_80_db",
    "sub_oct_35_80_stab_db",
]
DSP_V4_FEATURE_NAMES = DSP_V2_FEATURE_NAMES + EXTRA_DSP_V4_NAMES  # 27-d

EXTRA_DSP_V5_NAMES = [
    "cymbal_sizzle_6k10k_vs_mid_db",
    "hf_sustain_roughness_6k12k",
    "rel_120_300_bass_artic_db",
    "mid_side_center_carve_500_2k_db",
]
DSP_V5_FEATURE_NAMES = DSP_V4_FEATURE_NAMES + EXTRA_DSP_V5_NAMES  # 31-d

EXTRA_DSP_V6_NAMES = [
    "glare_3k10k_vs_body_db",
    "trans_crest_hack_index",
]
DSP_V6_FEATURE_NAMES = DSP_V5_FEATURE_NAMES + EXTRA_DSP_V6_NAMES  # 33-d

_IDX_UP_BASS = DSP_V5_FEATURE_NAMES.index("rel_up_bass")
_IDX_MID = DSP_V5_FEATURE_NAMES.index("rel_mid")
_IDX_PRES = DSP_V5_FEATURE_NAMES.index("rel_pres")
_IDX_BRILL = DSP_V5_FEATURE_NAMES.index("rel_brill")
_IDX_MED_CR = DSP_V5_FEATURE_NAMES.index("med_1s_crest_db")
_IDX_P10_CR = DSP_V5_FEATURE_NAMES.index("p10_1s_crest_db")
_IDX_TR20 = DSP_V5_FEATURE_NAMES.index("trans_ratio_20ms_db")

_SOS_LP120 = sig.butter(4, 120.0 / (SR / 2.0), btype="low", output="sos")
_SOS_HP150 = sig.butter(4, 150.0 / (SR / 2.0), btype="high", output="sos")
_SOS_BP6K14K = sig.butter(
    4, [6000.0 / (SR / 2.0), 14000.0 / (SR / 2.0)], btype="band", output="sos"
)
_SOS_BP35_80 = sig.butter(4, [35.0 / (SR / 2.0), 80.0 / (SR / 2.0)], btype="band", output="sos")
_SOS_BP6K12K = sig.butter(
    4, [6000.0 / (SR / 2.0), 12000.0 / (SR / 2.0)], btype="band", output="sos"
)
_METER = pyln.Meter(SR)


def lufs_norm(x: np.ndarray, target: float = TARGET_LUFS) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    cur = _METER.integrated_loudness(x)
    if not np.isfinite(cur) or cur < -60.0:
        return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    y = x * (10.0 ** ((target - cur) / 20.0))
    pk = np.max(np.abs(y))
    if pk > 0.98:
        y = y * (0.98 / pk)
    return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _split_into_windows(audio_input, sr: int = SR, win_sec: int = CHUNK_SEC) -> list:
    """Accept either a list of stereo clips OR a single (N, 2) array (e.g., 30s = 3x10s windows)."""
    if isinstance(audio_input, (list, tuple)):
        clips = []
        for seg in audio_input:
            arr = np.asarray(seg, dtype=np.float32)
            if sr != SR:
                arr = sig.resample_poly(arr, SR, sr, axis=0).astype(np.float32)
            clips.append(lufs_norm(arr, TARGET_LUFS))
        return clips

    arr = np.asarray(audio_input, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] > 2:
        arr = arr.T
    if sr != SR:
        arr = sig.resample_poly(arr, SR, sr, axis=0).astype(np.float32)

    win_n = win_sec * SR
    if len(arr) >= 2 * win_n:
        n_wins = len(arr) // win_n
        return [lufs_norm(arr[i * win_n : (i + 1) * win_n], TARGET_LUFS) for i in range(n_wins)]
    return [lufs_norm(arr, TARGET_LUFS)]


def extract_dsp_v2(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Extract 23 OOD-safe stereo/dynamic/harshness DSP stats (stereo width strictly >150 Hz)."""
    x = np.asarray(x, dtype=np.float64)
    if sr != SR:
        x = sig.resample_poly(x, SR, sr, axis=0)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    L, R = x[:, 0], x[:, 1]
    M = 0.5 * (L + R)
    S = 0.5 * (L - R)

    nperseg = min(8192, len(x))
    f, P_L = sig.welch(L, SR, nperseg=nperseg)
    _, P_R = sig.welch(R, SR, nperseg=nperseg)
    _, P_M = sig.welch(M, SR, nperseg=nperseg)
    _, P_S = sig.welch(S, SR, nperseg=nperseg)
    P_tot = 0.5 * (P_L + P_R)

    df = f[1] - f[0]
    tot_e = np.sum(P_tot[(f >= 20.0) & (f <= 20000.0)]) * df + 1e-18

    feats = []
    for _, f1, f2 in ENERGY_BANDS:
        idx = (f >= f1) & (f < f2)
        e = np.sum(P_tot[idx]) * df + 1e-18
        feats.append(10.0 * np.log10(e / tot_e))

    for _, f1, f2 in MS_BANDS_GT150:
        idx = (f >= f1) & (f < f2)
        em = np.sum(P_M[idx]) * df + 1e-18
        es = np.sum(P_S[idx]) * df + 1e-18
        feats.append(float(np.clip(10.0 * np.log10(es / em), -25.0, 10.0)))

    sub = sig.sosfiltfilt(_SOS_LP120, x, axis=0)
    sub_corr = np.sum(sub[:, 0] * sub[:, 1]) / (
        np.sqrt(np.sum(sub[:, 0] ** 2) * np.sum(sub[:, 1] ** 2)) + 1e-12
    )
    hi = sig.sosfiltfilt(_SOS_HP150, x, axis=0)
    hi_corr = np.sum(hi[:, 0] * hi[:, 1]) / (
        np.sqrt(np.sum(hi[:, 0] ** 2) * np.sum(hi[:, 1] ** 2)) + 1e-12
    )
    feats.append(float(np.clip(sub_corr, -1.0, 1.0)))
    feats.append(float(np.clip(hi_corr, -1.0, 1.0)))

    n_sec = max(1, len(x) // SR)
    sec_crests = []
    for i in range(n_sec):
        seg = x[i * SR : (i + 1) * SR]
        r = np.sqrt(np.mean(seg**2)) + 1e-12
        p = np.max(np.abs(seg)) + 1e-12
        sec_crests.append(20.0 * np.log10(p / r))
    feats.append(float(np.median(sec_crests)))
    feats.append(float(np.percentile(sec_crests, 10)))

    hop = int(0.02 * SR)
    n_fr = max(1, len(x) // hop)
    frames = x[: n_fr * hop].reshape(n_fr, hop, 2)
    frms = np.sqrt(np.mean(frames**2, axis=(1, 2))) + 1e-12
    trans_ratio_db = 20.0 * np.log10(np.percentile(frms, 95) / (np.percentile(frms, 50) + 1e-12))
    feats.append(float(np.clip(trans_ratio_db, 0.0, 18.0)))

    e_fizz = np.sum(P_tot[(f >= 8000.0) & (f <= 16000.0)]) * df + 1e-18
    e_body = np.sum(P_tot[(f >= 1000.0) & (f <= 5000.0)]) * df + 1e-18
    feats.append(10.0 * np.log10(e_fizz / e_body))

    e_sib = np.sum(P_tot[(f >= 5000.0) & (f < 10000.0)]) * df + 1e-18
    e_pres = np.sum(P_tot[(f >= 2500.0) & (f < 5000.0)]) * df + 1e-18
    feats.append(10.0 * np.log10(e_sib / e_pres))

    e_mid = np.sum(P_tot[(f >= 400.0) & (f < 1500.0)]) * df + 1e-18
    feats.append(10.0 * np.log10(e_pres / e_mid))

    idx_hf = (f >= 6000.0) & (f <= 14000.0)
    hf_flat = float(
        np.exp(np.mean(np.log(P_tot[idx_hf] + 1e-18))) / (np.mean(P_tot[idx_hf]) + 1e-18)
    )
    feats.append(float(np.clip(hf_flat, 0.0, 1.0)))

    return np.nan_to_num(np.asarray(feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def extract_extra_dsp_v4(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Compute the 4 Phase-4 artifact-aware DSP features (cymbal swish + sub-octave scale/stability)."""
    x = np.asarray(x, dtype=np.float64)
    if sr != SR:
        x = sig.resample_poly(x, SR, sr, axis=0)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    mono = 0.5 * (x[:, 0] + x[:, 1])
    nperseg = 2048
    noverlap = 1024
    f_stft, _, Zxx = sig.stft(mono, fs=SR, nperseg=nperseg, noverlap=noverlap)
    P_stft = np.abs(Zxx) ** 2 + 1e-18
    idx_hf = (f_stft >= 6000.0) & (f_stft <= 14000.0)
    P_hf = P_stft[idx_hf, :]
    gm = np.exp(np.mean(np.log(P_hf), axis=0))
    am = np.mean(P_hf, axis=0) + 1e-18
    frame_flat = gm / am
    hf_e_frame = np.sum(P_hf, axis=0)
    active = hf_e_frame >= np.percentile(hf_e_frame, 20)
    if np.sum(active) >= 4:
        flat_iqr = float(
            np.percentile(frame_flat[active], 75) - np.percentile(frame_flat[active], 25)
        )
    else:
        flat_iqr = float(np.std(frame_flat))
    flat_iqr = float(np.clip(flat_iqr, 0.0, 1.0))

    x_hf = sig.sosfiltfilt(_SOS_BP6K14K, x, axis=0)
    hop_hf = int(0.03 * SR)
    n_hf = max(1, len(x_hf) // hop_hf)
    fr_hf = x_hf[: n_hf * hop_hf].reshape(n_hf, hop_hf, 2)
    rms_hf = np.sqrt(np.mean(fr_hf**2, axis=(1, 2))) + 1e-12
    hf_ts_db = float(
        np.clip(
            20.0 * np.log10(np.percentile(rms_hf, 95) / (np.percentile(rms_hf, 50) + 1e-12)),
            0.0,
            24.0,
        )
    )

    x_sub = sig.sosfiltfilt(_SOS_BP35_80, x, axis=0)
    tot_ms = np.mean(x**2) + 1e-18
    sub_ms = np.mean(x_sub**2) + 1e-18
    sub_oct_db = float(np.clip(10.0 * np.log10(sub_ms / tot_ms), -35.0, 0.0))

    hop_sub = int(0.20 * SR)
    n_sub = max(1, len(x_sub) // hop_sub)
    fr_sub = x_sub[: n_sub * hop_sub].reshape(n_sub, hop_sub, 2)
    rms_sub = np.sqrt(np.mean(fr_sub**2, axis=(1, 2))) + 1e-12
    sub_stab_db = float(
        np.clip(
            20.0 * np.log10(np.percentile(rms_sub, 90) / (np.percentile(rms_sub, 10) + 1e-12)),
            0.0,
            24.0,
        )
    )

    return np.nan_to_num(
        np.asarray([flat_iqr, hf_ts_db, sub_oct_db, sub_stab_db], dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def extract_dsp_v4(x: np.ndarray, sr: int = SR) -> np.ndarray:
    return np.concatenate(
        [extract_dsp_v2(x, sr=sr), extract_extra_dsp_v4(x, sr=sr)], axis=0
    ).astype(np.float32)


def extract_extra_dsp_v5(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Fast vectorized extraction of the 4 Phase-5 sizzle/articulation/center-carve DSP stats."""
    x = np.asarray(x, dtype=np.float64)
    if sr != SR:
        x = sig.resample_poly(x, SR, sr, axis=0)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    M = 0.5 * (x[:, 0] + x[:, 1])
    S = 0.5 * (x[:, 0] - x[:, 1])
    nperseg = min(4096, len(x))
    f, P_M = sig.welch(M, SR, nperseg=nperseg)
    _, P_S = sig.welch(S, SR, nperseg=nperseg)
    P_tot = P_M + P_S
    df = f[1] - f[0]
    tot_e = np.sum(P_tot[(f >= 20.0) & (f <= 20000.0)]) * df + 1e-18

    e_siz = np.sum(P_tot[(f >= 6000.0) & (f <= 10000.0)]) * df + 1e-18
    e_mid = np.sum(P_tot[(f >= 500.0) & (f <= 2500.0)]) * df + 1e-18
    sizzle_db = float(np.clip(10.0 * np.log10(e_siz / e_mid), -35.0, 15.0))

    hf_m = sig.sosfilt(_SOS_BP6K12K, M)
    hop = int(0.02 * SR)
    n_fr = max(4, len(hf_m) // hop)
    fr = hf_m[: n_fr * hop].reshape(n_fr, hop)
    fr_db = 10.0 * np.log10(np.mean(fr**2, axis=1) + 1e-14)
    p20, p80 = np.percentile(fr_db, [20, 80])
    sust_mask = (fr_db[:-1] >= p20) & (fr_db[:-1] <= p80) & (fr_db[1:] >= p20) & (fr_db[1:] <= p80)
    diffs = np.abs(np.diff(fr_db))
    rough_db = (
        float(np.median(diffs[sust_mask])) if np.sum(sust_mask) >= 4 else float(np.median(diffs))
    )
    rough_db = float(np.clip(rough_db, 0.0, 15.0))

    e_ba = np.sum(P_tot[(f >= 120.0) & (f <= 300.0)]) * df + 1e-18
    bass_artic_db = float(np.clip(10.0 * np.log10(e_ba / tot_e), -30.0, 0.0))

    i_lo = (f >= 500.0) & (f < 2000.0)
    i_hi = (f >= 2000.0) & (f <= 6000.0)
    ms_lo = 10.0 * np.log10((np.sum(P_M[i_lo]) + 1e-18) / (np.sum(P_S[i_lo]) + 1e-18))
    ms_hi = 10.0 * np.log10((np.sum(P_M[i_hi]) + 1e-18) / (np.sum(P_S[i_hi]) + 1e-18))
    center_carve_db = float(np.clip(ms_lo - ms_hi, -18.0, 18.0))

    return np.nan_to_num(
        np.asarray([sizzle_db, rough_db, bass_artic_db, center_carve_db], dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def extract_dsp_v5(x: np.ndarray, sr: int = SR) -> np.ndarray:
    return np.concatenate(
        [extract_dsp_v4(x, sr=sr), extract_extra_dsp_v5(x, sr=sr)], axis=0
    ).astype(np.float32)


def append_v6_dsp_from_v5(dsp_v5: np.ndarray) -> np.ndarray:
    arr = np.asarray(dsp_v5, dtype=np.float32)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    glare = 0.5 * (arr[:, _IDX_PRES] + arr[:, _IDX_BRILL]) - 0.5 * (
        arr[:, _IDX_UP_BASS] + arr[:, _IDX_MID]
    )
    hack = (
        arr[:, _IDX_TR20]
        + 2.5 * np.maximum(0.0, 11.15 - arr[:, _IDX_MED_CR])
        + 1.5 * np.maximum(0.0, 10.65 - arr[:, _IDX_P10_CR])
    )
    extra = np.stack(
        [
            np.clip(glare, -25.0, 15.0),
            np.clip(hack, -10.0, 25.0),
        ],
        axis=1,
    ).astype(np.float32)
    out = np.concatenate([arr, extra], axis=1)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out[0] if single else out


def extract_dsp_v6(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Full 33-d Phase-6 fatigue-proof DSP vector."""
    return append_v6_dsp_from_v5(extract_dsp_v5(x, sr=sr))
