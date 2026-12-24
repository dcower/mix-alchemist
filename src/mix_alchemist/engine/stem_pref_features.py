"""Per-Stem Perceptual Features (8-d) for Stem-Aware Bradley-Terry RLHF.

Provides exact 1:1 NumPy (offline BT training) and differentiable PyTorch
(`DiffJudge` autograd) extraction of the 8 per-stem perceptual features:
  - `bass_mids_250_1200`, `bass_sub_vs_growl`
  - `gtr_throat_500_1k`, `gtr_fizz_3k_8k`
  - `drum_snap_2k_5k`, `drum_sub_40_120`
  - `vocal_presence_2k_5k`, `bass_vs_gtr_db`
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

PERCEPTUAL_FEATURE_NAMES: tuple[str, ...] = (
    "f_pq",
    "f_ref",
    "f_v2",
    "f_bt6",
    "f_lufs",
    "f_plr",
    "f_punch",
    "f_sub",
    "f_ms",
    "f_kp3",
    "f_dgtr",
    "f_int6",
    "f_tr4",
)

STEM_FEATURE_NAMES: tuple[str, ...] = (
    "bass_mids_250_1200",
    "bass_sub_vs_growl",
    "gtr_throat_500_1k",
    "gtr_fizz_3k_8k",
    "drum_snap_2k_5k",
    "drum_sub_40_120",
    "vocal_presence_2k_5k",
    "bass_vs_gtr_db",
)

COMBINED_FEATURE_NAMES: tuple[str, ...] = PERCEPTUAL_FEATURE_NAMES + STEM_FEATURE_NAMES

_STEM_FEAT_CALIB: dict[str, tuple[float, float]] = {
    "bass_mids_250_1200": (-10.0, 4.0),
    "bass_sub_vs_growl": (0.0, 5.0),
    "gtr_throat_500_1k": (-10.0, 4.0),
    "gtr_fizz_3k_8k": (-14.0, 4.0),
    "drum_snap_2k_5k": (-14.0, 4.0),
    "drum_sub_40_120": (-10.0, 4.0),
    "vocal_presence_2k_5k": (-12.0, 4.0),
    "bass_vs_gtr_db": (0.0, 4.0),
}

_STEM_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "bass": ("y_bass", "bass", "bass_bus"),
    "guitars": ("y_gtr", "guitars", "guitar", "gtr_bus", "y_guitars"),
    "drums": ("y_drums", "drums", "drums_bus"),
    "vocals": ("y_vocals", "vocals", "vocal", "vocals_bus"),
}


def _sigmoid_scalar(x: float) -> float:
    return float(1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, float(x))))))


def _lookup_stem(mapping: Mapping[str, Any] | None, role: str) -> Any | None:
    if not mapping:
        return None
    for k in _STEM_KEY_ALIASES[role]:
        if mapping.get(k) is not None:
            return mapping[k]
    return None


def _np_channels_first(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    if x.ndim == 1:
        return x[None, :]
    if x.ndim == 2:
        return x if x.shape[0] <= 2 and x.shape[1] > 2 else x.T
    if x.ndim in (3, 4):
        return x.reshape(-1, x.shape[-1])
    raise ValueError(f"Unsupported stem array shape: {x.shape}")


def _np_stem_psd(arr: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, float]:
    x = _np_channels_first(arr)
    rms_pwr = float(np.mean(x * x))
    n = x.shape[-1]
    n_fft = 4096 if n >= 4096 else max(256, 1 << (n - 1).bit_length())
    hop = n_fft // 2
    if n > n_fft:
        win = np.hanning(n_fft + 1)[:-1]
        n_frames = 1 + (n - n_fft) // hop
        acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
        for fi in range(n_frames):
            seg = x[:, fi * hop : fi * hop + n_fft] * win[None, :]
            spec = np.fft.rfft(seg, n=n_fft, axis=-1)
            acc += np.mean(spec.real * spec.real + spec.imag * spec.imag, axis=0)
        psd = acc / max(1, n_frames)
    else:
        spec = np.fft.rfft(x, n=n_fft, axis=-1)
        psd = np.mean(spec.real * spec.real + spec.imag * spec.imag, axis=0)
    return np.fft.rfftfreq(n_fft, d=1.0 / float(sr)), psd, rms_pwr


def _np_band_rel_db(freqs: np.ndarray, psd: np.ndarray, f_lo: float, f_hi: float) -> float:
    p_band = float(np.sum(psd[(freqs >= f_lo) & (freqs < f_hi)]))
    p_broad = float(np.sum(psd[(freqs >= 20.0) & (freqs <= 16000.0)]))
    return max(-45.0, min(0.0, 10.0 * math.log10((p_band + 1e-12) / (p_broad + 1e-12))))


def _np_band_ratio_db(
    freqs: np.ndarray, psd: np.ndarray, f1_lo: float, f1_hi: float, f2_lo: float, f2_hi: float
) -> float:
    p1 = float(np.sum(psd[(freqs >= f1_lo) & (freqs < f1_hi)]))
    p2 = float(np.sum(psd[(freqs >= f2_lo) & (freqs < f2_hi)]))
    return 10.0 * math.log10((p1 + 1e-12) / (p2 + 1e-12))


def extract_stem_features_np(
    stem_audio: Mapping[str, np.ndarray] | None = None,
    stem_metrics: Mapping[str, float] | None = None,
    *,
    sr: int = 44100,
) -> np.ndarray:
    """Extract the 8-d bounded `[0, 1]` per-stem perceptual feature vector (pure CPU/NumPy)."""
    vals = np.full(len(STEM_FEATURE_NAMES), 0.5, dtype=np.float64)
    rms_by_role: dict[str, float] = {}

    if stem_audio:
        b_arr = _lookup_stem(stem_audio, "bass")
        if b_arr is not None:
            fb, pb, rb = _np_stem_psd(b_arr, sr)
            if rb >= 1e-11:
                rms_by_role["bass"] = rb
                c0, s0 = _STEM_FEAT_CALIB["bass_mids_250_1200"]
                c1, s1 = _STEM_FEAT_CALIB["bass_sub_vs_growl"]
                vals[0] = _sigmoid_scalar((_np_band_rel_db(fb, pb, 250.0, 1200.0) - c0) / s0)
                vals[1] = _sigmoid_scalar(
                    (_np_band_ratio_db(fb, pb, 30.0, 100.0, 180.0, 1200.0) - c1) / s1
                )

        g_arr = _lookup_stem(stem_audio, "guitars")
        if g_arr is not None:
            fg, pg, rg = _np_stem_psd(g_arr, sr)
            if rg >= 1e-11:
                rms_by_role["guitars"] = rg
                c2, s2 = _STEM_FEAT_CALIB["gtr_throat_500_1k"]
                c3, s3 = _STEM_FEAT_CALIB["gtr_fizz_3k_8k"]
                vals[2] = _sigmoid_scalar((_np_band_rel_db(fg, pg, 500.0, 1000.0) - c2) / s2)
                vals[3] = _sigmoid_scalar((_np_band_rel_db(fg, pg, 3000.0, 8000.0) - c3) / s3)

        d_arr = _lookup_stem(stem_audio, "drums")
        if d_arr is not None:
            fd, pd, rd = _np_stem_psd(d_arr, sr)
            if rd >= 1e-11:
                c4, s4 = _STEM_FEAT_CALIB["drum_snap_2k_5k"]
                c5, s5 = _STEM_FEAT_CALIB["drum_sub_40_120"]
                vals[4] = _sigmoid_scalar((_np_band_rel_db(fd, pd, 2000.0, 5000.0) - c4) / s4)
                vals[5] = _sigmoid_scalar((_np_band_rel_db(fd, pd, 40.0, 120.0) - c5) / s5)

        v_arr = _lookup_stem(stem_audio, "vocals")
        if v_arr is not None:
            fv, pv, rv = _np_stem_psd(v_arr, sr)
            if rv >= 1e-11:
                c6, s6 = _STEM_FEAT_CALIB["vocal_presence_2k_5k"]
                vals[6] = _sigmoid_scalar((_np_band_rel_db(fv, pv, 2000.0, 5000.0) - c6) / s6)

        if "bass" in rms_by_role and "guitars" in rms_by_role:
            diff_db = 10.0 * math.log10(
                (rms_by_role["bass"] + 1e-12) / (rms_by_role["guitars"] + 1e-12)
            )
            c7, s7 = _STEM_FEAT_CALIB["bass_vs_gtr_db"]
            vals[7] = _sigmoid_scalar((diff_db - c7) / s7)

    if stem_metrics:
        for i, nm in enumerate(STEM_FEATURE_NAMES):
            if nm in stem_metrics and stem_metrics[nm] is not None:
                vals[i] = float(max(0.0, min(1.0, float(stem_metrics[nm]))))
            elif f"{nm}_db" in stem_metrics and stem_metrics[f"{nm}_db"] is not None:
                c, s = _STEM_FEAT_CALIB[nm]
                vals[i] = _sigmoid_scalar((float(stem_metrics[f"{nm}_db"]) - c) / s)
    return vals


def resolve_feature_names(n_cols: int, feature_names: Any = None) -> tuple[str, ...]:
    """Resolve default feature names for 13-d global, 8-d stem, or 21-d combined spaces."""
    if feature_names is not None:
        return tuple(feature_names)
    if n_cols == len(COMBINED_FEATURE_NAMES):
        return COMBINED_FEATURE_NAMES
    if n_cols == len(PERCEPTUAL_FEATURE_NAMES):
        return PERCEPTUAL_FEATURE_NAMES
    if n_cols == len(STEM_FEATURE_NAMES):
        return STEM_FEATURE_NAMES
    return tuple(f"f_{i}" for i in range(n_cols))


def maybe_append_stem_features(
    feat_13: np.ndarray,
    rec: Mapping[str, Any],
    *,
    stem_audio: Mapping[str, np.ndarray] | None = None,
    stem_metrics: Mapping[str, float] | None = None,
    sr: int = 44100,
    include_stems: bool | None = None,
) -> np.ndarray:
    """Return 21-d combined vector when stem inputs are available, else 13-d global vector."""
    merged_sm: dict[str, float] = {}
    if isinstance(rec.get("stem_metrics"), Mapping):
        merged_sm.update(rec["stem_metrics"])
    for nm in STEM_FEATURE_NAMES:
        if rec.get(nm) is not None:
            merged_sm[nm] = float(rec[nm])
        if rec.get(f"{nm}_db") is not None:
            merged_sm[f"{nm}_db"] = float(rec[f"{nm}_db"])
    if stem_metrics:
        merged_sm.update(stem_metrics)
    eff_sa = (
        stem_audio
        if stem_audio is not None
        else (rec.get("stem_audio") if isinstance(rec.get("stem_audio"), Mapping) else None)
    )
    want_stems = bool(include_stems) if include_stems is not None else bool(eff_sa or merged_sm)
    if not want_stems:
        return feat_13
    return np.concatenate([feat_13, extract_stem_features_np(eff_sa, merged_sm or None, sr=sr)])


def _coerce_4d_torch(x: Any) -> Any:
    if x.ndim == 4:
        return x
    if x.ndim == 3:
        return x.unsqueeze(0)
    if x.ndim == 2:
        return x.unsqueeze(0).unsqueeze(0)
    if x.ndim == 1:
        return x.view(1, 1, 1, -1)
    raise ValueError(f"Expected 1D..4D tensor, got shape {tuple(x.shape)}")


def _torch_stem_psd(x4: Any, sr: int) -> tuple[Any, Any, Any]:
    B, S, C, N = x4.shape
    n_fft = 4096 if N >= 4096 else max(256, 1 << (N - 1).bit_length())
    xf = x4.reshape(B * S * C, N)
    if n_fft < N:
        win = torch.hann_window(n_fft, periodic=True, dtype=xf.dtype, device=xf.device)
        Z = torch.stft(
            xf,
            n_fft=n_fft,
            hop_length=n_fft // 2,
            win_length=n_fft,
            window=win,
            center=False,
            return_complex=True,
        )
        P = (Z.real * Z.real + Z.imag * Z.imag).mean(dim=-1).reshape(B, S, C, -1).mean(dim=(1, 2))
    else:
        X = torch.fft.rfft(xf, n=n_fft, dim=-1)
        P = (X.real * X.real + X.imag * X.imag).reshape(B, S, C, -1).mean(dim=(1, 2))
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(sr), device=xf.device, dtype=xf.dtype)
    return freqs, P, (x4 * x4).mean(dim=(1, 2, 3))


def _torch_band_rel_db(freqs: Any, P: Any, f_lo: float, f_hi: float) -> Any:
    p_band = (P * ((freqs >= f_lo) & (freqs < f_hi)).to(P.dtype)).sum(dim=-1)
    p_broad = (P * ((freqs >= 20.0) & (freqs <= 16000.0)).to(P.dtype)).sum(dim=-1)
    p_out = torch.clamp(p_broad - p_band, min=0.0)
    p_denom = torch.where(p_out > (1e-4 * p_band + 1e-12), p_broad, p_broad.detach())
    return (
        10.0 * (torch.log10(p_band.clamp(min=1e-20)) - torch.log10(p_denom.clamp(min=1e-20)))
    ).clamp(-45.0, 0.0)


def _torch_band_ratio_db(
    freqs: Any, P: Any, f1_lo: float, f1_hi: float, f2_lo: float, f2_hi: float
) -> Any:
    p1 = (P * ((freqs >= f1_lo) & (freqs < f1_hi)).to(P.dtype)).sum(dim=-1)
    p2 = (P * ((freqs >= f2_lo) & (freqs < f2_hi)).to(P.dtype)).sum(dim=-1)
    return 10.0 * (torch.log10(p1.clamp(min=1e-20)) - torch.log10(p2.clamp(min=1e-20)))


def extract_diff_stem_features(
    stem_tensors: Mapping[str, Any] | None,
    *,
    sr: int = 44100,
) -> Any:
    """Differentiably extract the 8-d bounded `(0, 1)` stem features `[B, 8]` for `DiffJudge`."""
    ref = None
    if stem_tensors:
        for role in ("bass", "guitars", "drums", "vocals"):
            cand = _lookup_stem(stem_tensors, role)
            if cand is not None:
                ref = _coerce_4d_torch(cand)
                break
    if ref is None:
        return torch.full((1, len(STEM_FEATURE_NAMES)), 0.5, dtype=torch.float32)

    B, dev, dt = ref.shape[0], ref.device, ref.dtype
    half = torch.full((B,), 0.5, dtype=dt, device=dev)
    feats = [half for _ in range(len(STEM_FEATURE_NAMES))]
    rms_map: dict[str, Any] = {}

    b_t = _lookup_stem(stem_tensors, "bass")
    if b_t is not None and float(b_t.detach().pow(2).mean().item()) >= 1e-11:
        fb, pb, rb = _torch_stem_psd(_coerce_4d_torch(b_t), sr)
        rms_map["bass"] = rb
        c0, s0 = _STEM_FEAT_CALIB["bass_mids_250_1200"]
        c1, s1 = _STEM_FEAT_CALIB["bass_sub_vs_growl"]
        feats[0] = torch.sigmoid((_torch_band_rel_db(fb, pb, 250.0, 1200.0) - c0) / s0)
        feats[1] = torch.sigmoid(
            (_torch_band_ratio_db(fb, pb, 30.0, 100.0, 180.0, 1200.0) - c1) / s1
        )

    g_t = _lookup_stem(stem_tensors, "guitars")
    if g_t is not None and float(g_t.detach().pow(2).mean().item()) >= 1e-11:
        fg, pg, rg = _torch_stem_psd(_coerce_4d_torch(g_t), sr)
        rms_map["guitars"] = rg
        c2, s2 = _STEM_FEAT_CALIB["gtr_throat_500_1k"]
        c3, s3 = _STEM_FEAT_CALIB["gtr_fizz_3k_8k"]
        feats[2] = torch.sigmoid((_torch_band_rel_db(fg, pg, 500.0, 1000.0) - c2) / s2)
        feats[3] = torch.sigmoid((_torch_band_rel_db(fg, pg, 3000.0, 8000.0) - c3) / s3)

    d_t = _lookup_stem(stem_tensors, "drums")
    if d_t is not None and float(d_t.detach().pow(2).mean().item()) >= 1e-11:
        fd, pd, _rd = _torch_stem_psd(_coerce_4d_torch(d_t), sr)
        c4, s4 = _STEM_FEAT_CALIB["drum_snap_2k_5k"]
        c5, s5 = _STEM_FEAT_CALIB["drum_sub_40_120"]
        feats[4] = torch.sigmoid((_torch_band_rel_db(fd, pd, 2000.0, 5000.0) - c4) / s4)
        feats[5] = torch.sigmoid((_torch_band_rel_db(fd, pd, 40.0, 120.0) - c5) / s5)

    v_t = _lookup_stem(stem_tensors, "vocals")
    if v_t is not None and float(v_t.detach().pow(2).mean().item()) >= 1e-11:
        fv, pv, _rv = _torch_stem_psd(_coerce_4d_torch(v_t), sr)
        c6, s6 = _STEM_FEAT_CALIB["vocal_presence_2k_5k"]
        feats[6] = torch.sigmoid((_torch_band_rel_db(fv, pv, 2000.0, 5000.0) - c6) / s6)

    if "bass" in rms_map and "guitars" in rms_map:
        diff_db = 10.0 * (
            torch.log10(rms_map["bass"].clamp(min=1e-20))
            - torch.log10(rms_map["guitars"].clamp(min=1e-20))
        )
        c7, s7 = _STEM_FEAT_CALIB["bass_vs_gtr_db"]
        feats[7] = torch.sigmoid((diff_db - c7) / s7)

    return torch.stack(feats, dim=-1)


def compute_diff_stem_pref_loss(
    w_user: Any,
    stem_tensors: Mapping[str, Any] | None,
    *,
    sr: int = 44100,
    weight: float = 4.0,
) -> tuple[Any, dict[str, Any]]:
    """Differentiable Stem-Aware Bradley-Terry loss `-weight * (w_stem^T phi_stem)`.

    Accepts 8-d stem weights, 21-d combined global+stem weights (uses trailing 8),
    or a mapping keyed by `STEM_FEATURE_NAMES`.
    """
    phi_stem = extract_diff_stem_features(stem_tensors, sr=sr)
    dev, dt = phi_stem.device, phi_stem.dtype
    if isinstance(w_user, Mapping):
        w_stem = torch.tensor(
            [float(w_user.get(nm, 0.0)) for nm in STEM_FEATURE_NAMES], dtype=dt, device=dev
        )
    else:
        w_t = torch.as_tensor(w_user, dtype=dt, device=dev).reshape(-1)
        if w_t.numel() == len(STEM_FEATURE_NAMES):
            w_stem = w_t
        elif w_t.numel() == len(COMBINED_FEATURE_NAMES):
            w_stem = w_t[len(PERCEPTUAL_FEATURE_NAMES) :]
        else:
            raise ValueError(
                f"Expected 8-d stem or 21-d combined preference vector, got length {int(w_t.numel())}"
            )
    l_stem = -float(weight) * (phi_stem * w_stem.unsqueeze(0)).sum(dim=-1)
    return l_stem, {"phi_stem": phi_stem, "loss_stem_pref": l_stem.mean()}
