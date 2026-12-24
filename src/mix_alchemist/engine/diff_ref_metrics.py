"""Differentiable Multi-Reference Spectral, Era, PsychoDSP & Layer-1 Barrier Metrics.

Song- and genre-agnostic module driven strictly by arbitrary `K >= 1` `--ref` WAVs:
`compile_diff_ref_bundle`, `DiffSpectralL1Module`, `compute_diff_era`, and `eval_era_psycho_floors`.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from mix_alchemist.audit import rating_v2 as rv2
from mix_alchemist.audit.scorer import SPECTRAL_BANDS, _get_ref_metrics_cached, load_audio
from mix_alchemist.engine.diff_ar_ops import get_kaiser_os_filter, resolve_device
from mix_alchemist.engine.diff_stem_loss import (
    compute_corridor_box_torch,
    corridor_huber_loss,
)

_LOG = logging.getLogger(__name__)


def _resolve_cache_root() -> Path:
    env = os.environ.get("ALCHEMIST_CACHE_DIR")
    if env:
        return Path(env).expanduser()
    pkg_cache = Path(__file__).resolve().parents[1] / ".rpp_cache"
    return pkg_cache if pkg_cache.exists() else Path.home() / ".cache" / "mix_alchemist"


SR_DEFAULT, V2_CACHE_DIR = 44100, _resolve_cache_root() / "rating_v2"


def build_k_weighting_sq(freqs_hz: np.ndarray, sr: float) -> np.ndarray:
    """Exact ITU-R BS.1770-4 K-weighting power transfer |H_K(f)|^2."""
    z1 = np.exp(-1j * (2.0 * np.pi * freqs_hz / float(sr)))
    z2 = z1 * z1
    K1, Vh = math.tan(math.pi * 1681.974450955533 / sr), 10.0 ** (3.999843853973347 / 20.0)
    Vb, Q1 = Vh**0.4996667741545416, 0.7071752369554196
    a0_1 = 1.0 + K1 / Q1 + K1 * K1
    H1 = (
        (Vh + Vb * K1 / Q1 + K1 * K1)
        + 2.0 * (K1 * K1 - Vh) * z1
        + (Vh - Vb * K1 / Q1 + K1 * K1) * z2
    ) / (a0_1 + 2.0 * (K1 * K1 - 1.0) * z1 + (1.0 - K1 / Q1 + K1 * K1) * z2)
    K2, Q2 = math.tan(math.pi * 38.13547087602444 / sr), 0.5003270373238773
    a0_2 = 1.0 + K2 / Q2 + K2 * K2
    H = (
        H1
        * (a0_2 * (1.0 - 2.0 * z1 + z2))
        / (a0_2 + 2.0 * (K2 * K2 - 1.0) * z1 + (1.0 - K2 / Q2 + K2 * K2) * z2)
    )
    return (H.real**2 + H.imag**2).astype(np.float32)


def diff_sub_ceiling_surrogate(x4: torch.Tensor) -> torch.Tensor:
    """Differentiable near-95% sample-peak ceiling crowding rate."""
    xa = x4.abs()
    pk = xa.amax(dim=(-2, -1), keepdim=True).clamp(min=0.05)
    return torch.sigmoid(45.0 * (xa / pk - 0.945)).mean(dim=(-2, -1))


def steady_kick_window_mask(
    kick_peaks: Sequence[Any] | None,
    n_wins: int,
    n_samples: int,
    sr: int = SR_DEFAULT,
    *,
    min_peaks: int = 4,
    min_density_hz: float = 0.65,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Float mask `[n_wins]` true iff window has verified steady-groove kick (`n_peaks>=4`, `density>=0.65 Hz`)."""
    mask, step, dur_s = (
        torch.zeros((n_wins,), dtype=dtype, device=device),
        max(1, int(0.005 * sr)),
        max(float(n_samples) / max(float(sr), 1.0), 0.5),
    )
    n_blk = int(n_samples) // step
    if not kick_peaks or n_blk < 24:
        return mask
    for s in range(min(n_wins, len(kick_peaks))):
        if (raw_p := kick_peaks[s]) is None:
            continue
        pks = (
            raw_p.detach().cpu().to(torch.long)
            if isinstance(raw_p, torch.Tensor)
            else torch.as_tensor(raw_p, dtype=torch.long)
        )
        n_ok = int(((pks >= 6) & (pks + 16 < n_blk)).sum().item())
        if n_ok >= int(min_peaks) and (float(n_ok) / dur_s) >= float(min_density_hz):
            mask[s] = 1.0
    return mask


def diff_kick_pump_dual_db(
    mix_4d: torch.Tensor, kick_peaks: Sequence[Any], sr: int = SR_DEFAULT
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized differentiable PyTorch dual (`5 ms`, `25 ms`) steady-groove kick-dip KP3 proxy `([B, S], [B, S])`."""
    B, S, _C, N = mix_4d.shape
    step = max(1, int(0.005 * sr))
    n_blk = N // step
    dur_s = max(float(N) / max(float(sr), 1.0), 0.5)
    z0 = torch.zeros((B, S), dtype=mix_4d.dtype, device=mix_4d.device)
    if n_blk < 24 or not kick_peaks:
        return z0, z0.clone()
    mono = 0.5 * (mix_4d[:, :, 0, : n_blk * step] + mix_4d[:, :, 1, : n_blk * step])
    t_sq = (
        F.avg_pool1d((mono * mono).reshape(B * S, 1, n_blk * step), step, stride=step)
        .squeeze(1)
        .reshape(B, S, n_blk)
    )
    env5, env25 = (
        torch.sqrt(t_sq + 1e-12),
        torch.sqrt(
            F.avg_pool1d(
                F.pad(t_sq.reshape(B * S, 1, n_blk), (2, 2), mode="replicate"), 5, stride=1
            )
            .squeeze(1)
            .reshape(B, S, n_blk)
            + 1e-12
        ),
    )
    pre_off, post_off, c5, c25 = (
        torch.arange(-6, -1, dtype=torch.long, device=mix_4d.device),
        torch.arange(2, 14, dtype=torch.long, device=mix_4d.device),
        [],
        [],
    )
    for s in range(S):
        raw_p = kick_peaks[s] if s < len(kick_peaks) else None
        pks = (
            raw_p.to(device=mix_4d.device, dtype=torch.long)
            if isinstance(raw_p, torch.Tensor)
            else torch.as_tensor(
                raw_p if raw_p is not None else [], dtype=torch.long, device=mix_4d.device
            )
        )
        pks = pks[(pks >= 6) & (pks + 16 < n_blk)]
        if pks.numel() < 4 or (float(pks.numel()) / dur_s) < 0.65:
            zb = torch.zeros((B,), dtype=mix_4d.dtype, device=mix_4d.device)
            c5.append(zb)
            c25.append(zb)
            continue
        pre_i, post_i = (
            pks.unsqueeze(1) + pre_off.unsqueeze(0),
            pks.unsqueeze(1) + post_off.unsqueeze(0),
        )
        for env, cols in ((env5[:, s, :], c5), (env25[:, s, :], c25)):
            pre_db = 20.0 * torch.log10(env[:, pre_i].mean(dim=-1).clamp(min=1e-5))
            post_db = 20.0 * torch.log10(env[:, post_i].clamp(min=1e-5))
            pmin_ex, pmin_sm = (
                post_db.amin(dim=-1),
                -(1.0 / 4.0) * torch.logsumexp(-4.0 * post_db, dim=-1),
            )
            cols.append(F.relu(pre_db - (pmin_sm + (pmin_ex - pmin_sm).detach())).mean(dim=-1))
    return torch.stack(c5, dim=1), torch.stack(c25, dim=1)


def _make_stft_weights(
    sr: int, n_fft: int, dev: torch.device
) -> tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
    win = torch.hann_window(n_fft, periodic=True, dtype=torch.float32, device=dev)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr).astype(np.float32)
    w_p = np.full(
        len(freqs), 2.0 / (n_fft * float(torch.sum(win.cpu() ** 2).item())), dtype=np.float32
    )
    w_p[0] *= 0.5
    w_p[-1] *= 0.5
    return win, freqs, w_p, (w_p * build_k_weighting_sq(freqs, sr)).astype(np.float32)


def _lufs_from_kt(k_t: torch.Tensor) -> torch.Tensor:
    gw = torch.sigmoid(
        2.0
        * (
            10.0 * torch.log10(k_t.clamp(min=1e-12))
            - 10.0 * torch.log10((k_t.mean(-1, keepdim=True) * 0.1).clamp(min=1e-7))
        )
    )
    return -0.691 + 10.0 * torch.log10(((k_t * gw).sum(-1) / (gw.sum(-1) + 1e-6)).clamp(min=1e-12))


def diff_kick_pump_hp160_db(
    mix_4d: torch.Tensor, kick_peaks: Sequence[Any], sr: int = SR_DEFAULT, cutoff_hz: float = 160.0
) -> torch.Tensor:
    """Vectorized differentiable 160 Hz 4th-order Butterworth HPF kick-dip proxy `[B, S]`."""
    n = int(mix_4d.shape[-1])
    freqs = torch.fft.rfftfreq(n, d=1.0 / float(sr), device=mix_4d.device, dtype=mix_4d.dtype)
    h_hp = torch.where(
        freqs > 0.0,
        torch.rsqrt(1.0 + (float(cutoff_hz) / freqs.clamp(min=1e-3)).pow(8.0)),
        torch.zeros_like(freqs),
    )
    return diff_kick_pump_dual_db(
        torch.fft.irfft(torch.fft.rfft(mix_4d, dim=-1) * h_hp.view(1, 1, 1, -1), n=n, dim=-1),
        kick_peaks,
        sr=sr,
    )[0]


def _bark_from_hz(f: np.ndarray) -> np.ndarray:
    return 13.0 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500.0) ** 2)


def _build_sharpness_weights(freqs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """24-Bark filterbank + Zwicker DIN 45692 g(z) sharpness weighting."""
    z_all = _bark_from_hz(freqs)
    b_mat = np.zeros((24, len(freqs)), dtype=np.float32)
    z_c = np.arange(0.5, 24.5, 1.0, dtype=np.float32)
    for b in range(24):
        m = (z_all >= b) & (z_all < b + 1.0) & (freqs >= 20.0) & (freqs <= 18000.0)
        if np.any(m):
            b_mat[b, m] = 1.0
    return (
        b_mat,
        z_c,
        np.where(z_c <= 15.8, 1.0, 0.15 * np.exp(0.42 * (z_c - 15.8)) + 0.85).astype(np.float32),
    )


def _build_whistle_flank_matrices(freqs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact 1/12-octave band mask (1..14.5 kHz) and linear-fit flanking baseline operator."""
    edges = 1000.0 * (2.0 ** (np.arange(0, 50) / 12.0))
    edges = edges[edges <= 14500.0]
    masks = [
        m.astype(np.float32) / float(m.sum())
        for i in range(len(edges) - 1)
        if np.any(m := (freqs >= edges[i]) & (freqs < edges[i + 1]))
    ]
    m_w = np.stack(masks, axis=0)
    nw = m_w.shape[0]
    w_base, valid = np.zeros((nw, nw), dtype=np.float32), np.zeros(nw, dtype=np.float32)
    for i in range(nw):
        idx = np.array(
            [j for j in range(max(0, i - 6), min(nw, i + 7)) if abs(j - i) >= 3], dtype=np.float64
        )
        if len(idx) < 4:
            continue
        valid[i] = 1.0
        w = np.array([float(i), 1.0]) @ np.linalg.pinv(np.stack([idx, np.ones_like(idx)], axis=1))
        for k_pos, j in enumerate(idx.astype(int)):
            w_base[i, j] = float(w[k_pos])
    return m_w, (np.eye(nw, dtype=np.float32) - w_base) * valid[:, None]


def _raw_bark_sharpness_np(seg: np.ndarray, sr: int, n_fft: int = 8192, hop: int = 2048) -> float:
    """Uncalibrated Zwicker-Bark sharpness proxy matching `DiffSpectralL1Module` 1:1."""
    xm = seg if seg.ndim == 1 else 0.5 * (seg[:, 0] + seg[:, 1])
    if len(xm) < n_fft:
        xm = np.pad(xm, (0, n_fft - len(xm)))
    win, n_fr, psd = (
        np.hanning(n_fft).astype(np.float32),
        max(1, 1 + (len(xm) - n_fft) // hop),
        np.zeros(n_fft // 2 + 1, dtype=np.float64),
    )
    for k in range(n_fr):
        sp = np.fft.rfft(xm[k * hop : k * hop + n_fft] * win)
        psd += sp.real * sp.real + sp.imag * sp.imag
    b_mat, z_c, gz = _build_sharpness_weights(
        np.fft.rfftfreq(n_fft, d=1.0 / float(sr)).astype(np.float32)
    )
    bark_e = np.maximum(b_mat @ (psd / float(n_fr)).astype(np.float32), 1e-12)
    bark_n = np.power(bark_e / max(float(bark_e.sum()), 1e-12), 0.23)
    return float(np.sum(bark_n * (0.11 * gz * z_c)) / max(float(bark_n.sum()), 1e-6))


def _load_peak_window(path: Path, sr: int, win_s: float = 20.0) -> np.ndarray:
    """Load highest-RMS representative stereo window (<= `win_s`) from any audio file."""
    n_win = int(round(win_s * sr))
    try:
        with sf.SoundFile(str(path)) as f:
            if f.samplerate == sr:
                if len(f) <= n_win:
                    x = f.read(dtype="float32", always_2d=True)
                else:
                    best_x, best_e = None, -1.0
                    for frac in (0.18, 0.34, 0.50, 0.66, 0.82):
                        f.seek(max(0, min(len(f) - n_win, int(round(frac * (len(f) - n_win))))))
                        cand = f.read(n_win, dtype="float32", always_2d=True)
                        if (e := float(np.mean(cand**2))) > best_e:
                            best_e, best_x = e, cand
                    x = best_x
                return (np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x)[:, :2]
    except (OSError, RuntimeError, sf.LibsndfileError) as exc:
        _LOG.debug(
            "Fast peak-window SoundFile read failed for %s (%s); falling back to load_audio",
            path,
            exc,
        )
    x_ref, _ = load_audio(path, target_sr=sr)
    if x_ref.ndim == 1:
        x_ref = np.stack([x_ref, x_ref], axis=-1)
    if len(x_ref) <= n_win:
        return x_ref[:, :2].astype(np.float32, copy=False)
    best_i = max(
        range(0, len(x_ref) - n_win + 1, max(1, 5 * sr)),
        key=lambda i0: float(np.mean(x_ref[i0 : i0 + n_win] ** 2)),
    )
    return x_ref[best_i : best_i + n_win, :2].astype(np.float32, copy=False)


def _measure_mosqito_sharpness(seg: np.ndarray, sr: int, fallback_raw: float) -> float:
    """Measure ISO 532-1 DIN sharpness (acum) on a 4s loud center slice with safe fallback."""
    try:
        import scipy.signal as sp_sig
        from mosqito.sq_metrics import loudness_zwtv, sharpness_din_from_loudness

        rv2._ensure_fast_mosqito()
        xm = seg if seg.ndim == 1 else 0.5 * (seg[:, 0] + seg[:, 1])
        n4 = min(len(xm), 4 * sr)
        i0 = max(0, (len(xm) - n4) // 2)
        sl = xm[i0 : i0 + n4].astype(np.float64)
        m48 = (
            sp_sig.resample_poly(sl, 48000 // (g := math.gcd(48000, sr)), sr // g)
            if sr != 48000
            else sl
        )
        n_tot, n_spec, _, t_ax = loudness_zwtv(
            m48 * (0.20 / math.sqrt(float(np.mean(m48**2)) + 1e-15)), 48000, field_type="free"
        )
        val = float(
            np.median(
                sharpness_din_from_loudness(n_tot, n_spec, weighting="din")[
                    int(np.sum(t_ax < 0.2)) if len(t_ax) > 120 else 0 :
                ]
            )
        )
        if math.isfinite(val) and 0.3 <= val <= 5.0:
            return val
    except (ImportError, ValueError, RuntimeError) as exc:
        _LOG.debug("MoSQITo sharpness failed (%s); falling back to calibrated Bark proxy", exc)
    return float(0.95 * fallback_raw)


def apply_vocal_adjusted_ref_conditioning(
    ref_bundle: Mapping[str, Any],
    *,
    song_has_vocals: bool | None,
    inst_blend: float = 0.65,
) -> dict[str, Any]:
    """Blend `0.65` instrumental-bed + `0.35` full-mix in `1-4 kHz` for instrumental songs (`song_has_vocals is False`)."""
    from mix_alchemist.engine.reference_profiler import blend_vocal_adjusted_ref_targets

    return blend_vocal_adjusted_ref_targets(
        ref_bundle, song_has_vocals=song_has_vocals, inst_blend=float(inst_blend)
    )


def compile_diff_ref_bundle(
    ref_paths: Sequence[str | Path] = (),
    sr: int = SR_DEFAULT,
    *,
    ref_profile: Any | None = None,
    song_has_vocals: bool | None = None,
    inst_bed_cache_dir: str | Path | None = None,
    use_demucs: bool = False,
    demucs_fn: Any | None = None,
) -> dict[str, Any]:
    """Compile generic multi-reference acoustic targets (`<1 ms` view if `ref_profile` is provided)."""
    if ref_profile is not None and hasattr(ref_profile, "to_diff_ref_bundle"):
        bundle = ref_profile.to_diff_ref_bundle()
        return apply_vocal_adjusted_ref_conditioning(bundle, song_has_vocals=song_has_vocals)
    paths = [Path(p).expanduser().resolve() for p in ref_paths]
    if not paths:
        raise ValueError("compile_diff_ref_bundle requires >= 1 reference path")
    from mix_alchemist.engine.diff_clip_loss import measure_ref_bass_thd_corridor
    from mix_alchemist.engine.reference_profiler import (
        REF_INST_BED_CACHE_DIR,
        fetch_or_cache_ref_inst_bed_profile,
        infer_adaptive_tolerances,
    )

    b7_l, b9_l, ms5_l, ms_bb_l, lufs_l, cr_l, plr_l, cf_l, cs_l, sh_l, rsh_l, pu_l, mps_l = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    b7_inst_l, b9_inst_l, erb32_full_l, erb32_inst_l, bass_thd_l, bass_kurt_l = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    erb32_centers: np.ndarray | None = None
    v2_ref_cache = (
        V2_CACHE_DIR / "ref_profiles_v1.json"
        if (V2_CACHE_DIR / "ref_profiles_v1.json").exists()
        else V2_CACHE_DIR / "ref_profiles_v2.json"
    )
    v2_doc = json.loads(v2_ref_cache.read_text(encoding="utf-8")) if v2_ref_cache.exists() else {}
    v2_cached_eras, v2_bounds = (
        {ek.lower(): ev for ek, ev in (v2_doc.get("eras") or {}).items()},
        (v2_doc.get("ref_bounds") or {}),
    )
    eff_inst_cache = (
        REF_INST_BED_CACHE_DIR if inst_bed_cache_dir is None else Path(inst_bed_cache_dir)
    )
    for p in paths:
        rm = _get_ref_metrics_cached(p, target_sr=sr)
        b7_l.append([float(rm["bands_db"][name]) for name, _, _ in SPECTRAL_BANDS])
        lufs_l.append(float(rm["integrated_lufs"]))
        seg = _load_peak_window(p, sr=sr, win_s=20.0)
        m_s, s_s = (
            0.5 * (seg[:, 0].astype(np.float64) + seg[:, 1]),
            0.5 * (seg[:, 0].astype(np.float64) - seg[:, 1]),
        )
        ms_bb_l.append(
            float(
                10.0
                * math.log10(
                    (float(np.mean(s_s * s_s)) + 1e-18) / (float(np.mean(m_s * m_s)) + 1e-18)
                )
            )
        )
        pk_db = 20.0 * math.log10(max(float(np.max(np.abs(seg))), 1e-6))
        plr_l.append(
            max(4.0, float(rm.get("true_peak_dbtp", pk_db)) - float(rm["integrated_lufs"]))
        )
        cf_l.append(
            float(
                rm.get(
                    "corr_full",
                    float(
                        np.dot(seg[:, 0], seg[:, 1])
                        / max(
                            math.sqrt(
                                float(np.dot(seg[:, 0], seg[:, 0]) * np.dot(seg[:, 1], seg[:, 1]))
                            ),
                            1e-12,
                        )
                    ),
                )
            )
        )
        cs_l.append(float(rm.get("corr_sub_150hz", 0.94)))
        raw_sh = _raw_bark_sharpness_np(seg, sr=sr)
        rsh_l.append(raw_sh)
        hit = next((ev for ek, ev in v2_cached_eras.items() if ek in p.stem.lower()), None)
        b_thd = measure_ref_bass_thd_corridor(seg, sr=sr)
        bass_thd_l.append(float(b_thd["ref_bass_thd_ratio"]))
        bass_kurt_l.append(float(b_thd["ref_bass_d2_kurt"]))
        if hit is not None:
            b9_l.append([float(hit["bands_9_db"][k]) for k, _, _ in rv2.BANDS_9])
            ms5_l.append([float(hit["ms_width_5_db"][k]) for k, _, _ in rv2.MS_BANDS_5])
            cr_l.append(float(hit["med_1s_crest_db"]))
            sh_l.append(float((hit.get("mosqito") or {}).get("sharpness_acum_med", 0.95 * raw_sh)))
        else:
            b9, ms5 = rv2._compute_9band_and_ms5(seg, sr=sr)
            pm = rv2.compute_punch_and_erb_mps(seg, sr=sr)
            b9_l.append([float(b9[k]) for k, _, _ in rv2.BANDS_9])
            ms5_l.append([float(ms5[k]) for k, _, _ in rv2.MS_BANDS_5])
            cr_l.append(float(rv2._median_1s_crest_db(seg, sr=sr)))
            sh_l.append(_measure_mosqito_sharpness(seg, sr=sr, fallback_raw=raw_sh))
            pu_l.append(float(pm["fenton_lee_punch_db"]))
            mps_l.append(float(pm["erb_mps_4_32hz"]))
        if song_has_vocals is False:
            from mix_alchemist.engine.dsp_utils import extract_window_dsp

            wp_full = extract_window_dsp(seg, sr=sr)
            erb32_full_l.append(np.asarray(wp_full["erb32_db"], dtype=np.float32))
            if erb32_centers is None:
                erb32_centers = np.asarray(wp_full["erb32_centers_hz"], dtype=np.float32)
            ib_prof, _ = fetch_or_cache_ref_inst_bed_profile(
                p, seg, sr=sr, cache_dir=eff_inst_cache, use_demucs=use_demucs, demucs_fn=demucs_fn
            )
            b7_inst_l.append(ib_prof["b7_inst_db"])
            b9_inst_l.append(ib_prof["b9_inst_db"])
            erb32_inst_l.append(ib_prof["erb32_inst_db"])
    sharp_cal = float(
        np.clip(
            np.median([s / max(r, 1e-4) for s, r in zip(sh_l, rsh_l, strict=False)]), 0.40, 2.50
        )
    )
    b9_med = np.median(np.asarray(b9_l, dtype=np.float64), axis=0)
    tol = infer_adaptive_tolerances(
        {
            "peak": {
                "lufs": float(np.median(lufs_l)),
                "plr_db": float(np.median(plr_l)),
                "med_1s_crest_db": float(np.median(cr_l)),
                "ms_ratio_db": float(np.median(ms_bb_l)),
                "corr_full": float(np.median(cf_l)),
                "corr_sub_150hz": float(np.median(cs_l)),
                "fenton_lee_punch_db": float(np.mean(pu_l)) if pu_l else 2.65,
                "bands9_db": {"sub": float(b9_med[0]), "low": float(b9_med[1])},
            }
        },
        {"lufs_integrated": float(np.median(lufs_l))},
    )
    bundle: dict[str, Any] = {
        "n_refs": len(paths),
        "ref_names": [p.name for p in paths],
        "b7_db": np.asarray(b7_l, dtype=np.float32),
        "b9_db": np.asarray(b9_l, dtype=np.float32),
        "ms5_db": np.asarray(ms5_l, dtype=np.float32),
        "ms_ratio_db": np.asarray(ms_bb_l, dtype=np.float32),
        "ms_ceil_db": float(tol["ms_ceil_db"]),
        "lufs": np.asarray(lufs_l, dtype=np.float32),
        "crest_1s": np.asarray(cr_l, dtype=np.float32),
        "sharp_min": float(min(sh_l)),
        "sharp_max": float(max(sh_l)),
        "sharp_cal": sharp_cal,
        "punch_mean": float(np.mean(pu_l)) if pu_l else float(v2_bounds.get("punch_mean", 3.699)),
        "erb_mps_mean": float(np.mean(mps_l))
        if mps_l
        else float(v2_bounds.get("erb_mps_mean", 0.1596)),
        "audiobox_pq_mean": float(v2_bounds.get("audiobox_pq_mean", 6.993)),
        "audiobox_ce_mean": float(v2_bounds.get("audiobox_ce_mean", 6.368)),
        "adaptive_tolerances": tol,
        "ref_bass_thd_max": round(float(max(1.35, 1.25 * max(bass_thd_l))), 4),
        "ref_bass_kurt_max": round(float(max(6.50, 1.25 * max(bass_kurt_l))), 4),
    }
    if b7_inst_l:
        bundle["b7_inst_db"] = np.asarray(b7_inst_l, dtype=np.float32)
        bundle["b9_inst_db"] = np.asarray(b9_inst_l, dtype=np.float32)
        bundle["erb32_db"] = np.asarray(erb32_full_l, dtype=np.float32)
        bundle["erb32_inst_db"] = np.asarray(erb32_inst_l, dtype=np.float32)
        if erb32_centers is not None:
            bundle["erb32_centers_hz"] = erb32_centers
    return apply_vocal_adjusted_ref_conditioning(bundle, song_has_vocals=song_has_vocals)


class DiffSpectralL1Module(nn.Module):
    """High-res `n_fft=8192` differentiable spectral, stereo, psychoacoustic, and Layer-1 extractor."""

    def __init__(
        self,
        *,
        sr: int = SR_DEFAULT,
        sharp_cal: float = 0.95,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        self.sr, self.dev, self.sharp_cal = int(sr), resolve_device(device), float(sharp_cal)
        self.n_fft, self.hop = (4096, 1024) if self.sr <= 28000 else (8192, 2048)
        win, freqs, w_p, w_k = _make_stft_weights(self.sr, self.n_fft, self.dev)
        self.register_buffer("win", win)
        b_bark, z_c, gz = _build_sharpness_weights(freqs)
        m_w, p_op = _build_whistle_flank_matrices(freqs)
        comb_idx = np.where((freqs >= 200.0) & (freqs <= min(10000.0, 0.45 * self.sr)))[0]
        self.comb_i0, self.comb_i1 = int(comb_idx[0]), int(comb_idx[-1]) + 1
        n_c = self.comb_i1 - self.comb_i0
        q_ms = np.arange(n_c // 2 + 1) / (n_c * float(freqs[1] - freqs[0])) * 1000.0
        self.g3_nfft, self.g3_hop = (256, 64) if self.sr <= 28000 else (512, 128)
        f512 = np.fft.rfftfreq(self.g3_nfft, d=1.0 / self.sr)
        for nm, arr in (
            ("w_p", w_p),
            ("w_k", w_k),
            ("sub_mask", ((freqs >= 20.0) & (freqs < 150.0)).astype(np.float32)),
            ("full18_mask", ((freqs >= 20.0) & (freqs <= 18000.0)).astype(np.float32)),
            (
                "M_b7",
                np.stack(
                    [
                        ((freqs >= lo) & (freqs < hi)).astype(np.float32)
                        for _, lo, hi in SPECTRAL_BANDS
                    ],
                    0,
                ),
            ),
            (
                "M_b9",
                np.stack(
                    [
                        ((freqs >= lo) & (freqs < hi)).astype(np.float32)
                        for _, lo, hi in rv2.BANDS_9
                    ],
                    0,
                ),
            ),
            (
                "M_ms5",
                np.stack(
                    [
                        ((freqs >= lo) & (freqs < hi)).astype(np.float32)
                        for _, lo, hi in rv2.MS_BANDS_5
                    ],
                    0,
                ),
            ),
            ("B_bark", b_bark),
            ("sharp_num_w", 0.11 * gz * z_c),
            ("M_whis", m_w),
            ("P_whis", p_op),
            ("comb_qmask", ((q_ms >= 1.5) & (q_ms <= 15.0)).astype(np.float32)),
            (
                "g3_fmask",
                ((f512 >= 150.0) & (f512 <= min(12000.0, 0.48 * self.sr))).astype(np.float32),
            ),
        ):
            self.register_buffer(nm, torch.from_numpy(arr).to(self.dev))
        self.register_buffer(
            "comb_win", torch.hann_window(n_c, periodic=False, dtype=torch.float32, device=self.dev)
        )
        self.register_buffer(
            "g3_win",
            torch.hann_window(self.g3_nfft, periodic=True, dtype=torch.float32, device=self.dev),
        )
        h4 = get_kaiser_os_filter(4, taps_per_phase=8, beta=8.0, device=self.dev).view(-1)
        if rem := (4 - (len(h4) % 4)) % 4:
            h4 = F.pad(h4, (0, rem))
        self.register_buffer(
            "tp_phases", torch.stack([h4[p::4] * 4.0 for p in range(4)], dim=0).unsqueeze(1)
        )

    def forward(
        self, x4: torch.Tensor, *, fast_physical_only: bool = False
    ) -> dict[str, torch.Tensor]:
        b, s, c, n = x4.shape
        x3 = x4.reshape(b * s, c, n)
        if n < self.n_fft:
            x3 = F.pad(x3, (0, self.n_fft - n))
            n = self.n_fft
        xl, xr = x3[:, 0], x3[:, 1]
        xm = 0.5 * (xl + xr)
        zl = torch.stft(
            xl,
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.win,
            center=True,
            return_complex=True,
        )
        zr = torch.stft(
            xr,
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.win,
            center=True,
            return_complex=True,
        )
        zm, zs = 0.5 * (zl + zr), 0.5 * (zl - zr)
        pl_t, pr_t, pm_t, ps_t = (
            zl.real**2 + zl.imag**2,
            zr.real**2 + zr.imag**2,
            zm.real**2 + zm.imag**2,
            zs.real**2 + zs.imag**2,
        )
        pl, pr, pm, ps = pl_t.mean(-1), pr_t.mean(-1), pm_t.mean(-1), ps_t.mean(-1)
        p_st = 0.5 * (pl + pr)

        lufs = _lufs_from_kt(2.0 * torch.einsum("f,bft->bt", self.w_k, pm_t + ps_t))
        x_os = (
            F.conv1d(
                x3.reshape(b * s * c, 1, n), self.tp_phases, padding=self.tp_phases.shape[-1] // 2
            )
            .reshape(b * s, c * 4, -1)
            .abs()
        )
        tp_ex = x_os.amax(dim=(1, 2))
        tp_sm = 0.5 * tp_ex + 0.5 * (1.0 / 30.0) * torch.logsumexp(
            30.0 * x_os.reshape(b * s, -1), dim=-1
        )
        tp_db = 20.0 * torch.log10((tp_sm + (tp_ex - tp_sm).detach()).clamp(min=1e-6))
        sll, srr, slr = (xl * xl).mean(-1), (xr * xr).mean(-1), (xl * xr).mean(-1)
        corr_full = slr / torch.sqrt((sll * srr).clamp(min=1e-12))
        lr_bal = 10.0 * torch.log10(sll.clamp(min=1e-12) / srr.clamp(min=1e-12))
        ms_ratio = 10.0 * torch.log10(
            (ps * self.w_p).sum(-1).clamp(min=1e-12) / (pm * self.w_p).sum(-1).clamp(min=1e-12)
        )
        sw = self.sub_mask * self.w_p
        cr_s = ((zm.real * zs.real + zm.imag * zs.imag).mean(-1) * sw).sum(-1)
        pm_s, ps_s = (pm * sw).sum(-1), (ps * sw).sum(-1)
        sub_corr = (pm_s - ps_s) / torch.sqrt(
            ((pm_s + ps_s + 2.0 * cr_s) * (pm_s + ps_s - 2.0 * cr_s)).clamp(min=1e-12)
        )
        out = {
            "lufs": lufs.reshape(b, s),
            "tp_dbtp": tp_db.reshape(b, s),
            "plr_db": (tp_db - lufs).reshape(b, s),
            "corr_full": corr_full.reshape(b, s),
            "sub_corr": sub_corr.reshape(b, s),
            "lr_bal_db": lr_bal.reshape(b, s),
            "ms_ratio_db": ms_ratio.reshape(b, s),
        }
        if fast_physical_only:
            return out

        b7_db = 10.0 * torch.log10(
            (torch.matmul(pm, self.M_b7.T) / pm.sum(-1, keepdim=True).clamp(min=1e-12)).clamp(
                min=1e-12
            )
        )
        b9_db = 10.0 * torch.log10(
            (
                torch.matmul(p_st, self.M_b9.T)
                / (p_st * self.full18_mask).sum(-1, keepdim=True).clamp(min=1e-12)
            ).clamp(min=1e-12)
        )
        ms5_db = 10.0 * torch.log10(
            torch.matmul(ps, self.M_ms5.T).clamp(min=1e-12)
            / torch.matmul(pm, self.M_ms5.T).clamp(min=1e-12)
        )

        n_sec = max(1, n // self.sr)
        xs_m = (
            xm[:, : n_sec * self.sr].reshape(b * s, n_sec, self.sr)
            if n >= self.sr
            else xm.unsqueeze(1)
        )
        xa = xs_m.abs()
        pk_ex = xa.amax(-1)
        pk_sm = (1.0 / 35.0) * torch.logsumexp(35.0 * xa, dim=-1) - math.log(xs_m.shape[-1]) / 35.0
        crest_1s = torch.median(
            20.0
            * torch.log10(
                (pk_sm + (pk_ex - pk_sm).detach() + 1e-8)
                / (torch.sqrt((xs_m**2).mean(-1) + 1e-12) + 1e-8)
            ),
            dim=-1,
        ).values

        bark_e = torch.matmul(pm, self.B_bark.T).clamp(min=1e-12)
        bark_n = torch.pow(bark_e / bark_e.sum(-1, keepdim=True).clamp(min=1e-12), 0.23)
        sharp_acum = (
            self.sharp_cal
            * (bark_n * self.sharp_num_w.unsqueeze(0)).sum(-1)
            / bark_n.sum(-1).clamp(min=1e-6)
        )

        hop5 = max(1, int(round(0.005 * self.sr)))
        n_h5 = max(1, n // hop5)
        msq5 = 0.5 * (xl[:, : n_h5 * hop5] ** 2 + xr[:, : n_h5 * hop5] ** 2).reshape(
            b * s, n_h5, hop5
        ).mean(-1)
        slow150 = F.avg_pool1d(
            F.pad(msq5.unsqueeze(1), (15, 14), mode="replicate"), kernel_size=30, stride=1
        ).squeeze(1)
        r_sorted, _ = torch.sort(
            10.0 * torch.log10(msq5.clamp(min=1e-10) / slow150.clamp(min=1e-10)), dim=-1
        )
        i95 = max(0, min(n_h5 - 1, int(round(0.95 * (n_h5 - 1)))))
        punch_db = r_sorted[:, max(0, i95 - 2) : min(n_h5, i95 + 3)].mean(-1)

        hop10 = max(1, int(round(0.010 * self.sr)))
        n_h10 = max(4, n // hop10)
        env10 = torch.sqrt(
            0.5
            * (xl[:, : n_h10 * hop10] ** 2 + xr[:, : n_h10 * hop10] ** 2)
            .reshape(b * s, n_h10, hop10)
            .mean(-1)
            + 1e-10
        )
        e_mod = torch.fft.rfft(env10 - env10.mean(-1, keepdim=True), dim=-1).abs() ** 2
        f_mod = torch.fft.rfftfreq(n_h10, d=0.010, device=x4.device)
        erb_mps = torch.sqrt(
            (e_mod * ((f_mod >= 4.0) & (f_mod <= 32.0)).to(x4.dtype)).sum(-1)
            / e_mod.sum(-1).clamp(min=1e-12)
            + 1e-8
        )

        zg3 = torch.stft(
            xm,
            n_fft=self.g3_nfft,
            hop_length=self.g3_hop,
            win_length=self.g3_nfft,
            window=self.g3_win,
            center=True,
            return_complex=True,
        )
        e_g3 = (
            torch.log1p(10.0 * torch.sqrt(zg3.real**2 + zg3.imag**2 + 1e-12))
            * self.g3_fmask.view(1, -1, 1)
        ).sum(1) / self.g3_fmask.sum().clamp(min=1.0)
        de = e_g3[:, 1:] - e_g3[:, :-1]
        pos_s, _ = torch.sort(F.relu(de), dim=-1)
        neg_s, _ = torch.sort(F.relu(-de), dim=-1)
        k98 = max(1, int(round(0.03 * de.shape[-1])))
        att_dec = pos_s[:, -k98:].mean(-1) / neg_s[:, -k98:].mean(-1).clamp(min=1e-6)

        whis_prom = torch.matmul(
            10.0 * torch.log10(torch.matmul(p_st, self.M_whis.T).clamp(min=1e-16)), self.P_whis.T
        )
        lp_c = torch.log(p_st[:, self.comb_i0 : self.comb_i1].clamp(min=1e-16))
        lp_sm = F.avg_pool1d(
            F.pad(lp_c.unsqueeze(1), (32, 32), mode="replicate"), kernel_size=65, stride=1
        ).squeeze(1)
        cep_vals = torch.fft.rfft((lp_c - lp_sm) * self.comb_win.unsqueeze(0), dim=-1).abs()[
            :, self.comb_qmask > 0.5
        ]
        comb_ratio = cep_vals.amax(-1) / cep_vals.median(-1).values.clamp(min=1e-6)

        hop20 = max(1, int(round(0.020 * self.sr)))
        n_h20 = max(4, n // hop20)
        env20_db = 20.0 * torch.log10(
            torch.sqrt(
                (xm[:, : n_h20 * hop20].reshape(b * s, n_h20, hop20) ** 2).mean(-1) + 1e-12
            ).clamp(min=1e-5)
        )
        env20_db = env20_db - env20_db.mean(-1, keepdim=True)
        w20 = torch.hann_window(n_h20, periodic=True, dtype=x4.dtype, device=x4.device)
        p20 = (torch.fft.rfft(env20_db * w20.unsqueeze(0), dim=-1).abs() ** 2) / (
            50.0 * (w20**2).sum().clamp(min=1e-6)
        )
        f20 = torch.fft.rfftfreq(n_h20, d=0.020, device=x4.device)
        m_p16, m_pbg = (f20 >= 1.0) & (f20 <= 6.0), (f20 >= 0.5) & (f20 <= 12.0)
        pump_pk = (
            p20[:, m_p16].amax(-1)
            if m_p16.any()
            else torch.zeros(b * s, device=x4.device, dtype=x4.dtype)
        )
        pump_med = (
            p20[:, m_pbg].median(-1).values.clamp(min=1e-6)
            if m_pbg.any()
            else torch.ones(b * s, device=x4.device, dtype=x4.dtype)
        )
        out.update(
            {
                "b7_db": b7_db.reshape(b, s, 7),
                "b9_db": b9_db.reshape(b, s, 9),
                "ms5_db": ms5_db.reshape(b, s, 5),
                "crest_1s": crest_1s.reshape(b, s),
                "sharp_acum": sharp_acum.reshape(b, s),
                "punch_db": punch_db.reshape(b, s),
                "erb_mps_proxy": erb_mps.reshape(b, s),
                "att_dec": att_dec.reshape(b, s),
                "whis_prom": whis_prom.reshape(b, s, -1),
                "comb_ratio": comb_ratio.reshape(b, s),
                "pump_pk": pump_pk.reshape(b, s),
                "pump_ratio": (pump_pk / pump_med).reshape(b, s),
            }
        )
        return out


def multi_ref_corridor_loss(
    x: torch.Tensor,
    refs: torch.Tensor,
    *,
    margin: float = 0.0,
    centroid_blend: float = 0.0,
) -> torch.Tensor:
    """Quadratic multi-ref corridor/hull loss: exact 0.0 inside `[min_r, max_r]`, quadratic outside.

    Supports both vector features (`x: [..., D]`, `refs: [R, D]`) and scalar features
    (`x: [...]`, `refs: [R]`). When `centroid_blend > 0`, blends cleanly with the
    mean-ref centroid anchor so single-ref (`R == 1`) behavior reduces to squared error.
    """
    is_scalar = refs.ndim == 1
    x_2 = x.unsqueeze(-1) if is_scalar else x
    r_2 = refs.unsqueeze(-1) if is_scalar else refs
    r_2 = r_2.to(device=x_2.device, dtype=x_2.dtype)
    m = float(margin)
    lo = r_2.amin(dim=0) - m
    hi = r_2.amax(dim=0) + m
    outside = F.relu(lo - x_2) + F.relu(x_2 - hi)
    l_corr = (outside * outside).mean(dim=-1)
    cb = max(0.0, min(1.0, float(centroid_blend)))
    if cb <= 0.0:
        return l_corr
    centroid = r_2.mean(dim=0)
    l_cent = ((x_2 - centroid) ** 2).mean(dim=-1)
    return (1.0 - cb) * l_corr + cb * l_cent


def multi_ref_softmin_distance(
    x: torch.Tensor,
    refs: torch.Tensor,
    *,
    tau: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-section LogSumExp soft-min distance (`-tau * logsumexp(-d_r / tau)`) and ref weights `[..., R]`."""
    tau_f = max(float(tau), 1e-4)
    r_t = refs.to(device=x.device, dtype=x.dtype)
    if r_t.ndim == 1:
        diff = x.unsqueeze(-1) - r_t.view(*([1] * x.ndim), -1)
        d_r = torch.sqrt(diff * diff + 1e-8)
    else:
        diff = x.unsqueeze(-2) - r_t.view(*([1] * (x.ndim - 1)), r_t.shape[0], r_t.shape[1])
        d_r = torch.sqrt((diff * diff).mean(dim=-1) + 1e-8)
    softmin_d = -tau_f * torch.logsumexp(-d_r / tau_f, dim=-1)
    weights = torch.softmax(-d_r / tau_f, dim=-1)
    return softmin_d, weights


def compute_multi_ref_corridor_and_softmin(
    pf: Mapping[str, torch.Tensor],
    *,
    ref_b7: torch.Tensor,
    ref_ms5: torch.Tensor,
    ref_lufs: torch.Tensor,
    ref_crest: torch.Tensor,
    target_crop_lufs: torch.Tensor | None = None,
    tau: float = 0.5,
    centroid_blend: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Compute multi-ref corridor losses and per-section LogSumExp soft-min matching across R >= 2 refs."""
    b7 = pf["b7_db"]
    b, s = int(b7.shape[0]), int(b7.shape[1])
    dev, dt = b7.device, b7.dtype
    n_refs = int(ref_b7.shape[0])
    z_bs = torch.zeros((b, s), dtype=dt, device=dev)
    if n_refs < 2:
        return {
            "l_corr_b7": z_bs,
            "l_corr_ms5": z_bs,
            "l_corr_lufs": z_bs,
            "l_corr_crest": z_bs,
            "l_corridor_total": z_bs,
            "softmin_joint": z_bs,
            "l_softmin_total": z_bs,
            "softmin_weights": torch.ones((b, s, max(1, n_refs)), dtype=dt, device=dev),
        }
    lufs = pf["lufs"]
    sec_lufs = (
        lufs
        - (
            target_crop_lufs.to(dev, dt).view(1, -1)
            - torch.clamp(torch.median(ref_lufs), -24.0, -6.5)
        )
        if target_crop_lufs is not None
        else lufs
    )
    l_corr_b7 = multi_ref_corridor_loss(b7, ref_b7, margin=0.0, centroid_blend=centroid_blend)
    l_corr_ms5 = multi_ref_corridor_loss(
        pf["ms5_db"], ref_ms5, margin=0.0, centroid_blend=centroid_blend
    )
    l_corr_lufs = multi_ref_corridor_loss(
        sec_lufs, ref_lufs, margin=0.0, centroid_blend=centroid_blend
    )
    l_corr_crest = multi_ref_corridor_loss(
        pf["crest_1s"], ref_crest, margin=0.0, centroid_blend=centroid_blend
    )
    l_corridor_total = (
        0.40 * l_corr_b7 + 0.25 * l_corr_ms5 + 0.20 * l_corr_lufs + 0.15 * l_corr_crest
    )

    tau_f = max(float(tau), 1e-4)
    d_b7 = torch.sqrt(
        ((b7.unsqueeze(2) - ref_b7.to(dev, dt).view(1, 1, -1, 7)) ** 2).mean(dim=-1) + 1e-8
    )
    d_ms5 = torch.sqrt(
        ((pf["ms5_db"].unsqueeze(2) - ref_ms5.to(dev, dt).view(1, 1, -1, 5)) ** 2).mean(dim=-1)
        + 1e-8
    )
    d_lu = torch.sqrt((sec_lufs.unsqueeze(2) - ref_lufs.to(dev, dt).view(1, 1, -1)) ** 2 + 1e-8)
    d_cr = torch.sqrt(
        (pf["crest_1s"].unsqueeze(2) - ref_crest.to(dev, dt).view(1, 1, -1)) ** 2 + 1e-8
    )
    r_min = min(int(d_b7.shape[-1]), int(d_ms5.shape[-1]), int(d_lu.shape[-1]), int(d_cr.shape[-1]))
    d_joint = (
        0.40 * d_b7[..., :r_min]
        + 0.25 * d_ms5[..., :r_min]
        + 0.20 * d_lu[..., :r_min]
        + 0.15 * d_cr[..., :r_min]
    )
    softmin_joint = -tau_f * torch.logsumexp(-d_joint / tau_f, dim=-1)
    softmin_weights = torch.softmax(-d_joint / tau_f, dim=-1)
    l_softmin_total = torch.clamp(softmin_joint + tau_f * math.log(float(r_min)), min=0.0)
    return {
        "l_corr_b7": l_corr_b7,
        "l_corr_ms5": l_corr_ms5,
        "l_corr_lufs": l_corr_lufs,
        "l_corr_crest": l_corr_crest,
        "l_corridor_total": l_corridor_total,
        "softmin_joint": softmin_joint,
        "l_softmin_total": l_softmin_total,
        "softmin_weights": softmin_weights,
    }


def compute_diff_era(
    pf: Mapping[str, torch.Tensor],
    ref_b7: torch.Tensor,
    ref_lufs: torch.Tensor,
    *,
    target_crop_lufs: torch.Tensor | None = None,
    exact_margins: bool = False,
    plr_lo: float = 6.5,
    plr_hi: float = 15.0,
    multiref_tau: float = 0.5,
    multiref_centroid_blend: float = 0.15,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Exact 5-component differentiable `DiffEra` with multi-ref Corridor + Soft-Min for `K >= 2`."""
    lufs, tp, plr, sub_c, c_full, lr_bal = (
        pf["lufs"],
        pf["tp_dbtp"],
        pf["plr_db"],
        pf["sub_corr"],
        pf["corr_full"],
        pf["lr_bal_db"],
    )
    if int(ref_b7.shape[0]) >= 2 and not exact_margins:
        l_c7 = multi_ref_corridor_loss(
            pf["b7_db"], ref_b7, margin=0.0, centroid_blend=multiref_centroid_blend
        )
        sm_b7, _ = multi_ref_softmin_distance(pf["b7_db"], ref_b7, tau=multiref_tau)
        d_spec = 0.65 * torch.sqrt(l_c7 + 1e-8) + 0.35 * F.relu(sm_b7)
        s_spec = torch.clamp(20.0 - 3.0 * F.relu(d_spec - 0.35), 0.0, 20.0)
    else:
        rmse7 = torch.sqrt(
            ((pf["b7_db"].unsqueeze(2) - ref_b7.view(1, 1, -1, 7)) ** 2).mean(-1) + 1e-8
        )
        s_spec = torch.clamp(
            20.0 - 3.0 * F.relu(rmse7 - (1.0 if exact_margins else 0.70)), 0.0, 20.0
        ).mean(-1)
    sec_lufs = (
        lufs - (target_crop_lufs.view(1, -1) - torch.clamp(torch.median(ref_lufs), -24.0, -6.5))
        if target_crop_lufs is not None
        else lufs
    )
    if int(ref_lufs.shape[0]) >= 2 and not exact_margins:
        l_clu = multi_ref_corridor_loss(
            sec_lufs, ref_lufs, margin=0.0, centroid_blend=multiref_centroid_blend
        )
        sm_lu, _ = multi_ref_softmin_distance(sec_lufs, ref_lufs, tau=multiref_tau)
        d_lu = 0.65 * torch.sqrt(l_clu + 1e-8) + 0.35 * F.relu(sm_lu)
        s_lu = torch.clamp(20.0 - 2.5 * F.relu(d_lu - 0.50), 0.0, 20.0)
    else:
        s_lu = torch.clamp(
            20.0 - 2.5 * F.relu(torch.abs(sec_lufs.unsqueeze(2) - ref_lufs.view(1, 1, -1)) - 0.50),
            0.0,
            20.0,
        ).mean(-1)
    s_dyn = torch.clamp(
        20.0
        - 4.0 * F.relu(float(plr_lo) - plr)
        - torch.clamp(1.5 * F.relu(plr - float(plr_hi)), 0.0, 12.0),
        0.0,
        20.0,
    )
    s_hd = torch.clamp(
        20.0
        - 3.0 * torch.sigmoid((tp - (-0.80 if exact_margins else -0.85)) * 18.0)
        - torch.clamp(5.0 * torch.sigmoid(tp * 20.0) + 4.0 * F.relu(tp), 0.0, 17.0),
        0.0,
        20.0,
    )
    cf_t, lr_t, sc_t = (0.15, 0.80, 0.70) if exact_margins else (0.24, 0.70, 0.75)
    s_st = torch.clamp(
        20.0
        - 6.0 * torch.sigmoid((cf_t - c_full) * 24.0)
        - torch.clamp((torch.abs(lr_bal) - lr_t) * 3.0, 0.0, 5.0)
        - torch.clamp((sc_t - sub_c) * 25.0, 0.0, 10.0),
        0.0,
        20.0,
    )
    return s_hd + s_lu + s_dyn + s_st + s_spec, {
        "headroom": s_hd,
        "loudness": s_lu,
        "dynamics": s_dyn,
        "stereo_mono": s_st,
        "spectral": s_spec,
    }


def eval_era_psycho_floors(
    x4: torch.Tensor,
    pf: Mapping[str, torch.Tensor],
    *,
    ref_b7: torch.Tensor,
    ref_b9: torch.Tensor,
    ref_ms5: torch.Tensor,
    ref_lufs: torch.Tensor,
    ref_crest: torch.Tensor,
    sharp_min: float,
    sharp_max: float,
    ab_pq_ref: float,
    ab_ce_ref: float,
    pq_s: torch.Tensor,
    ce_s: torch.Tensor,
    f_bt_s: torch.Tensor,
    s_cos_s: torch.Tensor,
    ood_s: torch.Tensor,
    s_dac_c: torch.Tensor,
    l_dac: torch.Tensor,
    lufs_meas_fn: Callable[[torch.Tensor], torch.Tensor],
    sr: int = SR_DEFAULT,
    target_crop_lufs: torch.Tensor | None = None,
    loud_mask: torch.Tensor | None = None,
    gtr_bearing_mask: torch.Tensor | None = None,
    orig_ms_ref: torch.Tensor | None = None,
    kick_peaks: Sequence[Any] | None = None,
    gtr_bus: torch.Tensor | None = None,
    orig_gtr_rel: torch.Tensor | None = None,
    other_bus: torch.Tensor | None = None,
    orig_other_vs_gtr: torch.Tensor | None = None,
    drums_bus: torch.Tensor | None = None,
    orig_drums_rel: torch.Tensor | None = None,
    bass_bus: torch.Tensor | None = None,
    orig_bass_rel: torch.Tensor | None = None,
    premaster: torch.Tensor | None = None,
    premaster_lufs: torch.Tensor | None = None,
    orig_crop_lufs: torch.Tensor | None = None,
    ref_ms_ceil_db: float | None = None,
    era_win_mask: torch.Tensor | None = None,
    dual_mult: Mapping[str, float] | None = None,
    weights: Any | None = None,
    floors: Any | None = None,
    ref_punch_denom: float | None = None,
    ref_mps_denom: float | None = None,
    bt_weight_scale: float = 1.0,
    scos_weight_scale: float = 1.0,
    pq_weight_scale: float = 1.0,
    is_raw_multitrack: bool = False,
    is_neutral_stems: bool = False,
    stem_anchor_shifts_db: Mapping[str, float] | None = None,
    stem_anchor_relaxed: Sequence[str] | set[str] | frozenset[str] | None = None,
    arc_delta_max: float | None = None,
    kp3_max_db: float | None = None,
    multiref_tau: float = 0.5,
    multiref_corridor_w: float = 1.0,
    multiref_softmin_w: float = 0.5,
    multiref_centroid_blend: float = 0.15,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Evaluate 5-comp DiffEra, 3-Era Smooth Chebyshev DiffPsychoDSP, LCB & Layer-1/stem barriers."""
    b, s, c, n = x4.shape
    dev, dt = x4.device, x4.dtype
    lm = (
        torch.ones((1, s), dtype=dt, device=dev)
        if loud_mask is None
        else loud_mask.to(dev, dt).view(1, s)
    )
    lm_d, qm = lm.sum(1).clamp(min=1.0), 1.0 - lm
    qm_d = qm.sum(1).clamp(min=1.0)
    em = lm if era_win_mask is None else era_win_mask.to(dev, dt).view(1, s)
    em_d = em.sum(1).clamp(min=1.0)
    gm = lm if gtr_bearing_mask is None else gtr_bearing_mask.to(dev, dt).view(1, s)
    lufs, tp, plr, sub_c, c_full, lr_bal, ms_r = (
        pf["lufs"],
        pf["tp_dbtp"],
        pf["plr_db"],
        pf["sub_corr"],
        pf["corr_full"],
        pf["lr_bal_db"],
        pf["ms_ratio_db"],
    )

    fl_plr_min = float(getattr(floors, "plr_min_db", 8.40)) if floors is not None else 8.40
    fl_plr_max = float(getattr(floors, "plr_max_db", 15.0)) if floors is not None else 15.0
    fl_punch = float(getattr(floors, "punch_min_db", 2.65)) if floors is not None else 2.65
    fl_sub = float(getattr(floors, "sub_mono_min", 0.91)) if floors is not None else 0.91
    fl_c_lo = float(getattr(floors, "cfull_lo", 0.36)) if floors is not None else 0.36
    fl_c_hi = float(getattr(floors, "cfull_hi", 0.78)) if floors is not None else 0.78
    fl_ms_fl = float(getattr(floors, "ms_floor_db", -5.5)) if floors is not None else -5.5
    fl_nr95 = float(getattr(floors, "nr95_max", 0.00055)) if floors is not None else 0.00055
    era_est, era_subs = compute_diff_era(
        pf,
        ref_b7,
        ref_lufs,
        target_crop_lufs=target_crop_lufs,
        plr_lo=max(6.0, min(6.5, fl_plr_min - 1.0) if fl_plr_min < 11.0 else fl_plr_min - 1.5),
        plr_hi=fl_plr_max,
        multiref_tau=multiref_tau,
        multiref_centroid_blend=multiref_centroid_blend,
    )
    era_mean = (era_est * em).sum(1) / em_d
    mr_info = compute_multi_ref_corridor_and_softmin(
        pf,
        ref_b7=ref_b7,
        ref_ms5=ref_ms5,
        ref_lufs=ref_lufs,
        ref_crest=ref_crest,
        target_crop_lufs=target_crop_lufs,
        tau=multiref_tau,
        centroid_blend=multiref_centroid_blend,
    )

    lo9, hi9 = compute_corridor_box_torch(ref_b9, margin_scale=1.25)
    lo9_pq, hi9_pq = lo9.clone(), hi9.clone()
    hi9_pq[3:5] += 1.5
    lo9_pq[6:9] -= 2.5  # PQ-consistent: rich mids & smooth HF
    if int(sr) <= 28000:
        lo9_pq[8] -= (
            2.0  # 24 kHz Nyquist (12 kHz) misses ~2 dB of 12-18 kHz energy: prevent false HF boost
        )
    dg_b9, z_hull = (
        corridor_huber_loss(pf["b9_db"], lo9_pq, hi9_pq, delta=0.5),
        torch.zeros((b, s), dtype=dt, device=dev),
    )
    lo_ms5, hi_ms5 = compute_corridor_box_torch(ref_ms5, margin_scale=1.25)
    dg_ms5 = corridor_huber_loss(pf["ms5_db"], lo_ms5, hi_ms5, delta=0.5)
    if int(ref_b9.shape[0]) >= 2:
        s_spec9 = (
            torch.clamp(100.0 - 16.0 * dg_b9, 0.0, 100.0)
            .unsqueeze(2)
            .expand(b, s, int(ref_b9.shape[0]))
        )
        s_ms5 = (
            torch.clamp(100.0 - 15.0 * dg_ms5, 0.0, 100.0)
            .unsqueeze(2)
            .expand(b, s, int(ref_ms5.shape[0]))
        )
    else:
        b9_diff = pf["b9_db"].unsqueeze(2) - ref_b9.view(1, 1, -1, 9)
        if int(sr) <= 28000:
            # At 24 kHz Nyquist (12 kHz), air_10k_18k misses ~2 dB of 12-18 kHz energy: 2 dB downward deadzone avoids false boost while keeping dark-mix air lift
            b9_diff = torch.cat(
                [b9_diff[..., :8], F.relu(b9_diff[..., 8:9]) - F.relu(-b9_diff[..., 8:9] - 2.0)],
                dim=-1,
            )
        s_spec9 = torch.clamp(
            100.0 - 15.0 * F.relu(torch.sqrt((b9_diff**2).mean(-1) + 1e-8) - 0.55), 0.0, 100.0
        )
        s_ms5 = torch.clamp(
            100.0
            - 14.0
            * F.relu(
                torch.sqrt(
                    ((pf["ms5_db"].unsqueeze(2) - ref_ms5.view(1, 1, -1, 5)) ** 2).mean(-1) + 1e-8
                )
                - 0.55
            ),
            0.0,
            100.0,
        )
    s_cr = torch.clamp(
        100.0
        - 16.0 * F.relu(torch.abs(pf["crest_1s"].unsqueeze(2) - ref_crest.view(1, 1, -1)) - 1.0),
        0.0,
        100.0,
    )
    # Upper-bound harshness/sharpness ceiling ONLY (never punish a smoother mix below sharp_min)
    s_psy_sh = (
        torch.clamp(100.0 - 50.0 * F.relu(pf["sharp_acum"] - sharp_max), 0.0, 100.0)
        .unsqueeze(2)
        .expand_as(s_spec9)
    )
    eta = 3.5
    cheb_k = torch.clamp(
        100.0
        * (
            1.0
            - (1.0 / eta)
            * torch.log(
                0.35 * torch.exp(eta * torch.clamp(1.0 - s_spec9 / 100.0, 0.0, 1.0))
                + 0.25 * torch.exp(eta * torch.clamp(1.0 - s_ms5 / 100.0, 0.0, 1.0))
                + 0.15 * torch.exp(eta * torch.clamp(1.0 - s_cr / 100.0, 0.0, 1.0))
                + 0.25 * torch.exp(eta * torch.clamp(1.0 - s_psy_sh / 100.0, 0.0, 1.0))
            )
        ),
        0.0,
        100.0,
    )
    p_den = max(1.2, min(4.5, float(ref_punch_denom if ref_punch_denom is not None else fl_punch)))
    m_den = max(0.08, min(0.65, float(ref_mps_denom if ref_mps_denom is not None else 0.42)))
    s_punch = torch.clamp(
        100.0 * torch.minimum(torch.ones_like(pf["punch_db"]), pf["punch_db"] / p_den), 0.0, 100.0
    )
    s_mps = torch.clamp(
        100.0 * torch.minimum(torch.ones_like(pf["erb_mps_proxy"]), pf["erb_mps_proxy"] / m_den),
        0.0,
        100.0,
    )
    if int(ref_b7.shape[0]) >= 2 and int(cheb_k.shape[-1]) == int(
        mr_info["softmin_weights"].shape[-1]
    ):
        cheb_agg = 0.65 * (cheb_k * mr_info["softmin_weights"]).sum(dim=-1) + 0.35 * cheb_k.mean(-1)
    else:
        cheb_agg = 0.60 * cheb_k.amax(-1) + 0.40 * cheb_k.mean(-1)
    f_psy_s = torch.clamp(0.55 * cheb_agg + 0.25 * s_mps + 0.20 * s_punch, 0.0, 100.0)

    s_ab_s = torch.clamp(
        85.0 + 16.0 * (0.65 * (pq_s - ab_pq_ref) + 0.35 * (ce_s - ab_ce_ref)), 0.0, 100.0
    )
    fams = torch.stack([f_psy_s, f_bt_s, 0.55 * s_dac_c + 0.45 * s_ab_s], dim=-1)
    v2_lcb_s = fams.mean(-1) - 1.0 * torch.sqrt(fams.var(-1, unbiased=False) + 1e-4)
    v2_lcb_loud, v2_lcb_quiet = (v2_lcb_s * lm).sum(1) / lm_d, (v2_lcb_s * qm).sum(1) / qm_d
    bt_all = (f_bt_s * lm).sum(1) / lm_d + 0.30 * (f_bt_s * qm).sum(1) / qm_d

    dm = dual_mult or {}
    tgt_lu = (
        torch.median(ref_lufs).expand(1, s)
        if target_crop_lufs is None
        else target_crop_lufs.to(dev, dt).view(1, s)
    ).expand(b, s)
    lu_m, tgt_m = (lufs * lm).sum(1) / lm_d, (tgt_lu * lm).sum(1) / lm_d
    l_lufs = float(dm.get("lufs", 1.0)) * (
        36.0 * (F.relu(torch.abs(lu_m - tgt_m) - 0.20).clamp(max=2.5) ** 2)
        + 14.0 * F.huber_loss(lu_m, tgt_m, reduction="none", delta=0.25)
        + 6.0 * (F.huber_loss(lufs, tgt_lu, reduction="none", delta=0.80) * lm).sum(1) / lm_d
        + 24.0 * ((F.relu(lufs - (tgt_lu + 0.80)).clamp(max=2.5) ** 2) * lm).sum(1) / lm_d
    )
    l_tp = (58.0 * float(dm.get("tp", 1.0))) * (F.relu(tp - (-1.14)) ** 2).mean(1)
    l_plr = 12.0 * ((F.relu(fl_plr_min - plr) ** 2) * lm).sum(1) / lm_d
    l_punch = 24.0 * ((F.relu(fl_punch - pf["punch_db"]) ** 2) * lm).sum(1) / lm_d
    l_lr = 150.0 * ((F.relu(torch.abs(lr_bal) - 0.30) ** 2) * lm).sum(1) / lm_d
    sub_dm = float(dm.get("sub_mono", 1.0))
    sub_pre_margin = 0.03
    sub_soft = F.softplus(40.0 * ((fl_sub + sub_pre_margin) - sub_c)) / 40.0
    l_sub = sub_dm * (
        18.0 * ((sub_soft**2) * lm).sum(1) / lm_d
        + 60.0 * ((F.relu(fl_sub - sub_c) ** 2) * lm).sum(1) / lm_d
    )
    l_cfull = (
        220.0 * ((F.relu(fl_c_lo - c_full) ** 2 + F.relu(c_full - fl_c_hi) ** 2) * lm).sum(1) / lm_d
    )
    l_cfull_q = 35.0 * ((F.relu(min(0.24, fl_c_lo) - c_full) ** 2) * qm).sum(1) / qm_d
    ms_ceil_v = (
        float(ref_ms_ceil_db)
        if ref_ms_ceil_db is not None
        else float(torch.clamp(ref_ms5.mean(dim=-1).amax() + 1.35, -5.5, 0.5).item())
    )
    lm_act = lm * (lufs > -22.0).to(dt)
    lm_act_d = lm_act.sum(1).clamp(min=1.0)
    ms_mean_act = (ms_r * lm_act).sum(1) / lm_act_d
    l_ms_ceil = (
        40.0 * (F.relu(ms_mean_act - ms_ceil_v).clamp(max=3.0) ** 2)
        + 18.0 * ((F.relu(ms_r - 1.50).clamp(max=3.0) ** 2) * lm_act).sum(1) / lm_act_d
    )
    if orig_ms_ref is not None:
        ref_ms = orig_ms_ref.to(dev, dt).view(1, s)
        dms = ms_r - ref_ms
        loud_dms_m = gm * (lufs > -22.0).to(dt)
        quiet_dms_m = ((lufs > -42.0) & (lufs <= -22.0)).to(dt)
        dms_m = torch.clamp(loud_dms_m + quiet_dms_m, 0.0, 1.0)
        # Guard loud narrowing (-dms > 1.2 dB) & quiet stereo collapse (-dms > 1.8 dB down to -42 LUFS)
        dms_loud_l = ((F.relu(-dms - 1.20) ** 2) * loud_dms_m).sum(1) / loud_dms_m.sum(1).clamp(
            min=1.0
        )
        dms_quiet_l = ((F.relu(-dms - 1.80) ** 2) * quiet_dms_m).sum(1) / quiet_dms_m.sum(1).clamp(
            min=1.0
        )
        l_dms = (48.0 * float(dm.get("dms", 1.0))) * (dms_loud_l + dms_quiet_l)
        wide_m = lm_act * (ref_ms > fl_ms_fl).to(dt)
        msw_tgt = min(-4.55, fl_ms_fl + 0.95) if fl_ms_fl <= -5.5 else fl_ms_fl
        l_msw = (48.0 * float(dm.get("msw", 1.0))) * ((F.relu(msw_tgt - ms_r) ** 2) * wide_m).sum(
            1
        ) / wide_m.sum(1).clamp(min=1.0) + l_ms_ceil
        min_dms, min_msw = (
            (dms * dms_m + 10.0 * (1.0 - dms_m)).amin(),
            (ms_r * wide_m + 10.0 * (1.0 - wide_m)).amin(),
        )
    else:
        l_dms, l_msw = torch.zeros(b, dtype=dt, device=dev), l_ms_ceil
        min_dms, min_msw = torch.tensor(0.0, dtype=dt, device=dev), ms_r.amin()

    att_tgt = lm * 1.28 + qm * 1.08
    l_g3 = (
        45.0 * ((F.relu(att_tgt - pf["att_dec"]) ** 2) * lm).sum(1) / lm_d
        + 70.0 * ((F.relu(att_tgt - pf["att_dec"]) ** 2) * qm).sum(1) / qm_d
    )
    w_ov1, w_ov2 = (
        torch.clamp(pf["whis_prom"] - 2.60, 0.0, 3.0),
        torch.log1p(F.relu(pf["whis_prom"] - 4.30)),
    )
    l_whis = (
        3.2 * ((w_ov1**2).sum(-1) * lm).sum(1) / lm_d
        + 16.0 * ((w_ov2**2).sum(-1) * lm).sum(1) / lm_d
    )
    l_comb = 2.8 * ((F.relu(pf["comb_ratio"] - 10.2) ** 2) * lm).sum(1) / lm_d
    l_pump = 0.10 * ((F.relu(pf["pump_pk"] - 12.5) ** 2) * lm).sum(1) / lm_d
    nr95_s = diff_sub_ceiling_surrogate(x4)
    l_nr = 3200.0 * ((F.relu(nr95_s - fl_nr95) ** 2) * lm).sum(1) / lm_d
    kp_lim = float(
        kp3_max_db
        if kp3_max_db is not None
        else (getattr(floors, "kp3_max_db", 2.55) if floors is not None else 2.55)
    )
    km = lm * steady_kick_window_mask(kick_peaks, s, n, sr=sr, device=dev, dtype=dt).view(1, s)
    if kick_peaks and float(km.sum().item()) > 0.5:
        kp5, kp25 = diff_kick_pump_dual_db(x4, kick_peaks, sr=sr)
        kphp = diff_kick_pump_hp160_db(x4, kick_peaks, sr=sr)
        kp_ex, km_d = max(0.0, kp_lim - 2.55), km.sum(1).clamp(min=1.0)
        kp5_m, kp25_m, kphp_m = (
            (kp5 * km).sum(1) / km_d,
            (kp25 * km).sum(1) / km_d,
            (kphp * km).sum(1) / km_d,
        )
        l_kp3 = float(dm.get("kp3", 1.0)) * (
            48.0 * (F.relu(kp5_m - (kp_lim - 0.15)) ** 2)
            + 40.0 * (F.relu(kp25_m - (2.10 + kp_ex)) ** 2)
            + 28.0 * (F.relu(kphp_m - (kp_lim - 0.10)) ** 2)
            + 12.0 * ((F.relu(kp5 - (kp_lim + 0.65)) ** 2) * km).sum(1) / km_d
        )
    else:
        kp5, l_kp3 = torch.zeros((b, s), dtype=dt, device=dev), torch.zeros(b, dtype=dt, device=dev)

    def _bus_lu(bus):
        return lufs_meas_fn(bus.reshape(-1, c, n)).reshape(-1, s).expand(b, s)

    ref_pm_lu = (
        premaster_lufs.to(dev, dt).reshape(-1, s).expand(b, s)
        if premaster_lufs is not None
        else (_bus_lu(premaster) if premaster is not None else lufs)
    )
    l_bal = torch.zeros(b, dtype=dt, device=dev)
    dgtr_max = dovg_max = torch.zeros(b, dtype=dt, device=dev)
    dgtr_hard = float(getattr(floors, "dgtr_max_db", 1.15)) if floors is not None else 1.15
    unconstrained = bool(is_raw_multitrack or is_neutral_stems)
    shifts = {str(k).lower(): float(v) for k, v in (stem_anchor_shifts_db or {}).items()}
    relaxed_set = {str(k).lower() for k in (stem_anchor_relaxed or ())}
    gtr_shift = shifts.get("guitars", shifts.get("guitar", 0.0))
    drm_shift = shifts.get("drums", 0.0)
    bas_shift = shifts.get("bass", 0.0)
    gtr_free = (
        unconstrained
        or ("guitars" in relaxed_set)
        or ("guitar" in relaxed_set)
        or (abs(gtr_shift) > 1e-4)
    )
    drm_free = unconstrained or ("drums" in relaxed_set) or (abs(drm_shift) > 1e-4)
    bas_free = unconstrained or ("bass" in relaxed_set) or (abs(bas_shift) > 1e-4)
    gtr_tol, gtr_w = (max(4.50, 2.20 + abs(gtr_shift)), 2.0) if gtr_free else (0.60, 36.0)
    drm_tol, drm_w = (max(4.50, 2.20 + abs(drm_shift)), 2.0) if drm_free else (1.80, 10.0)
    bas_tol, bas_w = (max(4.50, 2.20 + abs(bas_shift)), 2.0) if bas_free else (1.90, 10.0)
    if gtr_bus is not None and orig_gtr_rel is not None:
        gtr_lu = _bus_lu(gtr_bus)
        dgtr = (gtr_lu - ref_pm_lu) - (orig_gtr_rel.to(dev, dt).view(1, s) + gtr_shift)
        dg_dm = 1.0 if gtr_free else float(dm.get("dgtr", 1.0))
        l_bal = l_bal + (gtr_w * dg_dm) * ((F.relu(dgtr.abs() - gtr_tol) ** 2) * lm).sum(1) / lm_d
        if not gtr_free:
            l_bal = (
                l_bal + (140.0 * dg_dm) * ((F.relu(dgtr.abs() - dgtr_hard) ** 2) * lm).sum(1) / lm_d
            )
        dgtr_max = (dgtr.abs() * lm).amax(1)
        if other_bus is not None and orig_other_vs_gtr is not None:
            ovg_ref = orig_other_vs_gtr.to(dev, dt).view(1, s)
            dovg = (_bus_lu(other_bus) - gtr_lu) - ovg_ref
            aud_m = lm * (ovg_ref > -24.0).to(dt)
            aud_d = aud_m.sum(1).clamp(min=1.0)
            if not gtr_free:
                l_bal = (
                    l_bal
                    + (28.0 * float(dm.get("ovg", 1.0)))
                    * ((F.relu(dovg - 0.75) ** 2) * aud_m).sum(1)
                    / aud_d
                )
                dovg_max = (dovg * aud_m).amax(1)
            # Soft -3.0 dB burial floor on other/synth stems even when is_neutral_stems=True
            l_bal = l_bal + 18.0 * ((F.relu(-dovg - 3.0) ** 2) * aud_m).sum(1) / aud_d
    if drums_bus is not None and orig_drums_rel is not None:
        ddrm = (_bus_lu(drums_bus) - ref_pm_lu) - (
            orig_drums_rel.to(dev, dt).view(1, s) + drm_shift
        )
        l_bal = l_bal + drm_w * ((F.relu(ddrm.abs() - drm_tol) ** 2) * lm).sum(1) / lm_d
    if bass_bus is not None and orig_bass_rel is not None:
        dbas = (_bus_lu(bass_bus) - ref_pm_lu) - (orig_bass_rel.to(dev, dt).view(1, s) + bas_shift)
        l_bal = l_bal + bas_w * ((F.relu(dbas.abs() - bas_tol) ** 2) * lm).sum(1) / lm_d
    if float(qm.sum().item()) > 0.5 and float(lm.sum().item()) > 0.5:
        ad1 = float(arc_delta_max) if arc_delta_max is not None else 1.80
        ad2 = max(1.50, ad1 + 0.20)
        if premaster is not None:
            gain_w = lufs - ref_pm_lu
            l_bal = l_bal + 24.0 * (
                F.relu(((gain_w * lm).sum(1) / lm_d) - ((gain_w * qm).sum(1) / qm_d) - ad1) ** 2
            )
        if orig_crop_lufs is not None:
            tg_w = lufs - orig_crop_lufs.to(dev, dt).view(1, s)
            l_bal = l_bal + 28.0 * (
                F.relu(torch.abs(((tg_w * lm).sum(1) / lm_d) - ((tg_w * qm).sum(1) / qm_d)) - ad2)
                ** 2
            )

    pq_all, ce_all, s_cos_l = pq_s.mean(1), ce_s.mean(1), (s_cos_s * lm).sum(1) / lm_d
    w_pq = (
        2.5
        * (float(getattr(weights, "w_pq", 12.0)) if weights is not None else 12.0)
        * float(pq_weight_scale)
    )
    w_ce = float(getattr(weights, "w_ce", 1.5)) if weights is not None else 1.5
    w_era = 0.55 * (float(getattr(weights, "w_era", 4.4)) if weights is not None else 4.4)
    w_v2 = 0.55 * (float(getattr(weights, "w_v2", 2.0)) if weights is not None else 2.0)
    w_bt = (float(getattr(weights, "w_bt", 0.45)) if weights is not None else 0.45) * float(
        bt_weight_scale
    )
    w_scos = (
        float(getattr(weights, "w_scos", 0.12)) * 2.5 if weights is not None else 0.30
    ) * float(scos_weight_scale)
    w_dac = float(getattr(weights, "w_dac", 2.0)) if weights is not None else 2.0
    w_ood = (float(getattr(weights, "w_ood", 4.0)) if weights is not None else 4.0) * float(
        bt_weight_scale
    )
    ood_margin = float(getattr(weights, "ood_margin", 0.45)) if weights is not None else 0.45
    l_mr_corr = (
        float(multiref_corridor_w) * (mr_info["l_corridor_total"] * lm).sum(1) / lm_d
        if int(ref_b7.shape[0]) >= 2
        else torch.zeros(b, dtype=dt, device=dev)
    )
    l_mr_sm = (
        float(multiref_softmin_w) * (mr_info["l_softmin_total"] * lm).sum(1) / lm_d
        if int(ref_b7.shape[0]) >= 2
        else torch.zeros(b, dtype=dt, device=dev)
    )
    l_dual_geo = (
        (1.6 * ((dg_b9 + 0.60 * dg_ms5) * lm).sum(1) / lm_d + l_mr_corr + l_mr_sm)
        if int(ref_b9.shape[0]) >= 2
        else (l_mr_corr + l_mr_sm)
    )
    l_pq_t = -w_pq * pq_all
    l_ce_t = -w_ce * ce_all
    l_era_t = -w_era * era_mean
    l_v2_t = -w_v2 * v2_lcb_loud - 0.25 * v2_lcb_quiet
    l_bt_t = -w_bt * bt_all
    l_scos_t = -w_scos * s_cos_l
    l_dac_ood_t = w_dac * l_dac + w_ood * (F.relu(ood_s - ood_margin) ** 2).mean(1)
    l_perc = l_pq_t + l_ce_t + l_era_t + l_v2_t + l_bt_t + l_scos_t + l_dual_geo + l_dac_ood_t
    l_floors = (
        l_lufs
        + l_tp
        + l_plr
        + l_punch
        + l_lr
        + l_sub
        + l_cfull
        + l_cfull_q
        + l_dms
        + l_msw
        + l_g3
        + l_whis
        + l_comb
        + l_pump
        + l_nr
        + l_kp3
        + l_bal
    )
    tot = l_perc + l_floors
    kp5_b = (
        (kp5 * km).sum(1) / km.sum(1).clamp(min=1.0)
        if (kick_peaks and float(km.sum().item()) > 0.5)
        else torch.zeros(b, dtype=dt, device=dev)
    )
    return tot.mean(), {
        "tot": tot.mean(),
        "loss_perc": l_perc.mean(),
        "loss_floors": l_floors.mean(),
        "loss_dual_geo": l_dual_geo.mean(),
        "_loss_terms": {
            "physical_floors_all": l_floors.mean(),
            "audiobox_pq": l_pq_t.mean(),
            "audiobox_ce": l_ce_t.mean(),
            "diff_era": l_era_t.mean(),
            "v2_lcb": l_v2_t.mean(),
            "bt_v7": l_bt_t.mean(),
            "s_cos": l_scos_t.mean(),
            "dual_geo_b9_ms5_multiref": l_dual_geo.mean(),
            "dac_ood": l_dac_ood_t.mean(),
        },
        "_phi_raw": {
            "pq": pq_all,
            "era": era_mean,
            "v2_lcb": v2_lcb_loud,
            "bt": bt_all,
            "lufs": lu_m,
            "tgt_lufs": tgt_m,
            "plr": (plr * lm).sum(1) / lm_d,
            "punch": (pf["punch_db"] * lm).sum(1) / lm_d,
            "sub": (sub_c * lm).sum(1) / lm_d,
            "ms": (ms_r * lm).sum(1) / lm_d,
            "kp5": kp5_b,
            "dgtr": dgtr_max,
            "nr95": (nr95_s * lm).sum(1) / lm_d,
            "tp": tp.amax(dim=1),
        },
        "l_multiref_corridor": l_mr_corr.mean(),
        "l_multiref_softmin": l_mr_sm.mean(),
        "l_corr_b7": (mr_info["l_corr_b7"] * lm).sum(1).mean() / lm_d.mean(),
        "l_corr_ms5": (mr_info["l_corr_ms5"] * lm).sum(1).mean() / lm_d.mean(),
        "l_corr_lufs": (mr_info["l_corr_lufs"] * lm).sum(1).mean() / lm_d.mean(),
        "l_corr_crest": (mr_info["l_corr_crest"] * lm).sum(1).mean() / lm_d.mean(),
        "softmin_ref_weights": mr_info["softmin_weights"].detach(),
        "l_corr_b9": (dg_b9 * lm).sum(1).mean() / lm_d.mean(),
        "l_hull_b9": (z_hull * lm).sum(1).mean() / lm_d.mean(),
        "pq": pq_all.mean(),
        "ce": ce_all.mean(),
        "era": era_mean.mean(),
        "v2_lcb": v2_lcb_loud.mean(),
        "f_psy": ((f_psy_s * lm).sum(1) / lm_d).mean(),
        "f_bt": ((f_bt_s * lm).sum(1) / lm_d).mean(),
        "s_cos": s_cos_l.mean(),
        "lufs": ((lufs * lm).sum(1) / lm_d).mean(),
        "max_tp": tp.amax(),
        "min_sub": (sub_c * lm + (1.0 - lm)).amin(),
        "min_dms": min_dms,
        "min_msw": min_msw,
        "min_att": (pf["att_dec"] * lm + 9.0 * (1.0 - lm)).amin(),
        "max_whis": pf["whis_prom"].amax(),
        "max_kp5": (kp5 * km).amax(),
        "max_dgtr": dgtr_max.mean(),
        "max_dovg": dovg_max.mean(),
        "sharp": ((pf["sharp_acum"] * lm).sum(1) / lm_d).mean(),
        "punch": ((pf["punch_db"] * lm).sum(1) / lm_d).mean(),
        "floors": l_floors.mean(),
        "era_hd": ((era_subs["headroom"] * em).sum(1) / em_d).mean(),
        "era_lu": ((era_subs["loudness"] * em).sum(1) / em_d).mean(),
        "era_dyn": ((era_subs["dynamics"] * em).sum(1) / em_d).mean(),
        "era_st": ((era_subs["stereo_mono"] * em).sum(1) / em_d).mean(),
        "era_spec": ((era_subs["spectral"] * em).sum(1) / em_d).mean(),
    }
