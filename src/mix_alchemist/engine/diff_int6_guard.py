"""Analytic Differentiable Physical Safety Guard (`DiffInt6Guard`, T2-4).

Three fast (`< 5 ms/step`), exact-differentiable full-window physical safety hinges on
stereo audio `[B, S, 2, N]` (or `[S, 2, N]` / `[2, N]`):
  (a) `crackle_asym`: High-pass `> 3 kHz` (`Δ²x` after optional FFT HPF) per-channel
      log-kurtosis and frame-level crest asymmetry + frame-level peak asymmetry
      `|pk_L - pk_R| / (rms + eps)`, hinged strictly above clean-music thresholds.
  (b) `sub_clip`: Windowed peak-region 4x FFT zero-pad oversampled smooth flat-top
      detector `mean(sigmoid(35 * (|x_os| / pk - 0.96)) * exp(-40 * |Δ²x_os| / (pk + eps)))`,
      hinged above a clean-limiter baseline.
  (c) `phase_vdip`: Smooth narrowband L/R Pearson correlation across log-spaced
      STFT bands in `200-4000 Hz`, penalizing deep anti-phase V-dip holes
      `mean(ReLU(0.15 - corr_LR(f))^2)` (plus deep negative-phase term) while
      tolerating wide healthy stereo guitars.

Strictly respects `MG8_FIREWALL_PURITY` (pure PyTorch/NumPy DSP; zero held-out models).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR_DEFAULT = 44100


def _ensure_4d_stereo(x: torch.Tensor) -> torch.Tensor:
    """Coerce `[B, S, 2, N]`, `[S, 2, N]`, or `[2, N]` stereo audio to `[B, S, 2, N]`."""
    if x.ndim == 4:
        if x.shape[2] != 2:
            raise ValueError(f"Expected stereo channel dim=2 at axis 2, got shape {tuple(x.shape)}")
        return x
    if x.ndim == 3:
        if x.shape[1] != 2:
            raise ValueError(f"Expected stereo channel dim=2 at axis 1, got shape {tuple(x.shape)}")
        return x.unsqueeze(0)
    if x.ndim == 2:
        if x.shape[0] != 2:
            raise ValueError(f"Expected stereo channel dim=2 at axis 0, got shape {tuple(x.shape)}")
        return x.unsqueeze(0).unsqueeze(0)
    raise ValueError(f"Expected 2D..4D stereo audio tensor, got shape {tuple(x.shape)}")


def _smooth_abs(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact-differentiable smooth approximation to `|x|` with finite gradient at 0."""
    return torch.sqrt(x * x + eps * eps)


def _smooth_max_last(x: torch.Tensor, *, beta: float = 28.0) -> torch.Tensor:
    """Stable LogSumExp smooth max along last axis with straight-through exact peak value."""
    pk_ex = x.amax(dim=-1)
    pk_sm = (
        pk_ex
        + (1.0 / float(beta)) * torch.logsumexp(float(beta) * (x - pk_ex.unsqueeze(-1)), dim=-1)
        - math.log(max(1, int(x.shape[-1]))) / float(beta)
    )
    return pk_sm + (pk_ex - pk_sm).detach()


def _masked_temporal_pool(
    vals: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    pooling_mode: str = "cvar_p95",
    mean_w: float = 0.35,
    cvar_w: float = 0.65,
    cvar_frac: float = 0.05,
) -> torch.Tensor:
    """Pool frame tensor `[..., T]` via `0.35 * mean + 0.65 * CVaR-p95` (or pure `'mean'`)."""
    t_len = int(vals.shape[-1])
    if t_len == 0:
        return vals.new_zeros(vals.shape[:-1])
    if mask is None:
        m_mean = vals.mean(dim=-1)
        if pooling_mode == "mean" or t_len == 1:
            return m_mean
        k = max(1, int(math.ceil(float(cvar_frac) * t_len)))
        cvar = torch.topk(vals, k=k, dim=-1).values.mean(dim=-1)
        return float(mean_w) * m_mean + float(cvar_w) * cvar
    m = mask.to(device=vals.device, dtype=vals.dtype)
    denom = m.sum(dim=-1).clamp(min=1.0)
    masked_vals = vals * m
    m_mean = masked_vals.sum(dim=-1) / denom
    if pooling_mode == "mean" or t_len == 1:
        return m_mean
    # Compute top-k over active frames; inactive frames stay at 0 (or -inf when needed).
    k_max = max(1, int(math.ceil(float(cvar_frac) * t_len)))
    n_act = m.sum(dim=-1)
    k_eff = torch.clamp(torch.ceil(float(cvar_frac) * n_act), min=1.0, max=float(k_max))
    top_v = torch.topk(masked_vals, k=k_max, dim=-1).values
    ranks = torch.arange(k_max, device=vals.device, dtype=vals.dtype)
    sel = (ranks.unsqueeze(0) < k_eff.unsqueeze(-1)).to(vals.dtype)
    cvar = (top_v * sel).sum(dim=-1) / sel.sum(dim=-1).clamp(min=1.0)
    return float(mean_w) * m_mean + float(cvar_w) * cvar


def _masked_mean_bs(
    vals_bs: torch.Tensor,
    loud_mask: torch.Tensor | None = None,
    active_mask_bs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute masked mean over `[B, S]` windows returning a scalar tensor."""
    b, s = int(vals_bs.shape[0]), int(vals_bs.shape[1])
    w = torch.ones((b, s), dtype=vals_bs.dtype, device=vals_bs.device)
    if loud_mask is not None:
        lm = loud_mask.to(device=vals_bs.device, dtype=vals_bs.dtype)
        if lm.ndim == 1 and int(lm.numel()) == s:
            w = w * lm.view(1, s)
        elif lm.shape == (b, s):
            w = w * lm
    if active_mask_bs is not None:
        w = w * active_mask_bs.to(device=vals_bs.device, dtype=vals_bs.dtype)
    denom = w.sum()
    return torch.where(
        denom > 1e-6, (vals_bs * w).sum() / denom.clamp(min=1e-6), vals_bs.new_zeros(())
    )


@dataclass(frozen=True)
class Int6GuardConfig:
    """Calibrated clean-music thresholds & weights for `DiffInt6Guard`."""

    # Activity gate
    min_active_rms: float = 1e-3
    min_active_peak: float = 0.04

    # (a) Asymmetric L/R >3 kHz crackle proxy
    crackle_frame_samples: int = 2048
    crackle_kurt_asym_thr: float = 0.65  # |log1p(kurt_L) - log1p(kurt_R)|
    crackle_crest_asym_thr: float = 2.60  # |crest_d2_L - crest_d2_R| on active frames
    crackle_pk_asym_thr: float = 2.25  # |pk_L - pk_R| / (rms + eps) per frame
    w_crackle_kurt: float = 3.0
    w_crackle_crest: float = 0.25
    w_crackle_pk: float = 0.60
    w_crackle_asym: float = 1.0

    # (b) 4x-OS sub-ceiling flat-top clipping proxy
    os_frame_samples: int = 512
    os_topk_frames: int = 8
    os_factor: int = 4
    sub_clip_sigmoid_k: float = 35.0
    sub_clip_ratio_thr: float = 0.96
    sub_clip_curv_k: float = 40.0
    sub_clip_base_thr: float = 0.004  # Tightened clean limiter baseline flat-top rate
    w_sub_clip: float = 40.0

    # (b2) L/R near-peak pinning asymmetry hinge (|nr92_L - nr92_R|)
    asym_pin_sigmoid_k: float = 35.0
    asym_pin_ratio_thr: float = 0.92
    asym_pin_thr: float = 0.0015
    w_asym_pin: float = 400.0

    # (c) 200-4000 Hz narrowband phase V-dip hole proxy (250-500 ms sub-windows)
    vdip_f_lo_hz: float = 200.0
    vdip_f_hi_hz: float = 4000.0
    vdip_n_bands: int = 16
    vdip_n_fft: int = 4096
    vdip_hop: int = 2048
    vdip_win_s: float = 0.48  # ~480 ms sub-windows (inside 250-500 ms)
    vdip_corr_thr: float = 0.15  # Spec threshold: ReLU(0.15 - corr_LR(f))^2
    vdip_shallow_dz: float = 0.04  # Clean wide-guitar finite-window variance deadzone
    vdip_deep_corr_thr: float = -0.26  # Extra steepness strictly for anti-phase holes
    vdip_band_rel_pwr: float = 0.005  # Ignore silent narrowbands (<0.5% of avg band pwr)
    w_vdip_shallow: float = 0.35
    w_vdip_deep: float = 16.0
    w_phase_vdip: float = 1.5

    # (d) Bass-dominant upper-mid surge hinge (1.2-5 kHz vs 35-220 Hz excess)
    um_surge_sub_lo_hz: float = 35.0
    um_surge_sub_hi_hz: float = 220.0
    um_surge_lo_hz: float = 1200.0
    um_surge_hi_hz: float = 5000.0
    um_surge_bass_share_thr: float = 0.55
    um_surge_thr_db: float = -7.0
    w_um_surge: float = 0.20

    # Temporal pooling mode ("cvar_p95" blends 0.35*mean + 0.65*top-5% CVaR; "mean" is pure mean)
    pooling_mode: str = "cvar_p95"

    # Global calibrated multiplier (~2-5% grad share when violated, <0.05 on clean audio)
    guard_scale: float = 1.0


def _build_log_band_matrix(
    sr: int,
    n_fft: int,
    f_lo_hz: float,
    f_hi_hz: float,
    n_bands: int,
) -> np.ndarray:
    """Construct `[n_bands, n_fft // 2 + 1]` triangular log-spaced narrowband filterbank."""
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr)).astype(np.float64)
    nyq = 0.49 * float(sr)
    hi = min(float(f_hi_hz), nyq)
    lo = min(float(f_lo_hz), hi * 0.5)
    edges = np.geomspace(lo, hi, n_bands + 2)
    w = np.zeros((n_bands, freqs.shape[0]), dtype=np.float32)
    for b in range(n_bands):
        e0, e1, e2 = float(edges[b]), float(edges[b + 1]), float(edges[b + 2])
        up = (freqs - e0) / max(e1 - e0, 1e-6)
        dn = (e2 - freqs) / max(e2 - e1, 1e-6)
        row = np.clip(np.minimum(up, dn), 0.0, 1.0)
        if float(row.sum()) < 1e-6:
            idx = int(np.argmin(np.abs(freqs - e1)))
            row[idx] = 1.0
        w[b] = row.astype(np.float32)
    return w


class DiffInt6Guard(nn.Module):
    """Analytic differentiable physical safety guard (`crackle_asym`, `sub_clip`, `phase_vdip`)."""

    def __init__(
        self,
        *,
        sr: int = SR_DEFAULT,
        cfg: Int6GuardConfig | None = None,
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.cfg = cfg if cfg is not None else Int6GuardConfig()
        n_fft = int(self.cfg.vdip_n_fft)
        if self.sr <= 28000 and n_fft > 2048:
            n_fft = 2048
        self._n_fft = n_fft
        self._hop = max(256, min(int(self.cfg.vdip_hop), n_fft // 2))
        self.register_buffer(
            "_stft_win",
            torch.hann_window(self._n_fft, periodic=True, dtype=torch.float32),
            persistent=False,
        )
        w_nb = _build_log_band_matrix(
            sr=self.sr,
            n_fft=self._n_fft,
            f_lo_hz=self.cfg.vdip_f_lo_hz,
            f_hi_hz=self.cfg.vdip_f_hi_hz,
            n_bands=self.cfg.vdip_n_bands,
        )
        self.register_buffer("_w_nb", torch.from_numpy(w_nb), persistent=False)
        freqs = np.fft.rfftfreq(self._n_fft, d=1.0 / float(self.sr))
        m_sub = (
            (freqs >= self.cfg.um_surge_sub_lo_hz) & (freqs <= self.cfg.um_surge_sub_hi_hz)
        ).astype(np.float32)
        m_um = (
            (freqs >= self.cfg.um_surge_lo_hz)
            & (freqs <= min(self.cfg.um_surge_hi_hz, 0.49 * float(self.sr)))
        ).astype(np.float32)
        self.register_buffer("_m_sub", torch.from_numpy(m_sub), persistent=False)
        self.register_buffer("_m_um", torch.from_numpy(m_um), persistent=False)

    def _loss_crackle_asym(self, x_flat: torch.Tensor) -> torch.Tensor:
        """(a) Asymmetric L/R `> 3 kHz` crackle proxy via `Δ²x` kurtosis/crest + frame peak asym."""
        cfg = self.cfg
        bs, _c, n = x_flat.shape
        eps = 1e-7
        if n < 16:
            return x_flat.new_zeros((bs,))

        # 2nd-order finite diff strongly passes >3 kHz (exact 3-sample locality, zero ringing).
        d2 = x_flat[:, :, 2:] - 2.0 * x_flat[:, :, 1:-1] + x_flat[:, :, :-2]
        n_d2 = int(d2.shape[-1])
        win_f = min(int(cfg.crackle_frame_samples), n_d2)
        n_fr = max(1, n_d2 // win_f)
        d2_fr = d2[:, :, : n_fr * win_f].reshape(bs, 2, n_fr, win_f)

        # Frame-level HF activity mask (ignores silent gaps so noise floor never triggers).
        d2_rms_fr = torch.sqrt((d2_fr * d2_fr).mean(dim=-1) + eps * eps)
        d2_rms_ref = d2_rms_fr.amax(dim=(-2, -1), keepdim=True).detach().clamp(min=1e-5)
        hf_act = (d2_rms_fr.amax(dim=1) > 0.05 * d2_rms_ref.squeeze(-1)).to(x_flat.dtype)
        # Require both channels to have tiny HF presence only? No, single-channel crackle MUST fire!

        # Per-channel normalized 4th moment (kurtosis) of Δ²x per frame -> log1p asymmetry
        u = d2_fr / (d2_rms_fr.unsqueeze(-1) + 1e-6)
        u2 = u * u
        kurt_fr = (u2 * u2).mean(dim=-1).clamp(min=1.0, max=1e6)
        kurt_asym_fr = _smooth_abs(
            torch.log1p(kurt_fr[:, 0]) - torch.log1p(kurt_fr[:, 1]), eps=1e-4
        )
        l_kurt = _masked_temporal_pool(
            F.relu(kurt_asym_fr - cfg.crackle_kurt_asym_thr) ** 2,
            hf_act,
            pooling_mode=cfg.pooling_mode,
        )

        # Per-channel Δ²x crest factor asymmetry per frame (scale-invariant -> tolerates panned instruments)
        pk_d2_fr = _smooth_max_last(_smooth_abs(d2_fr, eps=1e-6), beta=24.0)
        crest_d2_fr = pk_d2_fr / (d2_rms_fr + 1e-6)
        crest_asym_fr = _smooth_abs(crest_d2_fr[:, 0] - crest_d2_fr[:, 1], eps=1e-4)
        l_crest = _masked_temporal_pool(
            F.relu(crest_asym_fr - cfg.crackle_crest_asym_thr) ** 2,
            hf_act,
            pooling_mode=cfg.pooling_mode,
        )

        # Raw waveform frame-level peak asymmetry |pk_L - pk_R| / (rms + eps)
        win_x = min(int(cfg.crackle_frame_samples), n)
        n_fx = max(1, n // win_x)
        x_fr = x_flat[:, :, : n_fx * win_x].reshape(bs, 2, n_fx, win_x)
        x_rms_fr = torch.sqrt((x_fr * x_fr).mean(dim=(1, 3)) + eps * eps)
        x_act = (x_rms_fr > cfg.min_active_rms).to(x_flat.dtype)
        pk_x_fr = _smooth_max_last(_smooth_abs(x_fr, eps=1e-6), beta=28.0)
        pk_asym_fr = _smooth_abs(pk_x_fr[:, 0] - pk_x_fr[:, 1], eps=1e-5) / (x_rms_fr + 1e-5)
        l_pk = _masked_temporal_pool(
            F.relu(pk_asym_fr - cfg.crackle_pk_asym_thr) ** 2,
            x_act,
            pooling_mode=cfg.pooling_mode,
        )

        return cfg.w_crackle_asym * (
            cfg.w_crackle_kurt * l_kurt + cfg.w_crackle_crest * l_crest + cfg.w_crackle_pk * l_pk
        )

    def _loss_sub_clip(self, x_flat: torch.Tensor) -> torch.Tensor:
        """(b) Windowed peak-region 4x FFT zero-pad oversampled smooth flat-top clipping proxy."""
        cfg = self.cfg
        bs, _c, n = x_flat.shape
        eps = 1e-6
        if n < 32:
            return x_flat.new_zeros((bs,))

        # Detached per-channel peak prevents perverse incentives to spike peaks AND catches L-only/R-only pinning.
        ch_pk = x_flat.detach().abs().amax(dim=-1).clamp(min=cfg.min_active_peak)  # [BS, 2]
        win_l = min(int(cfg.os_frame_samples), n)
        if n >= win_l * 2:
            hop = win_l // 2
            n_fr = (n - win_l) // hop + 1
            frames = x_flat.unfold(dimension=-1, size=win_l, step=hop)  # [BS, 2, n_fr, win_l]
        else:
            n_fr = 1
            frames = x_flat.unsqueeze(2)
            win_l = int(frames.shape[-1])

        k_sel = min(int(cfg.os_topk_frames), n_fr)
        fr_pk = frames.detach().abs().amax(dim=-1)  # [BS, 2, n_fr]
        top_idx = torch.topk(fr_pk, k=k_sel, dim=-1).indices  # [BS, 2, k_sel]
        gather_idx = top_idx.unsqueeze(-1).expand(-1, -1, -1, win_l)
        sel = torch.gather(frames, dim=2, index=gather_idx)  # [BS, 2, k_sel, win_l]

        # Exact 4x FFT zero-pad oversampling of selected peak regions
        os_f = int(cfg.os_factor)
        n_os = win_l * os_f
        spec = torch.fft.rfft(sel.reshape(-1, win_l), dim=-1)
        f_os = n_os // 2 + 1
        spec_pad = F.pad(spec, (0, f_os - spec.shape[-1]))
        x_os = torch.fft.irfft(spec_pad, n=n_os, dim=-1) * float(os_f)
        x_os = x_os.reshape(bs, 2, k_sel, n_os)

        # Crop outer 1/8 on each side when possible to eliminate circular FFT edge wrap
        margin = n_os // 8 if n_os >= 64 else 0
        x_in = x_os[:, :, :, margin:-margin] if margin > 0 and n_os - 2 * margin >= 16 else x_os

        pk_b = ch_pk.view(bs, 2, 1, 1)
        d2_os = x_in[:, :, :, 2:] - 2.0 * x_in[:, :, :, 1:-1] + x_in[:, :, :, :-2]
        abs_mid = _smooth_abs(x_in[:, :, :, 1:-1], eps=eps)
        abs_d2 = _smooth_abs(d2_os, eps=eps)

        near_ceil = torch.sigmoid(
            cfg.sub_clip_sigmoid_k * (abs_mid / (pk_b + eps) - cfg.sub_clip_ratio_thr)
        )
        is_flat = torch.exp(-cfg.sub_clip_curv_k * (abs_d2 / (pk_b + eps)))
        flat_fr = (near_ceil * is_flat).mean(dim=-1).reshape(bs, 2 * k_sel)
        flat_rate = _masked_temporal_pool(flat_fr, pooling_mode=cfg.pooling_mode)
        return cfg.w_sub_clip * (F.relu(flat_rate - cfg.sub_clip_base_thr) ** 2)

    def _loss_asym_pin(self, x_flat: torch.Tensor) -> torch.Tensor:
        """(b2) L/R near-peak pinning asymmetry hinge `|nr92_L - nr92_R|`."""
        cfg = self.cfg
        bs, _c, n = x_flat.shape
        eps = 1e-6
        if n < 32:
            return x_flat.new_zeros((bs,))
        ch_pk = x_flat.detach().abs().amax(dim=-1).clamp(min=cfg.min_active_peak)
        nr92 = torch.sigmoid(
            cfg.asym_pin_sigmoid_k
            * (_smooth_abs(x_flat, eps=eps) / (ch_pk.unsqueeze(-1) + eps) - cfg.asym_pin_ratio_thr)
        ).mean(dim=-1)  # [BS, 2]
        asym = _smooth_abs(nr92[:, 0] - nr92[:, 1], eps=eps)
        return cfg.w_asym_pin * (F.relu(asym - cfg.asym_pin_thr) ** 2)

    def _pool_sub_windows(self, feat_bt: torch.Tensor, sub_fr: int) -> torch.Tensor:
        """Pool `[BS, ..., T]` frame statistics into overlapping `250-500 ms` sub-windows `[BS, n_sub, ...]`."""
        t_len = int(feat_bt.shape[-1])
        if t_len <= sub_fr or sub_fr <= 1:
            return feat_bt.mean(dim=-1, keepdim=True).transpose(-2, -1)
        step = max(1, sub_fr // 2)
        # feat_bt: [BS, D, T] -> unfold -> [BS, D, n_sub, sub_fr] -> mean -> [BS, n_sub, D]
        return feat_bt.unfold(dimension=-1, size=sub_fr, step=step).mean(dim=-1).transpose(1, 2)

    def _loss_vdip_and_um_surge(self, x_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(c) Short-window `200-4000 Hz` phase V-dip hole + (d) bass-dominant `1.2-5 kHz` upper-mid surge."""
        cfg = self.cfg
        bs, _c, n = x_flat.shape
        if n < 256:
            z = x_flat.new_zeros((bs,))
            return z, z

        n_fft = self._n_fft
        hop = self._hop
        win = self._stft_win.to(device=x_flat.device, dtype=x_flat.dtype)
        w_nb = self._w_nb.to(device=x_flat.device, dtype=x_flat.dtype)
        m_sub = self._m_sub.to(device=x_flat.device, dtype=x_flat.dtype)
        m_um = self._m_um.to(device=x_flat.device, dtype=x_flat.dtype)
        # Pad short test buffers with zeros for valid STFT without altering bin spacing
        x_stft = F.pad(x_flat, (0, n_fft - n)) if n < n_fft else x_flat

        Z = torch.stft(
            x_stft.reshape(bs * 2, x_stft.shape[-1]),
            n_fft=n_fft,
            hop_length=hop,
            win_length=n_fft,
            window=win,
            center=True,
            return_complex=True,
        ).reshape(bs, 2, n_fft // 2 + 1, -1)
        zl, zr = Z[:, 0], Z[:, 1]
        pl_ft = zl.real * zl.real + zl.imag * zl.imag
        pr_ft = zr.real * zr.real + zr.imag * zr.imag
        cr_ft = zl.real * zr.real + zl.imag * zr.imag

        # Sub-window length calibrated to 250-500 ms (default ~370 ms)
        sub_fr = max(1, int(round(cfg.vdip_win_s * float(self.sr) / float(hop))))

        # (c) Narrowband L/R correlation per 250-500 ms sub-window
        pl_nb = torch.einsum("bft,nf->bnt", pl_ft, w_nb)
        pr_nb = torch.einsum("bft,nf->bnt", pr_ft, w_nb)
        cr_nb = torch.einsum("bft,nf->bnt", cr_ft, w_nb)
        pl_s = self._pool_sub_windows(pl_nb, sub_fr)
        pr_s = self._pool_sub_windows(pr_nb, sub_fr)
        cr_s = self._pool_sub_windows(cr_nb, sub_fr)
        corr_b = torch.clamp(cr_s / torch.sqrt((pl_s * pr_s).clamp(min=1e-18)), -1.0, 1.0)

        # Detached relative band energy mask prevents hiding anti-phase dips by zeroing quiet bands.
        pwr_b = 0.5 * (pl_s + pr_s)
        pwr_ref = pwr_b.detach().mean(dim=(-2, -1), keepdim=True).clamp(min=1e-14)
        band_act = (pwr_b.detach() >= cfg.vdip_band_rel_pwr * pwr_ref).to(x_flat.dtype)
        sub_denom = band_act.sum(dim=-1).clamp(min=1.0)
        shallow_sub = F.relu(
            (((F.relu(cfg.vdip_corr_thr - corr_b) ** 2) * band_act).sum(dim=-1) / sub_denom)
            - cfg.vdip_shallow_dz
        )
        deep_sub = ((F.relu(cfg.vdip_deep_corr_thr - corr_b) ** 2) * band_act).sum(
            dim=-1
        ) / sub_denom
        sub_vdip = cfg.w_vdip_shallow * shallow_sub + cfg.w_vdip_deep * deep_sub
        sub_act = (band_act.sum(dim=-1) > 0.5).to(x_flat.dtype)
        vdip_pool = _masked_temporal_pool(sub_vdip, sub_act, pooling_mode=cfg.pooling_mode)
        vdip_peak = (sub_vdip * sub_act).amax(dim=-1)
        l_vdip = cfg.w_phase_vdip * (
            vdip_pool if cfg.pooling_mode == "mean" else (0.75 * vdip_pool + 0.25 * vdip_peak)
        )

        # (d) Bass-dominant upper-mid surge hinge (1.2-5 kHz vs 35-220 Hz excess)
        ptot_ft = 0.5 * (pl_ft + pr_ft)
        p_sub_ft = (ptot_ft * m_sub.view(1, -1, 1)).sum(dim=1, keepdim=True)
        p_um_ft = (ptot_ft * m_um.view(1, -1, 1)).sum(dim=1, keepdim=True)
        p_all_ft = ptot_ft.sum(dim=1, keepdim=True)
        b_feats = self._pool_sub_windows(torch.cat([p_sub_ft, p_um_ft, p_all_ft], dim=1), sub_fr)
        ps, pu, pa = b_feats[..., 0], b_feats[..., 1], b_feats[..., 2]
        bass_share = ps.detach() / pa.detach().clamp(min=1e-12)
        bass_dom = (bass_share > cfg.um_surge_bass_share_thr).to(x_flat.dtype)
        um_vs_sub_db = 10.0 * torch.log10((pu + 1e-12) / (ps + 1e-12))
        l_um_surge = cfg.w_um_surge * (
            ((F.relu(um_vs_sub_db - cfg.um_surge_thr_db) ** 2) * bass_dom).sum(dim=-1)
            / bass_dom.sum(dim=-1).clamp(min=1.0)
        )
        return l_vdip, l_um_surge

    def forward(
        self,
        x: torch.Tensor,
        *,
        loud_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute `(total_loss, {"crackle_asym": ..., "sub_clip": ..., "asym_pin": ..., "phase_vdip": ..., "upper_mid_surge": ...})`."""
        x4 = _ensure_4d_stereo(x)
        b, s, c, n = x4.shape
        x_flat = x4.reshape(b * s, c, n)

        rms_bs = torch.sqrt((x_flat * x_flat).mean(dim=(-2, -1)) + 1e-12).reshape(b, s)
        act_bs = (rms_bs >= self.cfg.min_active_rms).to(x4.dtype)
        sc = float(self.cfg.guard_scale)

        l_crackle_bs = self._loss_crackle_asym(x_flat).reshape(b, s)
        l_subclip_bs = self._loss_sub_clip(x_flat).reshape(b, s)
        l_asympin_bs = self._loss_asym_pin(x_flat).reshape(b, s)
        l_vdip_raw, l_umsurge_raw = self._loss_vdip_and_um_surge(x_flat)
        l_vdip_bs = l_vdip_raw.reshape(b, s)
        l_umsurge_bs = l_umsurge_raw.reshape(b, s)

        crackle = sc * _masked_mean_bs(l_crackle_bs, loud_mask=loud_mask, active_mask_bs=act_bs)
        sub_clip = sc * _masked_mean_bs(l_subclip_bs, loud_mask=loud_mask, active_mask_bs=act_bs)
        asym_pin = sc * _masked_mean_bs(l_asympin_bs, loud_mask=loud_mask, active_mask_bs=act_bs)
        phase_vdip = sc * _masked_mean_bs(l_vdip_bs, loud_mask=loud_mask, active_mask_bs=act_bs)
        upper_mid_surge = sc * _masked_mean_bs(
            l_umsurge_bs, loud_mask=loud_mask, active_mask_bs=act_bs
        )
        total = crackle + sub_clip + asym_pin + phase_vdip + upper_mid_surge
        return total, {
            "crackle_asym": crackle,
            "sub_clip": sub_clip,
            "asym_pin": asym_pin,
            "phase_vdip": phase_vdip,
            "upper_mid_surge": upper_mid_surge,
        }
