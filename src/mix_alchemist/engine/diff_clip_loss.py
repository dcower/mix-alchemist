"""Differentiable Distortion/Clipping Proxy & Drum-Kit Internal Balance Prior.

Provides two fast (`< 3 ms/step`), pure-PyTorch differentiable regularizers wired into
`DiffJudge`:
  1. `DiffClipDistortionLoss`:
     - (a) L/R peak asymmetry, half-wave DC/peak asymmetry, and single-channel HF
       2nd-difference impulse asymmetry proxy for `asymmetric_lr_crackle`.
     - (b) `<200 Hz` fundamental vs `200-1000 Hz` harmonic THD + low-band knee
       2nd-derivative kurtosis excess proxy for `bass_saturation` above a reference corridor.
  2. `DiffDrumKitBalancePrior`:
     - Soft Huber corridor penalty keeping `snare_vs_kick`, `oh_cym_vs_shells`, and
       `room_vs_dry` within realistic studio drum-kit ratios whenever drum leaf stems
       are passed, preventing room-boom or cymbal-sparkle runaways.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR_DEFAULT = 44100


def _ensure_4d_stereo(x: torch.Tensor) -> torch.Tensor:
    """Coerce `[N]`, `[C, N]`, `[S, C, N]`, or `[B, S, C, N]` tensor to `[B, S, C, N]`."""
    if x.ndim == 4:
        return x
    if x.ndim == 3:
        return x.unsqueeze(0)
    if x.ndim == 2:
        return x.unsqueeze(0).unsqueeze(0)
    if x.ndim == 1:
        return x.view(1, 1, 1, -1)
    raise ValueError(f"Expected 1D..4D audio tensor, got shape {tuple(x.shape)}")


def _block_max_last(x: torch.Tensor, block: int = 256) -> torch.Tensor:
    """Reduce last dimension by `block` via exact `max_pool1d` so `logsumexp` stays `<0.5 ms`."""
    n = int(x.shape[-1])
    if n <= block * 2:
        return x
    lead = x.shape[:-1]
    flat = x.reshape(-1, 1, n)
    rem = n % block
    if rem:
        flat = F.pad(flat, (0, block - rem), value=float("-inf"))
    pooled = F.max_pool1d(flat, kernel_size=block, stride=block).squeeze(1)
    return pooled.reshape(*lead, -1)


def _smooth_peak(x: torch.Tensor, *, beta: float = 32.0, dim: int = -1) -> torch.Tensor:
    """Smooth differentiable upper peak surrogate with exact peak value via straight-through."""
    ax = x.abs()
    if dim == -1 or dim == x.ndim - 1:
        ax_r = _block_max_last(ax)
        d_eff = -1
    else:
        ax_r = ax
        d_eff = dim
    pk_ex = ax_r.amax(dim=d_eff)
    pk_sm = (
        pk_ex
        + (1.0 / float(beta))
        * torch.logsumexp(float(beta) * (ax_r - pk_ex.unsqueeze(d_eff)), dim=d_eff)
        - math.log(max(1, int(ax_r.shape[d_eff]))) / float(beta)
    )
    return pk_sm + (pk_ex - pk_sm).detach()


def _smooth_pos_peak(x: torch.Tensor, *, beta: float = 32.0, dim: int = -1) -> torch.Tensor:
    """Smooth differentiable peak of positive half-wave `relu(x)` (pools before `relu` for `<1 ms`)."""
    if dim == -1 or dim == x.ndim - 1:
        pos_r = F.relu(_block_max_last(x))
        d_eff = -1
    else:
        pos_r = F.relu(x)
        d_eff = dim
    pk_ex = pos_r.amax(dim=d_eff)
    pk_sm = (
        pk_ex
        + (1.0 / float(beta))
        * torch.logsumexp(float(beta) * (pos_r - pk_ex.unsqueeze(d_eff)), dim=d_eff)
        - math.log(max(1, int(pos_r.shape[d_eff]))) / float(beta)
    )
    return pk_sm + (pk_ex - pk_sm).detach()


def _masked_mean_bs(
    vals_bs: torch.Tensor,
    loud_mask: torch.Tensor | None = None,
    active_mask_bs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute masked mean over `[B, S]` windows returning `[B]`."""
    b, s = int(vals_bs.shape[0]), int(vals_bs.shape[1])
    w = torch.ones((b, s), dtype=vals_bs.dtype, device=vals_bs.device)
    if loud_mask is not None and int(loud_mask.numel()) == s:
        w = w * loud_mask.to(device=vals_bs.device, dtype=vals_bs.dtype).view(1, s)
    if active_mask_bs is not None:
        w = w * active_mask_bs.to(device=vals_bs.device, dtype=vals_bs.dtype)
    denom = w.sum(dim=1)
    safe_denom = denom.clamp(min=1e-6)
    return torch.where(denom > 1e-6, (vals_bs * w).sum(dim=1) / safe_denom, torch.zeros_like(denom))


@dataclass(frozen=True)
class ClipDistortionConfig:
    """Calibrated corridor thresholds & weights for `DiffClipDistortionLoss`."""

    max_lr_peak_asym_db: float = 1.50
    max_halfwave_asym_ratio: float = 0.12
    max_dc_offset_ratio: float = 0.05
    max_lr_d2_asym_db: float = 2.80
    bass_thd_ratio_max_mix: float = 1.65
    bass_thd_ratio_max_stem: float = 2.35
    bass_thd_knee_thresh: float = 0.35
    bass_d2_kurt_max: float = 5.80
    bass_fund_lo_hz: float = 30.0
    bass_fund_hi_hz: float = 200.0
    bass_harm_hi_hz: float = 1000.0
    bass_knee_lp_hz: float = 2200.0
    min_active_peak_lin: float = 0.03
    w_lr_peak_asym: float = 8.0
    w_halfwave_asym: float = 45.0
    w_dc_asym: float = 40.0
    w_lr_d2_asym: float = 3.5
    w_bass_thd: float = 8.0
    w_bass_kurt: float = 1.5
    pooling_mode: str = "cvar_p95"
    frame_ms: float = 50.0


def _frame_cvar_pool(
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
        return float(mean_w) * m_mean + float(cvar_w) * torch.topk(vals, k=k, dim=-1).values.mean(
            dim=-1
        )
    m = mask.to(device=vals.device, dtype=vals.dtype)
    masked_vals = vals * m
    m_mean = masked_vals.sum(dim=-1) / m.sum(dim=-1).clamp(min=1.0)
    if pooling_mode == "mean" or t_len == 1:
        return m_mean
    k_max = max(1, int(math.ceil(float(cvar_frac) * t_len)))
    k_eff = torch.clamp(torch.ceil(float(cvar_frac) * m.sum(dim=-1)), min=1.0, max=float(k_max))
    top_v = torch.topk(masked_vals, k=k_max, dim=-1).values
    ranks = torch.arange(k_max, device=vals.device, dtype=vals.dtype)
    sel = (ranks.view(*([1] * (top_v.ndim - 1)), k_max) < k_eff.unsqueeze(-1)).to(vals.dtype)
    cvar = (top_v * sel).sum(dim=-1) / sel.sum(dim=-1).clamp(min=1.0)
    return float(mean_w) * m_mean + float(cvar_w) * cvar


def measure_ref_bass_thd_corridor(
    ref_audio: np.ndarray,
    sr: int = SR_DEFAULT,
    *,
    fund_lo_hz: float = 30.0,
    fund_hi_hz: float = 200.0,
    harm_hi_hz: float = 1000.0,
) -> dict[str, float]:
    """Measure reference `<200 Hz` harmonic ratio & low-band 2nd-diff kurtosis for corridor calibration."""
    arr = np.asarray(ref_audio, dtype=np.float32)
    if arr.ndim == 2:
        mono = 0.5 * (arr[:, 0] + arr[:, 1]) if arr.shape[1] == 2 else 0.5 * (arr[0] + arr[1])
    else:
        mono = arr.reshape(-1)
    n = int(len(mono))
    if n < 64:
        return {"ref_bass_thd_ratio": 1.15, "ref_bass_d2_kurt": 5.5}
    x = mono[: min(n, 4 * int(sr))].astype(np.float64)
    spec = np.fft.rfft(x)
    pwr = spec.real * spec.real + spec.imag * spec.imag
    freqs = np.fft.rfftfreq(len(x), d=1.0 / float(sr))
    p_fund = float(np.sum(pwr[(freqs >= fund_lo_hz) & (freqs < fund_hi_hz)]))
    p_harm = float(np.sum(pwr[(freqs >= fund_hi_hz) & (freqs < harm_hi_hz)]))
    thd_ratio = math.sqrt(max(p_harm, 0.0) / max(p_fund, 1e-18))

    # Low-pass <1 kHz to measure bass-band waveform knee kurtosis cleanly
    lp_spec = spec * (freqs <= harm_hi_hz)
    y_lp = np.fft.irfft(lp_spec, n=len(x))
    d2 = y_lp[2:] - 2.0 * y_lp[1:-1] + y_lp[:-2]
    m2 = float(np.mean(d2 * d2)) + 1e-18
    m4 = float(np.mean((d2 * d2) ** 2))
    kurt = m4 / (m2 * m2)
    return {
        "ref_bass_thd_ratio": round(float(np.clip(thd_ratio, 0.25, 2.50)), 4),
        "ref_bass_d2_kurt": round(float(np.clip(kurt, 2.0, 12.0)), 4),
    }


class DiffClipDistortionLoss(nn.Module):
    """Fast (`<3 ms/step`) differentiable proxy for `asymmetric_lr_crackle` & `bass_saturation`."""

    def __init__(
        self,
        *,
        sr: int = SR_DEFAULT,
        cfg: ClipDistortionConfig | None = None,
        ref_bass_thd_max: float | None = None,
        ref_bass_kurt_max: float | None = None,
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.cfg = cfg if cfg is not None else ClipDistortionConfig()
        self.ref_bass_thd_max = (
            float(ref_bass_thd_max)
            if ref_bass_thd_max is not None
            else float(self.cfg.bass_thd_ratio_max_mix)
        )
        self.ref_bass_kurt_max = (
            float(ref_bass_kurt_max)
            if ref_bass_kurt_max is not None
            else float(self.cfg.bass_d2_kurt_max)
        )
        self._fft_cache: dict[
            tuple[int, int, torch.device, torch.dtype],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        # 5-tap anti-aliasing FIR lowpass before 4x decimation (suppresses HF aliasing in <0.1 ms)
        h_aa = np.array([0.0625, 0.25, 0.375, 0.25, 0.0625], dtype=np.float32)
        self.register_buffer("_aa_kern4", torch.from_numpy(h_aa).view(1, 1, -1))

    def set_ref_corridor(
        self,
        *,
        ref_bass_thd_max: float | None = None,
        ref_bass_kurt_max: float | None = None,
    ) -> None:
        """Update reference `<200 Hz` harmonic THD & knee kurtosis corridor ceilings."""
        if ref_bass_thd_max is not None and math.isfinite(float(ref_bass_thd_max)):
            self.ref_bass_thd_max = max(0.35, float(ref_bass_thd_max))
        if ref_bass_kurt_max is not None and math.isfinite(float(ref_bass_kurt_max)):
            self.ref_bass_kurt_max = max(3.5, float(ref_bass_kurt_max))

    def _get_freq_masks(
        self, ny: int, sr_eff: float, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (int(ny), int(round(sr_eff)), device, dtype)
        cached = self._fft_cache.get(key)
        if cached is not None:
            return cached
        freqs = torch.fft.rfftfreq(int(ny), d=1.0 / float(sr_eff), device=device, dtype=dtype)
        m_fund = ((freqs >= self.cfg.bass_fund_lo_hz) & (freqs < self.cfg.bass_fund_hi_hz)).to(
            dtype
        )
        m_harm = ((freqs >= self.cfg.bass_fund_hi_hz) & (freqs < self.cfg.bass_harm_hi_hz)).to(
            dtype
        )
        m_tot = ((freqs >= 20.0) & (freqs <= min(0.45 * sr_eff, 5000.0))).to(dtype)
        lp_hi = min(float(self.cfg.bass_knee_lp_hz), 0.42 * sr_eff)
        m_lp = torch.clamp(1.0 - (freqs - lp_hi) / 250.0, 0.0, 1.0)
        m_lp = 0.5 - 0.5 * torch.cos(math.pi * m_lp)
        res = (m_fund, m_harm, m_tot, m_lp)
        if len(self._fft_cache) > 16:
            self._fft_cache.clear()
        self._fft_cache[key] = res
        return res

    def _compute_bass_thd_terms(
        self,
        sig_bsn: torch.Tensor,
        *,
        thd_ceiling: float,
        kurt_ceiling: float,
        require_bass_share: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `[B, S]` `<200 Hz` harmonic THD ratio & low-band 2nd-diff kurtosis across the full window."""
        b, s, n = int(sig_bsn.shape[0]), int(sig_bsn.shape[1]), int(sig_bsn.shape[2])
        # Zero-copy strided full-window segments + zero-alloc 5-tap binomial AA FIR + 4x decimation (<1.5 ms)
        decim = 4 if (self.sr >= 32000 and n >= 1024) else 1
        n_fft_tgt = 512
        seg_body = n_fft_tgt * decim
        seg_raw = seg_body + 4
        if decim > 1 and n >= seg_raw * 2:
            n_segs_tgt = min(3, n // seg_raw)
            step_seg = max(seg_raw, (n - seg_raw) // max(1, n_segs_tgt - 1))
            unfolded = sig_bsn.unfold(
                -1, seg_raw, step_seg
            )  # [B, S, n_segs, seg_raw] zero-copy view
            n_segs = int(unfolded.shape[2])
            x_seg = unfolded.reshape(b * s, n_segs, seg_raw)
            y_fr = (
                0.0625 * (x_seg[..., 0:seg_body:4] + x_seg[..., 4 : seg_body + 4 : 4])
                + 0.25 * (x_seg[..., 1 : seg_body + 1 : 4] + x_seg[..., 3 : seg_body + 3 : 4])
                + 0.375 * x_seg[..., 2 : seg_body + 2 : 4]
            )
            sr_eff = float(self.sr) / float(decim)
            n_fft = int(y_fr.shape[-1])
            spec_fr = torch.fft.rfft(y_fr, dim=-1)
            pwr = (spec_fr.real * spec_fr.real + spec_fr.imag * spec_fr.imag).mean(dim=1)
            m_fund, m_harm, m_tot, m_lp = self._get_freq_masks(
                n_fft, sr_eff, y_fr.device, y_fr.dtype
            )
            y_lp_fr = torch.fft.irfft(spec_fr * m_lp.view(1, 1, -1), n=n_fft, dim=-1)
            edge = min(32, max(0, (n_fft - 16) // 4))
            y_core = y_lp_fr[:, :, edge : n_fft - edge] if edge > 0 else y_lp_fr
            if int(y_core.shape[-1]) >= 8:
                d2 = y_core[:, :, 2:] - 2.0 * y_core[:, :, 1:-1] + y_core[:, :, :-2]
                m2 = (d2 * d2).mean(dim=(-2, -1))
                m4 = ((d2 * d2) ** 2).mean(dim=(-2, -1))
                d2_kurt = m4 / (m2 * m2 + 1e-14)
            else:
                d2_kurt = torch.full((b * s,), 3.0, dtype=y_fr.dtype, device=y_fr.device)
            y = y_fr[:, 0, :]
        else:
            x_flat = sig_bsn.reshape(b * s, 1, n)
            if decim > 1:
                kern = self._aa_kern4.to(device=x_flat.device, dtype=x_flat.dtype)
                y = F.conv1d(x_flat, kern, stride=decim, padding=int(kern.shape[-1]) // 2).squeeze(
                    1
                )
                sr_eff = float(self.sr) / float(decim)
            else:
                y = x_flat.squeeze(1)
                sr_eff = float(self.sr)
            ny = int(y.shape[-1])
            spec = torch.fft.rfft(y, dim=-1)
            pwr = spec.real * spec.real + spec.imag * spec.imag
            m_fund, m_harm, m_tot, m_lp = self._get_freq_masks(ny, sr_eff, y.device, y.dtype)
            y_lp = torch.fft.irfft(spec * m_lp.unsqueeze(0), n=ny, dim=-1)
            edge = min(32, max(0, (ny - 16) // 4))
            y_core = y_lp[:, edge : ny - edge] if edge > 0 else y_lp
            if int(y_core.shape[-1]) >= 8:
                d2 = y_core[:, 2:] - 2.0 * y_core[:, 1:-1] + y_core[:, :-2]
                m2 = (d2 * d2).mean(dim=-1)
                m4 = ((d2 * d2) ** 2).mean(dim=-1)
                d2_kurt = m4 / (m2 * m2 + 1e-14)
            else:
                d2_kurt = torch.full((b * s,), 3.0, dtype=y.dtype, device=y.device)

        p_fund = (pwr * m_fund.unsqueeze(0)).sum(dim=-1)
        p_harm = (pwr * m_harm.unsqueeze(0)).sum(dim=-1)
        p_tot = (pwr * m_tot.unsqueeze(0)).sum(dim=-1)

        bass_share = p_fund / (p_tot + 1e-12)
        if require_bass_share:
            g_bass = torch.sigmoid(14.0 * (bass_share - 0.14)) * (p_fund > 1e-9).to(y.dtype)
        else:
            g_bass = (p_fund > 1e-9).to(y.dtype)

        thd_ratio = torch.sqrt(p_harm.clamp(min=0.0) / (p_fund + 1e-10) + 1e-10)

        # Unconditional excess above ref THD corridor + knee-gated excess when waveform exhibits clipping corners
        l_thd_corridor = F.relu(thd_ratio - float(thd_ceiling)) ** 2
        knee_excess = F.relu(d2_kurt - float(kurt_ceiling))
        knee_gate = torch.tanh(knee_excess / 2.5)
        l_thd_knee = knee_gate * (F.relu(thd_ratio - float(self.cfg.bass_thd_knee_thresh)) ** 2)
        l_thd = g_bass * (l_thd_corridor + l_thd_knee)
        # Log-compressed kurtosis excess keeps gradients strong & finite without exploding on hard clips
        l_kurt = g_bass * (torch.log1p(knee_excess) ** 2)
        return (
            l_thd.reshape(b, s),
            l_kurt.reshape(b, s),
            thd_ratio.reshape(b, s),
            d2_kurt.reshape(b, s),
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        bass_bus: torch.Tensor | None = None,
        loud_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Evaluate differentiable `asymmetric_lr_crackle` + `bass_saturation` distortion loss."""
        x4 = _ensure_4d_stereo(x)
        b, s, c, n = int(x4.shape[0]), int(x4.shape[1]), int(x4.shape[2]), int(x4.shape[3])
        dev, dt = x4.device, x4.dtype
        z_bs = torch.zeros((b, s), dtype=dt, device=dev)

        # Active signal gate (ignore near-silent windows)
        pk_all = x4.detach().abs().amax(dim=(-2, -1))
        act_bs = (pk_all >= float(self.cfg.min_active_peak_lin)).to(dt)

        # (a1)/(a2) 50 ms frame temporal pooling (CVaR-p95 blend avoids 30-100x burst dilution)
        win_f = max(64, int(round((float(self.cfg.frame_ms) / 1000.0) * float(self.sr))))
        hop_f = max(32, win_f // 2)
        if n >= win_f * 2:
            x_fr = x4.unfold(dimension=-1, size=win_f, step=hop_f)  # [B, S, C, n_fr, win_f]
            fr_pk = x_fr.detach().abs().amax(dim=(-3, -1))  # [B, S, n_fr]
            fr_act = (fr_pk >= float(self.cfg.min_active_peak_lin)).to(dt)
            f_pos = _smooth_pos_peak(x_fr, dim=-1)  # [B, S, C, n_fr]
            f_neg = _smooth_pos_peak(-x_fr, dim=-1)
            hw_fr = (torch.abs(f_pos - f_neg) / (f_pos + f_neg + 1e-4)).amax(dim=2)  # [B, S, n_fr]
            rms_fr = torch.sqrt((x_fr * x_fr).mean(dim=-1) + 1e-12)
            dc_fr = (torch.abs(x_fr.mean(dim=-1)) / (rms_fr + 1e-4)).amax(dim=2)
            pm = str(self.cfg.pooling_mode)
            l_hw_bs = float(self.cfg.w_halfwave_asym) * _frame_cvar_pool(
                F.relu(hw_fr - float(self.cfg.max_halfwave_asym_ratio)) ** 2,
                fr_act,
                pooling_mode=pm,
            )
            l_dc_bs = float(self.cfg.w_dc_asym) * _frame_cvar_pool(
                F.relu(dc_fr - float(self.cfg.max_dc_offset_ratio)) ** 2,
                fr_act,
                pooling_mode=pm,
            )
            hw_asym = _frame_cvar_pool(hw_fr, fr_act, pooling_mode=pm)
            dc_ratio = _frame_cvar_pool(dc_fr, fr_act, pooling_mode=pm)
            if c >= 2:
                pk_lr_fr = torch.maximum(f_pos[:, :, :2], f_neg[:, :, :2])  # [B, S, 2, n_fr]
                lr_pk_db_fr = torch.abs(
                    20.0
                    * (
                        torch.log10(pk_lr_fr[:, :, 0].clamp(min=1e-5))
                        - torch.log10(pk_lr_fr[:, :, 1].clamp(min=1e-5))
                    )
                )
                hot_fr = torch.sigmoid(18.0 * (pk_lr_fr.amax(dim=2) - 0.12))
                l_lr_pk_bs = float(self.cfg.w_lr_peak_asym) * _frame_cvar_pool(
                    hot_fr * (F.relu(lr_pk_db_fr - float(self.cfg.max_lr_peak_asym_db)) ** 2),
                    fr_act,
                    pooling_mode=pm,
                )
                lr_pk_asym_db = _frame_cvar_pool(lr_pk_db_fr, fr_act, pooling_mode=pm)
                d2_fr = (
                    x_fr[:, :, :2, :, 2:] - 2.0 * x_fr[:, :, :2, :, 1:-1] + x_fr[:, :, :2, :, :-2]
                )
                d2_pk_fr = _smooth_peak(d2_fr, dim=-1)
                d2_rms_fr = torch.sqrt((d2_fr * d2_fr).mean(dim=-1) + 1e-12)
                d2_cf_fr = d2_pk_fr / (d2_rms_fr + 1e-5)
                lr_d2_db_fr = torch.abs(
                    20.0
                    * (
                        torch.log10(d2_cf_fr[:, :, 0].clamp(min=1e-4))
                        - torch.log10(d2_cf_fr[:, :, 1].clamp(min=1e-4))
                    )
                )
                l_lr_d2_bs = float(self.cfg.w_lr_d2_asym) * _frame_cvar_pool(
                    hot_fr * (F.relu(lr_d2_db_fr - float(self.cfg.max_lr_d2_asym_db)) ** 2),
                    fr_act,
                    pooling_mode=pm,
                )
                lr_d2_asym_db = _frame_cvar_pool(lr_d2_db_fr, fr_act, pooling_mode=pm)
            else:
                lr_pk_asym_db = z_bs
                lr_d2_asym_db = z_bs
                l_lr_pk_bs = z_bs
                l_lr_d2_bs = z_bs
        else:
            # Short-buffer fallback: single full window
            pk_pos = _smooth_pos_peak(x4, dim=-1)  # [B, S, C]
            pk_neg = _smooth_pos_peak(-x4, dim=-1)  # [B, S, C]
            hw_asym_ch = torch.abs(pk_pos - pk_neg) / (pk_pos + pk_neg + 1e-4)  # [B, S, C]
            hw_asym = hw_asym_ch.amax(dim=-1)  # [B, S]

            rms_ch = torch.sqrt((x4 * x4).mean(dim=-1) + 1e-12)  # [B, S, C]
            dc_ratio = (torch.abs(x4.mean(dim=-1)) / (rms_ch + 1e-4)).amax(dim=-1)  # [B, S]

            l_hw_bs = float(self.cfg.w_halfwave_asym) * (
                F.relu(hw_asym - float(self.cfg.max_halfwave_asym_ratio)) ** 2
            )
            l_dc_bs = float(self.cfg.w_dc_asym) * (
                F.relu(dc_ratio - float(self.cfg.max_dc_offset_ratio)) ** 2
            )

            # (a2) Stereo L/R peak asymmetry & single-channel HF 2nd-difference crackle asymmetry
            if c >= 2:
                pk_lr = torch.maximum(pk_pos[:, :, :2], pk_neg[:, :, :2])  # [B, S, 2]
                lr_pk_asym_db = torch.abs(
                    20.0
                    * (
                        torch.log10(pk_lr[:, :, 0].clamp(min=1e-5))
                        - torch.log10(pk_lr[:, :, 1].clamp(min=1e-5))
                    )
                )
                hot_gate = torch.sigmoid(18.0 * (pk_lr.amax(dim=-1) - 0.12))
                l_lr_pk_bs = (
                    float(self.cfg.w_lr_peak_asym)
                    * hot_gate
                    * (F.relu(lr_pk_asym_db - float(self.cfg.max_lr_peak_asym_db)) ** 2)
                )

                if n >= 8:
                    d2_lr = x4[:, :, :2, 2:] - 2.0 * x4[:, :, :2, 1:-1] + x4[:, :, :2, :-2]
                    d2_pk_lr = _smooth_peak(d2_lr, dim=-1)  # [B, S, 2]
                    d2_rms_lr = torch.sqrt((d2_lr * d2_lr).mean(dim=-1) + 1e-12)
                    d2_cf_lr = d2_pk_lr / (d2_rms_lr + 1e-5)
                    lr_d2_asym_db = torch.abs(
                        20.0
                        * (
                            torch.log10(d2_cf_lr[:, :, 0].clamp(min=1e-4))
                            - torch.log10(d2_cf_lr[:, :, 1].clamp(min=1e-4))
                        )
                    )
                    l_lr_d2_bs = (
                        float(self.cfg.w_lr_d2_asym)
                        * hot_gate
                        * (F.relu(lr_d2_asym_db - float(self.cfg.max_lr_d2_asym_db)) ** 2)
                    )
                else:
                    lr_d2_asym_db = z_bs
                    l_lr_d2_bs = z_bs
            else:
                lr_pk_asym_db = z_bs
                lr_d2_asym_db = z_bs
                l_lr_pk_bs = z_bs
                l_lr_d2_bs = z_bs

        l_asym_bs = l_lr_pk_bs + l_hw_bs + l_dc_bs + l_lr_d2_bs

        # (b) <200 Hz harmonic THD excess proxy for bass_saturation
        xm = 0.5 * (x4[:, :, 0, :] + x4[:, :, 1, :]) if c >= 2 else x4[:, :, 0, :]
        l_thd_mix_bs, l_kurt_mix_bs, thd_mix_bs, kurt_mix_bs = self._compute_bass_thd_terms(
            xm,
            thd_ceiling=self.ref_bass_thd_max,
            kurt_ceiling=self.ref_bass_kurt_max,
            require_bass_share=True,
        )
        l_bass_bs = (
            float(self.cfg.w_bass_thd) * l_thd_mix_bs + float(self.cfg.w_bass_kurt) * l_kurt_mix_bs
        )

        if bass_bus is not None:
            b4 = _ensure_4d_stereo(bass_bus)
            if int(b4.shape[0]) == 1 and b > 1:
                b4 = b4.expand(b, -1, -1, -1)
            if int(b4.shape[1]) == s and int(b4.shape[-1]) >= 16:
                bm = (
                    0.5 * (b4[:, :, 0, :] + b4[:, :, 1, :])
                    if int(b4.shape[2]) >= 2
                    else b4[:, :, 0, :]
                )
                l_thd_st_bs, l_kurt_st_bs, thd_st_bs, kurt_st_bs = self._compute_bass_thd_terms(
                    bm,
                    thd_ceiling=max(self.ref_bass_thd_max, float(self.cfg.bass_thd_ratio_max_stem)),
                    kurt_ceiling=self.ref_bass_kurt_max,
                    require_bass_share=False,
                )
                l_bass_bs = l_bass_bs + 0.75 * (
                    float(self.cfg.w_bass_thd) * l_thd_st_bs
                    + float(self.cfg.w_bass_kurt) * l_kurt_st_bs
                )
                thd_report = torch.maximum(thd_mix_bs, thd_st_bs)
                kurt_report = torch.maximum(kurt_mix_bs, kurt_st_bs)
            else:
                thd_report, kurt_report = thd_mix_bs, kurt_mix_bs
        else:
            thd_report, kurt_report = thd_mix_bs, kurt_mix_bs

        l_asym = _masked_mean_bs(l_asym_bs, loud_mask, act_bs)
        l_bass = _masked_mean_bs(l_bass_bs, loud_mask, act_bs)
        total = l_asym + l_bass

        return total, {
            "loss_clip_dist": total.mean(),
            "loss_asym_crackle": l_asym.mean(),
            "loss_bass_thd": l_bass.mean(),
            "lr_peak_asym_db": _masked_mean_bs(lr_pk_asym_db, loud_mask, act_bs).mean().detach(),
            "halfwave_asym_ratio": _masked_mean_bs(hw_asym, loud_mask, act_bs).mean().detach(),
            "dc_offset_ratio": _masked_mean_bs(dc_ratio, loud_mask, act_bs).mean().detach(),
            "lr_d2_asym_db": _masked_mean_bs(lr_d2_asym_db, loud_mask, act_bs).mean().detach(),
            "bass_thd_ratio": _masked_mean_bs(thd_report, loud_mask, act_bs).mean().detach(),
            "bass_d2_kurt": _masked_mean_bs(kurt_report, loud_mask, act_bs).mean().detach(),
        }


# =============================================================================
# Upgrade 3: Differentiable Drum-Kit Internal Balance Prior
# =============================================================================

_DRUM_LEAF_ALIASES: dict[str, str] = {
    "kick": "kick",
    "kick_in": "kick",
    "kick_out": "kick",
    "bd": "kick",
    "snare": "snare",
    "snare_top": "snare",
    "snare_bot": "snare",
    "sd": "snare",
    "toms": "toms",
    "tom": "toms",
    "oh_cym": "oh_cym",
    "overheads": "oh_cym",
    "overhead": "oh_cym",
    "oh": "oh_cym",
    "cymbals": "oh_cym",
    "cymbal": "oh_cym",
    "hihat": "oh_cym",
    "hat": "oh_cym",
    "ride": "oh_cym",
    "crash": "oh_cym",
    "room": "room",
    "drum_room": "room",
    "reverb": "room",
    "drum_reverb": "room",
    "dry": "dry",
    "shells": "shells",
}


@dataclass(frozen=True)
class DrumKitCorridorConfig:
    """Realistic studio drum-kit internal ratio corridors (all thresholds in dB)."""

    snare_vs_kick_lo_db: float = -6.0
    snare_vs_kick_hi_db: float = 4.5
    oh_cym_vs_shells_lo_db: float = -14.0
    oh_cym_vs_shells_hi_db: float = 1.0
    room_vs_dry_lo_db: float = -24.0
    room_vs_dry_hi_db: float = -4.0
    active_rms_floor_db: float = -55.0
    huber_delta_db: float = 1.5
    w_snare_vs_kick: float = 1.2
    w_oh_cym_vs_shells: float = 1.8
    w_room_vs_dry: float = 2.4


def _sum_group_tensors(
    groups: Mapping[str, list[torch.Tensor]],
    keys: tuple[str, ...],
) -> torch.Tensor | None:
    parts: list[torch.Tensor] = []
    for k in keys:
        parts.extend(groups.get(k, ()))
    if not parts:
        return None
    acc = _ensure_4d_stereo(parts[0])
    for p in parts[1:]:
        t = _ensure_4d_stereo(p)
        if t.shape == acc.shape:
            acc = acc + t
    return acc


def _rms_db_bs(x4: torch.Tensor) -> torch.Tensor:
    """Differentiable per-window RMS level in dB (`[B, S]`)."""
    return 10.0 * torch.log10((x4 * x4).mean(dim=(-2, -1)).clamp(min=1e-12))


class DiffDrumKitBalancePrior(nn.Module):
    """Soft studio corridor penalty over drum leaf stems (`snare_vs_kick`, `oh_cym_vs_shells`, `room_vs_dry`)."""

    def __init__(self, cfg: DrumKitCorridorConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else DrumKitCorridorConfig()

    def _corridor_term(
        self,
        num_t: torch.Tensor | None,
        den_t: torch.Tensor | None,
        *,
        lo_db: float,
        hi_db: float,
        weight: float,
        loud_mask: torch.Tensor | None,
        ref_b: int,
        ref_s: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        z_b = torch.zeros(ref_b, dtype=dtype, device=device)
        if num_t is None or den_t is None:
            return z_b, None
        n4 = _ensure_4d_stereo(num_t)
        d4 = _ensure_4d_stereo(den_t)
        if int(n4.shape[0]) == 1 and ref_b > 1:
            n4 = n4.expand(ref_b, -1, -1, -1)
        if int(d4.shape[0]) == 1 and ref_b > 1:
            d4 = d4.expand(ref_b, -1, -1, -1)
        if int(n4.shape[1]) != ref_s or int(d4.shape[1]) != ref_s:
            return z_b, None

        num_db = _rms_db_bs(n4)
        den_db = _rms_db_bs(d4)
        floor_db = float(self.cfg.active_rms_floor_db)
        act_bs = ((num_db.detach() > floor_db) & (den_db.detach() > floor_db)).to(dtype)
        if float(act_bs.sum().item()) < 0.5:
            return z_b, None

        ratio_db = num_db - den_db
        excess = F.relu(float(lo_db) - ratio_db) + F.relu(ratio_db - float(hi_db))
        pen_bs = float(weight) * F.huber_loss(
            excess,
            torch.zeros_like(excess),
            delta=float(self.cfg.huber_delta_db),
            reduction="none",
        )
        loss_b = _masked_mean_bs(pen_bs, loud_mask, act_bs)
        ratio_mean = _masked_mean_bs(ratio_db, loud_mask, act_bs).mean().detach()
        return loss_b, ratio_mean

    def forward(
        self,
        drum_leaves: Mapping[str, torch.Tensor] | None,
        *,
        room_wet: torch.Tensor | None = None,
        loud_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Evaluate soft studio drum-kit internal balance prior across available drum leaves."""
        if not drum_leaves:
            z = torch.tensor(0.0, dtype=torch.float32)
            return z, {"loss_drum_kit_balance": z}

        groups: dict[str, list[torch.Tensor]] = {}
        ref_t: torch.Tensor | None = None
        for raw_k, val in drum_leaves.items():
            if val is None or not torch.is_tensor(val):
                continue
            canon = _DRUM_LEAF_ALIASES.get(str(raw_k).strip().lower())
            if canon is None:
                continue
            groups.setdefault(canon, []).append(val)
            if ref_t is None:
                ref_t = _ensure_4d_stereo(val)

        if ref_t is None:
            z = torch.tensor(0.0, dtype=torch.float32)
            return z, {"loss_drum_kit_balance": z}

        b, s = int(ref_t.shape[0]), int(ref_t.shape[1])
        dev, dt = ref_t.device, ref_t.dtype

        kick_t = _sum_group_tensors(groups, ("kick",))
        snare_t = _sum_group_tensors(groups, ("snare",))
        shells_t = _sum_group_tensors(groups, ("shells",))
        if shells_t is None:
            shells_t = _sum_group_tensors(groups, ("kick", "snare", "toms"))
        oh_cym_t = _sum_group_tensors(groups, ("oh_cym",))
        room_t = _sum_group_tensors(groups, ("room",))
        if room_wet is not None and torch.is_tensor(room_wet):
            rw4 = _ensure_4d_stereo(room_wet)
            if int(rw4.shape[1]) == s and float(rw4.detach().pow(2).mean().item()) > 1e-11:
                if room_t is None:
                    room_t = rw4
                elif room_t.shape == rw4.shape:
                    room_t = room_t + rw4
        dry_t = _sum_group_tensors(groups, ("dry",))
        if dry_t is None:
            dry_t = _sum_group_tensors(groups, ("kick", "snare", "toms", "oh_cym"))
        if dry_t is None:
            dry_t = shells_t

        l_sk, r_sk = self._corridor_term(
            snare_t,
            kick_t,
            lo_db=self.cfg.snare_vs_kick_lo_db,
            hi_db=self.cfg.snare_vs_kick_hi_db,
            weight=self.cfg.w_snare_vs_kick,
            loud_mask=loud_mask,
            ref_b=b,
            ref_s=s,
            device=dev,
            dtype=dt,
        )
        l_oh, r_oh = self._corridor_term(
            oh_cym_t,
            shells_t,
            lo_db=self.cfg.oh_cym_vs_shells_lo_db,
            hi_db=self.cfg.oh_cym_vs_shells_hi_db,
            weight=self.cfg.w_oh_cym_vs_shells,
            loud_mask=loud_mask,
            ref_b=b,
            ref_s=s,
            device=dev,
            dtype=dt,
        )
        l_rm, r_rm = self._corridor_term(
            room_t,
            dry_t,
            lo_db=self.cfg.room_vs_dry_lo_db,
            hi_db=self.cfg.room_vs_dry_hi_db,
            weight=self.cfg.w_room_vs_dry,
            loud_mask=loud_mask,
            ref_b=b,
            ref_s=s,
            device=dev,
            dtype=dt,
        )

        total = l_sk + l_oh + l_rm
        info: dict[str, torch.Tensor] = {
            "loss_drum_kit_balance": total.mean(),
            "loss_snare_vs_kick": l_sk.mean(),
            "loss_oh_cym_vs_shells": l_oh.mean(),
            "loss_room_vs_dry": l_rm.mean(),
        }
        if r_sk is not None:
            info["snare_vs_kick_db"] = r_sk
        if r_oh is not None:
            info["oh_cym_vs_shells_db"] = r_oh
        if r_rm is not None:
            info["room_vs_dry_db"] = r_rm
        return total, info
