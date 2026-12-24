"""Cross-Stem ERB-32 Simultaneous Masking (`wSNR`) Loss & Sparse Differentiable Unmasking Matrix.

Pure float32 CPU/MPS-safe PyTorch mirror of `alchemist/sub_pocket_sc` & `alchemist/bark_unmask_eq`
with ERB-32 Schroeder masking loss, unnormalized proximal L1 decoy pruning, and REAPER op compiler.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal

from mix_alchemist.engine.diff_ar_ops import ar_env

SR_DEFAULT, N_FFT_JSFX, HOP_JSFX, N_BARK = 44100, 1024, 256, 24
SUB_POCKET_JSFX, BARK_UNMASK_JSFX = "alchemist/sub_pocket_sc", "alchemist/bark_unmask_eq"
BARK_EDGES_HZ: tuple[float, ...] = (
    20.0,
    100.0,
    200.0,
    300.0,
    400.0,
    510.0,
    630.0,
    770.0,
    920.0,
    1080.0,
    1270.0,
    1480.0,
    1720.0,
    2000.0,
    2320.0,
    2700.0,
    3150.0,
    3700.0,
    4400.0,
    5300.0,
    6400.0,
    7700.0,
    9500.0,
    12000.0,
    15500.0,
)


def _inv_sig(y: float) -> float:
    yc = min(max(float(y), 1e-4), 1.0 - 1e-4)
    return math.log(yc / (1.0 - yc))


def _soft_min_cap(x, cap, beta=4.0):
    return torch.clamp(cap - F.softplus(cap - x, beta=beta), min=0.0)


def _p_lin(val, lo, hi):
    return nn.Parameter(torch.tensor(_inv_sig((val - lo) / (hi - lo)), dtype=torch.float32))


def _p_log(val, lo, hi):
    return nn.Parameter(
        torch.tensor(
            _inv_sig((math.log(val) - math.log(lo)) / (math.log(hi) - math.log(lo))),
            dtype=torch.float32,
        )
    )


def spec_power(z: torch.Tensor) -> torch.Tensor:
    return (
        (z.real * z.real + z.imag * z.imag)
        if z.is_complex()
        else (z[..., 0] * z[..., 0] + z[..., 1] * z[..., 1])
    )


def hz_to_erb(f_hz: np.ndarray | float) -> np.ndarray:
    return 21.4 * np.log10(0.00437 * np.asarray(f_hz, dtype=np.float64) + 1.0)


def erb_to_hz(erb: np.ndarray | float) -> np.ndarray:
    return (10.0 ** (np.asarray(erb, dtype=np.float64) / 21.4) - 1.0) / 0.00437


def _schroeder_spread(z: np.ndarray) -> np.ndarray:
    dz = (z[:, None] - z[None, :]) + 0.474
    S = 10.0 ** ((15.81 + 7.5 * dz - 17.5 * np.sqrt(1.0 + dz * dz)) / 10.0)
    return (S / np.maximum(S.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)


def build_erb32_filterbank(
    freqs_hz: np.ndarray, n_bands: int = 32, f_min: float = 40.0, f_max: float = 16000.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = np.asarray(freqs_hz, dtype=np.float64)
    df = float(f[1] - f[0]) if len(f) > 1 else 1.0
    edges = erb_to_hz(
        np.linspace(
            float(hz_to_erb(f_min)), float(hz_to_erb(min(f_max, float(f[-1]) * 0.99))), n_bands + 1
        )
    )
    centers, W, blo, bhi = (
        0.5 * (edges[:-1] + edges[1:]),
        np.zeros((n_bands, len(f)), dtype=np.float64),
        np.maximum(0.0, f - 0.5 * df),
        f + 0.5 * df,
    )
    for b in range(n_bands):
        W[b] = np.maximum(0.0, np.minimum(bhi, edges[b + 1]) - np.maximum(blo, edges[b])) / max(
            df, 1e-12
        )
        if W[b].sum() < 1e-9:
            W[b, int(np.argmin(np.abs(f - centers[b])))] = 1.0
    return W.astype(np.float32), centers.astype(np.float32), edges.astype(np.float32)


def build_erb32_spreading_matrix(centers_hz: np.ndarray) -> np.ndarray:
    return _schroeder_spread(hz_to_erb(centers_hz))


def _precompute_bark_tables(sr: int = SR_DEFAULT, n_fft: int = N_FFT_JSFX) -> dict[str, np.ndarray]:
    sr_s, half = max(float(sr), 4000.0), int(n_fft) // 2
    bin_hz, edges = sr_s / float(n_fft), np.asarray(BARK_EDGES_HZ, dtype=np.float64)
    fc, B_mat, nb = (
        np.sqrt(edges[:-1] * edges[1:]),
        np.zeros((N_BARK, half + 1), dtype=np.float32),
        np.zeros(N_BARK, dtype=np.float32),
    )
    for b in range(N_BARK):
        klo = max(1, min(half - 1, int(math.floor(edges[b] / bin_hz + 0.5))))
        khi = max(klo, min(half - 1, int(math.floor(min(edges[b + 1], sr_s * 0.48) / bin_hz))))
        B_mat[b, klo : khi + 1], nb[b] = 1.0, float(khi - klo + 1)
    cmask = (
        np.clip((np.log(fc) - math.log(220.0)) / math.log(1.55), 0.0, 1.0)
        * np.clip((math.log(4800.0) - np.log(fc)) / math.log(1.45), 0.0, 1.0)
    ).astype(np.float32)
    Interp = np.zeros((half + 1, N_BARK), dtype=np.float32)
    for k in range(1, half):
        fk = k * bin_hz
        z_pos = max(
            0.0,
            min(
                N_BARK - 1.0001,
                13.0 * math.atan(0.00076 * fk) + 3.5 * math.atan((fk / 7500.0) ** 2) - 0.5,
            ),
        )
        b0 = int(math.floor(z_pos))
        wt = z_pos - b0
        Interp[k, b0] += float(1.0 - wt)
        Interp[k, min(N_BARK - 1, b0 + 1)] += float(wt)
    return {
        "bark_fc": fc.astype(np.float32),
        "B_mat": B_mat,
        "nb": nb,
        "S_bark": _schroeder_spread(np.arange(N_BARK, dtype=np.float64)),
        "cmask": cmask,
        "Interp": Interp,
    }


def _jsfx_bp95_sos(sr: int = SR_DEFAULT) -> np.ndarray:
    w0 = 2.0 * math.pi * 95.0 / max(float(sr), 8000.0)
    alpha = math.sin(w0) / (2.0 * 0.65)
    a0 = 1.0 + alpha
    return np.array(
        [[alpha / a0, 0.0, -alpha / a0, 1.0, (-2.0 * math.cos(w0)) / a0, (1.0 - alpha) / a0]],
        dtype=np.float64,
    )


def causal_wola_stft(audio_lr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, dev, dt = audio_lr.shape[0], audio_lr.device, audio_lr.dtype
    win = torch.hann_window(N_FFT_JSFX, periodic=True, dtype=dt, device=dev)
    pad_r = N_FFT_JSFX + ((HOP_JSFX - (N % HOP_JSFX)) % HOP_JSFX)
    m_fr = F.pad(0.5 * (audio_lr[:, 0] + audio_lr[:, 1]), (N_FFT_JSFX - HOP_JSFX, pad_r)).unfold(
        0, N_FFT_JSFX, HOP_JSFX
    )
    s_fr = F.pad(0.5 * (audio_lr[:, 0] - audio_lr[:, 1]), (N_FFT_JSFX - HOP_JSFX, pad_r)).unfold(
        0, N_FFT_JSFX, HOP_JSFX
    )
    return (
        torch.view_as_real(torch.fft.rfft(m_fr * win.unsqueeze(0), dim=-1))
        .transpose(0, 1)
        .contiguous(),
        torch.view_as_real(torch.fft.rfft(s_fr * win.unsqueeze(0), dim=-1))
        .transpose(0, 1)
        .contiguous(),
        (m_fr * m_fr).mean(dim=-1),
    )


def causal_wola_istft_mono(zm: torch.Tensor, n_samples: int) -> torch.Tensor:
    T, dev, zc = (
        zm.shape[1],
        zm.device,
        (zm if zm.is_complex() else torch.view_as_complex(zm.contiguous())),
    )
    m_fr = torch.fft.irfft(zc.transpose(0, 1), n=N_FFT_JSFX, dim=-1) * (
        torch.hann_window(N_FFT_JSFX, periodic=True, dtype=zc.real.dtype, device=dev) * (2.0 / 3.0)
    ).unsqueeze(0)
    m_out = torch.zeros((T - 1) * HOP_JSFX + N_FFT_JSFX, dtype=m_fr.dtype, device=dev)
    idx = (
        torch.arange(T, device=dev).unsqueeze(1) * HOP_JSFX
        + torch.arange(N_FFT_JSFX, device=dev).unsqueeze(0)
    ).reshape(-1)
    m_out.scatter_add_(0, idx, m_fr.reshape(-1))
    s0 = N_FFT_JSFX - HOP_JSFX
    return m_out[s0 : s0 + n_samples]


def causal_wola_istft(zm: torch.Tensor, zs: torch.Tensor, n_samples: int) -> torch.Tensor:
    m, s = causal_wola_istft_mono(zm, n_samples), causal_wola_istft_mono(zs, n_samples)
    return torch.stack([m + s, m - s], dim=-1)


@dataclass(frozen=True)
class MaskingPairSpec:
    name: str
    target: str
    maskers: tuple[str, ...]
    f_lo: float
    f_hi: float
    margin_db: float = 8.0
    weight: float = 1.0
    side_mask_weight: float = 0.0


class ERB32MaskingLoss(nn.Module):
    """Differentiable 32-band ERB simultaneous masking (`wSNR`) clarity loss on `[..., F, T]` power."""

    def __init__(
        self,
        sr: int = SR_DEFAULT,
        n_fft: int = N_FFT_JSFX,
        n_bands: int = 32,
        f_min: float = 40.0,
        f_max: float = 16000.0,
        gate_floor_db: float = 45.0,
        gate_slope: float = 0.5,
        softplus_beta: float = 1.0,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        (
            self.sr,
            self.n_fft,
            self.n_bands,
            self.gate_floor_db,
            self.gate_slope,
            self.softplus_beta,
            self.eps,
        ) = (
            int(sr),
            int(n_fft),
            int(n_bands),
            float(gate_floor_db),
            float(gate_slope),
            float(softplus_beta),
            float(eps),
        )
        freqs = np.fft.rfftfreq(self.n_fft, d=1.0 / self.sr).astype(np.float32)
        W_erb, centers, edges = build_erb32_filterbank(
            freqs, n_bands=n_bands, f_min=f_min, f_max=f_max
        )
        for k, arr in (
            ("freqs_hz", freqs),
            ("W_erb", W_erb),
            ("S_erb", build_erb32_spreading_matrix(centers)),
            ("centers_hz", centers),
            ("edges_hz", edges),
        ):
            self.register_buffer(k, torch.from_numpy(arr))

    def pair_metrics(
        self,
        tgt_mid_pwr: torch.Tensor,
        msk_mid_pwr: torch.Tensor,
        f_lo: float,
        f_hi: float,
        margin_db: float = 8.0,
        tgt_side_pwr: torch.Tensor | None = None,
        msk_side_pwr: torch.Tensor | None = None,
        side_mask_weight: float = 0.0,
        detach_weights: bool = True,
    ) -> dict[str, torch.Tensor]:
        pt, pm = tgt_mid_pwr, msk_mid_pwr
        if side_mask_weight > 0.0 and msk_side_pwr is not None:
            pm = (1.0 - side_mask_weight) * msk_mid_pwr + side_mask_weight * msk_side_pwr
            if tgt_side_pwr is not None:
                pt = (1.0 - side_mask_weight) * tgt_mid_pwr + side_mask_weight * tgt_side_pwr
        E_t, E_m = torch.matmul(self.W_erb, pt), torch.matmul(self.W_erb, pm)
        C_m = torch.matmul(self.S_erb, E_m)
        bm = ((self.centers_hz >= float(f_lo)) & (self.centers_hz <= float(f_hi))).to(E_t.dtype)
        if float(bm.sum().item()) < 0.5:
            bm[int(torch.argmin(torch.abs(self.centers_hz - 0.5 * (f_lo + f_hi))).item())] = 1.0
        bm_v, et_db = (
            bm.view(*([1] * (E_t.ndim - 2)), self.n_bands, 1),
            10.0 * torch.log10(E_t + self.eps),
        )
        peak_db = (
            (
                torch.logsumexp(
                    1.5
                    * torch.where(bm_v > 0.5, et_db, torch.full_like(et_db, -180.0)).flatten(
                        start_dim=-2
                    ),
                    dim=-1,
                )
                / 1.5
            )
            .unsqueeze(-1)
            .unsqueeze(-1)
        )
        act = torch.sigmoid(self.gate_slope * (et_db - (peak_db - self.gate_floor_db))) * bm_v
        w = (E_t * bm_v * act) / ((E_t * bm_v * act).sum(dim=(-2, -1), keepdim=True) + self.eps)
        w = w.detach() if detach_weights else w
        snr_sp, snr_dr = (
            10.0 * torch.log10((E_t + self.eps) / (C_m + self.eps)),
            10.0 * torch.log10((E_t + self.eps) / (E_m + self.eps)),
        )
        excess, act_n = (
            F.softplus(float(margin_db) - snr_sp, beta=self.softplus_beta),
            act / (act.sum(dim=(-2, -1), keepdim=True) + self.eps),
        )
        return {
            "loss": (w * excess * excess).sum(dim=(-2, -1)),
            "wsnr_spread_db": (w * snr_sp).sum(dim=(-2, -1)),
            "wsnr_direct_db": (w * snr_dr).sum(dim=(-2, -1)),
            "m0_pct": 100.0 * (act_n * torch.sigmoid(-2.0 * snr_sp)).sum(dim=(-2, -1)),
            "m6_pct": 100.0 * (act_n * torch.sigmoid(-2.0 * (snr_sp + 6.0))).sum(dim=(-2, -1)),
        }

    def forward(
        self,
        stem_mid_pwr: Mapping[str, torch.Tensor],
        pairs: Sequence[MaskingPairSpec],
        stem_side_pwr: Mapping[str, torch.Tensor] | None = None,
        detach_weights: bool = True,
    ) -> tuple[torch.Tensor, dict[str, dict[str, torch.Tensor]]]:
        first = next(iter(stem_mid_pwr.values()))
        total, details, w_sum = (
            torch.zeros(first.shape[:-2], dtype=first.dtype, device=first.device),
            {},
            0.0,
        )
        for s in pairs:
            vm = [m for m in s.maskers if m in stem_mid_pwr]
            if s.target not in stem_mid_pwr or not vm:
                continue
            msk_s = (
                sum(stem_side_pwr[m] for m in vm if m in stem_side_pwr)
                if (stem_side_pwr is not None and s.side_mask_weight > 0.0)
                else None
            )
            res = self.pair_metrics(
                stem_mid_pwr[s.target],
                sum(stem_mid_pwr[m] for m in vm),
                s.f_lo,
                s.f_hi,
                s.margin_db,
                stem_side_pwr.get(s.target) if stem_side_pwr is not None else None,
                msk_s,
                s.side_mask_weight,
                detach_weights,
            )
            total = total + float(s.weight) * res["loss"]
            w_sum += float(s.weight)
            details[s.name] = res
        return (total / w_sum if w_sum > 0.0 else total), details


def compute_diff_kp3_exact(
    mix_zm: torch.Tensor, kick_audio_np: np.ndarray, n_samples: int, sr: int = SR_DEFAULT
) -> torch.Tensor:
    k_m, dt, step = (
        np.abs(0.5 * (kick_audio_np[:n_samples, 0] + kick_audio_np[:n_samples, 1])),
        (mix_zm.real.dtype if mix_zm.is_complex() else mix_zm.dtype),
        int(0.005 * sr),
    )
    nb = n_samples // step
    if float(np.max(k_m)) < 1e-3 or nb < 24:
        return torch.zeros((), dtype=dt, device=mix_zm.device)
    k_env = k_m[: nb * step].reshape(nb, step).max(axis=1)
    pks, _ = signal.find_peaks(
        k_env, height=max(float(np.percentile(k_env, 92)) * 0.65, 1e-3), distance=int(0.14 / 0.005)
    )
    valid = [int(p) for p in pks if (p >= 6 and p + 16 < nb)]
    if len(valid) < 3:
        return torch.zeros((), dtype=dt, device=mix_zm.device)
    t_env = torch.sqrt(
        torch.clamp(
            causal_wola_istft_mono(mix_zm, n_samples)[: nb * step]
            .reshape(nb, step)
            .pow(2)
            .mean(dim=1),
            min=1e-12,
        )
    )
    return torch.stack(
        [
            F.softplus(
                20.0 * torch.log10(torch.clamp(t_env[p - 6 : p - 1].mean(), min=1e-5))
                + torch.logsumexp(
                    -4.0 * 20.0 * torch.log10(torch.clamp(t_env[p + 2 : p + 14], min=1e-5)), dim=0
                )
                / 4.0,
                beta=4.0,
            )
            for p in valid
        ]
    ).mean()


class StemUnmaskBank:
    """Precomputed causal WOLA STFT + BP95 detector bank for pure-CPU unmasking."""

    def __init__(self, stems: Mapping[str, np.ndarray], sr: int = SR_DEFAULT) -> None:
        self.sr, self.stem_names, self.n_samples = (
            int(sr),
            list(stems.keys()),
            min(arr.shape[0] for arr in stems.values()),
        )
        self.zm, self.zs, self.frame_mono_pwr, self.bp95_blk, self.audio_np = {}, {}, {}, {}, {}
        sos_bp = _jsfx_bp95_sos(self.sr)
        for name, arr in stems.items():
            x = np.ascontiguousarray(arr[: self.n_samples], dtype=np.float32)
            self.audio_np[name] = x
            zm, zs, fp = causal_wola_stft(torch.from_numpy(x))
            self.zm[name], self.zs[name], self.frame_mono_pwr[name] = zm, zs, fp
            k_det = np.abs(
                signal.sosfilt(
                    sos_bp, 0.5 * (x[:, 0].astype(np.float64) + x[:, 1].astype(np.float64))
                )
            )
            need_s = zm.shape[1] * HOP_JSFX
            self.bp95_blk[name] = torch.from_numpy(
                (
                    0.91
                    * np.pad(k_det, (0, max(0, need_s - len(k_det))))[:need_s]
                    .reshape(zm.shape[1] * 4, 64)
                    .max(axis=1)
                ).astype(np.float32)
            )
        self.n_frames = next(iter(self.zm.values())).shape[1]
        self.freqs_hz = torch.from_numpy(
            np.fft.rfftfreq(N_FFT_JSFX, d=1.0 / self.sr).astype(np.float32)
        )
        self.tan_half_w = torch.tan(
            math.pi * torch.clamp(self.freqs_hz, max=self.sr * 0.495) / self.sr
        )


class DiffSubPocketEdge(nn.Module):
    """Differentiable 1:1 mirror of `alchemist/sub_pocket_sc` (LR4 sub-only sidechain ducking)."""

    def __init__(
        self,
        key_stem: str,
        target_stem: str,
        *,
        sr: int = SR_DEFAULT,
        sub_mono: bool = True,
        duck_cap_db: float = 4.5,
        init_xover_hz: float = 120.0,
        init_thresh_db: float = -20.0,
        init_duck_db: float = 1.6,
        init_rel_ms: float = 16.0,
    ) -> None:
        super().__init__()
        (
            self.edge_type,
            self.key_stem,
            self.target_stem,
            self.sr,
            self.sub_mono,
            self.duck_cap_db,
        ) = "sub_pocket", key_stem, target_stem, int(sr), bool(sub_mono), float(duck_cap_db)
        self.gate = nn.Parameter(
            torch.tensor(min(1.0, max(0.0, init_duck_db / duck_cap_db)), dtype=torch.float32)
        )
        self.raw_xover, self.raw_thresh, self.raw_rel = (
            _p_lin(init_xover_hz, 75.0, 160.0),
            _p_lin(init_thresh_db, -24.0, -10.0),
            _p_lin(init_rel_ms, 10.0, 45.0),
        )

    def decode(self) -> dict[str, torch.Tensor]:
        g = torch.clamp(self.gate, 0.0, 1.0)
        return {
            "gate": g,
            "max_duck_db": g * self.duck_cap_db,
            "sub_xover_hz": 75.0 + 85.0 * torch.sigmoid(self.raw_xover),
            "sc_thresh_db": -24.0 + 14.0 * torch.sigmoid(self.raw_thresh),
            "rel_ms": 10.0 + 35.0 * torch.sigmoid(self.raw_rel),
        }

    def export_sliders(self) -> list[float]:
        d = {k: float(v.detach().item()) for k, v in self.decode().items()}
        return [
            round(d["sub_xover_hz"], 1),
            round(d["sc_thresh_db"], 2),
            round(d["max_duck_db"], 2),
            0.8,
            round(d["rel_ms"], 1),
            0.0,
            1.0 if self.sub_mono else 0.0,
        ]

    def _lr4_ap2_phase_ri(
        self, fc_hz: torch.Tensor, freqs_hz: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w, w0 = (2.0 * math.pi / self.sr) * freqs_hz, (2.0 * math.pi / self.sr) * fc_hz
        alpha = torch.sin(w0) * 0.7071067811865476
        a0 = 1.0 + alpha
        a1, a2 = (-2.0 * torch.cos(w0)) / a0, (1.0 - alpha) / a0
        cw, sw, c2w, s2w = torch.cos(w), torch.sin(w), torch.cos(2.0 * w), torch.sin(2.0 * w)
        nr, ni, dr, di = (
            a2 + a1 * cw + c2w,
            -a1 * sw - s2w,
            1.0 + a1 * cw + a2 * c2w,
            -a1 * sw - a2 * s2w,
        )
        dm = dr * dr + di * di + 1e-12
        return (nr * dr + ni * di) / dm, (ni * dr - nr * di) / dm

    def forward(
        self,
        zm_tgt: torch.Tensor,
        zs_tgt: torch.Tensor,
        bp95_key_blk: torch.Tensor,
        tan_half_w: torch.Tensor,
        freqs_hz: torch.Tensor,
        *,
        apply_phase: bool = False,
        override_sliders: Sequence[float] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        dt, dev = zm_tgt.dtype, zm_tgt.device
        if override_sliders is not None:

            def t(v):
                return torch.tensor(float(v), dtype=dt, device=dev)

            fc_hz, sc_thr_db, max_duck_db, rel_ms, sub_mono = (
                t(override_sliders[0]),
                t(override_sliders[1]),
                t(override_sliders[2]),
                t(override_sliders[4]),
                float(override_sliders[6]) >= 0.5,
            )
        else:
            d = self.decode()
            fc_hz, sc_thr_db, max_duck_db, rel_ms, sub_mono = (
                d["sub_xover_hz"],
                d["sc_thresh_db"],
                d["max_duck_db"],
                d["rel_ms"],
                self.sub_mono,
            )
        if (
            override_sliders is None
            and (not self.training)
            and float(max_duck_db.detach().item()) < 1e-5
            and not sub_mono
        ):
            return zm_tgt, zs_tgt, {"duck_db_mean": torch.zeros((), dtype=dt, device=dev)}
        dt_blk = 64.0 / self.sr
        env_blk = ar_env(
            F.pad(bp95_key_blk, (4, 0))[: bp95_key_blk.shape[0]],
            math.exp(-dt_blk / 0.0008),
            torch.exp(-dt_blk / torch.clamp(rel_ms * 0.001, min=0.005)),
            init_val=0.0,
            direction=1,
        )
        duck_blk = _soft_min_cap(
            0.45
            * F.softplus(
                20.0
                * torch.log10(
                    torch.clamp(env_blk, min=1e-7)
                    / torch.clamp(torch.pow(10.0, sc_thr_db / 20.0), min=1e-6)
                ),
                beta=3.0,
            ),
            max_duck_db,
            beta=3.0,
        )
        gr_t = (
            torch.pow(10.0, -duck_blk / 20.0)[: zm_tgt.shape[1] * 4]
            .reshape(zm_tgt.shape[1], 4)
            .mean(dim=-1)
        )
        w_lp = (
            1.0
            / (
                1.0
                + torch.clamp(
                    tan_half_w / torch.clamp(torch.tan(math.pi * fc_hz / self.sr), min=1e-6),
                    max=1e3,
                ).pow(4)
            )
        ).unsqueeze(1)
        w_hp = 1.0 - w_lp
        gm = w_lp * gr_t.unsqueeze(0) + w_hp
        zm_o, zs_o = (
            zm_tgt * gm.unsqueeze(-1),
            zs_tgt * (w_hp.expand_as(gm) if sub_mono else gm).unsqueeze(-1),
        )
        if apply_phase:
            ar, ai = (x.unsqueeze(1) for x in self._lr4_ap2_phase_ri(fc_hz, freqs_hz))
            zm_o = torch.stack(
                [zm_o[..., 0] * ar - zm_o[..., 1] * ai, zm_o[..., 0] * ai + zm_o[..., 1] * ar],
                dim=-1,
            )
            zs_o = torch.stack(
                [zs_o[..., 0] * ar - zs_o[..., 1] * ai, zs_o[..., 0] * ai + zs_o[..., 1] * ar],
                dim=-1,
            )
        return zm_o, zs_o, {"duck_db_mean": duck_blk.mean(), "duck_db_max": duck_blk.max()}


class DiffBarkUnmaskEdge(nn.Module):
    """Differentiable 1:1 mirror of `alchemist/bark_unmask_eq` (24-Bark Mid-only Schroeder + Fast-Transient Unmasker)."""

    def __init__(
        self,
        key_stem: str,
        target_stem: str,
        *,
        sr: int = SR_DEFAULT,
        cut_cap_db: float = 8.5,
        min_hz_bounds: tuple[float, float] = (350.0, 2200.0),
        max_hz_bounds: tuple[float, float] = (3500.0, 10000.0),
        init_min_hz: float = 1500.0,
        init_max_hz: float = 8000.0,
        init_cut_db: float = 3.5,
        init_depth_pct: float = 70.0,
        init_margin_db: float = 4.0,
        init_att_ms: float = 10.0,
        init_rel_ms: float = 40.0,
        init_mid_focus_pct: float = 95.0,
        init_comp_pct: float = 85.0,
        sc_gate_db: float = -48.0,
        init_transient_trig_pct: float = 0.0,
        att_ms_bounds: tuple[float, float] = (2.0, 25.0),
        rel_ms_bounds: tuple[float, float] = (25.0, 150.0),
        learnable: bool = True,
    ) -> None:
        super().__init__()
        (
            self.edge_type,
            self.key_stem,
            self.target_stem,
            self.sr,
            self.cut_cap_db,
            self.init_att_ms,
        ) = "bark_unmask", key_stem, target_stem, int(sr), float(cut_cap_db), float(init_att_ms)
        self.init_transient_trig_pct = float(init_transient_trig_pct)
        self.att_lo, self.att_hi = float(att_ms_bounds[0]), float(att_ms_bounds[1])
        self.rel_lo, self.rel_hi = float(rel_ms_bounds[0]), float(rel_ms_bounds[1])
        self.min_lo, self.min_hi, self.max_lo, self.max_hi, self.fft_pwr_norm = (
            float(min_hz_bounds[0]),
            float(min_hz_bounds[1]),
            float(max_hz_bounds[0]),
            float(max_hz_bounds[1]),
            1.0 / ((N_FFT_JSFX * 0.25) ** 2),
        )
        for k, v in _precompute_bark_tables(self.sr).items():
            self.register_buffer(k, torch.from_numpy(v))
        self.register_buffer(
            "_wola_win", torch.hann_window(N_FFT_JSFX, periodic=True, dtype=torch.float32)
        )
        if learnable:
            self.gate = nn.Parameter(
                torch.tensor(min(1.0, max(0.0, init_cut_db / cut_cap_db)), dtype=torch.float32)
            )
            self.raw_min_hz, self.raw_max_hz = (
                _p_log(init_min_hz, self.min_lo, self.min_hi),
                _p_log(init_max_hz, self.max_lo, self.max_hi),
            )
            self.raw_depth, self.raw_margin = (
                _p_lin(init_depth_pct, 0.0, 100.0),
                _p_lin(init_margin_db, -4.0, 20.0),
            )
            self.raw_att = _p_lin(
                min(self.att_hi, max(self.att_lo, init_att_ms)), self.att_lo, self.att_hi
            )
            self.raw_rel = _p_lin(
                min(self.rel_hi, max(self.rel_lo, init_rel_ms)), self.rel_lo, self.rel_hi
            )
            self.raw_mid_focus, self.raw_comp, self.raw_sc_gate = (
                _p_lin(init_mid_focus_pct, 90.0, 100.0),
                _p_lin(init_comp_pct, 0.0, 100.0),
                _p_lin(sc_gate_db, -54.0, -24.0),
            )
            self.raw_transient_trig = _p_lin(
                min(100.0, max(0.0, init_transient_trig_pct)), 0.0, 100.0
            )

    def decode(self) -> dict[str, torch.Tensor]:
        g = torch.clamp(self.gate, 0.0, 1.0)
        return {
            "gate": g,
            "max_cut_db": g * self.cut_cap_db,
            "min_hz": torch.exp(
                math.log(self.min_lo)
                + torch.sigmoid(self.raw_min_hz) * (math.log(self.min_hi) - math.log(self.min_lo))
            ),
            "max_hz": torch.exp(
                math.log(self.max_lo)
                + torch.sigmoid(self.raw_max_hz) * (math.log(self.max_hi) - math.log(self.max_lo))
            ),
            "depth": torch.sigmoid(self.raw_depth),
            "margin_db": -4.0 + 24.0 * torch.sigmoid(self.raw_margin),
            "att_ms": self.att_lo + (self.att_hi - self.att_lo) * torch.sigmoid(self.raw_att),
            "rel_ms": self.rel_lo + (self.rel_hi - self.rel_lo) * torch.sigmoid(self.raw_rel),
            "mid_focus": 0.90 + 0.10 * torch.sigmoid(self.raw_mid_focus),
            "comp_amt": torch.sigmoid(self.raw_comp),
            "sc_gate_db": -54.0 + 30.0 * torch.sigmoid(self.raw_sc_gate),
            "transient_trig": torch.sigmoid(self.raw_transient_trig),
        }

    def export_sliders(self) -> list[float]:
        d = {k: float(v.detach().item()) for k, v in self.decode().items()}
        lo = round(d["min_hz"], 0)
        return [
            lo,
            round(max(lo + 300.0, d["max_hz"]), 0),
            round(d["max_cut_db"], 2),
            round(d["depth"] * 100.0, 1),
            round(d["margin_db"], 2),
            round(d["att_ms"], 1),
            round(d["rel_ms"], 1),
            round(d["mid_focus"] * 100.0, 1),
            round(d["comp_amt"] * 100.0, 1),
            round(d["sc_gate_db"], 1),
            100.0,
            round(d["transient_trig"] * 100.0, 1),
        ]

    def _bark_gains(
        self,
        pmk: torch.Tensor,
        psk: torch.Tensor,
        ptk: torch.Tensor,
        sc_pwr: torch.Tensor,
        min_hz: torch.Tensor,
        max_hz: torch.Tensor,
        max_cut_db: torch.Tensor,
        depth: torch.Tensor,
        margin_db: torch.Tensor,
        att_ms: torch.Tensor,
        rel_ms: torch.Tensor,
        mid_focus: torch.Tensor,
        comp_amt: torch.Tensor,
        sc_gate_db: float | torch.Tensor,
        wet: float,
        transient_trig: float | torch.Tensor = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        dt, dev, nb = pmk.dtype, pmk.device, self.nb.unsqueeze(-1)
        trig = (
            transient_trig.to(device=dev, dtype=dt)
            if torch.is_tensor(transient_trig)
            else torch.tensor(float(transient_trig), dtype=dt, device=dev)
        )
        trig = torch.clamp(trig, 0.0, 1.0)
        pm_mid, pm_side, pt = (
            torch.matmul(self.B_mat, pmk),
            torch.matmul(self.B_mat, psk),
            torch.matmul(self.B_mat, ptk),
        )
        pm = 2.0 * (0.75 * pm_mid + 0.25 * pm_side)
        cm_spread = torch.matmul(self.S_bark, pm)
        sfm_db = (
            torch.matmul(self.B_mat, torch.log(pmk + psk + 1e-18)) / nb
            - torch.log((pm_mid + pm_side) / nb + 1e-18)
        ) * (10.0 / math.log(10.0))
        tm_db, pt_db = (
            10.0 * torch.log10(cm_spread + 1e-18)
            - (4.5 + 3.5 * torch.clamp((-sfm_db - 1.2) / 9.0, 0.0, 1.0)),
            10.0 * torch.log10(pt + 1e-18),
        )
        ex_b = (
            F.softplus(tm_db - pt_db + margin_db, beta=4.0)
            * torch.sigmoid(2.0 * (10.0 * torch.log10(sc_pwr + 1e-18).unsqueeze(-2) - sc_gate_db))
            * torch.sigmoid(2.0 * (pt_db - (sc_gate_db - 6.0)))
        )
        blame, log_fc = (
            pm * torch.matmul(self.S_bark.transpose(0, 1), ex_b / (cm_spread + 1e-18)),
            torch.log(self.bark_fc),
        )
        bark_mask = (
            torch.clamp((log_fc - torch.log(min_hz * 0.72)) / math.log(1.65), 0.0, 1.0)
            * torch.clamp((torch.log(max_hz * 1.25) - log_fc) / math.log(1.55), 0.0, 1.0)
        ).unsqueeze(-1)
        hop_s = HOP_JSFX / max(float(self.sr), 8000.0)
        att_floor = 0.010 * (1.0 - trig) + 0.002 * trig
        rel_floor = 0.035 * (1.0 - trig) + 0.025 * trig
        att_s, rel_s = att_ms * 0.001, rel_ms * 0.001
        att_eff = torch.maximum(att_s, att_floor) + 0.1 * (att_s - att_s.detach()) * (
            att_s < att_floor
        ).to(dt)
        rel_eff = torch.maximum(rel_s, rel_floor) + 0.1 * (rel_s - rel_s.detach()) * (
            rel_s < rel_floor
        ).to(dt)
        att_a = torch.exp(-hop_s / att_eff)
        rel_a = torch.exp(-hop_s / rel_eff)
        if float(trig.detach().item()) > 1e-6 or trig.requires_grad:
            sc_env = torch.sqrt(torch.clamp(sc_pwr, min=0.0) + 1e-18)
            sc_fast = ar_env(
                sc_env,
                math.exp(-hop_s / 0.002),
                math.exp(-hop_s / 0.035),
                init_val=0.0,
                direction=1,
            )
            sc_slow = ar_env(
                sc_env,
                math.exp(-hop_s / 0.220),
                math.exp(-hop_s / 0.220),
                init_val=0.0,
                direction=1,
            )
            trans_db = 20.0 * torch.log10((sc_fast + 1e-7) / (sc_slow + 1e-7))
            raw_tgate = torch.sigmoid(1.5 * (trans_db - 2.0))
            eff_tgate = ((1.0 - trig) + trig * raw_tgate).unsqueeze(-2)
        else:
            raw_tgate = torch.ones_like(sc_pwr)
            eff_tgate = torch.ones_like(sc_pwr).unsqueeze(-2)
        cut_m = torch.clamp(
            ar_env(
                _soft_min_cap(blame * depth * 0.30, max_cut_db, beta=4.0) * bark_mask * eff_tgate,
                att_a,
                rel_a,
                init_val=0.0,
                direction=1,
            ),
            min=0.0,
        )
        cut_s = cut_m * (1.0 - mid_focus)
        lost_pwr = F.relu(
            (
                pm_mid * (1.0 - torch.pow(10.0, -cut_m / 10.0))
                + pm_side * (1.0 - torch.pow(10.0, -cut_s / 10.0))
            ).sum(dim=-2)
        )
        unmasked_w = torch.sigmoid(12.0 * (0.35 - blame)) * self.cmask.unsqueeze(-1)
        comp_env = torch.clamp(
            ar_env(
                _soft_min_cap(
                    comp_amt
                    * 10.0
                    * torch.log10(
                        torch.clamp(
                            1.0 + lost_pwr / (((pm_mid + pm_side) * unmasked_w).sum(dim=-2) + 1e-9),
                            min=1e-6,
                        )
                    ),
                    torch.tensor(0.65, dtype=dt, device=dev),
                    beta=6.0,
                ),
                att_a,
                torch.tensor(math.exp(-hop_s / 0.140), dtype=dt, device=dev),
                init_val=0.0,
                direction=1,
            ),
            min=0.0,
        )
        lift = unmasked_w * comp_env.unsqueeze(-2)
        eff = F.pad(
            torch.stack([cut_m - lift, cut_s - lift], dim=-3).reshape(-1, N_BARK, cut_m.shape[-1]),
            (0, 0, 1, 1),
            mode="replicate",
        )
        sm = (0.20 * eff[:, :-2] + 0.60 * eff[:, 1:-1] + 0.20 * eff[:, 2:]).reshape(
            *cut_m.shape[:-2], 2, N_BARK, cut_m.shape[-1]
        )
        gm, gs = (
            torch.pow(10.0, -torch.matmul(self.Interp, sm[..., 0, :, :]) / 20.0),
            torch.pow(10.0, -torch.matmul(self.Interp, sm[..., 1, :, :]) / 20.0),
        )
        if wet < 0.9999:
            gm, gs = (1.0 - wet) + wet * gm, (1.0 - wet) + wet * gs
        return (
            gm,
            gs,
            {
                "cut_m_mean_db": cut_m.mean(),
                "cut_m_max_db": cut_m.max(),
                "comp_mean_db": comp_env.mean(),
                "trans_gate_mean": raw_tgate.mean(),
            },
        )

    def forward(
        self,
        zm_tgt: torch.Tensor,
        zs_tgt: torch.Tensor,
        zm_key: torch.Tensor,
        sc_frame_pwr: torch.Tensor,
        *,
        override_sliders: Sequence[float] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        dt, dev = zm_tgt.dtype, zm_tgt.device
        if override_sliders is not None:

            def t(v):
                return torch.tensor(float(v), dtype=dt, device=dev)

            min_hz, max_hz, max_cut_db, depth, margin_db = (
                t(override_sliders[0]),
                t(max(float(override_sliders[0]) + 300.0, float(override_sliders[1]))),
                t(override_sliders[2]),
                t(float(override_sliders[3]) * 0.01),
                t(override_sliders[4]),
            )
            att_ms, rel_ms, mid_focus, comp_amt, sc_gate_db, wet = (
                t(override_sliders[5]),
                t(override_sliders[6]),
                t(float(override_sliders[7]) * 0.01),
                t(float(override_sliders[8]) * 0.01),
                float(override_sliders[9]),
                float(override_sliders[10]) * 0.01,
            )
            transient_trig: float | torch.Tensor = (
                t(float(override_sliders[11]) * 0.01) if len(override_sliders) >= 12 else 0.0
            )
        else:
            d = self.decode()
            min_hz, max_hz, max_cut_db, depth, margin_db = (
                d["min_hz"],
                d["max_hz"],
                d["max_cut_db"],
                d["depth"],
                d["margin_db"],
            )
            att_ms, rel_ms, mid_focus, comp_amt, sc_gate_db, wet, transient_trig = (
                d["att_ms"],
                d["rel_ms"],
                d["mid_focus"],
                d["comp_amt"],
                d["sc_gate_db"],
                1.0,
                d["transient_trig"],
            )
        if (
            override_sliders is None
            and (not self.training)
            and float(max_cut_db.detach().item()) < 1e-5
        ):
            return (
                zm_tgt,
                zs_tgt,
                {
                    "cut_m_mean_db": torch.zeros((), dtype=dt, device=dev),
                    "comp_mean_db": torch.zeros((), dtype=dt, device=dev),
                },
            )
        gm, gs, info = self._bark_gains(
            spec_power(zm_tgt) * self.fft_pwr_norm,
            spec_power(zs_tgt) * self.fft_pwr_norm,
            spec_power(zm_key) * self.fft_pwr_norm,
            sc_frame_pwr,
            min_hz,
            max_hz,
            max_cut_db,
            depth,
            margin_db,
            att_ms,
            rel_ms,
            mid_focus,
            comp_amt,
            sc_gate_db,
            wet,
            transient_trig=transient_trig,
        )
        return zm_tgt * gm.unsqueeze(-1), zs_tgt * gs.unsqueeze(-1), info

    def forward_stereo(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        *,
        lo_hz: float,
        hi_hz: float,
        max_cut_db: torch.Tensor,
        depth_pct: torch.Tensor,
        mid_only: bool = True,
        margin_db: float = 4.0,
        att_ms: float = 5.0,
        rel_ms: float = 55.0,
        comp_pct: float = 50.0,
        sc_gate_db: float = -52.0,
        transient_trig_pct: float = 0.0,
    ) -> torch.Tensor:
        """Batched `[S, 2, N]` 24-Bark STFT unmasking delegating to cached stateless `bark_unmask_eq` `CompiledDspModule`."""
        from dsp_graph import compile_torch_module
        from dsp_graph.plugins import build_plugin, load_all_plugins

        if not hasattr(self, "_compiled_bark_cache"):
            self._compiled_bark_cache: dict[tuple[int, str], Any] = {}
        ck = (int(self.sr), str(dst.device))
        mod = self._compiled_bark_cache.get(ck)
        if mod is None:
            load_all_plugins()
            mod = compile_torch_module(
                build_plugin("bark_unmask_eq"),
                sr=int(self.sr),
                device=dst.device,
                fixed_params={
                    "min_hz": 180.0,
                    "max_hz": 6500.0,
                    "max_cut_db": 3.5,
                    "depth_pct": 45.0,
                    "margin_db": 4.0,
                    "att_ms": 5.0,
                    "rel_ms": 55.0,
                    "mid_focus_pct": 80.0,
                    "zero_sum_pct": 50.0,
                    "sc_gate_db": -52.0,
                    "wet_pct": 100.0,
                    "transient_trig_pct": 0.0,
                },
            )
            mod.raw_u.requires_grad_(False)
            self._compiled_bark_cache[ck] = mod
        ov: dict[str, torch.Tensor | float] = {
            "min_hz": float(lo_hz),
            "max_hz": float(max(float(lo_hz) + 300.0, float(hi_hz))),
            "max_cut_db": max_cut_db,
            "depth_pct": depth_pct,
            "margin_db": float(margin_db),
            "att_ms": float(att_ms),
            "rel_ms": float(rel_ms),
            "mid_focus_pct": 90.0 if mid_only else 0.0,
            "zero_sum_pct": float(comp_pct),
            "sc_gate_db": float(sc_gate_db),
            "wet_pct": 100.0,
            "transient_trig_pct": float(transient_trig_pct),
        }
        return mod(dst, key=src, param_overrides=ov)


DiffBarkUnmask = DiffBarkUnmaskEdge


@dataclass(frozen=True)
class EdgeSpec:
    name: str
    key_stem: str
    target_stem: str
    edge_type: str
    kwargs: dict[str, Any] = field(default_factory=dict)


def default_role_edges(
    stem_roles: Sequence[str],
    *,
    sub_mode: str = "bark_linear_phase",
    allow_sub_pocket_sc: bool = True,
    transient_mode: bool = True,
) -> list[EdgeSpec]:
    roles, edges, sub_type = (
        set(stem_roles),
        [],
        ("sub_pocket" if (sub_mode == "sub_pocket" and allow_sub_pocket_sc) else "bark_unmask"),
    )
    for tgt, cap, mono in (("All_Bass", 2.0, True), ("Rhythm_Guitars", 1.8, False)):
        if "Kick" in roles and tgt in roles:
            kw = (
                {"sub_mono": mono, "duck_cap_db": cap, "init_xover_hz": 115.0, "init_duck_db": 1.2}
                if sub_type == "sub_pocket"
                else {
                    "cut_cap_db": cap,
                    "min_hz_bounds": (55.0, 95.0),
                    "max_hz_bounds": (140.0, 210.0),
                    "init_min_hz": 60.0,
                    "init_max_hz": 175.0,
                    "init_cut_db": 1.2,
                    "init_depth_pct": 80.0,
                    "init_mid_focus_pct": 99.5,
                    "init_comp_pct": 0.0,
                    "sc_gate_db": -40.0,
                }
            )
            edges.append(EdgeSpec(f"kick_to_{tgt.lower()}_sub", "Kick", tgt, sub_type, kw))
    if "Snare" in roles and "Rhythm_Guitars" in roles:
        if transient_mode:
            # Fast-transient dual-pocket snare->guitars: 200 Hz body + 3 kHz crack (guitars stay full between hits)
            edges.append(
                EdgeSpec(
                    "snare_to_rhygtr_body_bark",
                    "Snare",
                    "Rhythm_Guitars",
                    "bark_unmask",
                    {
                        "cut_cap_db": 5.0,
                        "min_hz_bounds": (120.0, 220.0),
                        "max_hz_bounds": (280.0, 520.0),
                        "init_min_hz": 150.0,
                        "init_max_hz": 320.0,
                        "init_cut_db": 3.2,
                        "init_depth_pct": 85.0,
                        "init_margin_db": 6.0,
                        "init_att_ms": 3.0,
                        "init_rel_ms": 42.0,
                        "init_mid_focus_pct": 99.5,
                        "init_comp_pct": 80.0,
                        "sc_gate_db": -46.0,
                        "init_transient_trig_pct": 100.0,
                    },
                )
            )
            edges.append(
                EdgeSpec(
                    "snare_to_rhygtr_crack_bark",
                    "Snare",
                    "Rhythm_Guitars",
                    "bark_unmask",
                    {
                        "cut_cap_db": 6.5,
                        "min_hz_bounds": (1600.0, 2600.0),
                        "max_hz_bounds": (3600.0, 6500.0),
                        "init_min_hz": 2000.0,
                        "init_max_hz": 4500.0,
                        "init_cut_db": 4.5,
                        "init_depth_pct": 88.0,
                        "init_margin_db": 8.0,
                        "init_att_ms": 2.5,
                        "init_rel_ms": 38.0,
                        "init_mid_focus_pct": 99.8,
                        "init_comp_pct": 90.0,
                        "sc_gate_db": -46.0,
                        "init_transient_trig_pct": 100.0,
                    },
                )
            )
        else:
            edges.append(
                EdgeSpec(
                    "snare_to_rhygtr_bark",
                    "Snare",
                    "Rhythm_Guitars",
                    "bark_unmask",
                    {
                        "cut_cap_db": 6.5,
                        "min_hz_bounds": (1600.0, 2200.0),
                        "max_hz_bounds": (6500.0, 9500.0),
                        "init_min_hz": 1800.0,
                        "init_max_hz": 8500.0,
                        "init_cut_db": 4.5,
                        "init_depth_pct": 88.0,
                        "init_margin_db": 8.0,
                        "init_rel_ms": 36.0,
                        "init_mid_focus_pct": 99.8,
                        "init_comp_pct": 95.0,
                        "sc_gate_db": -46.0,
                    },
                )
            )
    if "Synths_Leads" in roles and "Rhythm_Guitars" in roles:
        edges.append(
            EdgeSpec(
                "synths_leads_to_rhygtr_bark",
                "Synths_Leads",
                "Rhythm_Guitars",
                "bark_unmask",
                {
                    "cut_cap_db": 6.5,
                    "min_hz_bounds": (2100.0, 2700.0),
                    "max_hz_bounds": (6500.0, 9500.0),
                    "init_min_hz": 2400.0,
                    "init_max_hz": 8500.0,
                    "init_cut_db": 4.5,
                    "init_depth_pct": 88.0,
                    "init_margin_db": 8.0,
                    "init_rel_ms": 36.0,
                    "init_mid_focus_pct": 99.8,
                    "init_comp_pct": 95.0,
                    "sc_gate_db": -33.0,
                },
            )
        )
    if "Vocal" in roles:
        for tgt, slug in (("Rhythm_Guitars", "rhygtr"), ("Synths_Leads", "synths")):
            if tgt in roles:
                edges.append(
                    EdgeSpec(
                        f"vocal_to_{slug}_bark",
                        "Vocal",
                        tgt,
                        "bark_unmask",
                        {
                            "cut_cap_db": 6.0,
                            "min_hz_bounds": (800.0, 1600.0),
                            "max_hz_bounds": (3200.0, 5200.0),
                            "init_min_hz": 1000.0,
                            "init_max_hz": 4000.0,
                            "init_cut_db": 4.0,
                            "init_depth_pct": 85.0,
                            "init_margin_db": 7.0,
                            "init_att_ms": 4.0 if transient_mode else 10.0,
                            "init_rel_ms": 50.0,
                            "init_mid_focus_pct": 99.5,
                            "init_comp_pct": 90.0,
                            "sc_gate_db": -42.0,
                            "init_transient_trig_pct": 65.0 if transient_mode else 0.0,
                        },
                    )
                )
    for lead_key in ("Lead_Guitars", "Lead_Guitar", "Guitar_Solo", "Lead_Gtr"):
        if lead_key in roles and "Rhythm_Guitars" in roles:
            edges.append(
                EdgeSpec(
                    "lead_guitar_to_rhygtr_bark",
                    lead_key,
                    "Rhythm_Guitars",
                    "bark_unmask",
                    {
                        "cut_cap_db": 5.5,
                        "min_hz_bounds": (900.0, 1600.0),
                        "max_hz_bounds": (3000.0, 4800.0),
                        "init_min_hz": 1200.0,
                        "init_max_hz": 3800.0,
                        "init_cut_db": 3.5,
                        "init_depth_pct": 85.0,
                        "init_margin_db": 6.0,
                        "init_att_ms": 8.0 if transient_mode else 10.0,
                        "init_rel_ms": 60.0,
                        "init_mid_focus_pct": 95.0,
                        "init_comp_pct": 50.0,
                        "sc_gate_db": -46.0,
                        "init_transient_trig_pct": 25.0 if transient_mode else 0.0,
                    },
                )
            )
            break
    return edges


class DiffUnmaskMatrix(nn.Module):
    """Sparse directed Cross-Stem Dynamic Unmasking Matrix `M_{i->j}(w, t)` with proximal L1 pruning."""

    def __init__(self, edge_specs: Sequence[EdgeSpec], sr: int = SR_DEFAULT) -> None:
        super().__init__()
        self.sr, self.edge_specs = int(sr), list(edge_specs)
        self.edges = nn.ModuleList(
            [
                DiffSubPocketEdge(s.key_stem, s.target_stem, sr=self.sr, **s.kwargs)
                if s.edge_type == "sub_pocket"
                else DiffBarkUnmaskEdge(s.key_stem, s.target_stem, sr=self.sr, **s.kwargs)
                if s.edge_type == "bark_unmask"
                else (_ for _ in ()).throw(ValueError(f"Unknown edge_type: {s.edge_type!r}"))
                for s in self.edge_specs
            ]
        )

    @classmethod
    def from_role_topology(
        cls,
        stem_roles: Sequence[str],
        *,
        sub_mode: str = "bark_linear_phase",
        allow_sub_pocket_sc: bool = True,
        sr: int = SR_DEFAULT,
    ) -> DiffUnmaskMatrix:
        return cls(
            default_role_edges(
                stem_roles, sub_mode=sub_mode, allow_sub_pocket_sc=allow_sub_pocket_sc
            ),
            sr=sr,
        )

    def gate_parameters(self) -> list[nn.Parameter]:
        return [e.gate for e in self.edges]

    def shape_parameters(self) -> list[nn.Parameter]:
        return [p for n, p in self.named_parameters() if not n.endswith(".gate")]

    def forward(
        self,
        bank: StemUnmaskBank,
        *,
        zm_override: Mapping[str, torch.Tensor] | None = None,
        zs_override: Mapping[str, torch.Tensor] | None = None,
        apply_sub_phase: bool = False,
    ) -> tuple[
        dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, dict[str, torch.Tensor]]
    ]:
        zm, zs, stats = (
            dict(zm_override if zm_override is not None else bank.zm),
            dict(zs_override if zs_override is not None else bank.zs),
            {},
        )
        for s, e in zip(self.edge_specs, self.edges, strict=False):
            if s.key_stem not in zm or s.target_stem not in zm:
                continue
            zm[s.target_stem], zs[s.target_stem], stats[s.name] = (
                e(
                    zm[s.target_stem],
                    zs[s.target_stem],
                    bank.bp95_blk[s.key_stem],
                    bank.tan_half_w,
                    bank.freqs_hz,
                    apply_phase=apply_sub_phase,
                )
                if isinstance(e, DiffSubPocketEdge)
                else e(
                    zm[s.target_stem],
                    zs[s.target_stem],
                    zm[s.key_stem],
                    bank.frame_mono_pwr[s.key_stem],
                )
            )
        return zm, zs, stats

    @torch.no_grad()
    def proximal_group_lasso_step(self, lr_gate: float, lam: float) -> None:
        for e in self.edges:
            if e.gate.grad is not None:
                e.gate.data.copy_(
                    torch.clamp(
                        e.gate.data - float(lr_gate) * e.gate.grad - float(lr_gate) * float(lam),
                        0.0,
                        1.0,
                    )
                )

    def active_summary(self, min_gate: float = 0.02) -> list[dict[str, Any]]:
        return [
            {
                "name": s.name,
                "edge": f"{s.key_stem}->{s.target_stem}",
                "type": s.edge_type,
                "active": bool(float(e.gate.detach().item()) >= min_gate),
                "gate": round(float(torch.clamp(e.gate.detach(), 0.0, 1.0).item()), 4),
                "sliders": e.export_sliders(),
                "params": {k: round(float(v.detach().item()), 4) for k, v in e.decode().items()},
            }
            for s, e in zip(self.edge_specs, self.edges, strict=False)
        ]

    def to_recipe_ops(
        self, role_track_map: Mapping[str, int], min_gate: float = 0.02
    ) -> list[dict[str, Any]]:
        ops, pair_chan, dst_next = [], {}, {}
        for s, e in zip(self.edge_specs, self.edges, strict=False):
            if (
                float(e.gate.detach().item()) < min_gate
                or s.key_stem not in role_track_map
                or s.target_stem not in role_track_map
            ):
                continue
            src_t, dst_t = int(role_track_map[s.key_stem]), int(role_track_map[s.target_stem])
            if (src_t, dst_t) not in pair_chan:
                ch = dst_next.get(dst_t, 2)
                dst_next[dst_t] = ch + 2
                pair_chan[(src_t, dst_t)] = ch
                ops.append(
                    {
                        "op": "add_send",
                        "track": dst_t,
                        "src_track": src_t,
                        "vol_db": 0.0,
                        "mode": 3,
                        "src_chan": 0,
                        "dst_chan": ch,
                        "note": f"DiffUnmask SC {s.key_stem}->{s.target_stem} (ch {ch + 1}/{ch + 2})",
                    }
                )
            ch = pair_chan[(src_t, dst_t)]
            op: dict[str, Any] = {
                "op": "insert_jsfx",
                "track": dst_t,
                "js_path": SUB_POCKET_JSFX if s.edge_type == "sub_pocket" else BARK_UNMASK_JSFX,
                "sliders": e.export_sliders(),
                "custom_name": f"DiffUnmask {s.name}",
            }
            if ch > 2:
                op["sc_dst_chan"] = ch
            ops.append(op)
        return ops

    compile_recipe_ops = to_recipe_ops


SparseUnmaskMatrix = DiffUnmaskMatrix


_STEREO_LEAD_ROLES: frozenset[str] = frozenset({"lead_guitar", "lead_vocal", "synth_lead", "lead"})
_STEREO_BED_ROLES: frozenset[str] = frozenset(
    {"bass", "snare", "rhythm_gtr", "synth", "pad", "guitar"}
)
_STEREO_MELODIC_ROLES: frozenset[str] = frozenset(
    {
        "lead_guitar",
        "lead_vocal",
        "synth_lead",
        "lead",
        "synth",
        "pad",
        "guitar",
        "vocal",
        "toms",
        "other",
    }
)


def _build_aa_fir_kernel(ds: int) -> np.ndarray:
    """Build symmetric odd-length Hamming-windowed sinc anti-aliasing FIR kernel for `ds`-x decimation."""
    d = max(1, int(ds))
    if d <= 1:
        return np.array([1.0], dtype=np.float32)
    half = 2 if d == 2 else max(4, d)
    k = np.arange(-half, half + 1, dtype=np.float64)
    fc_norm = 0.88 / float(d)
    win = 0.54 + 0.46 * np.cos(math.pi * k / float(half))
    h = np.sinc(fc_norm * k) * win
    return (h / np.sum(h)).astype(np.float32)


def _fir_inv_power_comp(freqs_hz: np.ndarray, sr_orig: float, kernel: np.ndarray) -> np.ndarray:
    """Exact inverse power response `|H_fir(f)|^-2` for symmetric odd-length anti-aliasing FIR kernel."""
    h = np.asarray(kernel, dtype=np.float64).reshape(-1)
    if len(h) <= 1:
        return np.ones_like(freqs_hz, dtype=np.float64)
    mid = len(h) // 2
    w = 2.0 * np.pi * np.asarray(freqs_hz, dtype=np.float64) / max(float(sr_orig), 1.0)
    resp = np.full_like(w, h[mid], dtype=np.float64)
    for m in range(1, mid + 1):
        resp = resp + 2.0 * h[mid + m] * np.cos(float(m) * w)
    return 1.0 / np.maximum(resp * resp, 0.12)


class DiffStereoUnmaskLoss(nn.Module):
    """Per-ear (L & R) 300 Hz - 5 kHz Bark cross-stem masking loss + full-mix L/R balance regularizer.

    Uses scale-invariant per-stem Bark normalization (zero fader/attenuation cheating) with binaural
    better-ear unmasking so competing center stems separate spatially in L/R and complementary EQ
    while a Huber L/R balance regularizer (delta=0.6 dB) keeps the summed mix balanced.
    """

    def __init__(
        self,
        sr: int = SR_DEFAULT,
        *,
        n_fft: int = N_FFT_JSFX,
        hop_length: int = 512,
        f_lo_hz: float = 300.0,
        f_hi_hz: float = 5000.0,
        w_unmask: float = 2.2,
        w_balance: float = 3.0,
        balance_delta_db: float = 0.6,
        better_ear_tau_db: float = 2.5,
        margin_db: float = 4.0,
        max_movable_stems: int = 6,
        downsample_factor: int | None = None,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        if downsample_factor is None:
            ds = 4 if self.sr >= 40000 else (2 if self.sr >= 22000 else 1)
        else:
            ds = max(1, int(downsample_factor))
        self.downsample_factor = ds
        self.sr_ds = max(4000, self.sr // ds)
        self.n_fft = max(64, int(n_fft) // ds)
        self.hop_length = max(16, int(hop_length) // ds)
        self.w_unmask = float(w_unmask)
        self.w_balance = float(w_balance)
        self.balance_delta_db = float(balance_delta_db)
        self.better_ear_tau_db = float(better_ear_tau_db)
        self.margin_db = float(margin_db)
        self.max_movable_stems = int(max_movable_stems)
        self.eps = float(eps)

        aa_kern = _build_aa_fir_kernel(ds)
        self.register_buffer("_aa_kern", torch.from_numpy(aa_kern).view(1, 1, -1))
        tbl = _precompute_bark_tables(self.sr_ds, n_fft=self.n_fft)
        fc = tbl["bark_fc"]
        sel = (fc >= float(f_lo_hz)) & (fc <= float(f_hi_hz))
        if not bool(np.any(sel)):
            sel = np.ones_like(fc, dtype=bool)
        b_mid = tbl["B_mat"][sel].astype(np.float64)
        b_mid = b_mid / np.maximum(b_mid.sum(axis=1, keepdims=True), 1.0)
        if ds > 1:
            freqs_ds = np.fft.rfftfreq(self.n_fft, d=1.0 / float(self.sr_ds))
            b_mid = b_mid * _fir_inv_power_comp(freqs_ds, float(self.sr_ds * ds), aa_kern)[None, :]
        self.register_buffer("B_mid", torch.from_numpy(b_mid.astype(np.float32)))
        self.register_buffer("bark_fc_mid", torch.from_numpy(fc[sel].astype(np.float32)))
        self.register_buffer(
            "_stft_win", torch.hann_window(self.n_fft, periodic=True, dtype=torch.float32)
        )

    def _batched_better_ear_loss(
        self,
        e_tgt: torch.Tensor,
        e_msk: torch.Tensor,
        u_tgt: torch.Tensor,
        u_msk: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized better-ear Bark masking penalty across all `[P, S, 2, B, T]` pairs with 0 CPU-GPU syncs."""
        eps = self.eps
        m_l = 10.0 * torch.log10((u_msk[:, :, 0] + eps) / (u_tgt[:, :, 0] + eps))
        m_r = 10.0 * torch.log10((u_msk[:, :, 1] + eps) / (u_tgt[:, :, 1] + eps))
        tau = self.better_ear_tau_db
        m_better = -tau * (
            torch.logsumexp(torch.stack([-m_l / tau, -m_r / tau], dim=0), dim=0) - math.log(2.0)
        )
        pen = F.softplus(m_better + self.margin_db, beta=0.7)

        e_t_m = 0.5 * (e_tgt[:, :, 0].detach() + e_tgt[:, :, 1].detach())
        e_m_m = 0.5 * (e_msk[:, :, 0].detach() + e_msk[:, :, 1].detach())
        t_pk = e_t_m.amax(dim=(-2, -1), keepdim=True).clamp(min=eps)
        m_pk = e_m_m.amax(dim=(-2, -1), keepdim=True).clamp(min=eps)
        act = (
            (e_t_m > t_pk * 1e-4) & (e_m_m > m_pk * 1e-4) & (e_t_m > 1e-10) & (e_m_m > 1e-10)
        ).to(pen.dtype)
        w_co = torch.sqrt((e_t_m * e_m_m).clamp(min=0.0) + eps) * act
        w_sum = w_co.sum(dim=(-2, -1), keepdim=True)
        valid = (w_sum.squeeze(-1).squeeze(-1) > 1e-9).to(pen.dtype)  # [P, S]
        w_norm = w_co / w_sum.clamp(min=1e-9)
        per_ps = (w_norm * pen).sum(dim=(-2, -1))
        return (per_ps * valid).sum() / valid.sum().clamp(min=1.0)

    def forward(
        self,
        nodes: Mapping[int, torch.Tensor],
        specs: Sequence[Any],
        mix_stereo: torch.Tensor,
        *,
        pan_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        dev, dt = mix_stereo.device, mix_stereo.dtype
        zero = torch.zeros((), dtype=dt, device=dev)

        # 1. Full-mix L/R balance regularizer (Huber loss on |L_dB - R_dB|, delta=0.6 dB)
        l_e = mix_stereo[:, 0].pow(2).mean(dim=-1)
        r_e = mix_stereo[:, 1].pow(2).mean(dim=-1)
        act_w = ((l_e + r_e) > 1e-10).to(dt)
        lr_diff_db = 10.0 * torch.log10((l_e + self.eps) / (r_e + self.eps))
        huber_bal = F.huber_loss(
            lr_diff_db, torch.zeros_like(lr_diff_db), delta=self.balance_delta_db, reduction="none"
        )
        l_balance = (huber_bal * act_w).sum() / act_w.sum().clamp(min=1.0)
        mean_abs_lr = (lr_diff_db.abs() * act_w).sum() / act_w.sum().clamp(min=1.0)

        # 2. Identify participating leaf stems purely from metadata + single host pan_mask check (0 GPU syncs)
        pm_list = pan_mask.detach().cpu().tolist() if pan_mask is not None else None
        lead_nodes: list[int] = []
        bed_nodes: list[int] = []
        mov_melodic: list[int] = []
        for i, sp in enumerate(specs):
            if getattr(sp, "is_bus", False) or i not in nodes:
                continue
            rl = str(getattr(sp, "role", "other"))
            p_ok = (
                (float(pm_list[i]) > 0.5)
                if pm_list is not None
                else bool(getattr(sp, "pan_ok", True))
            )
            if p_ok and rl in _STEREO_LEAD_ROLES:
                lead_nodes.append(i)
            if rl in _STEREO_BED_ROLES:
                bed_nodes.append(i)
            if p_ok and rl in _STEREO_MELODIC_ROLES:
                mov_melodic.append(i)

        # Keep only stems actually referenced by at least one competing pair (cuts STFT batch size!)
        mov_sel = mov_melodic[: self.max_movable_stems]
        used_leaves = sorted(set(lead_nodes) | set(bed_nodes) | set(mov_sel))
        if len(used_leaves) < 2:
            total = self.w_balance * l_balance
            return total, {
                "stereo_unmask_loss": zero,
                "lr_balance_loss": l_balance.detach(),
                "mix_lr_diff_db": mean_abs_lr.detach(),
                "n_pairs": zero,
            }

        pos_by_node = {ni: pos for pos, ni in enumerate(used_leaves)}
        x_cat = torch.stack([nodes[ni] for ni in used_leaves], dim=0)  # [M, S, 2, N]
        M, S, _C, N = x_cat.shape
        x_flat = x_cat.reshape(M * S * 2, N)
        if self.downsample_factor > 1 and self.downsample_factor * 64 <= N:
            kern = self._aa_kern.to(device=dev, dtype=dt)
            x_flat = F.conv1d(
                x_flat.unsqueeze(1),
                kern,
                stride=self.downsample_factor,
                padding=int(kern.shape[-1]) // 2,
            ).squeeze(1)
        n_eff = int(x_flat.shape[-1])
        n_fft_eff = min(self.n_fft, n_eff)
        hop_eff = min(self.hop_length, max(1, n_fft_eff // 2))
        win = (
            self._stft_win.to(device=dev, dtype=dt)
            if n_fft_eff == self.n_fft
            else torch.hann_window(n_fft_eff, periodic=True, dtype=dt, device=dev)
        )
        z = torch.stft(
            x_flat,
            n_fft=n_fft_eff,
            hop_length=hop_eff,
            win_length=n_fft_eff,
            window=win,
            center=True,
            return_complex=True,
        )
        n_f, n_t = int(z.shape[-2]), int(z.shape[-1])
        pwr = z.real * z.real + z.imag * z.imag  # [M*S*2, F, T]
        b_mat = self.B_mid.to(device=dev, dtype=dt)
        if b_mat.shape[-1] != n_f:
            b_mat = F.interpolate(
                b_mat.unsqueeze(0), size=n_f, mode="linear", align_corners=False
            ).squeeze(0)
        e_bark = torch.matmul(b_mat, pwr).reshape(
            M, S, 2, int(b_mat.shape[0]), n_t
        )  # [M, S, 2, B, T]
        u_bark = e_bark / (e_bark.mean(dim=(-3, -2, -1), keepdim=True).clamp(min=self.eps))

        e_tgt_parts: list[torch.Tensor] = []
        e_msk_parts: list[torch.Tensor] = []
        u_tgt_parts: list[torch.Tensor] = []
        u_msk_parts: list[torch.Tensor] = []

        # 2a. Featured leads vs composite core bed (bass + snare + synth + rhythm_gtr, excluding self)
        for li in lead_nodes:
            bed_excl = [pos_by_node[bi] for bi in bed_nodes if bi != li]
            if not bed_excl:
                continue
            lp = pos_by_node[li]
            e_bed = e_bark[bed_excl].sum(dim=0, keepdim=True)
            u_bed = e_bed / (e_bed.mean(dim=(-3, -2, -1), keepdim=True).clamp(min=self.eps))
            e_tgt_parts.append(e_bark[lp : lp + 1])
            e_msk_parts.append(e_bed)
            u_tgt_parts.append(u_bark[lp : lp + 1])
            u_msk_parts.append(u_bed)

        # 2b. Distinct movable melodic stems vs each other (vectorized gather in both directions)
        p_t: list[int] = []
        p_m: list[int] = []
        for a_i in range(len(mov_sel)):
            pa = pos_by_node[mov_sel[a_i]]
            for b_i in range(a_i + 1, len(mov_sel)):
                pb = pos_by_node[mov_sel[b_i]]
                p_t.extend((pa, pb))
                p_m.extend((pb, pa))
        if p_t:
            it_t = torch.tensor(p_t, dtype=torch.long, device=dev)
            im_t = torch.tensor(p_m, dtype=torch.long, device=dev)
            e_tgt_parts.append(e_bark.index_select(0, it_t))
            e_msk_parts.append(e_bark.index_select(0, im_t))
            u_tgt_parts.append(u_bark.index_select(0, it_t))
            u_msk_parts.append(u_bark.index_select(0, im_t))

        if e_tgt_parts:
            e_t_all = torch.cat(e_tgt_parts, dim=0)
            e_m_all = torch.cat(e_msk_parts, dim=0)
            u_t_all = torch.cat(u_tgt_parts, dim=0)
            u_m_all = torch.cat(u_msk_parts, dim=0)
            n_pairs = int(e_t_all.shape[0])
            l_unmask = self._batched_better_ear_loss(e_t_all, e_m_all, u_t_all, u_m_all)
        else:
            n_pairs = 0
            l_unmask = zero

        total = self.w_unmask * l_unmask + self.w_balance * l_balance
        return total, {
            "stereo_unmask_loss": l_unmask.detach(),
            "lr_balance_loss": l_balance.detach(),
            "mix_lr_diff_db": mean_abs_lr.detach(),
            "n_pairs": torch.tensor(float(n_pairs), dtype=dt, device=dev),
        }
