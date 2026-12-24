"""Differentiable Master DSP Primitives (`_DiffUnmaskEQ`, `_DiffSubContour`, `_SVF10_NAMES`)."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mix_alchemist.engine.diff_ar_ops import ar_env, cytomic_hp2_freqz, fft_apply_lti, frame_ar_env

_SVF10_NAMES: tuple[str, ...] = (
    "b01_35_db",
    "b02_70_db",
    "b03_140_db",
    "b04_280_db",
    "b05_560_db",
    "b06_1k1_db",
    "b07_2k2_db",
    "b08_4k2_db",
    "b09_7k8_db",
    "b10_13k5_db",
)
_BARK_EDGES = np.array(
    [
        20,
        100,
        200,
        300,
        400,
        510,
        630,
        770,
        920,
        1080,
        1270,
        1480,
        1720,
        2000,
        2320,
        2700,
        3150,
        3700,
        4400,
        5300,
        6400,
        7700,
        9500,
        12000,
        15500,
    ],
    dtype=np.float32,
)


def hp150_log_rms_env(
    x: torch.Tensor,
    sr: int,
    n_fft: int,
    *,
    att_s: float = 1.80,
    rel_s: float = 2.20,
    win_s: float = 0.050,
    floor_db: float = -60.0,
    warmup_blocks: int = 4,
) -> torch.Tensor:
    """150 Hz HPF, 50 ms pre-windowed dB-domain (log-RMS) macro-loudness tracker."""
    hp_qg = cytomic_hp2_freqz(150.0, sr, n_fft, x.device)
    hpl, hpr = fft_apply_lti(x[:, 0], hp_qg, n_fft), fft_apply_lti(x[:, 1], hp_qg, n_fft)
    p_hp = 0.5 * (hpl * hpl + hpr * hpr)
    hop = max(64, int(math.floor(sr * win_s)))
    B, N = p_hp.shape
    pad = (hop - (N % hop)) % hop
    xp = F.pad(p_hp, (0, pad), mode="replicate") if pad else p_hp
    nf = xp.shape[-1] // hop
    win_db = torch.clamp(10.0 * torch.log10(xp.view(B, nf, hop).mean(dim=-1) + 1e-14), min=floor_db)
    ws = hop / float(sr)
    nw = max(1, min(nf, int(warmup_blocks)))
    wa = math.exp(-ws / 0.04)
    if nw <= 1:
        return ar_env(
            win_db,
            math.exp(-ws / att_s),
            math.exp(-ws / rel_s),
            init_val=win_db[:, 0].detach(),
            direction=1,
        )
    # Mirror JSFX 200 ms initial warmup (4 x 50 ms fast 40 ms log-RMS) before slow macro tracking
    env_w = win_db[:, 0]
    warm_list = [env_w]
    for idx in range(1, nw):
        env_w = wa * env_w + (1.0 - wa) * win_db[:, idx]
        warm_list.append(env_w)
    warm_t = torch.stack(warm_list, dim=-1)
    if nw >= nf:
        return warm_t
    tail_t = ar_env(
        win_db[:, nw:],
        math.exp(-ws / att_s),
        math.exp(-ws / rel_s),
        init_val=env_w.detach(),
        direction=1,
    )
    return torch.cat([warm_t, tail_t], dim=-1)


def _quiet_guard_sm(
    x: torch.Tensor,
    sr: int,
    att_s: float,
    rel_s: float,
    glide_s: float,
    q_lo: float,
    q_hi: float,
) -> torch.Tensor:
    p_in = 0.5 * (x[:, 0] ** 2 + x[:, 1] ** 2)
    rms_db = 10.0 * torch.log10(
        torch.clamp(
            frame_ar_env(
                p_in,
                math.exp(-1.0 / (sr * att_s)),
                math.exp(-1.0 / (sr * rel_s)),
                hop=64,
                init_val=1e-12,
            ),
            min=1e-14,
        )
    )
    qt = torch.clamp((rms_db - q_lo) / max(q_hi - q_lo, 1.0), 0.0, 1.0)
    qg = math.exp(-1.0 / (sr * glide_s))
    return frame_ar_env(qt * qt * (3.0 - 2.0 * qt), qg, qg, hop=64, init_val=0.0)


class _DiffUnmaskEQ(nn.Module):
    """Exact differentiable `alchemist/auditory_unmask_eq` (native STFT + B*24 Metal/CPU AR)."""

    def __init__(
        self, sr: int = 44100, n_fft: int = 2048, hop: int = 512, device: torch.device | str = "cpu"
    ) -> None:
        super().__init__()
        self.sr, self.n_fft, self.hop = int(sr), int(n_fft), int(hop)
        half, bin_hz, dev = n_fft // 2, sr / n_fft, torch.device(device)
        self.register_buffer(
            "win", torch.hann_window(n_fft, periodic=True, dtype=torch.float32, device=dev)
        )
        sp = np.zeros((24, 24), dtype=np.float32)
        for i in range(24):
            for j in range(24):
                dz = (i - j) + 0.474
                sp[i, j] = 10.0 ** ((15.81 + 7.5 * dz - 17.5 * math.sqrt(1.0 + dz * dz)) / 10.0)
            sp[i] /= max(float(sp[i].sum()), 1e-10)
        B_mat, nb_arr, I_mat = (
            np.zeros((24, half + 1), dtype=np.float32),
            np.zeros(24, dtype=np.float32),
            np.zeros((half + 1, 24), dtype=np.float32),
        )
        for b in range(24):
            klo = max(1, min(half - 1, int(math.floor(_BARK_EDGES[b] / bin_hz + 0.5))))
            khi = max(
                klo, min(half - 1, int(math.floor(min(_BARK_EDGES[b + 1], sr * 0.48) / bin_hz)))
            )
            B_mat[b, klo : khi + 1] = 1.0
            nb_arr[b] = float(khi - klo + 1)
        for k in range(1, half):
            fk = k * bin_hz
            zp = max(
                0.0,
                min(
                    22.9999,
                    13.0 * math.atan(0.00076 * fk) + 3.5 * math.atan((fk / 7500.0) ** 2) - 0.5,
                ),
            )
            b0 = int(math.floor(zp))
            b1 = min(23, b0 + 1)
            I_mat[k, b0], I_mat[k, b1] = 1.0 - (zp - b0), zp - b0
        fk_arr = np.maximum(20.0, np.arange(half + 1, dtype=np.float32) * bin_hz)
        hp_r4 = (fk_arr / 150.0) ** 4
        hp_wt = (hp_r4 / (1.0 + hp_r4)).astype(np.float32)
        hp_wt[0] = 0.0
        hp_wt[half] = 0.0
        for nm, arr in (
            ("spread_mat", sp),
            ("B_mat", B_mat),
            ("nb_arr", nb_arr),
            ("bark_fc", np.sqrt(_BARK_EDGES[:-1] * _BARK_EDGES[1:])),
            ("fk_bins", fk_arr),
            ("hp_wt", hp_wt),
            ("bark_idx", np.arange(24, dtype=np.float32)),
            ("interp_mat", I_mat),
            ("bark_sm_kern", np.array([[[0.20, 0.60, 0.20]]], dtype=np.float32)),
        ):
            self.register_buffer(nm, torch.from_numpy(np.asarray(arr, dtype=np.float32)).to(dev))

    def forward(
        self,
        x: torch.Tensor,
        tame_pct: torch.Tensor,
        rec_pct: torch.Tensor,
        bright_tilt: torch.Tensor,
        max_move_db: torch.Tensor,
        *,
        low_lim_hz: float = 95.0,
        high_lim_hz: float = 14000.0,
        quiet_guard_db: float = -24.0,
    ) -> torch.Tensor:
        B, C, N = x.shape
        hop_s = self.hop / self.sr
        Z = torch.stft(
            x.reshape(B * C, N),
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.win,
            center=True,
            return_complex=True,
        ).reshape(B, C, self.n_fft // 2 + 1, -1)
        F_bins, T = Z.shape[-2], Z.shape[-1]
        pwr = (
            0.5
            * (Z[:, 0].real ** 2 + Z[:, 0].imag ** 2 + Z[:, 1].real ** 2 + Z[:, 1].imag ** 2)
            / ((self.n_fft * 0.25) ** 2)
            + 1e-18
        )
        hp_fp = (pwr[:, 1:-1, :] * self.hp_wt[1:-1].view(1, -1, 1)).sum(dim=1) / 3.0
        frame_db = torch.clamp(10.0 * torch.log10(hp_fp + 1e-18), min=-60.0)
        rms_db = ar_env(
            frame_db, math.exp(-hop_s / 1.500), math.exp(-hop_s / 2.000), frame_db[:, 0].detach(), 1
        )
        q_sc = torch.clamp((rms_db - float(quiet_guard_db)) / 8.0, 0.0, 1.0).unsqueeze(1)
        bB = torch.matmul(self.B_mat.unsqueeze(0), pwr)
        bE = 10.0 * torch.log10(bB + 1e-18)
        nb = self.nb_arr.view(1, 24, 1)
        sfm = (
            torch.matmul(self.B_mat.unsqueeze(0), torch.log(pwr)) / nb - torch.log(bB / nb + 1e-18)
        ) * (10.0 / math.log(10.0))
        alp, fk = torch.clamp((-sfm - 1.2) / 9.0, 0.0, 1.0), self.fk_bins.unsqueeze(0)
        cnt = (
            torch.pow(1000.0 / fk, ((3.15 - bright_tilt) / 3.0103).view(B, 1))
            * (1.0 + 0.85 * torch.pow(220.0 / fk, 1.15))
            / (1.0 + (fk / 4600.0) ** 3)
        )
        b_ref = 10.0 * torch.log10(torch.matmul(cnt, self.B_mat.T) + 1e-12)
        b_ref = b_ref - b_ref[:, 3:19].mean(1, keepdim=True)
        fc = self.bark_fc.unsqueeze(0)
        b_msk = (
            torch.clamp((torch.log(fc) - math.log(low_lim_hz * 0.70)) / math.log(1.90), 0.0, 1.0)
            * torch.clamp((math.log(high_lim_hz * 1.15) - torch.log(fc)) / math.log(1.45), 0.0, 1.0)
        ).unsqueeze(-1)
        cur_ro = (bE[:, 3:19, :] - b_ref[:, 3:19].unsqueeze(-1)).mean(1)
        ra = math.exp(-hop_s / 0.220)
        ro_env = ar_env(cur_ro, ra, ra, cur_ro[:, 0].detach(), 1)
        bT = 10.0 * torch.log10(torch.matmul(self.spread_mat.unsqueeze(0), bB) + 1e-18) - (
            alp * torch.clamp(14.5 + self.bark_idx.view(1, 24, 1), max=26.0) + (1.0 - alp) * 5.5
        )
        ri = ro_env.unsqueeze(1) + b_ref.unsqueeze(-1)
        up1 = F.relu(
            10.0
            * torch.log10(
                torch.diagonal(self.spread_mat, -1).view(1, 23, 1) * bB[:, :-1, :] + 1e-18
            )
            - bE[:, 1:, :]
            + 5.0
        )
        up2 = F.relu(
            10.0
            * torch.log10(
                torch.diagonal(self.spread_mat, -2).view(1, 22, 1) * bB[:, :-2, :] + 1e-18
            )
            - bE[:, 2:, :]
            + 7.0
        )
        m_tm = (
            0.72 * F.relu((bE - ri) - 0.6)
            + 0.28 * torch.clamp(F.pad(up1, (0, 0, 0, 1)) + 0.5 * F.pad(up2, (0, 0, 0, 2)), max=8.0)
        ) * (1.0 + 0.60 * (1.0 - alp))
        m_rc = torch.clamp((alp - 0.15) / 0.45, 0.0, 1.0) * (
            0.70 * F.relu((ri - bE) - 0.6) + 0.30 * torch.clamp(F.relu((bT + 4.0) - bE), max=6.0)
        )
        mm = max_move_db.view(B, 1, 1)
        raw_dg = (
            torch.clamp(
                (rec_pct * 0.01).view(B, 1, 1) * 0.85 * m_rc
                - (tame_pct * 0.01).view(B, 1, 1) * 0.95 * m_tm,
                min=-mm,
                max=0.80 * mm,
            )
            * b_msk
            * q_sc
        )
        wi = torch.pow(bB + 1e-12, 0.30) * b_msk
        dg = torch.clamp(
            raw_dg
            - ((wi * raw_dg).sum(1, keepdim=True) / torch.clamp(wi.sum(1, keepdim=True), min=1e-12))
            * b_msk,
            min=-mm,
            max=0.85 * mm,
        )
        b_sm = (
            F.conv1d(
                F.pad(dg.permute(0, 2, 1).reshape(B * T, 1, 24), (1, 1), mode="replicate"),
                self.bark_sm_kern,
            )
            .reshape(B, T, 24)
            .permute(0, 2, 1)
        )
        ga, gr = math.exp(-hop_s / 0.035), math.exp(-hop_s / 0.180)
        b_st = ar_env(F.relu(b_sm), ga, gr, 0.0, 1) - ar_env(F.relu(-b_sm), ga, gr, 0.0, 1)
        g_lin = torch.pow(10.0, torch.matmul(self.interp_mat.unsqueeze(0), b_st) / 20.0).unsqueeze(
            1
        )
        return torch.istft(
            (Z * g_lin).reshape(B * C, F_bins, T),
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.win,
            center=True,
            length=N,
        ).reshape(B, C, N)


class _DiffSubContour(nn.Module):
    """Exact differentiable `alchemist/sub_contour` (zero-recursion 21-tap Gaussian conv1d)."""

    def __init__(
        self,
        sr: int = 44100,
        n_fft: int = 4096,
        hop: int = 512,
        k_cap: int = 128,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.sr, self.n_fft, self.hop, self.k_cap = int(sr), int(n_fft), int(hop), int(k_cap)
        dev, dt_ms = torch.device(device), (hop / sr) * 1000.0
        self.register_buffer(
            "win", torch.hann_window(n_fft, periodic=True, dtype=torch.float32, device=dev)
        )
        self.register_buffer(
            "fhz", torch.arange(k_cap, dtype=torch.float32, device=dev) * (sr / n_fft)
        )
        dc_m = torch.ones(1, 1, k_cap, 1, dtype=torch.float32, device=dev)
        dc_m[:, :, 0, :] = 0.0
        self.register_buffer("dc_mask", dc_m)
        d = torch.arange(-10, 11, dtype=torch.float32, device=dev)
        kp, ks = (
            torch.exp(-0.5 * (d / (52.0 / dt_ms)) ** 2),
            torch.exp(-0.5 * (d / (105.0 / dt_ms)) ** 2),
        )
        self.register_buffer("ker_p", (kp / kp.sum()).view(1, 1, 21))
        self.register_buffer("ker_s", (ks / ks.sum()).view(1, 1, 21))

    def forward(
        self,
        x: torch.Tensor,
        contrast_pct: torch.Tensor,
        gain_db: torch.Tensor,
        high_freq_hz: torch.Tensor,
        *,
        low_freq_hz: float = 30.0,
        mode_smooth: float = 0.0,
        q_lo_db: float = -23.0,
        q_hi_db: float = -16.0,
    ) -> torch.Tensor:
        B, C, N = x.shape
        Z = torch.stft(
            x.reshape(B * C, N),
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.win,
            center=True,
            return_complex=True,
        ).reshape(B, C, self.n_fft // 2 + 1, -1)
        F_bins, T = Z.shape[-2], Z.shape[-1]
        Zs = Z[:, :, : self.k_cap, :]
        pw = Zs.real**2 + Zs.imag**2
        fhz, fhi = (
            self.fhz.view(1, 1, self.k_cap, 1),
            torch.clamp(high_freq_hz, min=low_freq_hz + 10.0).view(B, 1, 1, 1),
        )
        mw = (
            torch.clamp((fhz - 0.5 * low_freq_hz) / max(1.5 * low_freq_hz, 1.0), 0.0, 1.0)
            * torch.clamp((2.0 * fhi - fhz) / torch.clamp(1.5 * fhi, min=1.0), 0.0, 1.0)
            * self.dc_mask
        )
        w_sum, pw_f = (
            torch.clamp(mw.sum(dim=2, keepdim=True), min=1e-6),
            pw.reshape(B * C * self.k_cap, 1, T),
        )
        bg_p = F.conv1d(F.pad(pw_f, (10, 10)), self.ker_p).reshape(B, C, self.k_cap, T)
        if mode_smooth > 1e-4:
            bg_s = F.conv1d(F.pad(pw_f, (10, 10)), self.ker_s).reshape(B, C, self.k_cap, T)
            bg, fg = (
                (1.0 - mode_smooth) * bg_p + mode_smooth * bg_s,
                (1.0 - mode_smooth) * pw + mode_smooth * bg_s,
            )
        else:
            bg, fg = bg_p, pw
        bgm, fgm = torch.sqrt(bg + 1e-24), torch.sqrt(fg + 1e-24)
        den_l2 = (mw * bg).sum(2, keepdim=True)
        b_rms = torch.sqrt(den_l2 / w_sum + 1e-24)
        ref_sp = (
            0.88 * ((mw * bg * bgm).sum(2, keepdim=True) / (den_l2 + 1e-24)) + 0.12 * b_rms + 1e-12
        )
        rp, ms = (bgm / ref_sp) ** 2, float(mode_smooth)
        pk_g, span = (
            (1.0 - ms) * 1.50 + ms * 1.54,
            max((1.0 - ms) * 1.0417379 + ms * 0.3803843, 0.05),
        )
        r_tm = torch.clamp(
            0.50 * (fgm / (bgm + 0.12 * b_rms + 1e-12))
            + 0.50 * (torch.sqrt((mw * fg).sum(2, keepdim=True) / w_sum + 1e-24) / (b_rms + 1e-12)),
            0.25,
            6.0,
        )
        gp = (pk_g * (0.045 + 0.955 * (rp / (rp + 0.57 * 0.57)))) * (
            (1.0 - ms) * torch.pow(r_tm, 1.80) + ms
        )
        gp = torch.where(gp > 1.0, 1.0 + span * torch.tanh((gp - 1.0) / span), gp)
        gn = torch.clamp(
            (0.96 * (1.0 + 0.82 * ((0.44 * 0.44) / (rp + 0.44 * 0.44))))
            * ((1.0 - ms) * torch.pow(r_tm, -0.62) + ms),
            0.58,
            2.20,
        )
        cs = (contrast_pct * 0.01).view(B, 1, 1, 1)
        ca = torch.abs(cs)
        g_raw = (1.0 - ca) + ca * torch.where(cs >= 0.0, gp, gn)
        Z_d = F.pad(
            Zs * (mw * (g_raw * torch.pow(10.0, gain_db / 20.0).view(B, 1, 1, 1) - 1.0)),
            (0, 0, 0, F_bins - self.k_cap),
        )
        delta = torch.istft(
            Z_d.reshape(B * C, F_bins, T),
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.win,
            center=True,
            length=N,
        ).reshape(B, C, N)
        return (
            x
            + _quiet_guard_sm(x, self.sr, 0.120, 0.420, 0.350, q_lo_db, q_hi_db).unsqueeze(1)
            * delta
        )
