"""Pure-PyTorch Differentiable Multi-Ref Dual Geometry, HTDemucs Stem DNA & Micro-Dynamics Losses."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mix_alchemist.engine.diff_ar_ops import resolve_device

SR_DEFAULT = 44100
ERB16_N = 16
MICRO_BANDS_4: tuple[tuple[float, float], ...] = (
    (40.0, 140.0),
    (140.0, 600.0),
    (1200.0, 5000.0),
    (5000.0, 14000.0),
)
STEM_ERB_PASSBANDS: dict[str, tuple[float, float]] = {
    "drums": (40.0, 10000.0),
    "bass": (35.0, 2500.0),
    "harmonic": (100.0, 8000.0),
    "guitar": (100.0, 8000.0),
    "vocals": (150.0, 9000.0),
}
STEM_MS_PASSBANDS: dict[str, tuple[float, float]] = {
    "drums": (300.0, 10000.0),
    "harmonic": (150.0, 8000.0),
    "guitar": (150.0, 8000.0),
    "vocals": (250.0, 8000.0),
}


def project_simplex_last(v: torch.Tensor) -> torch.Tensor:
    """Exact Euclidean projection onto the probability simplex along the last dimension."""
    k = v.shape[-1]
    u, _ = torch.sort(v, dim=-1, descending=True)
    cssv = torch.cumsum(u, dim=-1) - 1.0
    ind = torch.arange(1, k + 1, device=v.device, dtype=v.dtype)
    cond = u - cssv / ind > 0
    rho = cond.to(torch.long).sum(dim=-1, keepdim=True).clamp(min=1)
    theta = torch.gather(cssv, -1, rho - 1) / rho.to(v.dtype)
    return torch.clamp(v - theta, min=0.0)


@torch.no_grad()
def solve_simplex_weights_4step(x: torch.Tensor, R_mat: torch.Tensor) -> torch.Tensor:
    """Detached 4-step Euclidean simplex projection solving min_{a in Delta_K} ||x - R^T a||_2^2."""
    k, d = int(R_mat.shape[0]), int(R_mat.shape[1])
    x_f = x.detach().reshape(-1, d)
    if k <= 1:
        return torch.ones((*x.shape[:-1], 1), dtype=x.dtype, device=x.device)
    if k == 2:
        diff = R_mat[0] - R_mat[1]
        denom = (diff * diff).sum().clamp(min=1e-8)
        a0 = torch.clamp(((x_f - R_mat[1]) * diff).sum(dim=-1) / denom, 0.0, 1.0)
        return torch.stack([a0, 1.0 - a0], dim=-1).reshape(*x.shape[:-1], 2)
    gram = R_mat @ R_mat.T
    lip = float(torch.linalg.norm(gram, ord="fro").item()) + 1e-6
    step = 1.0 / lip
    rhs = x_f @ R_mat.T
    alpha = torch.full((x_f.shape[0], k), 1.0 / float(k), dtype=x.dtype, device=x.device)
    for _ in range(4):
        grad = alpha @ gram - rhs
        alpha = project_simplex_last(alpha - step * grad)
    return alpha.reshape(*x.shape[:-1], k)


def compute_corridor_box_torch(
    R_mat: torch.Tensor, *, margin_scale: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-band feasible box [lo, hi] with m(K)=1.0/0.75/0.50 & Tukey clamp for K>=5."""
    k = int(R_mat.shape[0])
    m = (1.0 if k <= 1 else (0.75 if k == 2 else 0.50)) * float(margin_scale)
    if k >= 5:
        q1 = torch.quantile(R_mat, 0.25, dim=0)
        q3 = torch.quantile(R_mat, 0.75, dim=0)
        iqr = torch.clamp(q3 - q1, min=1e-6)
        r_cl = torch.clamp(R_mat, min=q1 - 1.5 * iqr, max=q3 + 1.5 * iqr)
        return r_cl.amin(dim=0) - m, r_cl.amax(dim=0) + m
    return R_mat.amin(dim=0) - m, R_mat.amax(dim=0) + m


def corridor_huber_loss(
    x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, *, delta: float = 0.5
) -> torch.Tensor:
    """Differentiable per-band feasible corridor loss: exact 0.0 inside [lo, hi]."""
    exc = F.relu(lo - x) + F.relu(x - hi)
    return F.huber_loss(exc, torch.zeros_like(exc), reduction="none", delta=float(delta)).mean(
        dim=-1
    )


def dual_geometry_multi_ref_loss(
    x: torch.Tensor,
    R_mat: torch.Tensor,
    *,
    lo: torch.Tensor | None = None,
    hi: torch.Tensor | None = None,
    delta: float = 0.5,
    margin_scale: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Dual Geometry: 0.60 * L_corridor + 0.40 * L_hull (4-step detached simplex projection)."""
    if lo is None or hi is None:
        lo, hi = compute_corridor_box_torch(R_mat, margin_scale=margin_scale)
    l_corr = corridor_huber_loss(x, lo, hi, delta=delta)
    if int(R_mat.shape[0]) < 2:
        return l_corr, {"l_corr": l_corr, "l_hull": torch.zeros_like(l_corr)}
    alpha = solve_simplex_weights_4step(x, R_mat)
    proj = torch.einsum("...k,kd->...d", alpha, R_mat)
    l_hull = torch.sqrt(((x - proj) ** 2).mean(dim=-1) + 1e-8)
    return 0.60 * l_corr + 0.40 * l_hull, {"l_corr": l_corr, "l_hull": l_hull, "alpha": alpha}


def _build_erb16_matrix(freqs: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    hi = min(16000.0, 0.45 * float(sr))
    e_lo, e_hi = 21.4 * math.log10(1.0 + 0.00437 * 35.0), 21.4 * math.log10(1.0 + 0.00437 * hi)
    edges = (10.0 ** (np.linspace(e_lo, e_hi, ERB16_N + 1) / 21.4) - 1.0) / 0.00437
    mat = np.zeros((ERB16_N, len(freqs)), dtype=np.float32)
    for i in range(ERB16_N):
        m = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if np.any(m):
            mat[i, m] = 1.0
    return mat, edges.astype(np.float32)


class DiffStemRefLoss(nn.Module):
    """Differentiable HTDemucs Stem-DNA Loss: balance, masked ERB-16, kick-bass sub & stem M/S."""

    def __init__(
        self,
        stem_dna: Mapping[str, Any],
        *,
        sr: int = SR_DEFAULT,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        self.sr, self.dev = int(sr), resolve_device(device)
        self.available = bool(stem_dna and stem_dna.get("stem_dna_available"))
        self.stem_dna = dict(stem_dna or {})
        self.n_fft, self.hop = 4096, 1024
        self.register_buffer(
            "win",
            torch.hann_window(self.n_fft, periodic=True, dtype=torch.float32, device=self.dev),
        )
        freqs = np.fft.rfftfreq(self.n_fft, d=1.0 / float(self.sr)).astype(np.float32)
        erb_mat, edges = _build_erb16_matrix(freqs, self.sr)
        self.register_buffer("M_erb16", torch.from_numpy(erb_mat).to(self.dev))

        def _m(lo, hi):
            return torch.from_numpy(
                ((freqs >= lo) & (freqs < min(hi, 0.49 * self.sr))).astype(np.float32)
            ).to(self.dev)

        self.register_buffer("m_sub_kb", _m(35.0, 100.0))
        self.register_buffer("m_b_sub", _m(35.0, 95.0))
        self.register_buffer("m_b_grw", _m(150.0, 600.0))
        self.register_buffer("m_d_lo", _m(45.0, 120.0))
        self.register_buffer("m_d_sn", _m(1500.0, 5000.0))
        for nm, (lo, hi) in STEM_ERB_PASSBANDS.items():
            # Strictly zero out frequencies outside the stem's high-SDR passband before ERB pooling
            f_ok = ((freqs >= lo) & (freqs <= min(hi, 0.49 * self.sr))).astype(np.float32)
            self.register_buffer(f"f_pb_{nm}", torch.from_numpy(f_ok).to(self.dev))
            self.register_buffer(
                f"M_erb_{nm}", torch.from_numpy(erb_mat * f_ok[None, :]).to(self.dev)
            )
            b_ok = ((edges[:-1] >= lo * 0.999) & (edges[1:] <= hi * 1.001)).astype(np.float32)
            self.register_buffer(f"bmask_{nm}", torch.from_numpy(b_ok).to(self.dev))
        for nm, (lo, hi) in STEM_MS_PASSBANDS.items():
            self.register_buffer(f"ms_mask_{nm}", _m(lo, hi))

    def _psd_ms(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim == 3:
            x = x.unsqueeze(0)
        b, s, c, n = x.shape
        x3 = x.reshape(b * s, c, n)
        if n < self.n_fft:
            x3 = F.pad(x3, (0, self.n_fft - n))
        zl = torch.stft(
            x3[:, 0],
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.win,
            center=False,
            return_complex=True,
        )
        zr = torch.stft(
            x3[:, 1],
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.win,
            center=False,
            return_complex=True,
        )
        zm, zs = 0.5 * (zl + zr), 0.5 * (zl - zr)
        norm_s = float(self.n_fft) * float((self.win**2).sum().item())
        pm = (zm.real**2 + zm.imag**2).mean(dim=-1).reshape(b, s, -1) * (2.0 / norm_s)
        ps = (zs.real**2 + zs.imag**2).mean(dim=-1).reshape(b, s, -1) * (2.0 / norm_s)
        return pm, ps

    def _stem_rms_db(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(0)
        return 10.0 * torch.log10((x**2).mean(dim=(-2, -1)).clamp(min=1e-12))

    def forward(
        self,
        stems: Mapping[str, torch.Tensor | None],
        *,
        mix_inst_rms_db: torch.Tensor,
        loud_mask: torch.Tensor | None = None,
        is_raw_multitrack: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        dev, dt = mix_inst_rms_db.device, mix_inst_rms_db.dtype
        b, s = mix_inst_rms_db.shape
        z0 = torch.zeros(b, dtype=dt, device=dev)
        if not self.available:
            return z0, {"l_stem_bal": z0, "l_stem_erb": z0, "l_sub_arch": z0, "l_stem_ms": z0}
        lm = (
            torch.ones((1, s), dtype=dt, device=dev)
            if loud_mask is None
            else loud_mask.to(dev, dt).view(1, s)
        )
        lm_d = lm.sum(dim=1).clamp(min=1.0)
        ref_stems = self.stem_dna.get("stems") or {}
        l_bal = z0.clone()
        l_erb = z0.clone()
        l_ms = z0.clone()
        psds: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        for nm in ("drums", "bass", "harmonic", "guitar", "vocals"):
            y = stems.get(nm)
            r_info = ref_stems.get(nm) or {}
            if y is None or not bool(r_info.get("reliable")):
                continue
            pm, ps = self._psd_ms(y)
            f_pb = getattr(self, f"f_pb_{nm}")
            # Passband-isolated RMS so out-of-band Demucs bleed (e.g. bass >2.5 kHz) has zero gradient
            pb_pwr = ((pm + ps) * f_pb.view(1, 1, -1)).sum(dim=-1)
            rms_db = 10.0 * torch.log10(pb_pwr.clamp(min=1e-12))
            # Gate strictly by song_stem_active * ref_stem_active (zero gradient on silent/absent stems)
            s_act = ((rms_db > (mix_inst_rms_db - 26.0)) & (rms_db > -55.0)).to(dt) * lm
            if float(s_act.sum().item()) < 0.5:
                continue
            s_act_d = s_act.sum(dim=1).clamp(min=1.0)
            rel_db = rms_db - mix_inst_rms_db

            if nm == "vocals":
                v_lo, v_hi = (
                    self.stem_dna.get("vocal_vs_inst_lo"),
                    self.stem_dna.get("vocal_vs_inst_hi"),
                )
                if v_lo is not None and v_hi is not None:
                    v_exc = F.relu(float(v_lo) - rel_db) + F.relu(rel_db - float(v_hi))
                    l_bal = (
                        l_bal
                        + (2.5 if is_raw_multitrack else 1.0)
                        * (
                            F.huber_loss(
                                v_exc, torch.zeros_like(v_exc), reduction="none", delta=0.5
                            )
                            * s_act
                        ).sum(1)
                        / s_act_d
                    )
            else:
                r_lo, r_hi = r_info.get("rel_lufs_inst_lo"), r_info.get("rel_lufs_inst_hi")
                if r_lo is not None and r_hi is not None:
                    bal_w = (
                        2.8
                        if is_raw_multitrack
                        else (0.0 if nm in ("guitar", "harmonic") else 0.45)
                    )
                    if bal_w > 0.0:
                        b_exc = F.relu(float(r_lo) - rel_db) + F.relu(rel_db - float(r_hi))
                        l_bal = (
                            l_bal
                            + bal_w
                            * (
                                F.huber_loss(
                                    b_exc, torch.zeros_like(b_exc), reduction="none", delta=0.5
                                )
                                * s_act
                            ).sum(1)
                            / s_act_d
                        )

            psds[nm] = (pm, ps)
            M_e = getattr(self, f"M_erb_{nm}")
            bmask = getattr(self, f"bmask_{nm}")
            n_ok = bmask.sum().clamp(min=1.0)
            # Zero out out-of-passband bins BEFORE log so gradients outside passband are exact 0.0
            e_band = torch.matmul(pm, M_e.T)
            e_db = torch.where(
                bmask.view(1, 1, -1) > 0.5,
                10.0 * torch.log10(e_band.clamp(min=1e-12)),
                torch.zeros_like(e_band),
            )
            e_mean = (e_db * bmask.view(1, 1, -1)).sum(dim=-1, keepdim=True) / n_ok
            e_shape = (e_db - e_mean) * bmask.view(1, 1, -1)

            if r_info.get("erb16_refs"):
                r_refs = torch.tensor(r_info["erb16_refs"], dtype=dt, device=dev) * bmask.unsqueeze(
                    0
                )
                r_lo_t = torch.tensor(r_info["erb16_lo"], dtype=dt, device=dev)
                r_hi_t = torch.tensor(r_info["erb16_hi"], dtype=dt, device=dev)
                exc = (F.relu(r_lo_t - e_shape) + F.relu(e_shape - r_hi_t)) * bmask.view(1, 1, -1)
                l_c = (
                    F.huber_loss(exc, torch.zeros_like(exc), reduction="none", delta=0.5).sum(
                        dim=-1
                    )
                    / n_ok
                )
                dists = torch.sqrt(
                    (
                        ((e_shape.unsqueeze(2) - r_refs.view(1, 1, -1, ERB16_N)) ** 2)
                        * bmask.view(1, 1, 1, -1)
                    ).sum(dim=-1)
                    / n_ok
                    + 1e-8
                )
                tau = 1.2
                l_sm = -tau * torch.logsumexp(-dists / tau, dim=-1) + tau * math.log(
                    float(r_refs.shape[0])
                )
                l_erb = (
                    l_erb
                    + 1.8 * ((0.65 * l_c + 0.35 * F.relu(l_sm - 1.0)) * s_act).sum(1) / s_act_d
                )

            if (
                nm in STEM_MS_PASSBANDS
                and r_info.get("ms_lo") is not None
                and r_info.get("ms_hi") is not None
            ):
                ms_m = getattr(self, f"ms_mask_{nm}")
                ms_db = 10.0 * torch.log10(
                    (ps * ms_m).sum(dim=-1).clamp(min=1e-12)
                    / (pm * ms_m).sum(dim=-1).clamp(min=1e-12)
                )
                dom = s_act * (rel_db > -12.0).to(dt)
                if float(dom.sum().item()) >= 0.5:
                    m_exc = F.relu(float(r_info["ms_lo"]) - ms_db) + F.relu(
                        ms_db - float(r_info["ms_hi"])
                    )
                    l_ms = l_ms + 1.2 * (
                        F.huber_loss(m_exc, torch.zeros_like(m_exc), reduction="none", delta=0.5)
                        * dom
                    ).sum(1) / dom.sum(1).clamp(min=1.0)

        l_sub = z0.clone()
        sa = self.stem_dna.get("sub_arch") or {}
        if "drums" in psds and "bass" in psds and "kick_vs_bass_sub_db" in sa:
            kb = 10.0 * torch.log10(
                (psds["drums"][0] * self.m_sub_kb).sum(-1).clamp(min=1e-12)
                / (psds["bass"][0] * self.m_sub_kb).sum(-1).clamp(min=1e-12)
            )
            box = sa["kick_vs_bass_sub_db"]
            l_sub = (
                l_sub
                + 1.6
                * (
                    F.huber_loss(
                        F.relu(float(box["lo"]) - kb) + F.relu(kb - float(box["hi"])),
                        torch.zeros_like(kb),
                        reduction="none",
                        delta=0.5,
                    )
                    * lm
                ).sum(1)
                / lm_d
            )
        if "bass" in psds and "bass_sub_vs_growl_db" in sa:
            bg = 10.0 * torch.log10(
                (psds["bass"][0] * self.m_b_sub).sum(-1).clamp(min=1e-12)
                / (psds["bass"][0] * self.m_b_grw).sum(-1).clamp(min=1e-12)
            )
            box = sa["bass_sub_vs_growl_db"]
            l_sub = (
                l_sub
                + 1.4
                * (
                    F.huber_loss(
                        F.relu(float(box["lo"]) - bg) + F.relu(bg - float(box["hi"])),
                        torch.zeros_like(bg),
                        reduction="none",
                        delta=0.5,
                    )
                    * lm
                ).sum(1)
                / lm_d
            )
        if "drums" in psds and "drum_low_vs_snap_db" in sa:
            ds = 10.0 * torch.log10(
                (psds["drums"][0] * self.m_d_lo).sum(-1).clamp(min=1e-12)
                / (psds["drums"][0] * self.m_d_sn).sum(-1).clamp(min=1e-12)
            )
            box = sa["drum_low_vs_snap_db"]
            l_sub = (
                l_sub
                + 1.2
                * (
                    F.huber_loss(
                        F.relu(float(box["lo"]) - ds) + F.relu(ds - float(box["hi"])),
                        torch.zeros_like(ds),
                        reduction="none",
                        delta=0.5,
                    )
                    * lm
                ).sum(1)
                / lm_d
            )

        tot = l_bal + l_erb + l_sub + l_ms
        return tot, {
            "l_stem_bal": l_bal,
            "l_stem_erb": l_erb,
            "l_sub_arch": l_sub,
            "l_stem_ms": l_ms,
        }


class DiffMicroDynamicsLoss(nn.Module):
    """Differentiable 4-band 10ms vs 300ms RMS crest + 2-zone MPS (2-8 Hz, 8-32 Hz) corridor loss."""

    def __init__(
        self,
        *,
        crest4_lo: Sequence[float] | None = None,
        crest4_hi: Sequence[float] | None = None,
        mps2_lo: Sequence[float] | None = None,
        mps2_hi: Sequence[float] | None = None,
        drums_crest4_lo: Sequence[float] | None = None,
        drums_crest4_hi: Sequence[float] | None = None,
        sr: int = SR_DEFAULT,
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        self.sr, self.dev = int(sr), resolve_device(device)
        self.has_c4 = crest4_lo is not None and crest4_hi is not None
        self.has_mps2 = mps2_lo is not None and mps2_hi is not None
        self.has_dr_c4 = drums_crest4_lo is not None and drums_crest4_hi is not None
        if self.has_c4:
            self.register_buffer(
                "c4_lo", torch.tensor(list(crest4_lo), dtype=torch.float32, device=self.dev)
            )
            self.register_buffer(
                "c4_hi", torch.tensor(list(crest4_hi), dtype=torch.float32, device=self.dev)
            )
        if self.has_mps2:
            self.register_buffer(
                "mps2_lo", torch.tensor(list(mps2_lo), dtype=torch.float32, device=self.dev)
            )
            self.register_buffer(
                "mps2_hi", torch.tensor(list(mps2_hi), dtype=torch.float32, device=self.dev)
            )
        if self.has_dr_c4:
            self.register_buffer(
                "dr_c4_lo",
                torch.tensor(list(drums_crest4_lo), dtype=torch.float32, device=self.dev),
            )
            self.register_buffer(
                "dr_c4_hi",
                torch.tensor(list(drums_crest4_hi), dtype=torch.float32, device=self.dev),
            )

    def extract_4band_crest(self, x4: torch.Tensor) -> torch.Tensor:
        """Compute differentiable 4-band 10ms vs 300ms RMS crest ratio (p90 active) `[B, S, 4]`."""
        b, s, _c, n = x4.shape
        hop10 = max(1, int(round(0.010 * self.sr)))
        n_h = max(4, n // hop10)
        xm = 0.5 * (x4[:, :, 0, : n_h * hop10] + x4[:, :, 1, : n_h * hop10]).reshape(
            b * s, n_h * hop10
        )
        X = torch.fft.rfft(xm, dim=-1)
        freqs = torch.fft.rfftfreq(
            xm.shape[-1], d=1.0 / float(self.sr), device=x4.device, dtype=x4.dtype
        )
        cols: list[torch.Tensor] = []
        i90 = max(0, min(n_h - 1, int(round(0.90 * (n_h - 1)))))
        for lo, hi in MICRO_BANDS_4:
            m = ((freqs >= lo) & (freqs < min(hi, 0.49 * self.sr))).to(x4.dtype)
            xb = torch.fft.irfft(X * m.unsqueeze(0), n=xm.shape[-1], dim=-1)
            p10 = (xb.reshape(b * s, n_h, hop10) ** 2).mean(dim=-1)
            p300 = F.avg_pool1d(
                F.pad(p10.unsqueeze(1), (15, 14), mode="replicate"), kernel_size=30, stride=1
            ).squeeze(1)
            r_db = 10.0 * torch.log10(p10.clamp(min=1e-10) / p300.clamp(min=1e-10))
            r_s, _ = torch.sort(r_db, dim=-1)
            cols.append(r_s[:, max(0, i90 - 1) : min(n_h, i90 + 2)].mean(dim=-1))
        return torch.stack(cols, dim=-1).reshape(b, s, 4)

    def extract_2zone_mps(self, x4: torch.Tensor) -> torch.Tensor:
        """Compute differentiable 2-zone MPS (`[2-8 Hz groove, 8-32 Hz transient]`) `[B, S, 2]`."""
        b, s, _c, n = x4.shape
        hop10 = max(1, int(round(0.010 * self.sr)))
        n_h = max(4, n // hop10)
        xm = 0.5 * (x4[:, :, 0, : n_h * hop10] + x4[:, :, 1, : n_h * hop10]).reshape(
            b * s, n_h, hop10
        )
        env10 = torch.sqrt((xm**2).mean(dim=-1) + 1e-10)
        e_mod = torch.fft.rfft(env10 - env10.mean(dim=-1, keepdim=True), dim=-1).abs() ** 2
        f_mod = torch.fft.rfftfreq(n_h, d=0.010, device=x4.device)
        e_tot = e_mod.sum(dim=-1).clamp(min=1e-12)
        gr = torch.sqrt(
            (e_mod * ((f_mod >= 2.0) & (f_mod < 8.0)).to(x4.dtype)).sum(-1) / e_tot + 1e-8
        )
        tr = torch.sqrt(
            (e_mod * ((f_mod >= 8.0) & (f_mod <= 32.0)).to(x4.dtype)).sum(-1) / e_tot + 1e-8
        )
        return torch.stack([gr, tr], dim=-1).reshape(b, s, 2)

    def forward(
        self,
        x4: torch.Tensor,
        *,
        drums_bus: torch.Tensor | None = None,
        loud_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        b, s = x4.shape[0], x4.shape[1]
        dev, dt = x4.device, x4.dtype
        z0 = torch.zeros(b, dtype=dt, device=dev)
        lm = (
            torch.ones((1, s), dtype=dt, device=dev)
            if loud_mask is None
            else loud_mask.to(dev, dt).view(1, s)
        )
        lm_d = lm.sum(dim=1).clamp(min=1.0)
        l_c4 = z0.clone()
        l_m2 = z0.clone()
        l_dr = z0.clone()
        c4 = self.extract_4band_crest(x4) if self.has_c4 else None
        m2 = self.extract_2zone_mps(x4) if self.has_mps2 else None
        if c4 is not None:
            l_c4 = (
                1.8
                * (
                    corridor_huber_loss(
                        c4, self.c4_lo.view(1, 1, 4), self.c4_hi.view(1, 1, 4), delta=0.5
                    )
                    * lm
                ).sum(1)
                / lm_d
            )
        if m2 is not None:
            l_m2 = (
                6.0
                * (
                    corridor_huber_loss(
                        m2, self.mps2_lo.view(1, 1, 2), self.mps2_hi.view(1, 1, 2), delta=0.05
                    )
                    * lm
                ).sum(1)
                / lm_d
            )
        if self.has_dr_c4 and drums_bus is not None:
            db4 = drums_bus.unsqueeze(0) if drums_bus.ndim == 3 else drums_bus
            if float((db4**2).mean().detach().item()) > 1e-8:
                dc4 = self.extract_4band_crest(db4)
                l_dr = (
                    1.5
                    * (
                        corridor_huber_loss(
                            dc4, self.dr_c4_lo.view(1, 1, 4), self.dr_c4_hi.view(1, 1, 4), delta=0.5
                        )
                        * lm
                    ).sum(1)
                    / lm_d
                )
        tot = l_c4 + l_m2 + l_dr
        return tot, {"l_micro_crest4": l_c4, "l_micro_mps2": l_m2, "l_micro_drums": l_dr}
