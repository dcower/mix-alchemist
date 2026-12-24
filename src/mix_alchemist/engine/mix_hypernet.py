"""Permutation-Equivariant Stem Set-Transformer Hypernetwork (`Alchemist 2.0` Phase 3).

Amortized zero-shot console prior `StemSetHyperNet` (~628k params, pure CPU/PyTorch)
mapping variable-count stem tokens `(B, K, 308)` + reference tokens `(B, R, 296)` to
S_K-equivariant per-stem controls `(B, K, 14)`, asymmetric zero-diagonal unmasking
matrices `(B, K, K, 3)`, and S_K-invariant pooled master/FDN controls `(B, 41)`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

D_STEM_IN, D_REF_IN, D_MODEL, N_HEADS, N_LAYERS = 308, 296, 128, 4, 2
D_PAIR, D_STEM_OUT, D_PAIR_OUT, D_MASTER_OUT = 64, 14, 3, 41
CHECKPOINT_SCHEMA = "mix_hypernet_v1"

STEM_PARAM_NAMES: tuple[str, ...] = (
    "fader_db",
    "pan_db",
    "delay_ms",
    "pol_theta",
    "hpf_gate",
    "eq_lm_db",
    "eq_pr_db",
    "eq_air_db",
    "eq_f0_oct",
    "eq_f1_oct",
    "eq_f2_oct",
    "eq_f3_oct",
    "fdn_room_send",
    "fdn_hall_send",
)
ROLE_NAMES: tuple[str, ...] = (
    "kick",
    "snare",
    "drum_other",
    "bass_sub",
    "bass_amp",
    "rhythm_gtr",
    "lead_gtr_solo",
    "vocal_lead",
    "vocal_bg",
    "keys_synth_pad",
    "perc_sfx",
    "unknown_bus",
)


@dataclass(frozen=True)
class HyperNetConfig:
    d_stem_in: int = D_STEM_IN
    d_ref_in: int = D_REF_IN
    d_model: int = D_MODEL
    n_heads: int = N_HEADS
    n_layers: int = N_LAYERS
    ff_mult: int = 2
    d_pair: int = D_PAIR
    d_stem_out: int = D_STEM_OUT
    d_pair_out: int = D_PAIR_OUT
    d_master_out: int = D_MASTER_OUT
    pair_init_bias: float = -2.2
    head_init_std: float = 0.02

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HyperNetConfig":
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


class SetTransformerBlock(nn.Module):
    """Pre-LN cross-stem self-attention + stem-to-reference cross-attention + FFN."""

    def __init__(self, d_model: int = D_MODEL, n_heads: int = N_HEADS, ff_mult: int = 2) -> None:
        super().__init__()
        self.ln1, self.sa = (
            nn.LayerNorm(d_model),
            nn.MultiheadAttention(d_model, n_heads, batch_first=True),
        )
        self.ln2, self.ln_r = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.ca, self.ln3 = (
            nn.MultiheadAttention(d_model, n_heads, batch_first=True),
            nn.LayerNorm(d_model),
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult), nn.GELU(), nn.Linear(d_model * ff_mult, d_model)
        )

    def forward(
        self, x: torch.Tensor, r: torch.Tensor, kpm: torch.Tensor | None = None
    ) -> torch.Tensor:
        h, rn = self.ln1(x), self.ln_r(r)
        x = x + self.sa(h, h, h, key_padding_mask=kpm, need_weights=False)[0]
        x = x + self.ca(self.ln2(x), rn, rn, need_weights=False)[0]
        return x + self.ffn(self.ln3(x))


class StemSetHyperNet(nn.Module):
    """Permutation-equivariant Stem Set-Transformer Hypernetwork (~628k params)."""

    def __init__(self, cfg: HyperNetConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or HyperNetConfig()
        c = self.cfg
        self.stem_in = nn.Sequential(nn.Linear(c.d_stem_in, c.d_model), nn.LayerNorm(c.d_model))
        self.ref_in = nn.Sequential(nn.Linear(c.d_ref_in, c.d_model), nn.LayerNorm(c.d_model))
        self.blocks = nn.ModuleList(
            [SetTransformerBlock(c.d_model, c.n_heads, c.ff_mult) for _ in range(c.n_layers)]
        )
        self.norm_out = nn.LayerNorm(c.d_model)
        self.stem_head = nn.Sequential(
            nn.Linear(c.d_model, c.d_model), nn.GELU(), nn.Linear(c.d_model, c.d_stem_out)
        )
        self.pair_q, self.pair_k = nn.Linear(c.d_model, c.d_pair), nn.Linear(c.d_model, c.d_pair)
        self.pair_w = nn.Parameter(torch.randn(c.d_pair_out, c.d_pair, c.d_pair) * (c.d_pair**-0.5))
        self.pair_b = nn.Parameter(torch.full((c.d_pair_out,), c.pair_init_bias))
        self.pma_seed = nn.Parameter(torch.randn(1, 1, c.d_model) * c.head_init_std)
        self.pma_attn, self.pma_ln = (
            nn.MultiheadAttention(c.d_model, c.n_heads, batch_first=True),
            nn.LayerNorm(c.d_model),
        )
        self.master_head = nn.Sequential(
            nn.Linear(c.d_model * 2, c.d_model), nn.GELU(), nn.Linear(c.d_model, c.d_master_out)
        )
        for head in (self.stem_head[-1], self.master_head[-1]):
            nn.init.normal_(head.weight, std=c.head_init_std)
            nn.init.zeros_(head.bias)
        if c.d_stem_out > 3:
            self.stem_head[-1].bias.data[3] = 2.0

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        stem_tokens: torch.Tensor,
        ref_token: torch.Tensor,
        stem_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict `(stem_params [B,K,14], unmask_matrix [B,K,K,3], master_params [B,41])`."""
        e_ref = ref_token.unsqueeze(1) if ref_token.ndim == 2 else ref_token
        B, K, _ = stem_tokens.shape
        mask_bool = (
            stem_mask.to(dtype=torch.bool, device=stem_tokens.device)
            if stem_mask is not None
            else None
        )
        kpm = (~mask_bool) if mask_bool is not None else None

        h, r = self.stem_in(stem_tokens), self.ref_in(e_ref)
        for blk in self.blocks:
            h = blk(h, r, kpm=kpm)
        h = self.norm_out(h)

        stem_params = torch.tanh(self.stem_head(h))
        logits = (
            torch.einsum("bik,ckl,bjl->bijc", self.pair_q(h), self.pair_w, self.pair_k(h))
            / math.sqrt(self.cfg.d_pair)
            + self.pair_b
        )
        eye = torch.eye(K, dtype=torch.bool, device=h.device).view(1, K, K, 1)
        unmask_matrix = torch.sigmoid(logits).masked_fill(eye, 0.0)

        if mask_bool is not None:
            v = mask_bool.unsqueeze(-1).to(h.dtype)
            stem_params, unmask_matrix = (
                stem_params * v,
                unmask_matrix * (v.unsqueeze(2) * v.unsqueeze(1)),
            )

        seed = self.pma_seed.expand(B, 1, self.cfg.d_model)
        pooled = self.pma_ln(
            seed + self.pma_attn(seed, h, h, key_padding_mask=kpm, need_weights=False)[0]
        ).squeeze(1)
        master_params = torch.tanh(self.master_head(torch.cat([pooled, r.mean(dim=1)], dim=-1)))
        return stem_params, unmask_matrix, master_params


def decode_stem_params(stem_params: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decode normalized `[-1, 1]` stem tensor `(..., 14)` into physical console bounds."""
    u = stem_params.clamp(-1.0, 1.0)
    return {
        "fader_db": u[..., 0] * 6.0,
        "pan_db": u[..., 1] * 2.5,
        "delay_ms": (u[..., 2] + 1.0) * 1.25,
        "pol_theta": (1.0 - u[..., 3]) * (0.5 * math.pi),
        "hpf_gate": (u[..., 4] + 1.0) * 0.5,
        "eq_gains_db": u[..., 5:8] * 3.8,
        "eq_freq_shift_oct": u[..., 8:12] * 0.35,
        "fdn_room_send": (u[..., 12] + 1.0) * 0.16,
        "fdn_hall_send": (u[..., 13] + 1.0) * 0.14,
    }


def extract_sparse_unmask_edges(
    unmask_matrix: torch.Tensor, threshold: float = 0.15, max_edges: int = 6
) -> list[dict[str, Any]]:
    """Prune `M [K, K, C]` (or `[1, K, K, C]`) to top-`max_edges` directed unmasking edges."""
    m = unmask_matrix[0] if unmask_matrix.ndim == 4 else unmask_matrix
    K, _, C = m.shape
    edges = [
        {"src": i, "dst": j, "channel": c, "weight": round(float(m[i, j, c].item()), 4)}
        for i in range(K)
        for j in range(K)
        if i != j
        for c in range(C)
        if float(m[i, j, c].item()) >= threshold
    ]
    edges.sort(key=lambda e: e["weight"], reverse=True)
    return edges[:max_edges]


def build_erb_filterbank(
    n_fft: int, sr: int = 44100, n_bands: int = 32, f_min: float = 30.0, f_max: float = 18000.0
) -> torch.Tensor:
    """Triangular ERB-spaced frequency weights `[n_bands, n_fft // 2 + 1]`."""
    freqs = torch.fft.rfftfreq(n_fft, 1.0 / sr)
    lo = 21.4 * math.log10(1.0 + 0.00437 * f_min)
    hi = 21.4 * math.log10(1.0 + 0.00437 * min(f_max, 0.49 * sr))
    e = (10.0 ** (torch.linspace(lo, hi, n_bands + 2) / 21.4) - 1.0) / 0.00437
    up = (freqs[None, :] - e[:-2, None]) / (e[1:-1, None] - e[:-2, None] + 1e-6)
    dn = (e[2:, None] - freqs[None, :]) / (e[2:, None] - e[1:-1, None] + 1e-6)
    w = torch.clamp(torch.minimum(up, dn), min=0.0)
    return w / (w.sum(dim=1, keepdim=True) + 1e-8)


def compute_erb_db(audio: torch.Tensor, erb_w: torch.Tensor) -> torch.Tensor:
    """Stereo-averaged log-power ERB profile `(..., n_bands)` from `(..., 2, N)` audio."""
    spec_pow = torch.fft.rfft(audio, dim=-1).abs().pow(2).mean(dim=-2)
    return 10.0 * torch.log10(
        torch.einsum("...f,bf->...b", spec_pow, erb_w.to(audio.device, audio.dtype)) + 1e-10
    )


def _compute_audio_stats(
    audio: torch.Tensor, ref_rms_db: torch.Tensor | None, sr: int
) -> torch.Tensor:
    """Compute 8 dynamics/stereo/phase features from `(..., 2, N)` stereo audio."""
    eps = 1e-8
    L, R = audio[..., 0, :], audio[..., 1, :]
    mid, side = 0.5 * (L + R), 0.5 * (L - R)
    rms = audio.pow(2).mean(dim=(-2, -1)).clamp(min=eps).sqrt()
    abs_db = 20.0 * torch.log10(rms + eps)
    rel_db = (abs_db - ref_rms_db) if ref_rms_db is not None else torch.zeros_like(abs_db)
    peak_db = 20.0 * torch.log10(audio.abs().amax(dim=(-2, -1)).clamp(min=eps))
    p99 = torch.quantile(audio.abs().flatten(start_dim=-2), 0.99, dim=-1).clamp(min=eps)
    ms_db = (
        20.0 * torch.log10((mid.pow(2).mean(-1).sqrt() + eps) / (side.pow(2).mean(-1).sqrt() + eps))
    ) / 12.0
    corr = (L * R).mean(-1) / ((L.pow(2).mean(-1).sqrt() * R.pow(2).mean(-1).sqrt()).clamp(min=eps))
    spec = torch.fft.rfft(audio, dim=-1)
    sub_mask = torch.fft.rfftfreq(audio.shape[-1], 1.0 / sr, device=audio.device) <= 150.0
    sL, sR = spec[..., 0, sub_mask], spec[..., 1, sub_mask]
    sub_corr = (sL * sR.conj()).real.sum(-1) / (
        (sL.abs().pow(2).sum(-1) * sR.abs().pow(2).sum(-1)).sqrt().clamp(min=eps)
    )
    transient_kp = (
        (audio[..., 1:] - audio[..., :-1]).pow(2).mean(dim=(-2, -1)).sqrt() / rms.clamp(min=eps)
    ) / 6.0
    return torch.stack(
        [
            rel_db / 12.0,
            (abs_db + 24.0) / 18.0,
            (peak_db - abs_db) / 15.0,
            (20.0 * torch.log10(p99) - abs_db) / 15.0,
            ms_db,
            corr,
            sub_corr,
            transient_kp,
        ],
        dim=-1,
    )


def _assemble_tokens(
    audio: torch.Tensor,
    sr: int,
    ref_rms_db: torch.Tensor | None,
    afx_emb: torch.Tensor | None,
    fx_emb: torch.Tensor | None,
    extra: torch.Tensor | None,
    d_out: int,
) -> torch.Tensor:
    B, M, _, N = audio.shape
    dev, dt = audio.device, audio.dtype
    erb_db = compute_erb_db(
        audio, build_erb_filterbank(N, sr=sr, n_bands=32).to(device=dev, dtype=dt)
    )
    erb_rel = (erb_db - erb_db.mean(dim=-1, keepdim=True)) / 20.0
    stats = _compute_audio_stats(audio, ref_rms_db, sr=sr)
    afx = (
        afx_emb.to(device=dev, dtype=dt)
        if afx_emb is not None
        else torch.zeros(B, M, 128, device=dev, dtype=dt)
    )
    fx = (
        fx_emb.to(device=dev, dtype=dt)
        if fx_emb is not None
        else torch.zeros(B, M, 128, device=dev, dtype=dt)
    )
    parts = [afx, fx, erb_rel, stats] + (
        [extra.to(device=dev, dtype=dt)] if extra is not None else []
    )
    tok = torch.cat(parts, dim=-1)
    if tok.shape[-1] < d_out:
        tok = F.pad(tok, (0, d_out - tok.shape[-1]))
    return torch.nan_to_num(tok[..., :d_out], nan=0.0, posinf=6.0, neginf=-6.0).clamp(-6.0, 6.0)


def extract_stem_feature_tokens(
    stems: torch.Tensor,
    sr: int = 44100,
    afx_emb: torch.Tensor | None = None,
    fx_emb: torch.Tensor | None = None,
    role_hints: torch.Tensor | None = None,
    active_window_tau: float = 2.0,
    d_stem_in: int = D_STEM_IN,
) -> torch.Tensor:
    """Extract `[B, K, 308]` stem tokens from `[B, K, 2, N]` or multi-window `[B, W, K, 2, N]` audio."""
    if stems.ndim == 5:
        B, W, K, C, N = stems.shape
        wt = extract_stem_feature_tokens(
            stems.reshape(B * W, K, C, N), sr, afx_emb, fx_emb, role_hints, d_stem_in=d_stem_in
        )
        rms = stems.pow(2).mean(dim=(-2, -1)).sqrt()
        alpha = torch.softmax(active_window_tau * torch.log(rms + 1e-6), dim=1).unsqueeze(-1)
        return (wt.reshape(B, W, K, -1) * alpha).sum(dim=1)
    B, K, _, _ = stems.shape
    mix_rms_db = 20.0 * torch.log10(
        stems.sum(dim=1).pow(2).mean(dim=(-2, -1)).clamp(min=1e-8).sqrt() + 1e-8
    )
    if role_hints is None:
        role_hints = F.one_hot(
            torch.full((B, K), len(ROLE_NAMES) - 1, device=stems.device), len(ROLE_NAMES)
        ).to(stems.dtype)
    return _assemble_tokens(
        stems, sr, mix_rms_db.unsqueeze(1), afx_emb, fx_emb, role_hints, d_stem_in
    )


def extract_ref_feature_tokens(
    ref_audio: torch.Tensor,
    sr: int = 44100,
    afx_emb: torch.Tensor | None = None,
    fx_emb: torch.Tensor | None = None,
    d_ref_in: int = D_REF_IN,
) -> torch.Tensor:
    """Extract `[B, R, 296]` reference tokens from `[B, 2, N]` or `[B, R, 2, N]` stereo audio."""
    ref = ref_audio.unsqueeze(1) if ref_audio.ndim == 3 else ref_audio
    return _assemble_tokens(ref, sr, None, afx_emb, fx_emb, None, d_ref_in)


def generate_degraded_selfplay_batch(
    clean_stems: torch.Tensor,
    sr: int = 44100,
    generator: torch.Generator | None = None,
    cross_song_prob: float = 0.5,
    include_tokens: bool = True,
) -> dict[str, Any]:
    """Synthesize raw-DAW degraded self-play batch (fader, mud, harsh/dull, phase, L-R, dry)."""
    B, K, _, N = clean_stems.shape
    dev, dt = clean_stems.device, clean_stems.dtype

    def _u(shape: tuple[int, ...], lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(shape, generator=generator, device=dev, dtype=dt)

    fader_db = _u((B, K), -7.0, 7.0) * (_u((B, K), 0.0, 1.0) < 0.90).to(dt)
    mud_db, mud_hz = (
        _u((B, K), 2.0, 6.0) * (_u((B, K), 0.0, 1.0) < 0.65).to(dt),
        _u((B, K), 140.0, 420.0),
    )
    harsh_db, harsh_hz = (
        _u((B, K), 2.5, 6.5) * (_u((B, K), 0.0, 1.0) < 0.45).to(dt),
        _u((B, K), 2200.0, 6500.0),
    )
    dull_db = _u((B, K), -4.0, -1.5) * (_u((B, K), 0.0, 1.0) < 0.35).to(dt)
    pol_sign = torch.where(
        _u((B, K), 0.0, 1.0) < 0.15,
        torch.tensor(-1.0, device=dev, dtype=dt),
        torch.tensor(1.0, device=dev, dtype=dt),
    )
    delay_ms = _u((B, K), 0.0, 2.2) * (_u((B, K), 0.0, 1.0) < 0.40).to(dt)
    lr_skew_db = _u((B, K), -2.0, 2.0) * (_u((B, K), 0.0, 1.0) < 0.35).to(dt)
    side_scale = torch.where(
        _u((B, K), 0.0, 1.0) < 0.45,
        _u((B, K), 0.35, 0.90),
        torch.ones((B, K), device=dev, dtype=dt),
    )
    premaster_db = _u((B, 1), -6.0, 2.0)

    freqs = torch.fft.rfftfreq(N, 1.0 / sr, device=dev, dtype=dt)
    lf = torch.log2(freqs.clamp(min=20.0)).view(1, 1, -1)
    eq_db = (
        mud_db.unsqueeze(-1)
        * torch.exp(-0.5 * ((lf - torch.log2(mud_hz).unsqueeze(-1)) / 0.6) ** 2)
        + harsh_db.unsqueeze(-1)
        * torch.exp(-0.5 * ((lf - torch.log2(harsh_hz).unsqueeze(-1)) / 0.35) ** 2)
        + dull_db.unsqueeze(-1) * torch.sigmoid((lf - math.log2(6500.0)) * 2.5)
    )
    gain = 10.0 ** ((fader_db + premaster_db) / 20.0) * pol_sign
    pan = 10.0 ** (torch.stack([lr_skew_db, -lr_skew_db], dim=-1) / 20.0)
    phase = torch.exp(-2j * math.pi * (delay_ms * 1e-3).unsqueeze(-1) * freqs.view(1, 1, -1))
    deg = torch.fft.irfft(
        torch.fft.rfft(clean_stems, dim=-1)
        * (gain.unsqueeze(-1) * pan).unsqueeze(-1)
        * (10.0 ** (eq_db / 20.0) * phase).unsqueeze(2),
        n=N,
        dim=-1,
    )
    mid, side = (
        0.5 * (deg[..., 0, :] + deg[..., 1, :]),
        0.5 * (deg[..., 0, :] - deg[..., 1, :]) * side_scale.unsqueeze(-1),
    )
    degraded_stems = torch.stack([mid + side, mid - side], dim=-2)

    clean_mix, degraded_mix = (
        torch.tanh(clean_stems.sum(dim=1)),
        torch.tanh(degraded_stems.sum(dim=1)),
    )
    is_cross = (
        (_u((B,), 0.0, 1.0) < cross_song_prob)
        if B > 1
        else torch.zeros(B, dtype=torch.bool, device=dev)
    )
    ref_mix = torch.where(
        is_cross.view(B, 1, 1), torch.roll(clean_mix, 1, dims=0) if B > 1 else clean_mix, clean_mix
    )
    out: dict[str, Any] = {
        "degraded_stems": degraded_stems,
        "clean_mix": clean_mix,
        "degraded_mix": degraded_mix,
        "ref_mix": ref_mix,
        "is_cross_ref": is_cross,
        "flaws": {
            "fader_db": fader_db,
            "mud_db": mud_db,
            "harsh_db": harsh_db,
            "pol_sign": pol_sign,
            "delay_ms": delay_ms,
            "lr_skew_db": lr_skew_db,
            "side_scale": side_scale,
        },
    }
    if include_tokens:
        out["stem_tokens"] = extract_stem_feature_tokens(degraded_stems, sr=sr)
        out["ref_tokens"] = extract_ref_feature_tokens(ref_mix, sr=sr)
    return out


def apply_differentiable_console(
    stems: torch.Tensor,
    stem_params: torch.Tensor,
    unmask_matrix: torch.Tensor,
    master_params: torch.Tensor,
    sr: int = 44100,
) -> torch.Tensor:
    """Lightweight differentiable CPU console for self-play training & sanity verification."""
    B, K, _, N = stems.shape
    freqs = torch.fft.rfftfreq(N, 1.0 / sr, device=stems.device, dtype=stems.dtype)
    lf = torch.log2(freqs.clamp(min=20.0)).view(1, 1, -1)
    p = decode_stem_params(stem_params)
    fader, pol = 10.0 ** (p["fader_db"] / 20.0), torch.cos(p["pol_theta"])
    pan = 10.0 ** (torch.stack([p["pan_db"], -p["pan_db"]], dim=-1) / 20.0)
    phase = torch.exp(-2j * math.pi * (p["delay_ms"] * 1e-3).unsqueeze(-1) * freqs.view(1, 1, -1))
    f0, f1, f2, f3 = (
        math.log2(85.0) + p["eq_freq_shift_oct"][..., 0:1],
        math.log2(260.0) + p["eq_freq_shift_oct"][..., 1:2],
        math.log2(3200.0) + p["eq_freq_shift_oct"][..., 2:3],
        math.log2(7500.0) + p["eq_freq_shift_oct"][..., 3:4],
    )
    eq_db = (
        -12.0 * p["hpf_gate"].unsqueeze(-1) * torch.sigmoid((f0 - lf) * 4.0)
        + p["eq_gains_db"][..., 0:1] * torch.exp(-0.5 * ((lf - f1) / 0.7) ** 2)
        + p["eq_gains_db"][..., 1:2] * torch.exp(-0.5 * ((lf - f2) / 0.7) ** 2)
        + p["eq_gains_db"][..., 2:3] * torch.sigmoid((lf - f3) * 2.0)
    )
    X_eq = (
        torch.fft.rfft(stems, dim=-1)
        * ((fader * pol).unsqueeze(-1) * pan).unsqueeze(-1)
        * (10.0 ** (eq_db / 20.0) * phase).unsqueeze(2)
    )
    unmask_cut = (unmask_matrix[..., 0].sum(dim=1).clamp(0.0, 1.0) * 0.30).view(B, K, 1, 1)
    send_wet = (p["fdn_room_send"] + p["fdn_hall_send"]).clamp(0.0, 0.5).view(B, K, 1, 1)
    mix_X = (X_eq * (1.0 - unmask_cut) * (1.0 + 0.15 * send_wet)).sum(dim=1)
    tilt = 10.0 ** (
        (master_params[:, 0:1] * 3.0 * ((lf.squeeze(1) - math.log2(1000.0)) / 4.0)).unsqueeze(1)
        / 20.0
    )
    return torch.tanh(
        torch.fft.irfft(mix_X * tilt, n=N, dim=-1)
        * (10.0 ** (master_params[:, 1].view(B, 1, 1) * 3.0 / 20.0))
    )


def save_checkpoint(
    path: str | Path,
    model: StemSetHyperNet,
    optimizer: torch.optim.Optimizer | None = None,
    step: int = 0,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save `StemSetHyperNet` weights, config, and optional training state to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema": CHECKPOINT_SCHEMA,
        "config": model.cfg.to_dict(),
        "step": int(step),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "metadata": dict(metadata or {}),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    path: str | Path, map_location: str | torch.device = "cpu", strict: bool = True
) -> tuple[StemSetHyperNet, dict[str, Any]]:
    """Load `StemSetHyperNet` and metadata dictionary from checkpoint."""
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=True)
    if ckpt.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError(f"Unsupported checkpoint schema: {ckpt.get('schema')!r}")
    model = StemSetHyperNet(HyperNetConfig.from_dict(ckpt["config"])).to(map_location)
    model.load_state_dict(ckpt["state_dict"], strict=strict)
    return model, {
        "schema": ckpt["schema"],
        "step": int(ckpt.get("step", 0)),
        "metadata": ckpt.get("metadata", {}),
        "optimizer_state_dict": ckpt.get("optimizer_state_dict"),
    }
