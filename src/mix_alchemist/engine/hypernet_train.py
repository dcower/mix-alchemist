"""Pure-CPU self-play de-mixing trainer for `StemSetHyperNet` (`Alchemist 2.0` Phase 3).

Trains `StemSetHyperNet` to invert raw-DAW stem degradations (fader, mud, harshness,
dullness, pan/L-R skew, polarity, delay, stereo collapse) and recover target ERB, M-S,
and sub-150 Hz balance through `apply_differentiable_console` on pure CPU.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from mix_alchemist.engine import mix_hypernet as mh

DEFAULT_LU_STEMS_DIR = Path.home() / ".cache" / "mix_alchemist" / "demo_stems"
DEFAULT_HB_STEMS_DIR = Path.home() / ".cache" / "mix_alchemist" / "bench_stems"
DEFAULT_LU_TRAIN_STARTS: tuple[float, ...] = (400.0, 795.0, 1130.0)
DEFAULT_LU_VAL_STARTS: tuple[float, ...] = (270.0, 1020.0, 1425.0)
DEFAULT_HB_VAL_STARTS: tuple[float, ...] = (2.0, 10.0, 18.0)


@dataclass(frozen=True)
class SelfPlayTrainConfig:
    epochs: int = 12
    steps_per_epoch: int = 50
    pool_batches: int = 64
    batch_size: int = 4
    lr: float = 1e-3
    weight_decay: float = 1e-4
    sr: int = 44100
    n_erb_bands: int = 32
    w_erb: float = 1.0
    w_erb_shape: float = 0.40
    w_ms: float = 0.05
    w_lr: float = 0.10
    w_sub: float = 0.15
    w_unmask: float = 0.10
    w_delay_reg: float = 0.10
    delay_grad_scale: float = 0.02
    cross_song_prob: float = 0.0
    augment_k: bool = True
    augment_target: bool = True
    grad_clip: float = 1.0
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_stem_windows(
    stem_dir: str | Path,
    starts_s: Sequence[float],
    *,
    n_samples: int = 8192,
    sr: int = 44100,
    max_stems: int | None = None,
) -> tuple[torch.Tensor, list[str]]:
    """Load windowed float32 stereo clips `[W, K, 2, N]` from a stem WAV directory."""
    paths = sorted(p for p in Path(stem_dir).glob("*.wav") if not p.name.startswith("."))[
        :max_stems
    ]
    if not paths:
        raise FileNotFoundError(f"No stem WAV files found in {stem_dir}")
    windows: list[torch.Tensor] = []
    for t0 in starts_s:
        stems_w: list[np.ndarray] = []
        for p in paths:
            info = sf.info(str(p))
            src_sr, src_n = (
                int(info.samplerate),
                max(1, int(round(n_samples * info.samplerate / sr))),
            )
            st = max(0, min(int(round(float(t0) * src_sr)), max(0, info.frames - src_n)))
            data, _ = sf.read(str(p), start=st, frames=src_n, dtype="float32", always_2d=True)
            x = (data.T if data.shape[1] >= 2 else np.repeat(data.T, 2, axis=0))[:2]
            if src_sr != sr and x.shape[1] > 1:
                xq, xp = np.linspace(0.0, 1.0, n_samples), np.linspace(0.0, 1.0, x.shape[1])
                x = np.stack([np.interp(xq, xp, x[c]).astype(np.float32) for c in range(2)], axis=0)
            if x.shape[1] < n_samples:
                x = np.pad(x, ((0, 0), (0, n_samples - x.shape[1])))
            stems_w.append(np.ascontiguousarray(x[:, :n_samples], dtype=np.float32))
        windows.append(torch.from_numpy(np.stack(stems_w, axis=0)))
    return torch.stack(windows, dim=0), [p.stem for p in paths]


def _normalize_clip_list(stem_clips: torch.Tensor | Sequence[torch.Tensor]) -> list[torch.Tensor]:
    items = [stem_clips] if isinstance(stem_clips, torch.Tensor) else list(stem_clips)
    clips: list[torch.Tensor] = []
    for c in items:
        ct = c.detach().to(device="cpu", dtype=torch.float32)
        if ct.ndim == 3:
            clips.append(ct)
        elif ct.ndim == 4:
            clips.extend(ct[i] for i in range(ct.shape[0]))
        else:
            raise ValueError(f"Expected 3D [K,2,N] or 4D [W,K,2,N] tensor, got {tuple(ct.shape)}")
    if not clips:
        raise ValueError("stem_clips must contain at least one 3D/4D tensor")
    return clips


def _group_stems(clip: torch.Tensor, k_target: int, gen: torch.Generator) -> torch.Tensor:
    k = clip.shape[0]
    if k <= k_target:
        return clip
    perm = torch.randperm(k, generator=gen)
    grouped = clip[perm[:k_target]].clone()
    for src_i, dst_g in zip(
        perm[k_target:].tolist(),
        torch.randint(0, k_target, (k - k_target,), generator=gen).tolist(),
        strict=False,
    ):
        grouped[dst_g] = grouped[dst_g] + clip[src_i]
    return grouped


def _augment_clean_batch(
    clips: list[torch.Tensor],
    batch_size: int,
    sr: int,
    gen: torch.Generator,
    *,
    augment_k: bool,
    augment_target: bool,
) -> torch.Tensor:
    picked = [clips[i] for i in torch.randint(0, len(clips), (batch_size,), generator=gen).tolist()]
    n_min, k_min = min(c.shape[-1] for c in picked), min(c.shape[0] for c in picked)
    k_target = k_min
    if augment_k and k_min > 8 and float(torch.rand((), generator=gen)) < 0.60:
        choices = [k for k in (6, 8, 10, 12, 16, min(20, k_min - 1)) if k < k_min]
        k_target = (
            choices[int(torch.randint(0, len(choices), (1,), generator=gen))] if choices else k_min
        )
    batch = torch.stack([_group_stems(c[..., :n_min], k_target, gen) for c in picked], dim=0)
    if augment_target:
        B, _, _, N = batch.shape
        rms = batch.sum(dim=1).pow(2).mean(dim=(-2, -1)).clamp(min=1e-8).sqrt()
        tgt_db = -24.0 + 17.0 * torch.rand((B,), generator=gen)
        batch = batch * ((10.0 ** (tgt_db / 20.0)) / rms.clamp(min=1e-5)).view(B, 1, 1, 1)
        lf = (torch.log2(torch.fft.rfftfreq(N, 1.0 / sr).clamp(min=20.0)) - math.log2(1000.0)) / 4.0
        tilt = (-2.2 + 4.4 * torch.rand((B, 1, 1, 1), generator=gen)) * lf.view(1, 1, 1, -1)
        batch = torch.fft.irfft(
            torch.fft.rfft(batch, dim=-1) * (10.0 ** (tilt / 20.0)), n=N, dim=-1
        )
    return batch


def _ms_and_sub_metrics(
    audio: torch.Tensor, sr: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    eps, L, R = 1e-6, audio[..., 0, :], audio[..., 1, :]
    ms_db = 20.0 * torch.log10(
        ((0.5 * (L + R)).pow(2).mean(-1).clamp(min=eps * eps).sqrt() + eps)
        / ((0.5 * (L - R)).pow(2).mean(-1).clamp(min=eps * eps).sqrt() + eps)
    )
    lr_db = 20.0 * torch.log10(
        (L.pow(2).mean(-1).clamp(min=eps * eps).sqrt() + eps)
        / (R.pow(2).mean(-1).clamp(min=eps * eps).sqrt() + eps)
    )
    spec = torch.fft.rfft(audio, dim=-1)
    sL, sR = (
        spec[..., 0, torch.fft.rfftfreq(audio.shape[-1], 1.0 / sr, device=audio.device) <= 150.0],
        spec[..., 1, torch.fft.rfftfreq(audio.shape[-1], 1.0 / sr, device=audio.device) <= 150.0],
    )
    sub_db = 10.0 * torch.log10(0.5 * (sL.abs().pow(2).mean(-1) + sR.abs().pow(2).mean(-1)) + 1e-10)
    sub_corr = (sL * sR.conj()).real.sum(-1) / (
        (sL.abs().pow(2).sum(-1) * sR.abs().pow(2).sum(-1)).sqrt().clamp(min=1e-8)
    )
    return ms_db, lr_db, sub_db, sub_corr


def build_selfplay_tokens(
    stems: torch.Tensor,
    ref_audio: torch.Tensor,
    *,
    sr: int = 44100,
    erb_w: torch.Tensor | None = None,
    role_hints: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact `S_K`-equivariant, `K`-invariant residual tokens `(stem_tokens, ref_tokens)`."""
    ref = ref_audio.mean(dim=1) if ref_audio.ndim == 4 else ref_audio
    n = min(stems.shape[-1], ref.shape[-1])
    stems_n, ref_n = stems[..., :n], ref[..., :n]
    _B, K, _, N = stems_n.shape
    ew = (
        erb_w
        if (erb_w is not None and erb_w.shape[-1] == N // 2 + 1)
        else mh.build_erb_filterbank(N, sr=sr, n_bands=32)
    ).to(device=stems_n.device, dtype=stems_n.dtype)
    deg_mix = torch.tanh(stems_n.sum(dim=1))
    S_f, M_f, R_f = (
        torch.fft.rfft(stems_n, dim=-1),
        torch.fft.rfft(deg_mix, dim=-1),
        torch.fft.rfft(ref_n, dim=-1),
    )
    s_pow = torch.einsum("bkf,cf->bkc", S_f.abs().pow(2).mean(-2), ew)
    m_pow, r_pow = (
        torch.einsum("bf,cf->bc", M_f.abs().pow(2).mean(-2), ew),
        torch.einsum("bf,cf->bc", R_f.abs().pow(2).mean(-2), ew),
    )
    delta_erb = (
        (10.0 * torch.log10(r_pow + 1e-10) - 10.0 * torch.log10(m_pow + 1e-10)) / 10.0
    ).clamp(-3.0, 3.0)
    d_mean, share = (
        delta_erb.mean(dim=-1, keepdim=True),
        (s_pow / (s_pow.sum(dim=1, keepdim=True) + 1e-10)).clamp(0.0, 1.0),
    )
    d_shape, w_delta = (
        (delta_erb - d_mean).clamp(-3.0, 3.0),
        (share * delta_erb.unsqueeze(1)).clamp(-3.0, 3.0),
    )
    eps, L, R = 1e-6, stems_n[..., 0, :], stems_n[..., 1, :]
    lr_s = (
        20.0
        * torch.log10((L.pow(2).mean(-1).sqrt() + eps) / (R.pow(2).mean(-1).sqrt() + eps))
        / 6.0
    ).clamp(-3.0, 3.0)
    ms_m, lr_m, sub_m, subc_m = _ms_and_sub_metrics(deg_mix, sr)
    ms_r, lr_r, sub_r, subc_r = _ms_and_sub_metrics(ref_n, sr)
    freqs = torch.fft.rfftfreq(N, 1.0 / sr, device=stems_n.device)
    cohs = [
        (
            (
                S_f[..., (freqs >= lo) & (freqs < hi)]
                * M_f.unsqueeze(1)[..., (freqs >= lo) & (freqs < hi)].conj()
            ).real.sum((-2, -1))
            / (
                S_f[..., (freqs >= lo) & (freqs < hi)].abs().pow(2).sum((-2, -1))
                * M_f.unsqueeze(1)[..., (freqs >= lo) & (freqs < hi)].abs().pow(2).sum((-2, -1))
            )
            .sqrt()
            .clamp(min=1e-8)
        ).clamp(-1.0, 1.0)
        for lo, hi in ((20.0, 150.0), (150.0, 600.0), (600.0, 2500.0), (2500.0, 12000.0))
    ]
    d_rms = (
        (
            20.0 * torch.log10(ref_n.pow(2).mean((-2, -1)).sqrt() + eps)
            - 20.0 * torch.log10(deg_mix.pow(2).mean((-2, -1)).sqrt() + eps)
        )
        / 10.0
    ).clamp(-3.0, 3.0)
    s_pow_tot = stems_n.pow(2).mean((-2, -1))
    s_share = s_pow_tot / (s_pow_tot.sum(dim=1, keepdim=True) + 1e-10)
    ex_s = torch.stack(
        [
            d_mean.expand(-1, K),
            d_rms.unsqueeze(1).expand(-1, K),
            ((ms_r - ms_m) / 12.0).unsqueeze(1).expand(-1, K),
            ((lr_r - lr_m) / 6.0).unsqueeze(1).expand(-1, K),
            ((sub_r - sub_m) / 10.0).unsqueeze(1).expand(-1, K),
            (subc_r - subc_m).unsqueeze(1).expand(-1, K),
            lr_s,
            s_share,
            *cohs,
        ],
        dim=-1,
    )
    afx_s = torch.cat(
        [
            delta_erb.unsqueeze(1).expand(-1, K, -1),
            d_shape.unsqueeze(1).expand(-1, K, -1),
            share,
            w_delta,
        ],
        dim=-1,
    )
    r_vec = torch.cat(
        [
            delta_erb,
            d_shape,
            d_mean,
            d_rms.unsqueeze(-1),
            ((ms_r - ms_m) / 12.0).unsqueeze(-1),
            ((lr_r - lr_m) / 6.0).unsqueeze(-1),
            ((sub_r - sub_m) / 10.0).unsqueeze(-1),
            (subc_r - subc_m).unsqueeze(-1),
        ],
        dim=-1,
    )
    return (
        mh.extract_stem_feature_tokens(
            stems_n,
            sr=sr,
            afx_emb=afx_s,
            fx_emb=F.pad(ex_s, (0, 128 - ex_s.shape[-1])),
            role_hints=role_hints,
        ),
        mh.extract_ref_feature_tokens(
            ref_n, sr=sr, afx_emb=F.pad(r_vec, (0, 128 - r_vec.shape[-1])).unsqueeze(1)
        ),
    )


def compute_selfplay_loss(
    pred_mix: torch.Tensor,
    target_mix: torch.Tensor,
    unmask_matrix: torch.Tensor,
    erb_w: torch.Tensor,
    *,
    sr: int = 44100,
    stem_params: torch.Tensor | None = None,
    cfg: SelfPlayTrainConfig | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable ERB + M-S + L-R + sub-150 Hz balance + sparse unmasking loss (pure CPU)."""
    c = cfg or SelfPlayTrainConfig(sr=sr)
    ep, et = mh.compute_erb_db(pred_mix, erb_w), mh.compute_erb_db(target_mix, erb_w)
    erb_l1, erb_shape = (
        F.l1_loss(ep, et),
        F.l1_loss(ep - ep.mean(-1, keepdim=True), et - et.mean(-1, keepdim=True)),
    )
    ms_p, lr_p, sdb_p, sc_p = _ms_and_sub_metrics(pred_mix, sr=sr)
    ms_t, lr_t, sdb_t, sc_t = _ms_and_sub_metrics(target_mix, sr=sr)
    ms_l1, lr_l1, sub_loss = (
        F.l1_loss(ms_p, ms_t),
        F.l1_loss(lr_p, lr_t),
        0.25 * F.l1_loss(sdb_p, sdb_t) + F.l1_loss(sc_p, sc_t),
    )
    delay_reg = (
        (stem_params[..., 2] + 1.0).pow(2).mean()
        if stem_params is not None
        else torch.zeros((), dtype=pred_mix.dtype, device=pred_mix.device)
    )
    total = (
        c.w_erb * erb_l1
        + c.w_erb_shape * erb_shape
        + c.w_ms * ms_l1
        + c.w_lr * lr_l1
        + c.w_sub * sub_loss
        + c.w_unmask * unmask_matrix.mean()
        + c.w_delay_reg * delay_reg
    )
    return total, {
        "total": float(total.detach()),
        "erb_l1": float(erb_l1.detach()),
        "erb_shape_l1": float(erb_shape.detach()),
        "ms_l1": float(ms_l1.detach()),
        "lr_l1": float(lr_l1.detach()),
        "sub_loss": float(sub_loss.detach()),
    }


def save_selfplay_checkpoint(
    path: str | Path,
    model: mh.StemSetHyperNet,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    step: int = 0,
    metadata: dict[str, Any] | None = None,
) -> Path:
    return mh.save_checkpoint(
        path, model.to("cpu"), optimizer=optimizer, step=step, metadata=metadata
    )


def load_selfplay_checkpoint(
    path: str | Path, *, strict: bool = True
) -> tuple[mh.StemSetHyperNet, dict[str, Any]]:
    return mh.load_checkpoint(path, map_location="cpu", strict=strict)


def train_selfplay_prior(
    stem_clips: torch.Tensor | Sequence[torch.Tensor],
    epochs: int = 12,
    lr: float = 1e-3,
    *,
    model: mh.StemSetHyperNet | None = None,
    sr: int = 44100,
    batch_size: int = 4,
    steps_per_epoch: int = 50,
    pool_batches: int = 64,
    seed: int = 42,
    checkpoint_path: str | Path | None = None,
    cfg: SelfPlayTrainConfig | None = None,
) -> dict[str, Any]:
    """Train `StemSetHyperNet` via pure-CPU self-play de-mixing and optionally save checkpoint."""
    t0 = time.perf_counter()
    c = cfg or SelfPlayTrainConfig(
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        pool_batches=pool_batches,
        batch_size=batch_size,
        lr=lr,
        sr=sr,
        seed=seed,
    )
    torch.manual_seed(c.seed)
    gen, clips = (
        torch.Generator(device="cpu").manual_seed(c.seed + 101),
        _normalize_clip_list(stem_clips),
    )
    net = (model or mh.StemSetHyperNet()).to("cpu").train()
    opt = torch.optim.AdamW(net.parameters(), lr=c.lr, weight_decay=c.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, c.epochs * c.steps_per_epoch), eta_min=c.lr * 0.05
    )

    erb_cache: dict[int, torch.Tensor] = {}
    pool: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for _ in range(max(1, c.pool_batches)):
        cl = _augment_clean_batch(
            clips, c.batch_size, c.sr, gen, augment_k=c.augment_k, augment_target=c.augment_target
        )
        ew = erb_cache.setdefault(
            cl.shape[-1], mh.build_erb_filterbank(cl.shape[-1], sr=c.sr, n_bands=c.n_erb_bands)
        )
        b = mh.generate_degraded_selfplay_batch(
            cl, sr=c.sr, generator=gen, cross_song_prob=c.cross_song_prob, include_tokens=False
        )
        st, rt = build_selfplay_tokens(b["degraded_stems"], b["ref_mix"], sr=c.sr, erb_w=ew)
        pool.append((b["degraded_stems"], b["ref_mix"], b["degraded_mix"], st, rt))

    history: list[dict[str, float]] = []
    nan_steps, step = 0, 0
    for ep in range(c.epochs):
        ep_tot, ep_erb, ep_base, ep_ms, ep_sub = 0.0, 0.0, 0.0, 0.0, 0.0
        order = torch.randperm(len(pool), generator=gen).tolist()
        for j in range(c.steps_per_epoch):
            ds, ref_m, deg_m, st, rt = pool[order[j % len(order)]]
            ew = erb_cache[ds.shape[-1]]
            opt.zero_grad(set_to_none=True)
            ts, mp, tm = net(st, rt)
            a = c.delay_grad_scale
            ts_g = torch.cat(
                [ts[..., :2], a * ts[..., 2:3] + (1.0 - a) * ts[..., 2:3].detach(), ts[..., 3:]],
                dim=-1,
            )
            pred = mh.apply_differentiable_console(ds, ts_g, mp, tm, sr=c.sr)
            loss, parts = compute_selfplay_loss(pred, ref_m, mp, ew, sr=c.sr, stem_params=ts, cfg=c)
            if not torch.isfinite(loss):
                nan_steps += 1
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), c.grad_clip)
            opt.step()
            sched.step()
            step += 1
            with torch.no_grad():
                base_erb = float(
                    F.l1_loss(mh.compute_erb_db(deg_m, ew), mh.compute_erb_db(ref_m, ew))
                )
            ep_tot += parts["total"]
            ep_erb += parts["erb_l1"]
            ep_base += base_erb
            ep_ms += parts["ms_l1"]
            ep_sub += parts["sub_loss"]
        d = float(max(1, c.steps_per_epoch))
        erb_m, base_m = ep_erb / d, ep_base / d
        history.append(
            {
                "epoch": float(ep + 1),
                "loss": ep_tot / d,
                "erb_l1": erb_m,
                "base_erb_l1": base_m,
                "erb_drop_pct": 100.0 * (base_m - erb_m) / max(base_m, 1e-8),
                "ms_l1": ep_ms / d,
                "sub_loss": ep_sub / d,
            }
        )
    net.eval()
    ckpt_saved = (
        str(
            save_selfplay_checkpoint(
                checkpoint_path,
                net,
                optimizer=opt,
                step=step,
                metadata={"train_cfg": c.to_dict(), "final": history[-1]},
            )
        )
        if checkpoint_path
        else None
    )
    return {
        "model": net,
        "history": history,
        "final_metrics": history[-1],
        "steps": step,
        "nan_steps": nan_steps,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "checkpoint_path": ckpt_saved,
        "device": "cpu",
    }


def predict_zero_shot_init(
    model: mh.StemSetHyperNet,
    stem_clips: torch.Tensor,
    ref_clip: torch.Tensor,
    *,
    sr: int = 44100,
    role_hints: torch.Tensor | None = None,
    unmask_threshold: float = 0.25,
    max_edges: int = 6,
    apply_console: bool = True,
) -> dict[str, Any]:
    """Zero-shot pure-CPU console warm-start prediction (`< 1 ms` forward pass)."""
    t_total0 = time.perf_counter()
    net = model.to("cpu").eval()
    stems, ref = (
        stem_clips.detach().to("cpu", torch.float32),
        ref_clip.detach().to("cpu", torch.float32),
    )
    stems, ref = (
        (stems.unsqueeze(0) if stems.ndim == 3 else stems),
        (ref.unsqueeze(0) if ref.ndim == 2 else ref),
    )
    with torch.no_grad():
        ew = mh.build_erb_filterbank(min(stems.shape[-1], ref.shape[-1]), sr=sr, n_bands=32)
        if stems.ndim == 5:
            B, W, K, C, N = stems.shape
            ref_rep = (
                (ref.mean(dim=1) if ref.ndim == 4 else ref)
                .unsqueeze(1)
                .expand(B, W, C, -1)
                .reshape(B * W, C, -1)
            )
            st_w, rt_w = build_selfplay_tokens(
                stems.reshape(B * W, K, C, N), ref_rep, sr=sr, erb_w=ew, role_hints=role_hints
            )
            alpha = torch.softmax(
                2.0 * torch.log(stems.pow(2).mean((-2, -1)).sqrt() + 1e-6), dim=1
            ).unsqueeze(-1)
            stem_tokens, ref_tokens = (
                (st_w.reshape(B, W, K, -1) * alpha).sum(dim=1),
                rt_w.reshape(B, W, 1, -1).mean(dim=1),
            )
        else:
            stem_tokens, ref_tokens = build_selfplay_tokens(
                stems, ref, sr=sr, erb_w=ew, role_hints=role_hints
            )
        t_fwd0 = time.perf_counter()
        stem_params, unmask_matrix, master_params = net(stem_tokens, ref_tokens)
        forward_ms = (time.perf_counter() - t_fwd0) * 1e3
        decoded, edges = (
            mh.decode_stem_params(stem_params),
            mh.extract_sparse_unmask_edges(
                unmask_matrix, threshold=unmask_threshold, max_edges=max_edges
            ),
        )
        pred_mix, base_erb_l1, pred_erb_l1, erb_drop_pct = None, None, None, None
        if apply_console and stems.ndim == 4:
            pred_mix = mh.apply_differentiable_console(
                stems, stem_params, unmask_matrix, master_params, sr=sr
            )
            tgt = (ref.mean(dim=1) if ref.ndim == 4 else ref)[..., : stems.shape[-1]]
            ew_c = mh.build_erb_filterbank(stems.shape[-1], sr=sr, n_bands=32)
            base_erb_l1 = float(
                F.l1_loss(
                    mh.compute_erb_db(torch.tanh(stems.sum(dim=1)), ew_c),
                    mh.compute_erb_db(tgt, ew_c),
                )
            )
            pred_erb_l1 = float(
                F.l1_loss(mh.compute_erb_db(pred_mix, ew_c), mh.compute_erb_db(tgt, ew_c))
            )
            erb_drop_pct = 100.0 * (base_erb_l1 - pred_erb_l1) / max(base_erb_l1, 1e-8)
    return {
        "stem_params": stem_params,
        "unmask_matrix": unmask_matrix,
        "master_params": master_params,
        "decoded": decoded,
        "unmask_edges": edges,
        "pred_mix": pred_mix,
        "forward_ms": forward_ms,
        "total_ms": (time.perf_counter() - t_total0) * 1e3,
        "base_erb_l1": base_erb_l1,
        "pred_erb_l1": pred_erb_l1,
        "erb_drop_pct": erb_drop_pct,
    }


def evaluate_zero_shot_recovery(
    model: mh.StemSetHyperNet,
    clean_clips: torch.Tensor | Sequence[torch.Tensor],
    *,
    sr: int = 44100,
    n_trials: int = 6,
    seed: int = 777,
) -> dict[str, Any]:
    """Benchmark zero-shot ERB/M-S/sub recovery and `< 1 ms` forward latency on degraded clips."""
    clips, gen = _normalize_clip_list(clean_clips), torch.Generator(device="cpu").manual_seed(seed)
    b_erbs, p_erbs, b_ms, p_ms, b_sub, p_sub, fwd_ms, nan_count = [], [], [], [], [], [], [], 0
    for clip in clips:
        ew = mh.build_erb_filterbank(clip.shape[-1], sr=sr, n_bands=32)
        for _ in range(n_trials):
            b = mh.generate_degraded_selfplay_batch(
                clip.unsqueeze(0), sr=sr, generator=gen, cross_song_prob=0.0, include_tokens=False
            )
            out = predict_zero_shot_init(
                model, b["degraded_stems"], b["clean_mix"], sr=sr, apply_console=True
            )
            if not (torch.isfinite(out["pred_mix"]).all() and math.isfinite(out["pred_erb_l1"])):
                nan_count += 1
                continue
            b_erbs.append(out["base_erb_l1"])
            p_erbs.append(out["pred_erb_l1"])
            fwd_ms.append(out["forward_ms"])
            _, bm = compute_selfplay_loss(
                b["degraded_mix"], b["clean_mix"], torch.zeros_like(out["unmask_matrix"]), ew, sr=sr
            )
            _, pm = compute_selfplay_loss(
                out["pred_mix"], b["clean_mix"], out["unmask_matrix"], ew, sr=sr
            )
            b_ms.append(bm["ms_l1"])
            p_ms.append(pm["ms_l1"])
            b_sub.append(bm["sub_loss"])
            p_sub.append(pm["sub_loss"])
    bm_e, pm_e, fwd_s = float(np.mean(b_erbs)), float(np.mean(p_erbs)), sorted(fwd_ms)
    return {
        "n_evals": len(p_erbs),
        "k_stems": int(clips[0].shape[0]),
        "nan_count": nan_count,
        "base_erb_l1": round(bm_e, 4),
        "pred_erb_l1": round(pm_e, 4),
        "erb_drop_pct": round(100.0 * (bm_e - pm_e) / max(bm_e, 1e-8), 2),
        "base_ms_l1": round(float(np.mean(b_ms)), 4),
        "pred_ms_l1": round(float(np.mean(p_ms)), 4),
        "base_sub_loss": round(float(np.mean(b_sub)), 4),
        "pred_sub_loss": round(float(np.mean(p_sub)), 4),
        "forward_med_ms": round(fwd_s[len(fwd_s) // 2], 3),
        "forward_p95_ms": round(fwd_s[int(0.95 * (len(fwd_s) - 1))], 3),
    }


def run_real_audio_proof(
    checkpoint_path: str | Path | None = None,
    *,
    epochs: int = 12,
    steps_per_epoch: int = 50,
    pool_batches: int = 64,
    lr: float = 1e-3,
    n_samples: int = 8192,
    n_trials: int = 6,
    seed: int = 42,
) -> dict[str, Any]:
    """Train on 3 reference multitrack windows and evaluate zero-shot on unseen LU + held-out stems."""
    lu_train, _ = load_stem_windows(
        DEFAULT_LU_STEMS_DIR, DEFAULT_LU_TRAIN_STARTS, n_samples=n_samples
    )
    lu_val, _ = load_stem_windows(DEFAULT_LU_STEMS_DIR, DEFAULT_LU_VAL_STARTS, n_samples=n_samples)
    hb_val, _ = load_stem_windows(DEFAULT_HB_STEMS_DIR, DEFAULT_HB_VAL_STARTS, n_samples=n_samples)
    tr = train_selfplay_prior(
        lu_train,
        epochs=epochs,
        lr=lr,
        steps_per_epoch=steps_per_epoch,
        pool_batches=pool_batches,
        seed=seed,
        checkpoint_path=checkpoint_path,
    )
    return {
        "train_elapsed_s": tr["elapsed_s"],
        "train_nan_steps": tr["nan_steps"],
        "checkpoint_path": tr["checkpoint_path"],
        "lu_train_eval": evaluate_zero_shot_recovery(
            tr["model"], lu_train, n_trials=n_trials, seed=seed + 1
        ),
        "lu_unseen_eval": evaluate_zero_shot_recovery(
            tr["model"], lu_val, n_trials=n_trials, seed=seed + 2
        ),
        "hb_unseen_eval": evaluate_zero_shot_recovery(
            tr["model"], hb_val, n_trials=n_trials, seed=seed + 3
        ),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Self-play de-mixing trainer for StemSetHyperNet (single-song or 5-genre manifest)."
    )
    for fl, typ, dflt in (
        ("--manifest", str, None),
        ("--checkpoint", str, None),
        ("--summary-json", str, None),
        ("--device", str, "auto"),
        ("--epochs", int, 12),
        ("--steps-per-epoch", int, 50),
        ("--pool-batches", int, 64),
        ("--lr", float, 1e-3),
        ("--n-samples", int, 8192),
        ("--n-windows", int, 2),
        ("--n-trials", int, 6),
        ("--w-judge", float, 0.005),
        ("--cross-song-prob", float, 0.25),
        ("--max-folders", int, None),
        ("--seed", int, 42),
    ):
        ap.add_argument(fl, type=typ, default=dflt)
    for fl in ("--use-bus-fx", "--use-fdn", "--use-neural-judge", "--quiet"):
        ap.add_argument(fl, action="store_true")
    ns = ap.parse_args()
    if ns.manifest:
        from mix_alchemist.engine.hypernet_bridge import train_manifest_selfplay

        res = train_manifest_selfplay(
            ns.manifest,
            checkpoint_path=ns.checkpoint,
            summary_json=ns.summary_json,
            epochs=ns.epochs,
            steps_per_epoch=ns.steps_per_epoch,
            lr=ns.lr,
            n_samples=ns.n_samples,
            n_windows=ns.n_windows,
            device=ns.device,
            use_bus_fx=ns.use_bus_fx,
            use_fdn=ns.use_fdn,
            use_neural_judge=ns.use_neural_judge,
            w_judge=ns.w_judge,
            cross_song_prob=ns.cross_song_prob,
            max_folders=ns.max_folders,
            val_trials=min(ns.n_trials, 3),
            seed=ns.seed,
            quiet=ns.quiet,
        )
        ev = res["final_zeroshot_eval"]
        print(
            f"DONE manifest={ns.manifest} | dev={res['device']} | folders={res['n_folders']} | steps={res['steps']} | val_erb_lift={ev['erb_drop_pct']:+.2f}% ({ev['base_erb_l1']:.3f}->{ev['pred_erb_l1']:.3f}) | ckpt={res['checkpoint_path']} | summary={res.get('summary_json')}"
        )
    else:
        print(
            json.dumps(
                run_real_audio_proof(
                    ns.checkpoint,
                    epochs=ns.epochs,
                    steps_per_epoch=ns.steps_per_epoch,
                    pool_batches=ns.pool_batches,
                    lr=ns.lr,
                    n_samples=ns.n_samples,
                    n_trials=ns.n_trials,
                    seed=ns.seed,
                ),
                indent=2,
            )
        )
