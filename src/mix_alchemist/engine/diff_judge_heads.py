"""Differentiable perceptual loss heads & frozen backbones for `DiffJudge`.

Split from `diff_judge.py` so model loading/heads remain cleanly separated from
`DiffJudge` calibration, floor gating, and orchestration.
"""

from __future__ import annotations

import gc
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from mix_alchemist.engine.diff_ar_ops import resolve_device
from mix_alchemist.engine.diff_ref_metrics import (
    SR_DEFAULT,
    V2_CACHE_DIR,
    _lufs_from_kt,
    _make_stft_weights,
)


def fft_resample_44_to_48(x: torch.Tensor, sr_in: int = 44100, sr_out: int = 48000) -> torch.Tensor:
    """Exact band-limited differentiable FFT resampler (`44.1k -> 48k`, zero conv1d slowdown)."""
    if int(sr_in) == int(sr_out):
        return x
    n_in, n_out = x.shape[-1], int(round(x.shape[-1] * float(sr_out) / float(sr_in)))
    X = torch.fft.rfft(x, dim=-1)
    f_out = n_out // 2 + 1
    X_adj = F.pad(X, (0, f_out - X.shape[-1])) if f_out >= X.shape[-1] else X[..., :f_out]
    return torch.fft.irfft(X_adj, n=n_out, dim=-1) * (float(n_out) / float(n_in))


def _find_local_afx_ckpt(ckpt_path: str | Path | None = None) -> Path | None:
    if ckpt_path is not None:
        return p if (p := Path(ckpt_path).expanduser()).exists() else None
    root = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--csteinmetz1--afx-rep"
        / "snapshots"
    )
    hits = (
        sorted(root.glob("*/afx-rep.ckpt"), key=lambda q: q.stat().st_mtime, reverse=True)
        if root.exists()
        else []
    )
    return hits[0] if hits else None


class _AFxConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.conv1, self.conv2 = (
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        )
        self.bn1, self.bn2 = nn.BatchNorm2d(c_out), nn.BatchNorm2d(c_out)

    def forward(self, x: torch.Tensor, pool: tuple[int, int] = (2, 2)) -> torch.Tensor:
        return F.avg_pool2d(
            F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))), kernel_size=pool
        )


class FastAFxRepCnn14(nn.Module):
    """Exact `csteinmetz1/afx-rep` Cnn14 using native `torch.stft` (3,448x faster MPS backward)."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "win_stft", torch.hann_window(2048, periodic=True, dtype=torch.float32)
        )
        self.register_buffer("melW", torch.zeros((1025, 128), dtype=torch.float32))
        self.bn0 = nn.BatchNorm2d(128)
        self.conv_block1, self.conv_block2, self.conv_block3 = (
            _AFxConvBlock(1, 64),
            _AFxConvBlock(64, 128),
            _AFxConvBlock(128, 256),
        )
        self.conv_block4, self.conv_block5, self.conv_block6 = (
            _AFxConvBlock(256, 512),
            _AFxConvBlock(512, 1024),
            _AFxConvBlock(1024, 2048),
        )
        self.fc_mid, self.fc_side = nn.Linear(2048, 512), nn.Linear(2048, 512)

    def load_checkpoint(self, ckpt_path: Path) -> None:
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        mapped = {}
        for k, v in sd.items():
            kk = k[len("encoder.") :] if k.startswith("encoder.") else k
            if kk == "logmel_extractor.melW":
                mapped["melW"] = v
            elif kk.startswith(("bn0.", "conv_block", "fc_mid.", "fc_side.")):
                mapped[kk] = v
        missing, _ = self.load_state_dict(mapped, strict=False)
        if [m for m in missing if m != "win_stft"]:
            raise RuntimeError(f"AFx-Rep missing keys: {missing[:6]}")

    def forward(
        self, wav_stereo: torch.Tensor, sr_in: int = 44100
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = wav_stereo.shape[0]
        w48 = fft_resample_44_to_48(wav_stereo, sr_in=sr_in, sr_out=48000)
        w48 = w48 / w48.abs().amax(dim=(1, 2), keepdim=True).clamp(min=1e-8)
        Z = torch.stft(
            torch.stack(
                [0.5 * (w48[:, 0] + w48[:, 1]), 0.5 * (w48[:, 0] - w48[:, 1])], dim=1
            ).reshape(B * 2, -1),
            n_fft=2048,
            hop_length=1024,
            win_length=2048,
            window=self.win_stft,
            center=True,
            return_complex=True,
        )
        mel = 10.0 * torch.log10(
            torch.clamp(
                torch.matmul(
                    (Z.real * Z.real + Z.imag * Z.imag).transpose(1, 2).unsqueeze(1), self.melW
                ),
                min=1e-10,
            )
        )
        x = ((mel.clamp(-80.0, 40.0) + 80.0) / 120.0) * 2.0 - 1.0
        for blk, p in (
            (self.conv_block1, (2, 2)),
            (self.conv_block2, (2, 2)),
            (self.conv_block3, (2, 2)),
            (self.conv_block4, (2, 2)),
            (self.conv_block5, (2, 2)),
            (self.conv_block6, (1, 1)),
        ):
            x = blk(x, p)
        x = x.mean(dim=3)
        x = (x.amax(dim=2) + x.mean(dim=2)).view(B, 2, -1)
        return F.normalize(self.fc_mid(x[:, 0]), p=2, dim=-1), F.normalize(
            self.fc_side(x[:, 1]), p=2, dim=-1
        )


USER_PREF_FEATURE_NAMES: tuple[str, ...] = (
    "pq_norm",
    "ref_era_norm",
    "v2_norm",
    "bt_norm",
    "lufs_hon",
    "plr_hon",
    "punch",
    "sub_mono",
    "width_ms",
    "kp3_clean",
    "dgtr_clean",
    "clip_clean",
    "hf_smooth",
)
# Exact 1:1 index alignment with `stem_pref_features.PERCEPTUAL_FEATURE_NAMES`:
# (f_pq, f_ref, f_v2, f_bt6, f_lufs, f_plr, f_punch, f_sub, f_ms, f_kp3, f_dgtr, f_int6, f_tr4)


@dataclass
class FloorConfig:
    """Calibrated physical floor targets & proportional weights (genre-adaptive via `from_ref_profile`)."""

    tp_max_dbtp: float = -1.32
    tp_parity_buffer_db: float = 0.18  # -1.50 twin -> ~-1.30 4x-OS
    lufs_target: float = -11.5
    lufs_corridor: float = 0.5
    lufs_peak_cap: float = -10.6
    plr_min_db: float = 9.15
    plr_max_db: float = 15.0
    sub_mono_min: float = 0.90
    dms_min_db: float = -1.60
    ms_floor_db: float = -5.5
    ms_ceil_db: float | None = None
    cfull_lo: float = 0.36
    cfull_hi: float = 0.78
    nr95_max: float = 0.0007
    dgtr_max_db: float = 1.15
    punch_min_db: float = 2.65
    sub_808_heavy: bool = False
    kp3_max_db: float = 2.55
    kp3_25_delta_max: float = 0.15
    kp3_25_abs_max: float = 2.35
    kp3_hp160_delta_max: float = 0.30
    kp3_hp160_abs_max: float = 2.65
    w_tp: float = 24.0
    w_lufs: float = 4.0
    w_lufs_peak: float = 12.0
    w_plr: float = 10.0
    w_sub: float = 60.0
    w_dms: float = 18.0
    w_nr95: float = 2500.0
    w_kp3: float = 12.0
    w_dgtr: float = 12.0

    @classmethod
    def from_ref_profile(cls, profile_or_tol: Any, **overrides: Any) -> FloorConfig:
        """Build a genre-adaptive `FloorConfig` from a `ReferenceProfile` or `adaptive_tolerances` dict."""
        if profile_or_tol is None:
            return cls(**overrides)
        tol = dict(
            getattr(profile_or_tol, "adaptive_tolerances", None)
            or (
                profile_or_tol.get("adaptive_tolerances", profile_or_tol)
                if isinstance(profile_or_tol, Mapping)
                else {}
            )
        )
        if not tol:
            return cls(**overrides)
        kw = {
            "lufs_target": float(tol.get("target_lufs", -11.5)),
            "lufs_peak_cap": float(tol.get("lufs_peak_cap", -10.6)),
            "plr_min_db": float(tol.get("plr_min_db", 9.15)),
            "plr_max_db": float(tol.get("plr_max_db", 15.0)),
            "sub_mono_min": float(tol.get("sub_mono_min", 0.90)),
            "ms_floor_db": float(tol.get("ms_floor_db", -5.5)),
            "ms_ceil_db": tol.get("ms_ceil_db"),
            "cfull_lo": float(tol.get("cfull_lo", 0.36)),
            "cfull_hi": float(tol.get("cfull_hi", 0.78)),
            "nr95_max": float(tol.get("nr95_max", 0.0007)),
            "punch_min_db": float(tol.get("punch_min_db", 2.65)),
            "sub_808_heavy": bool(tol.get("sub_808_heavy", False)),
            "kp3_max_db": float(tol.get("kp3_max_db", 2.55)),
        }
        kw.update(overrides)
        return cls(**kw)


@dataclass
class JudgeWeights:
    """Perceptual & preference weighting calibrated to MixScore_v1 + MixScore_v2 gradients."""

    w_pq: float = 31.0
    w_ce: float = 2.0
    w_bt: float = 0.22
    w_era: float = 4.4
    w_v2: float = 2.0
    w_scos: float = 0.12
    w_dac: float = 2.0
    w_ood: float = 4.0
    ood_margin: float = 0.45
    dac_ratio_margin: float = 0.85
    w_user_pref: float = 5.0
    w_critique: float = 10.0
    w_macro_arc: float = 1.0
    floor_scale: float = 1.0
    w_clip_dist: float = 1.0
    w_drum_kit: float = 1.0
    multiref_tau: float = 0.5
    multiref_corridor_w: float = 1.0
    multiref_softmin_w: float = 0.5
    multiref_centroid_blend: float = 0.15


def fft_resample(x: torch.Tensor, sr_in: int, sr_out: int) -> torch.Tensor:
    """Exact band-limited differentiable FFT resampler along last axis (`[..., N]`)."""
    return fft_resample_44_to_48(x, sr_in=sr_in, sr_out=sr_out)


def release_mps() -> None:
    """Run Python GC and empty Apple MPS allocator cache."""
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()


class DiffLufsNormalizer(nn.Module):
    """Differentiable BS.1770 K-weighted LUFS meter & smooth peak-capped normalizer."""

    def __init__(
        self,
        sr: int = SR_DEFAULT,
        n_fft: int | None = None,
        hop: int | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.n_fft = int(n_fft) if n_fft is not None else (2048 if self.sr <= 28000 else 4096)
        self.hop = int(hop) if hop is not None else (self.n_fft // 4)
        win, _f, _wp, w_k = _make_stft_weights(self.sr, self.n_fft, torch.device(device))
        self.register_buffer("win", win)
        self.register_buffer("w_k", torch.from_numpy(w_k).to(win.device))

    def measure_lufs(self, x: torch.Tensor) -> torch.Tensor:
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
        return _lufs_from_kt(
            torch.einsum("f,bft->bt", self.w_k, (Z.real * Z.real + Z.imag * Z.imag).sum(dim=1))
        )

    def forward(
        self, x: torch.Tensor, target_lufs: float = -14.0, peak_cap: float = 0.99
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lufs = self.measure_lufs(x)
        y = x * torch.pow(10.0, (float(target_lufs) - lufs) / 20.0).clamp(0.05, 50.0).view(-1, 1, 1)
        pk = y.abs().amax(dim=(1, 2), keepdim=True).clamp(min=1e-6)
        return y * torch.where(pk > peak_cap, float(peak_cap) / pk, torch.ones_like(pk)), lufs


_FROZEN_BACKBONE_CACHE: dict[tuple[str, str], Any] = {}


def clear_frozen_backbone_cache() -> None:
    """Unload cached frozen pretrained DiffJudge backbones and release MPS memory."""
    _FROZEN_BACKBONE_CACHE.clear()
    release_mps()


def _get_cached_audiobox_predictor(
    dev: torch.device,
) -> tuple[nn.Module, dict[str, tuple[float, float]], list[str]]:
    key = ("audiobox", str(dev))
    if key not in _FROZEN_BACKBONE_CACHE:
        from audiobox_aesthetics.infer import AXES_NAME, initialize_predictor

        pred = initialize_predictor()
        model = pred.model.to(dev).eval()
        model.wavlm_model.feature_grad_mult = 1.0  # Fix WavLM 0.1x GradMultiply trap
        for p in model.parameters():
            p.requires_grad_(False)
        tform = {
            ax: (float(pred.target_transform[ax].mean), float(pred.target_transform[ax].std))
            for ax in AXES_NAME
        }
        _FROZEN_BACKBONE_CACHE[key] = (model, tform, list(AXES_NAME))
    return _FROZEN_BACKBONE_CACHE[key]


class DiffAudioBoxPQ(nn.Module):
    """Differentiable AudioBox-Aesthetics (`WavLM` -> `PQ`, `CE`, `CU`, `PC`) on MPS/CPU."""

    def __init__(
        self,
        *,
        sr: int = SR_DEFAULT,
        device: str | torch.device | None = None,
        use_checkpoint: bool = False,
        pad_to_10s: bool = False,
        target_lufs: float = -14.0,
        resampler: str = "fft",
    ) -> None:
        super().__init__()
        self.sr, self.dev, self.use_checkpoint, self.pad_to_10s = (
            int(sr),
            resolve_device(device),
            bool(use_checkpoint),
            bool(pad_to_10s),
        )
        self.target_lufs, self.resampler = float(target_lufs), str(resampler)
        self.model, self.target_transform, self.axes_name = _get_cached_audiobox_predictor(self.dev)
        self.lufs_norm = DiffLufsNormalizer(sr=self.sr, device=self.dev)

    def _extract_wavlm_diff(
        self, wav: torch.Tensor, pmask: torch.Tensor
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        wm = self.model.wavlm_model
        feats = wm.layer_norm(wm.feature_extractor(wav).transpose(1, 2))
        if pmask is not None:
            pmask = wm.forward_padding_mask(feats, pmask)
        if wm.post_extract_proj is not None:
            feats = wm.post_extract_proj(feats)
        x, enc = wm.dropout_input(feats), wm.encoder
        if pmask is not None:
            x = x.masked_fill(pmask.unsqueeze(-1), 0.0)
        x = x + enc.pos_conv(x.transpose(1, 2)).transpose(1, 2)
        if not enc.layer_norm_first:
            x = enc.layer_norm(x)
        x, out_layers, pos_bias = x.transpose(0, 1), [], None
        out_layers.append(x)
        for i, layer in enumerate(enc.layers):
            if self.use_checkpoint and x.requires_grad and i > 0:
                x = grad_checkpoint(
                    lambda inp, pb, _l=layer, _pm=pmask: _l(
                        inp, self_attn_padding_mask=_pm, need_weights=False, pos_bias=pb
                    )[0],
                    x,
                    pos_bias,
                    use_reentrant=False,
                )
            else:
                x, _z, pos_bias = layer(
                    x, self_attn_padding_mask=pmask, need_weights=False, pos_bias=pos_bias
                )
            out_layers.append(x)
            if i == self.model.nth_layer - 1:
                break
        return out_layers, pmask

    def forward_from_16k_mono(
        self, wav_16k: torch.Tensor, *, pad_to_10s: bool | None = None
    ) -> dict[str, torch.Tensor]:
        B, L, winlen, do_pad = (
            wav_16k.shape[0],
            wav_16k.shape[1],
            10 * 16000,
            (self.pad_to_10s if pad_to_10s is None else bool(pad_to_10s)),
        )
        if do_pad and winlen > L:
            wav, pmask = (
                F.pad(wav_16k, (0, winlen - L)),
                torch.zeros((B, winlen), dtype=torch.bool, device=wav_16k.device),
            )
            pmask[:, L:] = True
        else:
            wav = wav_16k[:, :winlen] if winlen < L else wav_16k
            pmask = torch.zeros((B, wav.shape[1]), dtype=torch.bool, device=wav.device)
        if self.model.wavlm_model.cfg.normalize:
            wav = F.layer_norm(wav, wav.shape)
        layers, embed_pm = self._extract_wavlm_diff(wav, pmask)
        all_out = torch.stack(layers, dim=-1)
        emask = (~embed_pm).unsqueeze(-1).type_as(all_out)
        denom = emask.sum(dim=1).clamp(min=1.0)
        preds: dict[str, torch.Tensor] = {}
        for name in self.axes_name:
            emb = (
                torch.einsum(
                    "tbcl,l->btc", all_out, F.softmax(self.model.layer_weights[name], dim=-1)
                )
                if self.model.use_weighted_layer_sum
                else all_out[..., -1].transpose(1, 0)
            )
            emb = (emb * emask).sum(dim=1) / denom
            if self.model.normalize_embed:
                emb = F.normalize(emb, dim=-1)
            mu, sd = self.target_transform[name]
            preds[name] = self.model.proj_layer[name](emb).squeeze(-1) * sd + mu
        return preds

    def forward(
        self,
        wav_stereo: torch.Tensor,
        *,
        already_norm14: bool = False,
        pad_to_10s: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        x = (
            wav_stereo
            if already_norm14
            else self.lufs_norm(wav_stereo, target_lufs=self.target_lufs, peak_cap=0.99)[0]
        )
        mono = 0.5 * (x[:, 0] + x[:, 1])
        return self.forward_from_16k_mono(
            __import__("torchaudio").functional.resample(mono, self.sr, 16000)
            if self.resampler == "kaiser"
            else fft_resample(mono, self.sr, 16000),
            pad_to_10s=pad_to_10s,
        )


DiffAudioBox = DiffAudioBoxPQ


def _find_fxenc_ckpt() -> Path:
    hits = sorted(
        (Path.home() / ".cache" / "fxencoder_plusplus").glob("**/fxenc_plusplus_default.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return (
        hits[0]
        if hits
        else Path(
            __import__("fxencoder_plusplus.model", fromlist=["get_model_path"]).get_model_path(
                "default"
            )
        )
    )


class FastFxEncoderPlusPlus(nn.Module):
    """Exact native-`torch.stft` drop-in for `Fx-Encoder++` (128-d stereo, `cos=1.000`)."""

    def __init__(self, device: str | torch.device | None = None) -> None:
        super().__init__()
        self.dev = resolve_device(device)
        self.register_buffer(
            "win_stft", torch.hann_window(2048, periodic=True, dtype=torch.float32)
        )
        self.register_buffer("melW", torch.zeros((1025, 64), dtype=torch.float32))
        self.conv_block1, self.conv_block2, self.conv_block3 = (
            _AFxConvBlock(2, 64),
            _AFxConvBlock(64, 128),
            _AFxConvBlock(128, 256),
        )
        self.conv_block4, self.conv_block5, self.conv_block6 = (
            _AFxConvBlock(256, 512),
            _AFxConvBlock(512, 1024),
            _AFxConvBlock(1024, 2048),
        )
        self.fc_1 = nn.Linear(2048, 2048, bias=True)
        self.fx_encoder_projection = nn.Sequential(
            nn.Linear(2048, 128), nn.ReLU(), nn.Linear(128, 128)
        )
        self._load_weights()
        self.to(self.dev).eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def _load_weights(self) -> None:
        ckpt = torch.load(str(_find_fxenc_ckpt()), map_location="cpu", weights_only=False)
        sd, mapped = (
            (ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt),
            {},
        )
        for k, v in sd.items():
            kk = k[len("module.") :] if k.startswith("module.") else k
            if kk == "fx_encoder.logmel_extractor.melW":
                mapped["melW"] = v
            elif kk.startswith(("fx_encoder.conv_block", "fx_encoder.fc_1.")):
                mapped[kk[len("fx_encoder.") :]] = v
            elif kk.startswith("fx_encoder_projection."):
                mapped[kk] = v
        if "melW" not in mapped:
            import librosa

            mapped["melW"] = torch.from_numpy(
                librosa.filters.mel(
                    sr=44100, n_fft=2048, n_mels=64, fmin=50, fmax=18000, htk=False, norm="slaney"
                ).T.astype(np.float32)
            )
        missing, _ = self.load_state_dict(mapped, strict=False)
        if bad := [m for m in missing if m != "win_stft"]:
            raise RuntimeError(f"FastFxEncoderPlusPlus missing keys: {bad[:8]}")

    def forward(self, wav_stereo: torch.Tensor, sr_in: int = 44100) -> torch.Tensor:
        if int(sr_in) != 44100:
            wav_stereo = fft_resample(wav_stereo, sr_in=int(sr_in), sr_out=44100)
        B, C, N = wav_stereo.shape
        Z = torch.stft(
            wav_stereo.reshape(B * C, N),
            n_fft=2048,
            hop_length=512,
            win_length=2048,
            window=self.win_stft,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        mel = torch.matmul((Z.real * Z.real + Z.imag * Z.imag).transpose(1, 2), self.melW)
        x = (
            ((10.0 * torch.log10(mel.clamp(min=1e-10)).clamp(-80.0, 40.0) + 80.0) / 120.0) * 2.0
            - 1.0
        ).reshape(B, C, -1, 64)
        for blk, pool in (
            (self.conv_block1, (2, 2)),
            (self.conv_block2, (2, 2)),
            (self.conv_block3, (2, 2)),
            (self.conv_block4, (2, 2)),
            (self.conv_block5, (2, 2)),
            (self.conv_block6, (1, 1)),
        ):
            x = blk(x, pool)
        x = x.mean(dim=3)
        return F.normalize(
            self.fx_encoder_projection(F.relu(self.fc_1(x.amax(dim=2) + x.mean(dim=2)))),
            p=2,
            dim=-1,
        )


class DiffDAC44k(nn.Module):
    """Optional differentiable DAC-44.1k encoder + Ledoit-Wolf Mahalanobis OOD barrier."""

    def __init__(
        self, device: str | torch.device | None = None, ref_npz: Path | None = None
    ) -> None:
        super().__init__()
        import transformers

        transformers.logging.set_verbosity_error()
        self.dev = resolve_device(device)
        dac = transformers.DacModel.from_pretrained("descript/dac_44khz")
        self.encoder = dac.encoder.to(self.dev).eval()
        del dac
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        npz = np.load(str(ref_npz or (V2_CACHE_DIR / "ref_dac_lw_v2.npz")), allow_pickle=True)
        for nm in ("pca_mean", "pca_components", "lw_loc", "lw_prec"):
            self.register_buffer(
                nm, torch.from_numpy(np.asarray(npz[nm], dtype=np.float32)).to(self.dev)
            )
        self.tau95, self.lufs_norm = (
            float(npz["tau95"][0]),
            DiffLufsNormalizer(sr=SR_DEFAULT, device=self.dev),
        )

    def forward(
        self, wav_stereo: torch.Tensor, *, already_norm14: bool = False, max_sec: float = 3.0
    ) -> dict[str, torch.Tensor]:
        x = (
            wav_stereo
            if already_norm14
            else self.lufs_norm(wav_stereo, target_lufs=-14.0, peak_cap=0.99)[0]
        )
        mono, max_n = 0.5 * (x[:, 0] + x[:, 1]), int(round(max_sec * SR_DEFAULT))
        if mono.shape[-1] > max_n:
            mono = mono[:, (i0 := (mono.shape[-1] - max_n) // 2) : i0 + max_n]
        z = self.encoder(mono.unsqueeze(1))
        feat = torch.cat([z.mean(dim=-1), torch.sqrt(z.var(dim=-1, unbiased=False) + 1e-8)], dim=-1)
        d = torch.matmul(
            feat - self.pca_mean.unsqueeze(0), self.pca_components.T
        ) - self.lw_loc.unsqueeze(0)
        mahal = torch.sqrt(torch.sum(torch.matmul(d, self.lw_prec) * d, dim=-1).clamp(min=1e-8))
        return {
            "dac_mahal": mahal,
            "s_dac": torch.clamp(
                95.0 - 45.0 * F.relu(mahal / max(self.tau95, 1.0) - 0.85), 0.0, 100.0
            ),
            "dac_ood_ex": F.relu(mahal - self.tau95 * 1.15) / max(self.tau95, 1.0),
            "feat": feat,
        }


FastFxEncPP = FastFxEncoderPlusPlus
DiffDAC = DiffDAC44k


class DiffOrthBTv7(nn.Module):
    """Differentiable 22-d `FxEnc++` + `AFx-Rep` + 16-d DSP + 5-seed `OrthBTv7MLP`."""

    def __init__(
        self,
        *,
        fx_model: FastFxEncoderPlusPlus | None = None,
        afx_model: FastAFxRepCnn14 | None = None,
        sr: int = SR_DEFAULT,
        device: str | torch.device | None = None,
        ckpt_path: Path | None = None,
    ) -> None:
        super().__init__()
        self.sr, self.dev = int(sr), resolve_device(device)
        self.lufs_norm = DiffLufsNormalizer(sr=self.sr, device=self.dev)
        if fx_model is None:
            k_fx = ("fxenc", str(self.dev))
            if k_fx not in _FROZEN_BACKBONE_CACHE:
                _FROZEN_BACKBONE_CACHE[k_fx] = FastFxEncoderPlusPlus(device=self.dev)
            fx_model = _FROZEN_BACKBONE_CACHE[k_fx]
        self.fx_model = fx_model
        if afx_model is None:
            k_afx = ("afxrep", str(self.dev))
            if k_afx not in _FROZEN_BACKBONE_CACHE:
                if (afx_ckpt := _find_local_afx_ckpt()) is None:
                    raise FileNotFoundError("AFx-Rep checkpoint not found")
                m_afx = FastAFxRepCnn14()
                m_afx.load_checkpoint(afx_ckpt)
                m_afx.to(self.dev).eval()
                for p in m_afx.parameters():
                    p.requires_grad_(False)
                _FROZEN_BACKBONE_CACHE[k_afx] = m_afx
            afx_model = _FROZEN_BACKBONE_CACHE[k_afx]
        self.afx_model = afx_model
        import os

        _eff_bt = ckpt_path or os.environ.get("ALCHEMIST_BT_CKPT")
        if _eff_bt is None:
            _cand = V2_CACHE_DIR / "bt_judge_default.pt"
            if not _cand.exists() and V2_CACHE_DIR.is_dir():
                _pts = sorted(V2_CACHE_DIR.glob("*.pt"))
                if _pts:
                    _cand = _pts[0]
            _eff_bt = _cand
        bt = torch.load(
            str(_eff_bt),
            map_location="cpu",
            weights_only=False,
        )
        self.clean_lcb_ref, self.bad_lcb_ref = float(bt["clean_lcb_ref"]), float(bt["bad_lcb_ref"])
        self.register_buffer(
            "z_mu", torch.from_numpy(np.asarray(bt["mu"], dtype=np.float32)).to(self.dev)
        )
        self.register_buffer(
            "z_sd", torch.from_numpy(np.asarray(bt["sd"], dtype=np.float32)).to(self.dev)
        )
        for pfx, key in (("fx", "fx_meta"), ("am", "afx_mid_meta"), ("as", "afx_side_meta")):
            m = bt[key]
            for fld, buf in (
                ("mu_cos", "mu_cos"),
                ("pca_mean", "pca_mean"),
                ("pca_components", "pca_comp"),
                ("lw_loc", "lw_loc"),
                ("lw_prec", "lw_prec"),
            ):
                self.register_buffer(
                    f"{pfx}_{buf}",
                    torch.from_numpy(np.asarray(m[fld], dtype=np.float32)).to(self.dev),
                )
            setattr(self, f"{pfx}_tau95", float(m["tau95"]))
        from mix_alchemist.audit import rating_v2 as rv2

        rv2._ensure_torch()
        self.mlps = nn.ModuleList()
        for st in bt["model_states"]:
            mlp = rv2.OrthBTv7MLP(in_dim=len(bt["feature_names"]))
            mlp.load_state_dict(st)
            mlp.to(self.dev).eval()
            for p in mlp.parameters():
                p.requires_grad_(False)
            self.mlps.append(mlp)
        self.n_fft, self.hop = (2048, 512) if self.sr <= 28000 else (4096, 1024)
        self.register_buffer(
            "win",
            torch.hann_window(self.n_fft, periodic=True, dtype=torch.float32, device=self.dev),
        )
        freqs = np.fft.rfftfreq(self.n_fft, d=1.0 / self.sr).astype(np.float32)

        def _m(f1, f2, inc=False):
            return torch.from_numpy(
                ((freqs >= f1) & (freqs <= f2 if inc else freqs < f2)).astype(np.float32)
            ).to(self.dev)

        self.register_buffer("m_tot", _m(20.0, 20000.0, True))
        self.register_buffer(
            "M_bands8",
            torch.stack(
                [
                    _m(a, b)
                    for a, b in (
                        (20, 60),
                        (60, 120),
                        (120, 250),
                        (250, 500),
                        (500, 1000),
                        (1000, 2500),
                        (2500, 5000),
                        (5000, 10000),
                    )
                ],
                dim=0,
            ),
        )
        self.register_buffer(
            "M_ms3",
            torch.stack([_m(a, b) for a, b in ((150, 400), (400, 1000), (6000, 16000))], dim=0),
        )
        for nm, a, b, inc in (
            ("m_sub120", 20.0, 120.0, True),
            ("m_hf6k12k", 6000.0, 12000.0, True),
            ("m_cc_lo", 500.0, 2000.0, False),
            ("m_cc_hi", 2000.0, 6000.0, True),
        ):
            self.register_buffer(nm, _m(a, b, inc))
        self._ref_cos_targets: dict[str, torch.Tensor] = {}
        self.ref_afx_cos_to_bt7: float | None = None

    def set_ref_targets(
        self, *, afx_mid: Any = None, afx_side: Any = None, fx: Any = None
    ) -> float | None:
        """Override `s_cos` targets with `--ref`'s own AFx-Rep / Fx-Enc++ unit embeddings."""
        self._ref_cos_targets, self.ref_afx_cos_to_bt7 = {}, None
        for k, raw in (("am", afx_mid), ("as", afx_side), ("fx", fx)):
            if raw is None:
                continue
            t = F.normalize(
                torch.as_tensor(raw, dtype=torch.float32, device=self.dev).reshape(-1), p=2, dim=-1
            )
            if t.numel() == getattr(self, f"{k}_mu_cos").numel():
                self._ref_cos_targets[k] = t
        if "am" in self._ref_cos_targets:
            self.ref_afx_cos_to_bt7 = float(
                (self._ref_cos_targets["am"] * F.normalize(self.am_mu_cos, p=2, dim=-1))
                .sum()
                .item()
            )
        return self.ref_afx_cos_to_bt7

    def _lw_mahal(self, vec: torch.Tensor, pfx: str) -> tuple[torch.Tensor, torch.Tensor]:
        v = F.normalize(vec, p=2, dim=-1)
        cos = (v * getattr(self, f"{pfx}_mu_cos").unsqueeze(0)).sum(dim=-1)
        d = torch.matmul(
            v - getattr(self, f"{pfx}_pca_mean").unsqueeze(0), getattr(self, f"{pfx}_pca_comp").T
        ) - getattr(self, f"{pfx}_lw_loc").unsqueeze(0)
        return cos, torch.sqrt(
            torch.sum(torch.matmul(d, getattr(self, f"{pfx}_lw_prec")) * d, dim=-1).clamp(min=1e-8)
        )

    def extract_orth_dsp_16(self, x: torch.Tensor) -> torch.Tensor:
        B, _C, N = x.shape
        ZL = torch.stft(
            x[:, 0],
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.win,
            center=True,
            return_complex=True,
        )
        ZR = torch.stft(
            x[:, 1],
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.win,
            center=True,
            return_complex=True,
        )
        ZM, ZS = 0.5 * (ZL + ZR), 0.5 * (ZL - ZR)
        PL, PR, PM, PS = (
            (ZL.real**2 + ZL.imag**2).mean(-1),
            (ZR.real**2 + ZR.imag**2).mean(-1),
            (ZM.real**2 + ZM.imag**2).mean(-1),
            (ZS.real**2 + ZS.imag**2).mean(-1),
        )
        Ptot = 0.5 * (PL + PR)
        rel8 = 10.0 * torch.log10(
            torch.matmul(Ptot, self.M_bands8.T).clamp(min=1e-12)
            / (Ptot * self.m_tot).sum(-1, keepdim=True).clamp(min=1e-12)
        )
        sm3 = torch.clamp(
            10.0
            * torch.log10(
                torch.matmul(PS, self.M_ms3.T).clamp(min=1e-12)
                / torch.matmul(PM, self.M_ms3.T).clamp(min=1e-12)
            ),
            -25.0,
            10.0,
        )
        sub_corr = torch.clamp(
            ((ZL.real * ZR.real + ZL.imag * ZR.imag).mean(-1) * self.m_sub120).sum(-1)
            / torch.sqrt(
                ((PL * self.m_sub120).sum(-1) * (PR * self.m_sub120).sum(-1)).clamp(min=1e-12)
            ),
            -1.0,
            1.0,
        )
        n_sec = max(1, N // self.sr)
        xs = x[:, :, : n_sec * self.sr].reshape(B, 2, n_sec, self.sr)
        xa_s = xs.abs().reshape(B, n_sec, -1)
        pk_ex = xa_s.amax(-1)
        pk_sm = (1.0 / 35.0) * torch.logsumexp(35.0 * xa_s, dim=-1) - math.log(
            xa_s.shape[-1]
        ) / 35.0
        med_crest = torch.median(
            20.0
            * torch.log10(
                (pk_sm + (pk_ex - pk_sm).detach() + 1e-8)
                / (torch.sqrt((xs**2).mean(dim=(1, 3)) + 1e-12) + 1e-8)
            ),
            dim=-1,
        ).values
        hop20 = int(0.02 * self.sr)
        n_fr = max(4, N // hop20)
        frms_s, _ = torch.sort(
            torch.sqrt(
                (x[:, :, : n_fr * hop20].reshape(B, 2, n_fr, hop20) ** 2).mean(dim=(1, 3)) + 1e-12
            ),
            dim=-1,
        )
        trans_ratio = torch.clamp(
            20.0
            * torch.log10(
                (frms_s[:, int(round(0.95 * (n_fr - 1)))] + 1e-12)
                / (frms_s[:, int(round(0.50 * (n_fr - 1)))] + 1e-12)
            ),
            0.0,
            18.0,
        )
        hf_db = 10.0 * torch.log10(
            ((ZM.real**2 + ZM.imag**2) * self.m_hf6k12k.view(1, -1, 1)).sum(1).clamp(min=1e-14)
        )
        hf_s, _ = torch.sort(hf_db, dim=-1)
        t_st = hf_db.shape[-1]
        p20, p80 = (
            hf_s[:, max(0, int(0.20 * (t_st - 1)))].unsqueeze(-1).detach(),
            hf_s[:, min(t_st - 1, int(0.80 * (t_st - 1)))].unsqueeze(-1).detach(),
        )
        sust_w = torch.sigmoid(2.0 * (hf_db[:, :-1] - p20)) * torch.sigmoid(
            2.0 * (p80 - hf_db[:, :-1])
        )
        hf_rough = torch.clamp(
            (torch.abs(hf_db[:, 1:] - hf_db[:, :-1]) * sust_w).sum(-1) / (sust_w.sum(-1) + 1e-6),
            0.0,
            15.0,
        )
        ms_lo = 10.0 * torch.log10(
            ((PM * self.m_cc_lo).sum(-1) + 1e-12) / ((PS * self.m_cc_lo).sum(-1) + 1e-12)
        )
        ms_hi = 10.0 * torch.log10(
            ((PM * self.m_cc_hi).sum(-1) + 1e-12) / ((PS * self.m_cc_hi).sum(-1) + 1e-12)
        )
        return torch.cat(
            [
                rel8,
                sm3,
                sub_corr.unsqueeze(-1),
                med_crest.unsqueeze(-1),
                trans_ratio.unsqueeze(-1),
                hf_rough.unsqueeze(-1),
                torch.clamp(ms_lo - ms_hi, -18.0, 18.0).unsqueeze(-1),
            ],
            dim=-1,
        )

    def forward(
        self,
        wav_stereo: torch.Tensor,
        *,
        already_norm14: bool = False,
        already_norm10: bool = False,
    ) -> dict[str, torch.Tensor]:
        x14 = (
            wav_stereo
            if (already_norm14 or already_norm10)
            else self.lufs_norm(wav_stereo, target_lufs=-14.0, peak_cap=0.99)[0]
        )
        fx_emb = self.fx_model(x14, sr_in=self.sr)
        am_emb, as_emb = self.afx_model(x14, sr_in=self.sr)
        f_cos, f_m = self._lw_mahal(fx_emb, "fx")
        am_cos, am_m = self._lw_mahal(am_emb, "am")
        as_cos, as_m = self._lw_mahal(as_emb, "as")
        X = torch.cat(
            [
                torch.stack(
                    [f_cos, torch.log1p(f_m), am_cos, torch.log1p(am_m), as_cos, torch.log1p(as_m)],
                    dim=-1,
                ),
                self.extract_orth_dsp_16(x14),
            ],
            dim=-1,
        )
        Xz = (X - self.z_mu.unsqueeze(0)) / self.z_sd.unsqueeze(0)
        sp = torch.stack([mlp(Xz) for mlp in self.mlps], dim=0)
        lcb = sp.mean(dim=0) - torch.sqrt(sp.var(dim=0, unbiased=False) + 1e-8)
        span = max(abs(self.clean_lcb_ref - self.bad_lcb_ref), 1.0)
        s_bt7 = 100.0 * torch.sigmoid(
            (lcb - (self.bad_lcb_ref - 0.20 * span)) / max(0.45 * span, 0.5)
        )
        fc_t = (
            (F.normalize(fx_emb, p=2, dim=-1) * self._ref_cos_targets["fx"].unsqueeze(0)).sum(-1)
            if "fx" in self._ref_cos_targets
            else f_cos
        )
        amc_t = (
            (F.normalize(am_emb, p=2, dim=-1) * self._ref_cos_targets["am"].unsqueeze(0)).sum(-1)
            if "am" in self._ref_cos_targets
            else am_cos
        )
        asc_t = (
            (F.normalize(as_emb, p=2, dim=-1) * self._ref_cos_targets["as"].unsqueeze(0)).sum(-1)
            if "as" in self._ref_cos_targets
            else as_cos
        )
        s_cos = torch.clamp(
            20.0 + (0.40 * fc_t + 0.35 * amc_t + 0.25 * asc_t - 0.25) * (75.0 / 0.45), 0.0, 100.0
        )
        ood_ex = (
            F.relu(f_m / max(self.fx_tau95, 1.0) - 1.5)
            + F.relu(am_m / max(self.am_tau95, 1.0) - 1.5)
            + F.relu(as_m / max(self.as_tau95, 1.0) - 1.5)
        )
        return {
            "bt_v7_lcb": lcb,
            "s_bt7": s_bt7,
            "s_cos": s_cos,
            "f_fx_afx": torch.clamp(0.70 * s_bt7 + 0.30 * s_cos, 0.0, 100.0),
            "ood_excess": ood_ex,
            "fx_emb": fx_emb,
            "afx_mid_emb": am_emb,
            "afx_side_emb": as_emb,
            "X_22": X,
        }
