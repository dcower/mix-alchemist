"""Alchemist 2.0 Differentiable Perceptual Judge (`DiffJudge`) on Apple MPS / CPU.

Exact autograd through `DiffAudioBoxPQ` (WavLM `feature_grad_mult=1.0`, unpadded 4s FFT
`44.1k->16k`, `-14 LUFS`), `FastFxEncoderPlusPlus` (`cos=1.000`), `FastAFxRepCnn14`
(from `diff_afx_loss.py`), `DiffOrthBTv7`, optional amortized `DiffDAC44k`, optional
`user_pref_vec` linear residual (`-w_user^T phi`), and calibrated physical floor hinges
(`TP<=-1.50` w/ 4x-OS parity buffer, `LUFS -11.5±0.5`, `SubMono>=0.90`, `dMS>=-1.60`,
`near95`, `KP3_25ms`/`KP3_HP160`, and `|dGtr|<=1.15 dB`).
"""

from __future__ import annotations

import gc
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from mix_alchemist.engine.diff_ar_ops import resolve_device
from mix_alchemist.engine.diff_clip_loss import (
    DiffClipDistortionLoss,
    DiffDrumKitBalancePrior,
)
from mix_alchemist.engine.diff_int6_guard import DiffInt6Guard
from mix_alchemist.engine.diff_ref_metrics import (
    SR_DEFAULT,
    V2_CACHE_DIR,
    DiffSpectralL1Module,
    _lufs_from_kt,
    _make_stft_weights,
    apply_vocal_adjusted_ref_conditioning,
    diff_kick_pump_dual_db,
    diff_kick_pump_hp160_db,
    diff_sub_ceiling_surrogate,
    eval_era_psycho_floors,
    steady_kick_window_mask,
)
from mix_alchemist.engine.diff_stem_loss import DiffMicroDynamicsLoss, DiffStemRefLoss
from mix_alchemist.engine.mix_critique import (
    MixCritique,
    eval_judge_pref_and_critique,
    parse_critiques,
)
from mix_alchemist.engine.neural_control_field import DiffMacroArcLoss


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
        bt = torch.load(
            str(ckpt_path or (V2_CACHE_DIR / "bt_judge_default.pt")),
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


class DiffJudge(nn.Module):
    """Unified multi-bandwidth differentiable perceptual + multi-ref Era/PsychoDSP/L1 judge."""

    def __init__(
        self,
        ref_bundle: Mapping[str, Any] | None = None,
        *,
        sr: int = SR_DEFAULT,
        device: str | torch.device | None = None,
        use_audiobox: bool = True,
        use_bt7: bool = True,
        use_dac: bool = False,
        dac_every_k: int = 3,
        ab_pad_to_10s: bool = False,
        ab_use_checkpoint: bool = False,
        ab_resampler: str = "fft",
        floor_cfg: FloorConfig | None = None,
        weights: JudgeWeights | None = None,
        user_pref_vec: torch.Tensor | np.ndarray | Sequence[float] | None = None,
        user_pref_weight: float | None = None,
        critiques: Sequence[Any] | str | Path | None = None,
        song_has_vocals: bool | None = None,
        is_raw_multitrack: bool = False,
        is_neutral_stems: bool = False,
        stem_anchor_shifts_db: Mapping[str, float] | None = None,
        macro_arc_loss: DiffMacroArcLoss | None = None,
        clip_dist_loss: DiffClipDistortionLoss | None = None,
        drum_kit_prior: DiffDrumKitBalancePrior | None = None,
        use_int6_guard: bool = True,
        w_int6: float = 1.0,
        int6_guard: DiffInt6Guard | None = None,
    ) -> None:
        super().__init__()
        self.sr, self.dev, self.dac_every_k = (
            int(sr),
            resolve_device(device),
            max(1, int(dac_every_k)),
        )
        self.song_has_vocals, self.is_raw_multitrack, self.is_neutral_stems = (
            song_has_vocals,
            bool(is_raw_multitrack),
            bool(is_neutral_stems),
        )
        self._stem_anchor_shifts_db: dict[str, float] = {
            str(k).lower(): float(v) for k, v in (stem_anchor_shifts_db or {}).items()
        }
        self.floors, self.weights, self._default_floors = (
            (floor_cfg if floor_cfg is not None else FloorConfig()),
            (weights if weights is not None else JudgeWeights()),
            (floor_cfg is None),
        )
        if user_pref_weight is not None:
            self.weights.w_user_pref = float(user_pref_weight)
        self.ab = (
            DiffAudioBoxPQ(
                sr=self.sr,
                device=self.dev,
                use_checkpoint=ab_use_checkpoint,
                pad_to_10s=ab_pad_to_10s,
                resampler=ab_resampler,
            )
            if use_audiobox
            else None
        )
        self.bt = DiffOrthBTv7(sr=self.sr, device=self.dev) if use_bt7 else None
        self.dac = DiffDAC44k(device=self.dev) if use_dac else None
        self.lufs_norm, self.spec_l1 = (
            DiffLufsNormalizer(sr=self.sr, device=self.dev),
            DiffSpectralL1Module(sr=self.sr, sharp_cal=0.95, device=self.dev),
        )
        (
            self._has_ref_bundle,
            self.vocal_adjusted_ref_active,
            self.ref_ms_ceil_db,
            self.sharp_min,
            self.sharp_max,
            self.ab_pq_ref,
            self.ab_ce_ref,
            self._user_pref_vec,
        ) = False, False, None, 1.50, 1.80, 6.993, 6.368, None
        (
            self._bt_weight_scale,
            self._scos_weight_scale,
            self._pq_weight_scale,
            self._ref_punch_denom,
            self._ref_mps_denom,
            self._arc_delta_max,
        ) = 1.0, 1.0, 1.0, None, None, None
        self.stem_ref_loss: DiffStemRefLoss | None = None
        self.micro_dyn_loss: DiffMicroDynamicsLoss | None = None
        self.ref_afx_cos_to_bt7: float | None = None
        self.macro_arc_loss: DiffMacroArcLoss = (
            macro_arc_loss if macro_arc_loss is not None else DiffMacroArcLoss(sr=self.sr)
        )
        self.clip_dist_loss: DiffClipDistortionLoss = (
            clip_dist_loss if clip_dist_loss is not None else DiffClipDistortionLoss(sr=self.sr)
        )
        self.drum_kit_prior: DiffDrumKitBalancePrior = (
            drum_kit_prior if drum_kit_prior is not None else DiffDrumKitBalancePrior()
        )
        self.use_int6_guard: bool = bool(use_int6_guard)
        self.w_int6: float = float(w_int6)
        self.int6_guard: DiffInt6Guard | None = (
            (int6_guard if int6_guard is not None else DiffInt6Guard(sr=self.sr))
            if self.use_int6_guard
            else None
        )
        self._custom_macro_arc = macro_arc_loss is not None
        self._critiques: list[MixCritique] = parse_critiques(critiques) if critiques else []
        if ref_bundle is not None:
            self.set_ref_bundle(ref_bundle)
        if user_pref_vec is not None:
            self.set_user_pref(user_pref_vec)

    def set_ref_bundle(self, ref_bundle: Mapping[str, Any] | None) -> None:
        if ref_bundle is None:
            self._has_ref_bundle = False
            self.vocal_adjusted_ref_active = False
            return
        ref_bundle = apply_vocal_adjusted_ref_conditioning(
            ref_bundle, song_has_vocals=self.song_has_vocals
        )
        self.vocal_adjusted_ref_active = bool(ref_bundle.get("vocal_adjusted_applied", False))
        self.clip_dist_loss.set_ref_corridor(
            ref_bass_thd_max=ref_bundle.get("ref_bass_thd_max"),
            ref_bass_kurt_max=ref_bundle.get("ref_bass_kurt_max"),
        )
        b7_raw = ref_bundle.get("per_ref_erb_b7")
        if b7_raw is None:
            b7_raw = (
                ref_bundle.get("b7_db")
                if ref_bundle.get("b7_db") is not None
                else ref_bundle["bands7_db"]
            )
        b7_np = np.asarray(b7_raw, dtype=np.float32)
        if b7_np.ndim == 1:
            b7_np = b7_np[None, :]
        b9_raw = (
            ref_bundle.get("b9_db")
            if ref_bundle.get("b9_db") is not None
            else ref_bundle.get("bands9_db")
        )
        if b9_raw is None:
            xp = np.linspace(0.0, 1.0, b7_np.shape[-1], dtype=np.float32)
            xq = np.linspace(0.0, 1.0, 9, dtype=np.float32)
            b9_np = np.stack([np.interp(xq, xp, row).astype(np.float32) for row in b7_np], axis=0)
        else:
            b9_np = np.asarray(b9_raw, dtype=np.float32)
            if b9_np.ndim == 1:
                b9_np = b9_np[None, :]
        ms5_raw = (
            ref_bundle.get("per_ref_ms5")
            if ref_bundle.get("per_ref_ms5") is not None
            else ref_bundle["ms5_db"]
        )
        ms5_np = np.asarray(ms5_raw, dtype=np.float32)
        if ms5_np.ndim == 1:
            ms5_np = ms5_np[None, :]
        lufs_raw = (
            ref_bundle.get("per_ref_lufs")
            if ref_bundle.get("per_ref_lufs") is not None
            else ref_bundle["lufs"]
        )
        lufs_np = np.asarray(lufs_raw, dtype=np.float32).reshape(-1)
        crest_raw = (
            ref_bundle.get("per_ref_crest")
            if ref_bundle.get("per_ref_crest") is not None
            else ref_bundle["crest_1s"]
        )
        crest_np = np.asarray(crest_raw, dtype=np.float32).reshape(-1)
        for nm, arr in (
            ("ref_b7", b7_np),
            ("ref_b9", b9_np),
            ("ref_ms5", ms5_np),
            ("ref_lufs", lufs_np),
            ("ref_crest", crest_np),
        ):
            self.register_buffer(nm, torch.from_numpy(arr).to(self.dev))
        self.sharp_min, self.sharp_max = (
            float(ref_bundle.get("sharp_min", ref_bundle.get("sharpness_min", 1.50))),
            float(ref_bundle.get("sharp_max", ref_bundle.get("sharpness_max", 1.80))),
        )
        self.spec_l1.sharp_cal, self.ab_pq_ref, self.ab_ce_ref = (
            float(ref_bundle.get("sharp_cal", 0.95)),
            float(ref_bundle.get("audiobox_pq_mean", 6.993)),
            float(ref_bundle.get("audiobox_ce_mean", 6.368)),
        )
        self.ref_ms_ceil_db = (
            float(ref_bundle["ms_ceil_db"]) if ref_bundle.get("ms_ceil_db") is not None else None
        )
        self._has_ref_bundle = True
        self._ref_punch_denom = (
            float(ref_bundle["punch_mean"]) if ref_bundle.get("punch_mean") is not None else None
        )
        self._ref_mps_denom = (
            float(ref_bundle["erb_mps_mean"])
            if ref_bundle.get("erb_mps_mean") is not None
            else None
        )
        tol = (
            ref_bundle.get("adaptive_tolerances")
            if isinstance(ref_bundle.get("adaptive_tolerances"), Mapping)
            else {}
        )
        if tol and self._default_floors:
            self.floors = FloorConfig.from_ref_profile(tol)
        arc = (
            ref_bundle.get("song_arc_ref")
            if isinstance(ref_bundle.get("song_arc_ref"), Mapping)
            else {}
        )
        self._arc_delta_max = (
            float(
                np.clip(
                    max(
                        1.80, 0.35 * float(arc.get("delta_l_p95_p10", arc.get("delta_l_ref", 5.5)))
                    ),
                    1.60,
                    4.00,
                )
            )
            if arc.get("arc_confident")
            else None
        )
        embs = (
            ref_bundle.get("embeddings")
            if isinstance(ref_bundle.get("embeddings"), Mapping)
            else {}
        )
        use_inst = (self.song_has_vocals is False) and bool(ref_bundle.get("ref_has_vocals", False))
        am_t = embs.get("afx_mid_inst" if use_inst and "afx_mid_inst" in embs else "afx_mid_full")
        as_t = embs.get(
            "afx_side_inst" if use_inst and "afx_side_inst" in embs else "afx_side_full"
        )
        fx_t = embs.get("fx_inst" if use_inst and "fx_inst" in embs else "fx_full")
        self.ref_afx_cos_to_bt7 = (
            self.bt.set_ref_targets(afx_mid=am_t, afx_side=as_t, fx=fx_t)
            if self.bt is not None
            else None
        )
        non_rock = (str(tol.get("regime", "")) in ("high_dr_acoustic", "sub_808_heavy")) or (
            self.ref_afx_cos_to_bt7 is not None and self.ref_afx_cos_to_bt7 < 0.72
        )
        self._bt_weight_scale, self._scos_weight_scale, self._pq_weight_scale = (
            (0.35, 2.5, 1.25) if non_rock else (1.0, 1.0, 1.0)
        )
        sdna = (
            ref_bundle.get("stem_dna")
            if isinstance(ref_bundle.get("stem_dna"), Mapping)
            else (ref_bundle.get("corridors") or {}).get("stem_dna")
        )
        self.stem_ref_loss = (
            DiffStemRefLoss(sdna, sr=self.sr, device=self.dev)
            if (isinstance(sdna, Mapping) and sdna.get("stem_dna_available"))
            else None
        )
        corr = (
            ref_bundle.get("corridors") if isinstance(ref_bundle.get("corridors"), Mapping) else {}
        )
        self.micro_dyn_loss = (
            DiffMicroDynamicsLoss(
                crest4_lo=corr.get("crest4_lo"),
                crest4_hi=corr.get("crest4_hi"),
                mps2_lo=corr.get("mps2_lo"),
                mps2_hi=corr.get("mps2_hi"),
                drums_crest4_lo=(sdna or {}).get("drums_crest4_lo")
                if isinstance(sdna, Mapping)
                else None,
                drums_crest4_hi=(sdna or {}).get("drums_crest4_hi")
                if isinstance(sdna, Mapping)
                else None,
                sr=self.sr,
                device=self.dev,
            )
            if (corr.get("crest4_lo") or corr.get("mps2_lo"))
            else None
        )
        if not self._custom_macro_arc:
            self.macro_arc_loss = DiffMacroArcLoss.from_ref_bundle(ref_bundle, sr=self.sr)

    def set_user_pref(
        self,
        w_user: torch.Tensor | np.ndarray | Sequence[float] | None,
        weight: float | None = None,
    ) -> None:
        if weight is not None:
            self.weights.w_user_pref = float(weight)
        self._user_pref_vec = (
            None
            if w_user is None
            else torch.as_tensor(w_user, dtype=torch.float32, device=self.dev).reshape(-1)
        )

    def set_critiques(
        self, critiques: Sequence[Any] | str | Path | None, weight: float | None = None
    ) -> None:
        if weight is not None:
            self.weights.w_critique = float(weight)
        self._critiques = parse_critiques(critiques) if critiques else []

    def set_stem_anchor_shifts(self, shifts_db: Mapping[str, float] | None) -> None:
        self._stem_anchor_shifts_db = {
            str(k).lower(): float(v) for k, v in (shifts_db or {}).items()
        }

    def resolve_stem_anchor_policy(
        self,
        *,
        is_raw_multitrack: bool | None = None,
        is_neutral_stems: bool | None = None,
        stem_anchor_shifts_db: Mapping[str, float] | None = None,
    ) -> tuple[bool, bool, dict[str, float], set[str]]:
        """Derive per-family anchor shifts & relaxations from neutral stems, directions, and critiques."""
        raw_mt = self.is_raw_multitrack if is_raw_multitrack is None else bool(is_raw_multitrack)
        neut = self.is_neutral_stems if is_neutral_stems is None else bool(is_neutral_stems)
        shifts = dict(self._stem_anchor_shifts_db)
        if stem_anchor_shifts_db:
            for k, v in stem_anchor_shifts_db.items():
                shifts[str(k).lower()] = float(v)
        relaxed: set[str] = {k for k, v in shifts.items() if abs(v) > 1e-4}
        for c in self._critiques:
            role_k = str(getattr(c, "stem", getattr(c, "role", ""))).strip().lower()
            band_k = str(getattr(c, "band", "")).strip().lower()
            delta_v = float(getattr(c, "direction", getattr(c, "delta_db", 0.0)))
            if role_k in (
                "guitar",
                "guitars",
                "rhythm_gtr",
                "rhythm_guitars",
                "lead_guitar",
                "lead_guitars",
            ):
                fam = "guitars"
            elif role_k in ("drums", "drum", "kick", "snare"):
                fam = "drums"
            elif role_k in ("bass", "sub", "808"):
                fam = "bass"
            else:
                fam = role_k
            if fam in ("guitars", "drums", "bass"):
                relaxed.add(fam)
                if band_k == "level" and fam not in shifts:
                    shifts[fam] = delta_v
        return raw_mt, neut, shifts, relaxed

    @property
    def dgtr_anchor_relaxed(self) -> bool:
        raw_mt, neut, _shifts, _relaxed = self.resolve_stem_anchor_policy()
        return bool(raw_mt or neut or float(self.floors.dgtr_max_db) > 1.5)

    def extract_physical(self, x4: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.spec_l1(x4, fast_physical_only=True)

    def forward(
        self,
        x: torch.Tensor,
        *,
        step: int | None = None,
        include_dac: bool | None = None,
        target_crop_lufs: torch.Tensor | None = None,
        loud_mask: torch.Tensor | None = None,
        gtr_bearing_mask: torch.Tensor | None = None,
        orig_ms_ref: torch.Tensor | None = None,
        kick_peaks: Sequence[Any] | None = None,
        orig_kp3_25: torch.Tensor | None = None,
        orig_kp3_hp160: torch.Tensor | None = None,
        gtr_bus: torch.Tensor | None = None,
        orig_gtr_pwr: torch.Tensor | None = None,
        orig_gtr_rel: torch.Tensor | None = None,
        other_bus: torch.Tensor | None = None,
        orig_other_vs_gtr: torch.Tensor | None = None,
        drums_bus: torch.Tensor | None = None,
        orig_drums_rel: torch.Tensor | None = None,
        bass_bus: torch.Tensor | None = None,
        orig_bass_rel: torch.Tensor | None = None,
        vocals_bus: torch.Tensor | None = None,
        harm_bus: torch.Tensor | None = None,
        drum_leaves: Mapping[str, torch.Tensor] | None = None,
        premaster: torch.Tensor | None = None,
        premaster_lufs: torch.Tensor | None = None,
        orig_crop_lufs: torch.Tensor | None = None,
        era_win_mask: torch.Tensor | None = None,
        dual_mult: Mapping[str, float] | None = None,
        dgtr_db: torch.Tensor | None = None,
        active_mask: torch.Tensor | None = None,
        user_pref_vec: torch.Tensor | None = None,
        is_raw_multitrack: bool | None = None,
        is_neutral_stems: bool | None = None,
        stem_anchor_shifts_db: Mapping[str, float] | None = None,
        ctrl_deltas: Mapping[str, torch.Tensor] | None = None,
        room_wet: torch.Tensor | None = None,
        phi_8d: torch.Tensor | None = None,
        disable_stem_ref: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x4 = (
            x
            if x.ndim == 4
            else (
                x.unsqueeze(0)
                if (
                    self._has_ref_bundle
                    and (
                        target_crop_lufs is not None
                        or loud_mask is not None
                        or (
                            orig_ms_ref is not None
                            and orig_ms_ref.numel() == x.shape[0]
                            and x.shape[0] > 1
                        )
                    )
                )
                else x.unsqueeze(1)
            )
        )
        B, S, C, N = x4.shape
        x_flat = x4.reshape(B * S, C, N)
        z_b, z_bs = (
            torch.zeros(B, dtype=x4.dtype, device=x4.device),
            torch.zeros((B, S), dtype=x4.dtype, device=x4.device),
        )
        run_dac = self.dac is not None and (
            include_dac
            if include_dac is not None
            else (step is None or (step % self.dac_every_k == 0))
        )
        x14 = (
            self.lufs_norm(x_flat, target_lufs=-14.0, peak_cap=0.99)[0]
            if ((self.ab is not None) or (self.bt is not None) or run_dac)
            else x_flat
        )
        if self.ab is not None:
            ab_o = self.ab(x14, already_norm14=True)
            pq_s, ce_s = ab_o["PQ"].reshape(B, S), ab_o["CE"].reshape(B, S)
        else:
            pq_s = ce_s = z_bs
        if self.bt is not None:
            bt_o = self.bt(x14, already_norm14=True)
            s_bt7_s, f_bt_s, s_cos_s, bt_lcb_s, ood_s = (
                bt_o["s_bt7"].reshape(B, S),
                bt_o["f_fx_afx"].reshape(B, S),
                bt_o["s_cos"].reshape(B, S),
                bt_o["bt_v7_lcb"].reshape(B, S),
                bt_o["ood_excess"].reshape(B, S),
            )
            x22, fx_emb = (
                bt_o["X_22"].reshape(B, S, -1).mean(1),
                bt_o["fx_emb"].reshape(B, S, -1).mean(1),
            )
        else:
            s_bt7_s = s_cos_s = bt_lcb_s = ood_s = z_bs
            f_bt_s = (
                torch.full((B, S), 50.0, dtype=x4.dtype, device=x4.device)
                if self._has_ref_bundle
                else z_bs
            )
            x22, fx_emb = (
                torch.zeros((B, 22), dtype=x4.dtype, device=x4.device),
                torch.zeros((B, 128), dtype=x4.dtype, device=x4.device),
            )
        if run_dac and self.dac is not None:
            dac_o = self.dac(x14.reshape(B, S, C, N)[:, -1], already_norm14=True, max_sec=3.0)
            dac_m, s_dac_c = dac_o["dac_mahal"], dac_o["s_dac"].view(B, 1).expand(B, S)
            l_dac = F.relu(dac_m / max(self.dac.tau95, 1.0) - self.weights.dac_ratio_margin) ** 2
        else:
            dac_m, l_dac, s_dac_c = (
                z_b,
                z_b,
                torch.full((B, S), 94.0, dtype=x4.dtype, device=x4.device),
            )
        raw_mt, neut_stems, anchor_shifts, anchor_relaxed = self.resolve_stem_anchor_policy(
            is_raw_multitrack=is_raw_multitrack,
            is_neutral_stems=is_neutral_stems,
            stem_anchor_shifts_db=stem_anchor_shifts_db,
        )
        if self._has_ref_bundle:
            lm_eff = loud_mask if loud_mask is not None else active_mask
            pf_all = self.spec_l1(x4, fast_physical_only=False)
            tot, info = eval_era_psycho_floors(
                x4,
                pf_all,
                ref_b7=self.ref_b7,
                ref_b9=self.ref_b9,
                ref_ms5=self.ref_ms5,
                ref_lufs=self.ref_lufs,
                ref_crest=self.ref_crest,
                sharp_min=self.sharp_min,
                sharp_max=self.sharp_max,
                ab_pq_ref=self.ab_pq_ref,
                ab_ce_ref=self.ab_ce_ref,
                pq_s=pq_s,
                ce_s=ce_s,
                f_bt_s=f_bt_s,
                s_cos_s=s_cos_s,
                ood_s=ood_s,
                s_dac_c=s_dac_c,
                l_dac=l_dac,
                lufs_meas_fn=self.lufs_norm.measure_lufs,
                sr=self.sr,
                target_crop_lufs=target_crop_lufs,
                loud_mask=lm_eff,
                gtr_bearing_mask=gtr_bearing_mask,
                orig_ms_ref=orig_ms_ref,
                kick_peaks=kick_peaks,
                gtr_bus=gtr_bus,
                orig_gtr_rel=orig_gtr_rel,
                other_bus=other_bus,
                orig_other_vs_gtr=orig_other_vs_gtr,
                drums_bus=drums_bus,
                orig_drums_rel=orig_drums_rel,
                bass_bus=bass_bus,
                orig_bass_rel=orig_bass_rel,
                premaster=premaster,
                premaster_lufs=premaster_lufs,
                orig_crop_lufs=orig_crop_lufs,
                ref_ms_ceil_db=(
                    self.floors.ms_ceil_db
                    if self.floors.ms_ceil_db is not None
                    else self.ref_ms_ceil_db
                ),
                era_win_mask=era_win_mask,
                dual_mult=dual_mult,
                weights=self.weights,
                floors=self.floors,
                ref_punch_denom=self._ref_punch_denom,
                ref_mps_denom=self._ref_mps_denom,
                bt_weight_scale=self._bt_weight_scale,
                scos_weight_scale=self._scos_weight_scale,
                pq_weight_scale=self._pq_weight_scale,
                is_raw_multitrack=raw_mt,
                is_neutral_stems=neut_stems,
                stem_anchor_shifts_db=anchor_shifts,
                stem_anchor_relaxed=anchor_relaxed,
                arc_delta_max=self._arc_delta_max,
                kp3_max_db=self.floors.kp3_max_db,
                multiref_tau=self.weights.multiref_tau,
                multiref_corridor_w=self.weights.multiref_corridor_w,
                multiref_softmin_w=self.weights.multiref_softmin_w,
                multiref_centroid_blend=self.weights.multiref_centroid_blend,
            )
            loss_terms: dict[str, Any] = dict(info.pop("_loss_terms", {}) or {})
            phi_raw: dict[str, Any] = dict(info.pop("_phi_raw", {}) or {})
            if (
                (not disable_stem_ref)
                and self.stem_ref_loss is not None
                and any(t is not None for t in (drums_bus, bass_bus, gtr_bus, harm_bus, vocals_bus))
            ):
                pm_ref = (
                    premaster.unsqueeze(0)
                    if (premaster is not None and premaster.ndim == 3)
                    else (premaster if premaster is not None else x4)
                )
                v_sub = (
                    (vocals_bus.unsqueeze(0) if vocals_bus.ndim == 3 else vocals_bus)
                    if vocals_bus is not None
                    else None
                )
                inst_ref = (
                    (pm_ref - v_sub)
                    if (v_sub is not None and v_sub.shape == pm_ref.shape)
                    else pm_ref
                )
                inst_rms = 10.0 * torch.log10((inst_ref**2).mean(dim=(-2, -1)).clamp(min=1e-12))
                h_eff = (
                    harm_bus
                    if harm_bus is not None
                    else (
                        gtr_bus + other_bus
                        if (gtr_bus is not None and other_bus is not None)
                        else (gtr_bus if gtr_bus is not None else other_bus)
                    )
                )
                l_sr, sr_i = self.stem_ref_loss(
                    {
                        "drums": drums_bus,
                        "bass": bass_bus,
                        "guitar": gtr_bus,
                        "harmonic": h_eff,
                        "vocals": vocals_bus,
                    },
                    mix_inst_rms_db=inst_rms,
                    loud_mask=lm_eff,
                    is_raw_multitrack=(raw_mt or neut_stems),
                )
                tot = tot + l_sr.mean()
                info["loss_stem_ref"] = l_sr.mean()
                info.update({k: v.mean() for k, v in sr_i.items()})
                loss_terms["diff_stem_ref_dna"] = l_sr.mean()
            if self.micro_dyn_loss is not None:
                l_md, md_i = self.micro_dyn_loss(x4, drums_bus=drums_bus, loud_mask=lm_eff)
                tot = tot + l_md.mean()
                info["loss_micro_dyn"] = l_md.mean()
                info.update({k: v.mean() for k, v in md_i.items()})
                loss_terms["diff_micro_dyn"] = l_md.mean()
            l_ma, ma_i = self.macro_arc_loss(
                x4,
                loud_mask=lm_eff,
                lufs_w=pf_all["lufs"],
                phi_8d=phi_8d,
                ctrl_deltas=ctrl_deltas,
                room_wet=room_wet,
                premaster=premaster,
                require_control_field=True,
            )
            l_ma_w = float(self.weights.w_macro_arc) * l_ma
            tot = tot + l_ma_w
            info.update(ma_i)
            loss_terms["diff_macro_arc"] = l_ma_w
            l_clip, clip_i = self.clip_dist_loss(x4, bass_bus=bass_bus, loud_mask=lm_eff)
            l_clip_w = float(self.weights.w_clip_dist) * l_clip.mean()
            tot = tot + l_clip_w
            info.update(clip_i)
            loss_terms["diff_clip_dist"] = l_clip_w
            if self.int6_guard is not None:
                l_i6, i6_i = self.int6_guard(x4, loud_mask=lm_eff)
                l_i6_w = float(self.w_int6) * l_i6
                tot = tot + l_i6_w
                info["loss_int6_guard"] = l_i6_w
                info.update({f"int6_{k}": v for k, v in i6_i.items()})
                loss_terms["diff_int6_guard"] = l_i6_w
            else:
                info["loss_int6_guard"] = torch.zeros((), dtype=x4.dtype, device=x4.device)
            if drum_leaves:
                l_kit, kit_i = self.drum_kit_prior(drum_leaves, room_wet=room_wet, loud_mask=lm_eff)
                l_kit_w = float(self.weights.w_drum_kit) * l_kit.mean()
                tot = tot + l_kit_w
                info.update(kit_i)
                loss_terms["diff_drum_kit_prior"] = l_kit_w
            else:
                info["loss_drum_kit_balance"] = torch.zeros((), dtype=x4.dtype, device=x4.device)
            # Aligned 13-d global feature vector matching PERCEPTUAL_FEATURE_NAMES (f_pq..f_tr4)
            phi_13_ref = (
                torch.stack(
                    [
                        torch.sigmoid((phi_raw["pq"] - 6.0) / 1.0),
                        phi_raw["era"] / 100.0,
                        phi_raw["v2_lcb"] / 100.0,
                        phi_raw["bt"] / 100.0,
                        torch.exp(-(((phi_raw["lufs"] - phi_raw["tgt_lufs"]) / 2.5) ** 2)),
                        torch.exp(-(((phi_raw["plr"] - 11.0) / 3.0) ** 2)),
                        torch.sigmoid((phi_raw["punch"] - 2.4) / 1.2),
                        torch.sigmoid((phi_raw["sub"] - 0.75) / 0.15),
                        torch.sigmoid((phi_raw["ms"] + 6.0) / 3.0),
                        torch.sigmoid((2.2 - phi_raw["kp5"]) / 1.0),
                        torch.sigmoid((1.5 - phi_raw["dgtr"]) / 0.8),
                        1.0
                        / (
                            1.0 + 400.0 * phi_raw["nr95"] + 2.0 * (F.relu(phi_raw["tp"] + 1.0) ** 2)
                        ),
                        torch.sigmoid((4.0 - x22[:, 20]) / 2.0),
                    ],
                    dim=-1,
                )
                if phi_raw
                else None
            )
            stem_map = {
                "bass": bass_bus,
                "drums": drums_bus,
                "guitars": gtr_bus,
                "vocals": vocals_bus,
                "other": other_bus,
            }
            w_u = (
                self._user_pref_vec
                if user_pref_vec is None
                else user_pref_vec.to(x4.device, x4.dtype).reshape(-1)
            )
            l_pc, pc_i = eval_judge_pref_and_critique(
                x4=x4,
                stem_tensors=stem_map,
                critiques=self._critiques,
                w_user=w_u,
                w_user_pref=self.weights.w_user_pref,
                phi_13=phi_13_ref,
                x22=x22,
                fx_emb=fx_emb,
                sr=self.sr,
                loud_mask=lm_eff,
                premaster_tensor=premaster,
                room_wet_tensor=room_wet,
                critique_weight=self.weights.w_critique,
            )
            tot = tot + l_pc.mean()
            info.update(pc_i)
            if "loss_user_pref" in pc_i:
                loss_terms["user_pref_bt"] = pc_i["loss_user_pref"].mean()
            if "loss_critique" in pc_i:
                loss_terms["critique_all"] = pc_i["loss_critique"]
            info["_loss_terms"] = loss_terms
            if phi_13_ref is not None:
                info["phi"] = phi_13_ref
            info["tot"] = tot
            return tot, info
        act = (
            torch.ones((1, S), dtype=x4.dtype, device=x4.device)
            if active_mask is None
            else active_mask.to(x4.dtype).view(1, S)
        )
        act_d = act.sum(dim=1).clamp(min=1.0)
        pq, ce, s_bt7, f_fx_afx, s_cos_m = (
            (pq_s * act).sum(1) / act_d,
            (ce_s * act).sum(1) / act_d,
            (s_bt7_s * act).sum(1) / act_d,
            (f_bt_s * act).sum(1) / act_d,
            (s_cos_s * act).sum(1) / act_d,
        )
        bt_lcb, ood_ex, fc, w = (
            (bt_lcb_s * act).sum(1) / act_d,
            (ood_s * act).sum(1) / act_d,
            self.floors,
            self.weights,
        )
        pf = self.extract_physical(x4)
        lufs, tp, plr, sub_c, ms_r = (
            pf["lufs"],
            pf["tp_dbtp"],
            pf["plr_db"],
            pf["sub_corr"],
            pf["ms_ratio_db"],
        )
        l_tp = fc.w_tp * (F.relu(tp - (fc.tp_max_dbtp - fc.tp_parity_buffer_db)) ** 2).mean(dim=1)
        l_lufs = fc.w_lufs * (
            (F.relu(torch.abs(lufs - fc.lufs_target) - fc.lufs_corridor) ** 2) * act
        ).sum(1) / act_d + fc.w_lufs_peak * (
            F.relu((lufs * act - 99.0 * (1.0 - act)).amax(1) - fc.lufs_peak_cap) ** 2
        )
        l_plr, l_sub = (
            fc.w_plr * ((F.relu(fc.plr_min_db - plr) ** 2) * act).sum(1) / act_d,
            fc.w_sub * ((F.relu(fc.sub_mono_min - sub_c) ** 2) * act).sum(1) / act_d,
        )
        if orig_ms_ref is not None:
            ref_ms = orig_ms_ref.to(x4.device, x4.dtype)
            ref_ms = ref_ms.unsqueeze(0) if ref_ms.ndim == 1 else ref_ms
            dms_m = act * (ref_ms > -18.0).to(x4.dtype)
            l_dms = (
                fc.w_dms
                * ((F.relu(-(ms_r - ref_ms) - abs(fc.dms_min_db)) ** 2) * dms_m).sum(1)
                / dms_m.sum(1).clamp(min=1.0)
            )
        else:
            l_dms = z_b
        nr95 = diff_sub_ceiling_surrogate(x4)
        l_nr95 = fc.w_nr95 * ((F.relu(nr95 - fc.nr95_max) ** 2) * act).sum(1) / act_d
        km_fb = act * steady_kick_window_mask(
            kick_peaks, S, N, sr=self.sr, device=x4.device, dtype=x4.dtype
        ).view(1, S)
        if kick_peaks and float(km_fb.sum().item()) > 0.5:
            _k5, kp25 = diff_kick_pump_dual_db(x4, kick_peaks, sr=self.sr)
            kphp = diff_kick_pump_hp160_db(x4, kick_peaks, sr=self.sr)
            lim25 = (
                fc.kp3_25_abs_max
                if orig_kp3_25 is None
                else torch.minimum(
                    torch.full_like(kp25, fc.kp3_25_abs_max),
                    orig_kp3_25.to(x4.device, x4.dtype).view(1, -1) + fc.kp3_25_delta_max,
                )
            )
            limhp = (
                fc.kp3_hp160_abs_max
                if orig_kp3_hp160 is None
                else torch.minimum(
                    torch.full_like(kphp, fc.kp3_hp160_abs_max),
                    orig_kp3_hp160.to(x4.device, x4.dtype).view(1, -1) + fc.kp3_hp160_delta_max,
                )
            )
            l_kp3 = (
                fc.w_kp3
                * (((F.relu(kp25 - lim25) ** 2) + (F.relu(kphp - limhp) ** 2)) * km_fb).sum(1)
                / km_fb.sum(1).clamp(min=1.0)
            )
        else:
            kp25 = kphp = z_bs
            l_kp3 = z_b
        gtr_shift = anchor_shifts.get("guitars", anchor_shifts.get("guitar", 0.0))
        gtr_free = bool(
            raw_mt or neut_stems or ("guitars" in anchor_relaxed) or abs(gtr_shift) > 1e-4
        )
        if dgtr_db is None and gtr_bus is not None and orig_gtr_rel is not None:
            gb4, pm4 = (
                (gtr_bus.unsqueeze(0) if gtr_bus.ndim == 3 else gtr_bus),
                (
                    (premaster.unsqueeze(0) if premaster.ndim == 3 else premaster)
                    if premaster is not None
                    else x4
                ),
            )
            dgtr_db = (
                self.lufs_norm.measure_lufs(gb4.reshape(-1, C, N)).reshape(-1, S).expand(B, S)
                - self.lufs_norm.measure_lufs(pm4.reshape(-1, C, N)).reshape(-1, S).expand(B, S)
            ) - (orig_gtr_rel.to(x4.device, x4.dtype).view(1, S) + gtr_shift)
        elif dgtr_db is None and gtr_bus is not None and orig_gtr_pwr is not None:
            gb4, og = (
                (gtr_bus.unsqueeze(1) if gtr_bus.ndim == 3 else gtr_bus),
                orig_gtr_pwr.to(x4.device, x4.dtype),
            )
            dgtr_db = (
                10.0
                * torch.log10(
                    (gb4**2).mean(dim=(-2, -1)).clamp(min=1e-12)
                    / (og.unsqueeze(0) if og.ndim == 1 else og).clamp(min=1e-12)
                )
                - gtr_shift
            )
        if dgtr_db is not None:
            dg = dgtr_db.unsqueeze(1) if dgtr_db.ndim == 1 else dgtr_db
            is_raw_gtr = bool(raw_mt or neut_stems)
            dg_lim, dg_w = (
                (max(4.50, 2.20 + abs(gtr_shift)), 2.0)
                if is_raw_gtr
                else (
                    (max(1.65, fc.dgtr_max_db + abs(gtr_shift)), max(8.0, 0.5 * fc.w_dgtr))
                    if gtr_free
                    else (fc.dgtr_max_db, fc.w_dgtr)
                )
            )
            l_dgtr, dg_mean = (
                dg_w * ((F.relu(torch.abs(dg) - dg_lim) ** 2) * act).sum(1) / act_d,
                (dg.abs() * act).sum(1) / act_d,
            )
        else:
            l_dgtr = dg_mean = z_b
        l_floors = w.floor_scale * (l_tp + l_lufs + l_plr + l_sub + l_dms + l_nr95 + l_kp3 + l_dgtr)
        lufs_m, plr_m, sub_m, ms_m = (
            (lufs * act).sum(1) / act_d,
            (plr * act).sum(1) / act_d,
            (sub_c * act).sum(1) / act_d,
            (ms_r * act).sum(1) / act_d,
        )
        kp25_m, nr95_m, tp_m = (
            (kp25 * act).sum(1) / act_d,
            (nr95 * act).sum(1) / act_d,
            tp.amax(dim=1),
        )
        phi = torch.stack(
            [
                torch.sigmoid((pq - 6.0) / 1.0),
                s_cos_m / 100.0,
                f_fx_afx / 100.0,
                s_bt7 / 100.0,
                torch.exp(-(((lufs_m - fc.lufs_target) / 2.5) ** 2)),
                torch.exp(-(((plr_m - 11.0) / 3.0) ** 2)),
                torch.sigmoid((x22[:, 19] - 6.0) / 3.0),
                torch.sigmoid((sub_m - 0.75) / 0.15),
                torch.sigmoid((ms_m + 6.0) / 3.0),
                torch.sigmoid((2.0 - kp25_m) / 1.0),
                torch.sigmoid((1.5 - dg_mean) / 0.8),
                1.0 / (1.0 + 400.0 * nr95_m + 2.0 * (F.relu(tp_m + 1.0) ** 2)),
                torch.sigmoid((4.0 - x22[:, 20]) / 2.0),
            ],
            dim=-1,
        )
        stem_map = {
            "bass": bass_bus,
            "drums": drums_bus,
            "guitars": gtr_bus,
            "vocals": vocals_bus,
            "other": other_bus,
        }
        w_u = (
            self._user_pref_vec
            if user_pref_vec is None
            else user_pref_vec.to(x4.device, x4.dtype).reshape(-1)
        )
        l_pc, pc_i = eval_judge_pref_and_critique(
            x4=x4,
            stem_tensors=stem_map,
            critiques=self._critiques,
            w_user=w_u,
            w_user_pref=w.w_user_pref,
            phi_13=phi,
            x22=x22,
            fx_emb=fx_emb,
            sr=self.sr,
            loud_mask=act,
            premaster_tensor=premaster,
            room_wet_tensor=room_wet,
            critique_weight=w.w_critique,
        )
        l_ma, ma_i = self.macro_arc_loss(
            x4,
            loud_mask=loud_mask if loud_mask is not None else active_mask,
            lufs_w=lufs,
            phi_8d=phi_8d,
            ctrl_deltas=ctrl_deltas,
            room_wet=room_wet,
            premaster=premaster,
            require_control_field=True,
        )
        l_clip, clip_i = self.clip_dist_loss(x4, bass_bus=bass_bus, loud_mask=act)
        if self.int6_guard is not None:
            l_i6, i6_i = self.int6_guard(x4, loud_mask=act)
            l_i6_w = float(self.w_int6) * l_i6
            i6_info: dict[str, Any] = {
                "loss_int6_guard": l_i6_w,
                **{f"int6_{k}": v for k, v in i6_i.items()},
                "_loss_terms": {"diff_int6_guard": l_i6_w},
            }
        else:
            l_i6_w = torch.zeros((), dtype=x4.dtype, device=x4.device)
            i6_info = {"loss_int6_guard": l_i6_w}
        if drum_leaves:
            l_kit, kit_i = self.drum_kit_prior(drum_leaves, room_wet=room_wet, loud_mask=act)
        else:
            l_kit, kit_i = (
                z_b,
                {"loss_drum_kit_balance": torch.zeros((), dtype=x4.dtype, device=x4.device)},
            )
        l_perc = (
            -w.w_pq * pq
            - w.w_ce * ce
            - w.w_bt * f_fx_afx
            - w.w_scos * s_cos_m
            + w.w_dac * l_dac
            + w.w_ood * (F.relu(ood_ex - w.ood_margin) ** 2)
        )
        return l_perc + l_floors + l_pc + float(w.w_macro_arc) * l_ma + float(
            w.w_clip_dist
        ) * l_clip + float(w.w_drum_kit) * l_kit + l_i6_w, {
            "loss_perc": l_perc,
            "loss_floors": l_floors,
            **pc_i,
            **ma_i,
            **clip_i,
            **i6_info,
            **kit_i,
            "phi": phi,
            "pq": pq,
            "ce": ce,
            "s_bt7": s_bt7,
            "f_fx_afx": f_fx_afx,
            "s_cos": s_cos_m,
            "bt_v7_lcb": bt_lcb,
            "ood_excess": ood_ex,
            "dac_mahal": dac_m,
            "lufs": lufs_m,
            "tp_dbtp": tp_m,
            "plr_db": plr_m,
            "sub_corr": sub_m,
            "ms_ratio_db": ms_m,
            "nr95_rate": nr95_m,
            "kp3_25ms": kp25_m,
            "kp3_hp160": (kphp * act).sum(1) / act_d,
            "dgtr_db": dg_mean,
            "l_tp": l_tp,
            "l_lufs": l_lufs,
            "l_plr": l_plr,
            "l_sub": l_sub,
            "l_dms": l_dms,
            "l_nr95": l_nr95,
            "l_kp3": l_kp3,
            "l_dgtr": l_dgtr,
        }

    def release_memory(self, *, unload: bool = True) -> None:
        if unload:
            self.ab = self.bt = self.dac = None
        release_mps()


DiffPerceptualJudge = DiffJudge
DiffJudgeV2 = DiffJudge
