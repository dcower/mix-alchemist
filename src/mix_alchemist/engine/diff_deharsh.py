"""Differentiable Spectral-Prominence Dynamic De-Harsher (`alchemist/spectral_deharsh`).

Thin `dsp_graph` `CompiledDspModule` wrapper preserving 100% public API
(`DiffSpectralDeharsh`, `DEHARSH_JSFX_PATH`, `DEHARSH_SLIDER_BOUNDS`, `DEHARSH_DEFAULTS`,
`DEHARSH_PRESETS`, `params_to_jsfx_sliders`, `compute_erb32_mae_db`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from dsp_graph import compile_torch_module
from dsp_graph.plugins import build_plugin, load_all_plugins

from mix_alchemist.engine.dsp_plugin_spec import DSP_PLUGIN_SPECS

DEHARSH_JSFX_PATH = "alchemist/spectral_deharsh"
DEHARSH_FFT_SIZE = 2048
DEHARSH_HOP_SIZE = 512

load_all_plugins()

DEHARSH_SLIDER_BOUNDS: dict[str, tuple[float, float]] = {
    name: (lo, hi) for name, lo, hi, _ in DSP_PLUGIN_SPECS[DEHARSH_JSFX_PATH].to_rails()
}

DEHARSH_DEFAULTS: dict[str, float] = {
    p.key: float(p.default) for p in build_plugin("spectral_deharsh").params
}

DEHARSH_PRESETS: dict[str, dict[str, float]] = {
    "guitar_whistle": {
        "lo_hz": 1800.0,
        "hi_hz": 11500.0,
        "thresh_db": 3.0,
        "max_cut_db": 12.0,
        "strength": 1.4,
        "knee_db": 2.0,
        "attack_ms": 12.0,
        "release_ms": 85.0,
    },
    "cymbal_tamer": {
        "lo_hz": 2400.0,
        "hi_hz": 14000.0,
        "thresh_db": 2.8,
        "max_cut_db": 9.0,
        "strength": 1.1,
        "knee_db": 2.2,
        "attack_ms": 18.0,
        "release_ms": 110.0,
    },
    "gentle_air_safe": {
        "lo_hz": 1500.0,
        "hi_hz": 10000.0,
        "thresh_db": 3.5,
        "max_cut_db": 6.0,
        "strength": 0.9,
        "knee_db": 2.5,
        "attack_ms": 20.0,
        "release_ms": 120.0,
    },
    "transparent": {
        "lo_hz": 1500.0,
        "hi_hz": 12000.0,
        "thresh_db": 4.0,
        "max_cut_db": 6.0,
        "strength": 0.0,
        "knee_db": 2.0,
        "attack_ms": 15.0,
        "release_ms": 90.0,
    },
}


def params_to_jsfx_sliders(params: Mapping[str, float]) -> list[float]:
    """Convert parameter dict into the 8-element slider list for `alchemist/spectral_deharsh`."""
    p = {**DEHARSH_DEFAULTS, **{k: float(v) for k, v in params.items()}}
    return DSP_PLUGIN_SPECS[DEHARSH_JSFX_PATH].pack_sliders(
        lo_hz=round(p["lo_hz"], 1),
        hi_hz=round(p["hi_hz"], 1),
        thresh_db=round(p["thresh_db"], 3),
        max_cut_db=round(p["max_cut_db"], 3),
        strength=round(p["strength"], 4),
        knee_db=round(p["knee_db"], 3),
        attack_ms=round(p["attack_ms"], 2),
        release_ms=round(p["release_ms"], 1),
    )


class DiffSpectralDeharsh(nn.Module):
    """Exact 1:1 `CompiledDspModule` wrapper for `alchemist/spectral_deharsh` JSFX.

    Accepts stereo `(2, N)` or `(B, 2, N)` tensors; usable functionally with
    explicit slider kwargs or as a learnable module inside `DiffMixGraph`.
    """

    def __init__(
        self,
        sr: int = 44100,
        *,
        learnable: bool = False,
        init_preset: str | Mapping[str, float] | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.n_fft = DEHARSH_FFT_SIZE
        self.hop = DEHARSH_HOP_SIZE
        self.half_fft = self.n_fft // 2
        self.learnable = bool(learnable)
        dev = torch.device(device)

        p = dict(DEHARSH_DEFAULTS)
        if isinstance(init_preset, str):
            p.update(DEHARSH_PRESETS[init_preset])
        elif init_preset is not None:
            p.update({k: float(v) for k, v in init_preset.items()})
        self._init_values = p

        load_all_plugins()
        graph = build_plugin("spectral_deharsh")
        if self.learnable:
            self._compiled = compile_torch_module(graph, sr=self.sr, device=dev, u_eps=0.0002)
            self._compiled.set_param_values(p)
        else:
            self._compiled = compile_torch_module(
                graph,
                sr=self.sr,
                device=dev,
                fixed_params=p,
                u_eps=0.0002,
            )
            self._compiled.raw_u.requires_grad_(False)

    def unpack_params(self) -> dict[str, torch.Tensor]:
        """Decode bounded slider parameters (trainable when `learnable=True`)."""
        dev = self._compiled.lo.device
        if not self.learnable:
            return {
                k: torch.tensor(v, dtype=torch.float32, device=dev)
                for k, v in self._init_values.items()
            }
        return self._compiled.decode()

    def forward(
        self,
        x: torch.Tensor,
        *,
        lo_hz: torch.Tensor | float | None = None,
        hi_hz: torch.Tensor | float | None = None,
        thresh_db: torch.Tensor | float | None = None,
        max_cut_db: torch.Tensor | float | None = None,
        strength: torch.Tensor | float | None = None,
        knee_db: torch.Tensor | float | None = None,
        attack_ms: torch.Tensor | float | None = None,
        release_ms: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """Process stereo audio `(2, N)` or `(B, 2, N)` -> same shape."""
        squeeze = x.ndim == 2
        x3 = x.unsqueeze(0) if squeeze else x
        if x3.ndim != 3 or x3.shape[1] != 2:
            raise ValueError(f"Expected stereo tensor (2, N) or (B, 2, N), got {tuple(x.shape)}")
        dev, dt = x3.device, x3.dtype
        ov: dict[str, torch.Tensor] = {}
        raw_kw = {
            "lo_hz": lo_hz,
            "hi_hz": hi_hz,
            "thresh_db": thresh_db,
            "max_cut_db": max_cut_db,
            "strength": strength,
            "knee_db": knee_db,
            "attack_ms": attack_ms,
            "release_ms": release_ms,
        }
        for name, val in raw_kw.items():
            if val is None:
                continue
            lo, hi = DEHARSH_SLIDER_BOUNDS[name]
            t = (
                val.to(device=dev, dtype=dt)
                if isinstance(val, torch.Tensor)
                else torch.tensor(float(val), device=dev, dtype=dt)
            )
            ov[name] = t.clamp(lo, hi)
        y = self._compiled(x3, param_overrides=ov or None)
        return y.squeeze(0) if squeeze else y

    def export_params(self) -> dict[str, Any]:
        """Export current bounded sliders as plain Python floats + JSFX slider list."""
        with torch.no_grad():
            p = {k: float(v.item()) for k, v in self.unpack_params().items()}
        return {"params": p, "sliders": params_to_jsfx_sliders(p)}

    def to_recipe_ops(
        self,
        track: int,
        *,
        custom_name: str = "Alchemist Spectral De-Harsh",
        min_strength: float = 0.02,
    ) -> list[dict[str, Any]]:
        """Compile active de-harsher into a `patcher.py` `insert_jsfx` op (pruned if bypassed)."""
        exp = self.export_params()
        if exp["params"]["strength"] < min_strength or exp["params"]["max_cut_db"] < 0.05:
            return []
        return [
            {
                "op": "insert_jsfx",
                "track": int(track),
                "js_path": DEHARSH_JSFX_PATH,
                "sliders": exp["sliders"],
                "custom_name": custom_name,
            }
        ]


def compute_erb32_mae_db(a: np.ndarray, b: np.ndarray, sr: int = 44100) -> float:
    """Compute 32-band ERB spectral MAE (dB) between stereo arrays `(N, 2)`."""
    n_fft, hop = 4096, 1024
    win = np.hanning(n_fft).astype(np.float64)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    e_lo = 21.4 * math.log10(1.0 + 0.00437 * 20.0)
    e_hi = 21.4 * math.log10(1.0 + 0.00437 * min(20000.0, 0.48 * sr))
    edges = (np.power(10.0, np.linspace(e_lo, e_hi, 33) / 21.4) - 1.0) / 0.00437
    masks = []
    for i in range(32):
        sel = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if not np.any(sel):
            sel[int(np.argmin(np.abs(freqs - 0.5 * (edges[i] + edges[i + 1]))))] = True
        masks.append(sel)

    def _erb_db(x: np.ndarray) -> np.ndarray:
        acc = np.zeros(len(freqs), dtype=np.float64)
        cnt = 0
        for s in range(0, max(1, len(x) - n_fft + 1), hop):
            seg = x[s : s + n_fft].astype(np.float64)
            if len(seg) < n_fft:
                seg = np.pad(seg, ((0, n_fft - len(seg)), (0, 0)))
            acc += np.mean(np.abs(np.fft.rfft(seg * win[:, None], axis=0)) ** 2, axis=1)
            cnt += 1
        psd = acc / max(cnt, 1)
        return np.array(
            [10.0 * math.log10(float(np.sum(psd[m])) + 1e-18) for m in masks], dtype=np.float64
        )

    return float(np.mean(np.abs(_erb_db(a) - _erb_db(b))))
