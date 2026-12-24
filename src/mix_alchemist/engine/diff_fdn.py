"""Differentiable 3D Spatial Depth Aux V2 (`DiffFDNDepth`, `DiffDuckedStereoDelay`, `DiffSpatialAuxV2`).

Thin `dsp_graph` `CompiledDspModule` wrappers preserving 100% public API:
  - `DiffFDNDepth` <-> `alchemist/fdn_depth` (8-line Householder FDN + Bandpass LPF + 6-tap wooden ERs)
  - `DiffDuckedStereoDelay` <-> `alchemist/ducked_stereo_delay` (Bandpass BPF + fractional delay + dry-keyed ducker)
  - `DiffSpatialAuxV2`: Per-role dual spatial aux combining Aux A (delay) + Aux B (ER/late FDN).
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

from mix_alchemist.engine.bounded_param import BoundedParamModule
from mix_alchemist.engine.dsp_plugin_spec import DSP_PLUGIN_SPECS

load_all_plugins()

FDN_JSFX_PATH = "alchemist/fdn_depth"
DUCKED_DELAY_JSFX_PATH = "alchemist/ducked_stereo_delay"
BASE_PRIMES: tuple[int, ...] = (601, 709, 829, 977, 1151, 1361, 1607, 1889)
ER_TAP_MS: tuple[float, ...] = (11.3, 15.7, 19.9, 24.1, 29.3, 35.1)

FDN_SLIDER_BOUNDS: dict[str, tuple[float, float]] = {
    name: (lo, hi) for name, lo, hi, _ in DSP_PLUGIN_SPECS[FDN_JSFX_PATH].to_rails()
}

# Lively-but-tight studio drum-room rails (Band-Limited HPF 280-480 Hz + natural RT60 0.55-0.90 s)
DRUM_FDN_HPF_MIN_HZ: float = 280.0
DRUM_FDN_HPF_MAX_HZ: float = 480.0
DRUM_FDN_RT60_MIN_S: float = 0.55
DRUM_FDN_RT60_MAX_S: float = 0.90
DRUM_ROOM_SEND_CAP: float = 0.24

FDN_PRESETS: dict[str, dict[str, float]] = {
    "tight_room": {
        "pre_delay_ms": 8.0,
        "decay_s": 0.48,
        "hf_damp_hz": 6800.0,
        "lf_hp_hz": 320.0,
        "stereo_width": 0.85,
        "wet_db": -6.0,
    },
    "snare_room": {
        "pre_delay_ms": 14.0,
        "decay_s": 0.65,
        "hf_damp_hz": 5200.0,
        "lf_hp_hz": 320.0,
        "stereo_width": 1.00,
        "wet_db": -5.0,
    },
    "drum_tight_room": {
        "pre_delay_ms": 12.0,
        "decay_s": 0.65,
        "hf_damp_hz": 5200.0,
        "lf_hp_hz": 340.0,
        "stereo_width": 0.92,
        "wet_db": -6.0,
        "fdn_lpf_hz": 5800.0,
        "er_db": -10.0,
    },
    "wide_guitar_room": {
        "pre_delay_ms": 26.3,
        "decay_s": 1.15,
        "hf_damp_hz": 4400.0,
        "lf_hp_hz": 280.0,
        "stereo_width": 1.35,
        "wet_db": -8.0,
    },
    "hall": {
        "pre_delay_ms": 42.0,
        "decay_s": 2.40,
        "hf_damp_hz": 6200.0,
        "lf_hp_hz": 180.0,
        "stereo_width": 1.20,
        "wet_db": -10.0,
    },
    "dark_plate": {
        "pre_delay_ms": 12.7,
        "decay_s": 1.65,
        "hf_damp_hz": 2200.0,
        "lf_hp_hz": 320.0,
        "stereo_width": 1.00,
        "wet_db": -2.0,
    },
}


def next_pow2(n: int) -> int:
    """Smallest power of two >= max(1, n)."""
    return 1 << (max(1, int(n)) - 1).bit_length()


def params_to_jsfx_sliders(params: Mapping[str, float]) -> list[float]:
    """Convert parameter dict into the 8-element slider list for `alchemist/fdn_depth`."""
    return DSP_PLUGIN_SPECS[FDN_JSFX_PATH].pack_sliders(
        pre_delay_ms=round(float(params.get("pre_delay_ms", 18.0)), 3),
        decay_s=round(float(params.get("decay_s", 0.65)), 4),
        hf_damp_hz=round(float(params.get("hf_damp_hz", 5500.0)), 1),
        lf_hp_hz=round(float(params.get("lf_hp_hz", 320.0)), 1),
        stereo_width=round(float(params.get("stereo_width", 1.0)), 4),
        wet_db=round(float(params.get("wet_db", 0.0)), 3),
        fdn_lpf_hz=round(float(params.get("fdn_lpf_hz", 20000.0)), 1),
        er_db=round(float(params.get("er_db", -60.0)), 3),
    )


class DiffFDNDepth(nn.Module):
    """Exact 1:1 `CompiledDspModule` wrapper for `alchemist/fdn_depth` JSFX."""

    def __init__(self, sr: int = 44100, device: str | torch.device = "cpu") -> None:
        super().__init__()
        self.sr = int(sr)
        dev = torch.device(device)
        load_all_plugins()
        self._compiled = compile_torch_module(
            build_plugin("fdn_depth"),
            sr=self.sr,
            device=dev,
            fixed_params={
                "pre_delay_ms": 18.0,
                "decay_s": 0.65,
                "hf_damp_hz": 5500.0,
                "lf_hp_hz": 320.0,
                "stereo_width": 1.0,
                "wet_db": 0.0,
                "fdn_lpf_hz": 20000.0,
                "er_db": -60.0,
            },
        )
        self._compiled.raw_u.requires_grad_(False)
        self.spec = self._compiled.spec

    def forward(
        self,
        x: torch.Tensor,
        pre_delay_ms: torch.Tensor | float = 18.0,
        decay_s: torch.Tensor | float = 0.65,
        hf_damp_hz: torch.Tensor | float = 5500.0,
        lf_hp_hz: torch.Tensor | float = 320.0,
        stereo_width: torch.Tensor | float = 1.0,
        wet_db: torch.Tensor | float = 0.0,
        fdn_lpf_hz: torch.Tensor | float = 20000.0,
        er_db: torch.Tensor | float = -60.0,
        n_fft: int | None = None,
    ) -> torch.Tensor:
        """Process stereo audio `(2, N)` or `(B, 2, N)` -> same shape."""
        del n_fft
        squeeze = x.ndim == 2
        x3 = x.unsqueeze(0) if squeeze else x
        ov: dict[str, torch.Tensor | float] = {
            "pre_delay_ms": pre_delay_ms,
            "decay_s": decay_s,
            "hf_damp_hz": hf_damp_hz,
            "lf_hp_hz": lf_hp_hz,
            "stereo_width": stereo_width,
            "wet_db": wet_db,
            "fdn_lpf_hz": fdn_lpf_hz,
            "er_db": er_db,
        }
        y = self._compiled(x3, param_overrides=ov)
        return y.squeeze(0) if squeeze else y


class DiffDuckedStereoDelay(BoundedParamModule):
    """Exact 1:1 `CompiledDspModule` wrapper for `alchemist/ducked_stereo_delay`."""

    _RAILS: tuple[tuple[str, float, float, float], ...] = DSP_PLUGIN_SPECS[
        DUCKED_DELAY_JSFX_PATH
    ].to_rails(
        (
            "delay_l_ms",
            "delay_r_ms",
            "feedback",
            "hpf_hz",
            "lpf_hz",
            "duck_depth_db",
            "duck_thresh_db",
            ("wet_mix", "wet_mix_pct"),
        ),
        overrides={"wet_mix": (0.0, 1.0, 0.0)},
    )

    def __init__(
        self,
        sr: int = 44100,
        *,
        out_mode: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.out_mode = int(max(0, min(2, out_mode)))
        dev = torch.device(device)
        self._init_rails(self._RAILS, dev, u_eps=0.02)
        load_all_plugins()
        self._compiled = compile_torch_module(
            build_plugin("ducked_stereo_delay"),
            sr=self.sr,
            device=dev,
            fixed_params={"out_mode": float(self.out_mode)},
            u_eps=0.02,
        )
        self._compiled.raw_u.requires_grad_(False)
        self._compiled.raw_u.requires_grad_(False)
        self.spec = self._compiled.spec

    def forward(
        self,
        x: torch.Tensor,
        *,
        key: torch.Tensor | None = None,
        n_fft: int | None = None,
    ) -> torch.Tensor:
        """Process `(2, N)` or `(S, 2, N)` stereo audio through Bandpass BPF -> Delay -> Dry Ducker."""
        del n_fft
        squeeze = x.ndim == 2
        x3 = x.unsqueeze(0) if squeeze else x
        k3 = (key.unsqueeze(0) if key.ndim == 2 else key) if key is not None else x3
        p = self.decode()
        ov: dict[str, torch.Tensor] = {
            "delay_l_ms": p["delay_l_ms"],
            "delay_r_ms": p["delay_r_ms"],
            "feedback": p["feedback"],
            "hpf_hz": p["hpf_hz"],
            "lpf_hz": p["lpf_hz"],
            "duck_depth_db": p["duck_depth_db"],
            "duck_thresh_db": p["duck_thresh_db"],
            "wet_mix_pct": p["wet_mix"] * 100.0,
        }
        y_out = self._compiled(x3, key=k3, param_overrides=ov)
        return y_out.squeeze(0) if squeeze else y_out

    def to_sliders(self) -> list[float]:
        with torch.no_grad():
            p = self.decode()
            return self.spec.pack_sliders(
                delay_l_ms=round(float(p["delay_l_ms"].item()), 2),
                delay_r_ms=round(float(p["delay_r_ms"].item()), 2),
                feedback=round(float(p["feedback"].item()), 3),
                hpf_hz=round(float(p["hpf_hz"].item()), 1),
                lpf_hz=round(float(p["lpf_hz"].item()), 1),
                duck_depth_db=round(float(p["duck_depth_db"].item()), 2),
                duck_thresh_db=round(float(p["duck_thresh_db"].item()), 2),
                wet_mix_pct=round(float(p["wet_mix"].item()) * 100.0, 2),
                out_mode=float(self.out_mode),
            )

    def to_recipe_op(self, track: int, custom_name: str = "AMX:ducked_delay") -> dict[str, Any]:
        return {
            "op": "insert_jsfx",
            "track": int(track),
            "js_path": DUCKED_DELAY_JSFX_PATH,
            "sliders": self.to_sliders(),
            "custom_name": custom_name,
        }


class DiffSpatialAuxV2(nn.Module):
    """Per-role dual 3D Spatial Aux V2: Aux A (Ducked Stereo Delay) + Aux B (Band-Limited ER+Late FDN)."""

    def __init__(self, sr: int = 44100, device: str | torch.device = "cpu") -> None:
        super().__init__()
        self.sr = int(sr)
        self.delay_aux = DiffDuckedStereoDelay(sr=self.sr, out_mode=2, device=device)
        self.room_aux = DiffFDNDepth(sr=self.sr, device=device)

    def forward(
        self,
        delay_send: torch.Tensor,
        room_send: torch.Tensor,
        *,
        delay_key: torch.Tensor | None = None,
        room_params: Mapping[str, torch.Tensor | float] | None = None,
        n_fft: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(delay_wet, room_wet)` stereo aux returns."""
        d_wet = self.delay_aux(delay_send, key=delay_key, n_fft=n_fft)
        rp = dict(room_params or {})
        r_wet = self.room_aux(room_send, n_fft=n_fft, **rp)
        return d_wet, r_wet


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
        n, acc, cnt = len(x), np.zeros(len(freqs), dtype=np.float64), 0
        for s in range(0, max(1, n - n_fft + 1), hop):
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
