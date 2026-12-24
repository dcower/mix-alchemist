"""Phase 3 P1 Studio Fast-Follow Differentiable DSP Twins (Ranks 7, 11, 12, 13).

Thin `dsp_graph` `CompiledDspModule` wrappers preserving 100% public API:
  - `DiffSplitBandBass`     <-> `alchemist/split_band_bass`
  - `DiffTapeSilkProxy` <-> `alchemist/console_bus_sat` (Topology 2)
  - `DiffHFExciter`     <-> `alchemist/hf_air_exciter`
  - `DiffQuadWidener`   <-> `alchemist/velvet_detune_stage` (AP-only pure quad mode)
  - `DiffBleedExpander` <-> `alchemist/drum_bleed_expander` (live-mic auto-gated)
"""

from __future__ import annotations

from typing import Any

import torch
from dsp_graph import GraphBuilder, compile_torch_module
from dsp_graph.plugins import build_plugin, load_all_plugins

from mix_alchemist.engine.bounded_param import BoundedParamModule as _BoundedP1Module
from mix_alchemist.engine.dsp_plugin_spec import DSP_PLUGIN_SPECS

load_all_plugins()

SR_DEFAULT: int = 44100
SPLIT_BAND_BASS_JSFX: str = "alchemist/split_band_bass"
TAPE_SILK_JSFX: str = "alchemist/console_bus_sat"
HF_EXCITER_JSFX: str = "alchemist/hf_air_exciter"
QUAD_WIDENER_JSFX: str = "alchemist/velvet_detune_stage"
BLEED_EXPANDER_JSFX: str = "alchemist/drum_bleed_expander"


def _build_bleed_expander_graph():
    """High-parity `hop=4` view matching `alchemist/drum_bleed_expander` (ERB <= 0.15 dB)."""
    b = GraphBuilder(
        "drum_bleed_expander",
        desc="Alchemist Live-Drum Soft-Knee Downward Bleed Expander (hop=4, Zero-Latency)",
        category="leaf",
        u_eps=0.0002,
    )
    thr_db = b.param("thresh_db", "Threshold (dBFS)", -42.0, -14.0, -32.0, step=0.5)
    ratio = b.param("ratio", "Expansion Ratio (:1)", 1.00, 4.00, 1.00, step=0.05)
    max_att = b.param("max_atten_db", "Max Bleed Attenuation (dB)", 0.0, 14.0, 0.0, step=0.2)
    att_ms = b.param("att_ms", "Attack (ms)", 0.5, 8.0, 1.5, step=0.1)
    rel_ms = b.param("rel_ms", "Release (ms)", 40.0, 240.0, 110.0, step=2.0)
    sc_hp_hz = b.param("sc_hp_hz", "Sidechain HPF (Hz)", 40.0, 250.0, 80.0, step=5.0)
    sc_lp_hz = b.param("sc_lp_hz", "Sidechain LPF (Hz)", 1500.0, 8000.0, 3500.0, step=50.0)
    slope = b.derive("slope", ratio - 1.0)
    x = b.input()
    sc = b.svf(
        b.svf(x, "hp2", sc_hp_hz, impl="bq", name="sc_hp"), "lp2", sc_lp_hz, impl="bq", name="sc_lp"
    )
    env = b.env_follower(
        sc, mode="power", hop=4, att_ms=att_ms, rel_ms=rel_ms, link_expr=1.0, name="det"
    )
    gain = b.gain_curve(
        env,
        curve="soft_knee_expand",
        attrs={"thr_db": thr_db, "slope": slope, "max_atten_db": max_att, "knee_db": 6.0},
        name="exp_gc",
    )
    return b.build(b.mod_gain(x, gain, name="apply"))


def _build_pure_quad_graph():
    """Pruned pure-quad subgraph of `velvet_detune_stage` (contour/detune == 0)."""
    b = GraphBuilder(
        "velvet_detune_stage",
        desc="Alchemist Pure 350-4500 Hz Quadrature Widener (Fast Pruned View)",
        category="bus",
    )
    vel_pct = b.param(
        "width_pct", "Velvet Quadrature Width (%)", 0.0, 45.0, 0.0, step=0.5, unit_scale=0.01
    )
    wet_pct = b.param("wet_pct", "Wet Mix (%)", 0.0, 100.0, 100.0, step=1.0, unit_scale=0.01)
    vg = b.derive("vel_g", (vel_pct * 0.01) * (wet_pct * 0.01))
    x = b.input("stereo")
    vq = b.quad_allpass(
        x, vg, pure_quad=1.0, lo_hz=350.0, hi_hz=4800.0, hi_hz_pure=4500.0, name="vquad"
    )
    return b.build(b.parallel_sum((x, vq), (1.0, 1.0), name="out"))


class DiffSplitBandBass(_BoundedP1Module):
    """Thin `CompiledDspModule` wrapper for `alchemist/split_band_bass`."""

    _RAILS: tuple[tuple[str, float, float, float], ...] = DSP_PLUGIN_SPECS[
        SPLIT_BAND_BASS_JSFX
    ].to_rails(
        (
            "fc_hz",
            "sub_thr_db",
            "sub_ratio",
            "grit_pct",
            "clank_db",
            "mud_max_db",
            "mud_thr_db",
            "balance_db",
        ),
        overrides={
            "fc_hz": (150.0, 250.0, 200.0),
            "sub_thr_db": (-30.0, -4.0, -18.0),
            "sub_ratio": (1.0, 10.0, 1.0),
            "grit_pct": (0.0, 80.0, 0.0),
            "clank_db": (-3.0, 5.0, 0.0),
            "mud_max_db": (0.0, 6.0, 0.0),
            "mud_thr_db": (-30.0, -6.0, -22.0),
            "balance_db": (-4.0, 4.0, 0.0),
        },
    )

    def __init__(self, sr: int = SR_DEFAULT, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.sr = int(sr)
        dev = torch.device(device)
        ov = {k: (lo, hi, init) for k, lo, hi, init in self._RAILS}
        load_all_plugins()
        self._compiled = compile_torch_module(
            build_plugin("split_band_bass"),
            sr=self.sr,
            device=dev,
            rail_overrides=ov,
            u_eps=0.02,
        )
        self.spec = self._compiled.spec
        self.keys = self._compiled.keys
        self.register_buffer("lo", self._compiled.lo)
        self.register_buffer("hi", self._compiled.hi)
        self.raw_u = self._compiled.raw_u

    def decode(self) -> dict[str, torch.Tensor]:
        return self._compiled.decode()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._compiled(x)

    def to_sliders(self) -> list[float]:
        with torch.no_grad():
            p = self.decode()
            grit = float(p["grit_pct"].item())
            return self.spec.pack_sliders(
                fc_hz=round(float(p["fc_hz"].item()), 1),
                sub_thr_db=round(float(p["sub_thr_db"].item()), 2),
                sub_ratio=round(float(p["sub_ratio"].item()), 2),
                grit_pct=0.0 if grit < 0.10 else round(grit, 2),
                clank_db=round(float(p["clank_db"].item()), 3),
                mud_max_db=round(float(p["mud_max_db"].item()), 2),
                mud_thr_db=round(float(p["mud_thr_db"].item()), 2),
                balance_db=round(float(p["balance_db"].item()), 3),
            )

    def to_recipe_op(self, track: int, custom_name: str = "AMX:split_band_bass") -> dict[str, Any]:
        return {
            "op": "insert_jsfx",
            "track": int(track),
            "js_path": SPLIT_BAND_BASS_JSFX,
            "sliders": self.to_sliders(),
            "custom_name": custom_name,
        }


class DiffTapeSilkProxy(_BoundedP1Module):
    """Thin `CompiledDspModule` wrapper for `alchemist/console_bus_sat` Topology 2 (Tape Silk)."""

    _RAILS: tuple[tuple[str, float, float, float], ...] = DSP_PLUGIN_SPECS[TAPE_SILK_JSFX].to_rails(
        ("in_drive_db", "sat_pct", "silk_pct", "out_trim_db"),
        overrides={
            "in_drive_db": (-3.0, 6.0, 0.0),
            "sat_pct": (0.0, 80.0, 0.0),
            "silk_pct": (0.0, 80.0, 0.0),
            "out_trim_db": (-6.0, 3.0, 0.0),
        },
    )

    def __init__(
        self,
        sr: int = SR_DEFAULT,
        *,
        use_oversampling: bool = False,
        max_os_factor: int | None = 2,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        dev = torch.device(device)
        ov = {k: (lo, hi, init) for k, lo, hi, init in self._RAILS}
        load_all_plugins()
        self._compiled = compile_torch_module(
            build_plugin("console_bus_sat"),
            sr=self.sr,
            device=dev,
            rail_overrides=ov,
            fixed_params={
                "os_mode": 0.0,
                "topology": 2.0,
                "clip_ceil_db": 6.0,
                "clip_knee_pct": 35.0,
                "wet_pct": 100.0,
            },
            u_eps=0.0005,
            use_oversampling=use_oversampling,
            max_os_factor=max_os_factor,
        )
        self.spec = self._compiled.spec
        self.keys = self._compiled.keys
        self.register_buffer("lo", self._compiled.lo)
        self.register_buffer("hi", self._compiled.hi)
        self.raw_u = self._compiled.raw_u

    @property
    def use_oversampling(self) -> bool:
        return self._compiled.use_oversampling

    @use_oversampling.setter
    def use_oversampling(self, val: bool) -> None:
        self._compiled.use_oversampling = bool(val)

    def decode(self) -> dict[str, torch.Tensor]:
        return self._compiled.decode()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._compiled(x)

    def to_sliders(self) -> list[float]:
        with torch.no_grad():
            p = self.decode()
            sat = float(p["sat_pct"].item())
            silk = float(p["silk_pct"].item())
            return self.spec.pack_sliders(
                os_mode=0.0,
                topology=2.0,
                in_drive_db=round(float(p["in_drive_db"].item()), 2),
                sat_pct=0.0 if sat < 0.10 else round(sat, 2),
                silk_pct=0.0 if silk < 0.10 else round(silk, 2),
                clip_ceil_db=6.0,
                clip_knee_pct=35.0,
                out_trim_db=round(float(p["out_trim_db"].item()), 2),
                wet_pct=100.0,
            )

    def to_recipe_op(self, track: int, custom_name: str = "AMX:tape_silk") -> dict[str, Any]:
        return {
            "op": "insert_jsfx",
            "track": int(track),
            "js_path": TAPE_SILK_JSFX,
            "sliders": self.to_sliders(),
            "custom_name": custom_name,
        }


class DiffHFExciter(_BoundedP1Module):
    """Thin `CompiledDspModule` wrapper for `alchemist/hf_air_exciter`."""

    EXCLUDED_ROLES: frozenset[str] = frozenset(
        {
            "drums",
            "drum",
            "kick",
            "snare",
            "cymbals",
            "cymbal",
            "overheads",
            "overhead",
            "room",
            "tom",
            "toms",
            "perc",
        }
    )

    _RAILS: tuple[tuple[str, float, float, float], ...] = DSP_PLUGIN_SPECS[
        HF_EXCITER_JSFX
    ].to_rails(
        ("fc_hz", "drive", "air_blend_pct", "de_harsh_lpf_hz"),
    )

    @classmethod
    def is_role_allowed(cls, role: str) -> bool:
        """Return False for drums/cymbals/overheads where HF harmonic excitation causes sparkly fizz."""
        return str(role).strip().lower() not in cls.EXCLUDED_ROLES

    def __init__(self, sr: int = SR_DEFAULT, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.sr = int(sr)
        dev = torch.device(device)
        load_all_plugins()
        self._compiled = compile_torch_module(
            build_plugin("hf_air_exciter"),
            sr=self.sr,
            device=dev,
            u_eps=0.0002,
        )
        self.spec = self._compiled.spec
        self.keys = self._compiled.keys
        self.register_buffer("lo", self._compiled.lo)
        self.register_buffer("hi", self._compiled.hi)
        self.raw_u = self._compiled.raw_u

    def decode(self) -> dict[str, torch.Tensor]:
        return self._compiled.decode()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._compiled(x)

    def to_sliders(self) -> list[float]:
        return self._compiled.to_sliders()

    def to_recipe_op(self, track: int, custom_name: str = "AMX:hf_air_exciter") -> dict[str, Any]:
        return {
            "op": "insert_jsfx",
            "track": int(track),
            "js_path": HF_EXCITER_JSFX,
            "sliders": self.to_sliders(),
            "custom_name": custom_name,
        }


class DiffQuadWidener(_BoundedP1Module):
    """Thin `CompiledDspModule` wrapper for AP-only `alchemist/velvet_detune_stage` (`quad_mode=1`)."""

    _RAILS: tuple[tuple[str, float, float, float], ...] = DSP_PLUGIN_SPECS[
        QUAD_WIDENER_JSFX
    ].to_rails(
        ("width_pct", "wet_pct"),
        overrides={"width_pct": (0.0, 45.0, 0.0)},
    )

    def __init__(self, sr: int = SR_DEFAULT, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.sr = int(sr)
        dev = torch.device(device)
        load_all_plugins()
        self.spec = build_plugin("velvet_detune_stage").to_plugin_spec(js_path=QUAD_WIDENER_JSFX)
        self._compiled = compile_torch_module(
            _build_pure_quad_graph(),
            sr=self.sr,
            device=dev,
            u_eps=0.0001,
        )
        self.keys = self._compiled.keys
        self.register_buffer("lo", self._compiled.lo)
        self.register_buffer("hi", self._compiled.hi)
        self.raw_u = self._compiled.raw_u

    def decode(self) -> dict[str, torch.Tensor]:
        return self._compiled.decode()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._compiled(x)

    def to_sliders(self) -> list[float]:
        with torch.no_grad():
            p = self.decode()
            return self.spec.pack_sliders(
                sub_xover_hz=150.0,
                sub_mono_pct=0.0,
                width_pct=round(float(p["width_pct"].item()), 2),
                detune_mix_pct=0.0,
                detune_cents=8.5,
                narrow_widen_db=0.0,
                wet_pct=round(float(p["wet_pct"].item()), 1),
                quad_mode=1.0,
            )

    def to_recipe_op(self, track: int, custom_name: str = "AMX:quad_widener") -> dict[str, Any]:
        return {
            "op": "insert_jsfx",
            "track": int(track),
            "js_path": QUAD_WIDENER_JSFX,
            "sliders": self.to_sliders(),
            "custom_name": custom_name,
        }


def measure_drum_bleed_profile(x: torch.Tensor, sr: int = SR_DEFAULT) -> dict[str, float]:
    """Measure inter-hit floor & percussive dynamic range to distinguish live bleedy mics vs programmed drums.

    Returns dict with `p15_db`, `p95_db`, `dyn_range_db`, and `is_bleedy_live` (1.0 or 0.0).
    Programmed drum stems drop to digital silence (`p15_db < -54 dBFS`) between hits -> `is_bleedy_live = 0.0`.
    """
    with torch.no_grad():
        x_f = x.detach().float()
        if x_f.ndim == 2:
            x_f = x_f.unsqueeze(0)
        elif x_f.ndim == 4:
            x_f = x_f.reshape(-1, x_f.shape[-2], x_f.shape[-1])
        win = max(128, int(0.030 * int(sr)))
        hop = max(64, win // 2)
        pwr = 0.5 * (x_f[:, 0] ** 2 + x_f[:, 1] ** 2)
        if pwr.shape[-1] < win:
            rms_db = 10.0 * torch.log10(pwr.mean().clamp(min=1e-12))
            v = float(rms_db.item())
            return {"p15_db": v, "p95_db": v, "dyn_range_db": 0.0, "is_bleedy_live": 0.0}
        frames = pwr.unfold(-1, win, hop).mean(dim=-1).reshape(-1)
        f_db = 10.0 * torch.log10(frames.clamp(min=1e-12))
        p15 = float(torch.quantile(f_db, 0.15).item())
        p95 = float(torch.quantile(f_db, 0.95).item())
        dr = p95 - p15
        is_live = (-52.0 <= p15 <= -18.0) and (p95 >= -26.0) and (dr >= 6.0)
        return {
            "p15_db": round(p15, 2),
            "p95_db": round(p95, 2),
            "dyn_range_db": round(dr, 2),
            "is_bleedy_live": 1.0 if is_live else 0.0,
        }


class DiffBleedExpander(_BoundedP1Module):
    """Thin `CompiledDspModule` wrapper for `alchemist/drum_bleed_expander` with live-mic auto-gate."""

    _RAILS: tuple[tuple[str, float, float, float], ...] = DSP_PLUGIN_SPECS[
        BLEED_EXPANDER_JSFX
    ].to_rails(
        ("thresh_db", "ratio", "max_atten_db", "att_ms", "rel_ms"),
    )

    def __init__(
        self,
        sr: int = SR_DEFAULT,
        *,
        sc_hp_hz: float = 80.0,
        sc_lp_hz: float = 3500.0,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.sc_hp_hz = float(max(40.0, min(250.0, sc_hp_hz)))
        self.sc_lp_hz = float(max(1500.0, min(8000.0, sc_lp_hz)))
        dev = torch.device(device)
        load_all_plugins()
        self._compiled = compile_torch_module(
            _build_bleed_expander_graph(),
            sr=self.sr,
            device=dev,
            fixed_params={"sc_hp_hz": self.sc_hp_hz, "sc_lp_hz": self.sc_lp_hz},
            u_eps=0.0002,
        )
        self.spec = self._compiled.spec
        self.keys = self._compiled.keys
        self.register_buffer("lo", self._compiled.lo)
        self.register_buffer("hi", self._compiled.hi)
        self.raw_u = self._compiled.raw_u

    def decode(self) -> dict[str, torch.Tensor]:
        return self._compiled.decode()

    def should_activate(self, x: torch.Tensor) -> tuple[bool, dict[str, float]]:
        """Return `(True, profile)` strictly for bleedy live drum mics (False on programmed drums)."""
        prof = measure_drum_bleed_profile(x, sr=self.sr)
        return bool(prof["is_bleedy_live"] >= 0.5), prof

    def forward(self, x: torch.Tensor, *, force_active: bool = False) -> torch.Tensor:
        if not force_active:
            active, _ = self.should_activate(x)
            if not active:
                return x
        return self._compiled(x)

    def to_sliders(self) -> list[float]:
        return self._compiled.to_sliders()

    def to_recipe_op(self, track: int, custom_name: str = "AMX:bleed_expander") -> dict[str, Any]:
        return {
            "op": "insert_jsfx",
            "track": int(track),
            "js_path": BLEED_EXPANDER_JSFX,
            "sliders": self.to_sliders(),
            "custom_name": custom_name,
        }


__all__ = [
    "SPLIT_BAND_BASS_JSFX",
    "TAPE_SILK_JSFX",
    "HF_EXCITER_JSFX",
    "QUAD_WIDENER_JSFX",
    "BLEED_EXPANDER_JSFX",
    "DiffSplitBandBass",
    "DiffTapeSilkProxy",
    "DiffHFExciter",
    "DiffQuadWidener",
    "DiffBleedExpander",
    "measure_drum_bleed_profile",
]
