"""Composite `CleanMasterRackV2` orchestrator over the 6 master `CompiledDspModule`s.

Split from `diff_bus_stage.py` so the studio bus primitives and the master rack
remain concise, focused, and independently testable.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from dsp_graph import compile_torch_module
from dsp_graph.plugins import build_plugin, load_all_plugins

from mix_alchemist.engine import diff_master_chain as dmc
from mix_alchemist.engine.diff_recipe_compiler import clean_master_params_to_ops
from mix_alchemist.engine.dsp_plugin_spec import DSP_PLUGIN_SPECS

load_all_plugins()

SR_DEFAULT = 44100
CLEAN_MASTER_JSFX: tuple[str, ...] = (
    "alchemist/elliptical_ms_eq",
    "alchemist/spectral_tilt_microeq_v2",
    "alchemist/auditory_unmask_eq",
    "alchemist/ms_tube_side_sculpt",
    "alchemist/sub_contour",
    "alchemist/adaptive_dual_limiter",
)


def safe_stft_call(fn: Any, x: torch.Tensor, min_n: int, *args: Any, **kwargs: Any) -> torch.Tensor:
    """Right-pad short buffers (`N <= min_n // 2`) so reflect-padded STFT modules never error."""
    n_samps = int(x.shape[-1])
    return (
        fn(x, *args, **kwargs)
        if n_samps > min_n // 2
        else fn(F.pad(x, (0, min_n - n_samps)), *args, **kwargs)[..., :n_samps]
    )


class CleanMasterRackV2(nn.Module):
    """Composite orchestrator over the 6 master `CompiledDspModule`s (zero duplicated DSP math)."""

    _ELLIP_KEYS: tuple[str, ...] = (
        "mono_below_hz",
        "ellip_mono_pct",
        "side_lmid_240_db",
        "mid_clar_550_db",
        "mid_pres_2k8_db",
        "side_air_4k_db",
        "side_width_db",
    )
    _MICROEQ_KEYS: tuple[str, ...] = (*dmc._SVF10_NAMES, "mid_tilt_db", "side_air_tilt_db")
    _UNMASK_KEYS: tuple[str, ...] = (
        "unmask_tame_pct",
        "unmask_recover_pct",
        "unmask_bright_tilt_db",
        "unmask_max_move_db",
    )
    _TUBE_KEYS: tuple[str, ...] = (
        "mid_triode_pct",
        "side_pentode_pct",
        "side_deess_thresh_db",
        "side_deess_cut_db",
        "cohesion_corr",
        "max_side_tuck_db",
    )
    _SUBC_KEYS: tuple[str, ...] = ("sub_contrast_pct", "sub_gain_db", "sub_high_hz")
    _IRC_KEYS: tuple[str, ...] = (
        "input_drive_db",
        "opto_gr_cap_db",
        "sub_shave_db",
        "trans_rel_ms",
        "sust_rel_ms",
        "tp_ceiling_db",
        "bb_clip_amt",
        "ms_link_pct",
    )

    _SPEC: tuple[tuple[str, float, float, float], ...] = (
        *DSP_PLUGIN_SPECS[CLEAN_MASTER_JSFX[0]].to_rails(
            _ELLIP_KEYS,
            overrides={
                "mono_below_hz": (85.0, 145.0, 122.0),
                "ellip_mono_pct": (15.0, 92.0, 62.0),
                "side_lmid_240_db": (-0.8, 2.0, 0.3),
                "mid_clar_550_db": (-2.0, 1.2, -0.2),
                "mid_pres_2k8_db": (-1.5, 1.8, 0.0),
                "side_air_4k_db": (-0.8, 2.0, 0.40),
                "side_width_db": (-0.4, 0.85, 0.10),
            },
        ),
        *DSP_PLUGIN_SPECS[CLEAN_MASTER_JSFX[1]].to_rails(
            _MICROEQ_KEYS,
            overrides={
                "b01_35_db": (-2.2, 2.2, 0.4),
                "b02_70_db": (-1.5, 3.2, 1.2),
                "b03_140_db": (-2.5, 2.4, 0.1),
                "b04_280_db": (-3.0, 1.5, -1.0),
                "b05_560_db": (-3.0, 1.5, -1.2),
                "b06_1k1_db": (-3.0, 1.5, -1.0),
                "b07_2k2_db": (-2.8, 1.6, -0.5),
                "b08_4k2_db": (-2.2, 2.6, 0.6),
                "b09_7k8_db": (-2.2, 2.6, 0.9),
                "b10_13k5_db": (-2.0, 2.2, 0.8),
                "mid_tilt_db": (-1.5, 1.5, -0.1),
                "side_air_tilt_db": (-1.0, 2.0, 0.50),
            },
        ),
        *DSP_PLUGIN_SPECS[CLEAN_MASTER_JSFX[2]].to_rails(
            _UNMASK_KEYS,
            overrides={
                "unmask_tame_pct": (8.0, 54.0, 30.0),
                "unmask_recover_pct": (18.0, 48.0, 30.0),
                "unmask_bright_tilt_db": (-0.8, 1.1, 0.25),
                "unmask_max_move_db": (1.2, 3.5, 2.5),
            },
        ),
        *DSP_PLUGIN_SPECS[CLEAN_MASTER_JSFX[3]].to_rails(
            _TUBE_KEYS,
            overrides={
                "mid_triode_pct": (0.0, 26.0, 14.0),
                "side_pentode_pct": (0.0, 10.0, 4.5),
                "side_deess_thresh_db": (-22.0, -13.0, -17.5),
                "side_deess_cut_db": (0.0, 3.0, 1.4),
                "cohesion_corr": (0.35, 0.72, 0.58),
                "max_side_tuck_db": (0.0, 3.6, 1.8),
            },
        ),
        *DSP_PLUGIN_SPECS[CLEAN_MASTER_JSFX[4]].to_rails(
            _SUBC_KEYS,
            overrides={
                "sub_contrast_pct": (0.0, 42.0, 18.0),
                "sub_gain_db": (-0.2, 1.5, 0.45),
                "sub_high_hz": (115.0, 200.0, 160.0),
            },
        ),
        *DSP_PLUGIN_SPECS[CLEAN_MASTER_JSFX[5]].to_rails(
            (
                "input_drive_db",
                "opto_gr_cap_db",
                "sub_shave_db",
                "trans_rel_ms",
                "sust_rel_ms",
                "tp_ceiling_db",
            ),
            overrides={
                "input_drive_db": (-6.0, 10.5, 1.0),
                "opto_gr_cap_db": (0.2, 1.3, 0.75),
                "sub_shave_db": (0.0, 0.50, 0.05),
                "trans_rel_ms": (6.5, 12.0, 8.5),
                "sust_rel_ms": (115.0, 175.0, 125.0),
                "tp_ceiling_db": (-1.30, -1.02, -1.08),
            },
        ),
        *DSP_PLUGIN_SPECS[CLEAN_MASTER_JSFX[5]].to_rails(
            ("bb_clip_amt", "ms_link_pct"),
            overrides={"bb_clip_amt": (0.0, 1.0, 0.0)},
        ),
    )

    def __init__(
        self,
        *,
        sr: int = SR_DEFAULT,
        safe_ceiling_dbtp: float = -1.02,
        min_drive_db: float | None = None,
        use_oversampling: bool = True,
        max_os_factor: int | None = 2,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.dev = torch.device(device)
        self.safe_ceiling_dbtp = float(safe_ceiling_dbtp)
        self.use_oversampling: bool = bool(use_oversampling)
        self.max_os_factor: int | None = None if max_os_factor is None else int(max_os_factor)
        self.keys = tuple(k for k, *_ in self._SPEC)
        lo = [float(a) for _, a, _, _ in self._SPEC]
        hi = [float(b) for _, _, b, _ in self._SPEC]
        df = [float(c) for _, _, _, c in self._SPEC]
        i_d, i_c = self.keys.index("input_drive_db"), self.keys.index("tp_ceiling_db")
        if min_drive_db is not None:
            lo[i_d] = float(min_drive_db)
            df[i_d] = max(lo[i_d] + 0.1, min(hi[i_d] - 0.1, df[i_d]))
        if self.safe_ceiling_dbtp < hi[i_c]:
            hi[i_c] = self.safe_ceiling_dbtp
            lo[i_c] = min(lo[i_c], hi[i_c] - 0.35)
            df[i_c] = max(lo[i_c] + 0.02, min(hi[i_c] - 0.02, hi[i_c] - 0.06))
        self.register_buffer("lo", torch.tensor(lo, dtype=torch.float32, device=self.dev))
        self.register_buffer("hi", torch.tensor(hi, dtype=torch.float32, device=self.dev))
        u0 = torch.clamp(
            (torch.tensor(df, dtype=torch.float32, device=self.dev) - self.lo)
            / (self.hi - self.lo).clamp(min=1e-6),
            0.002,
            0.998,
        )
        self.raw_u = nn.Parameter(torch.log(u0 / (1.0 - u0)))

        load_all_plugins()
        self.ellip = compile_torch_module(
            build_plugin("elliptical_ms_eq"),
            sr=self.sr,
            device=self.dev,
            fixed_params={"phase_guard_corr": 0.0, "mix_pct": 100.0, "width_mode": 0.0},
        )
        self.microeq = compile_torch_module(
            build_plugin("spectral_tilt_microeq_v2"),
            sr=self.sr,
            device=self.dev,
            fixed_params={
                "curve_scale_pct": 100.0,
                "quiet_guard_pct": 100.0,
                "out_trim_db": 0.0,
                "quiet_bypass_db": -27.0,
                "loud_active_db": -19.0,
            },
        )
        self.unmask = compile_torch_module(
            build_plugin("auditory_unmask_eq"),
            sr=self.sr,
            device=self.dev,
            fixed_params={
                "low_limit_hz": 95.0,
                "high_limit_hz": 14000.0,
                "quiet_guard_db": -24.0,
                "wet_pct": 100.0,
            },
        )
        self.ms_tube = compile_torch_module(
            build_plugin("ms_tube_side_sculpt"),
            sr=self.sr,
            device=self.dev,
            fixed_params={
                "mid_even_bias_pct": 22.0,
                "soft_clip_ceil_db": 6.0,
                "wet_pct": 100.0,
                "os_mode": 0.0,
            },
            use_oversampling=self.use_oversampling,
            max_os_factor=self.max_os_factor,
        )
        self.subc = compile_torch_module(
            build_plugin("sub_contour"),
            sr=self.sr,
            device=self.dev,
            fixed_params={
                "mode": 0.0,
                "sub_low_hz": 20.0,
                "channel_mode": 0.0,
                "side_contrast_pct": 0.0,
                "side_mode": 0.0,
                "monitor": 0.0,
                "mix_pct": 100.0,
            },
        )
        self.adl_lim = compile_torch_module(
            build_plugin("adaptive_dual_limiter"),
            sr=self.sr,
            device=self.dev,
            fixed_params={"chan_link_pct": 92.0, "wet_pct": 100.0},
            use_oversampling=self.use_oversampling,
            max_os_factor=self.max_os_factor,
        )
        self._stages = (
            self.ellip,
            self.microeq,
            self.unmask,
            self.ms_tube,
            self.subc,
            self.adl_lim,
        )
        for st in self._stages:
            st.raw_u.requires_grad_(False)

    @torch.no_grad()
    def apply_ref_rails(self, rails: Mapping[str, Any] | None) -> dict[str, float]:
        """Clamp saturation/shave/opto upper rails safely from reference ceiling-knee regime."""
        if not isinstance(rails, Mapping):
            return {}
        applied, cur = {}, self.decode()
        for nm in ("mid_triode_pct", "side_pentode_pct", "sub_shave_db", "opto_gr_cap_db"):
            if nm not in rails or rails[nm] is None or nm not in self.keys:
                continue
            idx = self.keys.index(nm)
            lo_v = float(self.lo[idx].item())
            new_hi = min(float(self.hi[idx].item()), max(lo_v, float(rails[nm])))
            self.hi[idx] = new_hi
            if new_hi <= lo_v + 1e-6:
                self.lo[idx] = new_hi
                self.raw_u.data[idx] = 0.0
            else:
                u = max(
                    0.02,
                    min(
                        0.98,
                        (min(new_hi, max(lo_v, float(cur[nm].item()))) - lo_v) / (new_hi - lo_v),
                    ),
                )
                self.raw_u.data[idx] = math.log(u / (1.0 - u))
            applied[nm] = round(new_hi, 4)
        return applied

    def decode(self) -> dict[str, torch.Tensor]:
        vals = self.lo + torch.sigmoid(self.raw_u) * (self.hi - self.lo)
        return {k: vals[i] for i, k in enumerate(self.keys)}

    def export_params(self, seed_idx: int = 0) -> dict[str, float]:
        del seed_idx
        with torch.no_grad():
            return {k: round(float(v.item()), 4) for k, v in self.decode().items()}

    def forward(
        self,
        x4: torch.Tensor,
        loud_mask: torch.Tensor | None = None,
        ctrl_mod: Mapping[str, torch.Tensor] | None = None,
        use_oversampling: bool | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del loud_mask
        b_sz, s_sz, c_sz, n_samps = x4.shape
        bs = b_sz * s_sz
        x = x4.reshape(bs, c_sz, n_samps)
        dev, dt = x.device, x.dtype
        p = self.decode()

        use_os = self.use_oversampling if use_oversampling is None else bool(use_oversampling)
        self.ms_tube.use_oversampling = use_os
        self.adl_lim.use_oversampling = use_os
        self.ms_tube.max_os_factor = self.max_os_factor
        self.adl_lim.max_os_factor = self.max_os_factor

        def _cm(key: str, base_t: torch.Tensor, lo_v: float, hi_v: float) -> torch.Tensor:
            if ctrl_mod and key in ctrl_mod:
                d = ctrl_mod[key].to(dev, dt).reshape(1, s_sz).expand(b_sz, s_sz).reshape(bs)
                return torch.clamp(base_t.expand(bs) + d, lo_v, hi_v)
            return base_t

        y = self.ellip(x, param_overrides={k: p[k] for k in self._ELLIP_KEYS})
        ov_eq: dict[str, torch.Tensor] = {k: p[k] for k in self._MICROEQ_KEYS}
        ov_eq["side_air_tilt_db"] = _cm("master_side_air_tilt_db", p["side_air_tilt_db"], -2.0, 2.5)
        y = self.microeq(y, param_overrides=ov_eq)

        ov_um: dict[str, torch.Tensor] = {k: p[k] for k in self._UNMASK_KEYS}
        ov_um["unmask_tame_pct"] = _cm("master_unmask_tame_pct", p["unmask_tame_pct"], 5.0, 75.0)
        y = safe_stft_call(self.unmask, y, 2048, param_overrides=ov_um)

        ov_tb: dict[str, torch.Tensor] = {k: p[k] for k in self._TUBE_KEYS}
        ov_tb["side_deess_cut_db"] = _cm(
            "master_side_deess_cut_db", p["side_deess_cut_db"], 0.0, 5.5
        )
        ov_tb["cohesion_corr"] = _cm("master_cohesion_corr", p["cohesion_corr"], 0.25, 0.85)
        ov_tb["max_side_tuck_db"] = _cm("master_max_side_tuck_db", p["max_side_tuck_db"], 0.0, 5.5)
        y = self.ms_tube(y, param_overrides=ov_tb)

        ov_sc: dict[str, torch.Tensor] = {k: p[k] for k in self._SUBC_KEYS}
        y = safe_stft_call(self.subc, y, 4096, param_overrides=ov_sc)

        ov_ir: dict[str, torch.Tensor] = {k: p[k] for k in self._IRC_KEYS}
        ov_ir["input_drive_db"] = _cm("master_auto_drive_db", p["input_drive_db"], -6.0, 12.0)
        ov_ir["sust_rel_ms"] = _cm("master_lim_sust_rel_ms", p["sust_rel_ms"], 95.0, 210.0)
        y = self.adl_lim(y, param_overrides=ov_ir)
        return y.reshape(b_sz, s_sz, c_sz, n_samps), p

    def to_recipe_ops(self, *, fast_screen: bool = False) -> list[dict[str, Any]]:
        return clean_master_params_to_ops(
            self.export_params(),
            safe_ceiling_dbtp=self.safe_ceiling_dbtp,
            fast_screen=fast_screen,
        )


CleanMasterRack = CleanMasterRackV2
