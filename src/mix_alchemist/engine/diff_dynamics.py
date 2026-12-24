"""Phase 1 & 2 Differentiable Studio Dynamics, Multiband Density & Vocal Channel Primitives.

Thin `dsp_graph` `CompiledDspModule` wrappers preserving 100% public API:
  - `DiffBusGlueClip` <-> `alchemist/vca_glue_clip` (8 bounded params) / `alchemist/rear_parallel_bus`
  - `DiffVocalChannel` <-> `alchemist/vocal_serial_deess` (9 bounded params)
  - `DiffMultibandDyn` <-> `alchemist/mb4_lr4_dyn` (13 bounded params)
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from dsp_graph import compile_torch_module
from dsp_graph.plugins import build_plugin, load_all_plugins

from mix_alchemist.engine.bounded_param import BoundedParamModule as _BoundedDynamicsModule
from mix_alchemist.engine.diff_ar_ops import (
    cytomic_ap2_freqz,
    cytomic_hp2_freqz,
    cytomic_lp2_freqz,
    frame_ar_env,
    next_fft_size,
)
from mix_alchemist.engine.dsp_plugin_spec import DSP_PLUGIN_SPECS

load_all_plugins()

SR_DEFAULT: int = 44100
VCA_GLUE_CLIP_JSFX: str = "alchemist/vca_glue_clip"
REAR_PARALLEL_BUS_JSFX: str = "alchemist/rear_parallel_bus"
VOCAL_SERIAL_DEESS_JSFX: str = "alchemist/vocal_serial_deess"
MB4_LR4_DYN_JSFX: str = "alchemist/mb4_lr4_dyn"


class DiffBusGlueClip(_BoundedDynamicsModule):
    """Differentiable SSL SC-HPF VCA glue + NY parallel crush + 2x-OS clip (or studio Rear Bus).

    Thin `CompiledDspModule` wrapper over `vca_glue_clip` / `rear_parallel_bus`.
    """

    _RAILS: tuple[tuple[str, float, float, float], ...] = DSP_PLUGIN_SPECS[
        VCA_GLUE_CLIP_JSFX
    ].to_rails(
        (
            "sc_hpf_hz",
            "thresh_db",
            "ratio",
            "att_ms",
            "rel_ms",
            ("par_mix", "par_mix_pct"),
            "sat_pct",
            "clip_ceil_db",
        ),
        overrides={"thresh_db": (-28.0, -6.0, -18.0), "par_mix": (0.0, 0.55, 0.0)},
    )
    _REAR_BUS_RAILS: tuple[tuple[str, float, float, float], ...] = (
        *DSP_PLUGIN_SPECS[REAR_PARALLEL_BUS_JSFX].to_rails(
            ("sc_hpf_hz", "thresh_db", "ratio", "att_ms", "rel_ms"),
            overrides={
                "sc_hpf_hz": (60.0, 180.0, 95.0),
                "thresh_db": (-36.0, -6.0, -22.0),
                "ratio": (1.5, 10.0, 2.5),
                "att_ms": (2.0, 30.0, 6.0),
                "rel_ms": (30.0, 180.0, 70.0),
            },
        ),
        ("par_mix", 0.0, 0.55, 0.0),
        *DSP_PLUGIN_SPECS[REAR_PARALLEL_BUS_JSFX].to_rails(
            ("sat_pct",),
            overrides={"sat_pct": (0.0, 40.0, 0.0)},
        ),
    )

    def __init__(
        self,
        sr: int = SR_DEFAULT,
        *,
        max_gr_db: float = 12.0,
        stereo_link_pct: float = 100.0,
        dual_mono: bool = False,
        rear_bus_mode: bool = False,
        use_oversampling: bool = True,
        max_os_factor: int | None = 2,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.max_gr_db = float(max(0.5, min(18.0, max_gr_db)))
        self.dual_mono = bool(dual_mono or rear_bus_mode or stereo_link_pct <= 0.01)
        self.rear_bus_mode = bool(rear_bus_mode)
        self.stereo_link_pct = (
            0.0 if self.dual_mono else float(max(0.0, min(100.0, stereo_link_pct)))
        )
        dev = torch.device(device)
        rails = self._REAR_BUS_RAILS if self.rear_bus_mode else self._RAILS
        eff_eps = 0.002 if self.rear_bus_mode else 0.01
        self._init_rails(rails, dev, u_eps=eff_eps)
        load_all_plugins()
        if self.rear_bus_mode:
            self._compiled = compile_torch_module(
                build_plugin("rear_parallel_bus"),
                sr=self.sr,
                device=dev,
                fixed_params={"dry_trim_db": 0.0},
                u_eps=eff_eps,
                use_oversampling=use_oversampling,
                max_os_factor=max_os_factor,
            )
        else:
            self._compiled = compile_torch_module(
                build_plugin("vca_glue_clip"),
                sr=self.sr,
                device=dev,
                fixed_params={"max_gr_db": self.max_gr_db, "stereo_link_pct": self.stereo_link_pct},
                u_eps=eff_eps,
                use_oversampling=use_oversampling,
                max_os_factor=max_os_factor,
            )
        self._compiled.raw_u.requires_grad_(False)
        self.spec = self._compiled.spec

    @property
    def use_oversampling(self) -> bool:
        return self._compiled.use_oversampling

    @use_oversampling.setter
    def use_oversampling(self, val: bool) -> None:
        self._compiled.use_oversampling = bool(val)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process `[S, 2, N]` (or `[B, S, 2, N]`) stereo bus through VCA + NY + 2x-OS clip (or studio Rear Bus)."""
        p = self.decode()
        if self.rear_bus_mode:
            wet_db = 20.0 * torch.log10(p["par_mix"].clamp(min=1e-3))
            ov: dict[str, torch.Tensor] = {
                "sc_hpf_hz": p["sc_hpf_hz"],
                "thresh_db": p["thresh_db"],
                "ratio": p["ratio"],
                "att_ms": p["att_ms"],
                "rel_ms": p["rel_ms"],
                "sat_pct": p["sat_pct"],
                "wet_db": wet_db,
            }
        else:
            ov = {
                "sc_hpf_hz": p["sc_hpf_hz"],
                "thresh_db": p["thresh_db"],
                "ratio": p["ratio"],
                "att_ms": p["att_ms"],
                "rel_ms": p["rel_ms"],
                "par_mix_pct": p["par_mix"] * 100.0,
                "sat_pct": p["sat_pct"],
                "clip_ceil_db": p["clip_ceil_db"],
            }
        return self._compiled(x, param_overrides=ov)

    def to_sliders(self) -> list[float]:
        with torch.no_grad():
            p = self.decode()
            if self.rear_bus_mode:
                par_v = float(p["par_mix"].item())
                wet_db = -60.0 if par_v <= 1e-3 else max(-60.0, min(0.0, 20.0 * math.log10(par_v)))
                return self.spec.pack_sliders(
                    sc_hpf_hz=round(float(p["sc_hpf_hz"].item()), 1),
                    thresh_db=round(float(p["thresh_db"].item()), 2),
                    ratio=round(max(1.5, float(p["ratio"].item())), 2),
                    att_ms=round(min(30.0, float(p["att_ms"].item())), 2),
                    rel_ms=round(float(p["rel_ms"].item()), 1),
                    sat_pct=round(float(p["sat_pct"].item()), 2),
                    wet_db=round(wet_db, 2),
                    dry_trim_db=0.0,
                )
            return self.spec.pack_sliders(
                sc_hpf_hz=round(float(p["sc_hpf_hz"].item()), 1),
                thresh_db=round(float(p["thresh_db"].item()), 2),
                ratio=round(float(p["ratio"].item()), 3),
                att_ms=round(float(p["att_ms"].item()), 2),
                rel_ms=round(float(p["rel_ms"].item()), 1),
                par_mix_pct=round(float(p["par_mix"].item()) * 100.0, 2),
                sat_pct=round(float(p["sat_pct"].item()), 2),
                clip_ceil_db=round(float(p["clip_ceil_db"].item()), 3),
                max_gr_db=round(self.max_gr_db, 2),
                stereo_link_pct=round(self.stereo_link_pct, 1),
            )

    def to_recipe_op(self, track: int, custom_name: str = "AMX:vca_glue_clip") -> dict[str, Any]:
        return {
            "op": "insert_jsfx",
            "track": int(track),
            "js_path": REAR_PARALLEL_BUS_JSFX if self.rear_bus_mode else VCA_GLUE_CLIP_JSFX,
            "sliders": self.to_sliders(),
            "custom_name": custom_name,
        }


class DiffVocalChannel(_BoundedDynamicsModule):
    """Thin `CompiledDspModule` wrapper for `alchemist/vocal_serial_deess`."""

    _RAILS: tuple[tuple[str, float, float, float], ...] = DSP_PLUGIN_SPECS[
        VOCAL_SERIAL_DEESS_JSFX
    ].to_rails(
        (
            "fet_thr_db",
            "fet_ratio",
            "fet_rel_ms",
            "opto_thr_db",
            "opto_cap_db",
            "makeup_db",
            "deess_fc_hz",
            "deess_thr_db",
            "deess_max_cut_db",
        ),
        overrides={
            "fet_thr_db": (-30.0, -8.0, -20.0),
            "fet_ratio": (1.0, 8.0, 1.0),
            "opto_thr_db": (-28.0, -10.0, -20.0),
            "deess_thr_db": (-30.0, -10.0, -24.0),
        },
    )

    def __init__(
        self,
        sr: int = SR_DEFAULT,
        *,
        is_vocal: bool = True,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.is_vocal = bool(is_vocal)
        dev = torch.device(device)
        ov: dict[str, tuple[float, float, float]] = {
            "fet_thr_db": (-30.0, -8.0, -20.0),
            "fet_ratio": (1.0, 8.0, 1.0),
            "opto_thr_db": (-28.0, -10.0, -20.0),
            "deess_thr_db": (-30.0, -10.0, -24.0),
        }
        if not self.is_vocal:
            ov["deess_max_cut_db"] = (0.0, 3.0, 0.0)
        load_all_plugins()
        self._compiled = compile_torch_module(
            build_plugin("vocal_serial_deess"),
            sr=self.sr,
            device=dev,
            rail_overrides=ov,
            u_eps=0.001,
        )
        self.spec = build_plugin("vocal_serial_deess").to_plugin_spec(
            js_path=VOCAL_SERIAL_DEESS_JSFX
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
        return self._compiled.to_sliders()

    def to_recipe_op(self, track: int, custom_name: str = "AMX:vocal_channel") -> dict[str, Any]:
        return {
            "op": "insert_jsfx",
            "track": int(track),
            "js_path": VOCAL_SERIAL_DEESS_JSFX,
            "sliders": self.to_sliders(),
            "custom_name": custom_name,
        }


def adl_v3_adaptive_ms_limit(
    y_shv: torch.Tensor,
    y2_shv: torch.Tensor | None,
    lo130: torch.Tensor,
    *,
    lim_c: torch.Tensor,
    bb_a: torch.Tensor,
    ms_link_pct: torch.Tensor,
    trans_rel_ms: torch.Tensor,
    sust_rel_ms: torch.Tensor,
    lim_cos_kern: torch.Tensor,
    sr: int,
) -> torch.Tensor:
    """Program-adaptive `beta_trans` release + ceiling-safe M/S lookahead Adaptive Stage 2B."""
    BS, _C, N = y_shv.shape
    a150 = math.exp(-1.0 / (sr * 0.150))
    if y2_shv is not None and y2_shv.shape[-1] == 2 * N:
        y2_v = y2_shv.reshape(BS, 2, N, 2)
        tpl = torch.maximum(y2_v[:, 0].abs().amax(dim=-1), y_shv[:, 0].abs())
        tpr = torch.maximum(y2_v[:, 1].abs().amax(dim=-1), y_shv[:, 1].abs())
        tpm = torch.maximum(tpl, tpr)
        tp_m = torch.maximum(
            (0.5 * (y2_v[:, 0] + y2_v[:, 1])).abs().amax(dim=-1),
            (0.5 * (y_shv[:, 0] + y_shv[:, 1])).abs(),
        )
        tp_s = torch.maximum(
            (0.5 * (y2_v[:, 0] - y2_v[:, 1])).abs().amax(dim=-1),
            (0.5 * (y_shv[:, 0] - y_shv[:, 1])).abs(),
        )
    else:
        tpl, tpr = y_shv[:, 0].abs(), y_shv[:, 1].abs()
        tpm = torch.maximum(tpl, tpr)
        tp_m = (0.5 * (y_shv[:, 0] + y_shv[:, 1])).abs()
        tp_s = (0.5 * (y_shv[:, 0] - y_shv[:, 1])).abs()

    pk4 = frame_ar_env(tpm, 0.0, math.exp(-1.0 / (sr * 0.004)), hop=32, init_val=0.0, pool="max")
    r150 = frame_ar_env(
        0.5 * (y_shv[:, 0] ** 2 + y_shv[:, 1] ** 2), a150, a150, hop=32, init_val=0.0, pool="avg"
    )
    u_crest = (pk4 / (torch.sqrt(r150.clamp(min=1e-12)) + 1e-6) - 2.2387) * 0.7637
    sub_pk_inst = torch.maximum(lo130[:, 0].abs(), lo130[:, 1].abs())
    gamma_inst = torch.where(
        tpm > 0.001, torch.clamp(sub_pk_inst / (tpm + 1e-6), max=1.0), torch.zeros_like(tpm)
    )
    sub_r_sm = frame_ar_env(
        gamma_inst,
        math.exp(-1.0 / (sr * 0.002)),
        math.exp(-1.0 / (sr * 0.020)),
        hop=32,
        init_val=0.0,
        pool="max",
    )
    u_raw = torch.clamp(torch.maximum(u_crest, (sub_r_sm - 0.38) * 4.0), 0.0, 1.0)
    beta_trans = u_raw * u_raw * (3.0 - 2.0 * u_raw)
    r_tr = 1.0 - torch.exp(-1.0 / (sr * trans_rel_ms * 0.001))
    r_su = 1.0 - torch.exp(-1.0 / (sr * sust_rel_ms.unsqueeze(-1) * 0.001))
    a_rel_dyn = 1.0 - (r_su + beta_trans * (r_tr - r_su))
    w_slow = 0.20 * (1.0 - beta_trans)
    w_fast = 1.0 - w_slow

    ms_lk = ms_link_pct * 0.01
    det_m = torch.where(tp_m >= tp_s, tpm, ms_lk * tpm + (1.0 - ms_lk) * tp_m)
    det_s = torch.where(tp_s >= tp_m, tpm, ms_lk * tpm + (1.0 - ms_lk) * tp_s)
    det = torch.stack([det_m, det_s], dim=1)
    la_len, sm_len = 24, 12
    wpk = F.max_pool1d(F.pad(det, (la_len, 0)), kernel_size=la_len + 1, stride=1)
    tgr = torch.where(wpk > lim_c, lim_c / wpk.clamp(min=1e-6), torch.ones_like(wpk))
    a_lim_att = math.exp(-1.0 / (sr * 0.00025))
    gr_f = frame_ar_env(
        tgr,
        a_lim_att,
        a_rel_dyn.unsqueeze(1).expand(BS, 2, N),
        hop=16,
        init_val=1.0,
        direction=-1,
        pool="min",
    )
    gr_s = frame_ar_env(
        tgr,
        a_lim_att,
        math.exp(-1.0 / (sr * 0.160)),
        hop=16,
        init_val=1.0,
        direction=-1,
        pool="min",
    )
    rgr = torch.minimum(tgr, w_fast.unsqueeze(1) * gr_f + w_slow.unsqueeze(1) * gr_s)
    acc = F.conv1d(
        F.pad(rgr.reshape(BS * 2, 1, N), (sm_len - 1, 0), value=1.0), lim_cos_kern
    ).reshape(BS, 2, N)
    eff_gr = acc + bb_a * (torch.minimum(acc, rgr) - acc)
    gr_al = F.pad(eff_gr[..., la_len:], (0, la_len), mode="replicate")
    ym_lim = 0.5 * (y_shv[:, 0] + y_shv[:, 1]) * gr_al[:, 0]
    ys_lim = 0.5 * (y_shv[:, 0] - y_shv[:, 1]) * gr_al[:, 1]
    return torch.stack([ym_lim + ys_lim, ym_lim - ys_lim], dim=1)


class DiffMultibandDyn(_BoundedDynamicsModule):
    """Thin `CompiledDspModule` wrapper for `alchemist/mb4_lr4_dyn`."""

    XOVER_HZ: tuple[float, float, float] = (120.0, 600.0, 3200.0)
    BAND_BALLISTICS_S: tuple[tuple[float, float], ...] = (
        (0.025, 0.040),
        (0.020, 0.055),
        (0.012, 0.045),
        (0.008, 0.035),
    )
    _RAILS: tuple[tuple[str, float, float, float], ...] = DSP_PLUGIN_SPECS[
        MB4_LR4_DYN_JSFX
    ].to_rails(
        (
            "down_thr_0",
            "down_thr_1",
            "down_thr_2",
            "down_thr_3",
            "down_ratio_0",
            "down_ratio_1",
            "down_ratio_2",
            "down_ratio_3",
            "up_amt_0",
            "up_amt_1",
            "up_amt_2",
            "up_amt_3",
            ("wet_mix", "wet_mix_pct"),
        ),
        overrides={
            "down_thr_0": (-28.0, -6.0, -18.0),
            "down_thr_1": (-28.0, -6.0, -18.0),
            "down_thr_2": (-28.0, -6.0, -20.0),
            "down_thr_3": (-28.0, -6.0, -24.0),
            "down_ratio_0": (1.0, 4.0, 1.3),
            "down_ratio_1": (1.0, 4.0, 1.3),
            "down_ratio_2": (1.0, 4.0, 1.3),
            "down_ratio_3": (1.0, 4.0, 1.3),
            "wet_mix": (0.0, 1.0, 0.0),
        },
    )

    def __init__(self, sr: int = SR_DEFAULT, *, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.sr = int(sr)
        dev = torch.device(device)
        self._init_rails(self._RAILS, dev, u_eps=0.0002)
        load_all_plugins()
        self._compiled = compile_torch_module(
            build_plugin("mb4_lr4_dyn"),
            sr=self.sr,
            device=dev,
            u_eps=0.0002,
        )
        self._compiled.raw_u.requires_grad_(False)
        self.spec = self._compiled.spec
        self._xover_cache: dict[tuple[int, str], torch.Tensor] = {}

    def xover_responses(self, n_fft: int, device: torch.device) -> torch.Tensor:
        """Return exact phase-coherent 4-band Cytomic LR4+AP2 responses `[4, n_fft // 2 + 1]`."""
        key = (int(n_fft), str(device))
        cached = self._xover_cache.get(key)
        if cached is not None:
            return cached
        f1, f2, f3 = self.XOVER_HZ
        lp1 = cytomic_lp2_freqz(f1, self.sr, n_fft, device) ** 2
        hp1 = cytomic_hp2_freqz(f1, self.sr, n_fft, device) ** 2
        ap2 = cytomic_ap2_freqz(f2, self.sr, n_fft, device)
        lp2 = cytomic_lp2_freqz(f2, self.sr, n_fft, device) ** 2
        hp2 = cytomic_hp2_freqz(f2, self.sr, n_fft, device) ** 2
        ap3 = cytomic_ap2_freqz(f3, self.sr, n_fft, device)
        lp3 = cytomic_lp2_freqz(f3, self.sr, n_fft, device) ** 2
        hp3 = cytomic_hp2_freqz(f3, self.sr, n_fft, device) ** 2
        h4 = torch.stack(
            [lp1 * ap2 * ap3, hp1 * lp2 * ap3, hp1 * hp2 * lp3, hp1 * hp2 * hp3], dim=0
        )
        self._xover_cache[key] = h4
        return h4

    def split_bands(self, x3: torch.Tensor) -> torch.Tensor:
        """Split `[BS, 2, N]` stereo audio into 4 phase-coherent LR4+AP2 bands `[BS, 4, 2, N]`."""
        n_samps = x3.shape[-1]
        n_fft = next_fft_size(n_samps, 4096)
        h4 = self.xover_responses(n_fft, x3.device)
        x_spec = torch.fft.rfft(x3, n=n_fft, dim=-1)
        return torch.fft.irfft(x_spec.unsqueeze(1) * h4.unsqueeze(0).unsqueeze(2), n=n_fft, dim=-1)[
            ..., :n_samps
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.decode()
        ov: dict[str, torch.Tensor] = {k: p[k] for k in self.keys if k != "wet_mix"}
        ov["wet_mix_pct"] = p["wet_mix"] * 100.0
        return self._compiled(x, param_overrides=ov)

    def to_sliders(self) -> list[float]:
        with torch.no_grad():
            p = self.decode()
            return self.spec.pack_sliders(
                down_thr_0=round(float(p["down_thr_0"].item()), 2),
                down_thr_1=round(float(p["down_thr_1"].item()), 2),
                down_thr_2=round(float(p["down_thr_2"].item()), 2),
                down_thr_3=round(float(p["down_thr_3"].item()), 2),
                down_ratio_0=round(float(p["down_ratio_0"].item()), 3),
                down_ratio_1=round(float(p["down_ratio_1"].item()), 3),
                down_ratio_2=round(float(p["down_ratio_2"].item()), 3),
                down_ratio_3=round(float(p["down_ratio_3"].item()), 3),
                up_amt_0=round(float(p["up_amt_0"].item()), 4),
                up_amt_1=round(float(p["up_amt_1"].item()), 4),
                up_amt_2=round(float(p["up_amt_2"].item()), 4),
                up_amt_3=round(float(p["up_amt_3"].item()), 4),
                wet_mix_pct=round(float(p["wet_mix"].item()) * 100.0, 2),
            )

    def to_recipe_op(
        self, track: int = 0, custom_name: str = "Alchemist:mb4_lr4_dyn@master"
    ) -> dict[str, Any]:
        return {
            "op": "insert_jsfx",
            "track": int(track),
            "js_path": MB4_LR4_DYN_JSFX,
            "sliders": self.to_sliders(),
            "custom_name": custom_name,
        }
