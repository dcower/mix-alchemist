"""Alchemist 2.0 Differentiable Studio Bus Primitives & CleanMasterRackV2.

Single-source-of-truth `dsp_graph` `CompiledDspModule` wrappers for all 10 studio
bus processors plus the composite `CleanMasterRackV2` orchestrator over the 6 master
`CompiledDspModule`s (`elliptical_ms_eq` -> `spectral_tilt_microeq_v2` ->
`auditory_unmask_eq` -> `ms_tube_side_sculpt` -> `sub_contour` -> `adaptive_dual_limiter`).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dsp_graph import GraphBuilder, compile_torch_module
from dsp_graph.core.params import (
    p_cond_gt,
    p_db_to_lin,
    p_max,
    p_min,
)
from dsp_graph.plugins import build_plugin, load_all_plugins

from mix_alchemist.engine import diff_master_chain as dmc
from mix_alchemist.engine.bounded_param import BoundedParamModule as _BoundedParamModule
from mix_alchemist.engine.diff_ar_ops import measure_stem_lfo_pumping_ratio
from mix_alchemist.engine.diff_recipe_compiler import clean_master_params_to_ops
from mix_alchemist.engine.diff_unmask import DiffBarkUnmaskEdge
from mix_alchemist.engine.dsp_plugin_spec import DSP_PLUGIN_SPECS

_LOG = logging.getLogger(__name__)
load_all_plugins()

try:
    from mix_alchemist.engine.diff_deharsh import (
        DEHARSH_JSFX_PATH,
        DiffSpectralDeharsh,
    )
    from mix_alchemist.engine.diff_deharsh import params_to_jsfx_sliders as _deharsh_sliders
except ImportError as exc:
    _LOG.warning("Optional diff_deharsh unavailable (%s); DiffSpectralDeharsh disabled", exc)
    DiffSpectralDeharsh, DEHARSH_JSFX_PATH, _deharsh_sliders = (
        None,
        "alchemist/spectral_deharsh",
        None,
    )  # type: ignore[assignment]

SR_DEFAULT = 44100
CLEAN_MASTER_JSFX: tuple[str, ...] = (
    "alchemist/elliptical_ms_eq",
    "alchemist/spectral_tilt_microeq_v2",
    "alchemist/auditory_unmask_eq",
    "alchemist/ms_tube_side_sculpt",
    "alchemist/sub_contour",
    "alchemist/adaptive_dual_limiter",
)
DYN_PUNCH_JSFX = "alchemist/dyn_punch_deharsh"
BANDED_MS_JSFX = "alchemist/banded_ms_stage"
DYN_LOWMID_JSFX = "alchemist/dyn_lowmid_clarity"
BAND_LOUDNESS_SHAPER_JSFX = "alchemist/band_loudness_shaper"
DJENT_LOCK_JSFX = "alchemist/djent_lowend_lock"
TONAL_FIZZ_JSFX = "alchemist/tonal_fizz_suppressor"
KICK_BASS_PULTEC_JSFX = "alchemist/kick_bass_apf_pultec"
SHELL_AUTHORITY_JSFX = "alchemist/shell_authority_bus"
LFO_STABILIZER_JSFX: str = "alchemist/sub_lfo_stabilizer"
LFO_PUMPING_RATIO_THRESH: float = 50.0

CYMBAL_DEHARSH_RAILS: tuple[tuple[str, float, float, float], ...] = DSP_PLUGIN_SPECS[
    DEHARSH_JSFX_PATH
].to_rails(
    ("lo_hz", "hi_hz", "thresh_db", "max_cut_db", "strength"),
    overrides={
        "lo_hz": (2500.0, 4800.0, 3200.0),
        "hi_hz": (10000.0, 15500.0, 13000.0),
        "thresh_db": (2.0, 5.0, 2.8),
        "max_cut_db": (1.0, 5.0, 3.0),
        "strength": (0.30, 1.15, 0.75),
    },
)


def safe_stft_call(fn: Any, x: torch.Tensor, min_n: int, *args: Any, **kwargs: Any) -> torch.Tensor:
    """Right-pad short buffers (`N <= min_n // 2`) so reflect-padded STFT modules never error."""
    n_samps = int(x.shape[-1])
    return (
        fn(x, *args, **kwargs)
        if n_samps > min_n // 2
        else fn(F.pad(x, (0, min_n - n_samps)), *args, **kwargs)[..., :n_samps]
    )


def _rbj_peak_freqz(
    fc: float | torch.Tensor,
    gain_db: torch.Tensor,
    q: float,
    n_fft: int,
    sr: int,
    dev: torch.device,
) -> torch.Tensor:
    """Exact RBJ peaking EQ transfer function `[B, F]` (kept for external callers)."""
    omega = torch.linspace(0.0, math.pi, n_fft // 2 + 1, dtype=torch.float32, device=dev)
    z1 = torch.complex(torch.cos(-omega), torch.sin(-omega))
    z2 = z1 * z1
    fc_t = torch.as_tensor(fc, dtype=torch.float32, device=dev).clamp(20.0, 0.44 * sr)
    w0 = (2.0 * math.pi / float(sr)) * (fc_t.unsqueeze(-1) if fc_t.ndim >= 1 else fc_t)
    cw, sw, a_lin = torch.cos(w0), torch.sin(w0), torch.pow(10.0, gain_db / 40.0).unsqueeze(-1)
    alpha = sw / (2.0 * max(float(q), 0.1))
    a0 = 1.0 + alpha / a_lin
    b0, b1, b2 = (1.0 + alpha * a_lin) / a0, (-2.0 * cw) / a0, (1.0 - alpha * a_lin) / a0
    return (b0 + b1 * z1 + b2 * z2) / (1.0 + b1 * z1 + ((1.0 - alpha / a_lin) / a0) * z2 + 1e-12)


def _rbj_band_freqz_batch(
    f_hz: torch.Tensor,
    gain_db: torch.Tensor,
    bw_oct: float,
    z_inv: torch.Tensor,
    z_inv2: torch.Tensor,
    sr: float,
    mode: str,
) -> torch.Tensor:
    w0 = (2.0 * math.pi / sr) * torch.clamp(f_hz, 15.0, 0.45 * sr)
    cw, sw, a_lin = (
        torch.cos(w0).unsqueeze(-1),
        torch.sin(w0).unsqueeze(-1),
        torch.pow(10.0, gain_db.unsqueeze(-1) / 40.0),
    )
    alpha = sw * torch.sinh(
        torch.clamp(
            0.5
            * math.log(2.0)
            * bw_oct
            * torch.clamp(w0.unsqueeze(-1) / torch.clamp(sw, min=1e-6), max=1.65),
            max=3.5,
        )
    )
    if mode == "band":
        b0, b1, b2, a0, a1, a2 = (
            1.0 + alpha * a_lin,
            -2.0 * cw,
            1.0 - alpha * a_lin,
            1.0 + alpha / a_lin,
            -2.0 * cw,
            1.0 - alpha / a_lin,
        )
    elif mode == "highshelf":
        slope_s = max(0.10, min(2.0, 0.5 / max(bw_oct, 0.25)))
        sq = (
            2.0
            * torch.sqrt(a_lin)
            * (sw * 0.5)
            * torch.sqrt(torch.clamp((a_lin + 1.0 / a_lin) * (1.0 / slope_s - 1.0) + 2.0, min=1e-6))
        )
        b0, b1, b2 = (
            a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cw + sq),
            -2.0 * a_lin * ((a_lin - 1.0) + (a_lin + 1.0) * cw),
            a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cw - sq),
        )
        a0, a1, a2 = (
            (a_lin + 1.0) - (a_lin - 1.0) * cw + sq,
            2.0 * ((a_lin - 1.0) - (a_lin + 1.0) * cw),
            (a_lin + 1.0) - (a_lin - 1.0) * cw - sq,
        )
    elif mode == "hpf":
        b0, b1, b2, a0, a1, a2 = (
            0.5 * (1.0 + cw),
            -(1.0 + cw),
            0.5 * (1.0 + cw),
            1.0 + alpha,
            -2.0 * cw,
            1.0 - alpha,
        )
    elif mode == "lpf":
        b0, b1, b2, a0, a1, a2 = (
            0.5 * (1.0 - cw),
            1.0 - cw,
            0.5 * (1.0 - cw),
            1.0 + alpha,
            -2.0 * cw,
            1.0 - alpha,
        )
    else:
        raise ValueError(f"Unsupported RBJ mode: {mode}")
    return (b0 + b1 * z_inv.unsqueeze(0) + b2 * z_inv2.unsqueeze(0)) / (
        a0 + a1 * z_inv.unsqueeze(0) + a2 * z_inv2.unsqueeze(0) + 1e-12
    )


_SUB_POCKET_CACHE: dict[tuple[int, str], Any] = {}
_BARK_UNMASK_CACHE: dict[tuple[int, str], Any] = {}
_BARK_EDGE_CACHE: dict[tuple[int, str], DiffBarkUnmaskEdge] = {}


def _diff_sub_pocket_sc(
    dst: torch.Tensor,
    src: torch.Tensor,
    xover_hz: torch.Tensor,
    max_duck_db: torch.Tensor,
    warmth_pct: torch.Tensor,
    sr: int,
    *,
    is_bass: bool = True,
) -> torch.Tensor:
    """Stateless `CompiledDspModule` wrapper for `alchemist/sub_pocket_sc` via `param_overrides` + `key=`."""
    ck = (int(sr), str(dst.device))
    mod = _SUB_POCKET_CACHE.get(ck)
    if mod is None:
        load_all_plugins()
        mod = compile_torch_module(
            build_plugin("sub_pocket_sc"),
            sr=int(sr),
            device=dst.device,
            fixed_params={
                "xover_hz": 110.0,
                "sc_thresh_db": -20.0,
                "max_duck_db": 2.2,
                "att_ms": 1.0,
                "rel_ms": 22.0,
                "warmth_pct": 0.0,
                "sub_mono_force": 1.0,
            },
        )
        mod.raw_u.requires_grad_(False)
        _SUB_POCKET_CACHE[ck] = mod
    w_eff: torch.Tensor | float = torch.clamp(warmth_pct, 0.0, 40.0) if is_bass else 0.0
    ov: dict[str, torch.Tensor | float] = {
        "xover_hz": torch.clamp(xover_hz, 60.0, 220.0),
        "max_duck_db": torch.clamp(max_duck_db, 0.0, 10.0),
        "warmth_pct": w_eff,
    }
    return mod(dst, key=src, param_overrides=ov)


def _diff_mid_unmask(
    dst: torch.Tensor,
    src: torch.Tensor,
    lo_hz: float,
    hi_hz: float,
    max_cut_db: torch.Tensor,
    depth_pct: torch.Tensor,
    mid_only: bool,
    sr: int,
    *,
    bark_edge: DiffBarkUnmaskEdge | None = None,
    att_ms: float = 5.0,
    rel_ms: float = 55.0,
    transient_trig_pct: float = 0.0,
    sc_gate_db: float = -52.0,
) -> torch.Tensor:
    """Stateless `CompiledDspModule` wrapper for `alchemist/bark_unmask_eq` via `param_overrides` + `key=`."""
    del bark_edge
    ck = (int(sr), str(dst.device))
    mod = _BARK_UNMASK_CACHE.get(ck)
    if mod is None:
        load_all_plugins()
        mod = compile_torch_module(
            build_plugin("bark_unmask_eq"),
            sr=int(sr),
            device=dst.device,
            fixed_params={
                "min_hz": 180.0,
                "max_hz": 6500.0,
                "max_cut_db": 3.5,
                "depth_pct": 45.0,
                "margin_db": 4.0,
                "att_ms": 5.0,
                "rel_ms": 55.0,
                "mid_focus_pct": 80.0,
                "zero_sum_pct": 50.0,
                "sc_gate_db": -52.0,
                "wet_pct": 100.0,
                "transient_trig_pct": 0.0,
            },
        )
        mod.raw_u.requires_grad_(False)
        _BARK_UNMASK_CACHE[ck] = mod
    n_samps = int(dst.shape[-1])
    dst_p = F.pad(dst, (0, 1024 - n_samps)) if n_samps <= 512 else dst
    src_p = F.pad(src, (0, 1024 - n_samps)) if n_samps <= 512 else src
    ov: dict[str, torch.Tensor | float] = {
        "min_hz": float(lo_hz),
        "max_hz": float(max(float(lo_hz) + 300.0, float(hi_hz))),
        "max_cut_db": max_cut_db,
        "depth_pct": depth_pct,
        "margin_db": 4.0,
        "att_ms": float(att_ms),
        "rel_ms": float(rel_ms),
        "mid_focus_pct": 90.0 if mid_only else 0.0,
        "zero_sum_pct": 50.0,
        "sc_gate_db": float(sc_gate_db),
        "wet_pct": 100.0,
        "transient_trig_pct": float(transient_trig_pct),
    }
    out = mod(dst_p, key=src_p, param_overrides=ov)
    return out[..., :n_samps] if n_samps <= 512 else out


def _build_dyn_punch_fast_graph():
    """Pruned `dyn_punch_deharsh` graph omitting dead de-harsher branch (`deharsh_max_cut_db == 0`)."""
    b = GraphBuilder(
        "dyn_punch_deharsh",
        desc="Alchemist Dynamic Punch Fast Graph (deharsh_max_cut_db=0)",
        category="bus",
    )
    lo_exp = b.param("low_punch_db", "Low Punch Expand 65-260Hz (dB)", 0.0, 2.5, 1.0, step=0.05)
    sn_exp = b.param("snap_db", "Snap Expand 1-6kHz (dB)", 0.0, 2.5, 1.2, step=0.05)
    exp_thr = b.param("onset_thresh_db", "Expand Onset Thresh (dB)", 1.5, 6.0, 3.2, step=0.1)
    sust_db = b.param("sustain_db", "Sustain Tail Shape (dB)", -6.0, 4.0, 0.0, step=0.1)

    x = b.input("stereo")
    q_rms = b.env_follower(
        x, mode="power", hop=32, att_ms=120.0, rel_ms=320.0, init_val=1e-10, name="q_rms"
    )
    q_tgt = b.gain_curve(
        q_rms, curve="smoothstep_db", attrs={"lo_db": -30.0, "hi_db": -24.0}, name="q_tgt"
    )
    q_bl = b.env_follower(
        q_tgt, mode="passthrough", hop=32, att_ms=60.0, rel_ms=60.0, init_val=0.0, name="q_bl"
    )

    y = x
    for tag, f_lo, f_hi, f_bell, q_bell, max_p in (
        ("lo", 65.0, 260.0, 135.0, 0.72, lo_exp),
        ("sn", 1000.0, 6000.0, 2500.0, 0.65, sn_exp),
    ):
        sc = b.svf(b.svf(x, "hp2", f_lo, impl="bq"), "lp2", f_hi, impl="bq", name=f"sc_{tag}")
        ef = b.env_follower(
            sc,
            mode="max_abs",
            hop=16,
            att_ms=2.0,
            rel_ms=24.0,
            pool="max",
            init_val=1e-6,
            name=f"ef_{tag}",
        )
        es = b.env_follower(
            sc,
            mode="max_abs",
            hop=16,
            att_ms=40.0,
            rel_ms=160.0,
            pool="max",
            init_val=1e-6,
            name=f"es_{tag}",
        )
        on_db = b.ratio_curve(
            ef,
            es,
            curve="onset_db",
            attrs={"thr_db": exp_thr, "slope": 0.48, "max_db": max_p, "input_domain": "amp"},
        )
        tgt = b.ratio_curve(on_db, q_bl, curve="mul")
        g_db = b.env_follower(
            tgt, mode="passthrough", hop=16, att_ms=0.8, rel_ms=44.0, init_val=0.0, name=f"g_{tag}"
        )
        y = b.dyn_bell(y, g_db, fc_hz=f_bell, q=q_bell, impl="zdf", name=f"bell_{tag}")

    st_f = b.env_follower(x, mode="power", hop=32, att_ms=2.0, rel_ms=25.0, init_val=1e-10)
    st_t = b.env_follower(x, mode="power", hop=32, att_ms=45.0, rel_ms=220.0, init_val=1e-10)
    st_raw = b.ratio_curve(st_t, st_f, curve="sust_tail_db", attrs={"sust_db": sust_db})
    st_act = b.ratio_curve(st_raw, q_bl, curve="mul")
    st_sm = b.env_follower(
        st_act, mode="passthrough", hop=32, att_ms=12.0, rel_ms=12.0, init_val=0.0
    )
    st_lin = b.gain_curve(st_sm, curve="db_to_lin", name="st_lin")
    return b.build(b.mod_gain(y, st_lin))


def _build_dyn_lowmid_fast_graph():
    """Fast `dyn_lowmid_clarity` graph using `hop=32` control smoothing (vs `hop=1` sample loop)."""
    b = GraphBuilder(
        "dyn_lowmid_clarity",
        desc="Alchemist Dynamic Low-Mid & Congestion Clarity Sculptor (Fast hop=32 Ctrl)",
        category="leaf",
    )
    hpf_hz = b.param("hpf_hz", "HPF (Hz, 0=Off)", 0.0, 400.0, 82.0, step=1.0)
    lpf_hz = b.param("lpf_hz", "LPF (Hz, 22000=Off)", 2000.0, 22000.0, 10500.0, step=50.0)
    fa = b.param("fa_hz", "Low-Mid Center (Hz)", 150.0, 450.0, 280.0, step=5.0)
    tha = b.param("thr_a_db", "Low-Mid Dyn Thresh (dBFS)", -45.0, 0.0, -20.0, step=0.5)
    mca = b.param("max_cut_a", "Low-Mid Max Cut (dB)", 0.0, 7.5, 3.5, step=0.1)
    fb = b.param("fb_hz", "Box/Congestion Center (Hz)", 420.0, 1100.0, 620.0, step=10.0)
    thb = b.param("thr_b_db", "Box Dyn Thresh (dBFS)", -45.0, 0.0, -21.0, step=0.5)
    mcb = b.param("max_cut_b", "Box Max Cut (dB)", 0.0, 7.5, 3.0, step=0.1)
    pres_db = b.param("pres_3k2_db", "Presence 3.2kHz Lift (dB)", -3.0, 4.0, 0.0, step=0.1)
    fc = b.param("fc_hz", "Upper-Mid Center (Hz)", 1200.0, 5500.0, 2600.0, step=25.0)
    thc = b.param("thr_c_db", "Upper-Mid Dyn Thresh (dBFS)", -45.0, 0.0, -22.0, step=0.5)
    mcc = b.param("max_cut_c", "Upper-Mid Max Cut (dB)", 0.0, 6.0, 0.0, step=0.1)

    x = b.input("stereo")
    y0 = b.svf(x, "hp2", p_max(15.0, hpf_hz), impl="bq", name="hpf")
    y0 = b.svf(y0, "lp2", p_min(19400.0, lpf_hz), impl="bq", name="lpf")
    mono_s, _ = b.split_ch(b.mono_mix(y0))
    er = b.env_follower(
        y0, mode="power", hop=32, att_ms=35.0, rel_ms=180.0, init_val=1e-10, name="env_rms"
    )
    qg = b.gain_curve(
        er,
        curve="smoothstep_db",
        attrs={"lo_db": -26.0, "hi_db": -20.0, "bypass_lt": -89.0},
        name="qg",
    )

    y = y0
    for tag, f_p, q_bp, q_eq, th_p, mc_p in (
        ("a", fa, 0.85, 1.05, tha, mca),
        ("b", fb, 0.90, 1.15, thb, mcb),
        ("c", fc, 0.95, 1.25, thc, mcc),
    ):
        det = b.svf(mono_s, "bp", f_p, q=q_bp, name=f"det_{tag}")
        ed = b.env_follower(
            det, mode="power", hop=32, att_ms=10.0, rel_ms=65.0, init_val=1e-10, name=f"env_{tag}"
        )
        cut_raw = b.gain_curve(
            ed,
            curve="soft_knee_comp",
            attrs={
                "thr_db": th_p,
                "slope": 0.65,
                "max_gr_db": mc_p,
                "knee_db": 0.0,
                "output_mode": "gr_db",
            },
            name=f"cut_{tag}",
        )
        cut_g = b.ratio_curve(cut_raw, qg, curve="mul", name=f"cg_{tag}")
        y = b.dyn_bell(y, cut_g, fc_hz=f_p, q=q_eq, impl="fixed_pole", scale=-1.0, name=f"eq_{tag}")
    return b.build(b.svf(y, "bell", 3200.0, q=0.72, gain_db=pres_db, name="pres"))


def _build_djent_lock_fast_graph():
    """Pruned `djent_lowend_lock` graph omitting dead growl exciter (`growl_pct == 0.0`, `sub_ratio == 1.0`)."""
    g = GraphBuilder(
        "djent_lowend_lock",
        desc="Alchemist Low-End Lock Fast Graph (growl_pct=0, sub_ratio=1)",
        category="leaf",
        u_eps=0.0005,
    )
    fc_sub = g.param("fc_sub", "Sub Tightener Xover (Hz)", 60.0, 150.0, 95.0, step=1.0)
    fc_hi = g.param("fc_hi", "Chug Clamp Hi-Freq (Hz)", 160.0, 360.0, 240.0, step=5.0)
    chug_thr = g.param("chug_thr_db", "Chug Clamp Thresh (dB)", -36.0, 0.0, -18.0, step=0.5)
    chug_max = g.param("chug_max_db", "Chug Max Clamp (dB)", 0.0, 9.0, 3.5, step=0.1)
    sub_trim = g.param("sub_trim_db", "Sub Level Trim (dB)", -6.0, 6.0, 0.0, step=0.1)

    fc_hi_s = g.derive("fc_hi_s", p_max(fc_sub + 40.0, fc_hi))
    sub_g = g.derive("sub_g", p_db_to_lin(sub_trim))
    x = g.input()
    sub, chug, hi = g.lr4_split(x, (fc_sub, fc_hi_s), name="xo")
    sub_out = g.gain(g.mono_mix(sub, name="sub_m"), sub_g, name="sub_out")
    chug_env = g.env_follower(
        chug, mode="max_abs", hop=32, att_ms=3.5, rel_ms=40.0, link_expr=1.0, name="chug_det"
    )
    hi_env = g.env_follower(
        hi, mode="max_abs", hop=32, att_ms=8.0, rel_ms=55.0, link_expr=1.0, name="hi_det"
    )
    g_chug_ms = g.gain_curve(
        chug_env,
        env_sig2=hi_env,
        curve="bloom_comp",
        attrs={
            "thr_db": chug_thr,
            "slope": 0.55,
            "max_gr_db": chug_max,
            "bloom_sel": 0.55,
            "knee_db": 4.0,
            "input_domain": "amp",
            "side_weight": 0.72,
        },
        out_channels="ctrl_stereo",
        name="chug_gc",
    )
    chug_out = g.from_ms(
        g.mod_gain(g.to_ms(chug, name="c_ms"), g_chug_ms, name="c_mg"), name="chug_out"
    )
    return g.build(g.parallel_sum((sub_out, chug_out, hi), (1.0, 1.0, 1.0), name="out"))


def _build_shell_authority_fast_graph():
    """Pruned `shell_authority_bus` graph omitting dead FDN room bloom (`room_bloom_pct == 0.0`)."""
    b = GraphBuilder(
        "shell_authority_bus",
        desc="Alchemist Drum Shell Authority Bus Fast Graph (room_bloom_pct=0)",
        category="bus",
    )
    att_db = b.param("attack_snap_db", "Attack Snap 160/2.4k (dB)", 0.0, 3.5, 1.2, step=0.1)
    mud_db = b.param("mud_cut_db", "Mud Carve Gain (dB)", -4.0, 1.0, -1.2, step=0.1)
    drv = b.param("harm_drive", "2nd/3rd Harmonic Drive", 1.0, 3.0, 1.55, step=0.05)
    body_db = b.param("body_190_db", "190Hz Dynamic Shell Body (dB)", 0.0, 4.5, 2.0, step=0.1)
    par_db = b.param("par_blend_db", "Parallel Shell Blend (dB)", -60.0, 0.0, -12.5, step=0.5)
    s_hi_db = b.param("side_hi_trim_db", "Dry >5.5kHz Side Trim (dB)", -4.0, 0.0, -0.6, step=0.1)

    wet_lin = b.derive("wet_lin", p_cond_gt(par_db, -59.5, p_db_to_lin(par_db), 0.0))
    auto_mk = b.derive("auto_mk_db", p_max(0.0, (27.0 - 14.0) * (0.875 * 0.56)))
    body_max = b.derive("body_max", p_db_to_lin(body_db) - 1.0)

    x0 = b.input("stereo")
    q_rms = b.env_follower(
        x0, mode="power", hop=32, att_ms=100.0, rel_ms=280.0, init_val=1e-10, name="q_rms"
    )
    q_tgt = b.gain_curve(q_rms, curve="smoothstep_db", attrs={"lo_db": -34.0, "hi_db": -28.0})
    q_bl = b.env_follower(
        q_tgt, mode="passthrough", hop=32, att_ms=50.0, rel_ms=50.0, init_val=0.0, name="q_bl"
    )

    dm, ds = b.split_ch(b.to_ms(x0))
    dry = b.from_ms(
        b.merge_ch(
            dm, b.svf(ds, "hs", 5500.0, q=0.7071067811865476, gain_db=s_hi_db), channels="ms"
        )
    )
    dry = b.dyn_bell(dry, q_bl, fc_hz=450.0, q=1.0, impl="zdf", scale=mud_db, name="mud_bell")

    sc_a = b.svf(b.svf(x0, "hp2", 250.0, impl="bq"), "lp2", 7500.0, impl="bq", name="sc_att")
    af = b.env_follower(
        sc_a, mode="max_abs", hop=16, att_ms=0.5, rel_ms=5.0, pool="max", init_val=1e-6
    )
    as_ = b.env_follower(
        sc_a, mode="max_abs", hop=16, att_ms=28.0, rel_ms=120.0, pool="max", init_val=1e-6
    )
    on_db = b.ratio_curve(
        af,
        as_,
        curve="onset_db",
        attrs={"thr_db": 1.8, "slope": 0.70, "max_db": att_db, "input_domain": "amp"},
    )
    att_t = b.ratio_curve(on_db, q_bl, curve="mul")
    att_g = b.env_follower(
        att_t, mode="passthrough", hop=16, att_ms=0.3, rel_ms=7.0, init_val=0.0, name="att_g"
    )
    dry = b.dyn_bell(dry, att_g, fc_hz=160.0, q=0.75, impl="zdf", scale=0.72, name="att_lo")
    dry = b.dyn_bell(dry, att_g, fc_hz=2400.0, q=0.65, impl="zdf", scale=1.0, name="att_hi")

    w = b.svf(
        b.svf(
            b.svf(b.svf(x0, "hp2", 140.0, impl="bq"), "hp2", 140.0, impl="bq"),
            "lp2",
            4000.0,
            impl="bq",
        ),
        "lp2",
        4000.0,
        impl="bq",
        name="sh_bp",
    )
    wm, ws = b.split_ch(b.to_ms(w))
    w = b.from_ms(b.merge_ch(wm, b.gain(ws, 0.60), channels="ms"))
    cr_pk = b.env_follower(
        w, mode="max_abs", hop=16, att_ms=1.0, rel_ms=25.0, pool="max", init_val=0.0
    )
    cr_rms = b.env_follower(
        w, mode="max_abs", hop=16, att_ms=55.0, rel_ms=55.0, pool="avg", init_val=1e-6
    )
    cr_sq = b.ratio_curve(cr_rms, cr_rms, curve="mul")
    sp_f = b.ratio_curve(cr_pk, cr_sq, curve="crest_spike", name="sp_frac")
    ge = b.env_follower(
        w,
        mode="max_abs",
        hop=16,
        att_ms=0.6,
        rel_ms=75.0,
        rel_fast_ms=26.0,
        rel_mod_sig=sp_f,
        pool="max",
        init_val=0.0,
        name="glue_env",
    )
    gg = b.gain_curve(
        ge,
        curve="soft_knee_comp",
        attrs={
            "input_domain": "amp",
            "thr_db": -27.0,
            "slope": 0.875,
            "max_gr_db": 40.0,
            "knee_db": 3.0,
            "makeup_db": auto_mk,
        },
        name="glue_g",
    )
    w = b.mod_gain(w, gg)
    w = b.dc_block(b.waveshaper(w, "asym_fet_triode", attrs={"drive": drv}, name="sat"), 22.0)

    bd_f = b.env_follower(
        w, mode="max_abs", hop=16, att_ms=1.0, rel_ms=15.0, pool="max", init_val=1e-4
    )
    bd_s = b.env_follower(
        w, mode="max_abs", hop=16, att_ms=45.0, rel_ms=45.0, pool="max", init_val=1e-4
    )
    bd_tr = b.ratio_curve(bd_f, bd_s, curve="trig_ratio", attrs={"offset": -1.50, "scale": 0.85})
    bd_e = b.env_follower(bd_tr, mode="passthrough", hop=16, att_ms=0.1, rel_ms=45.0, init_val=0.0)
    w_res = b.mod_gain(b.gain(b.svf(w, "bp", 190.0, q=3.0, impl="bq"), body_max), bd_e)
    w_all = b.parallel_sum((w, w_res), (1.0, 1.0))
    par_g = b.gain(q_bl, wet_lin, name="par_g")
    return b.build(b.parallel_sum((dry, b.mod_gain(w_all, par_g)), (1.0, 1.0)))


class DiffDynPunch(_BoundedParamModule):
    """Thin `CompiledDspModule` wrapper for `alchemist/dyn_punch_deharsh`."""

    _RAILS: tuple[tuple[str, float, float, float], ...] = DSP_PLUGIN_SPECS[DYN_PUNCH_JSFX].to_rails(
        ("low_punch_db", "snap_db", "onset_thresh_db", "sustain_db"),
        overrides={
            "low_punch_db": (0.0, 2.4, 1.0),
            "snap_db": (0.0, 2.4, 1.2),
            "onset_thresh_db": (1.8, 4.2, 3.0),
        },
    )

    def __init__(self, sr: int = SR_DEFAULT, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.sr = int(sr)
        dev = torch.device(device)
        ov = {k: (lo, hi, init) for k, lo, hi, init in self._RAILS}
        self.spec = build_plugin("dyn_punch_deharsh").to_plugin_spec(js_path=DYN_PUNCH_JSFX)
        self._compiled = compile_torch_module(
            _build_dyn_punch_fast_graph(),
            sr=self.sr,
            device=dev,
            rail_overrides=ov,
            u_eps=0.02,
        )
        self.keys = self._compiled.keys
        self.register_buffer("lo", self._compiled.lo)
        self.register_buffer("hi", self._compiled.hi)
        self.raw_u = self._compiled.raw_u

    @property
    def raw(self) -> nn.Parameter:
        return self.raw_u

    def decode(self) -> dict[str, torch.Tensor]:
        return self._compiled.decode()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._compiled(x)

    def to_sliders(self) -> list[float]:
        with torch.no_grad():
            p = self.decode()
            return self.spec.pack_sliders(
                low_punch_db=round(float(p["low_punch_db"].item()), 3),
                snap_db=round(float(p["snap_db"].item()), 3),
                onset_thresh_db=round(float(p["onset_thresh_db"].item()), 2),
                deharsh_thresh_db=-18.0,
                deharsh_max_cut_db=0.0,
                deharsh_side_bias_db=3.0,
                quiet_bypass_db=-30.0,
                wet_pct=100.0,
                sustain_db=round(float(p["sustain_db"].item()), 3),
            )

    def to_recipe_op(self, track: int, custom_name: str = "AMX:dyn_punch") -> dict[str, Any]:
        return {
            "op": "insert_jsfx",
            "track": int(track),
            "js_path": DYN_PUNCH_JSFX,
            "sliders": self.to_sliders(),
            "custom_name": custom_name,
        }


class DiffBandedMSStage(_BoundedParamModule):
    """Thin `CompiledDspModule` wrapper for `alchemist/banded_ms_stage` (Phase Guard OFF)."""

    _RAILS: tuple[tuple[str, float, float, float], ...] = DSP_PLUGIN_SPECS[BANDED_MS_JSFX].to_rails(
        (
            "sub_hz",
            "s_lmid",
            "s_mid",
            "s_pres",
            "s_air",
            "wide_trim",
            "nar_boost",
            "wide_mid",
            "wide_mpres",
        ),
        overrides={
            "sub_hz": (100.0, 175.0, 137.5),
            "s_lmid": (-3.0, 2.0, -0.5),
            "s_mid": (-3.0, 1.0, -0.25),
            "s_pres": (-3.5, 2.0, -0.75),
            "s_air": (-4.0, 1.5, -1.25),
            "wide_trim": (-1.5, 0.6, 0.0),
            "nar_boost": (0.0, 1.2, 0.5),
            "wide_mid": (-1.0, 1.2, 0.1),
            "wide_mpres": (-1.5, 1.5, 0.0),
        },
    )

    def __init__(
        self,
        sr: int = SR_DEFAULT,
        *,
        sub_mono_pct: float = 100.0,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        dev = torch.device(device)
        ov = {k: (lo, hi, init) for k, lo, hi, init in self._RAILS}
        self._compiled = compile_torch_module(
            build_plugin("banded_ms_stage"),
            sr=self.sr,
            device=dev,
            rail_overrides=ov,
            fixed_params={
                "sub_mono_pct": float(sub_mono_pct),
                "phase_guard_corr": 0.0,
                "nar_gate_corr": 0.42,
                "wet_pct": 100.0,
            },
            u_eps=0.02,
        )
        self.spec = self._compiled.spec
        self.keys = self._compiled.keys
        self.register_buffer("lo", self._compiled.lo)
        self.register_buffer("hi", self._compiled.hi)
        self.raw_u = self._compiled.raw_u

    @property
    def raw(self) -> nn.Parameter:
        return self.raw_u

    def decode(self) -> dict[str, torch.Tensor]:
        return self._compiled.decode()

    def forward(
        self, x: torch.Tensor, *, ctrl_mod: Mapping[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        if not ctrl_mod:
            return self._compiled(x)
        bs = int(x.shape[0]) if x.ndim == 3 else int(x.shape[0] * x.shape[1])
        dev, dt = x.device, x.dtype
        p = self.decode()
        ov: dict[str, torch.Tensor] = {}
        if "gtr_ms_side_pres_db" in ctrl_mod:
            ov["s_pres"] = torch.clamp(
                p["s_pres"].expand(bs) + ctrl_mod["gtr_ms_side_pres_db"].to(dev, dt).reshape(bs),
                -6.0,
                3.5,
            )
        if "gtr_ms_wide_trim_db" in ctrl_mod:
            ov["wide_trim"] = torch.clamp(
                p["wide_trim"].expand(bs) + ctrl_mod["gtr_ms_wide_trim_db"].to(dev, dt).reshape(bs),
                -4.5,
                2.5,
            )
        return self._compiled(x, param_overrides=ov or None)

    def to_sliders(self) -> list[float]:
        return self._compiled.to_sliders()

    def to_recipe_op(self, track: int, custom_name: str = "AMX:banded_ms") -> dict[str, Any]:
        return {
            "op": "insert_jsfx",
            "track": int(track),
            "js_path": BANDED_MS_JSFX,
            "sliders": self.to_sliders(),
            "custom_name": custom_name,
        }


class DiffDynLowMidClarity(_BoundedParamModule):
    """Thin `CompiledDspModule` wrapper for `alchemist/dyn_lowmid_clarity`."""

    _RAILS: tuple[tuple[str, float, float, float], ...] = DSP_PLUGIN_SPECS[
        DYN_LOWMID_JSFX
    ].to_rails(
        (
            "hpf_hz",
            "lpf_hz",
            "fa_hz",
            "thr_a_db",
            "max_cut_a",
            "fb_hz",
            "thr_b_db",
            "max_cut_b",
            "pres_3k2_db",
            "fc_hz",
            "thr_c_db",
            "max_cut_c",
        ),
        overrides={
            "hpf_hz": (65.0, 110.0, 82.0),
            "lpf_hz": (8500.0, 14500.0, 10500.0),
            "fa_hz": (210.0, 350.0, 280.0),
            "thr_a_db": (-28.0, -14.0, -21.0),
            "max_cut_a": (0.0, 5.5, 3.0),
            "fb_hz": (500.0, 820.0, 620.0),
            "thr_b_db": (-28.0, -14.0, -22.0),
            "max_cut_b": (0.0, 5.0, 2.6),
            "pres_3k2_db": (-1.8, 1.2, 0.0),
            "fc_hz": (1400.0, 5200.0, 2600.0),
            "thr_c_db": (-28.0, -14.0, -22.0),
            "max_cut_c": (0.0, 5.0, 0.0),
        },
    )

    def __init__(self, sr: int = SR_DEFAULT, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.sr = int(sr)
        dev = torch.device(device)
        ov = {k: (lo, hi, init) for k, lo, hi, init in self._RAILS}
        self.spec = build_plugin("dyn_lowmid_clarity").to_plugin_spec(js_path=DYN_LOWMID_JSFX)
        self._compiled = compile_torch_module(
            _build_dyn_lowmid_fast_graph(),
            sr=self.sr,
            device=dev,
            rail_overrides=ov,
            u_eps=0.001,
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
                hpf_hz=round(float(p["hpf_hz"].item()), 1),
                lpf_hz=round(float(p["lpf_hz"].item()), 0),
                fa_hz=round(float(p["fa_hz"].item()), 1),
                thr_a_db=round(float(p["thr_a_db"].item()), 2),
                max_cut_a=round(float(p["max_cut_a"].item()), 2),
                fb_hz=round(float(p["fb_hz"].item()), 1),
                thr_b_db=round(float(p["thr_b_db"].item()), 2),
                max_cut_b=round(float(p["max_cut_b"].item()), 2),
                quiet_guard_db=-24.0,
                pres_3k2_db=round(float(p["pres_3k2_db"].item()), 3),
                wet_pct=100.0,
                fc_hz=round(float(p["fc_hz"].item()), 1),
                thr_c_db=round(float(p["thr_c_db"].item()), 2),
                max_cut_c=round(float(p["max_cut_c"].item()), 2),
            )

    def to_recipe_op(self, track: int, custom_name: str = "AMX:dyn_lowmid") -> dict[str, Any]:
        return {
            "op": "insert_jsfx",
            "track": int(track),
            "js_path": DYN_LOWMID_JSFX,
            "sliders": self.to_sliders(),
            "custom_name": custom_name,
        }


class DiffBandLoudnessShaper(_BoundedParamModule):
    """Thin `CompiledDspModule` wrapper for `alchemist/band_loudness_shaper` (`use_oversampling=False` in training)."""

    _RAILS: tuple[tuple[str, float, float, float], ...] = DSP_PLUGIN_SPECS[
        BAND_LOUDNESS_SHAPER_JSFX
    ].to_rails(
        ("curve", ("eff_lo", "eff_lo_pct"), ("eff_mid", "eff_mid_pct"), ("eff_hi", "eff_hi_pct")),
        overrides={
            "curve": (-35.0, 35.0, 0.0),
            "eff_lo": (0.0, 0.14, 0.05),
            "eff_mid": (0.0, 0.42, 0.19),
            "eff_hi": (0.0, 0.15, 0.03),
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
        self._init_rails(self._RAILS, dev, u_eps=0.02)
        self._compiled = compile_torch_module(
            build_plugin("band_loudness_shaper"),
            sr=self.sr,
            device=dev,
            fixed_params={
                "in_drive_db": 0.0,
                "lo_mid_xover_hz": 180.0,
                "mid_hi_xover_hz": 2400.0,
                "clip_0db": 0.0,
                "out_trim_db": 0.0,
                "os_mode": 0.0,
            },
            u_eps=0.02,
            use_oversampling=use_oversampling,
            max_os_factor=max_os_factor,
        )
        self._compiled.raw_u.requires_grad_(False)
        self.spec = self._compiled.spec

    @property
    def raw(self) -> nn.Parameter:
        return self.raw_u

    @property
    def use_oversampling(self) -> bool:
        return self._compiled.use_oversampling

    @use_oversampling.setter
    def use_oversampling(self, val: bool) -> None:
        self._compiled.use_oversampling = bool(val)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.decode()
        ov: dict[str, torch.Tensor] = {
            "curve": p["curve"],
            "eff_lo_pct": p["eff_lo"] * 100.0,
            "eff_mid_pct": p["eff_mid"] * 100.0,
            "eff_hi_pct": p["eff_hi"] * 100.0,
        }
        return self._compiled(x, param_overrides=ov)

    def to_sliders(self) -> list[float]:
        with torch.no_grad():
            p = self.decode()
            return self.spec.pack_sliders(
                in_drive_db=0.0,
                curve=round(float(p["curve"].item()), 1),
                eff_lo_pct=round(float(p["eff_lo"].item() * 100.0), 1),
                eff_mid_pct=round(float(p["eff_mid"].item() * 100.0), 1),
                eff_hi_pct=round(float(p["eff_hi"].item() * 100.0), 1),
                lo_mid_xover_hz=180.0,
                mid_hi_xover_hz=2400.0,
                clip_0db=0.0,
                out_trim_db=0.0,
                os_mode=0.0,
            )

    def to_recipe_op(
        self, track: int, custom_name: str = "AMX:band_loudness_shaper"
    ) -> dict[str, Any]:
        return {
            "op": "insert_jsfx",
            "track": int(track),
            "js_path": BAND_LOUDNESS_SHAPER_JSFX,
            "sliders": self.to_sliders(),
            "custom_name": custom_name,
        }


class BoundedSpectralDeharsh(_BoundedParamModule):
    """Thin `CompiledDspModule` wrapper for `alchemist/spectral_deharsh` with bounded rails."""

    _DEFAULT_RAILS: tuple[tuple[str, float, float, float], ...] = DSP_PLUGIN_SPECS[
        DEHARSH_JSFX_PATH
    ].to_rails(
        ("lo_hz", "hi_hz", "thresh_db", "max_cut_db", "strength"),
        overrides={
            "lo_hz": (1800.0, 3600.0, 2400.0),
            "hi_hz": (9000.0, 14500.0, 11800.0),
            "thresh_db": (2.2, 5.5, 3.2),
            "max_cut_db": (1.2, 5.2, 3.2),
            "strength": (0.30, 1.20, 0.75),
        },
    )

    def __init__(
        self,
        sr: int = SR_DEFAULT,
        device: torch.device | str = "cpu",
        rails: Sequence[tuple[str, float, float, float]] | None = None,
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        dev = torch.device(device)
        sel_rails = rails or self._DEFAULT_RAILS
        ov = {k: (float(lo), float(hi), float(init)) for k, lo, hi, init in sel_rails}
        self._compiled = compile_torch_module(
            build_plugin("spectral_deharsh"),
            sr=self.sr,
            device=dev,
            rail_overrides=ov,
            fixed_params={"knee_db": 2.0, "attack_ms": 14.0, "release_ms": 90.0},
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
        return safe_stft_call(self._compiled, x, 2048)

    def export_params(self) -> dict[str, Any]:
        with torch.no_grad():
            p = {k: float(v.item()) for k, v in self.decode().items()}
            p.update({"knee_db": 2.0, "attack_ms": 14.0, "release_ms": 90.0})
            sl = (
                _deharsh_sliders(p)
                if _deharsh_sliders is not None
                else [
                    p["lo_hz"],
                    p["hi_hz"],
                    p["thresh_db"],
                    p["max_cut_db"],
                    p["strength"],
                    2.0,
                    14.0,
                    90.0,
                ]
            )
            return {"params": p, "sliders": sl}

    def to_recipe_op(self, track: int, custom_name: str = "AMX:spectral_deharsh") -> dict[str, Any]:
        return {
            "op": "insert_jsfx",
            "track": int(track),
            "js_path": DEHARSH_JSFX_PATH,
            "sliders": self.export_params()["sliders"],
            "custom_name": custom_name,
        }


class DiffTonalFizz(_BoundedParamModule):
    """Thin `CompiledDspModule` wrapper for `alchemist/tonal_fizz_suppressor`."""

    _RAILS: tuple[tuple[str, float, float, float], ...] = DSP_PLUGIN_SPECS[
        TONAL_FIZZ_JSFX
    ].to_rails(
        ("tonal_pct", "fizz_pct", "side_bias_pct"),
        overrides={
            "tonal_pct": (0.0, 65.0, 28.0),
            "fizz_pct": (0.0, 65.0, 32.0),
            "side_bias_pct": (45.0, 90.0, 70.0),
        },
    )

    def __init__(self, sr: int = SR_DEFAULT, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.sr = int(sr)
        dev = torch.device(device)
        ov = {k: (lo, hi, init) for k, lo, hi, init in self._RAILS}
        self._compiled = compile_torch_module(
            build_plugin("tonal_fizz_suppressor"),
            sr=self.sr,
            device=dev,
            rail_overrides=ov,
            fixed_params={
                "tonal_min_hz": 1400.0,
                "tonal_max_hz": 6800.0,
                "fizz_min_hz": 3200.0,
                "fizz_max_hz": 10500.0,
                "transient_protect_pct": 65.0,
                "rel_ms": 95.0,
                "quiet_guard_db": -32.0,
                "wet_pct": 100.0,
            },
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
        return safe_stft_call(self._compiled, x, 2048)

    def to_sliders(self) -> list[float]:
        return self._compiled.to_sliders()

    def to_recipe_op(self, track: int, custom_name: str = "AMX:tonal_fizz") -> dict[str, Any]:
        return {
            "op": "insert_jsfx",
            "track": int(track),
            "js_path": TONAL_FIZZ_JSFX,
            "sliders": self.to_sliders(),
            "custom_name": custom_name,
        }


class DiffKickBassResonantLC(_BoundedParamModule):
    """Thin `CompiledDspModule` wrapper for `alchemist/kick_bass_apf_pultec`."""

    _RAILS: tuple[tuple[str, float, float, float], ...] = DSP_PLUGIN_SPECS[
        KICK_BASS_PULTEC_JSFX
    ].to_rails(
        ("ap_fc", "ap_q", "pb_fc", "pb_db", "pc_db", "mf_db"),
        overrides={
            "ap_fc": (55.0, 220.0, 160.0),
            "ap_q": (0.50, 0.85, 0.70),
            "pb_fc": (55.0, 82.0, 65.0),
            "pb_db": (0.0, 3.2, 1.4),
            "pc_db": (0.0, 2.8, 1.1),
            "mf_db": (-28.0, -10.0, -19.5),
        },
    )

    def __init__(
        self, sr: int = SR_DEFAULT, *, ap2_active: bool = True, device: torch.device | str = "cpu"
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.ap2_active = bool(ap2_active)
        dev = torch.device(device)
        ov = {k: (lo, hi, init) for k, lo, hi, init in self._RAILS}
        self._compiled = compile_torch_module(
            build_plugin("kick_bass_apf_pultec"),
            sr=self.sr,
            device=dev,
            rail_overrides=ov,
            fixed_params={
                "phase_lock_mode": 1.0 if self.ap2_active else 0.0,
                "harm_2f_weight": 0.70,
                "out_trim_db": 0.0,
                "wet_pct": 100.0,
            },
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
        return self._compiled.to_sliders()

    def to_recipe_op(self, track: int, custom_name: str = "AMX:kick_bass_pultec") -> dict[str, Any]:
        return {
            "op": "insert_jsfx",
            "track": int(track),
            "js_path": KICK_BASS_PULTEC_JSFX,
            "sliders": self.to_sliders(),
            "custom_name": custom_name,
        }


class DiffDjentLowEndLock(_BoundedParamModule):
    """Thin `CompiledDspModule` wrapper for `alchemist/djent_lowend_lock` (`u_eps=0.02`)."""

    _RAILS: tuple[tuple[str, float, float, float], ...] = DSP_PLUGIN_SPECS[
        DJENT_LOCK_JSFX
    ].to_rails(
        ("fc_sub", "fc_hi", "chug_thr_db", "chug_max_db", "sub_trim_db"),
        overrides={
            "fc_sub": (110.0, 150.0, 140.0),
            "fc_hi": (210.0, 290.0, 240.0),
            "chug_thr_db": (-24.0, -12.0, -18.5),
            "chug_max_db": (0.5, 5.5, 3.0),
            "sub_trim_db": (-2.5, 1.0, -0.4),
        },
    )

    def __init__(self, sr: int = SR_DEFAULT, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.sr = int(sr)
        dev = torch.device(device)
        ov = {k: (lo, hi, init) for k, lo, hi, init in self._RAILS}
        self.spec = build_plugin("djent_lowend_lock").to_plugin_spec(js_path=DJENT_LOCK_JSFX)
        self._compiled = compile_torch_module(
            _build_djent_lock_fast_graph(),
            sr=self.sr,
            device=dev,
            rail_overrides=ov,
            u_eps=0.02,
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
                fc_sub=round(float(p["fc_sub"].item()), 1),
                fc_hi=round(float(p["fc_hi"].item()), 1),
                sub_thr_db=-14.0,
                sub_ratio=1.0,
                chug_thr_db=round(float(p["chug_thr_db"].item()), 2),
                chug_max_db=round(float(p["chug_max_db"].item()), 2),
                chug_rel_ms=40.0,
                palm_select_pct=55.0,
                growl_pct=0.0,
                sub_mono_pct=100.0,
                sub_trim_db=round(float(p["sub_trim_db"].item()), 2),
            )

    def to_recipe_op(self, track: int, custom_name: str = "AMX:djent_lock") -> dict[str, Any]:
        return {
            "op": "insert_jsfx",
            "track": int(track),
            "js_path": DJENT_LOCK_JSFX,
            "sliders": self.to_sliders(),
            "custom_name": custom_name,
        }


class DiffShellAuthority(_BoundedParamModule):
    """Thin `CompiledDspModule` wrapper for `alchemist/shell_authority_bus`."""

    _RAILS: tuple[tuple[str, float, float, float], ...] = DSP_PLUGIN_SPECS[
        SHELL_AUTHORITY_JSFX
    ].to_rails(
        (
            "attack_snap_db",
            "mud_cut_db",
            "harm_drive",
            "body_190_db",
            "par_blend_db",
            "side_hi_trim_db",
        ),
        overrides={
            "attack_snap_db": (0.0, 2.2, 0.8),
            "mud_cut_db": (-2.8, 0.0, -0.9),
            "harm_drive": (1.05, 2.0, 1.35),
            "body_190_db": (0.0, 2.8, 1.2),
            "par_blend_db": (-24.0, -9.0, -15.0),
            "side_hi_trim_db": (-2.0, 0.0, -0.4),
        },
    )

    def __init__(self, sr: int = SR_DEFAULT, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.sr = int(sr)
        dev = torch.device(device)
        ov = {k: (lo, hi, init) for k, lo, hi, init in self._RAILS}
        self.spec = build_plugin("shell_authority_bus").to_plugin_spec(js_path=SHELL_AUTHORITY_JSFX)
        self._compiled = compile_torch_module(
            _build_shell_authority_fast_graph(),
            sr=self.sr,
            device=dev,
            rail_overrides=ov,
            u_eps=0.02,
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
                in_trim_db=0.0,
                attack_snap_db=round(float(p["attack_snap_db"].item()), 2),
                mud_freq_hz=450.0,
                mud_cut_db=round(float(p["mud_cut_db"].item()), 2),
                glue_thresh_db=-27.0,
                harm_drive=round(float(p["harm_drive"].item()), 2),
                body_190_db=round(float(p["body_190_db"].item()), 2),
                room_bloom_pct=0.0,
                par_blend_db=round(float(p["par_blend_db"].item()), 2),
                side_hi_trim_db=round(float(p["side_hi_trim_db"].item()), 2),
                quiet_guard_db=-34.0,
                out_trim_db=0.0,
            )

    def to_recipe_op(self, track: int, custom_name: str = "AMX:shell_authority") -> dict[str, Any]:
        return {
            "op": "insert_jsfx",
            "track": int(track),
            "js_path": SHELL_AUTHORITY_JSFX,
            "sliders": self.to_sliders(),
            "custom_name": custom_name,
        }


class DiffLFOStabilizer(_BoundedParamModule):
    """Thin `CompiledDspModule` wrapper for `alchemist/sub_lfo_stabilizer` with pumping-ratio gate."""

    _RAILS: tuple[tuple[str, float, float, float], ...] = DSP_PLUGIN_SPECS[
        LFO_STABILIZER_JSFX
    ].to_rails(
        (
            "xo_fc_hz",
            "sub_mono_pct",
            "stab_amt_pct",
            "max_up_db",
            "max_dn_db",
            "sub_trim_db",
            "hi_byp_db",
        ),
        overrides={
            "xo_fc_hz": (140.0, 240.0, 175.0),
            "sub_trim_db": (-4.0, 4.0, 0.0),
            "hi_byp_db": (-28.0, -10.0, -19.0),
        },
    )

    def __init__(
        self,
        sr: int = SR_DEFAULT,
        *,
        pumping_thresh: float = LFO_PUMPING_RATIO_THRESH,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.pumping_thresh = float(pumping_thresh)
        dev = torch.device(device)
        ov = {k: (lo, hi, init) for k, lo, hi, init in self._RAILS}
        self._compiled = compile_torch_module(
            build_plugin("sub_lfo_stabilizer"),
            sr=self.sr,
            device=dev,
            rail_overrides=ov,
            fixed_params={
                "hpf_hz": 0.0,
                "lpf_hz": 22000.0,
                "out_gain_db": 0.0,
                "deadband_db": 0.2,
                "sub_dom_gate_db": 1.0,
                "loud_boost_db": 0.0,
            },
            u_eps=0.02,
        )
        self.spec = self._compiled.spec
        self.keys = self._compiled.keys
        self.register_buffer("lo", self._compiled.lo)
        self.register_buffer("hi", self._compiled.hi)
        self.raw_u = self._compiled.raw_u

    def decode(self) -> dict[str, torch.Tensor]:
        return self._compiled.decode()

    def should_activate(
        self, x: torch.Tensor | np.ndarray, *, pumping_ratio: float | None = None
    ) -> tuple[bool, float]:
        ratio = (
            float(pumping_ratio)
            if pumping_ratio is not None
            else measure_stem_lfo_pumping_ratio(x, sr=self.sr)
        )
        return bool(ratio > self.pumping_thresh), ratio

    def forward(
        self,
        x: torch.Tensor,
        *,
        pumping_ratio: float | None = None,
        force_active: bool = False,
    ) -> torch.Tensor:
        if not force_active:
            active, _ = self.should_activate(x, pumping_ratio=pumping_ratio)
            if not active:
                return x
        return self._compiled(x)

    def to_sliders(self) -> list[float]:
        return self._compiled.to_sliders()

    def to_recipe_op(self, track: int, custom_name: str = "AMX:lfo_stabilizer") -> dict[str, Any]:
        return {
            "op": "insert_jsfx",
            "track": int(track),
            "js_path": LFO_STABILIZER_JSFX,
            "sliders": self.to_sliders(),
            "custom_name": custom_name,
        }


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
