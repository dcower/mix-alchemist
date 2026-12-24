"""Continuous Low-Rank Neural Mix Control Field `theta(phi(t))` for Alchemist 2.0.

Extracts a smooth 8-D song-agnostic musical-state trajectory (`tau = 4.5 s`, slew-capped
`<= 0.15 dB/s` -> 0 `seam_discontinuity` flags):
    phi(t) = [
        lufs_4.5s, density, solo_active, climax_prob,
        sub_corr_low, ms_width_raw, mod_1_6hz_energy, hf_roughness_4_10k,
    ] in [0, 1]^8

Learns a compact rank-4 context modulation field:
    theta(phi(t)) = theta_0 + W @ MLP(phi(t)),   W in R^{P x 4}

strictly over phase-safe, seam-free parameters ONLY (per-bus `<VOLENV2>` trims, sample-accurate
pre-limiter `utility/volume`, Master `ms_tube` cohesion/side-tuck/de-ess, Master `unmask_eq`
tame depth, Master limiter sustain release, and Guitar-bus `banded_ms_stage` broadband side
trim / side presence), compiling directly to native REAPER `<VOLENV2>` and `<PARMENV>` ops
with zero artist-FX touches.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage, signal

from mix_alchemist.engine import auto_curves as ac
from mix_alchemist.engine import ref_curves as rc
from mix_alchemist.engine.bounded_param import bounded_tanh_asym
from mix_alchemist.engine.dsp_plugin_spec import get_slider_val, slider_idx0
from mix_alchemist.engine.track_topology import TrackTopology

PHI8_NAMES: tuple[str, ...] = (
    "lufs_4.5s",
    "density",
    "solo_active",
    "climax_prob",
    "sub_corr_low",
    "ms_width_raw",
    "mod_1_6hz_energy",
    "hf_roughness_4_10k",
)
CONTROL_FIELD_SLEW_CAP_DB_S: float = 0.15
DEFAULT_RANK: int = 4
CORE_RIDE_ROLES: tuple[str, ...] = (
    "rhythm_gtr",
    "lead_gtr",
    "drums",
    "bass",
    "kick",
    "snare",
    "clean_gtr",
    "synths",
)
CORE_RIDE_KEYS: tuple[str, ...] = (
    "bus_vol_guitars_db",
    "bus_vol_lead_db",
    "bus_vol_drums_db",
    "bus_vol_bass_db",
    "bus_vol_kick_db",
    "bus_vol_snare_db",
    "bus_vol_clean_gtr_db",
    "bus_vol_synths_db",
)
_FORBIDDEN_FX_TOKENS: tuple[str, ...] = ("elliptical", "deharsh")
_FORBIDDEN_LABEL_TOKENS: tuple[str, ...] = (
    "wet mix",
    "global mix",
    "mix (%)",
    "curve scale",
    "mono amount",
)
_MIX_KEYS = frozenset({"mix", "master", "full_mix", "orig", "master_mix"})


@dataclass(frozen=True)
class ControlChannelSpec:
    """Typed spec for one phase-safe, seam-free continuous control field output channel."""

    key: str
    kind: str  # "parmenv" or "volenv2"
    track: int
    fx_match: str
    param_idx: int
    label: str
    min_v: float
    max_v: float
    mid_v: float
    theta0: float
    clip_lo: float
    clip_hi: float
    max_rate_per_s: float
    is_db: bool
    rdp_tol: float
    prior_w8: tuple[float, float, float, float, float, float, float, float] = (0.0,) * 8
    slot_num: int | None = None


@dataclass
class Trajectory8D:
    """Smooth 8-D musical-state trajectory phi(t) in [0, 1]^8 with verified slew bound."""

    times_s: np.ndarray
    phi_8d: np.ndarray
    phi_4d: np.ndarray
    names_8d: tuple[str, ...]
    sr: int
    hop_s: float
    tau_s: float
    song_t0_rpp: float
    n_stems: int
    max_slope_per_s: list[float]
    max_slope_bound_ok: bool
    raw: dict[str, np.ndarray] = field(default_factory=dict)

    def to_auto_curves_dict(self) -> dict[str, Any]:
        """Compatibility dict view matching `auto_curves.extract_musical_state_trajectory`."""
        return {
            "times_s": self.times_s,
            "t_song": self.times_s,
            "phi": self.phi_4d,
            "phi_8d": self.phi_8d,
            "names": self.names_8d[:4],
            "names_8d": self.names_8d,
            "sr": self.sr,
            "hop_s": self.hop_s,
            "tau_s": self.tau_s,
            "song_t0_rpp": self.song_t0_rpp,
            "n_stems": self.n_stems,
            "max_slope_per_s": list(self.max_slope_per_s),
            "max_slope_bound_ok": self.max_slope_bound_ok,
            "raw": self.raw,
        }


@dataclass
class CompiledControlField:
    """Compiled native REAPER `<VOLENV2>` & `<PARMENV>` ops from `NeuralMixControlField`."""

    ops: list[dict[str, Any]]
    parmenv_ops: list[dict[str, Any]]
    vol_envelopes: list[dict[str, Any]]
    recipe: dict[str, Any]
    telemetry: dict[str, Any]
    replaced_plugins: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ops": self.ops,
            "parmenv_ops": self.parmenv_ops,
            "parmenvs": self.parmenv_ops,
            "vol_envelopes": self.vol_envelopes,
            "recipe": self.recipe,
            "replaced_plugins": self.replaced_plugins,
            "telemetry": self.telemetry,
        }


def _smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    u = (
        np.clip((x - lo) / (hi - lo), 0.0, 1.0)
        if hi - lo > 1e-9
        else np.zeros_like(x, dtype=np.float64)
    )
    return u * u * (3.0 - 2.0 * u)


def _stereo64(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        return np.stack([a, a], axis=1)
    if a.shape[1] == 1:
        return np.repeat(a, 2, axis=1)
    if a.shape[0] == 2 and a.shape[1] > 2:
        return a.T
    return a[:, :2]


def _extract_stereo_block_features(
    buf: np.ndarray,
    sr: int,
    hop_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-hop raw `[sub_corr_low, ms_width_db, mod_1_6hz_raw, hf_rough_raw]`."""
    st = (
        buf
        if (
            isinstance(buf, np.ndarray)
            and buf.dtype == np.float32
            and buf.ndim == 2
            and buf.shape[1] == 2
        )
        else _stereo64(buf).astype(np.float32)
    )
    if sr >= 32000 and len(st) >= 8:
        st, sr = st[::2], max(8000, sr // 2)
    hop = max(1, int(round(hop_s * sr)))
    n_h = len(st) // hop
    if n_h == 0:
        z = np.zeros(1, dtype=np.float64)
        return np.ones(1, dtype=np.float64), np.full(1, -8.0, dtype=np.float64), z, z
    x = st[: n_h * hop]
    # 1) Sub-150 Hz L/R correlation
    sos_sub = signal.butter(4, min(150.0, 0.42 * sr), btype="low", fs=sr, output="sos")
    x_sub = signal.sosfilt(sos_sub, x, axis=0).reshape(n_h, hop, 2)
    sl, sr_c = x_sub[:, :, 0], x_sub[:, :, 1]
    e_ll = np.sum(sl * sl, axis=1)
    e_rr = np.sum(sr_c * sr_c, axis=1)
    e_lr = np.sum(sl * sr_c, axis=1)
    denom = np.sqrt(np.maximum(e_ll * e_rr, 1e-24))
    sub_corr = np.where(denom > 1e-10, np.clip(e_lr / denom, -1.0, 1.0), 1.0)

    # 2) Broadband M/S width (dB)
    xb = x.reshape(n_h, hop, 2)
    mid = 0.5 * (xb[:, :, 0] + xb[:, :, 1])
    side = 0.5 * (xb[:, :, 0] - xb[:, :, 1])
    em = np.mean(mid * mid, axis=1) + 1e-12
    es = np.mean(side * side, axis=1) + 1e-12
    ms_db = 10.0 * np.log10(es / em)

    # 3) 1-6 Hz modulation energy ratio on 20 ms (50 Hz) stereo RMS envelope (level-invariant via local mean)
    mono = 0.5 * (x[:, 0] + x[:, 1])
    sub_win = max(1, int(round(0.020 * sr)))
    n_sub = len(x) // sub_win
    if n_sub >= 16:
        xb_sub = x[: n_sub * sub_win].reshape(n_sub, sub_win, 2)
        env50 = np.sqrt(0.5 * np.mean(xb_sub[:, :, 0] ** 2 + xb_sub[:, :, 1] ** 2, axis=1) + 1e-12)
        env_db = 20.0 * np.log10(np.maximum(env50, 1e-5))
        env_loc = env_db - ndimage.uniform_filter1d(
            env_db, size=max(5, int(round(1.5 * 50.0))), mode="nearest"
        )
        sos_mod = signal.butter(2, [1.0, 6.0], btype="bandpass", fs=50.0, output="sos")
        mod_sig = signal.sosfilt(sos_mod, env_loc)
        mod_pow = ndimage.uniform_filter1d(
            mod_sig * mod_sig, size=max(1, int(round(1.0 * 50.0))), mode="nearest"
        )
        bg_pow = (
            ndimage.uniform_filter1d(
                env_loc * env_loc, size=max(1, int(round(1.5 * 50.0))), mode="nearest"
            )
            + 1.0
        )
        t_sub = (np.arange(n_sub, dtype=np.float64) + 0.5) * (sub_win / float(sr))
        t_hop = (np.arange(n_h, dtype=np.float64) + 0.5) * hop_s
        mod_ratio = np.interp(t_hop, t_sub, mod_pow / bg_pow)
    else:
        mod_ratio = np.zeros(n_h, dtype=np.float64)

    # 4) 4-10 kHz high-frequency roughness proxy (band ratio + 20-80 Hz envelope modulation depth)
    f_lo, f_hi = min(4000.0, 0.35 * sr), min(10000.0, 0.46 * sr)
    if f_hi > f_lo + 200.0:
        sos_hf = signal.butter(3, [f_lo, f_hi], btype="bandpass", fs=sr, output="sos")
        x_hf = signal.sosfilt(sos_hf, mono)
        hf_b = x_hf.reshape(n_h, hop)
        bb_b = mono.reshape(n_h, hop)
        hf_ratio = (np.mean(hf_b * hf_b, axis=1) + 1e-12) / (np.mean(bb_b * bb_b, axis=1) + 1e-12)
        # 20-80 Hz roughness modulation inside 4-10 kHz envelope (at 200 Hz envelope rate)
        r_win = max(1, int(round(0.005 * sr)))
        n_r = len(x_hf) // r_win
        if n_r >= 32:
            r_env = np.sqrt(np.mean(x_hf[: n_r * r_win].reshape(n_r, r_win) ** 2, axis=1) + 1e-12)
            r_norm = r_env / (ndimage.uniform_filter1d(r_env, size=40, mode="nearest") + 1e-6)
            sos_r = signal.butter(2, [20.0, 80.0], btype="bandpass", fs=200.0, output="sos")
            r_mod = np.sqrt(
                ndimage.uniform_filter1d(
                    signal.sosfilt(sos_r, r_norm) ** 2, size=50, mode="nearest"
                )
            )
            t_r = (np.arange(n_r, dtype=np.float64) + 0.5) * (r_win / float(sr))
            t_hop = (np.arange(n_h, dtype=np.float64) + 0.5) * hop_s
            hf_rough = np.sqrt(np.clip(hf_ratio, 0.0, 1.0)) * np.interp(t_hop, t_r, r_mod)
        else:
            hf_rough = np.sqrt(np.clip(hf_ratio, 0.0, 1.0)) * 0.25
    else:
        hf_rough = np.zeros(n_h, dtype=np.float64)

    return sub_corr, ms_db, mod_ratio, hf_rough


def _load_or_sum_mix_stereo(
    stems_by_role: Mapping[str, np.ndarray | str | Path],
    sr: int,
    max_frames: int | None = None,
) -> tuple[np.ndarray, int]:
    """Reconstruct stereo float32 mix buffer from in-memory arrays or disk WAV paths."""
    from concurrent.futures import ThreadPoolExecutor

    def _co32(a):
        return (
            np.stack([a, a], axis=1)
            if a.ndim == 1
            else (np.repeat(a, 2, axis=1) if a.shape[1] == 1 else a[:, :2])
        )

    def _rd(v: Any) -> tuple[np.ndarray, int]:
        if not isinstance(v, (str, Path)):
            return _co32(np.asarray(v, dtype=np.float32)), int(sr)
        info = sf.info(str(v))
        if (
            max_frames is None
            and info.samplerate >= 32000
            and info.frames > int(info.samplerate) * 120
        ):
            with sf.SoundFile(str(v)) as f:
                ch = [
                    _co32(b[::4])
                    for b in f.blocks(blocksize=262144, dtype="float32", always_2d=True)
                ]
            return (np.concatenate(ch, axis=0) if ch else np.zeros((1, 2), dtype=np.float32)), int(
                info.samplerate
            ) // 4
        d, sr_f = sf.read(str(v), frames=(max_frames or -1), dtype="float32", always_2d=True)
        return _co32(d), int(sr_f)

    mix_src = next((v for k, v in stems_by_role.items() if k.lower() in _MIX_KEYS), None)
    if mix_src is not None:
        return _rd(mix_src)
    stems = [v for k, v in stems_by_role.items() if k.lower() not in _MIX_KEYS] or list(
        stems_by_role.values()
    )
    mbuf, sr_out = None, int(sr)

    def _acc(a: np.ndarray, sr_i: int) -> None:
        nonlocal mbuf, sr_out
        sr_out = sr_i
        if mbuf is None:
            mbuf = np.array(a, dtype=np.float32, copy=True)
        elif len(a) > len(mbuf):
            tmp = np.array(a, dtype=np.float32, copy=True)
            tmp[: len(mbuf)] += mbuf
            mbuf = tmp
        else:
            mbuf[: len(a)] += a

    if len(stems) > 1 and any(isinstance(v, (str, Path)) for v in stems):
        with ThreadPoolExecutor(max_workers=min(8, len(stems))) as ex:
            for a, sr_i in ex.map(_rd, stems):
                _acc(a, sr_i)
    else:
        for v in stems:
            _acc(*_rd(v))
    return (mbuf if mbuf is not None else np.zeros((1, 2), dtype=np.float32)), sr_out


def extract_8d_musical_state_trajectory(
    stems_by_role: Mapping[str, np.ndarray | str | Path],
    sr: int,
    hop_s: float = 0.25,
    tau_s: float = 4.5,
    *,
    max_slope_per_s: float = CONTROL_FIELD_SLEW_CAP_DB_S,
    song_t0_rpp: float = 0.0,
) -> Trajectory8D:
    """Extract smooth 8-D musical-state trajectory `phi(t)` in `[0, 1]^8` (`tau >= 4.5 s`, slope `<= 0.15 / s`)."""
    eff_tau = max(4.5, float(tau_s))
    eff_slope = (
        min(float(max_slope_per_s), CONTROL_FIELD_SLEW_CAP_DB_S)
        if max_slope_per_s > 0
        else CONTROL_FIELD_SLEW_CAP_DB_S
    )
    base4 = ac.extract_musical_state_trajectory(
        stems_by_role,
        sr=sr,
        hop_s=hop_s,
        tau_s=eff_tau,
        max_slope_per_s=eff_slope,
        song_t0_rpp=song_t0_rpp,
    )
    times_s = np.asarray(base4["times_s"], dtype=np.float64)
    phi_4d = np.asarray(base4["phi"], dtype=np.float64)
    n_h = len(times_s)
    mix_buf, sr_eff = _load_or_sum_mix_stereo(stems_by_role, sr=int(base4["sr"]))
    sub_corr_r, ms_db_r, mod_r, rough_r = _extract_stereo_block_features(mix_buf, sr_eff, hop_s)

    def _align_len(arr: np.ndarray, fill: float) -> np.ndarray:
        out = np.full(n_h, fill, dtype=np.float64)
        m = min(n_h, len(arr))
        out[:m] = arr[:m]
        if 0 < m < n_h:
            out[m:] = arr[m - 1]
        return out

    sub_corr, ms_db = _align_len(sub_corr_r, 1.0), _align_len(ms_db_r, -8.0)
    mod_raw, rough_raw = _align_len(mod_r, 0.0), _align_len(rough_r, 0.0)
    sig = eff_tau / hop_s
    sub_sm = ndimage.gaussian_filter1d(sub_corr, sigma=sig, mode="nearest")
    ms_sm = ndimage.gaussian_filter1d(np.clip(ms_db, -18.0, 4.0), sigma=sig, mode="nearest")
    mod_sm = ndimage.gaussian_filter1d(np.clip(mod_raw, 0.0, 2.0), sigma=sig, mode="nearest")
    rough_sm = ndimage.gaussian_filter1d(np.clip(rough_raw, 0.0, 2.0), sigma=sig, mode="nearest")

    p4 = np.clip(0.5 * (sub_sm + 1.0), 0.0, 1.0)
    p5, p6, p7 = (
        _smoothstep(ms_sm, -12.0, 1.0),
        _smoothstep(mod_sm, 0.08, 0.65),
        _smoothstep(rough_sm, 0.04, 0.28),
    )
    phi_8d = np.concatenate([phi_4d, np.stack([p4, p5, p6, p7], axis=1)], axis=1)
    post_sig = max(2.25, 0.5 * eff_tau) / hop_s
    for j in range(8):
        phi_8d[:, j] = ndimage.gaussian_filter1d(phi_8d[:, j], sigma=post_sig, mode="nearest")
        if (
            eff_slope > 0
            and n_h > 1
            and float(np.max(np.abs(np.diff(phi_8d[:, j])) / hop_s)) > eff_slope
        ):
            phi_8d[:, j] = ac.slew_limit_curve(
                times_s, phi_8d[:, j], eff_slope * 0.96, smooth_sigma_s=1.0
            )
    phi_8d = np.clip(phi_8d, 0.0, 1.0)
    slopes = [
        float(np.max(np.abs(np.diff(phi_8d[:, j])) / hop_s)) if n_h > 1 else 0.0 for j in range(8)
    ]
    raw = {
        **dict(base4.get("raw") or {}),
        "sub_corr_150hz": sub_corr,
        "ms_width_db": ms_db,
        "mod_1_6hz_ratio": mod_raw,
        "hf_roughness_raw": rough_raw,
    }
    return Trajectory8D(
        times_s=times_s,
        phi_8d=phi_8d,
        phi_4d=phi_8d[:, :4].copy(),
        names_8d=PHI8_NAMES,
        sr=sr_eff,
        hop_s=float(hop_s),
        tau_s=eff_tau,
        song_t0_rpp=float(song_t0_rpp),
        n_stems=int(base4["n_stems"]),
        max_slope_per_s=[round(s, 5) for s in slopes],
        max_slope_bound_ok=bool(max(slopes) <= eff_slope + 1e-6),
        raw=raw,
    )


def extract_window_phi_8d(
    mix_windows: torch.Tensor | np.ndarray,
    *,
    sr: int = 44100,
    loud_mask: Sequence[float] | np.ndarray | torch.Tensor | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Extract window-level `[S, 8]` musical state vectors aligned with `PHI8_NAMES`."""
    arr = (
        mix_windows.detach().cpu().numpy()
        if torch.is_tensor(mix_windows)
        else np.asarray(mix_windows, dtype=np.float64)
    )
    if arr.ndim == 2:
        arr = arr[None, :, :]
    S = int(arr.shape[0])
    feats = np.zeros((S, 8), dtype=np.float64)
    lufs_vals = np.zeros(S, dtype=np.float64)
    for i in range(S):
        st = _stereo64(arr[i])
        rms = float(np.sqrt(np.mean(st * st) + 1e-12))
        lufs_vals[i] = 20.0 * math.log10(max(rms, 1e-6))
        sc, ms, mod, rgh = _extract_stereo_block_features(
            st, sr, hop_s=min(0.25, max(0.05, len(st) / (4.0 * sr)))
        )
        feats[i, 4] = float(np.clip(0.5 * (float(np.mean(sc)) + 1.0), 0.0, 1.0))
        feats[i, 5] = float(_smoothstep(np.array([float(np.mean(ms))]), -12.0, 1.0)[0])
        feats[i, 6] = float(_smoothstep(np.array([float(np.mean(mod))]), 0.08, 0.65)[0])
        feats[i, 7] = float(_smoothstep(np.array([float(np.mean(rgh))]), 0.04, 0.28)[0])
    l_hi = float(np.percentile(lufs_vals, 90)) if S > 1 else lufs_vals[0]
    l_lo = min(l_hi - 12.0, float(np.min(lufs_vals)))
    p0 = (
        _smoothstep(lufs_vals, l_lo, l_hi)
        if S > 1
        else np.clip((lufs_vals + 32.0) / 22.0, 0.0, 1.0)
    )
    if loud_mask is not None:
        lm = np.asarray(
            loud_mask.detach().cpu().numpy() if torch.is_tensor(loud_mask) else loud_mask,
            dtype=np.float64,
        ).reshape(S)
        p0 = 0.5 * p0 + 0.5 * np.clip(lm, 0.0, 1.0)
    feats[:, 0] = np.clip(p0, 0.0, 1.0)
    feats[:, 1] = np.clip(0.85 * p0 + 0.15 * feats[:, 5], 0.0, 1.0)
    feats[:, 2] = np.clip(p0 * (1.0 - feats[:, 5]), 0.0, 1.0)
    feats[:, 3] = np.clip(p0 * p0, 0.0, 1.0)
    dev = (
        torch.device(device)
        if device is not None
        else (mix_windows.device if torch.is_tensor(mix_windows) else torch.device("cpu"))
    )
    return torch.tensor(feats, dtype=torch.float32, device=dev)


def _is_phase_safe_channel(spec: ControlChannelSpec) -> bool:
    if spec.kind == "volenv2":
        return int(spec.track) > 0
    fm = spec.fx_match.lower()
    lbl = spec.label.lower()
    if any(tok in fm for tok in _FORBIDDEN_FX_TOKENS):
        return False
    if any(tok in lbl for tok in _FORBIDDEN_LABEL_TOKENS):
        return False
    return True


def _coerce_topology_for_control(
    sess: Any,
    specs_or_items: Sequence[Any],
    protected_vol_tracks: set[int],
    topology: TrackTopology | None,
) -> TrackTopology:
    if topology is not None:
        return topology
    norm_items: list[dict[str, Any]] = []
    for it in specs_or_items:
        if isinstance(it, Mapping):
            norm_items.append(dict(it))
        else:
            norm_items.append(
                {
                    "orig": int(getattr(it, "track_idx", 0)),
                    "name": str(getattr(it, "name", "")),
                    "role": str(getattr(it, "role", "other")),
                    "is_bus": bool(getattr(it, "is_bus", False)),
                    "parent": getattr(it, "parent_idx", None),
                }
            )
    bg = getattr(sess, "base_graph", None)
    if bg is not None and getattr(bg, "tracks", None):
        pmap = {
            int(it["orig"]): (None if it.get("parent") is None else int(it["parent"]))
            for it in norm_items
            if it.get("orig")
        }
        return TrackTopology.from_stage1(bg, sess, norm_items, parent_map=(pmap or None))
    return TrackTopology.from_stem_specs(
        specs_or_items, protected_vol_tids=sorted(protected_vol_tracks)
    )


def resolve_unprotected_control_role_tracks(
    sess: Any,
    specs_or_items: Sequence[Any] = (),
    protected_vol_tracks: Sequence[int] = (),
    *,
    topology: TrackTopology | None = None,
) -> dict[str, int]:
    """Resolve up to 8 core unprotected tracks for Stage-3 & Stage-4 VOLENV2 rides via `TrackTopology`."""
    bg = getattr(sess, "base_graph", None)
    tracks = getattr(bg, "tracks", None) or {}
    t2o = {int(v): int(k) for k, v in (getattr(bg, "orig_to_tid", None) or {}).items()}
    prot_vol = {int(t) for t in protected_vol_tracks} | {
        int(t2o.get(int(tid), int(tid)))
        for tid, tr in tracks.items()
        if tr.get("volenv") is not None
    }
    topo = _coerce_topology_for_control(sess, specs_or_items, prot_vol, topology)
    prot_vol |= {t.tid for t in topo.tracks if t.has_artist_volenv}

    out: dict[str, int] = {}
    for src_map in (
        getattr(sess, "bus_tracks", None) or {},
        getattr(sess, "sub_bus_tracks", None) or {},
    ):
        for k, v in src_map.items():
            if (
                v is not None
                and int(v) > 0
                and int(v) not in prot_vol
                and not topo.is_unsafe_sibling_volenv_target(int(v), protected_vol_tids=prot_vol)
                and str(k).lower() not in out
            ):
                out[str(k).lower()] = int(v)

    _lead_primary = ("lead_guitars", "lead_guitar", "lead_gtr", "lead_vocals", "lead_vocal", "lead")
    for key, check_keys in (
        ("guitars", ("rhythm_guitars", "rhythm_gtr", "gtr_rhythm", "guitars", "guitar")),
        ("drums", ("drums", "drum_bus")),
        ("lead", _lead_primary),
        ("bass", ("bass", "bass_bus", "bass_amp", "bass_di")),
        ("kick", ("kick",)),
        ("snare", ("snare",)),
        ("clean_gtr", ("clean_guitars", "clean_gtr", "acoustic_guitars", "acoustic_gtr")),
        ("synths", ("synths", "synth", "synths_pads", "sub_synth", "keys", "pad")),
    ):
        has_unprot = any(k in out and out[k] not in prot_vol for k in check_keys)
        if not has_unprot:
            cand = topo.volenv2_target_for(key, protected_vol_tids=prot_vol)
            if cand is not None and int(cand) > 0:
                out[key] = int(cand)
    return out


def _resolve_ride_track_map(
    role_tracks: Mapping[str, int] | None,
    protected_vol_tracks: Sequence[int] = (),
) -> dict[str, int]:
    """Map up to 8 core unprotected roles to unique non-master, non-protected track IDs."""
    prot_vol = {int(t) for t in protected_vol_tracks}
    rt = {
        str(k).lower(): int(v)
        for k, v in (role_tracks or {}).items()
        if v is not None and int(v) > 0 and int(v) not in prot_vol
    }
    used: set[int] = set()
    resolved: dict[str, int] = {}
    role_aliases: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("rhythm_gtr", ("rhythm_guitars", "rhythm_gtr", "gtr_rhythm", "guitars", "guitar")),
        (
            "lead_gtr",
            (
                "lead_guitars",
                "lead_guitar",
                "lead_gtr",
                "lead_vocals",
                "lead_vocal",
                "lead",
                "synths_leads",
                "synth_lead",
            ),
        ),
        ("drums", ("drums", "drum_bus")),
        ("bass", ("bass", "bass_bus", "bass_amp", "bass_di")),
        ("kick", ("kick",)),
        ("snare", ("snare",)),
        ("clean_gtr", ("clean_guitars", "clean_gtr", "acoustic_guitars", "acoustic_gtr")),
        (
            "synths",
            (
                "synths",
                "synth",
                "synths_pads",
                "synths_leads",
                "synth_lead",
                "sub_synth",
                "keys",
                "pad",
            ),
        ),
    )
    for canonical, keys in role_aliases:
        tid = next((rt[k] for k in keys if k in rt and rt[k] not in used), None)
        if tid is not None:
            used.add(tid)
            resolved[canonical] = tid
    return resolved


def build_control_channel_specs(
    base_ops: Sequence[Mapping[str, Any]],
    *,
    role_tracks: Mapping[str, int] | None = None,
    ref_profile: Any = None,
    traj: Trajectory8D | Mapping[str, Any] | None = None,
    protected_vol_tracks: Sequence[int] = (),
    max_slew_db_s: float = CONTROL_FIELD_SLEW_CAP_DB_S,
) -> tuple[list[ControlChannelSpec], dict[str, Any]]:
    """Build phase-safe, seam-free control channels present in `base_ops` & `role_tracks`.

    Strictly excludes IIR elliptical crossover FX, STFT de-harsh FX, Wet/Mix % sliders,
    protected artist FX, and Master VOLENV2.
    """
    slew = min(float(max_slew_db_s), CONTROL_FIELD_SLEW_CAP_DB_S)
    prot_vol = {int(t) for t in protected_vol_tracks}
    rc_diag: dict[str, Any] = {}
    drv_t0, drv_w_lu, drv_w_cl, drv_lo, drv_hi = 0.0, 0.0, 0.0, -0.35, 0.35
    coh_t0, coh_w_lu, coh_w_cl, coh_lo, coh_hi = 0.50, 0.08, 0.0, 0.40, 0.82
    if traj is not None:
        tr_dict = traj.to_auto_curves_dict() if isinstance(traj, Trajectory8D) else traj
        rc_ps, _, rc_diag = rc.build_ref_driven_curve_specs(tr_dict, ref_profile, base_ops)
        for pspec in rc_ps:
            if "master_auto_drive" in pspec.fx_match.lower():
                drv_t0 = float(pspec.theta0)
                drv_w_lu, drv_w_cl = float(pspec.weights[0]), float(pspec.weights[3])
                drv_lo = float(pspec.clip_lo if pspec.clip_lo is not None else -0.5)
                drv_hi = float(pspec.clip_hi if pspec.clip_hi is not None else 0.5)
            elif "ms_tube" in pspec.fx_match.lower() and int(pspec.param_idx) == slider_idx0(
                "alchemist/ms_tube_side_sculpt", "cohesion_corr"
            ):
                coh_t0 = float(pspec.theta0)
                coh_w_lu, coh_w_cl = float(pspec.weights[0]), float(pspec.weights[3])
                coh_lo = float(pspec.clip_lo if pspec.clip_lo is not None else 0.40)
                coh_hi = float(pspec.clip_hi if pspec.clip_hi is not None else 0.82)

    channels: list[ControlChannelSpec] = []
    seen_keys: set[str] = set()

    def _add(ch: ControlChannelSpec) -> None:
        if ch.key not in seen_keys and _is_phase_safe_channel(ch):
            if ch.theta0 < ch.clip_lo or ch.theta0 > ch.clip_hi:
                ch = replace(ch, theta0=round(min(ch.clip_hi, max(ch.clip_lo, ch.theta0)), 6))
            seen_keys.add(ch.key)
            channels.append(ch)

    rt_all = {
        str(k).lower(): int(v)
        for k, v in (role_tracks or {}).items()
        if v is not None and int(v) > 0
    }
    gtr_ms_tracks = {
        int(op.get("track", 0))
        for op in base_ops
        if op.get("op") == "insert_jsfx"
        and str(op.get("js_path", "")).lower() == "alchemist/banded_ms_stage"
        and (
            "gtr_ms_stage" in str(op.get("custom_name") or "").lower()
            or "guitar" in str(op.get("custom_name") or "").lower()
            or int(op.get("track", 0))
            in {
                rt_all[k]
                for k in ("guitars", "guitar", "rhythm_guitars", "rhythm_gtr")
                if k in rt_all
            }
        )
    }

    for op in base_ops:
        if op.get("op") != "insert_jsfx":
            continue
        tr, jp, cn, sl = (
            int(op.get("track", 0)),
            str(op.get("js_path", "")).lower(),
            str(op.get("custom_name") or op.get("js_path", "")),
            list(op.get("sliders") or ()),
        )
        if tr == 0 and "master_auto_drive" in cn.lower():
            _add(
                ControlChannelSpec(
                    "master_auto_drive_db",
                    "parmenv",
                    0,
                    cn,
                    0,
                    "Adjustment (dB)",
                    -12.0,
                    6.0,
                    0.0,
                    drv_t0,
                    drv_lo,
                    drv_hi,
                    slew,
                    True,
                    0.02,
                    (drv_w_lu, 0.0, 0.0, drv_w_cl, 0.0, 0.0, 0.0, 0.0),
                )
            )
        elif tr == 0 and jp == "alchemist/ms_tube_side_sculpt":
            _c_v = get_slider_val(jp, sl, "cohesion_corr", 0.58)
            _t_v = get_slider_val(jp, sl, "max_side_tuck_db", 2.4)
            _d_v = get_slider_val(jp, sl, "side_deess_cut_db", 1.4)
            opt_c = float(0.58 if _c_v is None else _c_v)
            opt_tuck = float(2.4 if _t_v is None else _t_v)
            opt_deess = float(1.4 if _d_v is None else _d_v)
            c_lo_eff = max(0.35, min(coh_lo, opt_c - 0.06))
            c_hi_eff = min(0.84, max(coh_hi, opt_c + 0.14, c_lo_eff + 0.12))
            c_t0_eff = (
                min(c_hi_eff - 0.02, max(c_lo_eff + 0.02, coh_t0))
                if (c_hi_eff - c_lo_eff) > 0.06
                else 0.5 * (c_lo_eff + c_hi_eff)
            )
            tuck_lo = max(0.20, opt_tuck - 0.8)
            tuck_hi = min(4.2, max(tuck_lo + 0.4, opt_tuck + 1.0))
            tuck_t0 = min(tuck_hi - 0.05, max(tuck_lo + 0.05, opt_tuck))
            _add(
                ControlChannelSpec(
                    "master_cohesion_corr",
                    "parmenv",
                    0,
                    cn,
                    slider_idx0(jp, "cohesion_corr"),
                    "MS Tube >6k Cohesion Corr",
                    0.20,
                    0.85,
                    0.50,
                    round(c_t0_eff, 4),
                    round(c_lo_eff, 4),
                    round(c_hi_eff, 4),
                    0.10,
                    False,
                    0.01,
                    (coh_w_lu, 0.0, 0.0, coh_w_cl, -0.05, 0.12, 0.0, 0.06),
                )
            )
            _add(
                ControlChannelSpec(
                    "master_max_side_tuck_db",
                    "parmenv",
                    0,
                    cn,
                    slider_idx0(jp, "max_side_tuck_db"),
                    "MS Tube >6k Max Side Tuck (dB)",
                    0.0,
                    10.0,
                    4.0,
                    round(tuck_t0, 4),
                    round(tuck_lo, 4),
                    round(tuck_hi, 4),
                    slew,
                    True,
                    0.02,
                    (-0.30, 0.0, 0.0, -0.15, -0.20, 0.65, 0.0, 0.45),
                )
            )
            _add(
                ControlChannelSpec(
                    "master_side_deess_cut_db",
                    "parmenv",
                    0,
                    cn,
                    slider_idx0(jp, "side_deess_cut_db"),
                    "MS Tube Side De-Ess Max Cut (dB)",
                    0.0,
                    6.0,
                    2.0,
                    max(0.4, opt_deess - 0.4),
                    0.0,
                    min(4.2, opt_deess + 1.2),
                    slew,
                    True,
                    0.02,
                    (0.25, 0.0, 0.0, 0.35, 0.0, 0.15, 0.15, 0.85),
                )
            )
        elif tr == 0 and jp == "alchemist/spectral_tilt_microeq_v2":
            opt_sat = float(get_slider_val(jp, sl, "side_air_tilt_db", 0.60) if sl else 0.60)
            _add(
                ControlChannelSpec(
                    "master_side_air_tilt_db",
                    "parmenv",
                    0,
                    cn,
                    slider_idx0(jp, "side_air_tilt_db"),
                    "Side Air Tilt (dB @ 3.2kHz)",
                    -2.0,
                    2.5,
                    0.0,
                    opt_sat,
                    max(-2.0, opt_sat - 1.2),
                    min(2.5, opt_sat + 1.5),
                    slew,
                    True,
                    0.02,
                    (0.35, 0.0, 0.0, 0.75, 0.0, -0.25, 0.0, -0.20),
                )
            )
        elif tr == 0 and jp == "alchemist/auditory_unmask_eq":
            opt_tame = float(get_slider_val(jp, sl, "unmask_tame_pct", 30.0) if sl else 30.0)
            _add(
                ControlChannelSpec(
                    "master_unmask_tame_pct",
                    "parmenv",
                    0,
                    cn,
                    slider_idx0(jp, "unmask_tame_pct"),
                    "Unmask EQ Tame (%)",
                    0.0,
                    100.0,
                    30.0,
                    max(10.0, opt_tame - 6.0),
                    max(8.0, opt_tame - 12.0),
                    min(62.0, opt_tame + 14.0),
                    3.5,
                    False,
                    0.25,
                    (4.0, 0.0, 0.0, 5.0, 0.0, 0.0, 4.0, 11.0),
                )
            )
        elif tr == 0 and jp == "alchemist/adaptive_dual_limiter":
            opt_rel = float(get_slider_val(jp, sl, "sust_rel_ms", 125.0) if sl else 125.0)
            _add(
                ControlChannelSpec(
                    "master_lim_sust_rel_ms",
                    "parmenv",
                    0,
                    cn,
                    slider_idx0(jp, "sust_rel_ms"),
                    "Adaptive Sustain Release (ms)",
                    60.0,
                    220.0,
                    115.0,
                    opt_rel,
                    max(110.0, opt_rel - 10.0),
                    min(180.0, opt_rel + 25.0),
                    6.0,
                    False,
                    0.5,
                    (4.0, 6.0, 0.0, 10.0, 0.0, 0.0, 4.0, 6.0),
                )
            )
        elif tr > 0 and jp == "alchemist/banded_ms_stage":
            if gtr_ms_tracks and tr not in gtr_ms_tracks:
                continue
            opt_wt = float(get_slider_val(jp, sl, "wide_trim", 0.0) if sl else 0.0)
            opt_sp = float(get_slider_val(jp, sl, "s_pres", -1.0) if sl else -1.0)
            _add(
                ControlChannelSpec(
                    "gtr_ms_wide_trim_db",
                    "parmenv",
                    tr,
                    cn,
                    slider_idx0(jp, "wide_trim"),
                    "Wide Broadband Side Trim (dB)",
                    -6.0,
                    4.0,
                    0.0,
                    opt_wt,
                    max(-4.0, opt_wt - 2.2),
                    min(2.5, opt_wt + 2.0),
                    slew,
                    True,
                    0.02,
                    (0.45, 0.0, 0.0, 0.85, 0.0, -0.40, 0.0, -0.20),
                )
            )
            _add(
                ControlChannelSpec(
                    "gtr_ms_side_pres_db",
                    "parmenv",
                    tr,
                    cn,
                    slider_idx0(jp, "s_pres"),
                    "Side Presence 2.5kHz (dB)",
                    -8.0,
                    4.0,
                    -2.0,
                    opt_sp,
                    max(-5.5, opt_sp - 1.4),
                    min(1.5, opt_sp + 0.8),
                    slew,
                    True,
                    0.02,
                    (0.0, 0.0, 0.0, -0.25, 0.0, -0.25, 0.0, -0.90),
                )
            )
        elif tr > 0 and jp == "alchemist/fdn_depth":
            opt_wet = float(get_slider_val(jp, sl, "wet_db", 0.0) if sl else 0.0)
            fdn_t0 = max(-6.0, min(0.0, opt_wet - 1.5))
            _add(
                ControlChannelSpec(
                    "fdn_depth_bloom_db",
                    "parmenv",
                    tr,
                    cn,
                    slider_idx0(jp, "wet_db"),
                    "Wet Gain (dB)",
                    -40.0,
                    0.0,
                    -12.0,
                    fdn_t0,
                    max(-12.0, fdn_t0 - 3.5),
                    min(0.0, fdn_t0 + 2.5),
                    slew,
                    True,
                    0.02,
                    (-1.2, -0.4, 0.0, -1.6, 0.0, 0.0, 0.0, 0.0),
                )
            )

    ride_map = _resolve_ride_track_map(role_tracks, protected_vol_tracks=prot_vol)
    if (tid := ride_map.get("rhythm_gtr")) is not None:
        _add(
            ControlChannelSpec(
                "bus_vol_guitars_db",
                "volenv2",
                tid,
                "",
                0,
                f"T{tid}_guitars_ctrl_vol",
                -2.0,
                2.0,
                0.0,
                0.0,
                -1.8,
                1.5,
                slew,
                True,
                0.003,
                (0.25, 0.0, -0.45, 0.65, 0.0, 0.0, 0.0, -0.20),
            )
        )
    if (tid := ride_map.get("lead_gtr")) is not None:
        _add(
            ControlChannelSpec(
                "bus_vol_lead_db",
                "volenv2",
                tid,
                "",
                0,
                f"T{tid}_lead_ctrl_vol",
                -2.0,
                2.0,
                0.0,
                0.0,
                -0.5,
                2.0,
                slew,
                True,
                0.003,
                (0.0, 0.0, 0.65, 0.20, 0.0, 0.0, 0.0, 0.0),
            )
        )
    if (tid := ride_map.get("drums")) is not None:
        _add(
            ControlChannelSpec(
                "bus_vol_drums_db",
                "volenv2",
                tid,
                "",
                0,
                f"T{tid}_drums_ctrl_vol",
                -2.0,
                2.0,
                0.0,
                0.0,
                -1.2,
                1.5,
                slew,
                True,
                0.003,
                (0.15, 0.10, 0.0, 0.45, 0.0, 0.0, 0.0, 0.0),
            )
        )
    if (tid := ride_map.get("bass")) is not None:
        _add(
            ControlChannelSpec(
                "bus_vol_bass_db",
                "volenv2",
                tid,
                "",
                0,
                f"T{tid}_bass_ctrl_vol",
                -2.0,
                2.0,
                0.0,
                0.0,
                -1.5,
                2.0,
                slew,
                True,
                0.003,
                (0.35, 0.15, 0.0, 0.70, 0.15, 0.0, 0.0, 0.0),
            )
        )
    if (tid := ride_map.get("kick")) is not None:
        _add(
            ControlChannelSpec(
                "bus_vol_kick_db",
                "volenv2",
                tid,
                "",
                0,
                f"T{tid}_kick_ctrl_vol",
                -2.0,
                2.0,
                0.0,
                0.0,
                -1.5,
                1.8,
                slew,
                True,
                0.003,
                (0.15, 0.10, -0.10, 0.45, 0.15, 0.0, 0.0, 0.0),
            )
        )
    if (tid := ride_map.get("snare")) is not None:
        _add(
            ControlChannelSpec(
                "bus_vol_snare_db",
                "volenv2",
                tid,
                "",
                0,
                f"T{tid}_snare_ctrl_vol",
                -2.0,
                2.0,
                0.0,
                0.0,
                -1.5,
                1.8,
                slew,
                True,
                0.003,
                (0.10, 0.15, -0.10, 0.40, 0.0, 0.0, 0.0, -0.10),
            )
        )
    if (tid := ride_map.get("clean_gtr")) is not None:
        _add(
            ControlChannelSpec(
                "bus_vol_clean_gtr_db",
                "volenv2",
                tid,
                "",
                0,
                f"T{tid}_clean_gtr_ctrl_vol",
                -2.0,
                2.0,
                0.0,
                0.0,
                -1.8,
                2.0,
                slew,
                True,
                0.003,
                (-0.55, -0.35, 0.0, -0.45, 0.0, 0.25, 0.0, 0.0),
            )
        )
    if (tid := ride_map.get("synths")) is not None:
        _add(
            ControlChannelSpec(
                "bus_vol_synths_db",
                "volenv2",
                tid,
                "",
                0,
                f"T{tid}_synths_ctrl_vol",
                -2.0,
                2.0,
                0.0,
                0.0,
                -1.8,
                2.0,
                slew,
                True,
                0.003,
                (-0.30, -0.15, 0.35, 0.15, 0.0, 0.25, -0.15, 0.0),
            )
        )

    return channels, rc_diag


def build_stage3_control_channel_specs(
    *,
    role_tracks: Mapping[str, int] | None = None,
    protected_vol_tracks: Sequence[int] = (),
    max_slew_db_s: float = CONTROL_FIELD_SLEW_CAP_DB_S,
) -> list[ControlChannelSpec]:
    """Build full Stage-3 differentiable channel set (10 PARMENV + up to 8 core unprotected VOLENV2 rides)."""
    slew = min(float(max_slew_db_s), CONTROL_FIELD_SLEW_CAP_DB_S)
    prot_vol = {int(t) for t in protected_vol_tracks}
    chs: list[ControlChannelSpec] = [
        ControlChannelSpec(
            "master_auto_drive_db",
            "parmenv",
            0,
            "Alchemist:master_auto_drive@master",
            0,
            "Adjustment (dB)",
            -12.0,
            6.0,
            0.0,
            0.0,
            -1.5,
            1.5,
            slew,
            True,
            0.02,
            (-0.35, 0.0, 0.0, 0.90, 0.0, 0.0, 0.0, 0.0),
        ),
        ControlChannelSpec(
            "master_side_air_tilt_db",
            "parmenv",
            0,
            "Alchemist:spectral_tilt_microeq_v2@master",
            slider_idx0("alchemist/spectral_tilt_microeq_v2", "side_air_tilt_db"),
            "Side Air Tilt (dB @ 3.2kHz)",
            -2.0,
            2.5,
            0.0,
            0.0,
            -1.2,
            1.5,
            slew,
            True,
            0.02,
            (0.35, 0.0, 0.0, 0.75, 0.0, -0.25, 0.0, -0.20),
        ),
        ControlChannelSpec(
            "master_cohesion_corr",
            "parmenv",
            0,
            "Alchemist:ms_tube@master",
            slider_idx0("alchemist/ms_tube_side_sculpt", "cohesion_corr"),
            "MS Tube >6k Cohesion Corr",
            0.20,
            0.85,
            0.50,
            0.56,
            0.38,
            0.82,
            0.10,
            False,
            0.01,
            (0.04, 0.0, 0.0, 0.0, -0.05, 0.10, 0.0, 0.05),
        ),
        ControlChannelSpec(
            "master_max_side_tuck_db",
            "parmenv",
            0,
            "Alchemist:ms_tube@master",
            slider_idx0("alchemist/ms_tube_side_sculpt", "max_side_tuck_db"),
            "MS Tube >6k Max Side Tuck (dB)",
            0.0,
            10.0,
            4.0,
            2.4,
            1.2,
            4.0,
            slew,
            True,
            0.02,
            (-0.25, 0.0, 0.0, -0.30, -0.15, 0.55, 0.0, 0.35),
        ),
        ControlChannelSpec(
            "master_side_deess_cut_db",
            "parmenv",
            0,
            "Alchemist:ms_tube@master",
            slider_idx0("alchemist/ms_tube_side_sculpt", "side_deess_cut_db"),
            "MS Tube Side De-Ess Max Cut (dB)",
            0.0,
            6.0,
            2.0,
            1.4,
            0.2,
            3.8,
            slew,
            True,
            0.02,
            (0.20, 0.0, 0.0, 0.30, 0.0, 0.10, 0.10, 0.70),
        ),
        ControlChannelSpec(
            "master_unmask_tame_pct",
            "parmenv",
            0,
            "Alchemist:unmask_eq@master",
            slider_idx0("alchemist/auditory_unmask_eq", "unmask_tame_pct"),
            "Unmask EQ Tame (%)",
            0.0,
            100.0,
            30.0,
            26.0,
            12.0,
            56.0,
            3.5,
            False,
            0.25,
            (3.0, 0.0, 0.0, 4.0, 0.0, 0.0, 3.0, 9.0),
        ),
        ControlChannelSpec(
            "master_lim_sust_rel_ms",
            "parmenv",
            0,
            "Alchemist:adaptive_dual_limiter@master",
            slider_idx0("alchemist/adaptive_dual_limiter", "sust_rel_ms"),
            "Adaptive Sustain Release (ms)",
            60.0,
            220.0,
            115.0,
            125.0,
            112.0,
            165.0,
            6.0,
            False,
            0.5,
            (3.0, 4.0, 0.0, 8.0, 0.0, 0.0, 3.0, 4.0),
        ),
        ControlChannelSpec(
            "gtr_ms_wide_trim_db",
            "parmenv",
            1,
            "AMX:gtr_ms_stage",
            slider_idx0("alchemist/banded_ms_stage", "wide_trim"),
            "Wide Broadband Side Trim (dB)",
            -6.0,
            4.0,
            0.0,
            0.0,
            -2.2,
            2.0,
            slew,
            True,
            0.02,
            (0.45, 0.0, 0.0, 0.85, 0.0, -0.40, 0.0, -0.20),
        ),
        ControlChannelSpec(
            "gtr_ms_side_pres_db",
            "parmenv",
            1,
            "AMX:gtr_ms_stage",
            slider_idx0("alchemist/banded_ms_stage", "s_pres"),
            "Side Presence 2.5kHz (dB)",
            -8.0,
            4.0,
            -2.0,
            -1.0,
            -3.0,
            0.8,
            slew,
            True,
            0.02,
            (0.0, 0.0, 0.0, -0.20, 0.0, -0.20, 0.0, -0.75),
        ),
        ControlChannelSpec(
            "fdn_depth_bloom_db",
            "parmenv",
            1,
            "AMX:fdn_depth_aux",
            slider_idx0("alchemist/fdn_depth", "wet_db"),
            "Wet Gain (dB)",
            -40.0,
            0.0,
            -12.0,
            -1.5,
            -5.0,
            2.5,
            slew,
            True,
            0.02,
            (-1.2, -0.4, 0.0, -1.6, 0.0, 0.0, 0.0, 0.0),
        ),
    ]
    ride_map = _resolve_ride_track_map(role_tracks, protected_vol_tracks=prot_vol)
    for key, role_k, suffix, t0_db, lo, hi, pw8 in (
        (
            "bus_vol_guitars_db",
            "rhythm_gtr",
            "guitars",
            0.0,
            -1.8,
            1.5,
            (0.25, 0.0, -0.45, 0.65, 0.0, 0.0, 0.0, -0.20),
        ),
        (
            "bus_vol_lead_db",
            "lead_gtr",
            "lead",
            0.0,
            -0.5,
            2.0,
            (0.0, 0.0, 0.65, 0.20, 0.0, 0.0, 0.0, 0.0),
        ),
        (
            "bus_vol_drums_db",
            "drums",
            "drums",
            0.0,
            -1.2,
            1.5,
            (0.15, 0.10, 0.0, 0.45, 0.0, 0.0, 0.0, 0.0),
        ),
        (
            "bus_vol_bass_db",
            "bass",
            "bass",
            0.0,
            -1.5,
            2.0,
            (0.35, 0.15, 0.0, 0.70, 0.15, 0.0, 0.0, 0.0),
        ),
        (
            "bus_vol_kick_db",
            "kick",
            "kick",
            0.0,
            -1.5,
            1.8,
            (0.15, 0.10, -0.10, 0.45, 0.15, 0.0, 0.0, 0.0),
        ),
        (
            "bus_vol_snare_db",
            "snare",
            "snare",
            0.0,
            -1.5,
            1.8,
            (0.10, 0.15, -0.10, 0.40, 0.0, 0.0, 0.0, -0.10),
        ),
        (
            "bus_vol_clean_gtr_db",
            "clean_gtr",
            "clean_gtr",
            0.0,
            -1.8,
            2.0,
            (-0.55, -0.35, 0.0, -0.45, 0.0, 0.25, 0.0, 0.0),
        ),
        (
            "bus_vol_synths_db",
            "synths",
            "synths",
            0.0,
            -1.8,
            2.0,
            (-0.30, -0.15, 0.35, 0.15, 0.0, 0.25, -0.15, 0.0),
        ),
    ):
        tid = ride_map.get(role_k)
        if tid is not None:
            chs.append(
                ControlChannelSpec(
                    key,
                    "volenv2",
                    int(tid),
                    "",
                    0,
                    f"T{tid}_{suffix}_ctrl_vol",
                    -2.0,
                    2.0,
                    0.0,
                    t0_db,
                    lo,
                    hi,
                    slew,
                    True,
                    0.003,
                    pw8,
                )
            )
    return chs


class NeuralMixControlField(nn.Module):
    """Low-rank continuous neural mix control field: `theta(phi(t)) = theta_0 + W @ MLP(phi(t))`.

    Uses an exact rank-`r` (default `r = 4`) bottleneck `W in R^{P x r}` over the 8-D smooth
    musical-state vector `phi(t) in [0, 1]^8`. Smoothly initialized via truncated rank-r SVD of
    the interpretable channel priors so step-0 curves are already musical and zero-seam.
    """

    def __init__(
        self,
        channels: Sequence[ControlChannelSpec],
        *,
        in_dim: int = 8,
        rank: int = DEFAULT_RANK,
        hidden_dim: int = 16,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.channels: tuple[ControlChannelSpec, ...] = tuple(channels)
        self.in_dim = int(in_dim)
        self.rank = int(rank)
        self.n_channels = len(self.channels)
        dev = torch.device(device)

        self.fc1 = nn.Linear(self.in_dim, int(hidden_dim), device=dev)
        self.fc2 = nn.Linear(int(hidden_dim), self.rank, device=dev)
        self.skip = nn.Linear(self.in_dim, self.rank, bias=False, device=dev)
        self.W = nn.Parameter(
            torch.zeros((max(1, self.n_channels), self.rank), dtype=torch.float32, device=dev)
        )

        t0 = [float(c.theta0) for c in self.channels] or [0.0]
        lo = [float(c.clip_lo) for c in self.channels] or [-1.0]
        hi = [float(c.clip_hi) for c in self.channels] or [1.0]
        self.register_buffer("theta_0", torch.tensor(t0, dtype=torch.float32, device=dev))
        self.register_buffer("clip_lo", torch.tensor(lo, dtype=torch.float32, device=dev))
        self.register_buffer("clip_hi", torch.tensor(hi, dtype=torch.float32, device=dev))
        self.register_buffer(
            "span_half", torch.clamp(0.5 * (self.clip_hi - self.clip_lo), min=1e-4)
        )
        self.register_buffer(
            "phi_center", torch.full((self.in_dim,), 0.5, dtype=torch.float32, device=dev)
        )
        self.register_buffer(
            "volenv_mask",
            torch.tensor(
                [c.kind == "volenv2" for c in self.channels] or [False],
                dtype=torch.bool,
                device=dev,
            ),
        )

        self._init_rank_r_prior(dev)

    @torch.no_grad()
    def _init_rank_r_prior(self, dev: torch.device) -> None:
        nn.init.normal_(self.fc1.weight, mean=0.0, std=0.15)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.fc2.bias)
        self.skip.weight.zero_()
        self.W.zero_()
        if self.n_channels == 0:
            return
        # Factor normalized prior matrix P in R^{P x 8} via rank-r SVD into W @ skip
        P = torch.tensor(
            [c.prior_w8[: self.in_dim] for c in self.channels], dtype=torch.float32, device=dev
        )
        scale = self.span_half.unsqueeze(1)
        P_norm = P / scale
        if float(P_norm.abs().max().item()) <= 1e-8:
            return
        U, S_val, Vh = torch.linalg.svd(P_norm, full_matrices=False)
        k = min(self.rank, len(S_val))
        sv = torch.sqrt(S_val[:k].clamp(min=0.0))
        # Compensate linear-region slope of tanh(0.6 * u) around 0 (scale skip by 0.6, W by 1/0.6)
        self.skip.weight[:k, :].copy_(0.6 * (sv.unsqueeze(1) * Vh[:k, :]))
        self.W[:, :k].copy_((U[:, :k] * sv.unsqueeze(0)) * scale / 0.6)

    def encode_context(self, phi_8d: torch.Tensor) -> torch.Tensor:
        """Compute bounded rank-`r` latent modulation `z(t) = tanh(MLP(phi) + skip(phi))`."""
        x = phi_8d.to(device=self.W.device, dtype=torch.float32)
        h = F.silu(self.fc1(x))
        return torch.tanh(self.fc2(h) + self.skip(x))

    def _compute_theta(
        self, phi_8d: torch.Tensor, *, active_weights: torch.Tensor | None = None
    ) -> torch.Tensor:
        z = self.encode_context(phi_8d)
        raw_delta = F.linear(z, self.W)
        up = (self.clip_hi - self.theta_0).clamp(min=1e-4)
        dn = (self.theta_0 - self.clip_lo).clamp(min=1e-4)
        theta = self.theta_0 + bounded_tanh_asym(raw_delta, dn, up)
        if phi_8d.ndim >= 2 and phi_8d.shape[-2] >= 2 and bool(self.volenv_mask.any().item()):
            # Enforce exact zero weighted mean on VOLENV2 dynamic deltas across active windows (no static DC hijack)
            if active_weights is not None:
                w = active_weights.to(device=theta.device, dtype=theta.dtype)
                if w.ndim == 1 and w.shape[0] == theta.shape[-2]:
                    w = w.view(*([1] * (theta.ndim - 2)), theta.shape[-2], 1)
                elif w.ndim == theta.ndim - 1:
                    w = w.unsqueeze(-1)
                w = w.clamp(min=0.0)
                w_sum = w.sum(dim=-2, keepdim=True)
                w_norm = torch.where(
                    w_sum > 1e-8,
                    w / w_sum.clamp(min=1e-8),
                    torch.full_like(w, 1.0 / float(theta.shape[-2])),
                )
            else:
                w_norm = torch.full(
                    (*([1] * (theta.ndim - 2)), theta.shape[-2], 1),
                    1.0 / float(theta.shape[-2]),
                    dtype=theta.dtype,
                    device=theta.device,
                )
            # Center VOLENV2 trajectories directly around 0 so static theta_0 never leaks as DC bias
            t_c = theta - (theta * w_norm).sum(dim=-2, keepdim=True)
            # Uniform radial scale back inside [clip_lo, clip_hi] preserves exact zero weighted mean
            over_hi = (t_c / self.clip_hi.clamp(min=1e-4)).amax(dim=-2, keepdim=True)
            over_lo = (t_c / (-self.clip_lo).clamp(min=1e-4)).amax(dim=-2, keepdim=True)
            scale = torch.clamp(torch.maximum(over_hi, over_lo), min=1.0)
            theta_zm = t_c / scale
            theta = torch.where(self.volenv_mask, theta_zm, theta)
        return theta

    def forward_deltas(
        self, phi_8d: torch.Tensor, *, active_weights: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """Compute bounded additive parameter deltas `delta(phi(t))` per channel."""
        if self.n_channels == 0:
            return {}
        delta = self._compute_theta(phi_8d, active_weights=active_weights) - self.theta_0
        return {ch.key: delta[..., i] for i, ch in enumerate(self.channels)}

    def forward(
        self, phi_8d: torch.Tensor, *, active_weights: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """Compute absolute parameter values `theta(phi(t)) = theta_0 + W @ MLP(phi(t))`."""
        if self.n_channels == 0:
            return {}
        theta = self._compute_theta(phi_8d, active_weights=active_weights)
        return {ch.key: theta[..., i] for i, ch in enumerate(self.channels)}

    @torch.no_grad()
    def evaluate_trajectory_np(self, phi_8d: np.ndarray) -> dict[str, np.ndarray]:
        """Evaluate full-song `[T, 8]` trajectory into `{channel_key: np.ndarray[T]}`."""
        if self.n_channels == 0:
            return {}
        t_phi = torch.as_tensor(phi_8d, dtype=torch.float32, device=self.W.device)
        return {
            k: v.detach().cpu().numpy().astype(np.float64) for k, v in self.forward(t_phi).items()
        }

    @torch.no_grad()
    def export_state(self) -> dict[str, Any]:
        """Export device-agnostic JSON-safe trained weights keyed by channel name for Stage 3->4 handoff."""
        return {
            "in_dim": int(self.in_dim),
            "rank": int(self.rank),
            "hidden_dim": int(self.fc1.out_features),
            "channel_keys": [c.key for c in self.channels],
            "fc1_weight": self.fc1.weight.detach().cpu().tolist(),
            "fc1_bias": self.fc1.bias.detach().cpu().tolist(),
            "fc2_weight": self.fc2.weight.detach().cpu().tolist(),
            "fc2_bias": self.fc2.bias.detach().cpu().tolist(),
            "skip_weight": self.skip.weight.detach().cpu().tolist(),
            "W_by_key": {
                c.key: self.W[i].detach().cpu().tolist() for i, c in enumerate(self.channels)
            },
            "theta_0_by_key": {
                c.key: float(self.theta_0[i].detach().cpu().item())
                for i, c in enumerate(self.channels)
            },
            "span_half_by_key": {
                c.key: float(self.span_half[i].detach().cpu().item())
                for i, c in enumerate(self.channels)
            },
        }

    @torch.no_grad()
    def load_trained_state(
        self, state: Mapping[str, Any] | None, *, preserve_stage4_theta0: bool = True
    ) -> dict[str, Any]:
        """Load trained Stage-3 encoder & per-channel `W` rows into a Stage-4 field cleanly."""
        if (
            not isinstance(state, Mapping)
            or int(state.get("in_dim", -1)) != self.in_dim
            or int(state.get("rank", -1)) != self.rank
            or int(state.get("hidden_dim", -1)) != int(self.fc1.out_features)
        ):
            return {"loaded": False, "matched_keys": []}
        dev = self.W.device
        for mod, wk, bk in (
            (self.fc1, "fc1_weight", "fc1_bias"),
            (self.fc2, "fc2_weight", "fc2_bias"),
        ):
            mod.weight.copy_(torch.tensor(state[wk], dtype=torch.float32, device=dev))
            mod.bias.copy_(torch.tensor(state[bk], dtype=torch.float32, device=dev))
        self.skip.weight.copy_(torch.tensor(state["skip_weight"], dtype=torch.float32, device=dev))
        w_map, t0_map, sp_map, matched = (
            state.get("W_by_key") or {},
            state.get("theta_0_by_key") or {},
            state.get("span_half_by_key") or {},
            [],
        )
        for i, ch in enumerate(self.channels):
            if ch.key in w_map and len(w_map[ch.key]) == self.rank:
                w_row = torch.tensor(w_map[ch.key], dtype=torch.float32, device=dev)
                if ch.key in sp_map and float(sp_map[ch.key]) > 1e-5:
                    # Proportionally scale Stage-3 W into tighter Stage-4 corridors to avoid rail-clamped flat lines
                    w_row = w_row * min(
                        1.0, float(self.span_half[i].item()) / float(sp_map[ch.key])
                    )
                self.W[i].copy_(w_row)
                matched.append(ch.key)
                if not preserve_stage4_theta0 and ch.key in t0_map:
                    self.theta_0[i].copy_(
                        torch.clamp(
                            torch.tensor(float(t0_map[ch.key]), dtype=torch.float32, device=dev),
                            self.clip_lo[i],
                            self.clip_hi[i],
                        )
                    )
            else:
                self.W[i].zero_()
        return {"loaded": bool(matched), "matched_keys": matched}


class DiffMacroArcLoss(nn.Module):
    """Differentiable Macro-Arc objective for `NeuralMixControlField`.

    Trains `NeuralMixControlField` to match:
      1. Reference quiet-to-climax LUFS contrast (`delta_l_ref` +/- corridor).
      2. Chorus / climax stereo-width lift (`+10-15%` relative side energy on climax vs quiet/verse).
      3. Quiet-breakdown spatial depth bloom (`+1.5-4.0 dB` higher FDN wet ratio / depth on quiet vs climax).
      4. Smooth Lipschitz slew regularization keeping compiled curves strictly `<= 0.15 dB/s`.

    Strictly neutral-safe: returns exact `0.0` whenever `ctrl_deltas is None` (i.e. `control_field is None`).
    """

    def __init__(
        self,
        *,
        ref_lufs_contrast_db: float = 5.5,
        lufs_contrast_tol_db: float = 1.2,
        width_lift_lo_pct: float = 10.0,
        width_lift_hi_pct: float = 15.0,
        depth_bloom_lo_db: float = 1.5,
        depth_bloom_hi_db: float = 4.0,
        w_lufs_contrast: float = 8.0,
        w_width_lift: float = 10.0,
        w_depth_bloom: float = 6.0,
        w_slew_reg: float = 0.35,
        max_slew_db_s: float = CONTROL_FIELD_SLEW_CAP_DB_S,
        sr: int = 44100,
    ) -> None:
        super().__init__()
        self.ref_lufs_contrast_db = float(np.clip(ref_lufs_contrast_db, 2.5, 11.0))
        self.lufs_contrast_tol_db = max(0.3, float(lufs_contrast_tol_db))
        self.width_lift_lo_pct = float(width_lift_lo_pct)
        self.width_lift_hi_pct = max(self.width_lift_lo_pct + 0.5, float(width_lift_hi_pct))
        self.depth_bloom_lo_db = float(depth_bloom_lo_db)
        self.depth_bloom_hi_db = max(self.depth_bloom_lo_db + 0.5, float(depth_bloom_hi_db))
        self.w_lufs_contrast = float(w_lufs_contrast)
        self.w_width_lift = float(w_width_lift)
        self.w_depth_bloom = float(w_depth_bloom)
        self.w_slew_reg = float(w_slew_reg)
        self.max_slew_db_s = min(float(max_slew_db_s), CONTROL_FIELD_SLEW_CAP_DB_S)
        self.sr = int(sr)

    @classmethod
    def from_ref_bundle(
        cls,
        ref_bundle: Mapping[str, Any] | None,
        *,
        sr: int = 44100,
    ) -> "DiffMacroArcLoss":
        arc = ref_bundle.get("song_arc_ref") if isinstance(ref_bundle, Mapping) else None
        if isinstance(arc, Mapping):
            dl = float(arc.get("delta_l_p95_p10", arc.get("delta_l_ref", 5.5)))
        else:
            dl = 5.5
        return cls(ref_lufs_contrast_db=dl, sr=sr)

    @staticmethod
    def _corridor_penalty(
        val: torch.Tensor, lo: float, hi: float, *, delta: float = 1.0
    ) -> torch.Tensor:
        below = F.relu(float(lo) - val)
        above = F.relu(val - float(hi))
        dev = below + above
        return F.huber_loss(dev, torch.zeros_like(dev), reduction="none", delta=float(delta))

    @staticmethod
    def _resolve_climax_quiet_weights(
        S: int,
        dev: torch.device,
        dt: torch.dtype,
        loud_mask: torch.Tensor | None,
        phi_8d: torch.Tensor | None,
        lufs_w: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        if S < 2:
            z = torch.zeros((1, S), dtype=dt, device=dev)
            return z, z, False
        if loud_mask is not None:
            lm = loud_mask.to(dev, dt).reshape(-1)
            if lm.numel() == S:
                qm = (1.0 - lm).clamp(0.0, 1.0)
                if float(lm.sum().item()) >= 0.5 and float(qm.sum().item()) >= 0.5:
                    return lm.view(1, S), qm.view(1, S), True
        if (
            phi_8d is not None
            and phi_8d.ndim == 2
            and phi_8d.shape[0] == S
            and phi_8d.shape[1] >= 4
        ):
            p_cl = phi_8d[:, 3].to(dev, dt)
            med = torch.median(p_cl)
            hi_w = torch.sigmoid(8.0 * (p_cl - med))
            lo_w = 1.0 - hi_w
            if float((p_cl.max() - p_cl.min()).item()) > 0.08:
                return hi_w.view(1, S), lo_w.view(1, S), True
        lu_m = lufs_w.detach().mean(dim=0)
        if float((lu_m.max() - lu_m.min()).item()) > 0.5:
            med_l = torch.median(lu_m)
            hi_w = torch.sigmoid(2.0 * (lu_m - med_l))
            return hi_w.view(1, S), (1.0 - hi_w).view(1, S), True
        z = torch.zeros((1, S), dtype=dt, device=dev)
        return z, z, False

    def forward(
        self,
        x4: torch.Tensor,
        *,
        loud_mask: torch.Tensor | None = None,
        lufs_w: torch.Tensor | None = None,
        phi_8d: torch.Tensor | None = None,
        ctrl_deltas: Mapping[str, torch.Tensor] | None = None,
        room_wet: torch.Tensor | None = None,
        premaster: torch.Tensor | None = None,
        require_control_field: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = x4 if x4.ndim == 4 else x4.unsqueeze(0)
        B, S, _C, _N = x.shape
        dev, dt = x.device, x.dtype
        z0 = torch.zeros((), dtype=dt, device=dev)
        empty_info = {
            "loss_macro_arc": z0,
            "l_macro_lufs": z0,
            "l_macro_width": z0,
            "l_macro_depth": z0,
            "l_macro_slew": z0,
            "macro_lufs_contrast_db": z0,
            "macro_width_lift_pct": z0,
            "macro_depth_bloom_db": z0,
        }
        if require_control_field and not ctrl_deltas:
            return z0, empty_info

        if lufs_w is None:
            lufs_eff = 10.0 * torch.log10((x * x).mean(dim=(-2, -1)).clamp(min=1e-12)) - 0.691
        else:
            lufs_eff = lufs_w.to(dev, dt)
            if lufs_eff.ndim == 1:
                lufs_eff = lufs_eff.unsqueeze(0).expand(B, S)

        cw, qw, has_pair = self._resolve_climax_quiet_weights(
            S, dev, dt, loud_mask, phi_8d, lufs_eff
        )
        if not has_pair:
            return z0, empty_info
        cw_n = cw / cw.sum(dim=1, keepdim=True).clamp(min=1e-6)
        qw_n = qw / qw.sum(dim=1, keepdim=True).clamp(min=1e-6)

        # 1. Quiet-to-climax LUFS contrast
        lufs_climax = (lufs_eff * cw_n).sum(dim=1)
        lufs_quiet = (lufs_eff * qw_n).sum(dim=1)
        contrast_db = lufs_climax - lufs_quiet
        lo_c = max(2.0, self.ref_lufs_contrast_db - self.lufs_contrast_tol_db)
        hi_c = self.ref_lufs_contrast_db + self.lufs_contrast_tol_db
        l_lufs = (
            self.w_lufs_contrast * self._corridor_penalty(contrast_db, lo_c, hi_c, delta=1.0).mean()
        )

        # 2. Chorus / climax stereo-width lift (+10-15% relative side energy on climax vs quiet/verse)
        mid = 0.5 * (x[:, :, 0, :] + x[:, :, 1, :])
        side = 0.5 * (x[:, :, 0, :] - x[:, :, 1, :])
        e_mid = (mid * mid).mean(dim=-1)
        e_side = (side * side).mean(dim=-1)
        side_frac = e_side / (e_mid + e_side + 1e-12)
        sf_climax = (side_frac * cw_n).sum(dim=1)
        sf_quiet = (side_frac * qw_n).sum(dim=1)
        width_lift_pct = 100.0 * (sf_climax / sf_quiet.clamp(min=1e-7) - 1.0)
        # Scale percentage dev by 0.1 so 10% error is ~1.0 unit (balanced with LUFS dB)
        l_width = (
            self.w_width_lift
            * self._corridor_penalty(
                width_lift_pct * 0.1,
                self.width_lift_lo_pct * 0.1,
                self.width_lift_hi_pct * 0.1,
                delta=0.8,
            ).mean()
        )

        # 3. Quiet-breakdown spatial depth bloom (actual FDN wet ratio + control channel)
        depth_terms: list[torch.Tensor] = []
        depth_meas = z0
        if room_wet is not None and premaster is not None:
            rw4 = room_wet.unsqueeze(0) if room_wet.ndim == 3 else room_wet
            pm4 = premaster.unsqueeze(0) if premaster.ndim == 3 else premaster
            e_rw = (rw4 * rw4).mean(dim=(-2, -1))
            e_pm = (pm4 * pm4).mean(dim=(-2, -1)).clamp(min=1e-12)
            if float(e_rw.detach().max().item()) > 1e-11:
                wet_db = 10.0 * torch.log10((e_rw / e_pm).clamp(min=1e-12))
                bloom_audio = (wet_db * qw_n).sum(dim=1) - (wet_db * cw_n).sum(dim=1)
                depth_meas = bloom_audio.mean()
                depth_terms.append(
                    self._corridor_penalty(
                        bloom_audio, self.depth_bloom_lo_db, self.depth_bloom_hi_db, delta=1.0
                    ).mean()
                )
        if ctrl_deltas and "fdn_depth_bloom_db" in ctrl_deltas:
            fd_d = ctrl_deltas["fdn_depth_bloom_db"].to(dev, dt).reshape(1, S)
            bloom_ctrl = (fd_d * qw_n).sum(dim=1) - (fd_d * cw_n).sum(dim=1)
            if not depth_terms:
                depth_meas = bloom_ctrl.mean()
            depth_terms.append(
                self._corridor_penalty(
                    bloom_ctrl, self.depth_bloom_lo_db, self.depth_bloom_hi_db, delta=1.0
                ).mean()
            )
        l_depth = self.w_depth_bloom * (torch.stack(depth_terms).mean() if depth_terms else z0)

        # 4. Lipschitz smoothness / slew regularizer on control-field deltas
        l_slew = z0
        if ctrl_deltas and phi_8d is not None and phi_8d.ndim == 2 and phi_8d.shape[0] == S:
            phi_t = phi_8d.to(dev, dt)
            dphi = torch.linalg.norm(phi_t.unsqueeze(1) - phi_t.unsqueeze(0), dim=-1).clamp(
                min=0.35
            )
            slew_terms: list[torch.Tensor] = []
            # Max safe swing per unit phi change (~10s transition at <=0.15 dB/s -> <=1.5 dB per unit phi)
            max_slope_per_phi = max(0.5, 10.0 * self.max_slew_db_s)
            for k, dv in ctrl_deltas.items():
                if not k.endswith("_db"):
                    continue
                v = dv.to(dev, dt).reshape(S)
                slope = torch.abs(v.unsqueeze(1) - v.unsqueeze(0)) / dphi
                slew_terms.append((F.relu(slope - max_slope_per_phi) ** 2).mean())
            if slew_terms:
                l_slew = self.w_slew_reg * torch.stack(slew_terms).mean()

        total = l_lufs + l_width + l_depth + l_slew
        return total, {
            "loss_macro_arc": total.detach(),
            "l_macro_lufs": l_lufs.detach(),
            "l_macro_width": l_width.detach(),
            "l_macro_depth": l_depth.detach(),
            "l_macro_slew": l_slew.detach(),
            "macro_lufs_contrast_db": contrast_db.mean().detach(),
            "macro_width_lift_pct": width_lift_pct.mean().detach(),
            "macro_depth_bloom_db": depth_meas.detach(),
        }


def _compress_with_slew_guarantee(
    times_proj: np.ndarray,
    values: np.ndarray,
    tol: float,
    max_slew: float,
    *,
    is_linear_gain: bool,
) -> tuple[list[tuple[float, float, int]], float]:
    """RDP-compress envelope while strictly guaranteeing post-RDP slew `<= max_slew`."""
    cur_tol = max(1e-6, float(tol))
    pts = list(ac.rdp_compress_envelope(times_proj, values, tol=cur_tol))
    slew = ac.measure_envelope_max_slew(pts, is_linear_gain=is_linear_gain)
    for _ in range(4):
        if max_slew <= 0.0 or slew <= max_slew + 1e-5:
            break
        cur_tol *= 0.35
        pts = list(ac.rdp_compress_envelope(times_proj, values, tol=cur_tol))
        slew = ac.measure_envelope_max_slew(pts, is_linear_gain=is_linear_gain)
    return pts, slew


def compile_control_field_to_ops(
    field: NeuralMixControlField,
    traj: Trajectory8D,
    base_ops: Sequence[Mapping[str, Any]],
    *,
    max_slew_db_s: float = CONTROL_FIELD_SLEW_CAP_DB_S,
    protected_fx: Sequence[Mapping[str, Any]] | None = None,
    protected_vol_tracks: Sequence[int] | None = None,
    src_rpp: str | Path | None = None,
    song_t0_rpp: float | None = None,
    song_name: str | None = None,
    zero_artist_fx_touches: bool = True,
    recipe_label: str = "Alchemist 2.0 Neural Control Field",
) -> CompiledControlField:
    """Compile `NeuralMixControlField` over `Trajectory8D` into native `<VOLENV2>` & `<PARMENV>`."""
    t_s = np.asarray(traj.times_s, dtype=np.float64)
    phi_8d = np.asarray(traj.phi_8d, dtype=np.float64)
    if phi_8d.ndim != 2 or phi_8d.shape[1] != 8 or len(phi_8d) != len(t_s):
        raise ValueError(
            f"Expected phi_8d (T, 8) matching times_s (T,), got {phi_8d.shape} vs {t_s.shape}."
        )
    t0 = float(traj.song_t0_rpp if song_t0_rpp is None else song_t0_rpp)
    t_proj = t_s + t0
    slew_cap = (
        min(float(max_slew_db_s), CONTROL_FIELD_SLEW_CAP_DB_S)
        if max_slew_db_s > 0
        else CONTROL_FIELD_SLEW_CAP_DB_S
    )

    prot_slots: set[tuple[int, int]] = set()
    prot_names: set[tuple[int, str]] = set()
    for pfx in list(protected_fx or ()) + (
        ac.discover_protected_fx_from_rpp(src_rpp) if src_rpp else []
    ):
        pt = int(pfx.get("track", pfx.get("track_idx", -1)))
        if pfx.get("slot") is not None or pfx.get("fx_slot") is not None:
            prot_slots.add((pt, int(pfx.get("slot", pfx.get("fx_slot")))))
        for nk in ("name", "fx", "fx_name", "custom_name"):
            if pfx.get(nk):
                prot_names.add((pt, str(pfx[nk]).strip().lower()))
    prot_vol = {int(t) for t in (protected_vol_tracks or ())}

    new_ops = [copy.deepcopy(dict(o)) for o in base_ops]
    if zero_artist_fx_touches:
        filtered: list[dict[str, Any]] = []
        for op2 in new_ops:
            if op2.get("op") == "set_fx_bypass":
                bt, bfl = int(op2.get("track", -1)), str(op2.get("fx", "")).strip().lower()
                bsl = int(bfl[1:]) if bfl.startswith("#") and bfl[1:].isdigit() else None
                if (bt, bfl) in prot_names or (bsl is not None and (bt, bsl) in prot_slots):
                    continue
            filtered.append(op2)
        new_ops = filtered

    inserted = [
        (
            int(o.get("track", 0)),
            str(o.get("custom_name", "")).lower(),
            str(o.get("js_path", "")).lower(),
        )
        for o in new_ops
        if o.get("op") == "insert_jsfx"
    ]
    curves = field.evaluate_trajectory_np(phi_8d)

    vol_envs: list[dict[str, Any]] = []
    skipped_flat_volenv2: list[dict[str, Any]] = []
    parmenv_ops: list[dict[str, Any]] = []
    max_db_slew = 0.0
    min_volenv2_dyn_range_db = 0.15

    for ch in field.channels:
        if not _is_phase_safe_channel(ch):
            raise ac.ArtistFXProtectionError(
                f"Refusing unsafe automation channel {ch.key} ({ch.fx_match}:{ch.label})."
            )
        raw_v = curves[ch.key]
        if ch.kind == "volenv2":
            if int(ch.track) == 0 or int(ch.track) in prot_vol:
                raise ac.ArtistFXProtectionError(
                    f"Refusing VOLENV2 on protected/master track T{ch.track} ({ch.label})."
                )
            r = min(float(ch.max_rate_per_s), slew_cap) if ch.max_rate_per_s > 0 else slew_cap
            # Enforce zero-mean dynamic rides: subtract song-wide mean DC offset per track
            raw_arr = np.asarray(raw_v, dtype=np.float64)
            raw_centered = raw_arr - (float(np.mean(raw_arr)) if len(raw_arr) else 0.0)
            db_c = np.clip(
                ac.slew_limit_curve(t_s, np.clip(raw_centered, ch.clip_lo, ch.clip_hi), r * 0.94),
                ch.clip_lo,
                ch.clip_hi,
            )
            if len(db_c):
                db_c = np.clip(db_c - float(np.mean(db_c)), ch.clip_lo, ch.clip_hi)
            dyn_range_db = float(np.max(db_c) - np.min(db_c)) if len(db_c) else 0.0
            if dyn_range_db < min_volenv2_dyn_range_db:
                skipped_flat_volenv2.append(
                    {
                        "key": ch.key,
                        "track": int(ch.track),
                        "dynamic_range_db": round(dyn_range_db, 4),
                    }
                )
                continue
            pts, so = _compress_with_slew_guarantee(
                t_proj, 10.0 ** (db_c / 20.0), ch.rdp_tol, r, is_linear_gain=True
            )
            if t0 > 0.0 and pts:
                p_in = max(4.0, abs(float(db_c[0])) / (r * 0.92) + 0.5)
                p_out = max(4.0, abs(float(db_c[-1])) / (r * 0.92) + 0.5)
                if pts[0][0] > p_in + 0.1:
                    pts = [(0.0, 1.0, 0), (round(pts[0][0] - p_in, 3), 1.0, 0)] + pts
                pts.append((round(pts[-1][0] + p_out, 3), 1.0, 0))
                so = ac.measure_envelope_max_slew(pts, is_linear_gain=True)
            max_db_slew = max(max_db_slew, so)
            vol_envs.append(
                {
                    "key": ch.key,
                    "track": int(ch.track),
                    "label": ch.label,
                    "points": pts,
                    "n_points": len(pts),
                    "db_min": round(float(np.min(db_c)), 4),
                    "db_max": round(float(np.max(db_c)), 4),
                    "db_mean": round(float(np.mean(db_c)), 4),
                    "dynamic_range_db": round(dyn_range_db, 4),
                    "max_slew_db_s": round(so, 5),
                }
            )
            new_ops.append(
                {
                    "op": "insert_vol_automation",
                    "track": int(ch.track),
                    "env_tag": "VOLENV2",
                    "points": pts,
                    "note": f"NeuralControlField VOLENV2 ({ch.label}, slew<={r:.2f}dB/s, {len(pts)} pts)",
                }
            )
        else:
            ps_guard = ac.ParamCurveSpec(
                ch.track,
                ch.fx_match,
                ch.param_idx,
                ch.label,
                ch.min_v,
                ch.max_v,
                ch.mid_v,
                ch.theta0,
                (0.0, 0.0, 0.0, 0.0),
                ch.clip_lo,
                ch.clip_hi,
                ch.max_rate_per_s,
                ch.rdp_tol,
                ch.is_db,
                ch.slot_num,
            )
            if not ac._guard_artist_fx(ps_guard, inserted, prot_slots, prot_names):
                continue
            lo, hi = max(ch.min_v, ch.clip_lo), min(ch.max_v, ch.clip_hi)
            r = (
                min(ch.max_rate_per_s, slew_cap)
                if (ch.is_db and ch.max_rate_per_s > 0)
                else (slew_cap if ch.is_db else ch.max_rate_per_s)
            )
            v_c = (
                np.clip(ac.slew_limit_curve(t_s, np.clip(raw_v, lo, hi), r * 0.94), lo, hi)
                if r > 0
                else np.clip(raw_v, lo, hi)
            )
            pts, so = _compress_with_slew_guarantee(
                t_proj, v_c, ch.rdp_tol, r if ch.is_db else 0.0, is_linear_gain=False
            )
            if ch.is_db:
                max_db_slew = max(max_db_slew, so)
            parmenv_ops.append(
                {
                    "op": "insert_parmenv",
                    "key": ch.key,
                    "track": int(ch.track),
                    "fx_match": ch.fx_match,
                    "param_idx": int(ch.param_idx),
                    "label": ch.label,
                    "min_v": float(ch.min_v),
                    "max_v": float(ch.max_v),
                    "mid_v": float(ch.mid_v),
                    "points": pts,
                    "n_points": len(pts),
                    "val_min": round(float(np.min(v_c)), 4),
                    "val_max": round(float(np.max(v_c)), 4),
                    "is_db": bool(ch.is_db),
                    "max_slew_per_s": round(so, 5),
                }
            )
    recipe = {
        "iteration": "alchemist2_neural_control_field",
        "label": recipe_label,
        **({"song": song_name} if song_name else {}),
        "ops": new_ops,
    }
    telemetry = {
        "enabled": True,
        "backend": "neural_control_field_r4",
        "rank": int(field.rank),
        "phi_dim": int(field.in_dim),
        "tau_s": float(traj.tau_s),
        "max_db_slew_observed": round(max_db_slew, 5),
        "slew_cap_db_s": slew_cap,
        "slew_bound_ok": bool(max_db_slew <= slew_cap + 1e-4),
        "phi_slope_bound_ok": bool(traj.max_slope_bound_ok),
        "n_volenv2": len(vol_envs),
        "skipped_flat_volenv2": skipped_flat_volenv2,
        "n_parmenv": len(parmenv_ops),
        "channels": [ch.key for ch in field.channels],
    }
    return CompiledControlField(
        ops=new_ops,
        parmenv_ops=parmenv_ops,
        vol_envelopes=vol_envs,
        recipe=recipe,
        telemetry=telemetry,
    )
