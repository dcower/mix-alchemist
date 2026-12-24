"""8-D musical-state trajectory extraction and low-rank `NeuralMixControlField` model."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage, signal

from mix_alchemist.engine import auto_curves as ac
from mix_alchemist.engine.bounded_param import bounded_tanh_asym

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
