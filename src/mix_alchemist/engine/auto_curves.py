"""Context-Conditioned Smooth REAPER Automation (`VOLENV2` / `PARMENV`) — Pure CPU.

Low-rank smooth envelopes driven by a 4-D song-agnostic musical state trajectory:
    phi(t) = [lufs_4.5s(t), density(t), solo_active(t), climax(t)] in [0, 1]^4
    theta_k(t) = slew_limit(clip(theta_{k,0} + w_k^T phi(t), lo_k, hi_k))
"""

from __future__ import annotations

import copy
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import soundfile as sf
from scipy import ndimage, signal

from mix_alchemist.engine.dsp_plugin_spec import DSP_PLUGIN_SPECS, get_slider_val, set_slider_vals

MAX_DEFAULT_SLEW_DB_S: float = 0.18
MAX_CTRL_FIELD_SLEW_DB_S: float = 0.15
_MIX_KEYS = frozenset({"mix", "master", "full_mix", "orig", "master_mix"})
_SOLO_TOK = ("solo", "lead", "vocal", "vox", "melody")
_CLIM_TOK = ("rhythm", "kick", "snare", "cymbal", "oh", "overhead", "drum", "bass", "gtr_rhythm")
_CLIM_EX = ("solo", "lead", "pad", "ambient", "rain", "fx", "vox", "vocal")
_LEGACY_SWAP = {
    "alchemist/s2_quiet_elliptical_ms_eq": ("alchemist/elliptical_ms_eq", 10),
    "alchemist/s2_quiet_ms_tube": ("alchemist/ms_tube_side_sculpt", 9),
    "alchemist/s2_quiet_sub_contour": ("alchemist/sub_contour", 10),
}


class ArtistFXProtectionError(ValueError):
    """Raised when an automation spec targets a protected or pre-existing artist FX."""


@dataclass
class ParamCurveSpec:
    """Low-rank context curve spec compiling to a REAPER JSFX `<PARMENV>`."""

    track: int
    fx_match: str
    param_idx: int
    label: str
    min_v: float
    max_v: float
    mid_v: float
    theta0: float
    weights: tuple[float, ...]
    clip_lo: float | None = None
    clip_hi: float | None = None
    max_rate_per_s: float = 0.0
    rdp_tol: float | None = None
    is_db: bool | None = None
    slot_num: int | None = None

    def units_are_db(self) -> bool:
        if self.is_db is not None:
            return bool(self.is_db)
        lbl = self.label.lower()
        return "(db)" in lbl or " db" in lbl or lbl.endswith("db")


@dataclass
class VolRideSpec:
    """Low-rank context curve spec compiling to a native REAPER `<VOLENV2>`."""

    track: int
    label: str
    theta0_db: float
    weights_db: tuple[float, ...]
    clip_lo_db: float = -4.0
    clip_hi_db: float = 4.0
    max_rate_db_s: float = MAX_DEFAULT_SLEW_DB_S
    rdp_tol_lin: float = 0.003


def _smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    u = (
        np.clip((x - lo) / (hi - lo), 0.0, 1.0)
        if hi - lo > 1e-9
        else np.zeros_like(x, dtype=np.float64)
    )
    return u * u * (3.0 - 2.0 * u)


def _k_weight_sos(sr: int) -> np.ndarray:
    """ITU-R BS.1770 K-weighting cascade (pre-shelf + 38 Hz RLB high-pass)."""
    hp = signal.butter(2, 38.135, btype="high", fs=sr, output="sos")
    if sr == 48000:
        return np.vstack(
            [
                signal.tf2sos(
                    [1.53512485958697, -2.69169618940638, 1.19839281085285],
                    [1.0, -1.69065929318241, 0.73248077421585],
                ),
                hp,
            ]
        )
    g, w0 = 10.0 ** (3.999843853973347 / 40.0), 2.0 * math.pi * 1681.974450955533 / float(sr)
    cw, sw = math.cos(w0), math.sin(w0)
    sq = 2.0 * math.sqrt(g) * (sw / math.sqrt(2.0))
    b = np.array(
        [
            g * ((g + 1) + (g - 1) * cw + sq),
            -2.0 * g * ((g - 1) + (g + 1) * cw),
            g * ((g + 1) + (g - 1) * cw - sq),
        ]
    )
    a = np.array(
        [(g + 1) - (g - 1) * cw + sq, 2.0 * ((g - 1) - (g + 1) * cw), (g + 1) - (g - 1) * cw - sq]
    )
    return np.vstack([signal.tf2sos(b / a[0], a / a[0]), hp])


def _stereo64(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    return (
        np.stack([a, a], axis=1)
        if a.ndim == 1
        else (np.repeat(a, 2, axis=1) if a.shape[1] == 1 else a[:, :2])
    )


def _blk_pow(x: np.ndarray, n_h: int, hop: int, kw: bool) -> np.ndarray:
    b = x.reshape(n_h, hop, 2)
    return np.maximum(
        np.mean(b[:, :, 0] ** 2 + b[:, :, 1] ** 2, axis=1) if kw else np.mean(b * b, axis=(1, 2)),
        1e-12,
    )


def _frame_power_both(src: Path | str, hop_s: float) -> tuple[np.ndarray, np.ndarray, int]:
    with sf.SoundFile(str(src)) as f:
        sr_f = int(f.samplerate)
        hop = max(1, int(round(hop_s * sr_f)))
        n_h = int(f.frames) // hop
        if n_h == 0:
            z = np.array([1e-12])
            return z, z.copy(), sr_f
        sos = _k_weight_sos(sr_f)
        zi = np.zeros((sos.shape[0], 2, 2))
        out_r, out_k, idx = np.empty(n_h), np.empty(n_h), 0
        while idx < n_h:
            take = min(240, n_h - idx)
            x = _stereo64(f.read(take * hop, dtype="float32", always_2d=True))
            out_r[idx : idx + take] = _blk_pow(x, take, hop, False)
            xk, zi = signal.sosfilt(sos, x, axis=0, zi=zi)
            out_k[idx : idx + take] = _blk_pow(xk, take, hop, True)
            idx += take
    return out_r, out_k, sr_f


def _frame_power(
    src: np.ndarray | str | Path, sr: int, hop_s: float, kw: bool
) -> tuple[np.ndarray, int]:
    if isinstance(src, (str, Path)):
        r, k, sr_f = _frame_power_both(src, hop_s)
        return (k if kw else r), sr_f
    st = _stereo64(np.asarray(src))
    hop = max(1, int(round(hop_s * sr)))
    n_h = len(st) // hop
    if n_h == 0:
        return np.array([1e-12]), sr
    st = signal.sosfilt(_k_weight_sos(sr), st[: n_h * hop], axis=0) if kw else st[: n_h * hop]
    return _blk_pow(st, n_h, hop, kw), sr


def slew_limit_curve(
    times_s: np.ndarray, values: np.ndarray, max_rate_per_s: float, *, smooth_sigma_s: float = 1.5
) -> np.ndarray:
    """Enforce symmetric zero-phase slew bound |dv/dt| <= max_rate_per_s."""
    t, v = np.asarray(times_s, dtype=np.float64), np.asarray(values, dtype=np.float64)
    if max_rate_per_s <= 0 or len(t) <= 1:
        return v.copy()
    fwd, bwd = np.empty_like(v), np.empty_like(v)
    fwd[0], bwd[-1] = v[0], v[-1]
    for i in range(1, len(t)):
        s = max_rate_per_s * max(0.0, float(t[i] - t[i - 1]))
        fwd[i] = float(np.clip(v[i], fwd[i - 1] - s, fwd[i - 1] + s))
    for i in range(len(t) - 2, -1, -1):
        s = max_rate_per_s * max(0.0, float(t[i + 1] - t[i]))
        bwd[i] = float(np.clip(v[i], bwd[i + 1] - s, bwd[i + 1] + s))
    out = 0.5 * (fwd + bwd)
    if smooth_sigma_s > 0 and len(t) > 3:
        out = ndimage.gaussian_filter1d(
            out,
            sigma=max(1.0, smooth_sigma_s / max(float(np.median(np.diff(t))), 1e-3)),
            mode="nearest",
        )
    return out


def rdp_compress_envelope(
    times_s: np.ndarray, values: np.ndarray, tol: float, *, shape: int = 0, max_pts: int = 320
) -> list[tuple[float, float, int]]:
    """Compress 1-D curve (times_s, values) to REAPER (time, val, shape) points within `tol`."""
    n = len(times_s)
    if n <= 2:
        return [
            (round(float(times_s[i]), 3), round(float(values[i]), 6), int(shape)) for i in range(n)
        ]
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i0, i1 = stack.pop()
        if i1 <= i0 + 1:
            continue
        t0, t1, v0, v1 = (
            float(times_s[i0]),
            float(times_s[i1]),
            float(values[i0]),
            float(values[i1]),
        )
        err = np.abs(
            values[i0 + 1 : i1]
            - (v0 + (v1 - v0) * ((times_s[i0 + 1 : i1] - t0) / max(t1 - t0, 1e-12)))
        )
        rel = int(np.argmax(err))
        if float(err[rel]) > tol:
            idx = i0 + 1 + rel
            keep[idx] = True
            stack.extend(((i0, idx), (idx, i1)))
    idxs = np.flatnonzero(keep)
    if len(idxs) > max_pts and tol > 0:
        return rdp_compress_envelope(times_s, values, tol=tol * 1.5, shape=shape, max_pts=max_pts)
    return [(round(float(times_s[i]), 3), round(float(values[i]), 6), int(shape)) for i in idxs]


def measure_envelope_max_slew(
    points: Sequence[Sequence[float]], *, is_linear_gain: bool = False
) -> float:
    """Measure maximum |dv/dt| (or |d(dB)/dt| when is_linear_gain=True) across envelope segments."""
    max_s = 0.0
    for (t0, v0, *_), (t1, v1, *_) in zip(points, points[1:]):
        dt = float(t1) - float(t0)
        if dt > 1e-9:
            dv = (
                abs(20.0 * math.log10(max(float(v1), 1e-12) / max(float(v0), 1e-12)))
                if is_linear_gain
                else abs(float(v1) - float(v0))
            )
            max_s = max(max_s, dv / dt)
    return max_s


def extract_musical_state_trajectory(
    stems_by_role: Mapping[str, np.ndarray | str | Path],
    sr: int,
    hop_s: float = 0.25,
    tau_s: float = 4.5,
    *,
    max_slope_per_s: float = MAX_DEFAULT_SLEW_DB_S,
    song_t0_rpp: float = 0.0,
) -> dict[str, Any]:
    """Extract smooth 4-D state phi(t)=[lufs_4.5s, density, solo_active, climax] in [0, 1]^4."""
    if not stems_by_role or sr <= 0 or hop_s <= 0:
        raise ValueError("stems_by_role must be non-empty and sr/hop_s must be positive.")
    eff_tau = max(4.0, float(tau_s))
    mix_src = next((v for k, v in stems_by_role.items() if k.lower() in _MIX_KEYS), None)
    stems = [(k, v) for k, v in stems_by_role.items() if k.lower() not in _MIX_KEYS] or list(
        stems_by_role.items()
    )

    def _scan(it: tuple[str, np.ndarray | str | Path]) -> tuple[str, np.ndarray, np.ndarray | None]:
        if mix_src is None and isinstance(it[1], (str, Path)):
            r, k, _ = _frame_power_both(it[1], hop_s)
            return it[0], r, k
        p, _ = _frame_power(it[1], sr, hop_s, False)
        return it[0], p, None

    if len(stems) > 1 and any(isinstance(v, (str, Path)) for _, v in stems):
        with ThreadPoolExecutor(max_workers=min(8, len(stems))) as ex:
            scanned = list(ex.map(_scan, stems))
    else:
        scanned = [_scan(it) for it in stems]
    stem_pow = {r: p for r, p, _ in scanned}
    k_parts = [pk for _, _, pk in scanned if pk is not None]

    if mix_src is not None:
        mix_kpow, sr = _frame_power(mix_src, sr, hop_s, True)
    elif k_parts:
        mix_kpow = np.zeros(max(len(a) for a in k_parts))
        for a in k_parts:
            mix_kpow[: len(a)] += a
    else:
        arrs = [_stereo64(np.asarray(v)) for _, v in stems]
        mbuf = np.zeros((max(len(a) for a in arrs), 2))
        for a in arrs:
            mbuf[: len(a)] += a
        mix_kpow, sr = _frame_power(mbuf, sr, hop_s, True)

    n_h = len(mix_kpow)
    times_s = (np.arange(n_h, dtype=np.float64) + 0.5) * hop_s
    lufs_raw = -0.691 + 10.0 * np.log10(np.maximum(mix_kpow, 1e-12))
    soft_act, solo_pow, clim_pow, has_clim = np.zeros(n_h), np.zeros(n_h), np.zeros(n_h), False
    stem_rms: dict[str, np.ndarray] = {}
    for role, p in stem_pow.items():
        pad = np.full(n_h, -120.0)
        m = min(n_h, len(p))
        pad[:m] = 10.0 * np.log10(np.maximum(p[:m], 1e-12))
        stem_rms[role] = pad
        soft_act += _smoothstep(pad, -52.0, -34.0)
        rl = role.lower()
        if any(t in rl for t in _SOLO_TOK):
            solo_pow += 10.0 ** (pad / 10.0)
        if any(t in rl for t in _CLIM_TOK) and not any(e in rl for e in _CLIM_EX):
            clim_pow += 10.0 ** (pad / 10.0)
            has_clim = True
    if not has_clim:
        for rms in stem_rms.values():
            clim_pow += 10.0 ** (rms / 10.0)
    solo_db = 10.0 * np.log10(np.maximum(solo_pow, 1e-12))
    clim_db = 10.0 * np.log10(np.maximum(clim_pow, 1e-12))

    lufs_sm = ndimage.gaussian_filter1d(
        np.clip(lufs_raw, -54.0, 0.0), sigma=eff_tau / hop_s, mode="nearest"
    )
    dens_sm = ndimage.gaussian_filter1d(soft_act, sigma=eff_tau / hop_s, mode="nearest")
    solo_sm = ndimage.gaussian_filter1d(
        np.clip(solo_db, -60.0, 0.0), sigma=max(4.0, 0.90 * eff_tau) / hop_s, mode="nearest"
    )
    clim_sm = ndimage.gaussian_filter1d(
        np.clip(clim_db, -60.0, 0.0), sigma=max(4.5, 1.15 * eff_tau) / hop_s, mode="nearest"
    )

    aud = lufs_sm > (float(np.percentile(lufs_sm, 95)) - 26.0)
    aud = aud if np.any(aud) else np.ones_like(lufs_sm, dtype=bool)
    n_stems = len(stem_rms)
    l_hi = float(np.percentile(lufs_sm[aud], 90))
    l_lo = max(float(np.percentile(lufs_sm, 12)), l_hi - 14.0)
    d_lo = max(0.08 * n_stems, float(np.percentile(dens_sm, 12)))
    d_hi = max(d_lo + max(0.5, 0.15 * n_stems), float(np.percentile(dens_sm[aud], 88)))
    s_hi = float(np.percentile(solo_sm, 95))
    s_lo = max(-48.0, s_hi - 18.0)
    c_hi = float(np.percentile(clim_sm[aud], 90))
    c_lo = max(float(np.percentile(clim_sm, 25)), c_hi - 11.0)

    p0, p1 = _smoothstep(lufs_sm, l_lo, l_hi), _smoothstep(dens_sm, d_lo, d_hi)
    p2 = _smoothstep(solo_sm, s_lo, s_hi) if s_hi > -47.5 else np.zeros_like(p0)
    p3 = _smoothstep(clim_sm, c_lo, c_hi) * np.sqrt(np.clip(p0 * p1, 0.0, 1.0))
    phi = np.stack([p0, p1, p2, p3], axis=1)
    post_sig = max(2.25, 0.5 * eff_tau) / hop_s
    for j in range(4):
        phi[:, j] = ndimage.gaussian_filter1d(phi[:, j], sigma=post_sig, mode="nearest")
        if (
            max_slope_per_s > 0
            and n_h > 1
            and float(np.max(np.abs(np.diff(phi[:, j])) / hop_s)) > max_slope_per_s
        ):
            phi[:, j] = slew_limit_curve(
                times_s, phi[:, j], max_slope_per_s * 0.98, smooth_sigma_s=1.0
            )
    phi = np.clip(phi, 0.0, 1.0)
    slopes = [
        float(np.max(np.abs(np.diff(phi[:, j])) / hop_s)) if n_h > 1 else 0.0 for j in range(4)
    ]
    return {
        "times_s": times_s,
        "t_song": times_s,
        "phi": phi,
        "names": ("lufs_4.5s", "density", "solo_active", "climax"),
        "sr": int(sr),
        "hop_s": float(hop_s),
        "tau_s": eff_tau,
        "song_t0_rpp": float(song_t0_rpp),
        "n_stems": n_stems,
        "max_slope_per_s": [round(s, 5) for s in slopes],
        "max_slope_bound_ok": bool(max(slopes) <= max_slope_per_s + 1e-6),
        "raw": {
            "lufs_db": lufs_raw,
            "active_count": soft_act,
            "solo_db": solo_db,
            "climax_db": clim_db,
        },
    }


def discover_protected_fx_from_rpp(rpp_path: str | Path) -> list[dict[str, Any]]:
    """Discover automated or pre-existing non-Alchemist artist FX slots from an .rpp."""
    from reaper_kit.rpp.indexer import RppIndex

    with RppIndex(Path(rpp_path)) as idx:
        aids = {
            int(e["fx_id"])
            for e in idx.get_all_envelopes(active_only=False)
            if e.get("fx_id") is not None and int(e.get("point_count") or 0) > 0
        }
        return [
            {
                "track": int(fx["track_idx"]),
                "slot": int(fx["slot_idx"]) + 1,
                "name": fx.get("custom_name") or fx.get("name") or "",
            }
            for fx in idx.get_fx()
            if int(fx["id"]) in aids
            or fx.get("has_wet_env")
            or fx.get("has_bypass_env")
            or not str(fx.get("name", "")).lower().startswith("js: alchemist/")
        ]


def _find_op_track(
    base_ops: Sequence[Mapping[str, Any]] | None, token: str
) -> tuple[int, str] | None:
    for op in base_ops or ():
        if op.get("op") == "insert_jsfx":
            cn = str(op.get("custom_name") or "")
            if token in cn.lower() or token in str(op.get("js_path") or "").lower():
                return int(op.get("track", 0)), cn or str(op.get("js_path"))
    return None


def default_curve_specs(
    *,
    width_climax_db: float = 0.80,
    width_mid_db: float = 0.25,
    tube_drive_max: float = 0.0,
    tube_air_max: float = 0.0,
    lim_drive_mid_db: float = -0.35,
    lim_drive_climax_db: float = 0.35,
    lim_ceiling_dbtp: float = -1.25,
    solo_pocket_dip_db: float = -0.55,
    lead_climax_boost_db: float = 0.60,
    quiet_trim_comp_db: Mapping[int, float] | None = None,
    base_ops: Sequence[Mapping[str, Any]] | None = None,
    role_tracks: Mapping[str, int] | None = None,
    protected_vol_tracks: Sequence[int] | None = None,
    max_slew_db_s: float = MAX_DEFAULT_SLEW_DB_S,
) -> tuple[list[ParamCurveSpec], list[VolRideSpec], dict[str, Any]]:
    """Phase-safe continuous context curves + up to 8-role unprotected VOLENV2 rides (±2.0 dB)."""
    del base_ops
    s = (
        min(float(max_slew_db_s), MAX_DEFAULT_SLEW_DB_S)
        if max_slew_db_s > 0
        else MAX_DEFAULT_SLEW_DB_S
    )
    ps: list[ParamCurveSpec] = [
        ParamCurveSpec(
            0,
            "Alchemist:master_elliptical@master",
            6,
            "Side Air Shelf 4.0kHz (dB)",
            -4.0,
            4.0,
            0.0,
            0.0,
            (-0.15, 0.0, 0.0, -0.30),
            -0.80,
            0.40,
            s,
            0.02,
            True,
        ),
        ParamCurveSpec(
            0,
            "Alchemist:master_elliptical@master",
            7,
            "Broadband Side Width (dB)",
            -3.0,
            4.0,
            0.5,
            0.0,
            (width_mid_db, 0.0, 0.0, width_climax_db - width_mid_db),
            -0.50,
            1.50,
            s,
            0.02,
            True,
        ),
        ParamCurveSpec(
            0,
            "Alchemist:master_sub_contour@master",
            2,
            "Gain (dB)",
            -6.0,
            6.0,
            0.0,
            0.0,
            (0.0, 0.0, 0.0, 0.18),
            0.0,
            0.35,
            0.08,
            0.01,
            True,
        ),
        ParamCurveSpec(
            0,
            "Alchemist:master_auto_drive@master",
            0,
            "Adjustment (dB)",
            -120.0,
            60.0,
            0.0,
            0.0,
            (lim_drive_mid_db, 0.0, 0.0, lim_drive_climax_db),
            -2.0,
            1.2,
            s,
            0.02,
            True,
        ),
    ]
    if tube_drive_max > 0.0:
        ps.append(
            ParamCurveSpec(
                0,
                "Alchemist:master_tube@master",
                0,
                "Mid Triode Drive (%)",
                0.0,
                100.0,
                50.0,
                0.0,
                (0.40 * tube_drive_max, 0.0, 0.0, 0.60 * tube_drive_max),
                0.0,
                tube_drive_max,
                2.0,
                0.25,
                False,
            )
        )
    if tube_air_max > 0.0:
        ps.append(
            ParamCurveSpec(
                0,
                "Alchemist:master_tube@master",
                2,
                "Side Pentode Air (%)",
                0.0,
                100.0,
                50.0,
                0.0,
                (0.40 * tube_air_max, 0.0, 0.0, 0.60 * tube_air_max),
                0.0,
                tube_air_max,
                0.35,
                0.05,
                False,
            )
        )
    vr: list[VolRideSpec] = []
    prot_vol = {int(t) for t in (protected_vol_tracks or ())}
    rt = {
        str(k).lower(): int(v)
        for k, v in (role_tracks or {}).items()
        if v is not None and int(v) > 0 and int(v) not in prot_vol
    }
    used_tids: set[int] = set()
    role_ride_defs: tuple[
        tuple[tuple[str, ...], str, float, tuple[float, float, float, float], float, float], ...
    ] = (
        (
            ("rhythm_guitars", "rhythm_gtr", "gtr_rhythm", "guitars", "guitar"),
            "solo_pocket",
            0.0,
            (0.20, 0.0, solo_pocket_dip_db, 0.45),
            -1.8,
            1.5,
        ),
        (
            (
                "lead_guitars",
                "lead_guitar",
                "lead_gtr",
                "lead_vocals",
                "lead_vocal",
                "synths_leads",
                "synth_lead",
                "lead",
            ),
            "lead_climax_ride",
            0.0,
            (0.0, 0.0, lead_climax_boost_db, 0.20),
            -0.5,
            2.0,
        ),
        (("drums", "drum_bus"), "drums_climax_ride", 0.0, (0.15, 0.10, 0.0, 0.45), -1.2, 1.5),
        (
            ("bass", "bass_bus", "bass_amp", "bass_di"),
            "bass_peak_ride",
            0.0,
            (0.35, 0.15, 0.0, 0.70),
            -1.5,
            2.0,
        ),
        (("kick",), "kick_peak_ride", 0.0, (0.15, 0.10, -0.10, 0.45), -1.5, 1.8),
        (("snare",), "snare_peak_ride", 0.0, (0.10, 0.15, -0.10, 0.40), -1.5, 1.8),
        (
            ("clean_guitars", "clean_gtr", "acoustic_guitars", "acoustic_gtr"),
            "clean_gtr_quiet_ride",
            0.35,
            (-0.55, -0.35, 0.0, -0.45),
            -1.8,
            2.0,
        ),
        (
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
            "synths_section_ride",
            0.0,
            (-0.30, -0.15, 0.35, 0.15),
            -1.8,
            2.0,
        ),
    )
    for keys, suffix, t0_db, w4, lo_db, hi_db in role_ride_defs:
        tid = next((rt[k] for k in keys if k in rt and rt[k] not in used_tids), None)
        if tid is not None:
            used_tids.add(tid)
            vr.append(VolRideSpec(tid, f"T{tid}_{suffix}", t0_db, w4, lo_db, hi_db, s, 0.003))
    for tid, cdb in (quiet_trim_comp_db or {}).items():
        if abs(float(cdb)) > 1e-6 and int(tid) not in prot_vol and int(tid) not in used_tids:
            c = float(cdb)
            vr.append(
                VolRideSpec(
                    int(tid),
                    f"T{tid}_quiet_transparency",
                    c,
                    (-0.55 * c, -0.50 * c, 0.0, 0.0),
                    min(0.0, c),
                    max(0.0, c),
                    s,
                    0.003,
                )
            )
    return ps, vr, {"lim_ceiling_dbtp": lim_ceiling_dbtp}


def _guard_artist_fx(
    spec: ParamCurveSpec,
    inserted: list[tuple[int, str, str]],
    prot_slots: set[tuple[int, int]],
    prot_names: set[tuple[int, str]],
) -> bool:
    t, fm = int(spec.track), str(spec.fx_match).strip().lower()
    if spec.slot_num is not None and (t, int(spec.slot_num)) in prot_slots:
        raise ArtistFXProtectionError(
            f"Refusing PARMENV on protected artist creative FX T{t}#{spec.slot_num}."
        )
    if any(pt == t and pn and (pn in fm or fm in pn) for pt, pn in prot_names):
        raise ArtistFXProtectionError(
            f"Refusing PARMENV on protected artist FX T{t}:{spec.fx_match}."
        )
    matched = any(it == t and (fm in cn or fm in jp) for it, cn, jp in inserted)
    if not matched and not fm.startswith("alchemist:"):
        raise ArtistFXProtectionError(
            f"Refusing PARMENV on non-Alchemist / pre-existing artist FX T{t}:{spec.fx_match}."
        )
    return matched


def compile_context_automation_ops(
    phi: np.ndarray,
    times_s: np.ndarray,
    curve_specs: Sequence[ParamCurveSpec | VolRideSpec] | Mapping[str, Any] | None,
    base_ops: Sequence[dict[str, Any]],
    *,
    song_t0_rpp: float = 0.0,
    max_slew_db_s: float = MAX_DEFAULT_SLEW_DB_S,
    lim_ceiling_dbtp: float = -1.25,
    zero_artist_fx_touches: bool = True,
    protected_fx: Sequence[Mapping[str, Any]] | None = None,
    protected_vol_tracks: Sequence[int] | None = None,
    src_rpp: str | Path | None = None,
    role_tracks: Mapping[str, int] | None = None,
    recipe_label: str = "Alchemist 2.0 Context Auto-Curves",
    song_name: str | None = None,
) -> dict[str, Any]:
    """Compile smooth slew-capped (<= 0.18 dB/s) REAPER VOLENV2 / PARMENV recipe ops."""
    phi_a, t_s = np.asarray(phi, dtype=np.float64), np.asarray(times_s, dtype=np.float64)
    if phi_a.ndim != 2 or phi_a.shape[1] not in (4, 8) or len(phi_a) != len(t_s):
        raise ValueError(
            f"Expected phi (T, 4|8) matching times_s (T,), got {phi_a.shape} vs {t_s.shape}."
        )

    def _proj(w: Sequence[float]) -> np.ndarray:
        wa = np.asarray(w, dtype=np.float64)
        return (
            phi_a[:, : len(wa)] @ wa if len(wa) <= phi_a.shape[1] else phi_a @ wa[: phi_a.shape[1]]
        )

    t_proj, slew_cap = (
        t_s + float(song_t0_rpp),
        (
            min(float(max_slew_db_s), MAX_DEFAULT_SLEW_DB_S)
            if max_slew_db_s > 0
            else MAX_DEFAULT_SLEW_DB_S
        ),
    )
    if curve_specs is None:
        param_specs, vol_rides, _ = default_curve_specs(
            lim_ceiling_dbtp=lim_ceiling_dbtp,
            base_ops=base_ops,
            role_tracks=role_tracks,
            protected_vol_tracks=protected_vol_tracks,
            max_slew_db_s=slew_cap,
        )
    elif isinstance(curve_specs, Mapping):
        param_specs, vol_rides = (
            list(curve_specs.get("param_specs", ())),
            list(curve_specs.get("vol_rides", ())),
        )
    else:
        param_specs, vol_rides = (
            [s for s in curve_specs if isinstance(s, ParamCurveSpec)],
            [s for s in curve_specs if isinstance(s, VolRideSpec)],
        )
    prot_slots, prot_names = set(), set()
    for pfx in list(protected_fx or ()) + (
        discover_protected_fx_from_rpp(src_rpp) if src_rpp else []
    ):
        pt = int(pfx.get("track", pfx.get("track_idx", -1)))
        if pfx.get("slot") is not None or pfx.get("fx_slot") is not None:
            prot_slots.add((pt, int(pfx.get("slot", pfx.get("fx_slot")))))
        prot_names.update(
            (pt, str(pfx[nk]).strip().lower())
            for nk in ("name", "fx", "fx_name", "custom_name")
            if pfx.get(nk)
        )
    prot_vol = {int(t) for t in (protected_vol_tracks or ())}
    wants_drv = any("master_auto_drive" in ps.fx_match.lower() for ps in param_specs)
    has_drv = any(
        o.get("op") == "insert_jsfx"
        and "master_auto_drive" in str(o.get("custom_name", "")).lower()
        for o in base_ops
    )
    drv_op = {
        "op": "insert_jsfx",
        "track": 0,
        "js_path": "utility/volume",
        "sliders": [0.0, 24.0],
        "custom_name": "Alchemist:master_auto_drive@master",
        "bypassed": False,
        "note": "Auto-curves sample-accurate pre-limiter drive (PARMENV 0)",
    }
    new_ops, replaced = [], []
    for op in base_ops:
        op2 = copy.deepcopy(op)
        if zero_artist_fx_touches and op2.get("op") == "set_fx_bypass":
            bt, bfl = int(op2.get("track", -1)), str(op2.get("fx", "")).strip().lower()
            bsl = int(bfl[1:]) if bfl.startswith("#") and bfl[1:].isdigit() else None
            if (
                bfl.startswith(("vst:", "vst3:", "au:", "js:", "#"))
                or (bt, bfl) in prot_names
                or (bsl is not None and (bt, bsl) in prot_slots)
            ):
                continue
        if op2.get("op") == "insert_jsfx":
            jp, sl = str(op2.get("js_path", "")), list(op2.get("sliders", []))
            if jp in _LEGACY_SWAP:
                op2["js_path"], n_sl = _LEGACY_SWAP[jp]
                op2["sliders"] = sl[:n_sl]
                replaced.append(f"T{op2['track']}:{jp}->{op2['js_path'].split('/')[-1]}")
            elif jp == "alchemist/spectral_tilt_microeq_v2":
                if len(sl) >= DSP_PLUGIN_SPECS[jp].n_sliders:
                    set_slider_vals(
                        op2,
                        {"quiet_guard_pct": 0.0, "quiet_bypass_db": -38.0, "loud_active_db": -22.0},
                    )
            elif jp == "alchemist/s2_macro_arc_leveler":
                replaced.append(f"T{op2['track']}:{jp}->DELETED")
                continue
            elif jp in ("alchemist/s2_quiet_adaptive_limiter", "alchemist/adaptive_dual_limiter"):
                if wants_drv and not has_drv:
                    new_ops.append(copy.deepcopy(drv_op))
                    has_drv = True
                lim_jp = "alchemist/adaptive_dual_limiter"
                op2["js_path"] = lim_jp
                op2["sliders"] = DSP_PLUGIN_SPECS[lim_jp].pack_sliders(
                    input_drive_db=0.0,
                    opto_gr_cap_db=float(get_slider_val(lim_jp, sl, "opto_gr_cap_db", 1.3)),
                    sub_shave_db=float(get_slider_val(lim_jp, sl, "sub_shave_db", 0.43)),
                    trans_rel_ms=max(5.0, float(get_slider_val(lim_jp, sl, "trans_rel_ms", 8.5))),
                    sust_rel_ms=min(220.0, float(get_slider_val(lim_jp, sl, "sust_rel_ms", 130.0))),
                    chan_link_pct=100.0,
                    tp_ceiling_db=float(lim_ceiling_dbtp),
                    wet_pct=100.0,
                    bb_clip_amt=0.0,
                )
                if jp == "alchemist/s2_quiet_adaptive_limiter":
                    replaced.append(f"T{op2['track']}:{jp}->adaptive_dual_limiter")
        new_ops.append(op2)
    if wants_drv and not has_drv:
        new_ops.append(copy.deepcopy(drv_op))
    inserted = [
        (
            int(o.get("track", 0)),
            str(o.get("custom_name", "")).lower(),
            str(o.get("js_path", "")).lower(),
        )
        for o in new_ops
        if o.get("op") == "insert_jsfx"
    ]

    vol_envs, parmenv_ops, max_db_slew = [], [], 0.0
    for vr in vol_rides:
        if int(vr.track) == 0 or int(vr.track) in prot_vol:
            raise ArtistFXProtectionError(
                f"Refusing VOLENV2 on protected/master track T{vr.track} ({vr.label})."
            )
        r = min(float(vr.max_rate_db_s), slew_cap) if vr.max_rate_db_s > 0 else slew_cap
        db_c = np.clip(
            slew_limit_curve(
                t_s,
                np.clip(vr.theta0_db + _proj(vr.weights_db), vr.clip_lo_db, vr.clip_hi_db),
                r * 0.94,
            ),
            vr.clip_lo_db,
            vr.clip_hi_db,
        )
        cur_tol = max(1e-6, float(vr.rdp_tol_lin))
        pts = list(rdp_compress_envelope(t_proj, 10.0 ** (db_c / 20.0), tol=cur_tol))
        so = measure_envelope_max_slew(pts, is_linear_gain=True)
        for _ in range(4):
            if so <= r + 1e-5:
                break
            cur_tol *= 0.35
            pts = list(rdp_compress_envelope(t_proj, 10.0 ** (db_c / 20.0), tol=cur_tol))
            so = measure_envelope_max_slew(pts, is_linear_gain=True)
        if float(song_t0_rpp) > 0.0:
            p_in, p_out = (
                max(4.0, abs(float(db_c[0])) / (r * 0.92) + 0.5),
                max(4.0, abs(float(db_c[-1])) / (r * 0.92) + 0.5),
            )
            if pts[0][0] > p_in + 0.1:
                pts = [(0.0, 1.0, 0), (round(pts[0][0] - p_in, 3), 1.0, 0)] + pts
            pts.append((round(pts[-1][0] + p_out, 3), 1.0, 0))
            so = measure_envelope_max_slew(pts, is_linear_gain=True)
        max_db_slew = max(max_db_slew, so)
        vol_envs.append(
            {
                "track": int(vr.track),
                "label": vr.label,
                "points": pts,
                "n_points": len(pts),
                "db_min": round(float(np.min(db_c)), 4),
                "db_max": round(float(np.max(db_c)), 4),
                "max_slew_db_s": round(so, 5),
            }
        )
        new_ops.append(
            {
                "op": "insert_vol_automation",
                "track": int(vr.track),
                "env_tag": "VOLENV2",
                "points": pts,
                "note": f"Auto-curves VOLENV2 ({vr.label}, slew<={r:.2f}dB/s, {len(pts)} pts)",
            }
        )

    for ps in param_specs:
        if not _guard_artist_fx(ps, inserted, prot_slots, prot_names):
            continue
        is_db = ps.units_are_db()
        lo = ps.min_v if ps.clip_lo is None else max(ps.min_v, ps.clip_lo)
        hi = ps.max_v if ps.clip_hi is None else min(ps.max_v, ps.clip_hi)
        v_c = np.clip(ps.theta0 + _proj(ps.weights), lo, hi)
        r = (
            min(ps.max_rate_per_s, slew_cap)
            if (is_db and ps.max_rate_per_s > 0)
            else (slew_cap if is_db else ps.max_rate_per_s)
        )
        if r > 0:
            v_c = np.clip(slew_limit_curve(t_s, v_c, r * 0.99), lo, hi)
        pts = rdp_compress_envelope(
            t_proj, v_c, tol=ps.rdp_tol if ps.rdp_tol is not None else max(1e-4, 0.008 * (hi - lo))
        )
        so = measure_envelope_max_slew(pts, is_linear_gain=False)
        if is_db:
            max_db_slew = max(max_db_slew, so)
        parmenv_ops.append(
            {
                "op": "insert_parmenv",
                "track": int(ps.track),
                "fx_match": ps.fx_match,
                "param_idx": int(ps.param_idx),
                "label": ps.label,
                "min_v": float(ps.min_v),
                "max_v": float(ps.max_v),
                "mid_v": float(ps.mid_v),
                "points": pts,
                "n_points": len(pts),
                "val_min": round(float(np.min(v_c)), 4),
                "val_max": round(float(np.max(v_c)), 4),
                "is_db": is_db,
                "max_slew_per_s": round(so, 5),
            }
        )

    recipe = {
        "iteration": "alchemist2_auto_curves",
        "label": recipe_label,
        **({"song": song_name} if song_name else {}),
        "ops": new_ops,
    }
    return {
        "ops": new_ops,
        "parmenv_ops": parmenv_ops,
        "parmenvs": parmenv_ops,
        "vol_envelopes": vol_envs,
        "recipe": recipe,
        "replaced_plugins": replaced,
        "telemetry": {
            "max_db_slew_observed": round(max_db_slew, 5),
            "slew_cap_db_s": slew_cap,
            "slew_bound_ok": bool(max_db_slew <= slew_cap + 1e-4),
            "n_volenv2": len(vol_envs),
            "n_parmenv": len(parmenv_ops),
            "n_replaced_legacy": len(replaced),
        },
    }


def run_jsfx_automated(
    js_path: str,
    base_sliders: Sequence[float | None],
    param_trajs: Mapping[int, np.ndarray],
    x: np.ndarray,
    sr: int,
    block_size: int = 512,
) -> np.ndarray:
    """Run a JSFX with block-by-block slider automation (11.6 ms @ 44.1 kHz)."""
    from reaper_kit.render import renderer as hfm
    from reaper_kit.render import ysfx as ysfx_py

    proc = ysfx_py.JSFXProcessor(hfm.resolve_jsfx(js_path), sr=sr, block_size=block_size)
    try:
        sl = {i: float(v) for i, v in enumerate(base_sliders) if v is not None}
        sl.update({int(pi): float(arr[0]) for pi, arr in param_trajs.items()})
        proc.set_sliders(sl)
        proc.reset()
        n_f, n_ch = x.shape
        pdc = proc.pdc_delay
        x64 = np.ascontiguousarray(x, dtype=np.float64)
        ib = np.vstack([x64, np.zeros((pdc, n_ch))]) if pdc > 0 else x64
        ob = np.empty_like(ib)
        for s0 in range(0, len(ib), block_size):
            s1 = min(len(ib), s0 + block_size)
            mid = min(n_f - 1, (s0 + s1) // 2)
            for pi, arr in param_trajs.items():
                sl[int(pi)] = float(arr[mid])
            proc.set_sliders(sl)
            ob[s0:s1] = proc.process(ib[s0:s1], reset=False, compensate_pdc=False)
        return ob[pdc : pdc + n_f] if pdc > 0 else ob
    finally:
        proc.close()


def apply_compiled_to_graph(base_g: Any, compiled: Mapping[str, Any]) -> Any:
    """Apply compiled recipe + VOLENV2 + JSFX PARMENVs to an hfm.Graph."""
    g = base_g.clone()
    g.envs, g.env_voltypes = dict(g.envs), dict(g.env_voltypes)
    g.apply_ops([o for o in compiled["recipe"]["ops"] if o.get("op") != "insert_vol_automation"])
    for vi, ve in enumerate(compiled["vol_envelopes"]):
        tr = g.tracks[g.tid(int(ve["track"]))]
        if tr["volenv"] is not None:
            raise ArtistFXProtectionError(
                f"Refusing to overwrite existing artist VOLENV2 on T{ve['track']}."
            )
        eid = f"auto_vol_{vi}_T{ve['track']}"
        g.envs[eid], g.env_voltypes[eid], tr["volenv"] = (
            [(float(a), float(b), int(c)) for a, b, c in ve["points"]],
            0,
            eid,
        )
    for pi, pe in enumerate(compiled["parmenvs"]):
        ot = int(pe["track"])
        eid = f"auto_parm_{pi}_T{ot}_p{pe['param_idx']}"
        g.envs[eid], g.env_voltypes[eid] = (
            [(float(a), float(b), int(c)) for a, b, c in pe["points"]],
            0,
        )
        g.fx_list(ot)[g.find_fx(ot, pe["fx_match"])]["param_envs"][str(pe["param_idx"])] = eid
    return g


def compile_to_native_rpp(
    src_rpp: Path, out_rpp: Path, compiled: Mapping[str, Any]
) -> dict[str, Any]:
    """Compile recipe + VOLENV2 + native JSFX <PARMENV> blocks into a validated .rpp."""
    from reaper_kit.rpp import patcher as patcher_mod

    stage1 = out_rpp.with_suffix(".stage1.rpp")
    res1 = patcher_mod.apply_patch_recipe(
        src_rpp, stage1, compiled["recipe"], allow_shared=True, dry_run=False, quiet=True
    )
    p2, spliced = patcher_mod.RppPatcher(stage1), 0
    with patcher_mod.RppIndex(stage1) as idx:
        fx_rows = idx.get_fx()
        for pe in compiled["parmenvs"]:
            tidx, ms = int(pe["track"]), str(pe["fx_match"]).lower()
            cand = [
                r
                for r in fx_rows
                if int(r["track_idx"]) == tidx
                and (
                    ms in str(r.get("custom_name") or "").lower()
                    or ms in str(r.get("name") or "").lower()
                )
            ]
            if not cand:
                raise ValueError(f"PARMENV target not found in .rpp: T{tidx} {pe['fx_match']}")
            p2.insert_at(
                int(cand[-1]["byte_end"]),
                patcher_mod.build_parmenv_block(
                    str(pe["param_idx"]),
                    [(float(a), float(b), int(c)) for a, b, c in pe["points"]],
                    label=str(pe["label"]),
                    min_v=float(pe["min_v"]),
                    max_v=float(pe["max_v"]),
                    mid_v=float(pe["mid_v"]),
                    indent="  " if tidx == 0 else "    ",
                    eol=p2.eol,
                ),
            )
            spliced += 1
    p2.save_copy(out_rpp)
    stage1.unlink(missing_ok=True)
    patcher_mod.validate_rpp_balance(out_rpp)
    return {
        "out_rpp": str(out_rpp),
        "rpp_balance_ok": True,
        "parmenvs_spliced": spliced,
        "artist_fx_touches": len(res1.get("artist_fx_touches") or []),
        "applied_ops": len(res1.get("applied_ops") or []),
    }
