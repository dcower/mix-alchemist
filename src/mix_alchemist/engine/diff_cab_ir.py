"""Differentiable Asymmetric Cab-IR Simplex (`DiffCabIR`) — Breakthrough #3.

Song-agnostic studio cabinet IR bank loader, exact O(N log N) rFFT/irFFT
independent L/R Gumbel-Softmax / softmax simplex mixer with explicit L/R
asymmetry reward and zero-comb spectral smoothness regularization, temperature
annealing, discrete pair snapping, and JUCE VC2! cab-model export metadata.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as sp_sig
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from mix_alchemist.engine.diff_ar_ops import next_fft_size

_LOG = logging.getLogger(__name__)

SR_DEFAULT: int = 44100
DEFAULT_N_TAPS: int = 1024
MIN_TAPS: int = 256
MAX_TAPS: int = 4096
AUDIO_EXTS: frozenset[str] = frozenset({".wav", ".flac", ".aif", ".aiff"})
_CACHE_ROOT = (
    Path(os.environ["ALCHEMIST_CACHE_DIR"]).expanduser()
    if os.environ.get("ALCHEMIST_CACHE_DIR")
    else Path(__file__).resolve().parents[1] / ".rpp_cache"
)
DEFAULT_CAB_IR_BANK_DIR: Path = _CACHE_ROOT / "cab_ir_bank"

_LEAD_EXCLUDE_TOKS: tuple[str, ...] = (
    "lead",
    "solo",
    "clean",
    "acoustic",
    "ambient",
    "fx",
    "delay",
    "reverb",
    "octave",
)
_LEFT_TOKS: tuple[str, ...] = ("_l", " l", "-l", "left", "l_", "l-")
_RIGHT_TOKS: tuple[str, ...] = ("_r", " r", "-r", "right", "r_", "r-")

# Song-agnostic curated M=12 studio cabinet catalog: (name, family, vc2_effect_id, mic_x, mic_y, mic_dist, lev1_db)
_STUDIO_CAB_ROWS: tuple[tuple[str, str, str, float, float, float, float], ...] = (
    ("cab_tight_pro_412_a", "4x12", "CAB_TIGHT_PRO_412", 0.35, 0.45, 0.12, -6.0),
    ("cab_modern_412_a", "4x12", "CAB_MODERN_412", 0.40, 0.50, 0.10, -6.0),
    ("cab_oversized_412_a", "4x12", "CAB_OVERSIZED_412", 0.32, 0.48, 0.14, -5.5),
    ("cab_brit_angled_412_a", "4x12", "CAB_BRIT_ANGLED_412", 0.45, 0.50, 0.15, -7.0),
    ("cab_brit_straight_412_b", "4x12", "CAB_BRIT_STRAIGHT_412", 0.38, 0.46, 0.12, -6.0),
    ("cab_bright_heavy_412_a", "4x12", "CAB_BRIGHT_HEAVY_412", 0.36, 0.50, 0.14, -6.0),
    ("cab_boutique_412_ab", "4x12", "CAB_BOUTIQUE_412", 0.34, 0.48, 0.12, -5.0),
    ("cab_dark_scooped_412", "4x12", "CAB_DARK_SCOOPED_412", 0.37, 0.45, 0.13, -6.0),
    ("cab_frontloaded_412", "4x12", "CAB_FRONTLOADED_412", 0.30, 0.48, 0.11, -6.0),
    ("cab_heavy_412", "4x12", "CAB_HEAVY_412", 0.38, 0.50, 0.12, -6.0),
    ("cab_classic_clean_412", "4x12", "CAB_CLASSIC_CLEAN_412", 0.42, 0.50, 0.15, -6.5),
    ("cab_modern_212_a", "2x12", "CAB_MODERN_212", 0.45, 0.50, 0.12, -6.0),
)
DEFAULT_STUDIO_CAB_CATALOG: tuple[dict[str, Any], ...] = tuple(
    {
        "name": nm,
        "cab_family": fam,
        "vc2_effect_id": eid,
        "vc2_alt_effect_id": eid.lower(),
        "mic_defaults": {
            "mic,0,x": mx,
            "mic,0,y": my,
            "mic,0,dist": md,
            "lev,mic0": 0.0,
            "lev,mic1": lv1,
        },
    }
    for nm, fam, eid, mx, my, md, lv1 in _STUDIO_CAB_ROWS
)


@dataclass(frozen=True)
class CabIRSpec:
    """Typed metadata for one normalized studio cabinet IR in a bank."""

    name: str
    wav_path: str | None = None
    sr: int = SR_DEFAULT
    n_taps: int = DEFAULT_N_TAPS
    channels: int = 1
    cab_family: str = "4x12"
    comb_score_db: float = 0.0
    vc2_effect_id: str | None = None
    vc2_alt_effect_id: str | None = None
    vc2_attrs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CabIRBank:
    """Loaded bank of M trimmed and energy-normalized studio cabinet IRs `(M, 2, L)`."""

    specs: tuple[CabIRSpec, ...]
    irs: np.ndarray
    sr: int = SR_DEFAULT
    n_taps: int = DEFAULT_N_TAPS
    source_dir: str | None = None

    def __post_init__(self) -> None:
        arr = np.asarray(self.irs, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[1] != 2:
            raise ValueError(f"CabIRBank.irs must have shape (M, 2, L), got {arr.shape}")
        if arr.shape[0] != len(self.specs) or arr.shape[0] < 2:
            raise ValueError(
                f"CabIRBank requires >= 2 matching specs/irs, got {len(self.specs)} vs {arr.shape[0]}"
            )
        if arr.shape[2] != self.n_taps or not np.all(np.isfinite(arr)):
            raise ValueError(
                f"CabIRBank invalid taps ({arr.shape[2]} vs {self.n_taps}) or non-finite IRs"
            )
        object.__setattr__(self, "irs", np.ascontiguousarray(arr, dtype=np.float32))

    @property
    def n_cabs(self) -> int:
        return len(self.specs)

    @property
    def names(self) -> list[str]:
        return [s.name for s in self.specs]

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "sr": int(self.sr),
            "n_taps": int(self.n_taps),
            "n_cabs": self.n_cabs,
            "source_dir": self.source_dir,
            "cabs": [s.to_dict() for s in self.specs],
        }


@dataclass(frozen=True)
class CabSimplexSnapResult:
    """Discrete winning `(cab_L*, cab_R*)` selection, simplex weights, and VC2 export metadata."""

    cab_l_idx: int
    cab_r_idx: int
    cab_l_name: str
    cab_r_name: str
    weights_l: list[float]
    weights_r: list[float]
    cab_names: list[str]
    asymmetric: bool
    tau_final: float
    comb_score_l_db: float
    comb_score_r_db: float
    target_tracks: list[int] = field(default_factory=list)
    vc2_export: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _infer_cab_family(name: str) -> str:
    low = name.lower()
    for tok, fam in (
        ("412", "4x12"),
        ("4x12", "4x12"),
        ("212", "2x12"),
        ("2x12", "2x12"),
        ("112", "1x12"),
        ("1x12", "1x12"),
        ("410", "4x10"),
    ):
        if tok in low:
            return fam
    return "custom"


def measure_ir_comb_score_db(
    ir: np.ndarray, *, sr: int = SR_DEFAULT, f_lo_hz: float = 200.0, f_hi_hz: float = 6500.0
) -> float:
    """Measure narrowband spectral comb-notch ripple severity (dB) over guitar passband."""
    arr = np.asarray(ir, dtype=np.float64)
    mono = (
        (0.5 * (arr[0] + arr[1]) if arr.shape[0] == 2 else arr.mean(axis=-1))
        if arr.ndim == 2
        else arr.reshape(-1)
    )
    if mono.size == 0 or float(np.max(np.abs(mono))) < 1e-12:
        return 0.0
    n_fft = max(4096, next_fft_size(int(mono.size) * 2, 2048))
    mag = np.abs(np.fft.rfft(mono, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    mask = (freqs >= float(f_lo_hz)) & (freqs <= float(f_hi_hz))
    if int(np.sum(mask)) < 32:
        return 0.0
    band_mag = mag[mask]
    spec_db = 20.0 * np.log10(np.maximum(band_mag / max(float(np.max(band_mag)), 1e-9), 1e-3))
    k = max(9, int(round(260.0 / max(float(sr) / float(n_fft), 1e-6))) | 1)
    pad = k // 2
    env_db = np.convolve(
        np.pad(spec_db, (pad, pad), mode="edge"),
        np.ones(k, dtype=np.float64) / float(k),
        mode="valid",
    )[: spec_db.size]
    ripple_db = spec_db - env_db
    notch_depth = np.maximum(0.0, -ripple_db)
    return round(
        0.60 * float(np.sqrt(np.mean(ripple_db * ripple_db)))
        + 0.40 * float(np.percentile(notch_depth, 90)),
        4,
    )


def trim_and_normalize_ir(
    ir: np.ndarray,
    *,
    sr: int = SR_DEFAULT,
    target_sr: int = SR_DEFAULT,
    n_taps: int = DEFAULT_N_TAPS,
    pre_peak_samples: int = 16,
    fade_out_taps: int = 64,
) -> np.ndarray:
    """Resample, onset-trim, fade, and energy-normalize a mono/stereo IR to `(2, n_taps)`."""
    if not (MIN_TAPS <= int(n_taps) <= MAX_TAPS):
        raise ValueError(f"n_taps must be in [{MIN_TAPS}, {MAX_TAPS}], got {n_taps}")
    x = np.asarray(ir, dtype=np.float64)
    if x.ndim == 1:
        st = np.stack([x, x], axis=0)
    elif x.ndim == 2:
        if x.shape[0] in (1, 2) and x.shape[1] >= x.shape[0]:
            st = x if x.shape[0] == 2 else np.repeat(x, 2, axis=0)
        elif x.shape[1] in (1, 2):
            st = x.T if x.shape[1] == 2 else np.repeat(x.T, 2, axis=0)
        else:
            st = x[:2, :]
    else:
        raise ValueError(f"IR array must be 1D or 2D, got shape {x.shape}")

    if int(sr) != int(target_sr) and st.shape[1] > 1:
        g = math.gcd(int(target_sr), int(sr))
        st = np.stack(
            [sp_sig.resample_poly(st[c], int(target_sr) // g, int(sr) // g) for c in range(2)],
            axis=0,
        )

    env = np.max(np.abs(st), axis=0)
    peak_val = float(np.max(env)) if env.size else 0.0
    if peak_val < 1e-10:
        raise ValueError("Cabinet IR is silent (peak < 1e-10)")
    peak_idx = int(np.argmax(env))
    above_floor = np.flatnonzero(env >= peak_val * 1e-3)
    onset_idx = int(above_floor[0]) if above_floor.size else peak_idx
    start = max(0, min(onset_idx, max(0, peak_idx - int(pre_peak_samples))))
    trimmed = st[:, start:]

    out = np.zeros((2, int(n_taps)), dtype=np.float64)
    copy_len = min(trimmed.shape[1], int(n_taps))
    out[:, :copy_len] = trimmed[:, :copy_len]

    fo = min(int(fade_out_taps), int(n_taps) // 4)
    if fo >= 4 and copy_len == int(n_taps):
        taper = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fo, dtype=np.float64)))
        out[:, -fo:] *= taper[None, :]

    energy = float(np.sqrt(0.5 * np.sum(out * out)))
    if energy < 1e-10 or not math.isfinite(energy):
        raise ValueError("Cabinet IR has degenerate energy after trimming")
    return np.ascontiguousarray(out / energy, dtype=np.float32)


def build_cab_ir_bank_from_dir(
    ir_dir: str | Path,
    *,
    target_sr: int = SR_DEFAULT,
    n_taps: int = DEFAULT_N_TAPS,
    min_cabs: int = 2,
    max_cabs: int = 16,
) -> CabIRBank:
    """Load, trim, and normalize a song-agnostic bank of studio cabinet IRs from `ir_dir`."""
    root = Path(ir_dir).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Cab IR bank directory does not exist: {root}")

    manifest_meta: dict[str, dict[str, Any]] = {}
    for mname in ("bank_manifest.json", "manifest.json", "capture_spec.json"):
        mpath = root / mname
        if mpath.is_file():
            raw_m = json.loads(mpath.read_text(encoding="utf-8"))
            for item in raw_m.get("cabs") or ():
                if not isinstance(item, Mapping):
                    continue
                for k in (
                    str(item.get("wav_filename") or "").strip(),
                    Path(str(item.get("wav_path") or "")).name,
                    str(item.get("name") or "").strip(),
                ):
                    if k:
                        manifest_meta[k] = dict(item)
            break

    audio_files = sorted(
        p
        for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS and not p.name.startswith(".")
    )
    if len(audio_files) < int(min_cabs):
        raise ValueError(
            f"Cab IR bank {root} has {len(audio_files)} audio files, requires >= {min_cabs}"
        )
    audio_files = audio_files[: int(max_cabs)]

    specs: list[CabIRSpec] = []
    irs: list[np.ndarray] = []
    for p in audio_files:
        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        norm_ir = trim_and_normalize_ir(
            data, sr=int(sr), target_sr=int(target_sr), n_taps=int(n_taps)
        )
        comb_db = measure_ir_comb_score_db(norm_ir, sr=int(target_sr))
        meta = manifest_meta.get(p.name) or manifest_meta.get(p.stem) or {}
        cab_name = str(meta.get("name") or p.stem)
        vc2_eid, vc2_alt = meta.get("vc2_effect_id"), meta.get("vc2_alt_effect_id")
        specs.append(
            CabIRSpec(
                name=cab_name,
                wav_path=str(p),
                sr=int(target_sr),
                n_taps=int(n_taps),
                channels=int(min(2, data.shape[1])),
                cab_family=str(meta.get("cab_family") or _infer_cab_family(cab_name)),
                comb_score_db=comb_db,
                vc2_effect_id=(str(vc2_eid) if vc2_eid else None),
                vc2_alt_effect_id=(str(vc2_alt) if vc2_alt else None),
                vc2_attrs=dict(meta.get("vc2_attrs") or meta.get("mic_defaults") or {}),
            )
        )
        irs.append(norm_ir)
    return CabIRBank(
        specs=tuple(specs),
        irs=np.stack(irs, axis=0),
        sr=int(target_sr),
        n_taps=int(n_taps),
        source_dir=str(root),
    )


def write_cab_bank_manifest(
    ir_dir: str | Path,
    specs: Sequence[CabIRSpec | Mapping[str, Any]],
    *,
    sr: int = SR_DEFAULT,
    n_taps: int = DEFAULT_N_TAPS,
) -> Path:
    """Write `bank_manifest.json` inside `ir_dir` for deterministic metadata & VC2 mapping."""
    root = Path(ir_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    cabs = [s.to_dict() if isinstance(s, CabIRSpec) else dict(s) for s in specs]
    out_path = root / "bank_manifest.json"
    out_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "sr": int(sr),
                "n_taps": int(n_taps),
                "n_cabs": len(cabs),
                "cabs": cabs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_path


def capture_studio_cab_ir_bank_spec(
    out_dir: str | Path | None = None,
    *,
    sr: int = SR_DEFAULT,
    n_taps: int = 2048,
    cab_models: Sequence[Mapping[str, Any]] | None = None,
    write_spec: bool = False,
) -> dict[str, Any]:
    """Build a song-agnostic amp-cab IR capture specification for studio bank generation."""
    if not (1024 <= int(n_taps) <= MAX_TAPS):
        raise ValueError(f"capture n_taps must be in [1024, {MAX_TAPS}], got {n_taps}")
    target_dir = (
        Path(out_dir).expanduser().resolve() if out_dir is not None else DEFAULT_CAB_IR_BANK_DIR
    )
    catalog = (
        list(cab_models)
        if cab_models is not None
        else [dict(c) for c in DEFAULT_STUDIO_CAB_CATALOG]
    )
    cabs = [
        {
            "index": idx,
            "name": str(entry["name"]).strip(),
            "wav_filename": (
                wav_fn := str(
                    entry.get("wav_filename") or f"{idx:02d}_{str(entry['name']).strip()}.wav"
                )
            ),
            "wav_path": str(target_dir / wav_fn),
            "cab_family": str(entry.get("cab_family") or _infer_cab_family(str(entry["name"]))),
            "vc2_effect_id": entry.get("vc2_effect_id"),
            "vc2_alt_effect_id": entry.get("vc2_alt_effect_id"),
            "vc2_attrs": dict(entry.get("vc2_attrs") or entry.get("mic_defaults") or {}),
        }
        for idx, entry in enumerate(catalog)
    ]
    spec: dict[str, Any] = {
        "schema_version": 1,
        "bank_dir": str(target_dir),
        "sr": int(sr),
        "n_taps": int(n_taps),
        "n_cabs": len(cabs),
        "probe_signal": {
            "kind": "unit_impulse_plus_ess",
            "impulse_offset_samples": 64,
            "impulse_amplitude": 0.5,
            "capture_len_samples": max(4096, int(n_taps) * 2),
            "bypass_amp_and_fx": True,
            "cab_only_chain": True,
        },
        "normalization": {
            "pre_peak_samples": 16,
            "fade_out_taps": 64,
            "energy_norm": "unit_l2_stereo_mean",
            "max_clean_comb_score_db": 3.5,
        },
        "cabs": cabs,
    }
    if write_spec:
        target_dir.mkdir(parents=True, exist_ok=True)
        spec_path = target_dir / "capture_spec.json"
        spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        spec["spec_path"] = str(spec_path)
    return spec


def select_primary_rhythm_guitar_tracks(
    specs: Sequence[Any], *, topology: Any = None
) -> tuple[tuple[int, ...], str]:
    """Song-agnostically select primary rhythm guitar track(s) for DiffCabIR mounting."""

    def _is_excluded(name: str) -> bool:
        low = name.lower()
        return any(tok in low for tok in _LEAD_EXCLUDE_TOKS)

    if (
        topology is not None
        and hasattr(topology, "lr_sibling_pairs")
        and hasattr(topology, "by_tid")
    ):
        by_tid = topology.by_tid
        sib_cands: list[tuple[int, int, int]] = []
        for l_tid, r_tid in topology.lr_sibling_pairs():
            tl, tr = by_tid.get(int(l_tid)), by_tid.get(int(r_tid))
            if tl is None or tr is None or tl.muted or tr.muted:
                continue
            if _is_excluded(tl.name) or _is_excluded(tr.name):
                continue
            if tl.role in ("rhythm_gtr", "guitar") and tr.role in ("rhythm_gtr", "guitar"):
                prio = 0 if (tl.role == "rhythm_gtr" and tr.role == "rhythm_gtr") else 1
                sib_cands.append((prio, int(l_tid), int(r_tid)))
        if sib_cands:
            _, best_l, best_r = min(sib_cands)
            return ((best_l, best_r), "split_lr")
        if hasattr(topology, "rhythm_guitar_target"):
            rhy_tid = topology.rhythm_guitar_target()
            if rhy_tid is not None:
                return ((int(rhy_tid),), "stereo_single")

    def _side_hint(name: str) -> str | None:
        s = name.lower().strip()
        low = f" {s} "
        is_l = any(t in low for t in _LEFT_TOKS) or (
            len(s) >= 3 and s.endswith("l") and s[-2] in " _-"
        )
        is_r = any(t in low for t in _RIGHT_TOKS) or (
            len(s) >= 3 and s.endswith("r") and s[-2] in " _-"
        )
        return "L" if (is_l and not is_r) else ("R" if (is_r and not is_l) else None)

    leaf_rhythm = [
        s for s in specs if not s.is_bus and s.role == "rhythm_gtr" and not _is_excluded(s.name)
    ]
    leaf_gtr = [
        s for s in specs if not s.is_bus and s.role == "guitar" and not _is_excluded(s.name)
    ]
    cands = leaf_rhythm if leaf_rhythm else leaf_gtr

    if len(cands) >= 2:
        lefts = [s for s in cands if _side_hint(s.name) == "L"]
        rights = [s for s in cands if _side_hint(s.name) == "R"]
        if lefts and rights:
            return ((int(lefts[0].track_idx), int(rights[0].track_idx)), "split_lr")
        if len(cands) == 2:
            return ((int(cands[0].track_idx), int(cands[1].track_idx)), "split_lr")
    if cands:
        return ((int(cands[0].track_idx),), "stereo_single")

    bus_cands = [
        s for s in specs if s.role in ("rhythm_gtr", "guitar") and not _is_excluded(s.name)
    ]
    if bus_cands:
        bus_cands.sort(key=lambda s: (0 if s.role == "rhythm_gtr" else 1, 0 if not s.is_bus else 1))
        return ((int(bus_cands[0].track_idx),), "stereo_single")
    return ((), "none")


class DiffAsymmetricCabSimplex(nn.Module):
    """Differentiable independent L/R studio cabinet IR simplex mixer (`O(N log N)` FFT).

    Computes independent temperature-annealed simplex cab-IR mixtures:
        y_L = sum_m pi_L[m] * conv(x_L, h_{m,L}) = conv(x_L, sum_m pi_L[m] * h_{m,L})
        y_R = sum_m pi_R[m] * conv(x_R, h_{m,R}) = conv(x_R, sum_m pi_R[m] * h_{m,R})
    with explicit L/R asymmetry reward and zero-comb spectral smoothness regularization.
    """

    def __init__(
        self,
        bank: CabIRBank,
        *,
        tau_init: float = 2.0,
        tau_min: float = 0.08,
        use_gumbel: bool = False,
        gumbel_noise_scale: float = 0.35,
        asymmetry_weight: float = 0.35,
        comb_smoothness_weight: float = 0.50,
        mono_comb_weight: float = 0.10,
        entropy_weight: float = 0.03,
        mix_wet: float = 1.0,
        comb_f_lo_hz: float = 180.0,
        comb_f_hi_hz: float = 6500.0,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if tau_init <= 0.0 or tau_min <= 0.0 or tau_min > tau_init:
            raise ValueError(f"Invalid temperatures: tau_init={tau_init}, tau_min={tau_min}")
        self.bank = bank
        self.specs: tuple[CabIRSpec, ...] = bank.specs
        self.n_cabs, self.n_taps, self.sr = bank.n_cabs, bank.n_taps, int(bank.sr)
        self.tau_init, self.tau_min, self.tau = float(tau_init), float(tau_min), float(tau_init)
        self.use_gumbel, self.gumbel_noise_scale = bool(use_gumbel), float(gumbel_noise_scale)
        self.asymmetry_weight = float(asymmetry_weight)
        self.comb_smoothness_weight = float(comb_smoothness_weight)
        self.mono_comb_weight = float(mono_comb_weight)
        self.entropy_weight = float(entropy_weight)
        self.mix_wet = float(max(0.0, min(1.0, mix_wet)))
        self.dev = torch.device(device)

        self.register_buffer(
            "ir_bank", torch.from_numpy(bank.irs).to(dtype=torch.float32, device=self.dev)
        )
        self.register_buffer(
            "ir_comb_scores_db",
            torch.tensor(
                [s.comb_score_db for s in bank.specs], dtype=torch.float32, device=self.dev
            ),
        )
        self.register_buffer(
            "snapped_indices", torch.tensor([-1, -1], dtype=torch.long, device=self.dev)
        )

        self._comb_n_fft = max(2048, next_fft_size(self.n_taps * 2, 2048))
        freqs = torch.fft.rfftfreq(
            self._comb_n_fft, d=1.0 / float(self.sr), dtype=torch.float32, device=self.dev
        )
        band_mask = (freqs >= float(comb_f_lo_hz)) & (freqs <= float(comb_f_hi_hz))
        self.register_buffer("_comb_band_idx", torch.nonzero(band_mask, as_tuple=False).reshape(-1))
        self._comb_smooth_k = max(
            9, int(round(260.0 / max(float(self.sr) / float(self._comb_n_fft), 1e-6))) | 1
        )

        alt = torch.tensor(
            [1.0 if (m % 2 == 0) else -1.0 for m in range(self.n_cabs)],
            dtype=torch.float32,
            device=self.dev,
        )
        self.logits_l = nn.Parameter(0.02 * alt)
        self.logits_r = nn.Parameter(-0.02 * alt)

    @property
    def is_snapped(self) -> bool:
        return int(self.snapped_indices[0].item()) >= 0 and int(self.snapped_indices[1].item()) >= 0

    def unsnap(self) -> None:
        """Unlock discrete one-hot snap state back to continuous simplex optimization."""
        self.snapped_indices.fill_(-1)

    def anneal_temperature(self, step: int, total_steps: int, *, schedule: str = "exp") -> float:
        """Anneal simplex temperature `self.tau` from `tau_init` down to `tau_min`."""
        if total_steps <= 1:
            self.tau = self.tau_min
            return self.tau
        frac = max(0.0, min(1.0, float(step) / float(total_steps - 1)))
        if schedule == "cosine":
            self.tau = self.tau_min + 0.5 * (self.tau_init - self.tau_min) * (
                1.0 + math.cos(math.pi * frac)
            )
        elif schedule == "exp":
            self.tau = self.tau_init * ((self.tau_min / self.tau_init) ** frac)
        else:
            raise ValueError(
                f"Unsupported annealing schedule={schedule!r}; expected 'exp' or 'cosine'"
            )
        self.tau = float(max(self.tau_min, min(self.tau_init, self.tau)))
        return self.tau

    def _logits_to_simplex(
        self, logits: torch.Tensor, *, tau: float, use_gumbel: bool, hard: bool
    ) -> torch.Tensor:
        t = max(1e-4, float(tau))
        if use_gumbel and self.training and self.gumbel_noise_scale > 0.0:
            u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
            y_soft = F.softmax(
                (logits + self.gumbel_noise_scale * (-torch.log(-torch.log(u)))) / t, dim=-1
            )
        else:
            y_soft = F.softmax(logits / t, dim=-1)
        if hard:
            y_hard = torch.zeros_like(y_soft)
            y_hard[int(torch.argmax(y_soft).item())] = 1.0
            return y_hard - y_soft.detach() + y_soft
        return y_soft

    def simplex_weights(
        self, *, tau: float | None = None, use_gumbel: bool | None = None, hard: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(pi_L, pi_R)` probability vectors on the `(M-1)`-simplex."""
        if self.is_snapped:
            li, ri = int(self.snapped_indices[0].item()), int(self.snapped_indices[1].item())
            pi_l = torch.zeros(self.n_cabs, dtype=self.logits_l.dtype, device=self.logits_l.device)
            pi_r = torch.zeros(self.n_cabs, dtype=self.logits_r.dtype, device=self.logits_r.device)
            pi_l[li], pi_r[ri] = 1.0, 1.0
            return pi_l, pi_r
        t = self.tau if tau is None else float(tau)
        ug = self.use_gumbel if use_gumbel is None else bool(use_gumbel)
        return (
            self._logits_to_simplex(self.logits_l, tau=t, use_gumbel=ug, hard=hard),
            self._logits_to_simplex(self.logits_r, tau=t, use_gumbel=ug, hard=hard),
        )

    def effective_irs(
        self,
        pi_l: torch.Tensor | None = None,
        pi_r: torch.Tensor | None = None,
        *,
        tau: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return mixed effective IRs `(h_L, h_R)` of shape `(L,)`."""
        if pi_l is None or pi_r is None:
            pi_l, pi_r = self.simplex_weights(tau=tau)
        bank = self.ir_bank.to(device=pi_l.device, dtype=pi_l.dtype)
        return torch.einsum("m,ml->l", pi_l, bank[:, 0, :]), torch.einsum(
            "m,ml->l", pi_r, bank[:, 1, :]
        )

    def _spectral_comb_penalty(self, h: torch.Tensor) -> torch.Tensor:
        """Differentiable zero-comb notch & narrowband ripple penalty on a 1-D IR."""
        H = torch.fft.rfft(h, n=self._comb_n_fft)
        mag = torch.abs(H.index_select(0, self._comb_band_idx.to(device=h.device)))
        spec_db = 20.0 * torch.log10((mag / mag.amax().detach().clamp(min=1e-6)).clamp(min=1e-3))
        k, pad = self._comb_smooth_k, self._comb_smooth_k // 2
        env = F.avg_pool1d(
            F.pad(spec_db.view(1, 1, -1), (pad, pad), mode="replicate"), kernel_size=k, stride=1
        ).view(-1)
        ripple = spec_db - env
        excess_ripple = F.relu(ripple.abs() - 0.85)
        excess_notch = F.relu(-ripple - 0.85)
        excess_curv = F.relu((spec_db[2:] - 2.0 * spec_db[1:-1] + spec_db[:-2]).abs() - 0.12)
        return (
            0.45 * excess_ripple.pow(2).mean()
            + 0.40 * excess_notch.pow(2).mean()
            + 0.15 * excess_curv.pow(2).mean()
        )

    def regularization_loss(
        self,
        pi_l: torch.Tensor | None = None,
        pi_r: torch.Tensor | None = None,
        *,
        tau: float | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute L/R asymmetry reward + zero-comb spectral smoothness + mild entropy reg."""
        if pi_l is None or pi_r is None:
            pi_l, pi_r = self.simplex_weights(tau=tau)
        h_l, h_r = self.effective_irs(pi_l, pi_r)

        dot_lr = (pi_l * pi_r).sum()
        cos_lr = dot_lr / (pi_l.norm() * pi_r.norm() + 1e-8)
        reg_asym = 0.70 * cos_lr + 0.30 * dot_lr

        comb_l = self._spectral_comb_penalty(h_l)
        comb_r = self._spectral_comb_penalty(h_r)
        reg_comb = 0.5 * (comb_l + comb_r) + self.mono_comb_weight * self._spectral_comb_penalty(
            0.5 * (h_l + h_r)
        )

        log_m = math.log(max(2, self.n_cabs))
        reg_ent = (
            -0.5
            * (
                (pi_l * torch.log(pi_l.clamp(min=1e-8))).sum()
                + (pi_r * torch.log(pi_r.clamp(min=1e-8))).sum()
            )
            / log_m
        )
        total = (
            self.asymmetry_weight * reg_asym
            + self.comb_smoothness_weight * reg_comb
            + self.entropy_weight * reg_ent
        )
        return total, {
            "reg_total": total,
            "reg_asymmetry": reg_asym,
            "lr_cosine_overlap": cos_lr,
            "reg_comb_l": comb_l,
            "reg_comb_r": comb_r,
            "reg_comb": reg_comb,
            "reg_entropy": reg_ent,
        }

    def _fft_convolve_1d(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Exact linear O(N log N) rFFT/irFFT convolution along last axis."""
        n = int(x.shape[-1])
        n_fft = next_fft_size(n + self.n_taps - 1, 2048)
        y = torch.fft.irfft(
            torch.fft.rfft(x, n=n_fft, dim=-1)
            * torch.fft.rfft(h.to(device=x.device, dtype=x.dtype), n=n_fft, dim=-1),
            n=n_fft,
            dim=-1,
        )[..., :n]
        return (self.mix_wet * y + (1.0 - self.mix_wet) * x) if self.mix_wet < 1.0 else y

    def forward_channel(
        self, x: torch.Tensor, *, side: str, tau: float | None = None
    ) -> torch.Tensor:
        """Apply Left (`side='L'`) or Right (`side='R'`) simplex cab IR to `[..., N]` or `[..., 2, N]`."""
        s = side.strip().upper()
        if s not in ("L", "R"):
            raise ValueError(f"side must be 'L' or 'R', got {side!r}")
        h_l, h_r = self.effective_irs(tau=tau)
        return self._fft_convolve_1d(x, h_l if s == "L" else h_r)

    def forward(
        self, x: torch.Tensor, *, tau: float | None = None, return_aux: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        """Convolve stereo `[..., 2, N]` signal with independent L and R simplex cabinet IRs."""
        if x.ndim < 2 or x.shape[-2] != 2:
            raise ValueError(
                f"DiffAsymmetricCabSimplex expects [..., 2, N] stereo tensor, got {tuple(x.shape)}"
            )
        pi_l, pi_r = self.simplex_weights(tau=tau)
        h_l, h_r = self.effective_irs(pi_l, pi_r)
        n = int(x.shape[-1])
        n_fft = next_fft_size(n + self.n_taps - 1, 2048)
        H = torch.fft.rfft(
            torch.stack([h_l, h_r], dim=0).to(device=x.device, dtype=x.dtype), n=n_fft, dim=-1
        )
        X = torch.fft.rfft(x, n=n_fft, dim=-1)
        y = torch.fft.irfft(
            X * H.view((1,) * (X.ndim - 2) + (2, int(H.shape[-1]))), n=n_fft, dim=-1
        )[..., :n]
        if self.mix_wet < 1.0:
            y = self.mix_wet * y + (1.0 - self.mix_wet) * x
        if not return_aux:
            return y
        reg_loss, reg_info = self.regularization_loss(pi_l, pi_r)
        return y, {
            "pi_l": pi_l,
            "pi_r": pi_r,
            "tau": self.tau if tau is None else float(tau),
            "reg_loss": reg_loss,
            **reg_info,
        }

    @torch.no_grad()
    def snap_winning_pair(
        self,
        *,
        lock: bool = True,
        target_tracks: Sequence[int] | None = None,
        prevent_identical: bool = True,
        tau: float | None = None,
    ) -> CabSimplexSnapResult:
        """Snap continuous simplex weights to discrete `(cab_L*, cab_R*)` and export VC2 metadata."""
        t = self.tau if tau is None else float(tau)
        pi_l_t = F.softmax(self.logits_l.detach() / max(1e-4, t), dim=-1)
        pi_r_t = F.softmax(self.logits_r.detach() / max(1e-4, t), dim=-1)
        li, ri = int(torch.argmax(pi_l_t).item()), int(torch.argmax(pi_r_t).item())
        if prevent_identical and self.n_cabs >= 2 and li == ri:
            li, ri = max(
                ((i, j) for i in range(self.n_cabs) for j in range(self.n_cabs) if i != j),
                key=lambda pair: float(pi_l_t[pair[0]].item()) + float(pi_r_t[pair[1]].item()),
            )
        if lock:
            self.snapped_indices[0], self.snapped_indices[1] = li, ri

        spec_l, spec_r = self.specs[li], self.specs[ri]
        t_list = [int(tid) for tid in (target_tracks or ())]
        vc2_export = {
            "left": {
                "cab_name": spec_l.name,
                "cab_family": spec_l.cab_family,
                "wav_path": spec_l.wav_path,
                "vc2_effect_id": spec_l.vc2_effect_id,
                "vc2_alt_effect_id": spec_l.vc2_alt_effect_id,
                "vc2_attrs": dict(spec_l.vc2_attrs),
                "track_idx": t_list[0] if len(t_list) >= 1 else None,
            },
            "right": {
                "cab_name": spec_r.name,
                "cab_family": spec_r.cab_family,
                "wav_path": spec_r.wav_path,
                "vc2_effect_id": spec_r.vc2_effect_id,
                "vc2_alt_effect_id": spec_r.vc2_alt_effect_id,
                "vc2_attrs": dict(spec_r.vc2_attrs),
                "track_idx": t_list[1]
                if len(t_list) >= 2
                else (t_list[0] if len(t_list) == 1 else None),
            },
        }
        return CabSimplexSnapResult(
            cab_l_idx=li,
            cab_r_idx=ri,
            cab_l_name=spec_l.name,
            cab_r_name=spec_r.name,
            weights_l=[round(float(v), 6) for v in pi_l_t.cpu().tolist()],
            weights_r=[round(float(v), 6) for v in pi_r_t.cpu().tolist()],
            cab_names=[s.name for s in self.specs],
            asymmetric=(li != ri),
            tau_final=round(t, 6),
            comb_score_l_db=float(spec_l.comb_score_db),
            comb_score_r_db=float(spec_r.comb_score_db),
            target_tracks=t_list,
            vc2_export=vc2_export,
        )
