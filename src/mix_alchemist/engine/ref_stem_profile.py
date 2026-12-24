"""Generalized Demucs (`htdemucs_6s`) Stem-to-Stem Reference Profiling & Differentiable Matching Loss.

Computes and disk-caches per-family relative levels, cross-family balance corridors, and normalized
Bark spectral shapes (`200 Hz - 8 kHz`) across any reference audio set, and provides the fast
differentiable `DiffRefStemMatchLoss` (`< 2 ms/step` on MPS via 4x `avg_pool1d`) for Stage-3.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import io
import json
import logging
import math
import os
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mix_alchemist.engine.diff_unmask import (
    BARK_EDGES_HZ,
    SR_DEFAULT,
    _build_aa_fir_kernel,
    _fir_inv_power_comp,
)

_LOG = logging.getLogger(__name__)

REF_STEM_PROFILE_SCHEMA = "ref_stem_profile_v2"
DEMUCS_MODEL_NAME = "htdemucs_6s"
EXTERNAL_PRESEP_MODEL_NAME = "external_preseparated"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "mix_alchemist" / "ref_stem_profiles"
DEFAULT_EXTERNAL_MANIFEST = Path.home() / ".cache" / "mix_alchemist" / "external_ref_manifest.json"
NEURAL_LOCK_PATH = Path("/tmp/alchemist_neural_scorer.lock")

CANONICAL_FAMILIES: tuple[str, ...] = ("drums", "bass", "guitar", "other", "vocals")
CROSS_FAMILY_RATIOS: tuple[tuple[str, str, str], ...] = (
    ("guitar_minus_other_db", "guitar", "other"),
    ("guitar_minus_drums_db", "guitar", "drums"),
    ("bass_minus_drums_db", "bass", "drums"),
    ("bass_minus_guitar_db", "bass", "guitar"),
)

_DRUM_ROLES: frozenset[str] = frozenset(
    {
        "kick",
        "snare",
        "drums",
        "drum",
        "cymbals",
        "overheads",
        "room",
        "drum_room",
        "reverb_drums",
        "tom",
        "toms",
        "perc",
        "percussion",
        "hihat",
        "clap",
    }
)
_BASS_ROLES: frozenset[str] = frozenset(
    {
        "bass",
        "sub",
        "bass_di",
        "bass_amp",
        "bass_distorted",
        "bass_sub",
        "bass_solo",
        "808",
    }
)
_VOCAL_ROLES: frozenset[str] = frozenset(
    {
        "vocal",
        "vocals",
        "lead_vocal",
        "lead_vocals",
        "bg_vocals",
        "backing_vocals",
        "vox",
        "choir",
    }
)
_GUITAR_ROLES: frozenset[str] = frozenset(
    {
        "guitar",
        "guitars",
        "gtr",
        "rhythm_gtr",
        "rhythm_guitar",
        "rhythm_guitars",
        "gtr_rhythm",
        "lead_guitar",
        "lead_guitars",
        "guitar_lead",
        "guitars_lead",
        "lead_gtr",
        "gtr_lead",
        "guitar_solo",
        "gtr_solo",
        "solo_guitar",
        "solo_gtr",
        "lead_gtr_solo",
        "dist_guitars",
        "clean_guitars",
        "clean_gtr",
        "acoustic_guitars",
    }
)
_OTHER_EXPLICIT_ROLES: frozenset[str] = frozenset(
    {
        "synth",
        "synths",
        "synths_leads",
        "synths_pads",
        "synth_lead",
        "pad",
        "pads",
        "keys",
        "piano",
        "organ",
        "strings",
        "brass",
        "sfx",
        "fx",
        "other",
    }
)

_VOCAL_NAME_RE = re.compile(r"\b(vocal|vocals|vox|voice|choir|sing)\b", re.I)
_DRUM_NAME_RE = re.compile(
    r"\b(kick|snare|drum|drums|cymbal|cymbals|overhead|overheads|tom|toms|hihat|perc|percussion|tabla|clap|shaker)\b",
    re.I,
)
_BASS_NAME_RE = re.compile(r"\b(bass|sub|808)\b", re.I)
_GUITAR_NAME_RE = re.compile(r"\b(guitar|guitars|gtr|rhythm[_\s-]*[lr]|chug)\b", re.I)
_OTHER_NAME_RE = re.compile(r"\b(synth|synths|pad|pads|keys|piano|organ|strings|brass|sfx)\b", re.I)


@dataclass(frozen=True)
class CorridorStat:
    """Reference target corridor `[lo_db, hi_db]` and median across reference tracks."""

    lo_db: float
    hi_db: float
    median_db: float
    n_active: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "lo_db": round(float(self.lo_db), 3),
            "hi_db": round(float(self.hi_db), 3),
            "median_db": round(float(self.median_db), 3),
            "n_active": int(self.n_active),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> CorridorStat:
        return cls(
            lo_db=float(d["lo_db"]),
            hi_db=float(d["hi_db"]),
            median_db=float(d["median_db"]),
            n_active=int(d.get("n_active", 1)),
        )


@dataclass(frozen=True)
class FamilyStemTarget:
    """Per-family level corridor and normalized Bark spectral shape (`200 Hz - 8 kHz`)."""

    family: str
    active: bool
    rel_level_db: CorridorStat
    bark_shape_median_db: list[float] = field(default_factory=list)
    bark_shape_lo_db: list[float] = field(default_factory=list)
    bark_shape_hi_db: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "active": bool(self.active),
            "rel_level_db": self.rel_level_db.to_dict(),
            "bark_shape_median_db": [round(float(v), 3) for v in self.bark_shape_median_db],
            "bark_shape_lo_db": [round(float(v), 3) for v in self.bark_shape_lo_db],
            "bark_shape_hi_db": [round(float(v), 3) for v in self.bark_shape_hi_db],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> FamilyStemTarget:
        return cls(
            family=str(d["family"]),
            active=bool(d.get("active", False)),
            rel_level_db=CorridorStat.from_dict(d["rel_level_db"]),
            bark_shape_median_db=[float(v) for v in d.get("bark_shape_median_db", ())],
            bark_shape_lo_db=[float(v) for v in d.get("bark_shape_lo_db", ())],
            bark_shape_hi_db=[float(v) for v in d.get("bark_shape_hi_db", ())],
        )


@dataclass(frozen=True)
class RefStemProfile:
    """Aggregated multi-reference Demucs stem-to-stem balance & Bark spectral profile."""

    n_refs: int
    bark_fc_hz: list[float]
    families: dict[str, FamilyStemTarget]
    cross_ratios: dict[str, CorridorStat]
    schema: str = REF_STEM_PROFILE_SCHEMA
    model: str = DEMUCS_MODEL_NAME
    ref_keys: list[str] = field(default_factory=list)
    guitar_bass_shape: FamilyStemTarget | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema": self.schema,
            "model": self.model,
            "n_refs": int(self.n_refs),
            "ref_keys": list(self.ref_keys),
            "bark_fc_hz": [round(float(v), 2) for v in self.bark_fc_hz],
            "families": {k: v.to_dict() for k, v in self.families.items()},
            "cross_ratios": {k: v.to_dict() for k, v in self.cross_ratios.items()},
        }
        if self.guitar_bass_shape is not None:
            out["guitar_bass_shape"] = self.guitar_bass_shape.to_dict()
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> RefStemProfile:
        gb_raw = d.get("guitar_bass_shape")
        return cls(
            schema=str(d.get("schema", REF_STEM_PROFILE_SCHEMA)),
            model=str(d.get("model", DEMUCS_MODEL_NAME)),
            n_refs=int(d.get("n_refs", 0)),
            ref_keys=[str(k) for k in d.get("ref_keys", ())],
            bark_fc_hz=[float(v) for v in d.get("bark_fc_hz", ())],
            families={
                str(k): FamilyStemTarget.from_dict(v) for k, v in (d.get("families") or {}).items()
            },
            cross_ratios={
                str(k): CorridorStat.from_dict(v) for k, v in (d.get("cross_ratios") or {}).items()
            },
            guitar_bass_shape=(
                FamilyStemTarget.from_dict(gb_raw) if isinstance(gb_raw, Mapping) else None
            ),
        )


def build_bark_filterbank(
    sr: float,
    n_fft: int,
    *,
    f_lo_hz: float = 40.0,
    f_hi_hz: float = 8000.0,
    downsample_comp: int = 1,
    aa_kernel: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build row-normalized Bark band matrix `[B, n_fft//2+1]` and band centers `fc_hz [B]`.

    Covers `f_lo_hz..f_hi_hz` (default full `40 Hz - 8000 Hz`). When `downsample_comp > 1`,
    applies exact closed-form anti-aliasing FIR (or boxcar) inverse power response compensation.
    """
    sr_s = max(float(sr), 4000.0)
    half = int(n_fft) // 2
    freqs = np.fft.rfftfreq(int(n_fft), d=1.0 / sr_s).astype(np.float64)
    bin_hz = sr_s / float(n_fft)
    edges = np.asarray(BARK_EDGES_HZ, dtype=np.float64)
    fc_all = np.sqrt(edges[:-1] * edges[1:])

    sel_rows: list[np.ndarray] = []
    sel_fc: list[float] = []
    nyq_cap = sr_s * 0.49
    for b in range(len(fc_all)):
        e_lo = float(edges[b])
        e_hi = float(min(edges[b + 1], float(f_hi_hz), nyq_cap))
        fc = float(fc_all[b])
        if (
            e_hi <= max(float(f_lo_hz) * 0.5, e_lo)
            or fc < float(f_lo_hz)
            or e_lo >= float(f_hi_hz)
            or e_lo >= nyq_cap
        ):
            continue
        if fc > float(f_hi_hz) and e_lo >= float(f_hi_hz) * 0.98:
            continue
        klo = max(1, min(half, int(math.floor(max(e_lo, float(f_lo_hz) * 0.5) / bin_hz + 0.5))))
        khi = max(klo, min(half, int(math.floor(e_hi / bin_hz))))
        row = np.zeros(half + 1, dtype=np.float64)
        row[klo : khi + 1] = 1.0 / float(khi - klo + 1)
        sel_rows.append(row)
        sel_fc.append(min(fc, float(f_hi_hz)))

    if not sel_rows:
        row = np.zeros(half + 1, dtype=np.float64)
        row[1:] = 1.0 / float(max(1, half))
        return row[None, :].astype(np.float32), np.array(
            [0.5 * (f_lo_hz + f_hi_hz)], dtype=np.float32
        )

    b_mat = np.stack(sel_rows, axis=0)
    ds = max(1, int(downsample_comp))
    if ds > 1:
        sr_orig = sr_s * float(ds)
        if aa_kernel is not None:
            inv_pwr = _fir_inv_power_comp(freqs, sr_orig, aa_kernel)
        else:
            w = np.pi * freqs / sr_orig
            sin_w = np.sin(w)
            h_box = np.where(
                w > 1e-8, np.sin(ds * w) / np.where(np.abs(sin_w) > 1e-12, ds * sin_w, 1.0), 1.0
            )
            inv_pwr = 1.0 / np.maximum(h_box * h_box, 0.08)
        b_mat = b_mat * inv_pwr[None, :]
    return b_mat.astype(np.float32), np.asarray(sel_fc, dtype=np.float32)


def classify_spec_family(spec: Any) -> str:
    """Map a `StemSpec` (role + name) into one of the 5 canonical Demucs families."""
    role = str(getattr(spec, "role", "other") or "other").strip().lower()
    raw_name = str(getattr(spec, "name", "") or "")
    clean_name = re.sub(r"^\[FROZEN\]\s*", "", raw_name.strip(), flags=re.I).replace("_", " ")

    if role in _VOCAL_ROLES:
        return "vocals"
    if role in _DRUM_ROLES:
        return "drums"
    if role in _BASS_ROLES:
        return "bass"
    if role in _GUITAR_ROLES:
        return "guitar"
    if role in _OTHER_EXPLICIT_ROLES:
        if role == "other":
            if _VOCAL_NAME_RE.search(clean_name):
                return "vocals"
            if _BASS_NAME_RE.search(clean_name) and not _GUITAR_NAME_RE.search(clean_name):
                return "bass"
            if _DRUM_NAME_RE.search(clean_name) and not _GUITAR_NAME_RE.search(clean_name):
                return "drums"
            if _GUITAR_NAME_RE.search(clean_name) and not _OTHER_NAME_RE.search(clean_name):
                return "guitar"
        return "other"

    if role in ("lead", "solo"):
        if _VOCAL_NAME_RE.search(clean_name):
            return "vocals"
        if _OTHER_NAME_RE.search(clean_name):
            return "other"
        if _BASS_NAME_RE.search(clean_name):
            return "bass"
        return "guitar"

    if _VOCAL_NAME_RE.search(clean_name):
        return "vocals"
    if _DRUM_NAME_RE.search(clean_name):
        return "drums"
    if _BASS_NAME_RE.search(clean_name):
        return "bass"
    if _GUITAR_NAME_RE.search(clean_name):
        return "guitar"
    return "other"


def _cache_key_for_ref(path: Path, model: str = DEMUCS_MODEL_NAME) -> str:
    st = path.stat()
    raw = f"{REF_STEM_PROFILE_SCHEMA}|{path.resolve()}|{st.st_size}|{int(st.st_mtime)}|{model}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError as exc:
            _LOG.debug("Failed cleaning temp cache file %s: %s", tmp, exc)


def select_active_windows(
    audio_stereo: np.ndarray,
    sr: int,
    *,
    n_windows: int = 4,
    win_s: float = 15.0,
    active_floor_db: float = -45.0,
) -> list[np.ndarray]:
    """Pick up to `n_windows` evenly-spaced active `win_s`-second stereo clips from a reference."""
    x = np.asarray(audio_stereo, dtype=np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=-1)
    elif x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    elif x.shape[1] > 2:
        x = x[:, :2]
    n_total = int(x.shape[0])
    win_n = min(n_total, max(int(round(win_s * sr)), int(sr)))
    if n_total <= win_n:
        return [np.ascontiguousarray(x, dtype=np.float32)]

    margin = int(round(0.05 * n_total)) if n_total >= int(round(45.0 * sr)) else 0
    usable_start = margin
    usable_end = max(usable_start + win_n, n_total - margin)
    starts = list(range(usable_start, max(usable_start + 1, usable_end - win_n + 1), win_n))
    if not starts:
        starts = [0]

    rms_vals: list[tuple[int, float]] = []
    for st in starts:
        seg = x[st : st + win_n]
        rms_db = 10.0 * math.log10(float(np.mean(seg.astype(np.float64) ** 2)) + 1e-12)
        rms_vals.append((st, rms_db))
    peak_db = max(v for _, v in rms_vals)
    active_starts = [st for st, v in rms_vals if v > max(active_floor_db, peak_db - 18.0)]
    if not active_starts:
        active_starts = [
            st for st, _ in sorted(rms_vals, key=lambda kv: kv[1], reverse=True)[:n_windows]
        ]

    if len(active_starts) <= n_windows:
        chosen = active_starts
    else:
        idxs = np.linspace(0, len(active_starts) - 1, num=n_windows)
        chosen = [active_starts[int(round(i))] for i in idxs]
    return [np.ascontiguousarray(x[st : st + win_n], dtype=np.float32) for st in chosen]


def _bark_shape_np(
    audio_stereo: np.ndarray,
    b_mat: np.ndarray,
    *,
    n_fft: int = 2048,
    hop: int = 1024,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute zero-mean Bark spectral shape in dB over `b_mat` bands from `[N, 2]` stereo audio."""
    mono = 0.5 * (audio_stereo[:, 0].astype(np.float32) + audio_stereo[:, 1].astype(np.float32))
    n = len(mono)
    n_fft_eff = min(int(n_fft), max(64, 1 << int(math.floor(math.log2(max(64, n))))))
    if n_fft_eff != int(n_fft):
        mono = np.pad(mono, (0, max(0, int(n_fft) - n)))
        n_fft_eff = int(n_fft)
    win = np.hanning(n_fft_eff).astype(np.float32)
    hop_eff = max(1, min(int(hop), n_fft_eff))
    n_frames = max(1, 1 + (len(mono) - n_fft_eff) // hop_eff)
    pwr_acc = np.zeros(n_fft_eff // 2 + 1, dtype=np.float64)
    for fi in range(n_frames):
        s0 = fi * hop_eff
        fr = mono[s0 : s0 + n_fft_eff] * win
        spec = np.fft.rfft(fr)
        pwr_acc += spec.real * spec.real + spec.imag * spec.imag
    mean_pwr = (pwr_acc / float(n_frames)).astype(np.float32)
    e_bark = np.maximum(b_mat @ mean_pwr, eps)
    shape_db = 10.0 * np.log10(e_bark)
    return (shape_db - float(np.mean(shape_db))).astype(np.float32)


def extract_single_ref_record_from_windows(
    mix_windows: Sequence[np.ndarray],
    stem_windows: Sequence[Mapping[str, np.ndarray]],
    *,
    sr: int = SR_DEFAULT,
    active_thresh_db: float = -45.0,
) -> dict[str, Any]:
    """Compute per-reference median stem levels, cross-ratios & full `40 Hz - 8000 Hz` Bark shapes."""
    n_fft_ref = 4096 if int(sr) >= 32000 else 2048
    hop_ref = n_fft_ref // 2
    b_mat, fc_hz = build_bark_filterbank(float(sr), n_fft_ref, f_lo_hz=40.0, f_hi_hz=8000.0)
    fam_rels: dict[str, list[float]] = {f: [] for f in CANONICAL_FAMILIES}
    fam_shapes: dict[str, list[np.ndarray]] = {f: [] for f in CANONICAL_FAMILIES}
    gb_shapes: list[np.ndarray] = []
    gb_rels: list[float] = []
    ratio_vals: dict[str, list[float]] = {k: [] for k, _, _ in CROSS_FAMILY_RATIOS}

    for mix_w, sdict in zip(mix_windows, stem_windows, strict=False):
        mix = np.asarray(mix_w, dtype=np.float32)
        n = int(mix.shape[0])
        mix_rms_db = 10.0 * math.log10(float(np.mean(mix.astype(np.float64) ** 2)) + 1e-12)
        if mix_rms_db <= active_thresh_db:
            continue

        def _get(key: str, _sdict=sdict, _n=n) -> np.ndarray | None:
            arr = _sdict.get(key)
            if arr is None:
                return None
            a = np.asarray(arr, dtype=np.float32)
            if a.ndim == 1:
                a = np.stack([a, a], axis=-1)
            return a[:_n, :2]

        s_other = _get("other")
        s_piano = _get("piano")
        if s_other is not None and s_piano is not None:
            other_comb: np.ndarray | None = (s_other + s_piano).astype(np.float32)
        else:
            other_comb = s_other if s_other is not None else s_piano

        fam_map: dict[str, np.ndarray | None] = {
            "drums": _get("drums"),
            "bass": _get("bass"),
            "guitar": _get("guitar"),
            "other": other_comb,
            "vocals": _get("vocals"),
        }

        win_rms: dict[str, float] = {}
        win_act: dict[str, bool] = {}
        for fam in CANONICAL_FAMILIES:
            arr = fam_map[fam]
            if arr is None or arr.size == 0:
                win_act[fam] = False
                continue
            f_rms_db = 10.0 * math.log10(float(np.mean(arr.astype(np.float64) ** 2)) + 1e-12)
            win_rms[fam] = f_rms_db
            is_act = bool(f_rms_db > active_thresh_db and f_rms_db > (mix_rms_db - 28.0))
            win_act[fam] = is_act
            if is_act:
                fam_rels[fam].append(f_rms_db - mix_rms_db)
                fam_shapes[fam].append(_bark_shape_np(arr, b_mat, n_fft=n_fft_ref, hop=hop_ref))

        # Demucs-invariant guitar+bass harmonic sum (eliminates 11-13 dB Demucs bass-mid bleed bias >300 Hz)
        if (
            win_act.get("guitar")
            and win_act.get("bass")
            and fam_map["guitar"] is not None
            and fam_map["bass"] is not None
        ):
            gb_arr = (fam_map["guitar"] + fam_map["bass"]).astype(np.float32)
            gb_rms_db = 10.0 * math.log10(float(np.mean(gb_arr.astype(np.float64) ** 2)) + 1e-12)
            gb_rels.append(gb_rms_db - mix_rms_db)
            gb_shapes.append(_bark_shape_np(gb_arr, b_mat, n_fft=n_fft_ref, hop=hop_ref))

        for rname, fa, fb in CROSS_FAMILY_RATIOS:
            if win_act.get(fa) and win_act.get(fb):
                ratio_vals[rname].append(win_rms[fa] - win_rms[fb])

    families_out: dict[str, dict[str, Any]] = {}
    for fam in CANONICAL_FAMILIES:
        if fam_rels[fam]:
            med_rel = float(np.median(fam_rels[fam]))
            med_shape = np.median(np.stack(fam_shapes[fam], axis=0), axis=0)
            med_shape = med_shape - float(np.mean(med_shape))
            families_out[fam] = {
                "active": True,
                "rel_level_db": round(med_rel, 3),
                "bark_shape_db": [round(float(v), 3) for v in med_shape.tolist()],
                "n_active_windows": len(fam_rels[fam]),
            }
        else:
            families_out[fam] = {
                "active": False,
                "rel_level_db": -60.0,
                "bark_shape_db": [0.0] * len(fc_hz),
                "n_active_windows": 0,
            }

    gb_out: dict[str, Any] | None = None
    if gb_shapes:
        gb_med = np.median(np.stack(gb_shapes, axis=0), axis=0)
        gb_med = gb_med - float(np.mean(gb_med))
        gb_out = {
            "active": True,
            "rel_level_db": round(float(np.median(gb_rels)), 3),
            "bark_shape_db": [round(float(v), 3) for v in gb_med.tolist()],
            "n_active_windows": len(gb_shapes),
        }

    ratios_out: dict[str, float | None] = {
        rname: (round(float(np.median(vals)), 3) if vals else None)
        for rname, vals in ratio_vals.items()
    }
    out_rec: dict[str, Any] = {
        "schema": REF_STEM_PROFILE_SCHEMA,
        "model": DEMUCS_MODEL_NAME,
        "sr": int(sr),
        "bark_fc_hz": [round(float(v), 2) for v in fc_hz.tolist()],
        "families": families_out,
        "cross_ratios": ratios_out,
    }
    if gb_out is not None:
        out_rec["guitar_bass_shape"] = gb_out
    return out_rec


def _corridor_from_values(vals: Sequence[float]) -> CorridorStat:
    arr = np.asarray(list(vals), dtype=np.float64)
    k = len(arr)
    med = float(np.median(arr))
    if k <= 1:
        return CorridorStat(lo_db=med, hi_db=med, median_db=med, n_active=k)
    if k >= 5:
        q1, q3 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
        iqr = max(q3 - q1, 1e-6)
        arr = np.clip(arr, q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    return CorridorStat(
        lo_db=float(np.min(arr)), hi_db=float(np.max(arr)), median_db=med, n_active=k
    )


def aggregate_ref_records(
    records: Sequence[Mapping[str, Any]], *, ref_keys: Sequence[str] = ()
) -> RefStemProfile:
    """Aggregate `K >= 1` per-reference records into a `RefStemProfile` with corridors + medians."""
    if not records:
        _, fc = build_bark_filterbank(float(SR_DEFAULT), 4096, f_lo_hz=40.0, f_hi_hz=8000.0)
        return RefStemProfile(
            n_refs=0, bark_fc_hz=fc.tolist(), families={}, cross_ratios={}, ref_keys=[]
        )

    fc_hz = [float(v) for v in records[0]["bark_fc_hz"]]
    n_bands = len(fc_hz)
    families: dict[str, FamilyStemTarget] = {}
    for fam in CANONICAL_FAMILIES:
        act_rows = [
            rec["families"][fam]
            for rec in records
            if fam in (rec.get("families") or {}) and bool(rec["families"][fam].get("active"))
        ]
        if not act_rows:
            families[fam] = FamilyStemTarget(
                family=fam,
                active=False,
                rel_level_db=CorridorStat(lo_db=-60.0, hi_db=-60.0, median_db=-60.0, n_active=0),
                bark_shape_median_db=[0.0] * n_bands,
                bark_shape_lo_db=[0.0] * n_bands,
                bark_shape_hi_db=[0.0] * n_bands,
            )
            continue
        rel_stat = _corridor_from_values([float(r["rel_level_db"]) for r in act_rows])
        shapes = np.asarray([r["bark_shape_db"] for r in act_rows], dtype=np.float64)
        s_med = np.median(shapes, axis=0)
        if shapes.shape[0] >= 5:
            q1, q3 = np.percentile(shapes, 25, axis=0), np.percentile(shapes, 75, axis=0)
            iqr = np.maximum(q3 - q1, 1e-6)
            shapes_c = np.clip(shapes, q1 - 1.5 * iqr, q3 + 1.5 * iqr)
            s_lo, s_hi = np.min(shapes_c, axis=0), np.max(shapes_c, axis=0)
        else:
            s_lo, s_hi = np.min(shapes, axis=0), np.max(shapes, axis=0)
        families[fam] = FamilyStemTarget(
            family=fam,
            active=True,
            rel_level_db=rel_stat,
            bark_shape_median_db=[round(float(v), 3) for v in s_med.tolist()],
            bark_shape_lo_db=[round(float(v), 3) for v in s_lo.tolist()],
            bark_shape_hi_db=[round(float(v), 3) for v in s_hi.tolist()],
        )

    cross_ratios: dict[str, CorridorStat] = {}
    for rname, _, _ in CROSS_FAMILY_RATIOS:
        vals = [
            float(rec["cross_ratios"][rname])
            for rec in records
            if isinstance(rec.get("cross_ratios"), Mapping)
            and rec["cross_ratios"].get(rname) is not None
        ]
        if vals:
            cross_ratios[rname] = _corridor_from_values(vals)

    gb_rows = [
        rec["guitar_bass_shape"]
        for rec in records
        if isinstance(rec.get("guitar_bass_shape"), Mapping)
        and bool(rec["guitar_bass_shape"].get("active"))
    ]
    gb_target: FamilyStemTarget | None = None
    if gb_rows:
        gb_rel = _corridor_from_values([float(r["rel_level_db"]) for r in gb_rows])
        gb_sh = np.asarray([r["bark_shape_db"] for r in gb_rows], dtype=np.float64)
        gb_med = np.median(gb_sh, axis=0)
        if gb_sh.shape[0] >= 5:
            q1, q3 = np.percentile(gb_sh, 25, axis=0), np.percentile(gb_sh, 75, axis=0)
            iqr = np.maximum(q3 - q1, 1e-6)
            gb_c = np.clip(gb_sh, q1 - 1.5 * iqr, q3 + 1.5 * iqr)
            gb_lo, gb_hi = np.min(gb_c, axis=0), np.max(gb_c, axis=0)
        else:
            gb_lo, gb_hi = np.min(gb_sh, axis=0), np.max(gb_sh, axis=0)
        gb_target = FamilyStemTarget(
            family="guitar_bass",
            active=True,
            rel_level_db=gb_rel,
            bark_shape_median_db=[round(float(v), 3) for v in gb_med.tolist()],
            bark_shape_lo_db=[round(float(v), 3) for v in gb_lo.tolist()],
            bark_shape_hi_db=[round(float(v), 3) for v in gb_hi.tolist()],
        )

    has_external = any(str(r.get("model", "")) == EXTERNAL_PRESEP_MODEL_NAME for r in records)
    return RefStemProfile(
        n_refs=len(records),
        bark_fc_hz=fc_hz,
        families=families,
        cross_ratios=cross_ratios,
        model=(EXTERNAL_PRESEP_MODEL_NAME if has_external else DEMUCS_MODEL_NAME),
        ref_keys=list(ref_keys),
        guitar_bass_shape=gb_target,
    )


@contextlib.contextmanager
def _exclusive_neural_lock(lock_path: Path = NEURAL_LOCK_PATH):
    """Acquire exclusive flock matching `neural_daemon.py` so neural models never load concurrently."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _separate_windows_htdemucs(
    windows_by_ref: Mapping[str, Sequence[np.ndarray]],
    *,
    device: str | None = None,
) -> dict[str, list[dict[str, np.ndarray]]]:
    """Run `htdemucs_6s` under exclusive neural flock over sampled windows and release GPU RAM."""
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    results: dict[str, list[dict[str, np.ndarray]]] = {}
    with _exclusive_neural_lock():
        dev_str = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        dev = torch.device(dev_str)
        model = None
        try:
            with (
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                model = get_model(DEMUCS_MODEL_NAME).to(dev).eval()
            src_names = list(model.sources)
            for ref_key, wins in windows_by_ref.items():
                ref_stems: list[dict[str, np.ndarray]] = []
                for seg in wins:
                    wav_t = (
                        torch.from_numpy(np.ascontiguousarray(seg.T, dtype=np.float32))
                        .unsqueeze(0)
                        .to(dev)
                    )
                    with torch.no_grad():
                        stems_np = (
                            apply_model(
                                model,
                                wav_t,
                                device=dev,
                                split=True,
                                overlap=0.25,
                                shifts=1,
                                progress=False,
                            )[0]
                            .cpu()
                            .numpy()
                        )
                    del wav_t
                    ref_stems.append(
                        {
                            nm: np.ascontiguousarray(stems_np[idx].T, dtype=np.float32)
                            for idx, nm in enumerate(src_names)
                        }
                    )
                results[ref_key] = ref_stems
        finally:
            del model
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
    return results


def _load_external_manifest(manifest_path: Path = DEFAULT_EXTERNAL_MANIFEST) -> dict[str, Path]:
    """Load optional out-of-repo mapping of reference audio path -> pre-separated external stem dir."""
    if not manifest_path.exists():
        return {}
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        out: dict[str, Path] = {}
        if isinstance(raw, Mapping):
            for k, v in raw.items():
                kp = str(Path(k).expanduser().resolve())
                vp = Path(str(v)).expanduser().resolve()
                if vp.is_dir() and (vp / "00_mix.wav").exists():
                    out[kp] = vp
        return out
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        _LOG.warning("Failed reading external stem manifest %s: %s", manifest_path, exc)
        return {}


def _extract_record_from_preseparated_dir(
    stem_dir: Path,
    *,
    n_windows: int = 4,
    win_s: float = 15.0,
    model_name: str = EXTERNAL_PRESEP_MODEL_NAME,
) -> dict[str, Any]:
    """Build a `ref_stem_profile_v2` record directly from pre-separated WAV stems (`00_mix.wav` + stems)."""
    import soundfile as sf

    mix_path = stem_dir / "00_mix.wav"
    info = sf.info(str(mix_path))
    sr = int(info.samplerate)
    n_total = int(info.frames)
    win_n = min(n_total, max(int(round(win_s * sr)), sr))
    margin = int(round(0.05 * n_total)) if n_total >= int(round(45.0 * sr)) else 0
    usable_start = margin
    usable_end = max(usable_start + win_n, n_total - margin)
    starts = list(range(usable_start, max(usable_start + 1, usable_end - win_n + 1), win_n)) or [0]

    def _read_opt(name: str, st: int) -> np.ndarray | None:
        fp = stem_dir / f"{name}.wav"
        if not fp.exists():
            return None
        arr, _ = sf.read(str(fp), start=st, frames=win_n, dtype="float32", always_2d=True)
        if arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        return np.ascontiguousarray(arr[:, :2], dtype=np.float32)

    def _rms_db(arr: np.ndarray | None) -> float:
        if arr is None or arr.size == 0:
            return -120.0
        return 10.0 * math.log10(float(np.mean(arr.astype(np.float64) ** 2)) + 1e-12)

    # Scan candidate windows to select true full-band sections (excluding quiet intros & bass-only breakdowns)
    cand_info: list[tuple[int, float, float, float, float]] = []
    for st in starts:
        x_w, _ = sf.read(str(mix_path), start=st, frames=win_n, dtype="float32", always_2d=True)
        mix_db = _rms_db(x_w)
        if mix_db <= -45.0:
            continue
        dr_db = _rms_db(_read_opt("drums", st))
        bs_db = _rms_db(_read_opt("bass", st))
        eg = _read_opt("e_guitar", st)
        ag = _read_opt("ac_guitar", st)
        if eg is not None and ag is not None:
            gt_db = _rms_db(eg + ag)
        else:
            gt_db = max(_rms_db(eg), _rms_db(ag), _rms_db(_read_opt("guitar", st)))
        cand_info.append((st, mix_db, dr_db, bs_db, gt_db))

    if not cand_info:
        chosen = [starts[len(starts) // 2]]
    else:
        pk_mix = max(r[1] for r in cand_info)
        pk_dr = max(r[2] for r in cand_info)
        pk_bs = max(r[3] for r in cand_info)
        pk_gt = max(r[4] for r in cand_info)
        full_band = [
            r
            for r in cand_info
            if r[1] >= pk_mix - 6.0
            and (pk_dr <= -45.0 or r[2] >= pk_dr - 12.0)
            and (pk_bs <= -45.0 or r[3] >= pk_bs - 12.0)
            and (pk_gt <= -45.0 or r[4] >= pk_gt - 12.0)
        ]
        pool = (
            full_band if full_band else [r for r in cand_info if r[1] >= pk_mix - 8.0] or cand_info
        )
        pool_sorted = sorted(pool, key=lambda r: r[0])
        if len(pool_sorted) <= n_windows:
            chosen = [r[0] for r in pool_sorted]
        else:
            idxs = np.linspace(0, len(pool_sorted) - 1, num=n_windows, dtype=int)
            chosen = [pool_sorted[int(i)][0] for i in idxs]

    mix_wins: list[np.ndarray] = []
    stem_wins: list[dict[str, np.ndarray]] = []
    for st in chosen:
        mw, _ = sf.read(str(mix_path), start=st, frames=win_n, dtype="float32", always_2d=True)
        if mw.shape[1] == 1:
            mw = np.repeat(mw, 2, axis=1)
        mix_wins.append(np.ascontiguousarray(mw[:, :2], dtype=np.float32))
        st_map: dict[str, np.ndarray] = {}
        for nm in ("drums", "bass", "vocals"):
            a = _read_opt(nm, st)
            if a is not None:
                st_map[nm] = a
        eg = _read_opt("e_guitar", st)
        ag = _read_opt("ac_guitar", st)
        if eg is not None and ag is not None:
            st_map["guitar"] = (eg + ag).astype(np.float32)
        elif eg is not None:
            st_map["guitar"] = eg
        elif ag is not None:
            st_map["guitar"] = ag
        else:
            g = _read_opt("guitar", st)
            if g is not None:
                st_map["guitar"] = g
        oth_parts = [
            p
            for p in (
                _read_opt(nm, st) for nm in ("keys", "piano", "other", "strings", "wind", "sfx")
            )
            if p is not None
        ]
        if oth_parts:
            oth = oth_parts[0].copy()
            for p in oth_parts[1:]:
                oth += p
            st_map["other"] = oth
        stem_wins.append(st_map)

    rec = extract_single_ref_record_from_windows(mix_wins, stem_wins, sr=sr)
    rec["model"] = model_name
    rec["preseparated_dir"] = str(stem_dir)
    return rec


def compute_or_load_ref_stem_profile(
    ref_paths: Sequence[str | Path],
    *,
    sr: int = SR_DEFAULT,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    n_windows: int = 4,
    win_s: float = 15.0,
    allow_compute: bool = True,
    force_recompute: bool = False,
    device: str | None = None,
    stem_separator: Callable[[Sequence[np.ndarray], int], Sequence[Mapping[str, np.ndarray]]]
    | None = None,
    preseparated_dirs: Mapping[str, str | Path] | None = None,
) -> RefStemProfile | None:
    """Load or compute disk-cached stem profile across `ref_paths` (prefers pre-separated external stems if mapped).

    Samples `n_windows` active `win_s`-second windows per uncached reference track (~10s/track on MPS for
    `htdemucs_6s`, instant for pre-separated external stem dirs), persists each track's profile atomically
    under `cache_dir` keyed by path+size+mtime+model, and returns the aggregated `RefStemProfile`.
    """
    valid_paths = [
        Path(p).expanduser().resolve() for p in ref_paths if Path(p).expanduser().exists()
    ]
    if not valid_paths:
        return None

    external_map = (
        _load_external_manifest()
        if preseparated_dirs is None
        else {
            str(Path(k).expanduser().resolve()): Path(str(v)).expanduser().resolve()
            for k, v in preseparated_dirs.items()
        }
    )
    cdir = Path(cache_dir)
    records_by_key: dict[str, dict[str, Any]] = {}
    ordered_keys: list[str] = []
    uncached: list[tuple[str, Path, Path]] = []

    for p in valid_paths:
        presep_dir = external_map.get(str(p))
        if presep_dir is not None and (presep_dir / "00_mix.wav").exists():
            dkey = _cache_key_for_ref(p, model=EXTERNAL_PRESEP_MODEL_NAME)
            dcpath = cdir / f"ref_{dkey}.json"
            if not force_recompute and dcpath.exists():
                try:
                    doc = json.loads(dcpath.read_text(encoding="utf-8"))
                    if (
                        doc.get("schema") == REF_STEM_PROFILE_SCHEMA
                        and doc.get("model") == EXTERNAL_PRESEP_MODEL_NAME
                    ):
                        ordered_keys.append(dkey)
                        records_by_key[dkey] = doc
                        continue
                except (OSError, json.JSONDecodeError, ValueError, KeyError) as exc:
                    _LOG.warning(
                        "Corrupt external stem profile cache %s (%s); recomputing", dcpath.name, exc
                    )
            try:
                rec = _extract_record_from_preseparated_dir(
                    presep_dir, n_windows=n_windows, win_s=win_s
                )
                ordered_keys.append(dkey)
                records_by_key[dkey] = rec
                _atomic_write_json(dcpath, rec)
                continue
            except (OSError, RuntimeError, ValueError) as exc:
                _LOG.warning(
                    "Pre-separated external stem extraction failed for %s (%s); falling back to %s",
                    presep_dir,
                    exc,
                    DEMUCS_MODEL_NAME,
                )
        key = _cache_key_for_ref(p, model=DEMUCS_MODEL_NAME)
        ordered_keys.append(key)
        cpath = cdir / f"ref_{key}.json"
        if not force_recompute and cpath.exists():
            try:
                doc = json.loads(cpath.read_text(encoding="utf-8"))
                if (
                    doc.get("schema") == REF_STEM_PROFILE_SCHEMA
                    and doc.get("model") == DEMUCS_MODEL_NAME
                ):
                    records_by_key[key] = doc
                    continue
            except (OSError, json.JSONDecodeError, ValueError, KeyError) as exc:
                _LOG.warning("Corrupt ref stem profile cache %s (%s); recomputing", cpath.name, exc)
        uncached.append((key, p, cpath))

    if uncached and allow_compute:
        try:
            from mix_alchemist.audit.scorer import load_audio
        except ImportError as exc:
            _LOG.warning("load_audio unavailable (%s); skipping uncached ref stem extraction", exc)
            uncached = []

        windows_by_key: dict[str, list[np.ndarray]] = {}
        sr_by_key: dict[str, int] = {}
        cpath_by_key: dict[str, Path] = {}
        for key, p, cpath in uncached:
            try:
                wav, load_sr = load_audio(p, target_sr=int(sr))
                wins = select_active_windows(wav, load_sr, n_windows=n_windows, win_s=win_s)
                if wins:
                    windows_by_key[key] = wins
                    sr_by_key[key] = int(load_sr)
                    cpath_by_key[key] = cpath
            except (OSError, RuntimeError, ValueError) as exc:  # noqa: PERF203
                _LOG.warning("Failed reading reference audio for key %s: %s", key, exc)

        if windows_by_key:
            try:
                if stem_separator is not None:
                    sep_by_key = {
                        k: list(stem_separator(wins, sr_by_key[k]))
                        for k, wins in windows_by_key.items()
                    }
                else:
                    sep_by_key = _separate_windows_htdemucs(windows_by_key, device=device)
                for key, stems_list in sep_by_key.items():
                    rec = extract_single_ref_record_from_windows(
                        windows_by_key[key],
                        stems_list,
                        sr=sr_by_key[key],
                    )
                    records_by_key[key] = rec
                    _atomic_write_json(cpath_by_key[key], rec)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                _LOG.warning(
                    "Demucs stem separation failed (%s); falling back to cached refs only", exc
                )

    records = [records_by_key[k] for k in ordered_keys if k in records_by_key]
    keys_used = [k for k in ordered_keys if k in records_by_key]
    if not records:
        return None
    return aggregate_ref_records(records, ref_keys=keys_used)


class DiffRefStemMatchLoss(nn.Module):
    """Fast (`< 2 ms/step` MPS) differentiable stem-to-stem reference corridor & Bark shape loss.

    Groups `DiffMixGraph` active leaf/subtree outputs by canonical Demucs family (`drums`, `bass`,
    `guitar`, `other`, `vocals`), automatically skips `vocals` on instrumental songs, and computes:
      (a) Soft corridor penalty (`+/- deadzone_db` around `[lo, hi]`) on `(family_db - mix_db)` and
          key cross-family ratios (`guitar - other`, `guitar - drums`, `bass - drums`) ONLY on
          windows where both participating families are active (`> active_thresh_db`).
      (b) Gentle normalized Bark spectral shape match (`200 Hz - 5.5 kHz`) via 4x `avg_pool1d`
          downsampling with exact boxcar compensation.
    """

    def __init__(
        self,
        profile: RefStemProfile | Mapping[str, Any],
        *,
        sr: int = SR_DEFAULT,
        deadzone_db: float = 0.5,
        active_thresh_db: float = -45.0,
        f_lo_hz: float = 40.0,
        f_hi_hz: float = 8000.0,
        w_level: float = 1.4,
        w_cross: float = 2.2,
        w_shape: float = 1.2,
        shape_med_pull: float = 0.35,
        song_has_vocals: bool | None = None,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.profile = (
            profile if isinstance(profile, RefStemProfile) else RefStemProfile.from_dict(profile)
        )
        self.sr = int(sr)
        self.deadzone_db = float(deadzone_db)
        self.active_thresh_db = float(active_thresh_db)
        self.w_level = float(w_level)
        self.w_cross = float(w_cross)
        self.w_shape = float(w_shape)
        self.shape_med_pull = float(shape_med_pull)
        self.song_has_vocals = song_has_vocals
        self.eps = float(eps)

        # Anti-aliased 2x decimation at 44.1/48 kHz -> ~22-24 kHz (Nyquist 11-12 kHz > 8 kHz full band!)
        self.downsample_factor = 2 if (self.sr >= 36000 and float(f_hi_hz) <= 9500.0) else 1
        self.sr_ds = float(self.sr) / float(self.downsample_factor)
        self.n_fft_ds = 1024 if self.sr_ds <= 26000.0 else 2048
        self.hop_ds = self.n_fft_ds // 2

        aa_kern = _build_aa_fir_kernel(self.downsample_factor)
        self.register_buffer("_aa_kern", torch.from_numpy(aa_kern).view(1, 1, -1))
        b_mat, fc_ds = build_bark_filterbank(
            self.sr_ds,
            self.n_fft_ds,
            f_lo_hz=f_lo_hz,
            f_hi_hz=f_hi_hz,
            downsample_comp=self.downsample_factor,
            aa_kernel=(aa_kern if self.downsample_factor > 1 else None),
        )
        self.register_buffer("B_shape", torch.from_numpy(b_mat))
        self.register_buffer("fc_shape_hz", torch.from_numpy(fc_ds))
        self.register_buffer(
            "_stft_win", torch.hann_window(self.n_fft_ds, periodic=True, dtype=torch.float32)
        )

        # Align profile Bark targets (40-8000 Hz) onto our active `fc_ds` bands with domain-gap band masks:
        # - bass: sub/low-end anchor ONLY (<=320 Hz) to avoid 11-13 dB Demucs bass-mid bleed bias
        # - guitar_bass (harmonic sum): >=300 Hz (invariant to Demucs bass-vs-guitar mid split)
        # - drums/guitar/other/vocals: full 40-8000 Hz
        prof_fc = np.asarray(self.profile.bark_fc_hz, dtype=np.float64)
        self._fam_shape_idx: dict[str, int] = {}
        med_rows: list[np.ndarray] = []
        lo_rows: list[np.ndarray] = []
        hi_rows: list[np.ndarray] = []
        mask_rows: list[np.ndarray] = []

        def _append_target(
            key_name: str, ft: FamilyStemTarget | None, band_mask: np.ndarray
        ) -> None:
            if ft is None or not ft.active or len(ft.bark_shape_median_db) == 0:
                return
            if not bool(np.any(band_mask > 0.5)):
                band_mask = np.ones(len(fc_ds), dtype=np.float64)
            if len(prof_fc) == len(ft.bark_shape_median_db) and len(prof_fc) > 0:
                med_v = np.interp(
                    fc_ds.astype(np.float64),
                    prof_fc,
                    np.asarray(ft.bark_shape_median_db, dtype=np.float64),
                )
                lo_v = np.interp(
                    fc_ds.astype(np.float64),
                    prof_fc,
                    np.asarray(ft.bark_shape_lo_db, dtype=np.float64),
                )
                hi_v = np.interp(
                    fc_ds.astype(np.float64),
                    prof_fc,
                    np.asarray(ft.bark_shape_hi_db, dtype=np.float64),
                )
            else:
                med_v = np.zeros(len(fc_ds), dtype=np.float64)
                lo_v = np.zeros(len(fc_ds), dtype=np.float64)
                hi_v = np.zeros(len(fc_ds), dtype=np.float64)
            # Re-center over the active masked bands so mean offset is exactly 0 dB
            w_m = band_mask / max(float(np.sum(band_mask)), 1.0)
            shift = float(np.sum(med_v * w_m))
            med_rows.append((med_v - shift).astype(np.float32))
            lo_rows.append((lo_v - shift).astype(np.float32))
            hi_rows.append((hi_v - shift).astype(np.float32))
            mask_rows.append(band_mask.astype(np.float32))
            self._fam_shape_idx[key_name] = len(med_rows) - 1

        full_mask = np.ones(len(fc_ds), dtype=np.float64)
        bass_low_mask = (fc_ds.astype(np.float64) <= 320.0).astype(np.float64)
        gb_hi_mask = (fc_ds.astype(np.float64) >= 300.0).astype(np.float64)
        use_full_band_bass = str(getattr(self.profile, "model", "")) == EXTERNAL_PRESEP_MODEL_NAME
        for fam in CANONICAL_FAMILIES:
            bm = (
                bass_low_mask
                if (fam == "bass" and (not use_full_band_bass) and bool(np.sum(bass_low_mask) >= 2))
                else full_mask
            )
            _append_target(fam, self.profile.families.get(fam), bm)
        if self.profile.guitar_bass_shape is not None:
            _append_target("guitar_bass", self.profile.guitar_bass_shape, gb_hi_mask)

        if med_rows:
            self.register_buffer("_prof_shape_med", torch.from_numpy(np.stack(med_rows, axis=0)))
            self.register_buffer("_prof_shape_lo", torch.from_numpy(np.stack(lo_rows, axis=0)))
            self.register_buffer("_prof_shape_hi", torch.from_numpy(np.stack(hi_rows, axis=0)))
            self.register_buffer("_prof_shape_mask", torch.from_numpy(np.stack(mask_rows, axis=0)))
        else:
            empty = torch.zeros((0, len(fc_ds)), dtype=torch.float32)
            self.register_buffer("_prof_shape_med", empty)
            self.register_buffer("_prof_shape_lo", empty)
            self.register_buffer("_prof_shape_hi", empty)
            self.register_buffer("_prof_shape_mask", empty)

    def _group_family_nodes(
        self,
        nodes: Mapping[int, torch.Tensor],
        specs: Sequence[Any],
    ) -> dict[str, torch.Tensor]:
        """Group active `DiffMixGraph` nodes by canonical family without double-counting parent buses."""
        k = len(specs)
        idx_by_tid = {int(getattr(sp, "track_idx", i)): i for i, sp in enumerate(specs)}
        children: dict[int, list[int]] = {i: [] for i in range(k)}
        roots: list[int] = []
        for i, sp in enumerate(specs):
            p_tid = getattr(sp, "parent_idx", None)
            if p_tid is not None and int(p_tid) in idx_by_tid and idx_by_tid[int(p_tid)] != i:
                children[idx_by_tid[int(p_tid)]].append(i)
            else:
                roots.append(i)

        leaf_fam: dict[int, str] = {}
        for i, sp in enumerate(specs):
            if not children[i] and not getattr(sp, "is_bus", False):
                leaf_fam[i] = classify_spec_family(sp)

        def _subtree_fams(ni: int, visited: set[int]) -> set[str]:
            if ni in visited:
                return set()
            visited.add(ni)
            if not children[ni]:
                return (
                    {leaf_fam[ni]}
                    if ni in leaf_fam
                    else (
                        {classify_spec_family(specs[ni])}
                        if not getattr(specs[ni], "is_bus", False)
                        else set()
                    )
                )
            out: set[str] = set()
            for c in children[ni]:
                out |= _subtree_fams(c, visited)
            return out

        selected_by_fam: dict[str, list[int]] = {f: [] for f in CANONICAL_FAMILIES}

        def _collect(ni: int, visited: set[int]) -> None:
            if ni in visited:
                return
            visited.add(ni)
            fams = _subtree_fams(ni, set())
            if not fams:
                return
            if len(fams) == 1 and ni in nodes:
                fam = next(iter(fams))
                selected_by_fam[fam].append(ni)
            else:
                for c in children[ni]:
                    _collect(c, visited)

        for r in roots:
            _collect(r, set())

        fam_wavs: dict[str, torch.Tensor] = {}
        for fam, idxs in selected_by_fam.items():
            if fam == "vocals" and self.song_has_vocals is False:
                continue
            if not idxs:
                continue
            acc = nodes[idxs[0]]
            for ni in idxs[1:]:
                acc = acc + nodes[ni]
            fam_wavs[fam] = acc
        return fam_wavs

    @staticmethod
    def _corridor_penalty(
        val: torch.Tensor, lo: float | torch.Tensor, hi: float | torch.Tensor, deadzone: float
    ) -> torch.Tensor:
        """Smooth Huber penalty outside `[lo - deadzone, hi + deadzone]`, exact 0 inside deadzone."""
        excess = F.relu(val - (hi + deadzone)) + F.relu((lo - deadzone) - val)
        return F.huber_loss(excess, torch.zeros_like(excess), delta=3.0, reduction="none")

    def forward(
        self,
        nodes: Mapping[int, torch.Tensor],
        specs: Sequence[Any],
        mix_stereo: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        dev, dt = mix_stereo.device, mix_stereo.dtype
        zero = torch.zeros((), dtype=dt, device=dev)

        fam_wavs = self._group_family_nodes(nodes, specs)
        if not fam_wavs:
            return zero, {
                "ref_level_loss": zero,
                "ref_cross_loss": zero,
                "ref_shape_loss": zero,
                "n_active_fams": zero,
            }

        mix_rms_db = 10.0 * torch.log10(mix_stereo.pow(2).mean(dim=(-2, -1)).clamp(min=self.eps))
        mix_act = (mix_rms_db.detach() > self.active_thresh_db).to(dt)

        fam_rms_db: dict[str, torch.Tensor] = {}
        fam_act: dict[str, torch.Tensor] = {}
        for fam, wav in fam_wavs.items():
            r_db = 10.0 * torch.log10(wav.pow(2).mean(dim=(-2, -1)).clamp(min=self.eps))
            fam_rms_db[fam] = r_db
            fam_act[fam] = (r_db.detach() > self.active_thresh_db).to(dt)

        # (a1) Per-family relative level to full mix (`family_db - mix_db`), 0 CPU-GPU syncs
        lvl_num = zero
        lvl_den = zero
        for fam, r_db in fam_rms_db.items():
            ft = self.profile.families.get(fam)
            if ft is None or not ft.active:
                continue
            w = fam_act[fam] * mix_act
            w_sum = w.sum()
            has_act = (w_sum > 0.5).to(dt)
            rel_db = r_db - mix_rms_db
            pen = self._corridor_penalty(
                rel_db, ft.rel_level_db.lo_db, ft.rel_level_db.hi_db, self.deadzone_db
            )
            lvl_num = lvl_num + ((pen * w).sum() / w_sum.clamp(min=1.0)) * has_act
            lvl_den = lvl_den + has_act
        l_level = lvl_num / lvl_den.clamp(min=1.0)

        # (a2) Key cross-family balance ratios (ONLY on windows where BOTH families are active > -45 dB)
        cross_num = zero
        cross_den = zero
        for rname, fa, fb in CROSS_FAMILY_RATIOS:
            stat = self.profile.cross_ratios.get(rname)
            if stat is None or fa not in fam_rms_db or fb not in fam_rms_db:
                continue
            w = fam_act[fa] * fam_act[fb]
            w_sum = w.sum()
            has_act = (w_sum > 0.5).to(dt)
            diff_db = fam_rms_db[fa] - fam_rms_db[fb]
            pen = self._corridor_penalty(diff_db, stat.lo_db, stat.hi_db, self.deadzone_db)
            cross_num = cross_num + ((pen * w).sum() / w_sum.clamp(min=1.0)) * has_act
            cross_den = cross_den + has_act
        l_cross = cross_num / cross_den.clamp(min=1.0)

        # (b) Fast batched normalized Bark spectral shape match (`40 Hz - 8000 Hz`) with anti-aliased decimation
        #     and Demucs domain-gap masking (bass anchored <=320 Hz; guitar+bass harmonic sum >=300 Hz).
        shape_wavs: dict[str, torch.Tensor] = {
            f: fam_wavs[f] for f in fam_wavs if f in self._fam_shape_idx
        }
        shape_acts: dict[str, torch.Tensor] = {f: fam_act[f] for f in shape_wavs}
        if "guitar_bass" in self._fam_shape_idx and "guitar" in fam_wavs and "bass" in fam_wavs:
            shape_wavs["guitar_bass"] = fam_wavs["guitar"] + fam_wavs["bass"]
            shape_acts["guitar_bass"] = fam_act["guitar"] * fam_act["bass"]
        shape_fams = list(shape_wavs.keys())
        if shape_fams and self._prof_shape_med.shape[0] > 0:
            x_cat = torch.stack([shape_wavs[f] for f in shape_fams], dim=0)  # [F_cnt, S, 2, N]
            f_cnt, s_cnt, _c, n_samp = x_cat.shape
            x_mono = 0.5 * (x_cat[:, :, 0] + x_cat[:, :, 1]).reshape(f_cnt * s_cnt, n_samp)
            if self.downsample_factor > 1 and n_samp >= self.downsample_factor * 64:
                kern = self._aa_kern.to(device=dev, dtype=dt)
                x_mono = F.conv1d(
                    x_mono.unsqueeze(1),
                    kern,
                    stride=self.downsample_factor,
                    padding=int(kern.shape[-1]) // 2,
                ).squeeze(1)
            n_eff = int(x_mono.shape[-1])
            n_fft_eff = min(self.n_fft_ds, n_eff)
            win = (
                self._stft_win.to(device=dev, dtype=dt)
                if n_fft_eff == self.n_fft_ds
                else torch.hann_window(n_fft_eff, periodic=True, dtype=dt, device=dev)
            )
            n_frames = max(1, n_eff // n_fft_eff)
            frames = (
                x_mono[:, : n_frames * n_fft_eff].reshape(f_cnt * s_cnt, n_frames, n_fft_eff) * win
            )
            z = torch.fft.rfft(frames, dim=-1)
            mean_pwr = (z.real * z.real + z.imag * z.imag).mean(dim=1).reshape(f_cnt, s_cnt, -1)
            b_mat = self.B_shape.to(device=dev, dtype=dt)
            if b_mat.shape[-1] != mean_pwr.shape[-1]:
                b_mat = F.interpolate(
                    b_mat.unsqueeze(0), size=mean_pwr.shape[-1], mode="linear", align_corners=False
                ).squeeze(0)
            e_bark = torch.matmul(mean_pwr, b_mat.transpose(0, 1))
            shape_db = 10.0 * torch.log10(e_bark.clamp(min=self.eps))

            p_idx = torch.tensor(
                [self._fam_shape_idx[f] for f in shape_fams], dtype=torch.long, device=dev
            )
            t_med = (
                self._prof_shape_med.to(device=dev, dtype=dt).index_select(0, p_idx).unsqueeze(1)
            )
            t_lo = self._prof_shape_lo.to(device=dev, dtype=dt).index_select(0, p_idx).unsqueeze(1)
            t_hi = self._prof_shape_hi.to(device=dev, dtype=dt).index_select(0, p_idx).unsqueeze(1)
            t_msk = (
                self._prof_shape_mask.to(device=dev, dtype=dt).index_select(0, p_idx).unsqueeze(1)
            )  # [F_cnt, 1, B]
            msk_sum = t_msk.sum(dim=-1, keepdim=True).clamp(min=1.0)
            shape_mean = (shape_db * t_msk).sum(dim=-1, keepdim=True) / msk_sum
            shape_norm = shape_db - shape_mean  # [F_cnt, S, B] zero-mean on active band subset!
            w_act = torch.stack([shape_acts[f] for f in shape_fams], dim=0)  # [F_cnt, S]

            cor_pen = (
                self._corridor_penalty(shape_norm, t_lo, t_hi, self.deadzone_db) * t_msk
            ).sum(dim=-1) / msk_sum.squeeze(-1)
            med_pen = (
                F.huber_loss(shape_norm, t_med.expand_as(shape_norm), delta=2.5, reduction="none")
                * t_msk
            ).sum(dim=-1) / msk_sum.squeeze(-1)
            per_fs = cor_pen + self.shape_med_pull * med_pen
            l_shape = (per_fs * w_act).sum() / w_act.sum().clamp(min=1.0)
            n_act_t = (w_act.sum(dim=-1) > 0.5).to(dt).sum().detach()
        else:
            l_shape = zero
            n_act_t = zero

        total = self.w_level * l_level + self.w_cross * l_cross + self.w_shape * l_shape
        return total, {
            "ref_level_loss": l_level.detach(),
            "ref_cross_loss": l_cross.detach(),
            "ref_shape_loss": l_shape.detach(),
            "n_active_fams": n_act_t,
        }
