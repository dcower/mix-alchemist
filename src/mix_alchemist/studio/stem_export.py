"""Exact-partition 5-bus stem & loudness-matched clip exporter for Mix Alchemist Studio."""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from collections.abc import Mapping
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as sig
import soundfile as sf
import torch

from mix_alchemist.engine.dsp_utils import (
    compute_fast_true_peak_dbtp,
    ensure_stereo_f32,
    measure_lufs,
)

_LOG = logging.getLogger(__name__)
STUDIO_SR = 48000
STUDIO_MANIFEST_VERSION = "alchemist_studio_manifest_v1"
BUS_NAMES: tuple[str, ...] = ("drums", "bass", "guitars", "vocals_leads", "other_fx")
BUS_LABELS: dict[str, str] = {
    "drums": "Drums",
    "bass": "Bass",
    "guitars": "Guitars",
    "vocals_leads": "Vocals / Leads",
    "other_fx": "Other / FX",
}
_ROLE_TO_BUS: dict[str, str] = {
    **dict.fromkeys(
        ("kick", "snare", "drums", "cymbals", "overheads", "room", "tom", "toms", "perc"), "drums"
    ),
    **dict.fromkeys(("bass", "sub", "808"), "bass"),
    **dict.fromkeys(("guitar", "rhythm_gtr", "lead_guitar"), "guitars"),
    **dict.fromkeys(("vocal", "vocals", "lead_vocal", "bg_vocals", "lead"), "vocals_leads"),
}
_STEM_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("drums", ("kick", "snare", "drum", "cymbal", "overhead", "tom", "perc", "hihat", "hat")),
    ("bass", ("bass", "sub", "808")),
    ("guitars", ("guitar", "gtr", "rhythm_gtr", "riff")),
    ("vocals_leads", ("vocal", "vox", "lead", "sing", "voice")),
)
_AUDIO_EXTS = frozenset({".wav", ".flac", ".aiff", ".aif"})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def role_to_studio_bus(role: str) -> str:
    """Map a normalized StemSpec role string disjointly into one of the 5 Studio buses."""
    return _ROLE_TO_BUS.get(str(role).strip().lower(), "other_fx")


def _infer_bus_from_filename(name: str) -> str:
    low = Path(name).stem.lower()
    return next((b for b, pats in _STEM_PATTERNS if any(t in low for t in pats)), "other_fx")


def _resample_to_studio_sr(audio: np.ndarray, src_sr: int, dst_sr: int = STUDIO_SR) -> np.ndarray:
    x = ensure_stereo_f32(audio)
    if src_sr == dst_sr or len(x) == 0:
        return x
    frac = Fraction(int(dst_sr), int(src_sr)).limit_denominator(1000)
    return ensure_stereo_f32(
        sig.resample_poly(x.astype(np.float64), frac.numerator, frac.denominator, axis=0)
    )


def _write_pcm16_wav(path: Path, audio: np.ndarray, sr: int = STUDIO_SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.clip(ensure_stereo_f32(audio), -1.0, 1.0)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".wav", delete=False) as tf:
        tmp = Path(tf.name)
    try:
        sf.write(str(tmp), x, int(sr), subtype="PCM_16")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _compute_waveform_peaks(audio: np.ndarray, bins: int = 160) -> list[float]:
    x = ensure_stereo_f32(audio)
    if len(x) == 0 or bins <= 0:
        return [0.0] * max(1, bins)
    mono = np.max(np.abs(x), axis=1)
    edges = np.linspace(0, len(mono), bins + 1, dtype=np.int64)
    peaks = [
        float(np.max(mono[edges[i] : edges[i + 1]])) if edges[i + 1] > edges[i] else 0.0
        for i in range(bins)
    ]
    mx = max(peaks, default=0.0)
    return [round(p / mx, 4) for p in peaks] if mx > 1e-6 else [0.0 for _ in peaks]


def _measure_clip_stats(audio: np.ndarray, sr: int, target_lufs: float) -> dict[str, float]:
    x = ensure_stereo_f32(audio)
    lufs = float(measure_lufs(x, sr=sr))
    tp_dbtp = float(compute_fast_true_peak_dbtp(x))
    raw_trim = float(target_lufs) - lufs if math.isfinite(lufs) and lufs > -65.0 else 0.0
    max_safe = (-0.3 - tp_dbtp) if math.isfinite(tp_dbtp) and tp_dbtp > -120.0 else 0.0
    rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-18)))
    plr_db = round(max(0.0, tp_dbtp - lufs), 3) if lufs > -65.0 and tp_dbtp > -120.0 else 0.0
    return {
        "integrated_lufs": round(lufs, 3),
        "peak_dbtp": round(tp_dbtp, 3),
        "lufs_trim_db": round(max(-18.0, min(18.0, min(raw_trim, max_safe))), 3),
        "rms_db": round(rms_db, 3),
        "plr_db": plr_db,
    }


def _compute_energy_shares(bus_audio: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Compute relative RMS energy share `w_k = E_k / sum(E_j)` summing strictly to 1.0."""
    energies = {
        b: float(np.mean(ensure_stereo_f32(bus_audio[b]).astype(np.float64) ** 2))
        if b in bus_audio
        else 0.0
        for b in BUS_NAMES
    }
    total = sum(energies.values())
    if total <= 1e-18:
        return {b: round(1.0 / len(BUS_NAMES), 8) for b in BUS_NAMES}
    rounded = {b: round(energies[b] / total, 8) for b in BUS_NAMES}
    anchor = max(BUS_NAMES, key=lambda b: rounded[b])
    rounded[anchor] = round(rounded[anchor] + round(1.0 - sum(rounded.values()), 8), 8)
    return rounded


def _find_graph_roots(g: Any) -> list[int]:
    return [
        i
        for i, sp in enumerate(g.specs)
        if not (
            sp.parent_idx is not None
            and sp.parent_idx in g.idx_by_tid
            and g.idx_by_tid[sp.parent_idx] != i
        )
    ]


@torch.no_grad()
def partition_graph_buses(
    g: Any,
    stems_4d: torch.Tensor,
    *,
    pre_gain: float = 1.0,
    loud_mask: torch.Tensor | None = None,
    residual_mix: torch.Tensor | None = None,
    apply_unmask: bool = True,
    target_rms_ref: float | None = None,
    peak_ceiling_lin: float = 0.966,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, Any]]:
    """Disjointly partition `DiffMixGraph` roots into 5 Studio buses with `< -90 dBFS` null residual."""
    dev = next(g.parameters()).device
    x = stems_4d.to(dev)
    res_t = residual_mix.to(dev, dtype=x.dtype) if residual_mix is not None else None
    lm = loud_mask.to(dev) if loud_mask is not None else None
    y_mix, aux = g.forward(
        x,
        pre_gain=pre_gain,
        skip_master=False,
        loud_mask=lm,
        residual_mix=res_t,
        apply_unmask=apply_unmask,
    )
    pm, nodes, rw = aux["premaster"], aux["nodes"], aux.get("room_wet")
    buses = {b: torch.zeros_like(pm, dtype=torch.float64) for b in BUS_NAMES}
    assignments: dict[str, list[str]] = {b: [] for b in BUS_NAMES}
    for i in _find_graph_roots(g):
        if i in nodes:
            bk = role_to_studio_bus(g.specs[i].role)
            buses[bk] = buses[bk] + nodes[i].to(torch.float64)
            assignments[bk].append(str(g.specs[i].name))
    if rw is not None:
        buses["other_fx"] = buses["other_fx"] + rw.to(torch.float64)
    if res_t is not None:
        buses["other_fx"] = buses["other_fx"] + res_t.to(torch.float64)

    pm64 = pm.to(torch.float64)
    pm_rms = float(torch.sqrt((pm64 * pm64).mean() + 1e-18).item())
    desired_rms = (
        float(target_rms_ref)
        if target_rms_ref is not None
        else float(torch.sqrt((y_mix.to(torch.float64) ** 2).mean() + 1e-18).item())
    )
    k_norm = (desired_rms / pm_rms) if pm_rms > 1e-12 else 1.0
    k_norm = k_norm if (math.isfinite(k_norm) and k_norm > 0.0) else 1.0
    sum_pk = float(sum(buses.values(), torch.zeros_like(pm64)).abs().max().item()) * k_norm
    if sum_pk > peak_ceiling_lin and sum_pk > 1e-12:
        k_norm *= peak_ceiling_lin / sum_pk

    scaled_f64 = {b: buses[b] * k_norm for b in BUS_NAMES}
    diff = sum(scaled_f64.values(), torch.zeros_like(pm64)) - (pm64 * k_norm)
    max_abs = float(diff.abs().max().item())
    null_db = 20.0 * math.log10(max(float(torch.sqrt((diff * diff).mean() + 1e-24).item()), 1e-12))
    if max_abs >= 1e-4 or null_db >= -90.0:
        raise RuntimeError(
            f"5-bus partition null residual failed: max_abs={max_abs:.3e}, rms={null_db:.2f} dBFS"
        )
    audit = {
        "k_norm": round(k_norm, 6),
        "null_max_abs": float(f"{max_abs:.3e}"),
        "null_rms_dbfs": round(null_db, 2),
        "assignments": assignments,
    }
    return {b: scaled_f64[b].to(pm.dtype).cpu() for b in BUS_NAMES}, y_mix.detach().cpu(), audit


def _select_contrasting_windows(
    audio: np.ndarray, sr: int, *, clip_dur_s: float = 16.0, max_sections: int = 3
) -> list[tuple[str, str, int, int]]:
    x = ensure_stereo_f32(audio)
    n = len(x)
    win_n = min(n, max(int(sr), int(round(clip_dur_s * sr))))
    if n <= int(win_n * 1.35) or max_sections <= 1:
        return [("sec_1", "S1 Full Clip", 0, win_n)]
    hop = max(1, (n - win_n) // 24)
    energies = sorted(
        (
            (s, float(np.mean(x[s : s + win_n].astype(np.float64) ** 2)))
            for s in range(0, max(1, n - win_n + 1), hop)
        ),
        key=lambda p: p[1],
    )
    min_gap = max(1, win_n // 2)
    targets = (
        [(0, "Low Energy"), (len(energies) // 2, "Mid Energy"), (len(energies) - 1, "Peak Energy")]
        if max_sections >= 3
        else [(0, "Low Energy"), (len(energies) - 1, "Peak Energy")]
    )
    picks: list[tuple[int, float, str]] = []
    for idx, tag in targets:
        cand = next(
            (
                c
                for c in (energies[idx], *energies)
                if all(abs(c[0] - p[0]) >= min_gap for p in picks)
            ),
            None,
        )
        if cand is not None:
            picks.append((cand[0], cand[1], tag))
    picks.sort(key=lambda p: p[0])
    return [
        (f"sec_{i}", f"S{i} {tag}", s, min(n, s + win_n))
        for i, (s, _e, tag) in enumerate(picks[:max_sections], 1)
    ]


def _read_json_safe(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as exc:
        _LOG.debug("Skipping unreadable JSON %s: %s", path, exc)
        return {}


def _collect_direction_meta(run_dir: Path) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    for name, info in (
        _read_json_safe(run_dir / "explore_summary.json").get("directions") or {}
    ).items():
        if isinstance(info, dict):
            meta[str(name)] = {
                "label": str(info.get("label") or name.replace("_", " ").title()),
                "description": str(info.get("description") or ""),
                "mix_metrics": dict(info.get("mix_metrics") or {}),
                "bus_rel_db": dict((info.get("bus_metrics") or {}).get("bus_rel_db") or {}),
            }
    return meta


def _write_mix_clip(
    pack_dir: Path, sec_id: str, name: str, label: str, audio_48: np.ndarray, target_lufs: float
) -> dict[str, Any]:
    rel = f"mixes/{sec_id}/{name}.wav"
    _write_pcm16_wav(pack_dir / rel, audio_48, STUDIO_SR)
    return {
        "path": rel,
        "label": label,
        **_measure_clip_stats(audio_48, STUDIO_SR, target_lufs),
        "peaks": _compute_waveform_peaks(audio_48),
    }


def _build_and_write_manifest(
    rdir: Path,
    pack_dir: Path,
    *,
    dir_names: list[str],
    base_dir: str,
    target_lufs: float,
    has_raw: bool,
    dmeta: Mapping[str, Mapping[str, Any]],
    sections_out: list[dict[str, Any]],
    null_audits: Mapping[str, Any],
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "schema": STUDIO_MANIFEST_VERSION,
        "generated_at": _utc_now_iso(),
        "run_name": rdir.name,
        "sample_rate": STUDIO_SR,
        "bit_depth": 16,
        "target_lufs": round(float(target_lufs), 3),
        "base_direction": base_dir,
        "bus_names": list(BUS_NAMES),
        "bus_labels": dict(BUS_LABELS),
        "has_raw": bool(has_raw),
        "directions": [
            {
                "name": d,
                "label": str(dmeta.get(d, {}).get("label") or d.replace("_", " ").title()),
                "description": str(dmeta.get(d, {}).get("description") or ""),
                "mix_metrics": dict(dmeta.get(d, {}).get("mix_metrics") or {}),
                "bus_rel_db": dict(dmeta.get(d, {}).get("bus_rel_db") or {}),
            }
            for d in dir_names
        ],
        "sections": sections_out,
        "null_audits": dict(null_audits),
    }
    pack_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=pack_dir, suffix=".json", delete=False
    ) as tf:
        json.dump(manifest, tf, indent=2)
        tmp = Path(tf.name)
    os.replace(tmp, pack_dir / "manifest.json")
    return manifest


def export_studio_pack(
    run_dir: str | Path,
    *,
    graphs: Mapping[str, Any] | None = None,
    stems_by_section: Mapping[str, torch.Tensor] | None = None,
    section_labels: Mapping[str, str] | None = None,
    raw_mixes: Mapping[str, torch.Tensor | np.ndarray] | None = None,
    base_direction: str | None = None,
    target_lufs: float = -11.5,
    sr: int | None = None,
    direction_meta: Mapping[str, Mapping[str, Any]] | None = None,
    residual_by_section: Mapping[str, torch.Tensor] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Export 48 kHz 16-bit PCM Studio Pack (Tab 1 direction clips + Tab 2 5-bus stems)."""
    rdir = Path(run_dir).expanduser().resolve()
    pack_dir = rdir / "studio_pack"
    if (pack_dir / "manifest.json").is_file() and not force:
        return json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    if not graphs or not stems_by_section:
        raise ValueError("export_studio_pack requires non-empty `graphs` and `stems_by_section`")

    dir_names = list(graphs.keys())
    base_dir = (
        base_direction
        if base_direction in graphs
        else ("ref_balanced" if "ref_balanced" in graphs else dir_names[0])
    )
    src_sr = int(sr or getattr(graphs[base_dir], "sr", STUDIO_SR))
    dmeta = {
        **_collect_direction_meta(rdir),
        **{
            str(k): {**_collect_direction_meta(rdir).get(str(k), {}), **dict(v)}
            for k, v in (direction_meta or {}).items()
        },
    }
    sections_out: list[dict[str, Any]] = []
    null_audits: dict[str, dict[str, Any]] = {}

    for sec_id in list(stems_by_section.keys())[:3]:
        stems_t = stems_by_section[sec_id]
        stems_t = stems_t.unsqueeze(1) if stems_t.ndim == 3 else stems_t
        res_t = residual_by_section.get(sec_id) if residual_by_section else None
        mixes_meta: dict[str, Any] = {}
        if raw_mixes and sec_id in raw_mixes:
            rv = raw_mixes[sec_id]
            rn = rv.detach().cpu().numpy() if torch.is_tensor(rv) else np.asarray(rv)
            rn = rn[0] if rn.ndim == 3 else rn
            rn = rn.T if (rn.shape[0] == 2 and rn.shape[1] != 2) else rn
            mixes_meta["raw"] = _write_mix_clip(
                pack_dir, sec_id, "raw", "Raw", _resample_to_studio_sr(rn, src_sr), target_lufs
            )

        ref_mix_48: np.ndarray | None = None
        for dname, g in graphs.items():
            with torch.no_grad():
                dev = next(g.parameters()).device
                y_mix, _ = g.forward(
                    stems_t.to(dev),
                    pre_gain=1.0,
                    skip_master=False,
                    residual_mix=(res_t.to(dev) if res_t is not None else None),
                )
            y_48 = _resample_to_studio_sr(
                y_mix[0, 0].detach().cpu().numpy().T, int(getattr(g, "sr", src_sr))
            )
            lbl = str(dmeta.get(dname, {}).get("label") or dname.replace("_", " ").title())
            mixes_meta[dname] = _write_mix_clip(pack_dir, sec_id, dname, lbl, y_48, target_lufs)
            if dname == base_dir:
                ref_mix_48 = y_48

        scaled_buses, _, audit = partition_graph_buses(
            graphs[base_dir], stems_t, residual_mix=res_t
        )
        null_audits[sec_id] = audit
        bsr = int(getattr(graphs[base_dir], "sr", src_sr))
        bus_48 = {b: _resample_to_studio_sr(scaled_buses[b][0].numpy().T, bsr) for b in BUS_NAMES}
        stem_paths = {b: f"stems/{sec_id}/{b}.wav" for b in BUS_NAMES}
        for b in BUS_NAMES:
            _write_pcm16_wav(pack_dir / stem_paths[b], bus_48[b], STUDIO_SR)
        ref_mix_48 = (
            ref_mix_48
            if ref_mix_48 is not None
            else np.sum(np.stack([bus_48[b] for b in BUS_NAMES]), axis=0)
        )
        ref_rel = f"stems/{sec_id}/reference_mix.wav"
        _write_pcm16_wav(pack_dir / ref_rel, ref_mix_48, STUDIO_SR)
        sections_out.append(
            {
                "id": sec_id,
                "label": str(
                    (section_labels or {}).get(sec_id) or sec_id.replace("_", " ").upper()
                ),
                "duration_s": round(len(ref_mix_48) / float(STUDIO_SR), 3),
                "mixes": mixes_meta,
                "stems": {
                    "available": True,
                    "base_direction": base_dir,
                    "paths": stem_paths,
                    "reference_mix": ref_rel,
                    "energy_shares": _compute_energy_shares(bus_48),
                    "null_residual_dbfs": audit["null_rms_dbfs"],
                },
            }
        )
    return _build_and_write_manifest(
        rdir,
        pack_dir,
        dir_names=dir_names,
        base_dir=base_dir,
        target_lufs=target_lufs,
        has_raw=bool(raw_mixes),
        dmeta=dmeta,
        sections_out=sections_out,
        null_audits=null_audits,
    )


def _discover_wavs_in_run_dir(run_dir: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    mix_wavs: dict[str, Path] = {}
    stem_wavs: dict[str, Path] = {}
    for p in sorted(run_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in _AUDIO_EXTS:
            low = p.stem.lower()
            if any(t in low for t in ("raw", "orig", "before")):
                mix_wavs.setdefault("raw", p)
            elif any(t in low for t in ("master", "final", "render", "mix", "out")):
                mix_wavs.setdefault("current", p)
    for sub in ("stems", "stem_renders"):
        if (run_dir / sub).is_dir():
            for p in sorted((run_dir / sub).iterdir()):
                if p.is_file() and p.suffix.lower() in _AUDIO_EXTS:
                    stem_wavs[p.stem] = p
    if not mix_wavs:
        found = next(
            (
                p
                for p in sorted(run_dir.rglob("*"))
                if "studio_pack" not in p.parts and p.is_file() and p.suffix.lower() in _AUDIO_EXTS
            ),
            None,
        )
        if found is not None:
            mix_wavs["current"] = found
    return mix_wavs, stem_wavs


def export_studio_pack_from_wavs(
    run_dir: str | Path,
    *,
    mix_wavs: Mapping[str, str | Path] | None = None,
    stem_wavs: Mapping[str, str | Path] | None = None,
    clip_dur_s: float = 16.0,
    target_lufs: float = -11.5,
    max_sections: int = 3,
    force: bool = False,
) -> dict[str, Any]:
    """Fallback exporter turning rendered mix/stem WAVs into a 48 kHz Studio Pack."""
    rdir = Path(run_dir).expanduser().resolve()
    pack_dir = rdir / "studio_pack"
    if (pack_dir / "manifest.json").is_file() and not force:
        return json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    auto_mix, auto_stem = _discover_wavs_in_run_dir(rdir)
    mix_map = {str(k): Path(v) for k, v in (mix_wavs or auto_mix).items()}
    stem_map = {str(k): Path(v) for k, v in (stem_wavs or auto_stem).items()}
    if not mix_map and not stem_map:
        raise FileNotFoundError(f"No mix or stem audio files found in {rdir}")

    loaded_mixes = {
        k: (ensure_stereo_f32(d), int(s))
        for k, p in mix_map.items()
        for d, s in [sf.read(str(p), always_2d=True, dtype="float32")]
    }
    loaded_stems = {
        k: (ensure_stereo_f32(d), int(s))
        for k, p in stem_map.items()
        for d, s in [sf.read(str(p), always_2d=True, dtype="float32")]
    }
    anchor_audio, anchor_sr = (
        loaded_mixes.get("current")
        or next(iter(loaded_mixes.values()), None)
        or next(iter(loaded_stems.values()))
    )
    windows = _select_contrasting_windows(
        anchor_audio, anchor_sr, clip_dur_s=clip_dur_s, max_sections=max_sections
    )
    dir_names = [k for k in loaded_mixes if k != "raw"] or ["current"]
    base_dir = "ref_balanced" if "ref_balanced" in dir_names else dir_names[0]
    dmeta = _collect_direction_meta(rdir)
    sections_out: list[dict[str, Any]] = []

    for sec_id, sec_label, s_idx, e_idx in windows:
        mixes_meta: dict[str, Any] = {}
        ref_mix_48: np.ndarray | None = None
        for mname, (arr, msr) in loaded_mixes.items():
            ss, ee = (
                int(round(s_idx * msr / anchor_sr)),
                min(len(arr), int(round(e_idx * msr / anchor_sr))),
            )
            clip_48 = _resample_to_studio_sr(arr[ss:ee], msr)
            lbl = (
                "Raw"
                if mname == "raw"
                else str(dmeta.get(mname, {}).get("label") or mname.replace("_", " ").title())
            )
            mixes_meta[mname] = _write_mix_clip(pack_dir, sec_id, mname, lbl, clip_48, target_lufs)
            if mname == base_dir:
                ref_mix_48 = clip_48

        stem_paths: dict[str, str] = {}
        if loaded_stems:
            tlen = (
                len(ref_mix_48)
                if ref_mix_48 is not None
                else max(1, int(round((e_idx - s_idx) * STUDIO_SR / anchor_sr)))
            )
            bus_48 = {b: np.zeros((tlen, 2), dtype=np.float32) for b in BUS_NAMES}
            for sname, (sarr, ssr) in loaded_stems.items():
                ss, ee = (
                    int(round(s_idx * ssr / anchor_sr)),
                    min(len(sarr), int(round(e_idx * ssr / anchor_sr))),
                )
                s48, bk = _resample_to_studio_sr(sarr[ss:ee], ssr), _infer_bus_from_filename(sname)
                ln = min(len(bus_48[bk]), len(s48))
                bus_48[bk][:ln] += s48[:ln]
            if ref_mix_48 is None:
                ref_mix_48 = np.sum(np.stack([bus_48[b] for b in BUS_NAMES]), axis=0)
                mixes_meta[base_dir] = _write_mix_clip(
                    pack_dir, sec_id, base_dir, "Current", ref_mix_48, target_lufs
                )
            for b in BUS_NAMES:
                stem_paths[b] = f"stems/{sec_id}/{b}.wav"
                _write_pcm16_wav(pack_dir / stem_paths[b], bus_48[b], STUDIO_SR)
            w_k = _compute_energy_shares(bus_48)
        else:
            w_k = {b: round(1.0 / len(BUS_NAMES), 8) for b in BUS_NAMES}

        ref_rel = f"stems/{sec_id}/reference_mix.wav"
        if ref_mix_48 is not None:
            _write_pcm16_wav(pack_dir / ref_rel, ref_mix_48, STUDIO_SR)
        sections_out.append(
            {
                "id": sec_id,
                "label": sec_label,
                "duration_s": round(len(ref_mix_48) / float(STUDIO_SR), 3)
                if ref_mix_48 is not None
                else 0.0,
                "mixes": mixes_meta,
                "stems": {
                    "available": bool(loaded_stems),
                    "base_direction": base_dir,
                    "paths": stem_paths,
                    "reference_mix": ref_rel,
                    "energy_shares": w_k,
                    "null_residual_dbfs": None,
                },
            }
        )
    return _build_and_write_manifest(
        rdir,
        pack_dir,
        dir_names=dir_names,
        base_dir=base_dir,
        target_lufs=target_lufs,
        has_raw="raw" in loaded_mixes,
        dmeta=dmeta,
        sections_out=sections_out,
        null_audits={},
    )


def ensure_studio_pack(run_dir: str | Path, *, refresh: bool = False) -> dict[str, Any]:
    """Return existing `studio_pack/manifest.json` or lazily build one from WAV/run artifacts."""
    rdir = Path(run_dir).expanduser().resolve()
    mpath = rdir / "studio_pack" / "manifest.json"
    return (
        json.loads(mpath.read_text(encoding="utf-8"))
        if (mpath.is_file() and not refresh)
        else export_studio_pack_from_wavs(rdir, force=refresh)
    )
