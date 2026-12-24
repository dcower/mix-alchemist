#!/usr/bin/env python3
"""Reference-Agnostic Target Profiler (`mix_alchemist.engine.reference_profiler`)."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.signal as sig

from mix_alchemist.audit.rating_v2 import _flat_top_clip_pct
from mix_alchemist.audit.scorer import SPECTRAL_BANDS, _compute_bs1770, load_audio
from mix_alchemist.engine.dsp_utils import (
    BANDS_9,
    MS_BANDS_5,
    SR_DEFAULT,
    STRATA_NAMES,
    compute_calibrated_bark_sharpness,
    ensure_stereo_f32,
    extract_window_dsp,
    measure_lufs,
    query_neural_daemon,
    rbj_high_shelf_sos,
    rbj_low_shelf_sos,
    rbj_peaking_sos,
    smooth_third_octave_erb,
)
from mix_alchemist.engine.ref_stem_dna import (
    REF_STEMS_CACHE_DIR,
    aggregate_multi_ref_corridors,
    extract_ceiling_knee_stats,
    extract_macro_arc_fields,
    extract_micro_dynamics_np,
    fetch_or_cache_ref_stem_dna,
    infer_adaptive_kp3_max_db,
    infer_master_rails,
)

_LOG = logging.getLogger(__name__)

PROFILE_VERSION = "4.0.0"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "mix_alchemist" / "reference_profiles_v4"
REF_INST_BED_CACHE_DIR = Path.home() / ".cache" / "mix_alchemist" / "ref_inst_bed"
INST_BED_SCHEMA_VER = "inst_bed_v1"
INST_BED_BLEND_WEIGHT = 0.65
VOCAL_PRESENCE_LO_HZ = 1000.0
VOCAL_PRESENCE_HI_HZ = 4000.0
_INST_BED_STEM_KEYS: tuple[str, ...] = ("drums", "bass", "guitar", "piano", "other")


def compute_erb32_and_9band_spectrum(
    audio: np.ndarray, sr: int = SR_DEFAULT, nperseg: int = 8192
) -> dict[str, Any]:
    d = extract_window_dsp(audio, sr=sr)
    return {
        k: d[k]
        for k in (
            "erb32_db",
            "erb32_smooth_db",
            "erb32_centers_hz",
            "bands9_db",
            "tilt_db_per_oct",
            "tilt_3zone",
        )
    }


def compute_dsp_fingerprint_vec(audio: np.ndarray, sr: int = SR_DEFAULT) -> np.ndarray:
    return extract_window_dsp(audio, sr=sr)["dsp_fp_vec"]


def profile_window_dsp(audio: np.ndarray, sr: int = SR_DEFAULT) -> dict[str, Any]:
    return extract_window_dsp(audio, sr=sr)


def stratify_audio_windows(
    audio: np.ndarray, sr: int = SR_DEFAULT, win_s: float = 10.0, hop_s: float = 2.5
) -> dict[str, Any]:
    """Slide a window and stratify active windows into quiet/mid/peak."""
    x = ensure_stereo_f32(audio)
    n = len(x)
    win_n, hop_n, fh = (
        min(n, max(int(round(win_s * sr)), sr)),
        max(1, int(round(hop_s * sr))),
        max(1, int(0.05 * sr)),
    )
    windows: list[dict[str, Any]] = []
    for idx, st in enumerate(list(range(0, max(1, n - win_n + 1), hop_n)) or [0]):
        seg = x[st : st + win_n]
        lu = measure_lufs(seg, sr=sr)
        m = 0.5 * (seg[:, 0].astype(np.float64) + seg[:, 1].astype(np.float64))
        nf = len(m) // fh
        flux = (
            float(
                np.mean(
                    np.abs(
                        np.diff(
                            20.0
                            * np.log10(
                                np.sqrt(np.mean(m[: nf * fh].reshape(nf, fh) ** 2, axis=1) + 1e-15)
                                + 1e-7
                            )
                        )
                    )
                )
            )
            if nf >= 4
            else 0.0
        )
        windows.append(
            {
                "idx": idx,
                "start_s": round(st / sr, 3),
                "dur_s": round(len(seg) / sr, 3),
                "start_samp": int(st),
                "end_samp": int(st + len(seg)),
                "lufs": lu,
                "flux": round(flux, 4),
            }
        )
    l_max = max((w["lufs"] for w in windows), default=-70.0)
    active = [w for w in windows if w["lufs"] > max(-62.0, l_max - 28.0)] or windows
    act_lufs = np.array([w["lufs"] for w in active], dtype=np.float64)
    span_db = (
        float(np.percentile(act_lufs, 95) - np.percentile(act_lufs, 10))
        if len(act_lufs) >= 3
        else 0.0
    )
    by_stratum: dict[str, list[dict[str, Any]]] = {"quiet": [], "mid": [], "peak": []}
    if len(active) <= 2 or span_db < 4.0:
        by_stratum["peak"], by_stratum["mid"] = list(active), list(active)
    else:
        q20, q25, q70, q75 = (float(np.percentile(act_lufs, p)) for p in (20, 25, 70, 75))
        by_stratum["quiet"], by_stratum["mid"], by_stratum["peak"] = (
            [w for w in active if w["lufs"] <= q20],
            ([w for w in active if q25 <= w["lufs"] <= q70] or list(active)),
            (
                [w for w in active if w["lufs"] >= q75]
                or [sorted(active, key=lambda w: w["lufs"])[-1]]
            ),
        )
    return {
        "windows": windows,
        "active_windows": active,
        "by_stratum": by_stratum,
        "lufs_max": round(l_max, 3),
        "lufs_p95": round(float(np.percentile(act_lufs, 95)), 3) if len(act_lufs) else -70.0,
        "lufs_p50": round(float(np.percentile(act_lufs, 50)), 3) if len(act_lufs) else -70.0,
        "lufs_p10": round(float(np.percentile(act_lufs, 10)), 3) if len(act_lufs) else -70.0,
        "dynamic_span_db": round(span_db, 3),
    }


def select_stratified_sections(
    audio: np.ndarray,
    sr: int = SR_DEFAULT,
    stem_audios: dict[str, np.ndarray] | None = None,
    guard_gap_s: float = 5.0,
) -> dict[str, list[dict[str, Any]]]:
    """Duration-scaled non-overlapping S_opt / S_holdout section selector."""
    x = ensure_stereo_f32(audio)
    dur_s = len(x) / sr
    if dur_s <= 20.0:
        return {
            "opt": [
                {
                    "id": "sec_00",
                    "start_s": 0.0,
                    "dur_s": round(dur_s, 3),
                    "stratum": "peak",
                    "split": "opt",
                }
            ],
            "holdout": [],
        }
    n_total = int(np.clip(round(dur_s / 35.0), 4, 13))
    win_s = float(np.clip(dur_s / (n_total * 1.8), 10.0, 12.0))
    if n_total * (win_s + guard_gap_s) > dur_s:
        n_total = max(2, int(dur_s // (win_s + guard_gap_s)))
    strat = stratify_audio_windows(x, sr=sr, win_s=win_s, hop_s=max(2.5, win_s / 4.0))
    for w in strat["active_windows"]:
        nov = float(w["flux"])
        if stem_audios:
            s0, s1, n_act, fg = w["start_samp"], w["end_samp"], 0, 0.0
            for sname, sarr in stem_audios.items():
                seg = sarr[s0 : min(len(sarr), s1)]
                if len(seg) == 0:
                    continue
                rms_db = 10.0 * math.log10(float(np.mean(seg.astype(np.float64) ** 2)) + 1e-18)
                if rms_db > -45.0:
                    n_act += 1
                    if any(tok in sname.lower() for tok in ("vocal", "lead", "solo")):
                        fg += max(0.0, (rms_db + 45.0) / 20.0)
            w["n_active_stems"], nov = n_act, nov + fg
        w["novelty"] = round(nov, 4)
    selected: list[dict[str, Any]] = []
    pools = {
        k: sorted(
            strat["by_stratum"].get(k, []), key=lambda w: (-w.get("novelty", 0.0), w["start_s"])
        )
        for k in ("peak", "mid", "quiet")
    }
    ci = stalls = 0
    while len(selected) < n_total and stalls < 6:
        st_name = ("peak", "mid", "quiet")[ci % 3]
        ci += 1
        picked = False
        for w in pools[st_name]:
            if all(
                w["start_s"] + w["dur_s"] + guard_gap_s <= s["start_s"]
                or w["start_s"] >= s["start_s"] + s["dur_s"] + guard_gap_s
                for s in selected
            ):
                selected.append(
                    {
                        "id": f"{st_name}_{int(round(w['start_s'])):04d}",
                        "start_s": w["start_s"],
                        "dur_s": w["dur_s"],
                        "stratum": st_name,
                        "lufs": w["lufs"],
                        "n_active_stems": w.get("n_active_stems", 6),
                    }
                )
                picked = True
                break
        stalls = 0 if picked else (stalls + 1)
    selected.sort(key=lambda s: s["start_s"])
    n_hold = min(3, max(1, len(selected) // 4)) if len(selected) >= 4 else 0
    hold_idxs = {int(round((k + 0.5) * len(selected) / max(1, n_hold))) for k in range(n_hold)}
    return {
        "opt": [{**s, "split": "opt"} for i, s in enumerate(selected) if i not in hold_idxs],
        "holdout": [{**s, "split": "holdout"} for i, s in enumerate(selected) if i in hold_idxs],
    }


def estimate_vocal_stripped_residual(
    audio: np.ndarray, sr: int = SR_DEFAULT, vocals_stem: np.ndarray | None = None
) -> tuple[np.ndarray, dict[str, Any]]:
    """Construct vocal-stripped reference residual `r_inst = r - r_vocals` (or Mid formant dip fallback)."""
    x = ensure_stereo_f32(audio)
    if vocals_stem is not None:
        v = ensure_stereo_f32(vocals_stem)
        n = min(len(x), len(v))
        x_n, v_n = x[:n], v[:n]
        r_inst = (x_n - v_n).astype(np.float32)
        e_orig, e_voc, e_inst = (
            float(np.mean(x_n.astype(np.float64) ** 2)) + 1e-18,
            float(np.mean(v_n.astype(np.float64) ** 2)) + 1e-18,
            float(np.mean(r_inst.astype(np.float64) ** 2)) + 1e-18,
        )
        ok = (0.05 * e_orig <= e_inst <= 1.25 * e_orig) and (_flat_top_clip_pct(r_inst) < 0.05)
        if not ok:
            r_inst = (0.5 * r_inst + 0.5 * x_n).astype(np.float32)
        return r_inst, {
            "method": "demucs_subtract",
            "vocal_energy_share": round(e_voc / e_orig, 4),
            "residual_energy_ratio": round(e_inst / e_orig, 4),
            "artifact_ok": bool(ok),
        }
    x64 = x.astype(np.float64)
    mid, side = 0.5 * (x64[:, 0] + x64[:, 1]), 0.5 * (x64[:, 0] - x64[:, 1])
    mid_f = sig.sosfilt(
        rbj_peaking_sos(3000.0, -4.5, 1.1, sr),
        sig.sosfilt(rbj_peaking_sos(1200.0, -3.5, 0.9, sr), mid),
    )
    r_inst = np.stack([mid_f + side, mid_f - side], axis=1).astype(np.float32)
    return r_inst, {
        "method": "mid_formant_suppress_fallback",
        "vocal_energy_share": None,
        "residual_energy_ratio": round(
            float(np.mean(r_inst**2)) / (float(np.mean(x**2)) + 1e-18), 4
        ),
        "artifact_ok": True,
    }


def compute_band_overlap_weights(
    band_edges: Sequence[tuple[str, float, float]],
    *,
    lo_hz: float = VOCAL_PRESENCE_LO_HZ,
    hi_hz: float = VOCAL_PRESENCE_HI_HZ,
    blend_weight: float = INST_BED_BLEND_WEIGHT,
) -> np.ndarray:
    """Log-frequency overlap weights in `[0, blend_weight]` for bands overlapping `[lo_hz, hi_hz]`."""
    bw = float(np.clip(blend_weight, 0.0, 1.0))
    out = np.zeros(len(band_edges), dtype=np.float32)
    for i, (_name, b_lo, b_hi) in enumerate(band_edges):
        b0, b1 = max(1.0, float(b_lo)), max(1.0, float(b_hi))
        ov0, ov1 = max(b0, float(lo_hz)), min(b1, float(hi_hz))
        if ov1 > ov0 and b1 > b0:
            frac = math.log(ov1 / ov0) / math.log(b1 / b0)
            out[i] = float(bw * max(0.0, min(1.0, frac)))
    return out


def compute_erb32_blend_weights(
    centers_hz: Sequence[float] | np.ndarray,
    *,
    lo_hz: float = VOCAL_PRESENCE_LO_HZ,
    hi_hz: float = VOCAL_PRESENCE_HI_HZ,
    blend_weight: float = INST_BED_BLEND_WEIGHT,
) -> np.ndarray:
    """Return per-ERB-band blend weights (`blend_weight` inside `[lo_hz, hi_hz]`, `0.0` outside)."""
    c = np.asarray(centers_hz, dtype=np.float32).reshape(-1)
    bw = float(np.clip(blend_weight, 0.0, 1.0))
    return np.where((c >= float(lo_hz)) & (c <= float(hi_hz)), bw, 0.0).astype(np.float32)


def blend_vocal_adjusted_spectrum(
    full_db: np.ndarray,
    inst_db: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Blend `(1 - w) * full_db + w * inst_db` along the last frequency axis."""
    f_arr = np.asarray(full_db, dtype=np.float32)
    i_arr = np.asarray(inst_db, dtype=np.float32)
    w_arr = np.asarray(weights, dtype=np.float32)
    while w_arr.ndim < f_arr.ndim:
        w_arr = w_arr[None, ...]
    return ((1.0 - w_arr) * f_arr + w_arr * i_arr).astype(np.float32)


def _inst_bed_cache_key(ref_id: str | Path, sr: int) -> str:
    p = Path(ref_id).expanduser()
    if p.exists():
        st = p.stat()
        raw = f"{INST_BED_SCHEMA_VER}|{p.resolve()}|{st.st_size}|{int(st.st_mtime)}|{int(sr)}"
    else:
        raw = f"{INST_BED_SCHEMA_VER}|{ref_id}|{int(sr)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _run_htdemucs6s_inst_bed(
    audio_seg: np.ndarray, sr: int = SR_DEFAULT
) -> dict[str, np.ndarray] | None:
    """Run local `htdemucs_6s` under exclusive neural lock to separate 6 stems (returns None if unavailable)."""
    try:
        import fcntl

        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except ImportError as exc:
        _LOG.debug("htdemucs_6s unavailable for ref_inst_bed (%s); using fast fallback", exc)
        return None

    x = ensure_stereo_f32(audio_seg)
    lock_path = Path("/tmp/alchemist_neural_scorer.lock")
    try:
        with open(lock_path, "w", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                model = get_model("htdemucs_6s")
                model.eval()
                dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
                model.to(dev)
                m_sr = int(getattr(model, "samplerate", 44100))
                if int(sr) != m_sr:
                    g = math.gcd(m_sr, int(sr))
                    x_rs = sig.resample_poly(x, m_sr // g, int(sr) // g, axis=0).astype(np.float32)
                else:
                    x_rs = x
                wav = torch.from_numpy(x_rs.T.copy()).unsqueeze(0).to(dev)
                with torch.no_grad():
                    stems_t = (
                        apply_model(model, wav, split=True, overlap=0.25, progress=False)[0]
                        .cpu()
                        .numpy()
                    )
                names = list(
                    getattr(
                        model, "sources", ("drums", "bass", "other", "vocals", "guitar", "piano")
                    )
                )
                out: dict[str, np.ndarray] = {}
                for i, nm in enumerate(names):
                    st = stems_t[i].T.astype(np.float32)
                    if int(sr) != m_sr:
                        g = math.gcd(int(sr), m_sr)
                        st = sig.resample_poly(st, int(sr) // g, m_sr // g, axis=0).astype(
                            np.float32
                        )
                    out[str(nm)] = st[: len(x)]
                return out
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
    except (OSError, RuntimeError, ValueError) as exc:
        _LOG.warning(
            "htdemucs_6s ref_inst_bed separation failed (%s); falling back to Mid-formant dip", exc
        )
        return None


def extract_inst_bed_spectral_profile(
    audio_seg: np.ndarray,
    sr: int = SR_DEFAULT,
    *,
    provided_stems: Mapping[str, np.ndarray] | None = None,
    vocals_stem: np.ndarray | None = None,
    demucs_fn: Any | None = None,
    use_demucs: bool = False,
) -> tuple[dict[str, Any], np.ndarray]:
    """Compute instrumental-bed (`drums+bass+guitar+other`, excluding `vocals`) ERB-7/B9/ERB-32 profile."""
    x = ensure_stereo_f32(audio_seg)
    n = len(x)
    stems = provided_stems
    source = "provided_stems" if stems is not None else "mid_formant_fallback"

    if stems is None and callable(demucs_fn):
        stems = demucs_fn(x, int(sr))
        source = "htdemucs_6s"
    elif stems is None and vocals_stem is None and use_demucs:
        stems = _run_htdemucs6s_inst_bed(x, sr=int(sr))
        if stems is not None:
            source = "htdemucs_6s"

    if stems is not None:
        parts = [
            ensure_stereo_f32(stems[k])[:n]
            for k in _INST_BED_STEM_KEYS
            if k in stems and stems[k] is not None
        ]
        if parts:
            m_len = min(len(p) for p in parts)
            inst_bed = np.sum(np.stack([p[:m_len] for p in parts], axis=0), axis=0).astype(
                np.float32
            )
        elif "vocals" in stems and stems["vocals"] is not None:
            inst_bed, _ = estimate_vocal_stripped_residual(
                x, sr=int(sr), vocals_stem=stems["vocals"]
            )
            source = f"{source}_subtract"
        else:
            inst_bed, _ = estimate_vocal_stripped_residual(x, sr=int(sr), vocals_stem=None)
            source = "mid_formant_fallback"
    elif vocals_stem is not None:
        inst_bed, _ = estimate_vocal_stripped_residual(x, sr=int(sr), vocals_stem=vocals_stem)
        source = "vocals_subtract"
    else:
        inst_bed, _ = estimate_vocal_stripped_residual(x, sr=int(sr), vocals_stem=None)
        source = "mid_formant_fallback"

    wp_inst = extract_window_dsp(inst_bed, sr=int(sr))
    prof = {
        "schema": INST_BED_SCHEMA_VER,
        "source": source,
        "sr": int(sr),
        "b7_inst_db": _b7_from_seg(inst_bed, int(sr)),
        "b9_inst_db": [round(float(wp_inst["bands9_db"][k]), 4) for k, _, _ in BANDS_9],
        "erb32_inst_db": [round(float(v), 4) for v in np.asarray(wp_inst["erb32_db"]).tolist()],
        "erb32_inst_smooth_db": [
            round(float(v), 4) for v in np.asarray(wp_inst["erb32_smooth_db"]).tolist()
        ],
        "erb32_centers_hz": [
            round(float(v), 3) for v in np.asarray(wp_inst["erb32_centers_hz"]).tolist()
        ],
    }
    return prof, inst_bed


def fetch_or_cache_ref_inst_bed_profile(
    ref_id: str | Path,
    peak_seg: np.ndarray,
    sr: int = SR_DEFAULT,
    *,
    cache_dir: str | Path | None = REF_INST_BED_CACHE_DIR,
    use_demucs: bool = False,
    provided_stems: Mapping[str, np.ndarray] | None = None,
    vocals_stem: np.ndarray | None = None,
    demucs_fn: Any | None = None,
    force_recompute: bool = False,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Load or compute & disk-cache reference instrumental-bed ERB-7 / B9 / ERB-32 spectral profile."""
    cpath = (
        (Path(cache_dir) / f"inst_bed_{_inst_bed_cache_key(ref_id, int(sr))}.json")
        if cache_dir is not None
        else None
    )
    if (
        cpath is not None
        and not force_recompute
        and provided_stems is None
        and demucs_fn is None
        and cpath.exists()
    ):
        try:
            doc = json.loads(cpath.read_text(encoding="utf-8"))
            if (
                doc.get("schema") == INST_BED_SCHEMA_VER
                and doc.get("b7_inst_db")
                and doc.get("erb32_inst_db")
            ):
                if (not use_demucs) or doc.get("source") in ("htdemucs_6s", "provided_stems"):
                    return doc, None
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            _LOG.warning("Failed reading ref_inst_bed cache %s (%s); recomputing", cpath, exc)

    prof, inst_bed = extract_inst_bed_spectral_profile(
        peak_seg,
        sr=int(sr),
        provided_stems=provided_stems,
        vocals_stem=vocals_stem,
        demucs_fn=demucs_fn,
        use_demucs=bool(use_demucs),
    )
    if cpath is not None:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        tmp = cpath.with_name(f".{cpath.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(prof, fh, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, cpath)
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError as exc:
                _LOG.debug("Failed removing temp ref_inst_bed cache file %s: %s", tmp, exc)
    return prof, inst_bed


def blend_vocal_adjusted_ref_targets(
    ref_bundle: Mapping[str, Any],
    *,
    song_has_vocals: bool | None,
    inst_blend: float = INST_BED_BLEND_WEIGHT,
) -> dict[str, Any]:
    """Blend `0.65 inst_bed + 0.35 full_mix` in `1-4 kHz` when `song_has_vocals is False`; leave vocal songs untouched."""
    out = dict(ref_bundle)
    if song_has_vocals is not False:
        out["vocal_adjusted_applied"] = False
        return out
    if bool(out.get("vocal_adjusted_applied", False)):
        return out

    bw = float(np.clip(inst_blend, 0.0, 1.0))
    applied = False

    b7_full_raw = out.get("b7_full_db") if out.get("b7_full_db") is not None else out.get("b7_db")
    b7_inst_raw = out.get("b7_inst_db")
    if b7_full_raw is not None and b7_inst_raw is not None:
        b7_full = np.asarray(b7_full_raw, dtype=np.float32)
        b7_inst = np.asarray(b7_inst_raw, dtype=np.float32)
        if b7_full.shape == b7_inst.shape and b7_full.shape[-1] == len(SPECTRAL_BANDS):
            w7 = compute_band_overlap_weights(SPECTRAL_BANDS, blend_weight=bw)
            out["b7_full_db"] = b7_full.copy()
            out["b7_db"] = blend_vocal_adjusted_spectrum(b7_full, b7_inst, w7)
            applied = True

    b9_full_raw = out.get("b9_full_db") if out.get("b9_full_db") is not None else out.get("b9_db")
    b9_inst_raw = out.get("b9_inst_db")
    if b9_full_raw is not None and b9_inst_raw is not None:
        b9_full = np.asarray(b9_full_raw, dtype=np.float32)
        b9_inst = np.asarray(b9_inst_raw, dtype=np.float32)
        if b9_full.shape == b9_inst.shape and b9_full.shape[-1] == len(BANDS_9):
            w9 = compute_band_overlap_weights(BANDS_9, blend_weight=bw)
            out["b9_full_db"] = b9_full.copy()
            out["b9_db"] = blend_vocal_adjusted_spectrum(b9_full, b9_inst, w9)
            applied = True

    erb_full_raw = (
        out.get("erb32_full_db") if out.get("erb32_full_db") is not None else out.get("erb32_db")
    )
    erb_inst_raw = out.get("erb32_inst_db")
    erb_centers = out.get("erb32_centers_hz")
    if erb_full_raw is not None and erb_inst_raw is not None and erb_centers is not None:
        ef = np.asarray(erb_full_raw, dtype=np.float32)
        ei = np.asarray(erb_inst_raw, dtype=np.float32)
        if ef.shape == ei.shape and ef.shape[-1] == len(erb_centers):
            w32 = compute_erb32_blend_weights(erb_centers, blend_weight=bw)
            out["erb32_full_db"] = ef.copy()
            out["erb32_db"] = blend_vocal_adjusted_spectrum(ef, ei, w32)
            applied = True

    out["vocal_adjusted_applied"] = applied
    out["vocal_adjusted_blend"] = bw if applied else 0.0
    return out


def _generate_self_calibration_perturbations(
    ref_win: np.ndarray, sr: int = SR_DEFAULT
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    x64 = ensure_stereo_f32(ref_win).astype(np.float64)
    m, s = 0.5 * (x64[:, 0] + x64[:, 1]), 0.5 * (x64[:, 0] - x64[:, 1])
    clean = [
        sig.sosfilt(rbj_low_shelf_sos(120.0, 0.8, 0.707, sr), x64, axis=0).astype(np.float32),
        sig.sosfilt(rbj_high_shelf_sos(6000.0, -0.8, 0.707, sr), x64, axis=0).astype(np.float32),
        np.stack([m + 1.06 * s, m - 1.06 * s], axis=1).astype(np.float32),
    ]
    pk, d4 = max(float(np.max(np.abs(x64))), 1e-5), max(1, int(round(0.004 * sr)))
    bad = [
        (np.clip((x64 / pk) * (10.0 ** (6.0 / 20.0)), -1.0, 1.0) * (pk * 0.75)).astype(np.float32),
        (0.5 * x64 + 0.5 * np.pad(x64[:-d4], ((d4, 0), (0, 0)))).astype(np.float32),
        sig.sosfilt(sig.butter(6, 5500.0, btype="low", fs=sr, output="sos"), x64, axis=0).astype(
            np.float32
        ),
        sig.sosfilt(rbj_peaking_sos(3800.0, 10.0, 12.0, sr), x64, axis=0).astype(np.float32),
    ]
    return clean, bad


def infer_adaptive_tolerances(
    strata: Mapping[str, Mapping[str, Any]], song_arc_ref: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Infer genre-adaptive target LUFS, PLR/crest, M/S width & sub-ceiling tolerances directly from `--ref`."""
    pk, arc = (strata.get("peak") or next(iter(strata.values()), {})), (song_arc_ref or {})
    pk_lu, int_lu = float(pk.get("lufs", -11.5)), arc.get("lufs_integrated")
    tgt_lufs = float(
        np.clip(
            float(int_lu)
            if (int_lu is not None and math.isfinite(float(int_lu)) and float(int_lu) > -60.0)
            else (pk_lu - min(1.5, 0.20 * max(0.0, float(arc.get("delta_l_ref", 0.0))))),
            -24.0,
            -6.5,
        )
    )
    lufs_peak_cap = round(min(-5.5, tgt_lufs + 1.8, max(tgt_lufs + 1.4, pk_lu + 0.6)), 3)
    ref_plr, ref_crest = float(pk.get("plr_db", 10.5)), float(pk.get("med_1s_crest_db", 9.5))
    high_dr = bool((ref_plr >= 13.0) or (tgt_lufs <= -13.5 and ref_plr >= 11.8))
    b9 = pk.get("bands9_db") or {}
    sub_db, low_db = float(b9.get("sub", -14.0)), float(b9.get("low", -10.0))
    sub_808 = bool(sub_db >= -9.5 or (sub_db >= -11.0 and low_db >= -6.5 and tgt_lufs >= -10.5))
    sub_ex = max(0.0, sub_db - (-10.0))
    regime = (
        "high_dr_acoustic"
        if high_dr
        else (
            "sub_808_heavy"
            if sub_808
            else ("loud_dense" if tgt_lufs >= -10.0 else "balanced_modern")
        )
    )
    if high_dr:
        plr_min, plr_max = (
            float(np.clip(ref_plr - 1.6, 11.0, 16.5)),
            float(np.clip(ref_plr + 3.5, 16.5, 24.0)),
        )
    elif regime == "balanced_modern":
        plr_min, plr_max = (
            float(np.clip(min(9.15, ref_plr - 1.0), 8.6, 9.15)),
            float(np.clip(max(14.0, ref_plr + 3.0), 14.0, 18.0)),
        )
    elif ref_plr < 9.2:
        plr_min, plr_max = (
            float(np.clip(ref_plr - 1.0, 6.2, 8.4)),
            float(np.clip(max(13.5, ref_plr + 3.5), 13.5, 18.0)),
        )
    else:
        plr_min, plr_max = (
            float(np.clip(min(9.15, ref_plr - 1.2), 8.4, 9.15)),
            float(np.clip(max(14.0, ref_plr + 3.0), 14.0, 18.0)),
        )
    gate_plr_floor = round(plr_min if high_dr else min(plr_min, 8.4), 3)
    ref_ms, ref_cf, ref_cs = (
        float(pk.get("ms_ratio_db", -4.5)),
        float(pk.get("corr_full", 0.65)),
        float(pk.get("corr_sub_150hz", 0.94)),
    )
    ms_floor = round(
        float(
            np.clip(
                min(-5.5, ref_ms - 1.0)
                if (-5.5 <= ref_ms <= -2.5)
                else (max(-6.5, ref_ms - 1.5) if (-7.5 <= ref_ms < -5.5) else (ref_ms - 2.5)),
                -18.0,
                -3.0,
            )
        ),
        3,
    )
    ms_ceil = round(
        min(
            0.5,
            max(
                ms_floor + 2.0
                if (c := float(np.clip(max(-3.6, ref_ms + 1.8), -5.0, 0.5))) < ms_floor + 1.5
                else c,
                -5.0,
            ),
        ),
        3,
    )
    cfull_lo, cfull_hi = (
        round(float(np.clip(min(0.36, ref_cf - 0.22), 0.12, 0.45)), 3),
        round(float(np.clip(max(0.78, ref_cf + 0.16), 0.78, 0.96)), 3),
    )
    nr95_max = round(
        float(np.clip(0.00055 * (1.0 + (2.4 * sub_ex if sub_808 else 0.0)), 0.00055, 0.012)), 6
    )
    sub_veto_sc = round(3.2 + 0.35 * sub_ex, 2) if sub_808 else 0.0
    sub_mono_min = round(
        0.90
        if sub_808
        else (0.85 if sub_db >= -18.0 else float(np.clip(ref_cs - 0.10, 0.55, 0.85))),
        3,
    )
    punch_min = round(
        float(
            np.clip(
                min(2.65, max(1.4, float(pk.get("fenton_lee_punch_db", 2.6)) * 0.85)), 1.4, 2.65
            )
        ),
        3,
    )
    ref_kp3 = round(float(pk.get("kick_pump_db", 0.0)), 3)
    kp3_max = infer_adaptive_kp3_max_db(ref_kp3, regime)
    return {
        "regime": regime,
        "target_lufs": round(tgt_lufs, 3),
        "lufs_peak_cap": lufs_peak_cap,
        "ref_plr_db": round(ref_plr, 3),
        "ref_crest_db": round(ref_crest, 3),
        "plr_min_db": round(plr_min, 3),
        "plr_max_db": round(plr_max, 3),
        "gate_plr_floor_db": gate_plr_floor,
        "high_dr": high_dr,
        "ref_ms_db": round(ref_ms, 3),
        "ms_floor_db": ms_floor,
        "ms_ceil_db": ms_ceil,
        "cfull_lo": cfull_lo,
        "cfull_hi": cfull_hi,
        "sub_20_60_db": round(sub_db, 3),
        "sub_808_heavy": sub_808,
        "nr95_max": nr95_max,
        "sub_ceiling_veto_score": sub_veto_sc,
        "sub_mono_min": sub_mono_min,
        "punch_min_db": punch_min,
        "ref_kp3_db": ref_kp3,
        "kp3_max_db": kp3_max,
    }


def resolve_relative_ms_floor(
    ref_ms_floor_db: float, orig_ms_db: float | None, *, sub_cleaned: bool = False
) -> float:
    """Resolve source-relative M/S width floor so mono-ish open multitracks never false-fail absolute ref floors."""
    rf = float(ref_ms_floor_db)
    if orig_ms_db is None or not math.isfinite(float(orig_ms_db)):
        return round(rf, 3)
    om = float(orig_ms_db)
    return (
        round(om - 3.5, 3)
        if om <= -18.0
        else (
            round(min(rf, om - (2.45 if sub_cleaned else 2.0)), 3)
            if om < rf + 1.0
            else round(rf, 3)
        )
    )


@dataclass
class ReferenceProfile:
    """Cached, reference-agnostic Production DNA compiled from K >= 1 reference tracks."""

    version: str
    profile_hash: str
    ref_paths: list[str]
    n_refs: int
    sr: int
    use_neural: bool
    strata: dict[str, dict[str, Any]]
    song_arc_ref: dict[str, float]
    stem_profiles: dict[str, dict[str, Any]]
    ref_has_vocals: bool
    ref_vocal_weight: float
    neural_geometry: dict[str, Any]
    embeddings: dict[str, np.ndarray] = field(default_factory=dict)
    sanity_report: dict[str, Any] = field(default_factory=dict)
    compiled_at: str = ""
    adaptive_tolerances: dict[str, Any] = field(default_factory=dict)
    corridors: dict[str, Any] = field(default_factory=dict)
    per_ref_summary: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.adaptive_tolerances and self.strata:
            self.adaptive_tolerances = infer_adaptive_tolerances(self.strata, self.song_arc_ref)

    @property
    def master_rails(self) -> dict[str, Any]:
        return dict(
            self.corridors.get("master_rails") or infer_master_rails(self.adaptive_tolerances)
        )

    @property
    def stem_dna(self) -> dict[str, Any]:
        return dict(
            self.corridors.get("stem_dna")
            or {"stem_dna_available": False, "stems": {}, "sub_arch": {}}
        )

    def to_diff_ref_bundle(self, *, song_has_vocals: bool | None = None) -> dict[str, Any]:
        """Single-pass `<1 ms` DiffRefBundle adapter over this compiled ReferenceProfile (zero WAV reads)."""
        pk = self.strata.get("peak") or next(iter(self.strata.values()), {})
        prs = self.per_ref_summary or [
            {
                "b7_db": [
                    float((pk.get("bands7_db") or {}).get(n, -15.0)) for n, _, _ in SPECTRAL_BANDS
                ],
                "b9_db": [float((pk.get("bands9_db") or {}).get(k, -15.0)) for k, _, _ in BANDS_9],
                "ms5_db": [float((pk.get("ms5_db") or {}).get(k, -5.0)) for k, _, _ in MS_BANDS_5],
                "ms_ratio_db": float(pk.get("ms_ratio_db", -4.5)),
                "lufs": float(self.ref_lufs),
                "crest_1s": float(pk.get("med_1s_crest_db", 9.5)),
                "sharp_acum": float(pk.get("sharp_acum", 1.65)),
                "punch_db": float(pk.get("fenton_lee_punch_db", 2.65)),
                "erb_mps": float(pk.get("erb_mps_4_32hz", 0.16)),
            }
        ]
        sh_l = [float(r.get("sharp_acum", 1.65)) for r in prs]
        lufs_arr = [float(r.get("lufs_integrated", r.get("lufs", self.ref_lufs))) for r in prs]
        ab_pk = pk.get("audiobox") or {}
        embs = {
            k: self.embeddings[k]
            for k in (
                "afx_mid_full",
                "afx_side_full",
                "fx_full",
                "afx_mid_inst",
                "afx_side_inst",
                "fx_inst",
            )
            if k in self.embeddings
        }
        bundle: dict[str, Any] = {
            "n_refs": int(self.n_refs),
            "ref_names": [Path(p).name for p in self.ref_paths],
            "b7_db": np.asarray([r["b7_db"] for r in prs], dtype=np.float32),
            "b9_db": np.asarray([r["b9_db"] for r in prs], dtype=np.float32),
            "ms5_db": np.asarray([r["ms5_db"] for r in prs], dtype=np.float32),
            "ms_ratio_db": np.asarray([r["ms_ratio_db"] for r in prs], dtype=np.float32),
            "ms_ceil_db": float(self.adaptive_tolerances.get("ms_ceil_db", -3.5)),
            "lufs": np.asarray(lufs_arr, dtype=np.float32),
            "crest_1s": np.asarray([r["crest_1s"] for r in prs], dtype=np.float32),
            "sharp_min": float(min(sh_l)),
            "sharp_max": float(max(sh_l)),
            "sharp_cal": float(self.corridors.get("sharp_cal", 0.95)),
            "punch_mean": float(np.mean([float(r.get("punch_db", 2.65)) for r in prs])),
            "erb_mps_mean": float(np.mean([float(r.get("erb_mps", 0.16)) for r in prs])),
            "audiobox_pq_mean": float(ab_pk.get("PQ", 6.993)),
            "audiobox_ce_mean": float(ab_pk.get("CE", 6.368)),
            "adaptive_tolerances": dict(self.adaptive_tolerances),
            "song_arc_ref": dict(self.song_arc_ref),
            "corridors": dict(self.corridors),
            "stem_dna": self.stem_dna,
            "master_rails": self.master_rails,
            "ref_has_vocals": bool(self.ref_has_vocals),
            "embeddings": embs,
        }
        if all(r.get("b7_inst_db") is not None for r in prs):
            bundle["b7_inst_db"] = np.asarray([r["b7_inst_db"] for r in prs], dtype=np.float32)
        if all(r.get("b9_inst_db") is not None for r in prs):
            bundle["b9_inst_db"] = np.asarray([r["b9_inst_db"] for r in prs], dtype=np.float32)
        if all(r.get("erb32_db") is not None for r in prs):
            bundle["erb32_db"] = np.asarray([r["erb32_db"] for r in prs], dtype=np.float32)
        if all(r.get("erb32_inst_db") is not None for r in prs):
            bundle["erb32_inst_db"] = np.asarray(
                [r["erb32_inst_db"] for r in prs], dtype=np.float32
            )
        centers = pk.get("erb32_centers_hz")
        if centers is not None:
            bundle["erb32_centers_hz"] = np.asarray(centers, dtype=np.float32)
        if song_has_vocals is False:
            return blend_vocal_adjusted_ref_targets(bundle, song_has_vocals=False)
        return bundle

    @property
    def ref_lufs(self) -> float:
        return float(self.adaptive_tolerances.get("target_lufs", -11.5))

    @property
    def ref_ms_floor_db(self) -> float:
        return float(self.adaptive_tolerances.get("ms_floor_db", -5.5))

    @property
    def ref_ms_ceil_db(self) -> float:
        return float(self.adaptive_tolerances.get("ms_ceil_db", -3.5))

    @property
    def ref_plr_min_db(self) -> float:
        return float(self.adaptive_tolerances.get("plr_min_db", 8.4))

    @property
    def ref_plr_max_db(self) -> float:
        return float(self.adaptive_tolerances.get("plr_max_db", 14.0))

    @property
    def sub_808_heavy(self) -> bool:
        return bool(self.adaptive_tolerances.get("sub_808_heavy", False))

    def to_json_dict(self) -> dict[str, Any]:
        def _ser(d):
            return {
                k: ([round(float(x), 4) for x in v.tolist()] if isinstance(v, np.ndarray) else v)
                for k, v in d.items()
            }

        return {
            "version": self.version,
            "profile_hash": self.profile_hash,
            "ref_paths": list(self.ref_paths),
            "n_refs": int(self.n_refs),
            "sr": int(self.sr),
            "use_neural": bool(self.use_neural),
            "strata": {k: _ser(v) for k, v in self.strata.items()},
            "song_arc_ref": dict(self.song_arc_ref),
            "stem_profiles": {k: _ser(v) for k, v in self.stem_profiles.items()},
            "ref_has_vocals": bool(self.ref_has_vocals),
            "ref_vocal_weight": float(self.ref_vocal_weight),
            "neural_geometry": dict(self.neural_geometry),
            "sanity_report": dict(self.sanity_report),
            "compiled_at": self.compiled_at,
            "adaptive_tolerances": dict(self.adaptive_tolerances),
            "corridors": dict(self.corridors),
            "per_ref_summary": list(self.per_ref_summary),
        }

    def save(self, cache_dir: str | Path = DEFAULT_CACHE_DIR) -> tuple[Path, Path]:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        jpath, npath = (
            cdir / f"refprof_{self.profile_hash}.json",
            cdir / f"refprof_{self.profile_hash}.npz",
        )
        tag = f"{os.getpid()}.{threading.get_ident()}"
        tmp_j, tmp_n = (
            jpath.with_name(f".{jpath.name}.{tag}.tmp"),
            npath.with_name(f".{npath.name}.{tag}.tmp.npz"),
        )
        try:
            with open(tmp_j, "w", encoding="utf-8") as f:
                json.dump(self.to_json_dict(), f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_j, jpath)
            np.savez(
                str(tmp_n),
                **{k: np.asarray(v) for k, v in self.embeddings.items() if v is not None},
            )
            os.replace(tmp_n, npath)
        finally:
            for tp in (tmp_j, tmp_n):
                try:
                    tp.unlink(missing_ok=True)
                except OSError as exc:
                    _LOG.debug("Failed removing temp reference profile file %s: %s", tp, exc)
        return jpath, npath

    @classmethod
    def load(cls, cache_dir: str | Path, profile_hash: str) -> "ReferenceProfile | None":
        cdir = Path(cache_dir)
        jpath, npath = cdir / f"refprof_{profile_hash}.json", cdir / f"refprof_{profile_hash}.npz"
        if not (jpath.exists() and npath.exists()):
            return None
        try:
            data = json.loads(jpath.read_text(encoding="utf-8"))
            if data.get("version") != PROFILE_VERSION:
                return None
            for sv in data["strata"].values():
                for ak in ("erb32_db", "erb32_smooth_db", "erb32_delta_db", "erb32_centers_hz"):
                    if isinstance(sv.get(ak), list):
                        sv[ak] = np.array(sv[ak], dtype=np.float64)
            for sv in data["stem_profiles"].values():
                for ak in ("erb32_smooth_db", "erb32_db"):
                    if isinstance(sv.get(ak), list):
                        sv[ak] = np.array(sv[ak], dtype=np.float64)
            with np.load(str(npath), allow_pickle=False) as z:
                embs = {k: np.array(z[k]) for k in z.files}
            return cls(
                version=data["version"],
                profile_hash=data["profile_hash"],
                ref_paths=list(data["ref_paths"]),
                n_refs=int(data["n_refs"]),
                sr=int(data["sr"]),
                use_neural=bool(data["use_neural"]),
                strata=data["strata"],
                song_arc_ref=data["song_arc_ref"],
                stem_profiles=data["stem_profiles"],
                ref_has_vocals=bool(data["ref_has_vocals"]),
                ref_vocal_weight=float(data["ref_vocal_weight"]),
                neural_geometry=data["neural_geometry"],
                embeddings=embs,
                sanity_report=data.get("sanity_report", {}),
                compiled_at=str(data.get("compiled_at", "")),
                adaptive_tolerances=dict(data.get("adaptive_tolerances") or {}),
                corridors=dict(data.get("corridors") or {}),
                per_ref_summary=list(data.get("per_ref_summary") or []),
            )
        except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
            _LOG.warning("Failed loading cached ReferenceProfile from %s: %s", jpath, exc)
            return None


def _aggregate_stratum_profiles(
    win_profiles: list[dict[str, Any]], n_refs: int, *, is_fallback: bool = False
) -> dict[str, Any]:
    min_d = (1.5 if n_refs <= 1 else (1.25 if n_refs == 2 else 1.0)) + (0.5 if is_fallback else 0.0)
    centers = win_profiles[0]["erb32_centers_hz"]
    erb_mat, erb_sm = (
        np.stack([w["erb32_db"] for w in win_profiles], axis=0),
        np.stack([w["erb32_smooth_db"] for w in win_profiles], axis=0),
    )
    iqr_b = (
        (np.percentile(erb_sm, 75, axis=0) - np.percentile(erb_sm, 25, axis=0))
        if len(win_profiles) >= 4
        else (np.std(erb_sm, axis=0) * 1.35 if len(win_profiles) >= 2 else np.zeros(32))
    )
    b9_med, b9_del = {}, {}
    for b, _, _ in BANDS_9:
        v = np.array([w["bands9_db"][b] for w in win_profiles], dtype=np.float64)
        b9_med[b] = round(float(np.median(v)), 3)
        b9_del[b] = round(
            max(
                min_d,
                float(np.percentile(v, 75) - np.percentile(v, 25))
                if len(v) >= 4
                else float(np.std(v) * 1.35),
            ),
            3,
        )

    def _med(k):
        return round(float(np.median([w[k] for w in win_profiles])), 4)

    def _tmed(s, k):
        return round(float(np.median([w["translation_targets"][s][k] for w in win_profiles])), 3)

    phone_mid6 = np.median(
        np.stack(
            [w["translation_targets"]["phone_mono"]["mid6_profile_db"] for w in win_profiles],
            axis=0,
        ),
        axis=0,
    )
    return {
        "erb32_db": np.median(erb_mat, axis=0),
        "erb32_smooth_db": smooth_third_octave_erb(np.median(erb_sm, axis=0), centers),
        "erb32_delta_db": np.maximum(min_d, iqr_b),
        "erb32_centers_hz": centers,
        "min_huber_delta_db": min_d,
        "bands9_db": b9_med,
        "bands9_delta_db": b9_del,
        "tilt_db_per_oct": _med("tilt_db_per_oct"),
        "tilt_3zone": {
            k: round(float(np.median([w["tilt_3zone"][k] for w in win_profiles])), 3)
            for k in ("low_db", "mid_db", "high_db", "low_minus_mid_db", "high_minus_mid_db")
        },
        "ms5_db": {
            b: round(float(np.median([w["ms5_db"][b] for w in win_profiles])), 3)
            for b, _, _ in MS_BANDS_5
        },
        **{
            k: _med(k)
            for k in (
                "ms_ratio_db",
                "corr_full",
                "corr_sub_150hz",
                "mono_drop_db",
                "lufs",
                "lra_lu",
                "plr_db",
                "med_1s_crest_db",
                "p10_1s_crest_db",
                "fenton_lee_punch_db",
                "punch_low_60_250_db",
                "punch_snap_1k_5k_db",
                "erb_mps_4_32hz",
                "sharpness_proxy",
                "roughness_proxy",
                "kick_pump_db",
            )
        },
        "translation_targets": {
            "phone_mono": {
                "mono_drop_db": _tmed("phone_mono", "mono_drop_db"),
                "phone_level_drop_db": _tmed("phone_mono", "phone_level_drop_db"),
                "mid6_profile_db": [round(float(v), 3) for v in phone_mid6],
            },
            "car_cabin": {"boom_50_120_vs_mid_db": _tmed("car_cabin", "boom_50_120_vs_mid_db")},
            "earbuds_harman": {
                "harsh_3k_6k_vs_mid_db": _tmed("earbuds_harman", "harsh_3k_6k_vs_mid_db"),
                "sharpness_proxy": round(
                    float(
                        np.median(
                            [
                                w["translation_targets"]["earbuds_harman"]["sharpness_proxy"]
                                for w in win_profiles
                            ]
                        )
                    ),
                    4,
                ),
            },
            "iso226_60spl": {
                k: _tmed("iso226_60spl", k)
                for k in (
                    "low_to_mid_60spl_db",
                    "harmonic_2f_to_mid_60spl_db",
                    "sub_to_2f_60spl_db",
                    "low_survival_drop_db",
                )
            },
        },
        "audiobox": {"PQ": 7.0, "CE": 6.5, "CU": 6.8, "PC": 4.5},
        "n_windows": len(win_profiles),
        "is_fallback": bool(is_fallback),
    }


def _quick_probe_quality(
    audio: np.ndarray, profile: ReferenceProfile, sr: int = SR_DEFAULT, stratum: str = "peak"
) -> float:
    st, dp = profile.strata[stratum], extract_window_dsp(audio, sr=sr)
    err, delta = np.abs(dp["erb32_smooth_db"] - st["erb32_smooth_db"]), st["erb32_delta_db"]
    spec_sc = max(
        0.0,
        100.0
        - 12.0 * float(np.mean(np.where(err <= delta, 0.5 * (err**2) / delta, err - 0.5 * delta))),
    )
    pen = (
        35.0 + 40.0 * (1.10 - dp["attack_decay_asymmetry"])
        if dp["attack_decay_asymmetry"] < 1.10
        else 0.0
    )
    pen += 25.0 + 4.0 * (dp["whistle_prom_db"] - 6.5) if dp["whistle_prom_db"] > 6.5 else 0.0
    pen += (
        30.0 + 50.0 * (dp["flat_top_clip_pct"] - 0.02) if dp["flat_top_clip_pct"] >= 0.02 else 0.0
    )
    pen += 28.0 if (st["corr_full"] < 0.90 and dp["corr_full"] > 0.95) else 0.0
    dyn_pen = min(
        20.0,
        4.0 * abs(dp["fenton_lee_punch_db"] - st["fenton_lee_punch_db"])
        + 12.0 * max(0.0, 0.45 - dp["erb_mps_4_32hz"] / max(st["erb_mps_4_32hz"], 1e-4)),
    )
    ref_fp = profile.embeddings.get("dsp_fp_ref")
    ood_pen = 0.0
    if ref_fp is not None:
        tc, tb = (
            float(profile.neural_geometry.get("dsp_fp_tau_clean", 0.25)),
            float(profile.neural_geometry.get("dsp_fp_tau_bad", 1.5)),
        )
        ood_pen = min(
            25.0,
            14.0
            * max(
                0.0, (float(np.linalg.norm(dp["dsp_fp_vec"] - ref_fp)) - tc) / max(tb - tc, 1e-4)
            ),
        )
    return round(float(np.clip(spec_sc - pen - dyn_pen - ood_pen, 0.0, 100.0)), 3)


def run_reference_sanity_probes(
    profile: ReferenceProfile,
    ref_sample: np.ndarray,
    sr: int = SR_DEFAULT,
    anchor_sample: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run mandatory 5-probe automated sanity check on a newly compiled ReferenceProfile."""
    x = ensure_stereo_f32(ref_sample)
    n, rng = len(x), np.random.default_rng(2026)
    cm, cs1, cs2 = rng.standard_normal(n), rng.standard_normal(n), rng.standard_normal(n)
    raw = np.stack([0.82 * cm + 0.57 * cs1, 0.82 * cm + 0.57 * cs2], axis=1)
    f_ref, p_ref = sig.welch(
        0.5 * (x[:, 0].astype(np.float64) + x[:, 1].astype(np.float64)), fs=sr, nperseg=min(4096, n)
    )
    tgt_mag = np.sqrt(np.interp(np.fft.rfftfreq(n, d=1.0 / sr), f_ref, np.maximum(p_ref, 1e-18)))
    pink = np.stack(
        [np.fft.irfft(np.fft.rfft(raw[:, ch]) * tgt_mag, n=n) for ch in range(2)], axis=1
    )
    pink = np.clip(
        pink
        * (
            math.sqrt(float(np.mean(x.astype(np.float64) ** 2)) + 1e-18)
            / max(math.sqrt(float(np.mean(pink**2)) + 1e-18), 1e-9)
        ),
        -0.75,
        0.75,
    ).astype(np.float32)
    m, pk = 0.5 * (x[:, 0] + x[:, 1]), max(float(np.max(np.abs(x))), 1e-5)
    sc_ref, sc_pink, sc_rev = (
        _quick_probe_quality(x, profile, sr=sr),
        _quick_probe_quality(pink, profile, sr=sr),
        _quick_probe_quality(x[::-1].copy(), profile, sr=sr),
    )
    sc_mono = _quick_probe_quality(np.stack([m, m], axis=1).astype(np.float32), profile, sr=sr)
    sc_clip = _quick_probe_quality(
        (np.clip((x / pk) * (10.0 ** (6.0 / 20.0)), -1.0, 1.0) * (pk * 0.75)).astype(np.float32),
        profile,
        sr=sr,
    )
    sc_whis = _quick_probe_quality(
        sig.sosfilt(rbj_peaking_sos(3800.0, 10.0, 12.0, sr), x.astype(np.float64), axis=0).astype(
            np.float32
        ),
        profile,
        sr=sr,
    )
    is_stereo = profile.strata["peak"]["corr_full"] < 0.90
    probes = {
        "ref_gt_pink_noise": {
            "passed": sc_ref > sc_pink + 15.0,
            "ref_score": sc_ref,
            "probe_score": sc_pink,
        },
        "ref_gt_time_reversed": {
            "passed": sc_ref > sc_rev + 15.0,
            "ref_score": sc_ref,
            "probe_score": sc_rev,
        },
        "ref_gt_mono_collapse": {
            "passed": (sc_ref > sc_mono + 10.0) if is_stereo else True,
            "ref_score": sc_ref,
            "probe_score": sc_mono,
            "skipped_mono_ref": not is_stereo,
        },
        "ref_gt_hard_clipped": {
            "passed": sc_ref > sc_clip + 15.0,
            "ref_score": sc_ref,
            "probe_score": sc_clip,
        },
        "ref_gt_whistle": {
            "passed": sc_ref > sc_whis + 10.0,
            "ref_score": sc_ref,
            "probe_score": sc_whis,
        },
    }
    if anchor_sample is not None:
        sc_anc = _quick_probe_quality(anchor_sample, profile, sr=sr)
        probes["anchor_gt_pink_noise"] = {
            "passed": sc_anc > sc_pink,
            "anchor_score": sc_anc,
            "probe_score": sc_pink,
        }
    return {
        "all_passed": all(bool(p["passed"]) for p in probes.values()),
        "passed_count": sum(1 for p in probes.values() if p["passed"]),
        "total_probes": len(probes),
        "probes": probes,
    }


def _compute_profile_hash(
    ref_paths: Sequence[str | Path | np.ndarray], use_neural: bool, sr: int
) -> tuple[str, list[str]]:
    h = hashlib.sha256(
        f"version={PROFILE_VERSION}|b9st=1|use_neural={int(use_neural)}|sr={int(sr)}".encode(
            "utf-8"
        )
    )
    labels: list[str] = []
    for i, rp in enumerate(ref_paths):
        if isinstance(rp, np.ndarray):
            arr = ensure_stereo_f32(rp)
            lbl = f"<memory_ref_{i}:{arr.shape}:{hashlib.sha256(arr[:: max(1, len(arr) // 65536)].tobytes()).hexdigest()[:16]}>"
            h.update(lbl.encode("utf-8"))
            labels.append(lbl)
        else:
            p = Path(rp).expanduser().resolve()
            st = p.stat() if p.exists() else None
            h.update(
                f"{p}|{st.st_size if st else -1}|{int(st.st_mtime) if st else -1}".encode("utf-8")
            )
            labels.append(str(p))
    return h.hexdigest()[:24], labels


def _b7_from_seg(seg: np.ndarray, sr: int) -> list[float]:
    m = 0.5 * (seg[:, 0].astype(np.float64) + seg[:, 1].astype(np.float64))
    nfft = min(4096, max(1024, 1 << int(math.floor(math.log2(max(1024, len(m)))))))
    f, pm = sig.welch(m, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
    tot = max(float(np.sum(pm)), 1e-24)
    return [
        round(
            10.0
            * math.log10(max(float(np.sum(pm[(f >= lo) & (f < min(hi, 0.49 * sr))])) / tot, 1e-12)),
            3,
        )
        for _, lo, hi in SPECTRAL_BANDS
    ]


def compile_reference_profile(
    ref_paths: Sequence[str | Path | np.ndarray],
    song_anchor_stats: dict[str, Any] | None = None,
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
    use_neural: bool = True,
    sr: int = SR_DEFAULT,
    *,
    ref_stems_by_idx: dict[int, dict[str, np.ndarray]] | None = None,
    auto_start_daemon: bool = False,
    force_recompute: bool = False,
    max_windows_per_stratum: int = 4,
    fast_mode: bool = False,
    stem_cache_dir: str | Path | None = REF_STEMS_CACHE_DIR,
    inst_bed_cache_dir: str | Path | None = REF_INST_BED_CACHE_DIR,
    demucs_fn: Any | None = None,
) -> ReferenceProfile:
    """Compile (or load from SHA-256 disk cache) a universal ReferenceProfile for K >= 1 references."""
    if not ref_paths:
        raise ValueError("compile_reference_profile requires at least one reference track (K >= 1)")
    phash, ref_labels = _compute_profile_hash(ref_paths, use_neural=use_neural, sr=sr)
    if cache_dir is not None and not force_recompute:
        if (cached := ReferenceProfile.load(cache_dir, phash)) is not None:
            return cached
    n_refs = len(ref_paths)
    per_win: dict[str, list[dict[str, Any]]] = {s: [] for s in STRATA_NAMES}
    per_aud: dict[str, list[tuple[str, np.ndarray]]] = {s: [] for s in STRATA_NAMES}
    (
        arc_peaks,
        arc_mids,
        arc_quiets,
        arc_lras,
        arc_ints,
        arc_durs,
        win_plrs,
        ref_fps,
        per_ref_recs,
    ) = [], [], [], [], [], [], [], [], []
    first_pk, first_stems, first_r_inst = None, None, None
    for r_idx, rp in enumerate(ref_paths):
        arr = (
            ensure_stereo_f32(rp)
            if isinstance(rp, np.ndarray)
            else ensure_stereo_f32(load_audio(rp, target_sr=sr)[0])
        )
        bs_m = _compute_bs1770(arr, sr)
        arc_lras.append(float(bs_m["lra_lu"]))
        arc_ints.append(float(bs_m["integrated_lufs"]))
        arc_durs.append(len(arr) / float(sr))
        strat = stratify_audio_windows(arr, sr=sr, win_s=10.0, hop_s=2.5)
        arc_peaks.append(float(strat["lufs_p95"]))
        arc_mids.append(float(strat["lufs_p50"]))
        arc_quiets.append(float(strat["lufs_p10"]))
        r_pk_segs, r_pk_wps, r_prov_stems = [], [], None
        for s in STRATA_NAMES:
            wins = strat["by_stratum"].get(s, [])
            if not wins:
                continue
            picked = (
                [wins[i] for i in np.linspace(0, len(wins) - 1, max_windows_per_stratum, dtype=int)]
                if len(wins) > max_windows_per_stratum
                else wins
            )
            for wi, w in enumerate(picked):
                seg = arr[w["start_samp"] : w["end_samp"]]
                wp = extract_window_dsp(seg, sr=sr)
                per_win[s].append(wp)
                per_aud[s].append((f"r{r_idx}_{s}_{wi}", seg))
                win_plrs.append(float(wp["plr_db"]))
                if s == "peak":
                    ref_fps.append(wp["dsp_fp_vec"])
                    r_pk_segs.append(seg)
                    r_pk_wps.append(wp)
                    if r_prov_stems is None and ref_stems_by_idx and r_idx in ref_stems_by_idx:
                        r_prov_stems = {
                            k: ensure_stereo_f32(v)[w["start_samp"] : w["end_samp"]]
                            for k, v in ref_stems_by_idx[r_idx].items()
                        }
                    if first_pk is None:
                        first_pk, first_stems = seg, r_prov_stems
        if r_pk_segs:
            pk0, wp0 = r_pk_segs[0], r_pk_wps[0]
            dna_r, r_inst_r = fetch_or_cache_ref_stem_dna(
                ref_labels[r_idx],
                r_pk_segs,
                sr=sr,
                cache_dir=(None if isinstance(rp, np.ndarray) else stem_cache_dir),
                use_neural=use_neural,
                auto_start_daemon=auto_start_daemon,
                provided_stems=r_prov_stems,
                fast_mode=fast_mode,
                force_recompute=force_recompute,
            )
            if first_r_inst is None and r_inst_r is not None:
                first_r_inst = r_inst_r
            ib_prof, ib_wav = fetch_or_cache_ref_inst_bed_profile(
                ref_labels[r_idx],
                pk0,
                sr=sr,
                cache_dir=(None if isinstance(rp, np.ndarray) else inst_bed_cache_dir),
                use_demucs=bool(use_neural and not fast_mode and r_prov_stems is None),
                provided_stems=r_prov_stems,
                vocals_stem=((r_prov_stems or {}).get("vocals")),
                demucs_fn=demucs_fn,
                force_recompute=force_recompute,
            )
            if first_r_inst is None and ib_wav is not None:
                first_r_inst = ib_wav
            sh_ac, sh_raw = compute_calibrated_bark_sharpness(pk0, sr=sr, fast_mode=fast_mode)
            int_lu_r = (
                float(bs_m["integrated_lufs"])
                if (
                    math.isfinite(float(bs_m["integrated_lufs"]))
                    and float(bs_m["integrated_lufs"]) > -60.0
                )
                else float(wp0["lufs"])
            )
            per_ref_recs.append(
                {
                    "b7_db": _b7_from_seg(pk0, sr),
                    "b9_db": [float(wp0["bands9_db"][k]) for k, _, _ in BANDS_9],
                    "b7_inst_db": list(ib_prof["b7_inst_db"]),
                    "b9_inst_db": list(ib_prof["b9_inst_db"]),
                    "erb32_db": [round(float(v), 4) for v in np.asarray(wp0["erb32_db"]).tolist()],
                    "erb32_inst_db": list(ib_prof["erb32_inst_db"]),
                    "inst_bed_source": str(ib_prof.get("source", "unknown")),
                    "ms5_db": [float(wp0["ms5_db"][k]) for k, _, _ in MS_BANDS_5],
                    "ms_ratio_db": float(wp0["ms_ratio_db"]),
                    "lufs": round(int_lu_r, 3),
                    "lufs_integrated": round(int_lu_r, 3),
                    "lufs_peak": float(wp0["lufs"]),
                    "crest_1s": float(wp0["med_1s_crest_db"]),
                    "sharp_acum": round(sh_ac, 4),
                    "sharp_raw_bark": round(sh_raw, 4),
                    "punch_db": float(wp0["fenton_lee_punch_db"]),
                    "erb_mps": float(wp0["erb_mps_4_32hz"]),
                    "kick_pump_db": float(wp0["kick_pump_db"]),
                    "ceiling_knee": extract_ceiling_knee_stats(
                        pk0, sr=sr, lufs=wp0["lufs"], med_1s_crest_db=wp0["med_1s_crest_db"]
                    ),
                    "micro_dynamics": extract_micro_dynamics_np(pk0, sr=sr),
                    "stem_dna": dna_r,
                }
            )

    if not per_win["peak"] or first_pk is None:
        raise RuntimeError("No active audio windows found in reference track(s)")
    strata = {
        "peak": _aggregate_stratum_profiles(per_win["peak"], n_refs=n_refs),
        "mid": _aggregate_stratum_profiles(
            per_win["mid"] or per_win["peak"], n_refs=n_refs, is_fallback=not bool(per_win["mid"])
        ),
        "quiet": _aggregate_stratum_profiles(
            per_win["quiet"] or per_win["mid"] or per_win["peak"],
            n_refs=n_refs,
            is_fallback=not bool(per_win["quiet"]),
        ),
    }
    lp_ref, l50_ref, lq_ref = (
        float(np.median(arc_peaks)),
        float(np.median(arc_mids)),
        float(np.median(arc_quiets)),
    )
    song_arc_ref = {
        "lufs_integrated": round(float(np.median(arc_ints)), 3),
        "lufs_peak": round(lp_ref, 3),
        "lufs_quiet": round(lq_ref, 3),
        "delta_l_ref": round(max(0.0, lp_ref - lq_ref), 3),
        "lra_full_lu": round(float(np.median(arc_lras)), 3),
        **extract_macro_arc_fields(
            strata,
            {"lufs_p95": lp_ref, "lufs_p50": l50_ref, "lufs_p10": lq_ref},
            float(np.median(arc_durs)),
            win_plrs,
        ),
    }
    tol = infer_adaptive_tolerances(strata, song_arc_ref)
    corridors = aggregate_multi_ref_corridors(per_ref_recs, tol)
    tol["kp3_max_db"], tol["ref_kp3_db"] = (
        corridors.get("kp3_max_db", 2.55),
        corridors.get("ref_kp3_db", 0.0),
    )

    if first_r_inst is not None:
        r_inst, voc_meta = first_r_inst, {"method": "demucs_subtract", "artifact_ok": True}
    else:
        r_inst, voc_meta = estimate_vocal_stripped_residual(
            first_pk, sr=sr, vocals_stem=(first_stems or {}).get("vocals")
        )
    clean_p, bad_p = _generate_self_calibration_perturbations(first_pk, sr=sr)
    fp_ref = np.mean(np.stack(ref_fps, axis=0), axis=0)
    fp_cd = np.array(
        [
            float(np.linalg.norm(extract_window_dsp(c, sr=sr)["dsp_fp_vec"] - fp_ref))
            for c in clean_p
        ],
        dtype=np.float64,
    )
    fp_bd = np.array(
        [float(np.linalg.norm(extract_window_dsp(b, sr=sr)["dsp_fp_vec"] - fp_ref)) for b in bad_p],
        dtype=np.float64,
    )
    fp_tc, fp_tb = (
        max(float(np.percentile(fp_cd, 90)), 0.15),
        max(float(np.percentile(fp_bd, 25)), max(float(np.percentile(fp_cd, 90)), 0.15) * 2.5),
    )
    embeddings: dict[str, np.ndarray] = {
        "erb32_centers_hz": strata["peak"]["erb32_centers_hz"],
        "dsp_fp_ref": fp_ref,
        "dsp_fp_inst": extract_window_dsp(r_inst, sr=sr)["dsp_fp_vec"],
        "dsp_fp_all": np.stack(ref_fps, axis=0),
        "dsp_fp_clean_dists": fp_cd,
        "dsp_fp_bad_dists": fp_bd,
    }

    sdna = corridors.get("stem_dna") or {}
    stem_profiles = (
        {k: dict(v) for k, v in (sdna.get("stems") or {}).items()}
        if sdna.get("stem_dna_available")
        else {}
    )
    ref_has_voc = any(bool((r.get("stem_dna") or {}).get("ref_has_vocals")) for r in per_ref_recs)
    v_shares = [
        float((r.get("stem_dna") or {}).get("vocal_energy_share", 0.0))
        for r in per_ref_recs
        if (r.get("stem_dna") or {}).get("stem_dna_available")
    ]
    ref_voc_w = round(float(np.median(v_shares)), 4) if v_shares else 0.0

    ng: dict[str, Any] = {
        "mode": "dsp_fallback",
        "daemon_available": False,
        "has_afx_rep": False,
        "has_dac_44k": False,
        "used_shm": False,
        "dsp_fp_tau_clean": round(fp_tc, 4),
        "dsp_fp_tau_bad": round(fp_tb, 4),
        "dac_tau_clean": round(fp_tc, 4),
        "dac_tau_bad": round(fp_tb, 4),
        "dac_calibrated_space": "dsp_fingerprint",
        "has_vocal_stripped_embeddings": True,
        "vocal_residual_meta": voc_meta,
        "audiobox_by_stratum": {},
    }
    if use_neural:
        pk_keys = [f"peak_{i}" for i in range(len(per_aud["peak"]))]
        nd_win = {pk_keys[i]: per_aud["peak"][i][1] for i in range(len(pk_keys))}
        for s in ("mid", "quiet"):
            if per_aud[s]:
                nd_win[f"stratum_{s}"] = per_aud[s][0][1]
        nd_win.update(
            {
                "ref_inst": r_inst,
                **{f"cal_clean_{i}": a for i, a in enumerate(clean_p)},
                **{f"cal_bad_{i}": a for i, a in enumerate(bad_p)},
            }
        )
        nd = query_neural_daemon(
            nd_win,
            sr=sr,
            include_demucs=False,
            include_rating_v2=False,
            include_fast_embeddings=True,
            auto_start_daemon=auto_start_daemon,
        )
        if nd.get("available"):
            ng.update(
                {
                    "daemon_available": True,
                    "mode": "neural_fast_shm" if nd.get("used_shm") else "neural_daemon",
                    "used_shm": bool(nd.get("used_shm", False)),
                }
            )
            pk_abs = [nd["audiobox"][k] for k in pk_keys if k in nd["audiobox"]]
            if pk_abs:
                strata["peak"]["audiobox"] = {
                    ak: round(float(np.median([r[ak] for r in pk_abs if ak in r])), 4)
                    for ak in ("PQ", "CE", "CU", "PC")
                    if any(ak in r for r in pk_abs)
                }
                ng["audiobox_by_stratum"]["peak"] = dict(strata["peak"]["audiobox"])
            for s in ("mid", "quiet"):
                if f"stratum_{s}" in nd["audiobox"]:
                    strata[s]["audiobox"] = dict(nd["audiobox"][f"stratum_{s}"])
                    ng["audiobox_by_stratum"][s] = dict(nd["audiobox"][f"stratum_{s}"])
            l3m = nd.get("l3raw", {})

            def _unit(v):
                return (v / max(float(np.linalg.norm(v)), 1e-12)).astype(np.float64)

            pk_mids = [
                np.asarray(l3m[k]["fx_afx"]["afx_mid_mean"], dtype=np.float64)
                for k in pk_keys
                if k in l3m and "afx_mid_mean" in (l3m[k].get("fx_afx") or {})
            ]
            pk_sides = [
                np.asarray(l3m[k]["fx_afx"]["afx_side_mean"], dtype=np.float64)
                for k in pk_keys
                if k in l3m and "afx_side_mean" in (l3m[k].get("fx_afx") or {})
            ]
            pk_fxs = [
                np.asarray(l3m[k]["fx_afx"]["fx_mean"], dtype=np.float64)
                for k in pk_keys
                if k in l3m and "fx_mean" in (l3m[k].get("fx_afx") or {})
            ]
            pk_dacs = [
                np.asarray(l3m[k]["dac_v"], dtype=np.float64)
                for k in pk_keys
                if k in l3m and l3m[k].get("dac_v") is not None
            ]
            if pk_mids:
                am_full = _unit(np.mean(np.stack(pk_mids, axis=0), axis=0))
                embeddings["afx_mid_full"] = am_full
                if pk_sides:
                    embeddings["afx_side_full"] = _unit(np.mean(np.stack(pk_sides, axis=0), axis=0))
                if pk_fxs:
                    embeddings["fx_full"] = _unit(np.mean(np.stack(pk_fxs, axis=0), axis=0))
                if ir := (l3m.get("ref_inst") or {}).get("fx_afx"):
                    is_demucs_sub = voc_meta.get("method") == "demucs_subtract"
                    if "afx_mid_mean" in ir:
                        im = _unit(np.asarray(ir["afx_mid_mean"], dtype=np.float64))
                        embeddings["afx_mid_inst"] = (
                            im if is_demucs_sub else _unit(0.5 * am_full + 0.5 * im)
                        )
                    if "afx_side_mean" in ir and "afx_side_full" in embeddings:
                        is_v = _unit(np.asarray(ir["afx_side_mean"], dtype=np.float64))
                        embeddings["afx_side_inst"] = (
                            is_v
                            if is_demucs_sub
                            else _unit(0.5 * embeddings["afx_side_full"] + 0.5 * is_v)
                        )
                    if "fx_mean" in ir:
                        embeddings["fx_inst"] = _unit(np.asarray(ir["fx_mean"], dtype=np.float64))
                ng["has_afx_rep"] = True
            if pk_dacs:
                dac_r = np.mean(np.stack(pk_dacs, axis=0), axis=0).astype(np.float64)
                embeddings["dac_ref"], ng["has_dac_44k"] = dac_r, True
                intra_d = [float(np.linalg.norm(d - dac_r)) for d in pk_dacs]
                cd = [
                    float(np.linalg.norm(np.asarray(l3m[k]["dac_v"], dtype=np.float64) - dac_r))
                    for k in l3m
                    if k.startswith("cal_clean_") and l3m[k].get("dac_v") is not None
                ]
                bd = [
                    float(np.linalg.norm(np.asarray(l3m[k]["dac_v"], dtype=np.float64) - dac_r))
                    for k in l3m
                    if k.startswith("cal_bad_") and l3m[k].get("dac_v") is not None
                ]
                if cd and bd:
                    n_ref = max(float(np.linalg.norm(dac_r)), 1.0)
                    dtc = max(
                        float(np.max(cd)), (max(intra_d) * 1.5 if intra_d else 0.0), 0.22 * n_ref
                    )
                    dtb = max(float(np.percentile(bd, 75)) * 1.4, dtc * 2.4, 0.55 * n_ref)
                    ng.update(
                        {
                            "dac_tau_clean": round(dtc, 4),
                            "dac_tau_bad": round(dtb, 4),
                            "dac_calibrated_space": "dac_44k_relative",
                        }
                    )
                    embeddings.update(
                        {
                            "dac_clean_dists": np.array(cd, dtype=np.float64),
                            "dac_bad_dists": np.array(bd, dtype=np.float64),
                        }
                    )

    per_ref_summary = [{k: v for k, v in r.items() if k != "stem_dna"} for r in per_ref_recs]
    profile = ReferenceProfile(
        version=PROFILE_VERSION,
        profile_hash=phash,
        ref_paths=ref_labels,
        n_refs=n_refs,
        sr=sr,
        use_neural=bool(use_neural),
        strata=strata,
        song_arc_ref=song_arc_ref,
        stem_profiles=stem_profiles,
        ref_has_vocals=bool(ref_has_voc),
        ref_vocal_weight=round(float(ref_voc_w), 4),
        neural_geometry=ng,
        embeddings=embeddings,
        compiled_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        adaptive_tolerances=tol,
        corridors=corridors,
        per_ref_summary=per_ref_summary,
    )
    anc = song_anchor_stats.get("anchor_audio") if isinstance(song_anchor_stats, dict) else None
    profile.sanity_report = run_reference_sanity_probes(
        profile, first_pk, sr=sr, anchor_sample=anc if isinstance(anc, np.ndarray) else None
    )
    if cache_dir is not None:
        profile.save(cache_dir)
    return profile
