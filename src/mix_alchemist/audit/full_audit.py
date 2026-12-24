#!/usr/bin/env python3
"""Unified single-pass full-song audit harness for reference multitrack masters.

Reads the rendered WAV ONCE, overlaps CPU audits (6-detector integrity,
4-system translation DSP, MixScore_v1, optional spotcheck MP3 slicing) with
serialized neural/MPS scoring via `mix_alchemist.audit.neural_client` (reusing
per-section guardrail `rating_v2` and optional `ml_scorer` outputs instead
of spawning redundant cold subprocesses), writes all standard audit JSONs, and
prints a <=15-line summary.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.io import wavfile

from mix_alchemist.audit import neural_client as nc
from mix_alchemist.audit.scorer import analyze_audio_array, analyze_audio_metrics, score_audio

try:
    from mix_alchemist.audit.mix_guardrail_audit import (
        KEY_DEMUCS_SECTIONS,
        SECTIONS_12,
        SLICE_PLAN,
        compare_against_baseline,
        compute_bus_gains,
        find_master_wav,
    )

    _HAS_GUARDRAIL_AUDIT = True
except ImportError:
    _HAS_GUARDRAIL_AUDIT = False
    KEY_DEMUCS_SECTIONS = frozenset()
    SECTIONS_12 = ()
    SLICE_PLAN = None

    def _missing_guardrail(*_args: Any, **_kwargs: Any) -> Any:
        raise ImportError(
            "Optional module 'mix_alchemist.audit.mix_guardrail_audit' is not bundled in this standalone build."
        )

    compare_against_baseline = _missing_guardrail  # type: ignore[assignment]
    compute_bus_gains = _missing_guardrail  # type: ignore[assignment]
    find_master_wav = _missing_guardrail  # type: ignore[assignment]

DEFAULT_BASELINE_DIR = Path.home() / ".cache" / "mix_alchemist" / "baseline"
DEFAULT_REF_WAV = DEFAULT_BASELINE_DIR / "baseline.wav"
SR = 44100


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _find_existing_json(
    out_dir: Path, iter_dir: Path, names: list[str]
) -> tuple[Path | None, dict[str, Any] | None]:
    for base in (out_dir, iter_dir):
        for nm in names:
            p = base / nm
            if p.is_file():
                return p, json.loads(p.read_text(encoding="utf-8"))
    return None, None


def _slice_array(x_full: np.ndarray, sr: int, start_s: float, dur_s: float) -> np.ndarray:
    i0 = max(0, min(len(x_full) - 1, int(round(start_s * sr))))
    i1 = max(i0 + 1, min(len(x_full), int(round((start_s + dur_s) * sr))))
    return x_full[i0:i1]


def _read_window_from_file(wav_path: Path, start_s: float, dur_s: float) -> np.ndarray:
    with sf.SoundFile(str(wav_path)) as f:
        sr = int(f.samplerate)
        i0 = max(0, int(round(start_s * sr)))
        n = max(1, int(round(dur_s * sr)))
        f.seek(i0)
        arr = f.read(n, dtype="float32", always_2d=True)
    if arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.shape[1] > 2:
        arr = arr[:, :2]
    return arr


def _run_full_song_anomalies_cpu(
    x_full: np.ndarray,
    sr: int,
    *,
    ref_wav: Path | None,
    mix_wav: Path,
    out_json: Path,
) -> dict[str, Any]:
    """Run streaming full-song waveform anomaly scanner in parallel with MPS scoring."""
    from mix_alchemist.audit.anomaly_scanner import scan_full_song_anomalies

    ref_ok = ref_wav if (ref_wav is not None and ref_wav.is_file()) else None
    return scan_full_song_anomalies(
        x_full,
        sr,
        ref_wav_or_arr=ref_ok,
        mix_path=str(mix_wav),
        ref_path=(str(ref_ok) if ref_ok is not None else None),
        out_json=out_json,
    )


def _run_integrity_cpu(
    x_full: np.ndarray,
    sr: int,
    label: str,
    ref_wav: Path = DEFAULT_REF_WAV,
    mix_wav_path: Path | None = None,
) -> dict[str, Any]:
    from mix_alchemist.audit.full_song_integrity_audit import (
        audit_audio_integrity,
        load_or_build_reference_context,
    )

    orig_ctx = load_or_build_reference_context(ref_wav, sr=sr)
    return audit_audio_integrity(
        x_full,
        None,
        sr=sr,
        orig_ctx=orig_ctx,
        label=label,
        orig_wav_path=ref_wav,
        mix_wav_path=mix_wav_path,
    )


def _prepare_translation_cpu(
    x_full: np.ndarray,
    sr: int,
    iter_name: str,
    wav_path: Path,
    clip_dir: Path,
) -> dict[str, Any]:
    """Compute CPU 4-system translation metrics and write filtered key-section clips for AudioBox."""
    from mix_alchemist.audit.translation import (
        SYSTEMS,
        apply_playback_system,
    )
    from mix_alchemist.audit.translation import band_db as _band_db
    from mix_alchemist.audit.translation import midrange_band_profile as _midrange_band_profile
    from mix_alchemist.audit.translation import safe_lufs as _safe_lufs
    from mix_alchemist.audit.translation import (
        spectral_sharpness_centroid as _spectral_sharpness_centroid,
    )
    from mix_alchemist.audit.translation import welch_psd_mono as _welch_psd_mono

    try:
        from mix_alchemist.audit.translation_audit import (
            REF_A_CLIMAX_WIN,
            REF_A_PATH,
            SEC_WINDOWS,
            _load_slice,
        )
    except ImportError as exc:
        raise ImportError(
            "Optional module 'mix_alchemist.audit.translation_audit' (reference paths & section windows) "
            "is not bundled in this standalone build. Use `mix_alchemist.audit.translation` directly."
        ) from exc

    meter = pyln.Meter(sr)
    pn_climax, pn_sr = _load_slice(REF_A_PATH, REF_A_CLIMAX_WIN[0], REF_A_CLIMAX_WIN[1])
    assert pn_sr == sr, f"Expected {sr} Hz for Ref A, got {pn_sr}"
    pn_sys_audio = {s: apply_playback_system(pn_climax, s, sr) for s in SYSTEMS}
    pn_mid_prof = _midrange_band_profile(pn_sys_audio["phone_mono"], sr)
    pn_car_f, pn_car_p = _welch_psd_mono(pn_sys_audio["car_cabin"], sr)
    pn_car_boom_db = round(
        _band_db(pn_car_f, pn_car_p, 50.0, 120.0) - _band_db(pn_car_f, pn_car_p, 200.0, 4000.0), 2
    )
    pn_eb_f, pn_eb_p = _welch_psd_mono(pn_sys_audio["earbuds_harman"], sr)
    pn_eb_harsh_db = round(
        _band_db(pn_eb_f, pn_eb_p, 3000.0, 6000.0) - _band_db(pn_eb_f, pn_eb_p, 250.0, 2500.0), 2
    )
    pn_eb_sharp, pn_eb_cent = _spectral_sharpness_centroid(pn_sys_audio["earbuds_harman"], sr)
    pn_st_lu = _safe_lufs(meter, pn_sys_audio["studio_flat"])
    pn_mono_only = np.stack([0.5 * (pn_climax[:, 0] + pn_climax[:, 1])] * 2, axis=1).astype(
        np.float32
    )
    pn_mono_drop = round(_safe_lufs(meter, pn_mono_only) - pn_st_lu, 2)

    sl = {k: _slice_array(x_full, sr, st, dur) for k, (st, dur) in SEC_WINDOWS.items()}
    c1850, c2345 = sl["1850"], sl["2345"]
    sys_1850 = {s: apply_playback_system(c1850, s, sr) for s in SYSTEMS}
    sys_2345 = {s: apply_playback_system(c2345, s, sr) for s in SYSTEMS}

    mono_drops, phone_drops, mid_rmses = [], [], []
    for raw_c, ph_c in ((c1850, sys_1850["phone_mono"]), (c2345, sys_2345["phone_mono"])):
        st_lu = _safe_lufs(meter, raw_c)
        mo_only = np.stack([0.5 * (raw_c[:, 0] + raw_c[:, 1])] * 2, axis=1).astype(np.float32)
        mono_drops.append(_safe_lufs(meter, mo_only) - st_lu)
        phone_drops.append(_safe_lufs(meter, ph_c) - st_lu)
        mid_rmses.append(
            float(np.sqrt(np.mean((_midrange_band_profile(ph_c, sr) - pn_mid_prof) ** 2)))
        )

    car_booms = []
    for car_c in (sys_1850["car_cabin"], sys_2345["car_cabin"]):
        cf, cp = _welch_psd_mono(car_c, sr)
        car_booms.append(_band_db(cf, cp, 50.0, 120.0) - _band_db(cf, cp, 200.0, 4000.0))
    car_boom_db = round(float(np.mean(car_booms)), 2)
    lu_quiet_a = _safe_lufs(meter, sl["0015"])
    lu_quiet_b = _safe_lufs(meter, sl["0430"])
    lu_heavy = round(
        float(np.mean([_safe_lufs(meter, sl[k]) for k in ("1315", "1850", "2345")])), 2
    )
    quiet_min = min(lu_quiet_a, lu_quiet_b)
    road_noise_arc = round(lu_heavy - quiet_min, 2)

    eb_harshes, eb_sharps, eb_cents = [], [], []
    for eb_c in (sys_1850["earbuds_harman"], sys_2345["earbuds_harman"]):
        ef, ep = _welch_psd_mono(eb_c, sr)
        eb_harshes.append(_band_db(ef, ep, 3000.0, 6000.0) - _band_db(ef, ep, 250.0, 2500.0))
        sh, ce = _spectral_sharpness_centroid(eb_c, sr)
        eb_sharps.append(sh)
        eb_cents.append(ce)

    ab_items: list[dict[str, Any]] = []
    for tag, arr_map in (("ref_a", pn_sys_audio), (iter_name, sys_1850)):
        for s in SYSTEMS:
            clip_p = clip_dir / f"trans_{tag}_{s}.wav"
            wavfile.write(clip_p, sr, np.clip(arr_map[s], -1.0, 1.0).astype(np.float32))
            ab_items.append({"id": f"{tag}::{s}", "path": str(clip_p)})

    stem_surv = {
        bus: {"rel_survival_db": None, "note": "clean_slate_n/a"}
        for bus in ("All_Bass", "Rhythm_Guitars", "Solo_Guitars")
    }

    return {
        "systems": list(SYSTEMS),
        "ab_items": ab_items,
        "reference_base": {
            "name": "Ref A (Modern Prog Reference)",
            "path": str(REF_A_PATH),
            "climax_window_s": list(REF_A_CLIMAX_WIN),
            "mono_drop_db": pn_mono_drop,
            "car_boom_50_120_ratio_db": pn_car_boom_db,
            "earbuds_harsh_3k_6k_ratio_db": pn_eb_harsh_db,
            "earbuds_sharpness_proxy": pn_eb_sharp,
            "earbuds_centroid_hz": pn_eb_cent,
        },
        "iter_entry_base": {
            "wav": str(wav_path),
            "stem_survival_phone_mono": stem_surv,
            "phone_mono": {
                "mono_drop_db": round(float(np.mean(mono_drops)), 2),
                "mono_drop_delta_vs_ref_a_db": round(float(np.mean(mono_drops)) - pn_mono_drop, 2),
                "phone_total_drop_db": round(float(np.mean(phone_drops)), 2),
                "midrange_rmse_vs_ref_a_db": round(float(np.mean(mid_rmses)), 2),
            },
            "car_cabin": {
                "boom_50_120_ratio_db": car_boom_db,
                "boom_delta_vs_ref_a_db": round(car_boom_db - pn_car_boom_db, 2),
                "quiet_a_lufs": lu_quiet_a,
                "quiet_b_lufs": lu_quiet_b,
                "heavy_mean_lufs": lu_heavy,
                "road_noise_arc_db": road_noise_arc,
                "road_noise_audible_ok": quiet_min >= -24.0,
            },
            "earbuds_harman": {
                "harsh_3k_6k_ratio_db": round(float(np.mean(eb_harshes)), 2),
                "harsh_delta_vs_ref_a_db": round(float(np.mean(eb_harshes)) - pn_eb_harsh_db, 2),
                "sharpness_acum_proxy": round(float(np.mean(eb_sharps)), 3),
                "sharpness_delta_vs_ref_a": round(float(np.mean(eb_sharps)) - pn_eb_sharp, 3),
                "centroid_hz": round(float(np.mean(eb_cents)), 1),
                "centroid_delta_vs_ref_a_hz": round(float(np.mean(eb_cents)) - pn_eb_cent, 1),
            },
        },
    }


def _finalize_translation_payload(
    trans_cpu: dict[str, Any],
    ab_by_id: dict[str, dict[str, float]],
    iter_name: str,
    elapsed_s: float,
) -> dict[str, Any]:
    systems = trans_cpu["systems"]
    pn_pq = {s: ab_by_id[f"ref_a::{s}"]["PQ"] for s in systems}
    pq_by_sys = {s: ab_by_id[f"{iter_name}::{s}"]["PQ"] for s in systems}
    dpq_by_sys = {s: round(pq_by_sys[s] - pn_pq[s], 4) for s in systems}
    consumer_dpqs = [dpq_by_sys[s] for s in ("phone_mono", "car_cabin", "earbuds_harman")]

    ref_doc = {**trans_cpu["reference_base"], "audiobox_pq": pn_pq}
    iter_entry = {
        **trans_cpu["iter_entry_base"],
        "audiobox_pq_1850": {
            "pq": pq_by_sys,
            "delta_pq_vs_ref_a": dpq_by_sys,
            "consumer_mean_delta_pq": round(float(np.mean(consumer_dpqs)), 4),
            "consumer_worst_delta_pq": round(float(np.min(consumer_dpqs)), 4),
            "worst_system": min(
                ("phone_mono", "car_cabin", "earbuds_harman"), key=lambda s: dpq_by_sys[s]
            ),
        },
    }
    return {
        "elapsed_s": round(elapsed_s, 2),
        "reference": ref_doc,
        "systems": systems,
        "iterations": {iter_name: iter_entry},
    }


def _slice_spotcheck_mp3s(x_full: np.ndarray, sr: int, spot_dir: Path, iter_name: str) -> list[str]:
    """Slice 13 canonical section MP3s from in-memory full WAV via ffmpeg."""
    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    if not Path(ffmpeg).exists():
        return []
    spot_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    with tempfile.TemporaryDirectory(prefix="spot_wav_") as td:
        for sid, _label, st_s, dur_s, _stype, _gtr in SECTIONS_12:
            seg = _slice_array(x_full, sr, st_s, dur_s)
            tw = Path(td) / f"{sid}.wav"
            mp3 = spot_dir / f"{iter_name}_{sid}.mp3"
            sf.write(str(tw), np.clip(seg, -1.0, 1.0), sr, subtype="PCM_24")
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(tw),
                    "-codec:a",
                    "libmp3lame",
                    "-b:a",
                    "192k",
                    str(mp3),
                ],
                check=True,
            )
            written.append(str(mp3))
    return written


def _compute_mix_score_cpu(
    iter_name_dir: str,
    ga: dict[str, Any],
    gc: dict[str, Any],
    wav_path: Path,
    x_full: np.ndarray | None,
    sr: int,
    full_m: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Exact MixScore_v1 formula without re-reading the full WAV."""
    try:
        from mix_alchemist.audit.ml_scorer import ERA_REFS
    except ImportError as exc:
        raise ImportError(
            "Optional module 'mix_alchemist.audit.ml_scorer' is not bundled in this standalone build."
        ) from exc
    from reaper_kit.stems.meter import DEFAULT_FROZEN_DIR, compute_kick_pump_db, load_section_stems

    fs = ga["full_song"]
    s13 = ga["summary_12"]
    am = full_m if full_m is not None else analyze_audio_metrics(wav_path)
    punch_db = float(am["transient_punch_db"])
    lufs = float(fs["integrated_lufs"])
    sub_mono = float(fs["corr_sub_150hz"])
    ms_db = float(fs["ms_ratio_db"])
    clips = int(fs["clipped_samples"]) + int(fs.get("total_section_clips", 0))

    dgtr_vals = [
        abs(v["delta_guitar_rel"])
        for v in ga["stem_drift"].values()
        if v.get("delta_guitar_rel") is not None
    ]
    max_abs_dgtr = round(float(max(dgtr_vals)), 2) if dgtr_vals else 99.0

    def _get_seg(st_s: float, dur_s: float) -> np.ndarray:
        if x_full is not None:
            return _slice_array(x_full, sr, st_s, dur_s)
        return _read_window_from_file(wav_path, st_s, dur_s)

    kp_list = []
    for sid, st_s in [("0640", 400.0), ("1850", 1130.0), ("2345", 1425.0)]:
        stems, _ = load_section_stems(DEFAULT_FROZEN_DIR / sid)
        kp_list.append(compute_kick_pump_db(stems["Kick"], _get_seg(st_s, 25.0), sr=SR))
    kick_pump_db = round(float(np.mean(kp_list)), 2)

    pq_mean = float(s13["mean_audiobox_pq"])
    pq_sub = 100.0 * _clip01((pq_mean - 6.0) / 1.5)

    era_vals: list[float] = []
    with tempfile.TemporaryDirectory(prefix="ms_era_") as td:
        for sid, st_s in [("1850", 1130.0), ("2345", 1425.0)]:
            tw = Path(td) / f"{sid}.wav"
            sf.write(str(tw), _get_seg(st_s, 25.0), SR, subtype="PCM_24")
            for einfo in ERA_REFS.values():
                rp = einfo["path"] if einfo["path"].exists() else einfo["fallback_path"]
                era_vals.append(float(score_audio(tw, ref_path=rp)["score"]))
    era_mean = round(float(np.mean(era_vals)), 2)
    era_sub = _clip01(era_mean / 100.0) * 100.0

    v2_13 = float(s13["mean_v2"])
    v2_sub = 100.0 * _clip01(v2_13 / 60.0)

    punch_sub = 100.0 * _clip01(punch_db / 2.4)
    lufs_err = max(0.0, abs(lufs - (-11.0)) - 0.5)
    lufs_sub = 100.0 * _clip01(1.0 - lufs_err / 2.0)
    dyn_sub = 0.6 * punch_sub + 0.4 * lufs_sub

    mix_score_v1 = round(0.35 * pq_sub + 0.25 * era_sub + 0.25 * v2_sub + 0.15 * dyn_sub, 2)
    floors = {
        "zero_clips": clips == 0,
        "guitar_balance_1p5db": max_abs_dgtr <= 1.5,
        "sub_mono_085": sub_mono >= 0.85,
        "ms_width_m5p5": ms_db >= -5.5,
        "kick_pump_2p5": kick_pump_db <= 2.5,
    }
    return {
        "iteration": iter_name_dir,
        "mix_score_v1": mix_score_v1,
        "all_floors_pass": all(floors.values()),
        "floors": floors,
        "components": {
            "pq_mean": round(pq_mean, 3),
            "pq_sub_35pct": round(pq_sub, 2),
            "era_1850_2345_mean": era_mean,
            "era_sub_25pct": round(era_sub, 2),
            "v2_13_mean": round(v2_13, 2),
            "v2_sub_25pct": round(v2_sub, 2),
            "punch_db": round(punch_db, 2),
            "lufs": round(lufs, 2),
            "dyn_sub_15pct": round(dyn_sub, 2),
        },
        "diagnostics": {
            "tp_dbtp": fs["true_peak_dbtp"],
            "clips": clips,
            "sub_mono_150hz": sub_mono,
            "ms_ratio_db": ms_db,
            "max_abs_dgtr": max_abs_dgtr,
            "kick_pump_db": kick_pump_db,
            "j_song_v2": s13["j_song_v2"],
        },
    }


def _extract_ml_summary(ml_doc: dict[str, Any] | None, gc_sec: dict[str, Any]) -> dict[str, Any]:
    if ml_doc:
        era_dsp = {}
        for ek in ("ref_a", "ref_b", "ref_c"):
            ev = ml_doc.get(f"vs_{ek}") or {}
            if "era_dsp_score" in ev:
                era_dsp[ek] = ev["era_dsp_score"]
        return {"bt_v6": ml_doc.get("ml_score"), "era_dsp": era_dsp}
    return {"bt_v6": gc_sec.get("bt_v6"), "era_dsp": {}}


def _extract_v2_summary(rv2_doc: dict[str, Any] | None, gc_sec: dict[str, Any]) -> dict[str, Any]:
    if rv2_doc:
        return {"score": rv2_doc.get("v2_score"), "gate": rv2_doc.get("gate_status")}
    return {"score": gc_sec.get("v2_score"), "gate": gc_sec.get("gate_status")}


def _parse_msv3_refs(raw_refs: list[str] | tuple[str | Path, ...] | None) -> list[Path]:
    """Normalize optional --msv3-refs (repeatable, space-separated, or comma-separated paths)."""
    if not raw_refs:
        return []
    out: list[Path] = []
    for item in raw_refs:
        for tok in str(item).split(","):
            tok = tok.strip()
            if tok:
                out.append(Path(tok).expanduser().resolve())
    return out


def _prepare_msv3_inputs_cpu(
    orig_path: Path | None,
    ref_paths: list[Path],
    n_frames: int,
    sr: int,
) -> tuple[np.ndarray | None, list[np.ndarray] | None]:
    """Read optional MixScore v3.1 orig/ref stereo buffers on CPU while MPS neural daemon runs."""
    orig_x: np.ndarray | None = None
    if orig_path is not None and orig_path.expanduser().is_file():
        op = orig_path.expanduser().resolve()
        o_arr, o_sr = sf.read(str(op), dtype="float32", always_2d=True)
        if o_arr.shape[1] == 1:
            o_arr = np.repeat(o_arr, 2, axis=1)
        elif o_arr.shape[1] > 2:
            o_arr = o_arr[:, :2]
        if int(o_sr) != int(sr) and len(o_arr) > 1:
            from scipy import signal as sp_sig

            g = math.gcd(int(sr), int(o_sr))
            o_arr = sp_sig.resample_poly(o_arr, int(sr) // g, int(o_sr) // g, axis=0).astype(
                np.float32
            )
        if len(o_arr) > n_frames:
            o_arr = o_arr[:n_frames]
        orig_x = np.ascontiguousarray(o_arr, dtype=np.float32)

    ref_xs: list[np.ndarray] | None = None
    valid_refs = [p for p in ref_paths if p.is_file()]
    if valid_refs:
        ref_xs = []
        for rp in valid_refs:
            ri = sf.info(str(rp))
            rn = min(int(ri.frames), int(round(8.0 * ri.samplerate)))
            rs = max(0, (int(ri.frames) - rn) // 2)
            rx, _ = sf.read(str(rp), start=rs, frames=rn, dtype="float32", always_2d=True)
            if rx.shape[1] == 1:
                rx = np.repeat(rx, 2, axis=1)
            elif rx.shape[1] > 2:
                rx = rx[:, :2]
            ref_xs.append(np.ascontiguousarray(rx, dtype=np.float32))
    return orig_x, ref_xs


def _as_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def extract_key_stems_balance(
    msv3_data: dict[str, Any] | None,
    demucs_sections: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Extract drums-vs-guitars & bass-vs-guitars balance (dB) from MixScore v3.1 or Demucs cache."""
    dg: float | None = None
    bg: float | None = None

    if isinstance(msv3_data, dict):
        diag_c = (msv3_data.get("diagnostics") or {}).get("clarity")
        sources = [
            msv3_data.get("stem_balance_db"),
            diag_c.get("stem_balance_db") if isinstance(diag_c, dict) else None,
            diag_c if isinstance(diag_c, dict) else None,
        ]
        for src in sources:
            if not isinstance(src, dict):
                continue
            if dg is None:
                dg = _as_finite_float(src.get("drums_minus_guitars_db"))
                if dg is None:
                    dg = _as_finite_float(src.get("drums_minus_guitars"))
            if bg is None:
                bg = _as_finite_float(src.get("bass_minus_guitars_db"))
                if bg is None:
                    bg = _as_finite_float(src.get("bass_minus_guitars"))

    if (dg is None or bg is None) and isinstance(demucs_sections, dict) and demucs_sections:
        heavy_keys = [k for k in ("1850", "2345") if isinstance(demucs_sections.get(k), dict)]
        sec_dicts = (
            [demucs_sections[k] for k in heavy_keys]
            if heavy_keys
            else [v for v in demucs_sections.values() if isinstance(v, dict)]
        )
        dg_vals: list[float] = []
        bg_vals: list[float] = []
        for sv in sec_dicts:
            d_v = _as_finite_float(sv.get("drums_lufs"))
            b_v = _as_finite_float(sv.get("bass_lufs"))
            g_v = _as_finite_float(sv.get("guitar_lufs"))
            if d_v is None or g_v is None:
                d_v = _as_finite_float(sv.get("drums_rel"))
                g_v = _as_finite_float(sv.get("guitar_rel"))
            if b_v is None:
                b_v = _as_finite_float(sv.get("bass_rel"))
            if d_v is not None and g_v is not None:
                dg_vals.append(d_v - g_v)
            if b_v is not None and g_v is not None:
                bg_vals.append(b_v - g_v)
        if dg is None and dg_vals:
            dg = float(np.mean(dg_vals))
        if bg is None and bg_vals:
            bg = float(np.mean(bg_vals))

    out: dict[str, float] = {}
    if dg is not None:
        out["drums_minus_guitars"] = round(float(dg), 2)
    if bg is not None:
        out["bass_minus_guitars"] = round(float(bg), 2)
    return out


def _run_msv3_in_memory(
    x_full: np.ndarray,
    sr: int,
    *,
    orig_stereo: np.ndarray | None = None,
    ref_audios: list[np.ndarray] | None = None,
    genre: str = "auto",
    score_mix_v3_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Compute MixScore v3.1 directly from already-loaded float32 `x_full` (zero extra WAV read)."""
    if score_mix_v3_fn is None:
        from mix_alchemist.engine.mix_score_v3 import score_mix_v3

        score_mix_v3_fn = score_mix_v3

    res = score_mix_v3_fn(
        x_full,
        sr=sr,
        genre=genre,
        orig_stereo=orig_stereo,
        ref_audios=ref_audios,
        use_neural=True,
        use_demucs=True,
    )
    return res.to_dict() if hasattr(res, "to_dict") else dict(res)  # type: ignore[arg-type]


def run_full_audit(
    iter_dir: Path,
    wav_path: Path | None,
    iter_name: str,
    *,
    baseline_dir: Path = DEFAULT_BASELINE_DIR,
    out_dir: Path | None = None,
    skip_spotcheck: bool = False,
    reuse_existing: bool = False,
    quiet: bool = False,
    socket_path: str = nc.DEFAULT_SOCKET,
    include_msv3: bool = False,
    msv3_orig: Path | None = None,
    msv3_refs: list[Path] | tuple[Path, ...] | None = None,
    msv3_genre: str = "auto",
    score_mix_v3_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run unified single-pass full-song audit and return summary dict."""
    t0 = time.perf_counter()
    iter_dir = iter_dir.expanduser().resolve()
    out_dir = (out_dir or iter_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline_dir = baseline_dir.expanduser().resolve()

    wav_path = find_master_wav(iter_dir) if wav_path is None else wav_path.expanduser().resolve()

    reused: list[str] = []

    # Check existing artifacts when --reuse-existing is requested
    _gc_path, gc_data = (
        _find_existing_json(out_dir, iter_dir, ["guardrail_metrics_cache.json"])
        if reuse_existing
        else (None, None)
    )
    _ga_path, ga_data = (
        _find_existing_json(out_dir, iter_dir, ["guardrail_audit.json"])
        if reuse_existing
        else (None, None)
    )
    _ia_path, ia_data = (
        _find_existing_json(out_dir, iter_dir, ["integrity_audit_6det.json"])
        if reuse_existing
        else (None, None)
    )
    _ms_path, ms_data = (
        _find_existing_json(out_dir, iter_dir, ["mix_score_v1.json"])
        if reuse_existing
        else (None, None)
    )
    tr_path, tr_data = (
        _find_existing_json(
            out_dir,
            iter_dir,
            [f"translation_audit_{iter_name}.json", f"translation_audit_{iter_dir.name}.json"],
        )
        if reuse_existing
        else (None, None)
    )
    if reuse_existing and tr_data is None:
        cands = sorted(iter_dir.glob("translation_audit_*.json"))
        if cands:
            tr_path = cands[0]
            tr_data = json.loads(tr_path.read_text(encoding="utf-8"))

    ml18_path, ml18_data = (
        _find_existing_json(out_dir, iter_dir, ["ml_score.json", "ml_score_1850.json"])
        if reuse_existing
        else (None, None)
    )
    ml23_path, ml23_data = (
        _find_existing_json(out_dir, iter_dir, ["ml_score_2345.json"])
        if reuse_existing
        else (None, None)
    )
    _v2_18_path, v2_18_data = (
        _find_existing_json(out_dir, iter_dir, ["rating_v2_1850.json"])
        if reuse_existing
        else (None, None)
    )
    _v2_23_path, v2_23_data = (
        _find_existing_json(out_dir, iter_dir, ["rating_v2_2345.json"])
        if reuse_existing
        else (None, None)
    )
    _msv3_path, msv3_data = (
        _find_existing_json(out_dir, iter_dir, ["mix_score_v3.json"])
        if (reuse_existing and include_msv3)
        else (None, None)
    )
    _anom_path, anom_data = (
        _find_existing_json(out_dir, iter_dir, ["full_song_anomalies.json"])
        if reuse_existing
        else (None, None)
    )

    for tag, found in (
        ("guardrail_metrics_cache", gc_data),
        ("guardrail_audit", ga_data),
        ("integrity_audit_6det", ia_data),
        ("mix_score_v1", ms_data),
        ("translation_audit", tr_data),
        ("ml_1850", ml18_data),
        ("ml_2345", ml23_data),
        ("rating_v2_1850", v2_18_data),
        ("rating_v2_2345", v2_23_data),
        ("mix_score_v3", msv3_data),
        ("full_song_anomalies", anom_data),
    ):
        if found is not None:
            reused.append(tag)

    need_wav_read = (
        any(d is None for d in (gc_data, ia_data, tr_data, anom_data))
        or (not skip_spotcheck)
        or (include_msv3 and msv3_data is None)
    )
    x_full: np.ndarray | None = None
    sr = SR
    if need_wav_read:
        x_full, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        if x_full.shape[1] == 1:
            x_full = np.repeat(x_full, 2, axis=1)
        elif x_full.shape[1] > 2:
            x_full = x_full[:, :2]

    full_m: dict[str, Any] | None = None
    spot_mp3s: list[str] = []

    with tempfile.TemporaryDirectory(prefix="full_audit_") as td:
        tdir = Path(td)
        clip_paths: dict[str, Path] = {}
        if gc_data is None and x_full is not None:
            for sid, _lbl, st_s, du_s, _stp, _gtr in SECTIONS_12:
                seg = _slice_array(x_full, sr, st_s, du_s)
                cp = tdir / f"sec_{sid}.wav"
                wavfile.write(cp, sr, np.clip(seg, -1.0, 1.0).astype(np.float32))
                clip_paths[sid] = cp

        _ia_ref_wav = DEFAULT_REF_WAV
        if not _ia_ref_wav.is_file():
            try:
                _ia_ref_wav = find_master_wav(baseline_dir)
            except Exception:
                _ia_ref_wav = DEFAULT_REF_WAV
        anom_json = out_dir / "full_song_anomalies.json"
        if include_msv3:
            import torch as _torch_preload  # noqa: F401  # avoid circular import race with scipy.signal.resample_poly
        with ThreadPoolExecutor(max_workers=6) as cpu_pool:
            fut_ia = (
                cpu_pool.submit(
                    _run_integrity_cpu, x_full, sr, wav_path.stem, _ia_ref_wav, wav_path
                )
                if (ia_data is None and x_full is not None)
                else None
            )
            fut_anom = (
                cpu_pool.submit(
                    _run_full_song_anomalies_cpu,
                    x_full,
                    sr,
                    ref_wav=(_ia_ref_wav if _ia_ref_wav.is_file() else None),
                    mix_wav=wav_path,
                    out_json=anom_json,
                )
                if (anom_data is None and x_full is not None)
                else None
            )
            fut_fullm = (
                cpu_pool.submit(analyze_audio_array, x_full, sr, wav_path.name, str(wav_path))
                if ((gc_data is None or ms_data is None) and x_full is not None)
                else (
                    cpu_pool.submit(analyze_audio_metrics, wav_path)
                    if (gc_data is None or ms_data is None)
                    else None
                )
            )
            fut_trans_cpu = (
                cpu_pool.submit(_prepare_translation_cpu, x_full, sr, iter_name, wav_path, tdir)
                if (tr_data is None and x_full is not None)
                else None
            )
            fut_spot = (
                cpu_pool.submit(
                    _slice_spotcheck_mp3s, x_full, sr, out_dir / "spotcheck_mp3", iter_name
                )
                if (not skip_spotcheck and x_full is not None)
                else None
            )
            fut_sec_metrics = (
                cpu_pool.submit(
                    lambda: {sid: analyze_audio_metrics(cp) for sid, cp in clip_paths.items()}
                )
                if gc_data is None
                else None
            )
            msv3_ref_list = _parse_msv3_refs(
                [str(p) for p in msv3_refs] if msv3_refs is not None else None
            )
            msv3_orig_eff = (
                msv3_orig
                if (msv3_orig is not None and msv3_orig.is_file())
                else (_ia_ref_wav if (_ia_ref_wav is not None and _ia_ref_wav.is_file()) else None)
            )
            fut_msv3_prep = (
                cpu_pool.submit(
                    _prepare_msv3_inputs_cpu, msv3_orig_eff, msv3_ref_list, len(x_full), sr
                )
                if (include_msv3 and msv3_data is None and x_full is not None)
                else None
            )

            # Neural/MPS lane (strictly serialized via neural_client -> daemon or flock)
            if gc_data is None:
                if nc.has_capability("score_combined", socket_path=socket_path):
                    comb_items = [
                        {
                            "id": sid,
                            "path": str(clip_paths[sid]),
                            "section_type": stp,
                            "label": f"{iter_name}_{sid}",
                        }
                        for sid, _lbl, _st, _du, stp, _gtr in SECTIONS_12
                    ]
                    comb = nc.score_combined(
                        items=comb_items,
                        include_audiobox=False,
                        include_rating_v2=True,
                        include_ml=True,
                        include_ml_refs=True,
                        include_ml_ig=["1850", "2345"],
                        demucs_ids=sorted(KEY_DEMUCS_SECTIONS),
                        label=iter_dir.name,
                        multi_section_summary=True,
                        sections_json=SLICE_PLAN,
                        socket_path=socket_path,
                    )
                    ml_by_sid = comb.get("ml_by_id", {})
                    ml18_data = ml_by_sid.get("1850")
                    ml23_data = ml_by_sid.get("2345")
                    rv2_by_sid = comb.get("rating_v2_by_id", {})
                    rv2_res = comb.get("multi_section") or {}
                    demucs_res = comb.get("demucs_results") or {}
                    rv2_sec_map = None
                else:
                    # Reuse key-section ml_scorer outputs (full IG + 3-Era DSP) instead of cold subprocesses!
                    ml_by_sid = {}
                    for sid, _lbl, _st, _du, _stp, _gtr in SECTIONS_12:
                        is_key = sid in ("1850", "2345")
                        res = nc.score_ml(
                            clip_paths[sid],
                            include_ig=is_key,
                            include_refs=True,
                            label=f"{iter_name}_{sid}",
                            socket_path=socket_path,
                        )
                        ml_by_sid[sid] = res
                        if sid == "1850":
                            ml18_data = res
                        elif sid == "2345":
                            ml23_data = res

                    rv2_sections = [
                        (f"{sid}_{lbl.split()[0]}", st_s, du_s, stp)
                        for sid, lbl, st_s, du_s, stp, _ in SECTIONS_12
                    ]
                    rv2_res = nc.score_rating_v2(
                        wav_path,
                        sections=rv2_sections,
                        label=iter_dir.name,
                        multi_section=True,
                        sections_json=SLICE_PLAN,
                        socket_path=socket_path,
                    )
                    rv2_sec_map = rv2_res.get("sections", {})
                    rv2_by_sid = None

                    demucs_items = [
                        {"id": sid, "path": str(clip_paths[sid])}
                        for sid in sorted(KEY_DEMUCS_SECTIONS)
                    ]
                    demucs_res = nc.score_demucs_sections(
                        items=demucs_items, socket_path=socket_path
                    )["results"]

                full_m = (
                    fut_fullm.result() if fut_fullm is not None else analyze_audio_metrics(wav_path)
                )
                sec_m = fut_sec_metrics.result() if fut_sec_metrics is not None else {}

                sec_results: list[dict[str, Any]] = []
                for sid, lbl, st_s, du_s, stp, gtr_bearing in SECTIONS_12:
                    sm = sec_m[sid]
                    mr = ml_by_sid[sid]
                    if rv2_by_sid is not None:
                        r2 = rv2_by_sid.get(sid) or {}
                        v2_score = r2.get("v2_score")
                        ab_pq = (
                            (r2.get("layer3_foundation") or {}).get("audiobox_norm14") or {}
                        ).get("PQ")
                        bt_v7_lcb = ((r2.get("layer3_foundation") or {}).get("bt_v7") or {}).get(
                            "lcb"
                        )
                        gate_status = r2.get("gate_status")
                    else:
                        match_v2: dict[str, Any] = next(
                            (v for k, v in (rv2_sec_map or {}).items() if k.startswith(f"{sid}_")),
                            {},
                        )
                        v2_score = match_v2.get("v2_score")
                        ab_pq = match_v2.get("audiobox_pq")
                        bt_v7_lcb = match_v2.get("bt_v7_lcb")
                        gate_status = match_v2.get("gate_status")
                    sec_results.append(
                        {
                            "id": sid,
                            "label": lbl,
                            "start_s": st_s,
                            "dur_s": du_s,
                            "section_type": stp,
                            "guitar_bearing": gtr_bearing,
                            "lufs": sm["integrated_lufs"],
                            "true_peak_dbtp": sm["true_peak_dbtp"],
                            "sample_peak_dbfs": sm["sample_peak_dbfs"],
                            "clipped_samples": sm["clipped_samples"],
                            "plr_db": sm["plr_db"],
                            "punch_db": sm["transient_punch_db"],
                            "corr_sub_150hz": sm["corr_sub_150hz"],
                            "ms_ratio_db": sm["ms_ratio_db"],
                            "bt_v6": mr.get("ml_score"),
                            "breed_score": mr.get("breed_score"),
                            "hf_sustain_rough": (mr.get("perceptual_dsp") or {}).get(
                                "hf_sustain_rough"
                            ),
                            "v2_score": v2_score,
                            "audiobox_pq": ab_pq,
                            "bt_v7_lcb": bt_v7_lcb,
                            "gate_status": gate_status,
                        }
                    )

                lufs_vals = [r["lufs"] for r in sec_results]
                bt6_vals = [r["bt_v6"] for r in sec_results if r["bt_v6"] is not None]
                v2_vals = [r["v2_score"] for r in sec_results if r["v2_score"] is not None]
                pq_vals = [r["audiobox_pq"] for r in sec_results if r["audiobox_pq"] is not None]

                gc_data = {
                    "iteration": iter_dir.name,
                    "wav_file": str(wav_path),
                    "full_song": {
                        "duration_s": full_m["duration_s"],
                        "integrated_lufs": full_m["integrated_lufs"],
                        "lra_lu": full_m["lra_lu"],
                        "true_peak_dbtp": full_m["true_peak_dbtp"],
                        "clipped_samples": full_m["clipped_samples"],
                        "plr_db": full_m["plr_db"],
                        "corr_sub_150hz": full_m["corr_sub_150hz"],
                        "ms_ratio_db": full_m["ms_ratio_db"],
                        "dynamic_arc_db": round(max(lufs_vals) - min(lufs_vals), 2),
                        "total_section_clips": sum(r["clipped_samples"] for r in sec_results),
                    },
                    "summary_12": {
                        "mean_bt_v6": round(float(np.mean(bt6_vals)), 3) if bt6_vals else None,
                        "mean_v2": round(float(np.mean(v2_vals)), 2) if v2_vals else None,
                        "j_song_v2": rv2_res.get("j_song"),
                        "mean_audiobox_pq": round(float(np.mean(pq_vals)), 3) if pq_vals else None,
                        "min_audiobox_pq": round(float(np.min(pq_vals)), 3) if pq_vals else None,
                    },
                    "sections": sec_results,
                    "demucs_sections": demucs_res,
                    "bus_gains": compute_bus_gains(iter_dir / "recipe.json"),
                }

            if tr_data is None and fut_trans_cpu is not None:
                trans_cpu = fut_trans_cpu.result()
                ab_res = nc.score_audiobox_batch(
                    items=trans_cpu["ab_items"], socket_path=socket_path
                )
                tr_data = _finalize_translation_payload(
                    trans_cpu, ab_res["by_path"], iter_name, time.perf_counter() - t0
                )

            if include_msv3 and msv3_data is None and x_full is not None:
                orig_x3, ref_xs3 = (
                    fut_msv3_prep.result() if fut_msv3_prep is not None else (None, None)
                )
                msv3_data = _run_msv3_in_memory(
                    x_full,
                    sr,
                    orig_stereo=orig_x3,
                    ref_audios=ref_xs3,
                    genre=msv3_genre,
                    score_mix_v3_fn=score_mix_v3_fn,
                )

            if fut_ia is not None:
                ia_data = fut_ia.result()
            if fut_anom is not None:
                anom_data = fut_anom.result()
            if fut_fullm is not None and full_m is None:
                full_m = fut_fullm.result()
            if fut_spot is not None:
                spot_mp3s = fut_spot.result()

    if ga_data is None:
        base_cache = json.loads(
            (baseline_dir / "guardrail_metrics_cache.json").read_text(encoding="utf-8")
        )
        ga_data = compare_against_baseline(base_cache, gc_data)

    if ms_data is None:
        ms_data = _compute_mix_score_cpu(
            iter_dir.name, ga_data, gc_data, wav_path, x_full, sr, full_m=full_m
        )

    # Write all standard JSON outputs to out_dir (never mutates iter_dir when out_dir != iter_dir)
    (out_dir / "guardrail_metrics_cache.json").write_text(
        json.dumps(gc_data, indent=2), encoding="utf-8"
    )
    (out_dir / "guardrail_audit.json").write_text(json.dumps(ga_data, indent=2), encoding="utf-8")
    (out_dir / "integrity_audit_6det.json").write_text(
        json.dumps(ia_data, indent=2), encoding="utf-8"
    )
    (out_dir / "mix_score_v1.json").write_text(json.dumps(ms_data, indent=2), encoding="utf-8")
    (out_dir / f"translation_audit_{iter_name}.json").write_text(
        json.dumps(tr_data, indent=2), encoding="utf-8"
    )
    if ml18_data is not None and not (
        reuse_existing and out_dir != iter_dir and ml18_path is not None
    ):
        (out_dir / "ml_score.json").write_text(json.dumps(ml18_data, indent=2), encoding="utf-8")
    if ml23_data is not None and not (
        reuse_existing and out_dir != iter_dir and ml23_path is not None
    ):
        (out_dir / "ml_score_2345.json").write_text(
            json.dumps(ml23_data, indent=2), encoding="utf-8"
        )
    if msv3_data is not None:
        (out_dir / "mix_score_v3.json").write_text(
            json.dumps(msv3_data, indent=2), encoding="utf-8"
        )

    sec_by_id = {s["id"]: s for s in gc_data.get("sections", [])}
    tr_iters = (tr_data or {}).get("iterations", {})
    tr_entry = tr_iters.get(iter_name) or (next(iter(tr_iters.values()), {}) if tr_iters else {})
    key_stems = extract_key_stems_balance(msv3_data, (gc_data or {}).get("demucs_sections"))
    elapsed_s = round(time.perf_counter() - t0, 2)

    _anom_counts = (anom_data or {}).get("counts") or {}
    _anom_crit = (anom_data or {}).get("critical_counts") or {}
    _anom_stats = (anom_data or {}).get("summary_stats") or {}
    anom_summary = (
        {
            "status": anom_data.get("status"),
            "total_events": sum(int(v) for v in _anom_counts.values()),
            "critical_events": sum(int(v) for v in _anom_crit.values()),
            "side_collapsed_total_s": float(_anom_stats.get("side_collapsed_total_s", 0.0)),
            "counts": _anom_counts,
            "critical_counts": _anom_crit,
        }
        if anom_data is not None
        else None
    )

    assert ia_data is not None
    summary = {
        "elapsed_s": elapsed_s,
        "iteration": iter_dir.name,
        "iter_name": iter_name,
        "wav_file": str(wav_path),
        "reused_artifacts": reused,
        "integrity_6det": {
            "total_flags": ia_data["total_flags"],
            "critical_flags": ia_data["critical_flags"],
            "counts_by_detector": ia_data["counts_by_detector"],
        },
        **({"full_song_anomalies": anom_summary} if anom_summary is not None else {}),
        "guardrail_status": ga_data["guardrail_status"],
        "guardrail_vetoes": ga_data["vetoes"],
        "mix_score_v1": ms_data,
        "ml_1850": _extract_ml_summary(ml18_data, sec_by_id.get("1850", {})),
        "ml_2345": _extract_ml_summary(ml23_data, sec_by_id.get("2345", {})),
        "v2_1850": _extract_v2_summary(v2_18_data, sec_by_id.get("1850", {})),
        "v2_2345": _extract_v2_summary(v2_23_data, sec_by_id.get("2345", {})),
        f"translation_4sys_{iter_name}": tr_entry.get("audiobox_pq_1850"),
        f"translation_detail_{iter_name}": {
            k: tr_entry.get(k)
            for k in ("phone_mono", "car_cabin", "earbuds_harman")
            if k in tr_entry
        },
        "key_stems": key_stems,
        "stem_balance_db": dict(key_stems),
        "spotcheck_mp3_count": len(spot_mp3s),
        **({"mix_score_v3": msv3_data} if msv3_data is not None else {}),
    }
    summary_path = out_dir / f"{iter_name}_full_audit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _print_summary(summary, out_dir, summary_path, quiet=quiet)
    return summary


def _print_summary(
    summary: dict[str, Any], out_dir: Path, summary_path: Path, *, quiet: bool = False
) -> None:
    ms = summary["mix_score_v1"]
    c = ms["components"]
    d = ms["diagnostics"]
    ig = summary["integrity_6det"]
    tr4 = summary.get(f"translation_4sys_{summary['iter_name']}") or {}
    floors_ok = sum(1 for v in ms["floors"].values() if v)
    floors_tot = len(ms["floors"])
    msv3 = summary.get("mix_score_v3")
    anom = summary.get("full_song_anomalies")
    if quiet:
        msv3_s = (
            f" MSv3={float(msv3['mix_score_v3']):.2f}"
            if isinstance(msv3, dict) and msv3.get("mix_score_v3") is not None
            else ""
        )
        anom_s = (
            f" Anom={anom['status']}({anom['critical_events']}c)" if isinstance(anom, dict) else ""
        )
        print(
            f"[{summary['iter_name']}] MixScore={ms['mix_score_v1']:.2f}{msv3_s} Floors={floors_ok}/{floors_tot} "
            f"Guard={summary['guardrail_status']} Int={ig['total_flags']}/{ig['critical_flags']}c{anom_s} "
            f"PQ={c['pq_mean']:.3f} Era={c['era_1850_2345_mean']:.2f} v2={c['v2_13_mean']:.2f} "
            f"({summary['elapsed_s']:.2f}s) -> {summary_path}"
        )
        return

    lines = [
        f"=== FULL AUDIT: {summary['iter_name']} ({summary['iteration']}) [{summary['elapsed_s']:.2f}s] ===",
        f"MixScore_v1={ms['mix_score_v1']:.2f} | Floors={floors_ok}/{floors_tot} ({'PASS' if ms['all_floors_pass'] else 'FAIL'}) | Guardrail={summary['guardrail_status']} (vetoes={len(summary['guardrail_vetoes'])})",
        f"Components : PQ={c['pq_mean']:.3f} | Era={c['era_1850_2345_mean']:.2f} | v2_13={c['v2_13_mean']:.2f} (J={d['j_song_v2']:.2f}) | Punch={c['punch_db']:.2f} | LUFS={c['lufs']:.2f}",
        f"Diagnostics: TP={d['tp_dbtp']:+.2f} dBTP | Clips={d['clips']} | Sub={d['sub_mono_150hz']:.3f} | M/S={d['ms_ratio_db']:+.2f} | dGtrMax={d['max_abs_dgtr']:.2f} | KP3={d['kick_pump_db']:.2f}",
        f"Integrity  : total={ig['total_flags']} | critical={ig['critical_flags']} | counts={ig['counts_by_detector']}",
        *(
            [
                f"Anomalies  : status={anom['status']} | total={anom['total_events']} | critical={anom['critical_events']} | side_collapse={anom['side_collapsed_total_s']:.1f}s | counts={anom['counts']}"
            ]
            if isinstance(anom, dict)
            else []
        ),
        f"Key Secs   : v2={summary['v2_1850'].get('score')}/{summary['v2_2345'].get('score')} | bt_v6={summary['ml_1850'].get('bt_v6')}/{summary['ml_2345'].get('bt_v6')}",
        f"Translation: ConsMean={tr4.get('consumer_mean_delta_pq')} | Worst={tr4.get('consumer_worst_delta_pq')} ({tr4.get('worst_system')})",
        *(
            [
                f"MixScore_v3: {float(msv3['mix_score_v3']):.2f} (genre={msv3.get('genre_used')}, S_saf={msv3.get('s_safety')}, S_int={msv3.get('s_integrity')}, stems={summary.get('key_stems')}, pillars={msv3.get('pillars')})"
            ]
            if isinstance(msv3, dict) and msv3.get("mix_score_v3") is not None
            else []
        ),
        f"Reused ({len(summary['reused_artifacts'])}): {summary['reused_artifacts']} | SpotcheckMP3={summary['spotcheck_mp3_count']}",
        f"Outputs    : {out_dir} (summary: {summary_path.name})",
    ]
    print("\n".join(lines[:15]), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified single-pass full-song audit harness")
    ap.add_argument(
        "--iter-dir", required=True, help="Iteration directory (reads recipe/caches from here)"
    )
    ap.add_argument(
        "--wav",
        default=None,
        help="Full-song master WAV path (defaults to renders/*.wav in --iter-dir)",
    )
    ap.add_argument("--iter-name", required=True, help="Short iteration label (e.g. example_iter)")
    ap.add_argument(
        "--baseline",
        default=str(DEFAULT_BASELINE_DIR),
        help="Baseline iteration dir for guardrail diff",
    )
    ap.add_argument(
        "--out-dir", default=None, help="Optional output directory (defaults to --iter-dir)"
    )
    ap.add_argument(
        "--skip-spotcheck", action="store_true", help="Skip 13-section MP3 spotcheck slicing"
    )
    ap.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Reuse existing JSON artifacts/caches without recomputing",
    )
    ap.add_argument("--quiet", action="store_true", help="Print single-line compact summary")
    ap.add_argument("--socket", default=nc.DEFAULT_SOCKET, help="Neural daemon Unix socket path")
    ap.add_argument(
        "--include-msv3",
        action="store_true",
        help="Compute MixScore v3.1 in the same single-WAV-read pass",
    )
    ap.add_argument(
        "--msv3-orig",
        default=None,
        help="Optional original WAV path for MixScore v3.1 delta integrity",
    )
    ap.add_argument(
        "--msv3-refs",
        nargs="+",
        action="extend",
        default=None,
        help="Optional reference WAV path(s) for MixScore v3.1",
    )
    ap.add_argument(
        "--msv3-genre", default="auto", help="Genre corridor for MixScore v3.1 (default: auto)"
    )
    args = ap.parse_args()

    run_full_audit(
        Path(args.iter_dir),
        Path(args.wav) if args.wav else None,
        args.iter_name,
        baseline_dir=Path(args.baseline),
        out_dir=Path(args.out_dir) if args.out_dir else None,
        skip_spotcheck=args.skip_spotcheck,
        reuse_existing=args.reuse_existing,
        quiet=args.quiet,
        socket_path=args.socket,
        include_msv3=bool(args.include_msv3),
        msv3_orig=Path(args.msv3_orig) if args.msv3_orig else None,
        msv3_refs=_parse_msv3_refs(args.msv3_refs) or None,
        msv3_genre=str(args.msv3_genre),
    )


if __name__ == "__main__":
    main()
