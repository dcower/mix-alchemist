#!/usr/bin/env python3
"""100%-Coverage Full-Song Audio Integrity Auditor (Zero Hardcoded Timestamps).

Compares ANY full-length mixed/mastered WAV against an unprocessed reference WAV
across 100% of its duration using 6 strictly general, zero-hardcoded physical signal-processing detectors:

  1. `seam_discontinuity`    — Abrupt gain steps (|dG/dt|) or M/S shocks not backed by a real transition in orig.
  2. `phase_vdip_hole`       — 1-6s V-shaped destructive phase-cancellation / comb-filter holes where mix RMS,
                               mix peak, AND mix-vs-orig gain drop symmetrically while orig stays steady.
  3. `sub_ceiling_clipping`  — Sub-ceiling & upstream clipping/crackle walls: near-peak sample pile-up (even at
                               -2.9..-5 dBFS!), consecutive flat-top plateaus, crest collapse (dCF), & >7 kHz bursts.
  4. `bass_saturation`       — Bass-dominant upper-mid harmonic fuzz + 2nd-derivative knee sharpening, AND severe
                               low-end/low-mid blowout with stereo M/S collapse.
  5. `quiet_instability`     — Abnormal 50ms/250ms (mix - orig) gain swings, weird ducking, M/S pumping, and
                               ambient-floor collapse inside all quiet passages (orig < -34 dB).
  6. `asymmetric_lr_crackle` — Per-channel L/R independent crackle & asymmetric pinning: single-channel >8 kHz
                               impulsive d² bursts, single-channel near-peak pinning, and same-channel L/R skew.

Usage (always via uv + project venv):
  python -m mix_alchemist.audit.full_song_integrity_audit --wav path/to/mix.wav --ref path/to/baseline.wav [--out report.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from mix_alchemist.audit.integrity_core import (
    compute_crossband_5ms_envelopes,
    detect_crossband_delta_seams_from_envelopes,
    detect_standalone_micro_clicks,
)
from mix_alchemist.audit.integrity_detectors import (
    DETECTOR_NAMES,
    SR_DEFAULT,
    _b25_ch_stats,
    _compute_1s_and_d2k_stats,
    _compute_d3_block_max_25ms,
    _frame_stats_all,
    _make_filters,
    _stream_band_power_1s,
    _stream_hi7k_stats_1s,
    _stream_hi8k_d2_stats,
    evaluate_integrity_detectors,
    fmt_mmss,
)

DEFAULT_REF_WAV: Path | None = None
DEFAULT_OUT_JSON = Path("integrity_audit.json")
DEFAULT_REF_CACHE_DIR = Path.home() / ".cache" / "mix_alchemist" / "integrity_ref"
REF_CACHE_VERSION = 2

__all__ = [
    "DEFAULT_OUT_JSON",
    "DEFAULT_REF_CACHE_DIR",
    "DEFAULT_REF_WAV",
    "DETECTOR_NAMES",
    "REF_CACHE_VERSION",
    "SR_DEFAULT",
    "audit_audio_integrity",
    "compute_crossband_5ms_envelopes",
    "detect_crossband_delta_seams_from_envelopes",
    "detect_standalone_micro_clicks",
    "evaluate_integrity_detectors",
    "fmt_mmss",
    "load_or_build_reference_context",
    "precompute_reference_context",
]


def precompute_reference_context(orig_audio: np.ndarray, sr: int = SR_DEFAULT) -> dict[str, Any]:
    """Precompute multi-scale reference features on the unprocessed WAV once (reused across all candidates)."""
    x0 = np.asarray(orig_audio, dtype=np.float32)
    if x0.ndim == 1:
        x0 = np.stack([x0, x0], axis=1)
    flts = _make_filters(sr)

    hop25 = max(1, int(round(0.25 * sr)))
    n25 = len(x0) // hop25
    n1 = len(x0) // sr
    x0_trim = x0[: n1 * sr]
    x0_h8 = x0[: n25 * hop25]

    with ThreadPoolExecutor(max_workers=8) as ex:
        f_lo = ex.submit(_stream_band_power_1s, flts["lo"], x0_trim, n1, sr)
        f_bm = ex.submit(_stream_band_power_1s, flts["bm"], x0_trim, n1, sr)
        f_um = ex.submit(_stream_band_power_1s, flts["um"], x0_trim, n1, sr)
        f_h7 = ex.submit(_stream_hi7k_stats_1s, flts["hi7k"], x0_trim, n1, sr)
        f_h8 = ex.submit(_stream_hi8k_d2_stats, flts["hi8k"], x0_h8, n25, hop25)
        f_4b = ex.submit(compute_crossband_5ms_envelopes, x0, sr)
        f_d3 = ex.submit(_compute_d3_block_max_25ms, x0, sr)

        (r0_25, pk0_25, ms0_25), (r0_05, _, _), (r0_1s, pk0_1s, ms0_1s) = _frame_stats_all(x0, sr)
        st1 = _compute_1s_and_d2k_stats(x0, n1, sr)
        rms0_25_ch, _ = _b25_ch_stats(x0, n25, hop25)

        p_lo0 = f_lo.result()
        p_bm0 = f_bm.result()
        p_um0 = f_um.result()
        hi0_p999, hi0_rms = f_h7.result()
        hd2_max0_25, hd2_rms0_25 = f_h8.result()
        b4_0_5ms, rms0_5ms = f_4b.result()
        d3_max0_25ms = f_d3.result()

    p_tot0 = st1["p_tot"]
    hi0_cf = 20.0 * np.log10(np.maximum(hi0_p999, 1e-12) / hi0_rms)

    return {
        "sr": sr,
        "duration_s": round(len(x0) / sr, 2),
        "n_samples": len(x0),
        "filters": flts,
        "r0_25": r0_25,
        "pk0_25": pk0_25,
        "ms0_25": ms0_25,
        "r0_05": r0_05,
        "r0_1s": r0_1s,
        "pk0_1s": pk0_1s,
        "ms0_1s": ms0_1s,
        "cf0_1s": pk0_1s - r0_1s,
        "p_tot0": p_tot0,
        "p_lo0": p_lo0,
        "p_bm0": p_bm0,
        "p_um0": p_um0,
        "bass_share0": p_lo0 / np.maximum(p_tot0, 1e-12),
        "hi0_cf": hi0_cf,
        "nr95_0": st1["nr95"],
        "fl2_0": st1["fl2"],
        "k_d2_0": st1["k_d2"],
        "rms0_25_ch": rms0_25_ch,
        "hd2_max0_25": hd2_max0_25,
        "hd2_rms0_25": hd2_rms0_25,
        "rms0_1s_ch": st1["rms1_ch_db"],
        "nr92_0_ch": st1["nr92_ch"],
        "b4_0_5ms": b4_0_5ms,
        "rms0_5ms": rms0_5ms,
        "d3_max0_25ms": d3_max0_25ms,
    }


_REF_CTX_ARRAY_KEYS = (
    "r0_25",
    "pk0_25",
    "ms0_25",
    "r0_05",
    "r0_1s",
    "pk0_1s",
    "ms0_1s",
    "cf0_1s",
    "p_tot0",
    "p_lo0",
    "p_bm0",
    "p_um0",
    "bass_share0",
    "hi0_cf",
    "nr95_0",
    "fl2_0",
    "k_d2_0",
    "rms0_25_ch",
    "hd2_max0_25",
    "hd2_rms0_25",
    "rms0_1s_ch",
    "nr92_0_ch",
    "b4_0_5ms",
    "rms0_5ms",
    "d3_max0_25ms",
)
_REF_CTX_FILTER_KEYS = ("lo", "bm", "um", "hi7k", "hi8k")


def load_or_build_reference_context(
    ref_wav: Path,
    sr: int = SR_DEFAULT,
    cache_dir: Path = DEFAULT_REF_CACHE_DIR,
) -> dict[str, Any]:
    """Load precomputed reference context from atomic `.npz` cache, or build and persist it."""
    ref_path = Path(ref_wav).expanduser().resolve()
    st = ref_path.stat()
    file_size = int(st.st_size)
    mtime_ns = int(st.st_mtime_ns)
    key_str = f"{ref_path}|{file_size}|{mtime_ns}|{int(sr)}|v{REF_CACHE_VERSION}"
    digest = hashlib.blake2b(key_str.encode("utf-8"), digest_size=16).hexdigest()
    cache_path = Path(cache_dir) / f"{ref_path.stem}_sr{int(sr)}_v{REF_CACHE_VERSION}_{digest}.npz"

    if cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as npz:
                meta_ok = (
                    str(npz["meta_ref_path"].item()) == str(ref_path)
                    and int(npz["meta_file_size"].item()) == file_size
                    and int(npz["meta_mtime_ns"].item()) == mtime_ns
                    and int(npz["meta_sr"].item()) == int(sr)
                    and int(npz["meta_cache_ver"].item()) == REF_CACHE_VERSION
                )
                if meta_ok:
                    flts = {fk: np.array(npz[f"flt_{fk}"]) for fk in _REF_CTX_FILTER_KEYS}
                    ctx: dict[str, Any] = {
                        "sr": int(npz["meta_sr"].item()),
                        "duration_s": float(npz["meta_duration_s"].item()),
                        "n_samples": int(npz["meta_n_samples"].item()),
                        "filters": flts,
                    }
                    for ak in _REF_CTX_ARRAY_KEYS:
                        ctx[ak] = np.array(npz[ak])
                    return ctx
        except Exception:
            pass

    x0, sr0 = sf.read(str(ref_path), dtype="float32", always_2d=True)
    if sr0 != sr:
        raise RuntimeError(f"Sample rate mismatch vs {ref_path.name}: {sr} != {sr0}")
    ctx = precompute_reference_context(x0, sr=sr)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    save_dict: dict[str, Any] = {
        "meta_ref_path": np.array(str(ref_path)),
        "meta_file_size": np.array(file_size, dtype=np.int64),
        "meta_mtime_ns": np.array(mtime_ns, dtype=np.int64),
        "meta_sr": np.array(int(sr), dtype=np.int64),
        "meta_cache_ver": np.array(REF_CACHE_VERSION, dtype=np.int64),
        "meta_duration_s": np.array(float(ctx["duration_s"]), dtype=np.float64),
        "meta_n_samples": np.array(int(ctx["n_samples"]), dtype=np.int64),
    }
    for fk in _REF_CTX_FILTER_KEYS:
        save_dict[f"flt_{fk}"] = ctx["filters"][fk]
    for ak in _REF_CTX_ARRAY_KEYS:
        save_dict[ak] = ctx[ak]

    try:
        with open(tmp_path, "wb") as f:
            np.savez(f, **save_dict)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, cache_path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass
    return ctx


def audit_audio_integrity(
    mix_audio: np.ndarray,
    orig_audio: np.ndarray | None = None,
    sr: int = SR_DEFAULT,
    orig_ctx: dict[str, Any] | None = None,
    label: str = "mix",
    orig_wav_path: str | Path | None = None,
    mix_wav_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run all 6 physical full-song integrity detectors across 100% of `mix_audio` vs `orig_audio`/`orig_ctx`."""
    t0 = time.perf_counter()
    x = np.asarray(mix_audio, dtype=np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)

    x0: np.ndarray | None = None
    if orig_audio is not None:
        x0 = np.asarray(orig_audio, dtype=np.float32)
        if x0.ndim == 1:
            x0 = np.stack([x0, x0], axis=1)

    if orig_ctx is not None:
        ctx = orig_ctx
    elif x0 is not None:
        ctx = precompute_reference_context(x0, sr=sr)
    elif orig_wav_path is not None:
        ctx = load_or_build_reference_context(Path(orig_wav_path), sr=sr)
    else:
        raise ValueError("audit_audio_integrity requires orig_audio, orig_ctx, or orig_wav_path")

    n_ref = len(x0) if x0 is not None else int(ctx["n_samples"])
    n_samp = min(len(x), n_ref)
    x = x[:n_samp]
    dur_s = round(n_samp / sr, 2)

    def _zero_flag_result() -> dict[str, Any]:
        return {
            "label": label,
            "duration_s": dur_s,
            "sr": sr,
            "coverage_pct": 100.0,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "total_flags": 0,
            "critical_flags": 0,
            "high_flags": 0,
            "counts_by_detector": dict.fromkeys(DETECTOR_NAMES, 0),
            "flags": [],
        }

    # Exact identity short-circuit: self-comparison MUST always produce 0 flags
    if mix_wav_path is not None and orig_wav_path is not None:
        try:
            if (
                Path(mix_wav_path).expanduser().resolve()
                == Path(orig_wav_path).expanduser().resolve()
            ):
                return _zero_flag_result()
        except Exception:
            pass
    if (
        x0 is not None
        and x.shape == x0[:n_samp].shape
        and np.max(np.abs(x[: min(sr, n_samp)] - x0[: min(sr, n_samp)])) == 0.0
    ) and np.array_equal(x, x0[:n_samp]):
        return _zero_flag_result()

    flags = evaluate_integrity_detectors(x, ctx, sr=sr)
    counts = dict.fromkeys(DETECTOR_NAMES, 0)
    for f in flags:
        counts[f["detector"]] += 1

    return {
        "label": label,
        "duration_s": dur_s,
        "sr": sr,
        "coverage_pct": 100.0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "total_flags": len(flags),
        "critical_flags": sum(1 for f in flags if f["severity"] == "critical"),
        "high_flags": sum(1 for f in flags if f["severity"] == "high"),
        "counts_by_detector": counts,
        "flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="100%-Coverage Full-Song Audio Integrity Auditor")
    ap.add_argument("--wav", type=Path, required=True, help="Full-song WAV to audit against --ref")
    ap.add_argument("--ref", type=Path, required=True, help="Reference unprocessed WAV (baseline)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON, help="Output JSON report path")
    args = ap.parse_args()

    x, sr1 = sf.read(str(args.wav), dtype="float32", always_2d=True)
    orig_ctx = load_or_build_reference_context(args.ref, sr=sr1)
    res = audit_audio_integrity(
        x,
        None,
        sr=sr1,
        orig_ctx=orig_ctx,
        label=args.wav.stem,
        orig_wav_path=args.ref,
        mix_wav_path=args.wav,
    )
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
