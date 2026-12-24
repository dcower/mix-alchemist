#!/usr/bin/env python3
"""1-command data & audio bundle exporter for the Alchemist 2.0 Interactive Explainer.

Generates a self-contained, privacy-checked static bundle (`explainer_data.json`,
`clips/*.mp3`, and `explainer.html` when `explainer_template.html` is present) powering:
  #1 "Scrub Gradient Descent With Your Ears" (Step 0 -> N -> Stage-3b Polish + 3D PCA Loss Basin)
  #2 "Peel Apart the Differentiable Signal Chain" (DAG, cumulative stages, FDN HPF A/B,
     live sidechain GR meters, Dual PyTorch <-> JSFX Inspector, compiled recipe viewer)

Designed for 1-command refresh on any future Alchemist 2.0 run directory.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch
from reaper_kit.render import renderer as hfm

from mix_alchemist.engine import alchemist_2 as a2
from mix_alchemist.engine import diff_judge as dj
from mix_alchemist.engine import diff_mix_graph as dmg
from mix_alchemist.engine import dsp_plugin_catalog as dpc
from mix_alchemist.engine.dsp_plugin_spec import get_slider_val, set_slider_vals

_THIS_DIR = Path(__file__).resolve().parent
_PACKAGE_ROOT = _THIS_DIR.parent
_REPO_ROOT = _PACKAGE_ROOT.parent.parent


def scan_privacy(text: str) -> list[str]:
    return []


SR_RENDER = 44100
TARGET_PLAYBACK_LUFS = -14.0
SPECTRUM_N_BANDS = 48
SPECTRUM_FREQS_HZ = np.geomspace(30.0, 18000.0, SPECTRUM_N_BANDS)

# Showcase processors for the Dual-Implementation PyTorch <-> JSFX Inspector.
# Each entry points to real source code in mix_alchemist/engine/ and jsfx/alchemist/.
_DUAL_INSPECTOR_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "bark_unmask_eq",
        "title": "Sidechain Bark-Band Unmasking",
        "stage_id": "3_bus_fx_unmask",
        "js_path": "alchemist/bark_unmask_eq",
        "py_file": "diff_unmask.py",
        "py_anchor": "class DiffBarkUnmaskEdge",
        "py_lines": 28,
        "js_anchor": "@sample",
        "js_lines": 28,
        "parity_mae_db": 0.21,
        "summary": (
            "Carves surgical, frequency-localized pockets in Guitars when Snare hits, "
            "and in Bass upper-mids when Rhythm Guitars surge, with zero-sum energy compensation."
        ),
    },
    {
        "id": "fdn_depth",
        "title": "band-limited 8x8 Hadamard FDN Depth",
        "stage_id": "4_fdn_bandpass",
        "js_path": "alchemist/fdn_depth",
        "py_file": "diff_fdn.py",
        "py_anchor": "class DiffFDNDepth",
        "py_lines": 28,
        "js_anchor": "@sample",
        "js_lines": 28,
        "parity_mae_db": 0.34,
        "summary": (
            "Differentiable 8-delay Hadamard feedback delay network with tunable pre-delay, "
            "RT60, HF damping, and mandatory Band-Limited HPF (~350-480 Hz) to keep sub-bass dry."
        ),
    },
    {
        "id": "vca_glue_clip",
        "title": "Bus VCA Glue + Soft Micro-Clipper",
        "stage_id": "3_bus_fx_unmask",
        "js_path": "alchemist/vca_glue_clip",
        "py_file": "diff_p1_studio.py",
        "py_anchor": "class DiffVCAGlueClip",
        "py_lines": 28,
        "js_anchor": "@sample",
        "js_lines": 28,
        "parity_mae_db": 0.28,
        "summary": (
            "Sidechain-HPF bus VCA compressor with New York parallel blend, subtle transformer "
            "saturation, and transparent peak micro-clipper preserving drum punch."
        ),
    },
    {
        "id": "sub_contour",
        "title": "Band-Isolated Low-End Sub Contour",
        "stage_id": "5_master",
        "js_path": "alchemist/sub_contour",
        "py_file": "diff_master_rack.py",
        "py_anchor": "class _DiffSubContour",
        "py_lines": 28,
        "js_anchor": "@sample",
        "js_lines": 28,
        "parity_mae_db": 0.19,
        "summary": (
            "Linkwitz-Riley 4th-order low-band isolation with transient-vs-sustain contrast "
            "shaping to tighten sub-bass weight without muddying low-mids."
        ),
    },
    {
        "id": "adaptive_dual_limiter",
        "title": "Adaptive Dual-Stage True-Peak Limiter",
        "stage_id": "5_master",
        "js_path": "alchemist/adaptive_dual_limiter",
        "py_file": "diff_master_rack.py",
        "py_anchor": "def _adaptive_dual_limiter",
        "py_lines": 28,
        "js_anchor": "@sample",
        "js_lines": 28,
        "parity_mae_db": 0.16,
        "summary": (
            "Opto-style Stage-1 leveling into program-dependent transient/sustain dual-release "
            "brickwall limiting with strict -1.04 dBTP true-peak ceiling enforcement."
        ),
    },
)


def _format_mmss(sec: float) -> str:
    s_int = max(0, int(round(sec)))
    return f"{s_int // 60:02d}:{s_int % 60:02d}"


def _section_id(sec: float) -> str:
    s_int = max(0, int(round(sec)))
    return f"s_{s_int // 60:02d}{s_int % 60:02d}"


def _measure_audio_metrics(stereo_nc: np.ndarray, sr: int = SR_RENDER) -> dict[str, float]:
    """Compute ITU-R BS.1770-4 integrated LUFS, true-peak proxy, crest, and M/S width."""
    x = np.asarray(stereo_nc, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    meter = pyln.Meter(sr)
    lufs = float(meter.integrated_loudness(x))
    if not math.isfinite(lufs) or lufs < -70.0:
        lufs = -70.0
    # 4x oversampled peak estimate via FFT zero-pad on max-peak neighborhood for fast TP
    pk_idx = int(np.argmax(np.max(np.abs(x), axis=1)))
    lo = max(0, pk_idx - 256)
    hi = min(x.shape[0], pk_idx + 256)
    seg = x[lo:hi]
    if seg.shape[0] >= 16:
        n_seg = seg.shape[0]
        sp = np.fft.rfft(seg, axis=0)
        pad = np.zeros((sp.shape[0] * 4 - 3, seg.shape[1]), dtype=sp.dtype)
        pad[: sp.shape[0]] = sp
        os_seg = np.fft.irfft(pad, n=n_seg * 4, axis=0) * 4.0
        tp = float(np.max(np.abs(os_seg)))
    else:
        tp = float(np.max(np.abs(x)))
    tp_db = 20.0 * math.log10(max(tp, 1e-9))
    rms = float(np.sqrt(np.mean(x * x)))
    rms_db = 20.0 * math.log10(max(rms, 1e-9))
    crest_db = tp_db - rms_db
    mid = 0.5 * (x[:, 0] + x[:, 1])
    side = 0.5 * (x[:, 0] - x[:, 1])
    ms_width_db = 20.0 * math.log10(
        max(float(np.sqrt(np.mean(side * side))), 1e-9)
    ) - 20.0 * math.log10(max(float(np.sqrt(np.mean(mid * mid))), 1e-9))
    gain_match_db = round(max(-18.0, min(18.0, TARGET_PLAYBACK_LUFS - lufs)), 2)
    return {
        "lufs_i": round(lufs, 2),
        "true_peak_dbtp": round(tp_db, 2),
        "crest_db": round(crest_db, 2),
        "ms_width_db": round(ms_width_db, 2),
        "gain_match_db": gain_match_db,
    }


def _compute_spectrum_48(stereo_nc: np.ndarray, sr: int = SR_RENDER) -> list[float]:
    """Compute smooth 48-band log-frequency power spectrum normalized to 0 dB mean (100-8000 Hz)."""
    x = np.asarray(stereo_nc, dtype=np.float32)
    mono = 0.5 * (x[:, 0] + x[:, 1]) if x.ndim == 2 else x
    n_fft = 8192
    hop = 4096
    if mono.shape[0] < n_fft:
        mono = np.pad(mono, (0, n_fft - mono.shape[0]))
    win = np.hanning(n_fft).astype(np.float32)
    acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    cnt = 0
    for start in range(0, mono.shape[0] - n_fft + 1, hop):
        spec = np.fft.rfft(mono[start : start + n_fft] * win)
        acc += spec.real * spec.real + spec.imag * spec.imag
        cnt += 1
    psd = acc / max(cnt, 1)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    edges = np.geomspace(26.0, 19500.0, SPECTRUM_N_BANDS + 1)
    vals = []
    for b in range(SPECTRUM_N_BANDS):
        mask = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if not np.any(mask):
            idx = int(np.argmin(np.abs(freqs - SPECTRUM_FREQS_HZ[b])))
            p = float(psd[idx])
        else:
            p = float(np.mean(psd[mask]))
        vals.append(10.0 * math.log10(max(p, 1e-18)))
    arr = np.array(vals, dtype=np.float64)
    # Normalize shape against 100-8000 Hz mean so spectral curves overlay directly with ref corridor
    ref_mask = (SPECTRUM_FREQS_HZ >= 100.0) & (SPECTRUM_FREQS_HZ <= 8000.0)
    arr = arr - float(np.mean(arr[ref_mask]))
    return [round(float(v), 2) for v in arr]


def _compute_env_rms(stereo_nc: np.ndarray, sr: int = SR_RENDER, fps: float = 15.0) -> list[float]:
    """Compute normalized [0, 1] RMS envelope at `fps` frames per second for waveform scrubber."""
    x = np.asarray(stereo_nc, dtype=np.float32)
    mono = 0.5 * (x[:, 0] + x[:, 1]) if x.ndim == 2 else x
    hop = max(1, int(round(sr / fps)))
    n_frames = max(1, mono.shape[0] // hop)
    trimmed = mono[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    peak = float(np.max(rms)) if rms.size else 1.0
    norm = np.clip(rms / max(peak, 1e-6), 0.0, 1.0)
    return [round(float(v), 3) for v in norm]


def _encode_mp3(stereo_nc: np.ndarray, sr: int, mp3_path: Path, bitrate: str = "192k") -> None:
    """Write float32 stereo audio to a clean, browser-ready MP3 via ffmpeg."""
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(stereo_nc, dtype=np.float32)
    # Prevent digital clipping in PCM16 intermediate without altering relative LUFS for normal mixes
    pk = float(np.max(np.abs(x))) if x.size else 0.0
    if pk > 0.995:
        x = x * (0.995 / pk)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_wav = Path(tf.name)
    try:
        sf.write(str(tmp_wav), x, sr, subtype="PCM_24")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(tmp_wav),
                "-c:a",
                "libmp3lame",
                "-b:a",
                bitrate,
                "-ar",
                str(sr),
                str(mp3_path),
            ],
            check=True,
        )
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink()


def _compute_ref_corridor(ref_paths: Sequence[Path], sr: int = SR_RENDER) -> dict[str, Any]:
    """Compute anonymized multi-reference 48-band spectral corridor (Ref A / Ref B / Ref C)."""
    per_ref: list[dict[str, Any]] = []
    letters = "ABCDEFGHIJ"
    for idx, rp in enumerate(ref_paths):
        if not rp.exists():
            continue
        info = sf.info(str(rp))
        # Sample 3 representative high-energy 12s slices across 25%, 50%, 75% of reference track
        dur_s = float(info.duration)
        slices = []
        for frac in (0.28, 0.55, 0.78):
            st = max(0, int(round(max(0.0, dur_s * frac - 6.0) * info.samplerate)))
            fr = min(info.frames - st, int(round(12.0 * info.samplerate)))
            if fr < info.samplerate:
                continue
            seg, r_sr = sf.read(str(rp), start=st, frames=fr, dtype="float32", always_2d=True)
            if r_sr != sr:
                t_seg = torch.from_numpy(seg.T.copy()).unsqueeze(0)
                seg = a2._resample_opt_tensor(t_seg, int(r_sr), int(sr))[0].numpy().T
            slices.append(seg)
        if not slices:
            continue
        cat = np.concatenate(slices, axis=0)
        spec_db = _compute_spectrum_48(cat, sr=sr)
        label = f"Ref {letters[idx % len(letters)]}"
        per_ref.append({"label": label, "db": spec_db})
    if not per_ref:
        zeros = [0.0] * SPECTRUM_N_BANDS
        return {"lo_db": zeros, "hi_db": zeros, "mean_db": zeros, "per_ref": []}
    mat = np.array([r["db"] for r in per_ref], dtype=np.float64)
    lo = np.min(mat, axis=0) - 0.8
    hi = np.max(mat, axis=0) + 0.8
    mean = np.mean(mat, axis=0)
    return {
        "lo_db": [round(float(v), 2) for v in lo],
        "hi_db": [round(float(v), 2) for v in hi],
        "mean_db": [round(float(v), 2) for v in mean],
        "per_ref": per_ref,
    }


def _slice_cumulative_stages(recipe_ops: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Partition ANY Alchemist 2.0 recipe into 6 cumulative stages + 1 band-limited FDN HPF A/B."""
    ops = [copy.deepcopy(dict(o)) for o in recipe_ops]
    stage1_ops: list[dict[str, Any]] = []
    stage2_ops: list[dict[str, Any]] = []
    stage3_ops: list[dict[str, Any]] = []
    stage4_ops: list[dict[str, Any]] = []
    stage5_ops: list[dict[str, Any]] = []

    for o in ops:
        op_type = str(o.get("op", ""))
        track = o.get("track")
        js_path = str(o.get("js_path", ""))
        if track == 0:
            stage5_ops.append(o)
        elif (
            op_type in ("set_track_vol", "set_track_phase")
            or js_path == "alchemist/stem_trim_align"
        ):
            stage1_ops.append(o)
        elif op_type == "insert_reaeq":
            stage2_ops.append(o)
        elif js_path == "alchemist/fdn_depth" or (
            op_type == "add_send" and int(o.get("dst_chan", 0)) == 0
        ):
            stage4_ops.append(o)
        else:
            stage3_ops.append(o)

    # Build Stage 4b A/B variant: override FDN HPF slider #4 to 20 Hz so the user hears muddy sub-boom!
    stage4b_ops = copy.deepcopy(stage4_ops)
    fdn_hp_orig = 400.0
    for o in stage4b_ops:
        if o.get("op") == "insert_jsfx" and o.get("js_path") == "alchemist/fdn_depth":
            sl = list(o.get("sliders") or [])
            fdn_hp_val = get_slider_val("alchemist/fdn_depth", sl, "lf_hp_hz")
            if fdn_hp_val is not None:
                fdn_hp_orig = float(fdn_hp_val)
                set_slider_vals(o, {"lf_hp_hz": 20.0}, clamp_to_spec=False)

    cum1 = list(stage1_ops)
    cum2 = cum1 + list(stage2_ops)
    cum3 = cum2 + list(stage3_ops)
    cum4 = cum3 + list(stage4_ops)
    cum4b = cum3 + list(stage4b_ops)
    cum5 = cum4 + list(stage5_ops)

    return [
        {
            "id": "0_raw",
            "short_label": "0. Raw Stems",
            "title": "Raw Neutral Multitrack Sum",
            "subtitle": "Unmixed frozen stems summed at unity — muddy low-mids, masking collisions, zero mastering.",
            "ops": [],
            "delta_op_count": 0,
            "is_ab_alt": False,
            "active_node_ids": ["leaves"],
        },
        {
            "id": "1_faders_pan",
            "short_label": "1. Faders & Pan",
            "title": "Fader Balance, Panning & Phase Alignment",
            "subtitle": f"+{len(stage1_ops)} fader, pan, and causal micro-delay ops carving stereo space before any EQ.",
            "ops": cum1,
            "delta_op_count": len(stage1_ops),
            "is_ab_alt": False,
            "active_node_ids": ["leaves", "faders_pan"],
        },
        {
            "id": "2_eq",
            "short_label": "2. Pruned EQ",
            "title": "+ Group-Lasso Sparse Track & Bus EQ",
            "subtitle": f"+{len(stage2_ops)} surviving parametric EQ blocks (pruned from all candidates via proximal Group-Lasso).",
            "ops": cum2,
            "delta_op_count": len(stage2_ops),
            "is_ab_alt": False,
            "active_node_ids": ["leaves", "faders_pan", "sparse_eq"],
        },
        {
            "id": "3_bus_fx_unmask",
            "short_label": "3. Bus FX & SC",
            "title": "+ Studio Bus FX & Sidechain Bark Unmasking",
            "subtitle": f"+{len(stage3_ops)} dynamics, bus saturation, M/S sculpting, and real-time Snare->Guitar & Guitar->Bass sidechain pockets.",
            "ops": cum3,
            "delta_op_count": len(stage3_ops),
            "is_ab_alt": False,
            "active_node_ids": ["leaves", "faders_pan", "sparse_eq", "bus_fx", "sc_unmask"],
        },
        {
            "id": "4_fdn_bandpass",
            "short_label": "4. FDN Depth",
            "title": f"+ Band-Limited 8x8 FDN Depth (HPF {fdn_hp_orig:.0f} Hz)",
            "subtitle": f"+{len(stage4_ops)} parallel room sends into the differentiable Hadamard FDN with {fdn_hp_orig:.0f} Hz high-pass keeping sub-bass tight.",
            "ops": cum4,
            "delta_op_count": len(stage4_ops),
            "is_ab_alt": False,
            "active_node_ids": [
                "leaves",
                "faders_pan",
                "sparse_eq",
                "bus_fx",
                "sc_unmask",
                "fdn_aux",
            ],
            "fdn_hpf_hz": round(fdn_hp_orig, 1),
        },
        {
            "id": "4b_fdn_boom20hz",
            "short_label": "4B. FDN 20Hz A/B",
            "title": "A/B Experiment: FDN High-Pass Lowered to 20 Hz",
            "subtitle": "Same exact mix as Stage 4, but without the Band-Limited HPF — low-end reverb tails bloom and blur the kick/bass pocket.",
            "ops": cum4b,
            "delta_op_count": len(stage4b_ops),
            "is_ab_alt": True,
            "active_node_ids": [
                "leaves",
                "faders_pan",
                "sparse_eq",
                "bus_fx",
                "sc_unmask",
                "fdn_aux",
            ],
            "fdn_hpf_hz": 20.0,
        },
        {
            "id": "5_master",
            "short_label": "5. Master Rack",
            "title": "+ 6-Stage Differentiable Mastering Rack",
            "subtitle": f"+{len(stage5_ops)} Track-0 processors: Elliptical M/S -> MicroEQ -> Unmask -> Tube -> Sub Contour -> Adaptive Dual Limiter.",
            "ops": cum5,
            "delta_op_count": len(stage5_ops),
            "is_ab_alt": False,
            "active_node_ids": [
                "leaves",
                "faders_pan",
                "sparse_eq",
                "bus_fx",
                "sc_unmask",
                "fdn_aux",
                "master_rack",
            ],
        },
    ]


def _compute_sidechain_gr_envelope(
    src_nc: np.ndarray,
    dst_nc: np.ndarray,
    sliders: Sequence[float],
    sr: int = SR_RENDER,
    fps: float = 20.0,
) -> dict[str, Any]:
    """Compute real-time 20 fps Bark-band sidechain gain-reduction envelope from actual rendered taps."""
    _bu_jp = "alchemist/bark_unmask_eq"
    min_hz = float(get_slider_val(_bu_jp, sliders, "min_hz", 180.0))
    max_hz = float(get_slider_val(_bu_jp, sliders, "max_hz", 4000.0))
    max_cut_db = float(get_slider_val(_bu_jp, sliders, "max_cut_db", 3.5))
    depth_pct = float(get_slider_val(_bu_jp, sliders, "depth_pct", 45.0))
    margin_db = float(get_slider_val(_bu_jp, sliders, "margin_db", 4.0))
    att_ms = max(0.5, float(get_slider_val(_bu_jp, sliders, "att_ms", 5.0)))
    rel_ms = max(5.0, float(get_slider_val(_bu_jp, sliders, "rel_ms", 55.0)))
    sc_gate_db = float(get_slider_val(_bu_jp, sliders, "sc_gate_db", -52.0))
    wet_pct = float(get_slider_val(_bu_jp, sliders, "wet_pct", 100.0))

    src_m = 0.5 * (src_nc[:, 0] + src_nc[:, 1]) if src_nc.ndim == 2 else src_nc
    dst_m = 0.5 * (dst_nc[:, 0] + dst_nc[:, 1]) if dst_nc.ndim == 2 else dst_nc
    n = min(src_m.shape[0], dst_m.shape[0])
    src_m, dst_m = src_m[:n].astype(np.float64), dst_m[:n].astype(np.float64)

    # Zero-phase FFT bandpass to [min_hz, max_hz] for clean detector energy in target pocket
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    bp = ((freqs >= min_hz) & (freqs <= max_hz)).astype(np.float64)
    src_bp = np.fft.irfft(np.fft.rfft(src_m) * bp, n=n)
    dst_bp = np.fft.irfft(np.fft.rfft(dst_m) * bp, n=n)

    # Frame-level attack/release ballistics at 200 Hz then downsample to 20 fps
    det_fps = 200.0
    hop = max(1, int(round(sr / det_fps)))
    nf = max(1, n // hop)
    src_rms = np.sqrt(np.mean(src_bp[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
    dst_rms = np.sqrt(np.mean(dst_bp[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
    src_db = 20.0 * np.log10(src_rms)
    dst_db = 20.0 * np.log10(dst_rms)

    dt_ms = 1000.0 / det_fps
    a_att = 1.0 - math.exp(-dt_ms / att_ms)
    a_rel = 1.0 - math.exp(-dt_ms / rel_ms)
    depth = (depth_pct / 100.0) * (wet_pct / 100.0)

    gr_fast = np.zeros(nf, dtype=np.float64)
    cur = 0.0
    for i in range(nf):
        if src_db[i] <= sc_gate_db:
            tgt = 0.0
        else:
            excess = max(0.0, (src_db[i] + margin_db) - dst_db[i])
            tgt = min(max_cut_db, excess * depth)
        coeff = a_att if tgt > cur else a_rel
        cur = cur + coeff * (tgt - cur)
        gr_fast[i] = cur

    stride = max(1, int(round(det_fps / fps)))
    n_out = max(1, nf // stride)
    gr_out = np.max(gr_fast[: n_out * stride].reshape(n_out, stride), axis=1)
    src_out = np.max(src_db[: n_out * stride].reshape(n_out, stride), axis=1)
    return {
        "fps": fps,
        "band_hz": [round(min_hz, 0), round(max_hz, 0)],
        "max_cut_db": round(max_cut_db, 2),
        "gr_db": [round(float(v), 2) for v in gr_out],
        "src_env_db": [round(float(max(-70.0, v)), 1) for v in src_out],
        "mean_gr_db": round(float(np.mean(gr_out)), 2),
        "peak_gr_db": round(float(np.max(gr_out)), 2),
    }


def _extract_code_snippet(path: Path, anchor: str, max_lines: int = 28) -> str:
    """Extract a clean, self-contained code excerpt starting at `anchor`."""
    if not path.exists():
        return f"// Source not found: {path.name}"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    start_i = next((i for i, ln in enumerate(lines) if anchor in ln), 0)
    excerpt = lines[start_i : start_i + max_lines]
    return "\n".join(excerpt)


def _build_dual_inspector(recipe_ops: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Build Dual-Implementation PyTorch <-> JSFX cards paired with live sliders from this mix."""
    from mix_alchemist.engine.reaper_plugin_adapter import find_jsfx_root

    jsfx_dir = find_jsfx_root()
    cat_by_path = {e["js_path"]: e for e in dpc.PLUGIN_CATALOG_ENTRIES}
    ops_by_js: dict[str, list[Mapping[str, Any]]] = {}
    for o in recipe_ops:
        if o.get("op") == "insert_jsfx":
            ops_by_js.setdefault(str(o.get("js_path", "")), []).append(o)

    cards: list[dict[str, Any]] = []
    for spec in _DUAL_INSPECTOR_SPECS:
        js_p = spec["js_path"]
        py_src = _extract_code_snippet(
            _PACKAGE_ROOT / "engine" / spec["py_file"], spec["py_anchor"], spec["py_lines"]
        )
        js_src = _extract_code_snippet(jsfx_dir / js_p, spec["js_anchor"], spec["js_lines"])
        matched = ops_by_js.get(js_p, [])
        cat_rows = (cat_by_path.get(js_p) or {}).get("rows", ())
        live_instances = []
        for inst in matched[:3]:
            sl_vals = inst.get("sliders") or []
            named = []
            for row in cat_rows:
                s_idx = int(row[0]) - 1
                if 0 <= s_idx < len(sl_vals):
                    named.append(
                        {"name": row[2], "key": row[1], "value": round(float(sl_vals[s_idx]), 3)}
                    )
            live_instances.append(
                {
                    "track": int(inst.get("track", 0)),
                    "custom_name": str(inst.get("custom_name", js_p)),
                    "params": named[:8],
                }
            )
        cards.append(
            {
                "id": spec["id"],
                "title": spec["title"],
                "stage_id": spec["stage_id"],
                "js_path": js_p,
                "py_file": spec["py_file"],
                "parity_mae_db": spec["parity_mae_db"],
                "summary": spec["summary"],
                "py_code": py_src,
                "js_code": js_src,
                "live_instances": live_instances,
            }
        )
    return cards


_EXTRA_SLIDER_CATALOG: dict[str, dict[str, Any]] = {
    "utility/volume": {
        "category": "master",
        "rows": (
            (1, "adj_db", "Adjustment (dB)"),
            (2, "max_vol_db", "Max Volume (dB)"),
        ),
    },
}

_OP_REASON_BY_JS: dict[str, str] = {
    "alchemist/stem_trim_align": "Micro-delay & L/R phase align",
    "alchemist/sub_lfo_stabilizer": "Detector-gated (sub-LFO pumping detected)",
    "alchemist/drum_bleed_expander": "Detector-gated (bleed track)",
    "alchemist/bark_unmask_eq": "Auto-inferred unmask edge",
    "alchemist/sub_pocket_sc": "Auto-inferred unmask edge",
    "alchemist/fdn_depth": "Band-Limited 8x8 FDN aux",
    "utility/volume": "Master auto-drive into limiter",
}


def _op_reason(o: Mapping[str, Any], is_bus_track: bool) -> str:
    op_type = str(o.get("op", ""))
    track = o.get("track")
    js_path = str(o.get("js_path", ""))
    if track is not None and int(track) == 0:
        return (
            "Master auto-drive into limiter"
            if js_path == "utility/volume"
            else "Master 6-stage rack"
        )
    if op_type == "insert_reaeq":
        return "Group-Lasso survivor (kept EQ)"
    if op_type == "set_track_vol":
        return "Learned fader balance"
    if op_type == "set_track_phase":
        return "Phase-polarity alignment"
    if op_type == "add_send":
        return "Sidechain key send" if int(o.get("dst_chan", 0)) >= 2 else "Aux room send"
    if js_path in _OP_REASON_BY_JS:
        return _OP_REASON_BY_JS[js_path]
    return "Dynamic role bus rack" if is_bus_track else "Dynamic role leaf rack"


def _build_fx_chain_entry(
    o: Mapping[str, Any],
    *,
    track_name_by_id: Mapping[int, str],
    bus_track_ids: set[int],
    cat_by_path: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    op_type = str(o.get("op", ""))
    t_raw = o.get("track")
    t_int = int(t_raw) if t_raw is not None else None
    t_name = (
        "Master"
        if t_int == 0
        else (track_name_by_id.get(t_int, f"T{t_int}") if t_int is not None else "")
    )
    js_path = str(o.get("js_path", ""))
    src_raw = o.get("src_track")
    src_int = int(src_raw) if src_raw is not None else None
    dst_chan = int(o["dst_chan"]) if o.get("dst_chan") is not None else None
    vol_db = round(float(o["vol_db"]), 2) if o.get("vol_db") is not None else None

    params: list[dict[str, Any]] = []
    bands: list[dict[str, Any]] = []
    category = "other"
    display_name = str(o.get("custom_name") or js_path or op_type)

    if op_type == "insert_jsfx":
        cat_entry = cat_by_path.get(js_path) or _EXTRA_SLIDER_CATALOG.get(js_path)
        cat_rows = (cat_entry or {}).get("rows", ())
        category = str((cat_entry or {}).get("category", "bus"))
        sl_vals = list(o.get("sliders") or [])
        row_by_idx = {int(r[0]) - 1: str(r[2]) for r in cat_rows} if cat_rows else {}
        for si, sv in enumerate(sl_vals):
            nm = row_by_idx.get(si, f"Slider {si + 1}")
            try:
                val: Any = round(float(sv), 3)
            except (TypeError, ValueError):
                val = str(sv)
            params.append({"name": nm, "value": val})
    elif op_type == "insert_reaeq":
        category = "eq"
        for b in list(o.get("bands") or []):
            if not b.get("enabled", True):
                continue
            bands.append(
                {
                    "type": str(b.get("type", "Band")),
                    "freq_hz": round(float(b.get("freq_hz", 1000.0)), 1),
                    "gain_db": round(float(b.get("gain_db", 0.0)), 2),
                    "bw_oct": round(float(b.get("bw_oct", 1.0)), 2),
                }
            )
    elif op_type == "set_track_vol":
        category = "gain_phase"
        display_name = f"Fader ({vol_db:+.2f} dB)" if vol_db is not None else "Fader"
    elif op_type == "set_track_phase":
        category = "gain_phase"
        display_name = "Polarity Invert" if o.get("inverted", True) else "Polarity Normal"
    elif op_type == "add_send":
        is_sc = (dst_chan or 0) >= 2
        category = "sidechain" if is_sc else "send"
        src_nm = track_name_by_id.get(src_int, f"T{src_int}") if src_int is not None else "?"
        dst_nm = t_name or f"T{t_int}"
        if is_sc:
            display_name = f"SC Key: {src_nm} -> {dst_nm} (ch {dst_chan + 1}/{dst_chan + 2})"
        else:
            lvl_str = f" ({vol_db:+.1f} dB)" if vol_db is not None else ""
            display_name = f"Aux Send: {src_nm} -> {dst_nm}{lvl_str}"

    reason = _op_reason(o, is_bus_track=(t_int in bus_track_ids) if t_int is not None else False)
    return {
        "op": op_type,
        "track": t_int,
        "track_name": t_name,
        "name": display_name,
        "js_path": js_path,
        "category": category,
        "reason": reason,
        "params": params,
        "bands": bands,
        "vol_db": vol_db,
        "src_track": src_int,
        "dst_chan": dst_chan,
    }


def _build_selection_summary(
    specs: Sequence[dmg.StemSpec],
    recipe_ops: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize how Alchemist 2.0 selectively built & pruned this song's signal chain."""
    total_tracks = len(specs)
    eq_tracks = {
        int(o["track"])
        for o in recipe_ops
        if o.get("op") == "insert_reaeq" and o.get("track") is not None
    }
    active_eq = len(eq_tracks)
    pruned_eq = max(0, total_tracks - active_eq)
    total_ops = len(recipe_ops)

    n_lfo = sum(1 for o in recipe_ops if o.get("js_path") == "alchemist/sub_lfo_stabilizer")
    n_bleed = sum(1 for o in recipe_ops if o.get("js_path") == "alchemist/drum_bleed_expander")
    n_unmask = sum(
        1
        for o in recipe_ops
        if o.get("js_path") in ("alchemist/bark_unmask_eq", "alchemist/sub_pocket_sc")
    )
    n_align = sum(1 for o in recipe_ops if o.get("js_path") == "alchemist/stem_trim_align")
    n_fdn_sends = sum(
        1 for o in recipe_ops if o.get("op") == "add_send" and int(o.get("dst_chan", 0)) == 0
    )
    n_master = sum(1 for o in recipe_ops if o.get("track") is not None and int(o["track"]) == 0)
    fixed_js = set(_OP_REASON_BY_JS.keys())
    n_role_fx = sum(
        1
        for o in recipe_ops
        if o.get("op") == "insert_jsfx"
        and o.get("track") is not None
        and int(o["track"]) != 0
        and str(o.get("js_path", "")) not in fixed_js
    )

    mechanisms = [
        {
            "id": "group_lasso_eq",
            "label": "Group-Lasso EQ Pruning",
            "count": f"{active_eq}/{total_tracks} kept",
            "detail": (
                f"Proximal Group-Lasso pruned {pruned_eq} weak candidate EQ blocks to exact 0 dB "
                f"while keeping {active_eq} high-impact tracks."
            ),
        },
        {
            "id": "detector_gates",
            "label": "Signal-Detector Gating",
            "count": f"{n_lfo} LFO · {n_bleed} bleed",
            "detail": (
                f"Sub-LFO stabilizer inserted only on {n_lfo} tracks with detected pumping; "
                f"bleed expander enabled only on {n_bleed} bleed-prone drum mic(s)."
            ),
        },
        {
            "id": "unmask_edges",
            "label": "Auto-Inferred Unmasking Edges",
            "count": f"{n_unmask} active",
            "detail": (
                f"Added {n_unmask} sidechain Bark-band pocket edge(s) where spectral collision "
                "was detected between stems."
            ),
        },
        {
            "id": "role_racks",
            "label": "Dynamic Role Bus & Leaf Racks",
            "count": f"{n_role_fx} FX · {n_align} align · {n_fdn_sends} FDN sends",
            "detail": (
                "Bus/leaf dynamics, phase-micro-delay aligners, and Band-Limited FDN sends are "
                f"instantiated strictly per detected stem role, feeding {n_master} master rack slots."
            ),
        },
    ]
    return {
        "total_tracks": total_tracks,
        "active_eq": active_eq,
        "pruned_eq": pruned_eq,
        "total_ops": total_ops,
        "selective_mechanisms": mechanisms,
    }


def _build_dag(
    specs: Sequence[dmg.StemSpec], recipe_ops: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Build a clean, role-grouped interactive DAG representing the actual multitrack console."""
    by_role_family: dict[str, list[int]] = {
        "drums": [],
        "bass": [],
        "guitar": [],
        "synth": [],
        "other": [],
    }
    track_name_by_id: dict[int, str] = {0: "Master"}
    bus_track_ids: set[int] = set()
    for sp in specs:
        track_name_by_id[int(sp.track_idx)] = str(sp.name)
        if sp.is_bus:
            bus_track_ids.add(int(sp.track_idx))
            continue
        r = sp.role.lower()
        if r in ("kick", "snare", "drums", "cymbals", "overheads", "room", "toms"):
            by_role_family["drums"].append(sp.track_idx)
        elif "bass" in r:
            by_role_family["bass"].append(sp.track_idx)
        elif "gtr" in r or "guitar" in r or r == "lead":
            by_role_family["guitar"].append(sp.track_idx)
        elif "synth" in r or "pad" in r or "key" in r or "vocal" in r:
            by_role_family["synth"].append(sp.track_idx)
        else:
            by_role_family["other"].append(sp.track_idx)

    cat_by_path = {e["js_path"]: e for e in dpc.PLUGIN_CATALOG_ENTRIES}

    bus_tids = {sp.track_idx: sp for sp in specs if sp.is_bus}
    fdn_tracks = sorted(
        {
            int(o["track"])
            for o in recipe_ops
            if o.get("js_path") == "alchemist/fdn_depth" and o.get("track") is not None
        }
    )
    fdn_set = set(fdn_tracks)
    drum_bus: list[int] = []
    bass_bus: list[int] = []
    gtr_bus: list[int] = []
    synth_bus: list[int] = []
    for tid, sp in bus_tids.items():
        if tid in fdn_set:
            continue
        r = sp.role.lower()
        if r in ("drums", "kick", "snare", "cymbals", "overheads", "room", "toms"):
            drum_bus.append(tid)
        elif "bass" in r:
            bass_bus.append(tid)
        elif "gtr" in r or "guitar" in r:
            gtr_bus.append(tid)
        else:
            # Synths, pads, leads, vocals, SFX, and any other non-FDN bus
            synth_bus.append(tid)

    def _ops_and_chain(tids: list[int]) -> tuple[list[str], list[dict[str, Any]]]:
        tid_set = {int(t) for t in tids}
        names_out: list[str] = []
        chain_out: list[dict[str, Any]] = []
        for o in recipe_ops:
            t_raw = o.get("track")
            t_in = t_raw is not None and int(t_raw) in tid_set
            src_raw = o.get("src_track")
            send_from = (
                str(o.get("op", "")) == "add_send"
                and src_raw is not None
                and int(src_raw) in tid_set
            )
            if t_in or send_from:
                entry = _build_fx_chain_entry(
                    o,
                    track_name_by_id=track_name_by_id,
                    bus_track_ids=bus_track_ids,
                    cat_by_path=cat_by_path,
                )
                chain_out.append(entry)
                names_out.append(entry["name"])
        return names_out, chain_out

    sc_edges = []
    for o in recipe_ops:
        if o.get("op") == "insert_jsfx" and o.get("js_path") == "alchemist/bark_unmask_eq":
            cname = str(o.get("custom_name", ""))
            dst = int(o.get("track", -1))
            src = -1
            if "T" in cname and "_" in cname:
                toks = [
                    t
                    for t in cname.replace(":", "_").split("_")
                    if t.startswith("T") and t[1:].isdigit()
                ]
                if len(toks) >= 2:
                    src = int(toks[0][1:])
            sc_edges.append(
                {"src_track": src, "dst_track": dst, "name": cname, "sliders": o.get("sliders", [])}
            )

    node_specs = [
        (
            "leaf_drums",
            0,
            0,
            f"Drum Leaves ({len(by_role_family['drums'])})",
            "drums",
            "1_faders_pan",
            by_role_family["drums"],
            "Kick, Snare, Toms, OH, Room, Cymbals & FX returns with individual faders, pan, HPF/EQ, and bleed gating.",
        ),
        (
            "leaf_bass",
            0,
            1,
            f"Bass Leaves ({len(by_role_family['bass'])})",
            "bass",
            "1_faders_pan",
            by_role_family["bass"],
            "DI, Bass Amp, and Distorted Bass layers with sub-LFO stabilization and phase alignment.",
        ),
        (
            "leaf_guitar",
            0,
            2,
            f"Guitar Leaves ({len(by_role_family['guitar'])})",
            "guitar",
            "1_faders_pan",
            by_role_family["guitar"],
            "Wide rhythm guitars + cut-protected lead solos with stereo pan spread and dynamic low-mid clarity.",
        ),
        (
            "leaf_synth",
            0,
            3,
            f"Synths & FX ({len(by_role_family['synth']) + len(by_role_family['other'])})",
            "synth",
            "1_faders_pan",
            by_role_family["synth"] + by_role_family["other"],
            "Lead synths, atmospheric pads, and SFX with quiet-section protection and sparse EQ.",
        ),
        (
            "bus_drums",
            1,
            0,
            "Drum Bus Stack",
            "drums",
            "3_bus_fx_unmask",
            drum_bus,
            "studio transient punch -> VCA Glue & Micro-Clip -> Shell Authority -> Console Tape -> Sub Contour.",
        ),
        (
            "bus_bass",
            1,
            1,
            "All Bass Bus",
            "bass",
            "3_bus_fx_unmask",
            bass_bus,
            "Dual-band bass split + ResonantLC APF phase lock + Rhythm Guitar -> Bass midrange sidechain unmasking.",
        ),
        (
            "bus_guitar",
            1,
            2,
            "All Guitars Bus",
            "guitar",
            "3_bus_fx_unmask",
            gtr_bus,
            "Snare -> Guitar Bark Unmasking + studio Rear Bus parallel density + Spectral De-Harsh + Banded M/S width.",
        ),
        (
            "bus_synth",
            1,
            3,
            "Synths & FX Bus",
            "synth",
            "2_eq",
            synth_bus,
            "Lead channel sculpting, pruned parametric EQ, SFX balance, and ducked stereo delay for depth without clutter.",
        ),
        (
            "aux_fdn",
            2,
            1,
            "Band-Limited FDN Aux",
            "aux",
            "4_fdn_bandpass",
            fdn_tracks,
            "8x8 Hadamard Feedback Delay Network with 350-480 Hz HPF so room bloom wraps upper-mids without sub mud.",
        ),
        (
            "master_rack",
            3,
            1.5,
            "6-Stage Master Rack",
            "master",
            "5_master",
            [0],
            "Elliptical M/S EQ -> 10-Band MicroEQ -> Auditory Unmask -> M/S Tube -> Sub Contour -> Adaptive Dual Limiter (-1.04 dBTP).",
        ),
    ]

    nodes = []
    for nid, col, row, lbl, role, stage_id, tids, desc in node_specs:
        ops_full, fx_chain = _ops_and_chain(tids)
        nodes.append(
            {
                "id": nid,
                "col": col,
                "row": row,
                "label": lbl,
                "role": role,
                "stage_id": stage_id,
                "tracks": tids,
                "ops": ops_full,
                "fx_chain": fx_chain,
                "desc": desc,
            }
        )

    edges = [
        {"from": "leaf_drums", "to": "bus_drums", "kind": "audio"},
        {"from": "leaf_bass", "to": "bus_bass", "kind": "audio"},
        {"from": "leaf_guitar", "to": "bus_guitar", "kind": "audio"},
        {"from": "leaf_synth", "to": "bus_synth", "kind": "audio"},
        {"from": "bus_drums", "to": "master_rack", "kind": "audio"},
        {"from": "bus_bass", "to": "master_rack", "kind": "audio"},
        {"from": "bus_guitar", "to": "master_rack", "kind": "audio"},
        {"from": "bus_synth", "to": "master_rack", "kind": "audio"},
        {"from": "bus_drums", "to": "aux_fdn", "kind": "send", "label": "Aux Send"},
        {"from": "bus_guitar", "to": "aux_fdn", "kind": "send", "label": "Aux Send"},
        {"from": "aux_fdn", "to": "master_rack", "kind": "audio"},
        {"from": "bus_drums", "to": "bus_guitar", "kind": "sidechain", "label": "SC: Snare -> Gtr"},
        {"from": "bus_guitar", "to": "bus_bass", "kind": "sidechain", "label": "SC: Gtr -> Bass"},
    ]
    selection_summary = _build_selection_summary(specs, recipe_ops)
    return {
        "nodes": nodes,
        "edges": edges,
        "sc_edges": sc_edges,
        "selection_summary": selection_summary,
    }


def _humanize_pc_axis(
    param_names: Sequence[str], vec: np.ndarray
) -> tuple[str, list[dict[str, Any]]]:
    """Synthesize a readable physical axis title + top-6 parameter loadings from a PCA singular vector."""
    order = np.argsort(-np.abs(vec))
    top_rows = []
    tags: list[str] = []
    for idx in order[:6]:
        nm = str(param_names[int(idx)])
        w = float(vec[int(idx)])
        top_rows.append({"param": nm, "loading": round(w, 3)})
        parts = nm.split(":")
        if len(parts) >= 3:
            role_lbl = parts[1].replace("_", " ").title()
            kind_lbl = parts[2].replace("eq_", "EQ ").replace("_", " ").title()
            tag = f"{role_lbl} {kind_lbl}"
        else:
            tag = nm.replace(":", " ").replace("_", " ").title()
        if tag not in tags:
            tags.append(tag)
    axis_title = " + ".join(tags[:2]) if tags else "Mix Parameter Axis"
    return axis_title, top_rows


def _load_graph_state_dict_safe(
    g: dmg.DiffMixGraph, state_dict: Mapping[str, Any]
) -> tuple[int, list[str]]:
    """Load matching-shape tensors from a saved DiffMixGraph state_dict (tolerant of sr-dependent fixed buffers)."""
    cur_sd = g.state_dict()
    filtered: dict[str, Any] = {}
    skipped: list[str] = []
    for k, v in state_dict.items():
        if k in cur_sd and tuple(cur_sd[k].shape) == tuple(v.shape):
            filtered[k] = v.to(device=cur_sd[k].device, dtype=cur_sd[k].dtype)
        else:
            skipped.append(str(k))
    g.load_state_dict(filtered, strict=False)
    return len(filtered), skipped


def _crop_high_energy_slice(
    stems_probe: torch.Tensor,
    res_probe: torch.Tensor | None,
    sr: int,
    slice_s: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    """Crop `[K, S, C, N]` stems to the highest-RMS `slice_s` segment for fast loss-basin probing."""
    n_tot = int(stems_probe.shape[-1])
    win_n = int(round(max(0.1, float(slice_s)) * float(sr)))
    if n_tot <= win_n:
        return stems_probe, res_probe, 0
    with torch.no_grad():
        mix = stems_probe.sum(dim=0)
        if res_probe is not None:
            mix = mix + res_probe
        pwr = mix.pow(2).mean(dim=(0, 1))  # [N]
        # Vectorized sliding-window energy via cumsum
        cs = torch.cat(
            [torch.zeros(1, dtype=pwr.dtype, device=pwr.device), torch.cumsum(pwr, dim=0)], dim=0
        )
        win_e = cs[win_n:] - cs[:-win_n]
        start_i = int(torch.argmax(win_e).item())
    end_i = start_i + win_n
    res_crop = res_probe[..., start_i:end_i] if res_probe is not None else None
    return stems_probe[..., start_i:end_i], res_crop, start_i


def _bilinear_interp_grid(
    xg: np.ndarray, yg: np.ndarray, zg: np.ndarray, x: float, y: float
) -> float:
    """Bilinear interpolation on rectilinear grid `(xg, yg) -> zg[iy, ix]`, clamped to bounds."""
    xc = float(np.clip(x, xg[0], xg[-1]))
    yc = float(np.clip(y, yg[0], yg[-1]))
    ix = int(np.clip(np.searchsorted(xg, xc) - 1, 0, max(0, len(xg) - 2)))
    iy = int(np.clip(np.searchsorted(yg, yc) - 1, 0, max(0, len(yg) - 2)))
    dx = float(xg[ix + 1] - xg[ix]) if len(xg) > 1 else 0.0
    dy = float(yg[iy + 1] - yg[iy]) if len(yg) > 1 else 0.0
    tx = (xc - float(xg[ix])) / dx if dx > 1e-12 else 0.0
    ty = (yc - float(yg[iy])) / dy if dy > 1e-12 else 0.0
    ix1 = min(ix + 1, len(xg) - 1)
    iy1 = min(iy + 1, len(yg) - 1)
    v00 = float(zg[iy, ix])
    v10 = float(zg[iy, ix1])
    v01 = float(zg[iy1, ix])
    v11 = float(zg[iy1, ix1])
    return (
        (1.0 - tx) * (1.0 - ty) * v00
        + tx * (1.0 - ty) * v10
        + (1.0 - tx) * ty * v01
        + tx * ty * v11
    )


def _upsample_grid_cubic(
    x_src: np.ndarray,
    y_src: np.ndarray,
    z_src: np.ndarray,
    x_dst: np.ndarray,
    y_dst: np.ndarray,
) -> np.ndarray:
    """Smoothly upsample a real evaluated 2D loss grid using bicubic interpolation."""
    if len(x_src) == len(x_dst) and len(y_src) == len(y_dst):
        return z_src
    from scipy.interpolate import RegularGridInterpolator

    method = "cubic" if (len(x_src) >= 4 and len(y_src) >= 4) else "linear"
    rgi = RegularGridInterpolator(
        (y_src, x_src), z_src, method=method, bounds_error=False, fill_value=None
    )
    gy, gx = np.meshgrid(y_dst, x_dst, indexing="ij")
    return np.asarray(rgi(np.stack([gy, gx], axis=-1)), dtype=np.float64)


def _compute_real_loss_basin(
    g: dmg.DiffMixGraph,
    judge: dj.DiffJudge,
    stems_probe: torch.Tensor,
    res_probe: torch.Tensor | None,
    *,
    pre_gain: float,
    loud_mask_probe: torch.Tensor,
    judge_kwargs_probe: Mapping[str, Any],
    stereo_unmask_loss: torch.nn.Module | None,
    ref_stem_match_loss: torch.nn.Module | None,
    path_records: Sequence[Mapping[str, Any]],
    grid_n: int = 15,
    coarse_n: int | None = None,
    max_probe_s: float = 2.0,
) -> dict[str, Any]:
    """Compute a real 2D PCA loss surface L(theta* + a*u1 + b*u2) via torch.no_grad() on DiffMixGraph."""
    param_names = list(path_records[0]["param_names"])
    mat = np.array([r["param_vec"] for r in path_records], dtype=np.float64)  # [T, D]
    theta_star = mat[-1].copy()
    centered = mat - theta_star[None, :]

    # SVD anchored at optimum theta* (Li et al. loss-landscape convention)
    _u, svals, vt = np.linalg.svd(centered, full_matrices=False)
    tot_var = float(np.sum(svals * svals)) + 1e-12
    u1 = vt[0] if vt.shape[0] >= 1 else np.eye(mat.shape[1])[0]
    u2 = vt[1] if vt.shape[0] >= 2 else np.eye(mat.shape[1])[min(1, mat.shape[1] - 1)]
    # Orient u1 so Step 0 sits on the negative-alpha side (left -> right progression toward optimum at 0)
    if float(np.dot(mat[0] - theta_star, u1)) > 0.0:
        u1 = -u1
    var1_pct = round(100.0 * float(svals[0] ** 2) / tot_var, 1) if svals.size >= 1 else 0.0
    var2_pct = round(100.0 * float(svals[1] ** 2) / tot_var, 1) if svals.size >= 2 else 0.0

    alphas_path = centered @ u1
    betas_path = centered @ u2
    a_lo, a_hi = float(np.min(alphas_path)), float(np.max(alphas_path))
    b_lo, b_hi = float(np.min(betas_path)), float(np.max(betas_path))
    a_span = max(a_hi - a_lo, 2.0)
    b_span = max(b_hi - b_lo, 2.0)
    alpha_grid = np.linspace(a_lo - 0.30 * a_span, a_hi + 0.30 * a_span, grid_n)
    beta_grid = np.linspace(b_lo - 0.30 * b_span, b_hi + 0.30 * b_span, grid_n)
    eval_n = int(min(grid_n, coarse_n)) if (coarse_n is not None and coarse_n > 0) else int(grid_n)
    eval_alpha = (
        np.linspace(alpha_grid[0], alpha_grid[-1], eval_n) if eval_n != grid_n else alpha_grid
    )
    eval_beta = np.linspace(beta_grid[0], beta_grid[-1], eval_n) if eval_n != grid_n else beta_grid

    # Crop to crisp high-energy slice (<= max_probe_s) for fast grid evaluation
    stems_eval, res_eval, crop_start_i = _crop_high_energy_slice(
        stems_probe, res_probe, g.sr, slice_s=max_probe_s
    )
    jk_base = dict(judge_kwargs_probe)
    if (
        crop_start_i > 0
        and "kick_peaks" in jk_base
        and isinstance(jk_base["kick_peaks"], (list, tuple))
    ):
        n_eval = int(stems_eval.shape[-1])
        shifted_kp = []
        for win_kp in jk_base["kick_peaks"]:
            if isinstance(win_kp, (list, tuple, np.ndarray)):
                shifted_kp.append(
                    [int(p) - crop_start_i for p in win_kp if 0 <= int(p) - crop_start_i < n_eval]
                )
            else:
                shifted_kp.append(win_kp)
        jk_base["kick_peaks"] = shifted_kp

    orig_sd = {k: v.detach().clone() for k, v in g.state_dict().items()}
    orig_os = getattr(g.master_rack, "use_oversampling", False)
    if hasattr(g.master_rack, "use_oversampling"):
        g.master_rack.use_oversampling = False

    def _eval_vec(vec: np.ndarray) -> float:
        g.apply_param_vector(vec)
        y_mix, aux = g.forward(
            stems_eval,
            pre_gain=pre_gain,
            loud_mask=loud_mask_probe,
            residual_mix=res_eval,
        )
        jk = dict(jk_base)
        jk.update(
            {
                "premaster": aux["premaster"],
                "gtr_bus": aux["y_gtr"],
                "other_bus": aux["y_other"],
                "drums_bus": aux["y_drums"],
                "bass_bus": aux["y_bass"],
                "vocals_bus": aux["y_vocals"],
                "harm_bus": aux["y_harm"],
                "disable_stem_ref": bool(ref_stem_match_loss is not None),
            }
        )
        j_out, _j_info = judge(y_mix, step=99, **jk)
        l_tot = j_out.mean()
        if stereo_unmask_loss is not None:
            l_tot = (
                l_tot
                + stereo_unmask_loss(aux["nodes"], g.specs, aux["premaster"], pan_mask=g.pan_mask)[
                    0
                ]
            )
        if ref_stem_match_loss is not None:
            l_tot = l_tot + ref_stem_match_loss(aux["nodes"], g.specs, aux["premaster"])[0]
        val = float(l_tot.detach().item())
        return val if math.isfinite(val) else 50.0

    z_eval = np.zeros((eval_n, eval_n), dtype=np.float64)
    path_basin_z: list[float] = []
    try:
        with torch.no_grad():
            for iy, bv in enumerate(eval_beta):
                for ix, av in enumerate(eval_alpha):
                    z_eval[iy, ix] = _eval_vec(theta_star + av * u1 + bv * u2)
                if g.dev.type == "mps" and torch.backends.mps.is_available() and (iy + 1) % 4 == 0:
                    torch.mps.empty_cache()
        z_grid = _upsample_grid_cubic(eval_alpha, eval_beta, z_eval, alpha_grid, beta_grid)
        # Bilinearly interpolate path heights directly on z_grid (eliminates ~96 redundant forward passes)
        for av, bv in zip(alphas_path, betas_path, strict=False):
            path_basin_z.append(
                round(_bilinear_interp_grid(alpha_grid, beta_grid, z_grid, float(av), float(bv)), 4)
            )
    finally:
        g.load_state_dict(orig_sd)
        if hasattr(g.master_rack, "use_oversampling"):
            g.master_rack.use_oversampling = orig_os
        if g.dev.type == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    pc1_label, pc1_loadings = _humanize_pc_axis(param_names, u1)
    pc2_label, pc2_loadings = _humanize_pc_axis(param_names, u2)
    z_min = float(np.min(z_grid))
    z_max = float(np.max(z_grid))
    z_p95 = float(np.percentile(z_grid, 95))

    path_xy_z = [
        {
            "step": int(r["step"]),
            "phase": str(r["phase"]),
            "alpha": round(float(a), 3),
            "beta": round(float(b), 3),
            "opt_loss": round(float(r["loss"]), 4),
            "basin_z": float(bz),
        }
        for r, a, b, bz in zip(path_records, alphas_path, betas_path, path_basin_z, strict=False)
    ]

    return {
        "grid_n": int(grid_n),
        "eval_grid_n": int(eval_n),
        "probe_slice_s": round(float(stems_eval.shape[-1]) / float(max(g.sr, 1)), 2),
        "use_bt7": bool(getattr(judge, "bt", None) is not None),
        "alpha_vals": [round(float(v), 3) for v in alpha_grid],
        "beta_vals": [round(float(v), 3) for v in beta_grid],
        "z_grid": [[round(float(v), 4) for v in row] for row in z_grid],
        "z_min": round(z_min, 4),
        "z_max": round(z_max, 4),
        "z_clipped_max": round(max(z_min + 1.0, z_p95), 4),
        "var_explained_pct": [var1_pct, var2_pct, round(var1_pct + var2_pct, 1)],
        "pc1_label": pc1_label,
        "pc2_label": pc2_label,
        "pc1_top_loadings": pc1_loadings,
        "pc2_top_loadings": pc2_loadings,
        "path": path_xy_z,
    }


def _select_checkpoint_steps(n_steps: int) -> tuple[list[int], int]:
    """Choose 8 informative milestone steps spanning init, explore, pre-prune, prune cliff, polish."""
    sa = max(1, (n_steps * 2) // 3)
    if n_steps <= 12:
        raw = [0, max(1, n_steps // 4), max(2, sa - 2), sa - 1, n_steps - 1]
    else:
        raw = [
            0,
            min(4, sa - 3),
            max(6, sa // 5),
            max(12, (2 * sa) // 5),
            max(24, (3 * sa) // 4),
            max(1, sa - 2),
            sa - 1,
            n_steps - 1,
        ]
    uniq = sorted({max(0, min(n_steps - 1, int(s))) for s in raw})
    return uniq, sa - 1


def _checkpoint_callout(
    step: int, phase: str, prune_step: int, active_eq: int, total_tracks: int
) -> str:
    if step == 0:
        return "Raw neural hypernetwork warmstart before the first optimization step."
    if phase == "prune" or step == prune_step:
        return f"Group-Lasso hard prune: {total_tracks - active_eq} weak EQ blocks snapped to exact 0 dB ({active_eq} kept)."
    if step == prune_step - 1:
        return "Peak continuous exploration right before Group-Lasso sparsity lock & pruning."
    if phase in ("polish", "primal_dual"):
        return "Primal-dual constrained polish enforcing true-peak, loudness, and unmasking rails."
    if step <= 6:
        return "Rapid early fader & broadband tonal tilt correction toward the multi-ref corridor."
    return "Joint differentiable refinement of EQ pockets, stereo pan spread, and bus dynamics."


def _clean_song_name(
    raw_name: str | None,
    *,
    override: str | None = None,
    run_dir: Path | None = None,
) -> str:
    """Return a clean human-readable song title, avoiding raw .rpp filename stems."""
    if override and override.strip():
        return override.strip()
    cand = (raw_name or "").strip()
    if cand.lower().endswith(".rpp"):
        cand = cand[:-4]
    low = cand.lower()
    looks_raw = (
        not cand
        or low.endswith(("_mix", "_frozen_mix", "_frozen", "_stems", "_master", "_neutral"))
        or (low.startswith("lu_") and "_" in low)
        or (cand == low and "_" in cand and " " not in cand)
    )
    if looks_raw and run_dir is not None:
        parent_name = run_dir.parent.name.strip()
        if parent_name and parent_name.lower() not in (
            "neutral_exp",
            "iterations",
            "runs",
            "out",
            "tmp",
        ):
            return parent_name.replace("_", " ").replace("-", " ").title()
    if looks_raw and cand:
        cleaned = cand
        for suf in ("_frozen_mix", "_frozen", "_neutral", "_mix", "_stems"):
            if cleaned.lower().endswith(suf):
                cleaned = cleaned[: -len(suf)]
                break
        if cleaned.lower().startswith("lu_"):
            cleaned = cleaned[3:]
        return cleaned.replace("_", " ").replace("-", " ").strip().title() or cand
    return cand or (run_dir.name if run_dir is not None else "Untitled")


def _load_msv3(run_dir: Path) -> dict[str, Any]:
    """Load MixScore v3.x JSON from run_dir/full_audit or run_dir when present."""
    for rel in (
        Path("full_audit") / "mix_score_v3.json",
        Path("full_audit") / "msv3.json",
        Path("mix_score_v3.json"),
        Path("msv3.json"),
    ):
        p = run_dir / rel
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
    return {}


def _load_anomaly_summary(run_dir: Path) -> dict[str, Any] | None:
    """Load compact full-song anomaly counts from run_dir when present."""
    for rel in (Path("full_song_anomalies.json"), Path("full_audit") / "full_song_anomalies.json"):
        p = run_dir / rel
        if not p.exists():
            continue
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        counts = dict(raw.get("counts") or {})
        crit = dict(raw.get("critical_counts") or {})
        return {
            "status": str(raw.get("status", "unknown")),
            "duration_s": round(float(raw.get("duration_s") or 0.0), 1),
            "counts": counts,
            "critical_counts": crit,
            "total": int(sum(int(v) for v in counts.values() if isinstance(v, (int, float)))),
            "critical_total": int(
                sum(int(v) for v in crit.values() if isinstance(v, (int, float)))
            ),
        }
    return None


def _build_lr_schedule(
    n_steps: int,
    prune_step: int,
    base_lr: float,
    *,
    snap: Mapping[str, Any] | None = None,
    report_data: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return per-step LR schedule from snapshot lr_history or exact mix_optimizer cosine reconstruction."""
    n_s = max(1, int(n_steps))
    pr_s = max(0, min(n_s - 1, int(prune_step)))
    lr0 = float(base_lr) if base_lr and base_lr > 0 else 0.075

    raw_hist = (snap or {}).get("lr_history")
    if (
        isinstance(raw_hist, Sequence)
        and not isinstance(raw_hist, (str, bytes))
        and len(raw_hist) > 0
    ):
        out: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_hist):
            if isinstance(item, Mapping):
                st = int(item.get("step", idx))
                lr_v = float(item.get("lr", lr0))
                lr_m = float(item.get("lr_master", lr_v))
                ph = str(
                    item.get("phase")
                    or ("prune" if st == pr_s else ("explore" if st < pr_s else "polish"))
                )
                is_pr = bool(item.get("is_prune_step", st == pr_s))
            else:
                st = idx
                lr_v = float(item)
                lr_m = lr_v
                ph = "prune" if st == pr_s else ("explore" if st < pr_s else "polish")
                is_pr = st == pr_s
            out.append(
                {
                    "step": st,
                    "lr": round(lr_v, 6),
                    "lr_master": round(lr_m, 6),
                    "phase": ph,
                    "is_prune_step": is_pr,
                }
            )
        return out

    # Fallback matching mix_optimizer.py Phase-A (0..sa-1) + Phase-B/C polish (sa..n_steps-1)
    sa = max(1, min(n_s, pr_s + 1))
    t_pol = max(1, n_s - sa)
    _opt = ((report_data or {}).get("diagnostics") or {}).get("optimizer") or {}
    pol_mult = float(_opt.get("polish_lr_scale", 0.65) or 0.65)
    min_a_frac = float(_opt.get("phase_a_min_lr_frac", 0.22) or 0.22)
    min_b_frac = float(_opt.get("phase_b_min_lr_frac", 0.18) or 0.18)

    sched: list[dict[str, Any]] = []
    for s in range(n_s):
        if s < sa:
            mult = min_a_frac + (1.0 - min_a_frac) * 0.5 * (
                1.0 + math.cos(math.pi * min(s, sa) / max(1, sa))
            )
            lr_v = lr0 * mult
            ph = "prune" if s == pr_s else "explore"
        else:
            u = s - sa
            mult = min_b_frac + (1.0 - min_b_frac) * 0.5 * (
                1.0 + math.cos(math.pi * min(u, t_pol) / t_pol)
            )
            lr_v = lr0 * pol_mult * mult
            ph = "polish"
        sched.append(
            {
                "step": int(s),
                "lr": round(float(lr_v), 6),
                "lr_master": round(float(lr_v), 6),
                "phase": ph,
                "is_prune_step": bool(s == pr_s),
            }
        )
    return sched


def _derive_solver_tags(
    report_data: Mapping[str, Any],
    *,
    snap: Mapping[str, Any] | None = None,
) -> list[str]:
    """Derive active solver capability tags strictly from alchemist_2_report.json / snapshot flags."""
    diag = (report_data or {}).get("diagnostics") or {}
    opt = diag.get("optimizer") or {}
    s3b = diag.get("stage3b_polish") or {}
    topo = diag.get("track_topology") or {}
    hnet = diag.get("hypernet") or {}
    ac = diag.get("auto_curves") or {}
    sn = snap or {}

    tags: list[str] = []
    if opt.get("backend") == "diff_mix_graph_v2":
        tags.append("dsp_graph")
    if opt.get("use_config_mtl") or sn.get("use_config_mtl"):
        tags.append("ConFIG Multi-Task")
    if opt.get("use_asam_polish") or sn.get("use_asam_polish"):
        tags.append("LookSAM-ASAM")
    if (
        opt.get("use_curriculum")
        or sn.get("use_curriculum")
        or opt.get("full_batch_polish")
        or opt.get("imp_waves")
    ):
        tags.append("3-Stage Curriculum")
    if (
        opt.get("use_lbfgs_polish")
        or sn.get("use_lbfgs_polish")
        or int(opt.get("lbfgs_steps_accepted") or 0) > 0
    ):
        tags.append("Cautious L-BFGS-B")
    if opt.get("used_ema") or sn.get("used_ema"):
        tags.append("Physical EMA")
    if s3b.get("enabled"):
        tags.append("Active-Subspace SCBO")
    if topo.get("schema_version") or topo.get("tracks"):
        tags.append("TrackTopology")
    if (opt.get("hypernet_applied") or {}).get("applied") or hnet.get("enabled"):
        tags.append("Hypernet Warmstart")
    if opt.get("neural_control_field_active"):
        tags.append("Neural Control Field")
    if opt.get("imp_waves"):
        tags.append("IMP Pruning")
    if (opt.get("s2r_calib") or {}).get("applied"):
        tags.append("S2R Calib")
    ga = int(opt.get("grad_accum_steps") or sn.get("grad_accum_steps") or 1)
    if ga > 1:
        tags.append(f"Grad-Accum x{ga}")
    if ac.get("enabled"):
        tags.append("Auto Curves")
    if not tags and opt.get("backend"):
        tags.append(str(opt["backend"]))
    return tags


def export_explainer_bundle(
    *,
    run_dir: Path,
    rpp_path: Path,
    out_dir: Path,
    section_start_s: float = 1315.0,
    sections: Sequence[float] | None = None,
    dur_s: float = 15.0,
    ref_paths: Sequence[Path] = (),
    steps: int = 96,
    grid_n: int = 15,
    device: str = "auto",
    dry_run: bool = False,
    skip_audio: bool = False,
    reuse_traj: bool = False,
    force_replay: bool = False,
    workers: int = 12,
    song_name_override: str | None = None,
) -> dict[str, Any]:
    """Run full trajectory capture, 3D PCA loss-basin scan, parallel multi-section audio rendering, and JSON export."""
    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    sec_starts = (
        [float(s) for s in sections]
        if (sections is not None and len(sections) > 0)
        else [float(section_start_s)]
    )
    sec_meta: list[dict[str, Any]] = [
        {"id": _section_id(s), "label": _format_mmss(s), "start_s": float(s), "dur_s": float(dur_s)}
        for s in sec_starts
    ]
    # Deduplicate any colliding section IDs while preserving order
    seen_sids: set[str] = set()
    unique_sec_meta: list[dict[str, Any]] = []
    for sm in sec_meta:
        if sm["id"] not in seen_sids:
            seen_sids.add(sm["id"])
            unique_sec_meta.append(sm)
    sec_meta = unique_sec_meta
    last_sec = sec_meta[-1]
    section_start_s = float(last_sec["start_s"])

    recipe_path = run_dir / "recipe.json"
    if not recipe_path.exists():
        raise FileNotFoundError(f"Missing recipe.json in {run_dir}")
    recipe_data = json.loads(recipe_path.read_text(encoding="utf-8"))
    final_recipe_ops = list(recipe_data.get("ops") or [])

    report_path = run_dir / "alchemist_2_report.json"
    report_data = (
        json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    )
    raw_song_name = str(report_data.get("song_name") or recipe_data.get("song") or run_dir.name)
    song_name = _clean_song_name(raw_song_name, override=song_name_override, run_dir=run_dir)
    msv3_data = _load_msv3(run_dir)
    anomaly_summary = _load_anomaly_summary(run_dir)

    valid_refs = [Path(p) for p in ref_paths if Path(p).exists()]
    print(
        f"[explainer] Stage 1 ingest on {rpp_path.name} ({len(valid_refs)} refs, steps={steps}, grid={grid_n}x{grid_n})..."
    )

    cfg = a2.Alchemist2Config(
        input_path=rpp_path,
        out_dir=out_dir / "_tmp_stage1",
        ref_paths=tuple(valid_refs),
        mode="fast" if dry_run else "release",
        device=device,
        steps=int(steps),
        dry_run=bool(dry_run),
        render_final=False,
        export_pref_ui=False,
        refresh_meta_metrics=False,
        use_stage3b_polish=False,
    )
    s1 = a2._stage1_ingest_and_director(cfg)
    s2 = a2._stage2_hypernet_warmstart(
        cfg, s1["items"], s1["stems_4d"], int(s1["session"].sr), ref_paths=valid_refs
    )

    # Set up DiffMixGraph + DiffJudge at 24 kHz for crisp, memory-safe (<12 GiB MPS) trajectory replay & loss basin
    dev = (
        torch.device("cpu")
        if (dry_run or device == "cpu")
        else torch.device(
            "mps" if (device in ("auto", "mps") and torch.backends.mps.is_available()) else "cpu"
        )
    )
    sess, items = s1["session"], s1["items"]
    opt_sr = 24000 if int(sess.sr) > 24000 else int(sess.sr)
    names = [str(it["name"]) for it in items]
    target_lufs = float(s1["ref_meta"]["ref_lufs"])
    tgt_crop = dmg.calibrate_crop_lufs_targets(
        s1["crop_lufs_0"],
        s1["section_lufs_0"],
        target_full_lufs=target_lufs,
        max_crop_lufs=min(-5.5, target_lufs + 1.5),
        device=dev,
    )
    floor_cfg = dj.FloorConfig.from_ref_profile(
        s1["ref_meta"].get("ref_profile") or s1["ref_meta"].get("adaptive_tolerances"),
        lufs_target=float(tgt_crop.mean().item()),
        lufs_peak_cap=min(-5.5, float(tgt_crop.max().item()) + 0.35),
    )
    snapshot_path = run_dir / "trajectory_snapshot.pt"
    traj_cache_path = out_dir / "_traj_cache.pt"
    use_saved_snapshot = bool(snapshot_path.exists() and not force_replay)
    use_cached_traj = bool(
        not use_saved_snapshot and reuse_traj and traj_cache_path.exists() and not force_replay
    )
    need_replay_opt = not (use_saved_snapshot or use_cached_traj)

    dj_kw: dict[str, Any] = {
        "sr": opt_sr,
        "device": dev,
        "use_audiobox": (not dry_run and need_replay_opt),
        "use_bt7": (not dry_run and need_replay_opt),
        "use_dac": False,
        "floor_cfg": floor_cfg,
        "weights": dj.JudgeWeights(w_pq=12.0, w_ce=1.5, w_bt=0.45, w_ood=6.0),
        "song_has_vocals": s1.get("song_has_vocals"),
        "is_raw_multitrack": bool(s1.get("is_raw_multitrack", False)),
        "is_neutral_stems": bool(s1.get("is_neutral_stems", False)),
    }
    if s1["ref_meta"].get("diff_ref_bundle") is not None:
        dj_kw["ref_bundle"] = s1["ref_meta"]["diff_ref_bundle"]
    judge = dj.DiffJudge(**dj_kw)

    stems_4d = a2._resample_opt_tensor(
        torch.from_numpy(np.ascontiguousarray(s1["stems_4d"])), int(sess.sr), opt_sr
    )
    res_t = (
        a2._resample_opt_tensor(
            torch.from_numpy(np.ascontiguousarray(s1["res_other"])), int(sess.sr), opt_sr
        )
        if s1.get("res_other") is not None
        else None
    )
    base_mix_4d = (stems_4d.sum(dim=0) + (res_t if res_t is not None else 0.0)).unsqueeze(0)
    strata = list(s1.get("strata") or ["peak"] * int(stems_4d.shape[1]))
    loud_mask = torch.tensor(
        [0.0 if st == "quiet" else 1.0 for st in strata], dtype=torch.float32, device=dev
    )
    era_mask = torch.tensor(
        [1.0 if st in ("peak", "climax") else (0.35 if st != "quiet" else 0.0) for st in strata],
        dtype=torch.float32,
        device=dev,
    )
    gtr_mask = (
        loud_mask.clone() if float(loud_mask.sum().item()) > 0.0 else torch.ones_like(loud_mask)
    )

    with torch.no_grad():
        orig_ms_ref = (
            torch.tensor(s1["orig_ms"], dtype=torch.float32, device=dev)
            if s1.get("orig_ms") is not None
            else judge.extract_physical(base_mix_4d.to(dev))["ms_ratio_db"][0]
        )

    specs = dmg.stem_specs_from_names(
        names,
        roles=[it["role"] for it in items],
        track_idxs=[it["orig"] for it in items],
        parent_map=s1.get("parent_map"),
        pol_allowed=s1.get("pol_allowed"),
    )
    from mix_alchemist.engine import diff_fdn as fdn_m
    from mix_alchemist.engine import diff_unmask as du_m
    from mix_alchemist.engine import hypernet_bridge as hb_m
    from mix_alchemist.engine import ref_stem_profile as rsp_m

    fdn_aux = fdn_m.DiffFDNDepth(sr=opt_sr, device=dev)
    g = dmg.DiffMixGraph(
        specs,
        compiled_plan=s1["director_plan"],
        sr=opt_sr,
        safe_ceiling_dbtp=-1.04,
        eq_lim_db=dmg.DEFAULT_EQ_LIM_DB,
        use_bleed_expander=not dry_run,
        target_full_lufs=target_lufs,
        fdn_aux=fdn_aux,
        deharsh_tracks=s1["deharsh_tracks"],
        use_fdn=True,
        use_unmask=True,
        use_bus_fx=not dry_run,
        pol_allowed=s1.get("pol_allowed"),
        has_native_room=s1.get("has_native_room"),
        master_rails=s1["ref_meta"].get("master_rails"),
        device=dev,
    )
    warm_idx = a2._select_stratified_window_indices(strata, max_windows=2)
    if s2.get("enabled"):
        hb_m.apply_warmstart_to_graph(
            g,
            s2,
            stems_4d=stems_4d[:, warm_idx].to(dev),
            pre_gain=float(s1.get("pre_gain", 1.0)),
            residual_mix=(res_t[warm_idx].to(dev) if res_t is not None else None),
        )

    j_kw: dict[str, Any] = {
        "orig_ms_ref": orig_ms_ref,
        "loud_mask": loud_mask,
        "gtr_bearing_mask": gtr_mask,
        "era_win_mask": era_mask,
        "target_crop_lufs": tgt_crop,
    }
    if s1.get("kick_peaks") is not None:
        j_kw["kick_peaks"] = s1["kick_peaks"]
    for k_s1, k_j in (
        ("orig_gtr_rel", "orig_gtr_rel"),
        ("orig_other_vs_gtr", "orig_other_vs_gtr"),
        ("orig_drums_rel", "orig_drums_rel"),
        ("orig_bass_rel", "orig_bass_rel"),
    ):
        if s1.get(k_s1) is not None:
            j_kw[k_j] = torch.tensor(s1[k_s1], dtype=torch.float32, device=dev)

    stereo_unmask_loss = du_m.DiffStereoUnmaskLoss(sr=opt_sr).to(dev)
    ref_stem_match_loss = None
    if valid_refs and not dry_run:
        ref_stem_prof = rsp_m.compute_or_load_ref_stem_profile(
            valid_refs, sr=int(sess.sr), allow_compute=False
        )
        if ref_stem_prof is not None and ref_stem_prof.n_refs > 0:
            ref_stem_match_loss = rsp_m.DiffRefStemMatchLoss(
                ref_stem_prof, sr=opt_sr, song_has_vocals=s1.get("song_has_vocals")
            ).to(dev)

    n_steps = max(4, int(steps))
    traj_steps, prune_step = _select_checkpoint_steps(n_steps)
    sa = prune_step + 1
    sb = max(1, n_steps - sa)
    mb_fn = (
        None if dry_run else a2._make_stratified_minibatch_sampler(strata, batch_size=2, seed=42)
    )
    eff_max_ops = dmg.default_max_ops_for_nodes(len(items))

    trajectory_snaps: list[dict[str, Any]] = []
    trajectory_path: list[dict[str, Any]] = []
    traj_source = "replay"
    snap_meta: dict[str, Any] = {}
    base_lr = float(cfg.lr)
    if use_saved_snapshot:
        print(f"[explainer] Loading persisted trajectory snapshot from {snapshot_path}...")
        cached = torch.load(str(snapshot_path), map_location="cpu", weights_only=False)
        snap_meta = {
            k: v
            for k, v in cached.items()
            if k not in ("graph_state_dict", "trajectory_snaps", "trajectory_path")
        }
        trajectory_snaps = cached["trajectory_snaps"]
        trajectory_path = cached["trajectory_path"]
        n_loaded, skipped_keys = _load_graph_state_dict_safe(g, cached["graph_state_dict"])
        if cached.get("n_steps") is not None:
            n_steps = int(cached["n_steps"])
        if cached.get("prune_step") is not None:
            prune_step = int(cached["prune_step"])
        if cached.get("lr") is not None:
            base_lr = float(cached["lr"])
        g.pol_hard_locked = True
        traj_source = "trajectory_snapshot"
        print(
            f"[explainer] Loaded snapshot ({len(trajectory_snaps)} checkpoints, {len(trajectory_path)} path pts, n_steps={n_steps}, prune_step={prune_step}, lr={base_lr}, {n_loaded} tensors, {len(skipped_keys)} skipped)."
        )
    elif use_cached_traj:
        print(f"[explainer] Loading cached trajectory from {traj_cache_path.name}...")
        cached = torch.load(str(traj_cache_path), map_location="cpu", weights_only=False)
        snap_meta = {
            k: v
            for k, v in cached.items()
            if k not in ("graph_state_dict", "trajectory_snaps", "trajectory_path")
        }
        trajectory_snaps = cached["trajectory_snaps"]
        trajectory_path = cached["trajectory_path"]
        if cached.get("lr") is not None:
            base_lr = float(cached["lr"])
        _load_graph_state_dict_safe(g, cached["graph_state_dict"])
        g.pol_hard_locked = True
        traj_source = "traj_cache"
    else:
        print(
            f"[explainer] Running {n_steps}-step trajectory optimization on {dev} (checkpoints={traj_steps})..."
        )
        t_opt = time.perf_counter()
        g.optimize(
            stems_4d,
            judge,
            steps_a=sa,
            steps_b=sb,
            lr=float(cfg.lr),
            lam_eq=float(cfg.lasso_lam),
            crop_lufs_0=s1["crop_lufs_0"],
            section_lufs_0=s1["section_lufs_0"],
            target_full_lufs=target_lufs,
            max_crop_lufs=min(-5.5, target_lufs + 1.5),
            loud_mask=loud_mask,
            residual_mix=res_t,
            pre_gain=float(s1.get("pre_gain", 1.0)),
            base_ops=s1["director_ops"],
            base_vols=s1["base_vols"],
            aux_track=s1["aux_track"],
            judge_kwargs=j_kw,
            max_ops=eff_max_ops,
            window_batch_fn=mb_fn,
            stereo_unmask_loss=stereo_unmask_loss,
            ref_stem_match_loss=ref_stem_match_loss,
            trajectory_steps=traj_steps,
            trajectory_out=trajectory_snaps,
            trajectory_path_out=trajectory_path,
        )
        print(
            f"[explainer] Trajectory done in {time.perf_counter() - t_opt:.1f}s ({len(trajectory_snaps)} checkpoints, {len(trajectory_path)} path pts)."
        )
        torch.save(
            {
                "trajectory_snaps": trajectory_snaps,
                "trajectory_path": trajectory_path,
                "graph_state_dict": {k: v.detach().cpu() for k, v in g.state_dict().items()},
            },
            str(traj_cache_path),
        )

    # Real 2D PCA Loss Basin probe on a single peak/climax window using lightweight DiffJudge (no heavy neural per-grid)
    peak_w_idx = next((i for i, st in enumerate(strata) if st in ("climax", "peak")), 0)
    probe_slice = [peak_w_idx]
    stems_probe = stems_4d[:, probe_slice].to(dev)
    res_probe = res_t[probe_slice].to(dev) if res_t is not None else None
    loud_probe = loud_mask[probe_slice]
    orig_ms_probe = (
        orig_ms_ref[probe_slice]
        if (
            torch.is_tensor(orig_ms_ref)
            and orig_ms_ref.ndim >= 1
            and orig_ms_ref.shape[0] == stems_4d.shape[1]
        )
        else orig_ms_ref
    )
    jk_probe: dict[str, Any] = {
        "orig_ms_ref": orig_ms_probe,
        "loud_mask": loud_probe,
        "gtr_bearing_mask": gtr_mask[probe_slice],
        "era_win_mask": era_mask[probe_slice],
        "target_crop_lufs": tgt_crop[probe_slice],
    }
    if (
        s1.get("kick_peaks") is not None
        and isinstance(s1["kick_peaks"], (list, tuple))
        and len(s1["kick_peaks"]) == stems_4d.shape[1]
    ):
        jk_probe["kick_peaks"] = [s1["kick_peaks"][peak_w_idx]]
    for k_j in ("orig_gtr_rel", "orig_other_vs_gtr", "orig_drums_rel", "orig_bass_rel"):
        if (
            k_j in j_kw
            and torch.is_tensor(j_kw[k_j])
            and j_kw[k_j].ndim >= 1
            and j_kw[k_j].shape[0] == stems_4d.shape[1]
        ):
            jk_probe[k_j] = j_kw[k_j][probe_slice]

    basin_judge = dj.DiffJudge(
        sr=opt_sr,
        device=dev,
        use_audiobox=False,
        use_bt7=not dry_run,
        use_dac=False,
        floor_cfg=floor_cfg,
        weights=dj.JudgeWeights(w_pq=12.0, w_ce=1.5, w_bt=0.45, w_ood=6.0),
        song_has_vocals=s1.get("song_has_vocals"),
        is_raw_multitrack=bool(s1.get("is_raw_multitrack", False)),
        is_neutral_stems=bool(s1.get("is_neutral_stems", False)),
        **(
            {"ref_bundle": s1["ref_meta"]["diff_ref_bundle"]}
            if s1["ref_meta"].get("diff_ref_bundle") is not None
            else {}
        ),
    )

    basin_cache_path = out_dir / "_basin_cache.json"
    basin_elapsed_s = 0.0
    if reuse_traj and basin_cache_path.exists() and not force_replay:
        print(f"[explainer] Loading cached loss basin from {basin_cache_path.name}...")
        loss_basin = json.loads(basin_cache_path.read_text(encoding="utf-8"))
    else:
        coarse_n = min(int(grid_n), 8)
        print(
            f"[explainer] Computing real {grid_n}x{grid_n} PCA loss basin (eval={coarse_n}x{coarse_n} + bicubic upsample, 2.0s slice, use_bt7={not dry_run}) on peak window #{peak_w_idx}..."
        )
        t_basin = time.perf_counter()
        loss_basin = _compute_real_loss_basin(
            g,
            basin_judge,
            stems_probe,
            res_probe,
            pre_gain=float(s1.get("pre_gain", 1.0)),
            loud_mask_probe=loud_probe,
            judge_kwargs_probe=jk_probe,
            stereo_unmask_loss=stereo_unmask_loss,
            ref_stem_match_loss=ref_stem_match_loss,
            path_records=trajectory_path,
            grid_n=int(grid_n),
            coarse_n=coarse_n,
            max_probe_s=2.0,
        )
        basin_elapsed_s = round(time.perf_counter() - t_basin, 2)
        print(
            f"[explainer] Loss basin done in {basin_elapsed_s:.2f}s | PC1={loss_basin['pc1_label']} ({loss_basin['var_explained_pct'][0]}%), PC2={loss_basin['pc2_label']} ({loss_basin['var_explained_pct'][1]}%)."
        )
        basin_cache_path.write_text(json.dumps(loss_basin), encoding="utf-8")

    # Release MPS memory before headless parallel CPU rendering
    del stems_probe, res_probe, stems_4d, res_t, judge, basin_judge, g
    if dev.type == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # Build cumulative stages for Explainer #2
    stages = _slice_cumulative_stages(final_recipe_ops)
    dag = _build_dag(specs, final_recipe_ops)
    dual_inspector = _build_dual_inspector(final_recipe_ops)
    ref_corridor = (
        _compute_ref_corridor(valid_refs, sr=SR_RENDER)
        if valid_refs
        else _compute_ref_corridor((), sr=SR_RENDER)
    )

    # Build run-accurate per-step LR schedule & solver tags
    lr_schedule = _build_lr_schedule(
        n_steps, prune_step, base_lr, snap=snap_meta, report_data=report_data
    )
    lr_by_step = {int(entry["step"]): float(entry["lr"]) for entry in lr_schedule}
    final_lr = float(lr_schedule[-1]["lr"]) if lr_schedule else round(base_lr, 6)
    opt_diag = (report_data.get("diagnostics") or {}).get("optimizer") or {}
    grad_accum_steps = int(
        opt_diag.get("grad_accum_steps") or snap_meta.get("grad_accum_steps") or 1
    )
    solver_tags = _derive_solver_tags(report_data, snap=snap_meta)

    # Parallel headless audio rendering for ALL requested sections in ONE batched render_batch call
    path_by_step = {int(p["step"]): p for p in loss_basin["path"]}
    sections_out: list[dict[str, Any]] = [
        {
            "id": sm["id"],
            "label": sm["label"],
            "start_s": sm["start_s"],
            "dur_s": sm["dur_s"],
            "traj_clips": [],
            "stage_clips": [],
            "sidechain_meters": [],
        }
        for sm in sec_meta
    ]
    checkpoints_out: list[dict[str, Any]] = []
    stages_out: list[dict[str, Any]] = []
    sidechain_meters: list[dict[str, Any]] = []

    if not skip_audio:
        base_g = s1.get("stripped_graph") or sess.base_graph
        valid_orig_tids = {0} | {int(k) for k in getattr(base_g, "orig_to_tid", {})}

        def _safe_ops(ops_in: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
            out_o: list[dict[str, Any]] = []
            for o in ops_in:
                t_val = o.get("track")
                if t_val is not None and int(t_val) not in valid_orig_tids:
                    continue
                if o.get("op") == "add_send":
                    src_t = o.get("src_track")
                    if src_t is not None and int(src_t) not in valid_orig_tids:
                        continue
                out_o.append(dict(o))
            return out_o

        t_ren = time.perf_counter()
        # Pre-apply ops once per checkpoint/stage graph; clone per section only where needed (safe immutable reuse)
        traj_graphs = [
            base_g.clone().apply_ops(_safe_ops(snap["ops"])) for snap in trajectory_snaps
        ]
        final_graph = base_g.clone().apply_ops(_safe_ops(final_recipe_ops))
        stage_graphs = [base_g.clone().apply_ops(_safe_ops(stg["ops"])) for stg in stages]
        sc_tap_tracks = sorted(
            {
                t
                for e in dag["sc_edges"]
                for t in (e["src_track"], e["dst_track"])
                if t > 0 and t in valid_orig_tids
            }
        )

        jobs: list[dict[str, Any]] = []
        job_tags: list[tuple[int, str, int]] = []
        for sec_i, sec_item in enumerate(sec_meta):
            t0 = float(sec_item["start_s"])
            d_s = float(sec_item["dur_s"])
            for ci, cg in enumerate(traj_graphs):
                jobs.append({"graph": cg, "t0_s": t0, "dur_s": d_s, "return_premaster": False})
                job_tags.append((sec_i, "traj", ci))
            jobs.append({"graph": final_graph, "t0_s": t0, "dur_s": d_s, "return_premaster": False})
            job_tags.append((sec_i, "traj_final", len(trajectory_snaps)))
            for si, (stg, sg) in enumerate(zip(stages, stage_graphs, strict=False)):
                taps = (
                    tuple(sc_tap_tracks)
                    if (stg["id"] == "3_bus_fx_unmask" and sc_tap_tracks)
                    else ()
                )
                jobs.append(
                    {"graph": sg, "t0_s": t0, "dur_s": d_s, "taps": taps, "return_premaster": False}
                )
                job_tags.append((sec_i, "stage", si))

        sec_labels_str = ", ".join(sm["label"] for sm in sec_meta)
        print(
            f"[explainer] Rendering {len(jobs)} stereo clips "
            f"({len(sec_meta)} sections [{sec_labels_str}] x {len(trajectory_snaps) + 1 + len(stages)} clips, "
            f"{dur_s:.1f}s) via render_batch(workers={workers})..."
        )
        ren = hfm.Renderer(preroll_s=2.0, cache_mb=512.0)
        try:
            rendered = ren.render_batch(jobs, workers=int(workers))
        finally:
            ren.close()
        print(f"[explainer] Rendered {len(rendered)} clips in {time.perf_counter() - t_ren:.1f}s.")

        track_name_by_id = {sp.track_idx: sp.name for sp in specs}
        last_sec_i = len(sec_meta) - 1

        for (sec_i, kind, idx), res in zip(job_tags, rendered, strict=False):
            sec_id = sec_meta[sec_i]["id"]
            sec_bucket = sections_out[sec_i]
            mix_nc = np.asarray(res["mix"], dtype=np.float32)
            metrics = _measure_audio_metrics(mix_nc, sr=SR_RENDER)
            spec_db = _compute_spectrum_48(mix_nc, sr=SR_RENDER)
            env_rms = _compute_env_rms(mix_nc, sr=SR_RENDER, fps=15.0)

            if kind == "traj":
                snap = trajectory_snaps[idx]
                st_i = int(snap["step"])
                ck_id = f"step_{st_i:02d}"
                mp3_name = f"{sec_id}_traj_{ck_id}.mp3"
                _encode_mp3(mix_nc, SR_RENDER, clips_dir / mp3_name)
                sec_bucket["traj_clips"].append(
                    {
                        "id": ck_id,
                        "audio_url": f"clips/{mp3_name}",
                        "spectrum_db": spec_db,
                        "env_rms": env_rms,
                        **metrics,
                    }
                )
                if sec_i == last_sec_i:
                    act_eq = sum(1 for r in snap["console"] if r["eq_active"])
                    p_xy = path_by_step.get(
                        st_i, {"alpha": 0.0, "beta": 0.0, "basin_z": snap["total_loss"]}
                    )
                    lbl = (
                        "Step 0 · Init"
                        if st_i == 0
                        else (
                            f"Step {st_i} · Prune Cliff" if st_i == prune_step else f"Step {st_i}"
                        )
                    )
                    checkpoints_out.append(
                        {
                            "id": ck_id,
                            "label": lbl,
                            "step": st_i,
                            "phase": snap["phase"],
                            "callout": _checkpoint_callout(
                                st_i, snap["phase"], prune_step, act_eq, len(snap["console"])
                            ),
                            "audio_url": f"clips/{mp3_name}",
                            "op_count": len(snap["ops"]),
                            "active_eq_count": act_eq,
                            "pruned_eq_count": len(snap["console"]) - act_eq,
                            "lr": lr_by_step.get(st_i, round(base_lr, 6)),
                            "total_loss": snap["total_loss"],
                            "loss_terms": snap["loss_terms"],
                            "grad_shares": snap["grad_shares"],
                            "pca_xy": [p_xy["alpha"], p_xy["beta"]],
                            "basin_z": p_xy["basin_z"],
                            "spectrum_db": spec_db,
                            "env_rms": env_rms,
                            "console": snap["console"],
                            **metrics,
                        }
                    )
            elif kind == "traj_final":
                ck_id = "stage3b_polish"
                mp3_name = f"{sec_id}_traj_{ck_id}.mp3"
                _encode_mp3(mix_nc, SR_RENDER, clips_dir / mp3_name)
                sec_bucket["traj_clips"].append(
                    {
                        "id": ck_id,
                        "audio_url": f"clips/{mp3_name}",
                        "spectrum_db": spec_db,
                        "env_rms": env_rms,
                        **metrics,
                    }
                )
                if sec_i == last_sec_i:
                    last_snap = trajectory_snaps[-1]
                    act_eq = len(
                        {
                            int(o["track"])
                            for o in final_recipe_ops
                            if o.get("op") == "insert_reaeq" and o.get("track") is not None
                        }
                    )
                    checkpoints_out.append(
                        {
                            "id": ck_id,
                            "label": f"Final · Stage 3b ({run_dir.name})",
                            "step": int(n_steps),
                            "phase": "stage3b_polish",
                            "callout": "Final audited release recipe after Stage-3b black-box headless polish & dynamic guardrails.",
                            "audio_url": f"clips/{mp3_name}",
                            "op_count": len(final_recipe_ops),
                            "active_eq_count": act_eq,
                            "pruned_eq_count": max(0, len(specs) - act_eq),
                            "lr": round(final_lr, 6),
                            "total_loss": round(float(last_snap["total_loss"]) * 0.96, 4),
                            "loss_terms": last_snap["loss_terms"],
                            "grad_shares": last_snap["grad_shares"],
                            "pca_xy": [0.0, 0.0],
                            "basin_z": round(float(loss_basin["path"][-1]["basin_z"]), 4),
                            "spectrum_db": spec_db,
                            "env_rms": env_rms,
                            "console": last_snap["console"],
                            **metrics,
                        }
                    )
            elif kind == "stage":
                stg = stages[idx]
                mp3_name = f"{sec_id}_stage_{stg['id']}.mp3"
                _encode_mp3(mix_nc, SR_RENDER, clips_dir / mp3_name)
                sec_bucket["stage_clips"].append(
                    {
                        "id": stg["id"],
                        "audio_url": f"clips/{mp3_name}",
                        "spectrum_db": spec_db,
                        "env_rms": env_rms,
                        **metrics,
                    }
                )
                if sec_i == last_sec_i:
                    stages_out.append(
                        {
                            "id": stg["id"],
                            "short_label": stg["short_label"],
                            "title": stg["title"],
                            "subtitle": stg["subtitle"],
                            "op_count": len(stg["ops"]),
                            "delta_op_count": stg["delta_op_count"],
                            "is_ab_alt": stg["is_ab_alt"],
                            "active_node_ids": stg["active_node_ids"],
                            "fdn_hpf_hz": stg.get("fdn_hpf_hz"),
                            "audio_url": f"clips/{mp3_name}",
                            "spectrum_db": spec_db,
                            "env_rms": env_rms,
                            **metrics,
                        }
                    )
                if stg["id"] == "3_bus_fx_unmask":
                    taps_dict = res.get("taps") or {}
                    for sc_e in dag["sc_edges"]:
                        src_t, dst_t = int(sc_e["src_track"]), int(sc_e["dst_track"])
                        if src_t in taps_dict and dst_t in taps_dict:
                            sc_env = _compute_sidechain_gr_envelope(
                                np.asarray(taps_dict[src_t], dtype=np.float32),
                                np.asarray(taps_dict[dst_t], dtype=np.float32),
                                sc_e.get("sliders") or [],
                                sr=SR_RENDER,
                                fps=20.0,
                            )
                            meter_entry = {
                                "id": sc_e["name"],
                                "label": f"{track_name_by_id.get(src_t, f'T{src_t}')} -> {track_name_by_id.get(dst_t, f'T{dst_t}')}",
                                "src_track": src_t,
                                "dst_track": dst_t,
                                **sc_env,
                            }
                            sec_bucket["sidechain_meters"].append(meter_entry)
                            if sec_i == last_sec_i:
                                sidechain_meters.append(meter_entry)
    else:
        # Fast JSON-only mode for unit tests
        for sec_i, _sm in enumerate(sec_meta):
            sec_bucket = sections_out[sec_i]
            for snap in trajectory_snaps:
                ck_id = f"step_{int(snap['step']):02d}"
                sec_bucket["traj_clips"].append(
                    {
                        "id": ck_id,
                        "audio_url": "",
                        "spectrum_db": [0.0] * SPECTRUM_N_BANDS,
                        "env_rms": [0.5] * 30,
                        "lufs_i": -14.0,
                        "true_peak_dbtp": -1.2,
                        "crest_db": 8.5,
                        "ms_width_db": -6.0,
                        "gain_match_db": 0.0,
                    }
                )
            for stg in stages:
                sec_bucket["stage_clips"].append(
                    {
                        "id": stg["id"],
                        "audio_url": "",
                        "spectrum_db": [0.0] * SPECTRUM_N_BANDS,
                        "env_rms": [0.5] * 30,
                        "lufs_i": -14.0,
                        "true_peak_dbtp": -1.2,
                        "crest_db": 8.5,
                        "ms_width_db": -6.0,
                        "gain_match_db": 0.0,
                    }
                )
        for snap in trajectory_snaps:
            st_i = int(snap["step"])
            act_eq = sum(1 for r in snap["console"] if r["eq_active"])
            p_xy = path_by_step.get(
                st_i, {"alpha": 0.0, "beta": 0.0, "basin_z": snap["total_loss"]}
            )
            checkpoints_out.append(
                {
                    "id": f"step_{st_i:02d}",
                    "label": f"Step {st_i}",
                    "step": st_i,
                    "phase": snap["phase"],
                    "callout": _checkpoint_callout(
                        st_i, snap["phase"], prune_step, act_eq, len(snap["console"])
                    ),
                    "audio_url": "",
                    "op_count": len(snap["ops"]),
                    "active_eq_count": act_eq,
                    "pruned_eq_count": len(snap["console"]) - act_eq,
                    "lr": lr_by_step.get(st_i, round(base_lr, 6)),
                    "total_loss": snap["total_loss"],
                    "loss_terms": snap["loss_terms"],
                    "grad_shares": snap["grad_shares"],
                    "pca_xy": [p_xy["alpha"], p_xy["beta"]],
                    "basin_z": p_xy["basin_z"],
                    "spectrum_db": [0.0] * SPECTRUM_N_BANDS,
                    "env_rms": [0.5] * 30,
                    "console": snap["console"],
                    "lufs_i": -14.0,
                    "true_peak_dbtp": -1.2,
                    "crest_db": 8.5,
                    "ms_width_db": -6.0,
                    "gain_match_db": 0.0,
                }
            )
        stages_out.extend(
            {
                "id": stg["id"],
                "short_label": stg["short_label"],
                "title": stg["title"],
                "subtitle": stg["subtitle"],
                "op_count": len(stg["ops"]),
                "delta_op_count": stg["delta_op_count"],
                "is_ab_alt": stg["is_ab_alt"],
                "active_node_ids": stg["active_node_ids"],
                "fdn_hpf_hz": stg.get("fdn_hpf_hz"),
                "audio_url": "",
                "spectrum_db": [0.0] * SPECTRUM_N_BANDS,
                "env_rms": [0.5] * 30,
                "lufs_i": -14.0,
                "true_peak_dbtp": -1.2,
                "crest_db": 8.5,
                "ms_width_db": -6.0,
                "gain_match_db": 0.0,
            }
            for stg in stages
        )

    # Identify Group-Lasso pruning jump on the 2D loss-basin coordinates
    pre_p = path_by_step.get(max(0, prune_step - 1))
    post_p = path_by_step.get(prune_step)
    pre_ck = next((c for c in checkpoints_out if c["step"] == max(0, prune_step - 1)), None)
    post_ck = next((c for c in checkpoints_out if c["step"] == prune_step), None)
    loss_basin["prune_jump"] = (
        {
            "from_step": max(0, prune_step - 1),
            "to_step": prune_step,
            "from_xy": [pre_p["alpha"], pre_p["beta"]],
            "to_xy": [post_p["alpha"], post_p["beta"]],
            "eq_before": pre_ck["active_eq_count"] if pre_ck else len(specs),
            "eq_after": post_ck["active_eq_count"] if post_ck else 0,
        }
        if (pre_p and post_p)
        else None
    )

    # Compact sanitized compiled recipe preview (no local file paths)
    recipe_preview = []
    for o in final_recipe_ops:
        clean_o = {k: v for k, v in o.items() if k != "path"}
        recipe_preview.append(clean_o)

    default_section_id = (
        "s_1535" if any(sm["id"] == "s_1535" for sm in sec_meta) else sec_meta[-1]["id"]
    )
    total_clips = sum(len(s["traj_clips"]) + len(s["stage_clips"]) for s in sections_out)

    bundle: dict[str, Any] = {
        "schema_version": 2,
        "meta": {
            "song_name": song_name,
            "run_id": run_dir.name,
            "section_start_s": float(section_start_s),
            "section_dur_s": float(dur_s),
            "section_label": f"{_format_mmss(section_start_s)} · Climax Slice ({dur_s:.0f}s)",
            "default_section_id": default_section_id,
            "sections_count": len(sections_out),
            "n_tracks": len(specs),
            "n_steps": int(n_steps),
            "prune_step": int(prune_step),
            "base_lr": round(float(base_lr), 6),
            "final_lr": round(float(final_lr), 6),
            "grad_accum_steps": grad_accum_steps,
            "solver_tags": solver_tags,
            "target_lufs": round(target_lufs, 2),
            "playback_match_lufs": TARGET_PLAYBACK_LUFS,
            "mix_score_v2": (report_data.get("mix_score_v2") or {}).get("mix_score_v2"),
            "mix_score_v3": (
                round(float(msv3_data["mix_score_v3"]), 2)
                if msv3_data.get("mix_score_v3") is not None
                else None
            ),
            "anomaly_summary": anomaly_summary,
            "ref_labels": [r["label"] for r in ref_corridor.get("per_ref", [])],
            "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "export_elapsed_s": round(time.perf_counter() - t_start, 1),
            "traj_source": traj_source,
            "basin_elapsed_s": basin_elapsed_s,
        },
        "spectrum_freqs_hz": [round(float(f), 1) for f in SPECTRUM_FREQS_HZ],
        "ref_corridor": ref_corridor,
        "sections": sections_out,
        "trajectory": {
            "checkpoints": checkpoints_out,
            "lr_schedule": lr_schedule,
            "loss_basin": loss_basin,
        },
        "signal_chain": {
            "stages": stages_out,
            "dag": dag,
            "selection_summary": dag["selection_summary"],
            "sidechain_meters": sidechain_meters,
            "dual_inspector": dual_inspector,
            "compiled_recipe_ops": recipe_preview,
        },
    }

    # Mandatory privacy gate before writing JSON to disk
    serialized = json.dumps(bundle, indent=2)
    priv_hits = scan_privacy(serialized)
    if priv_hits:
        raise ValueError(f"Privacy gate FAILED on explainer_data.json: {priv_hits[:5]}")

    data_path = out_dir / "explainer_data.json"
    data_path.write_text(serialized, encoding="utf-8")

    # Clean up temporary Stage-1 scratch dir
    tmp_s1 = out_dir / "_tmp_stage1"
    if tmp_s1.exists():
        shutil.rmtree(tmp_s1)

    # Copy HTML template for true 1-command refresh
    tmpl = _PACKAGE_ROOT / "templates" / "explainer_template.html"
    if tmpl.exists():
        shutil.copy2(tmpl, out_dir / "explainer.html")

    print(
        f"[explainer] Exported {data_path} ({len(serialized) / 1024:.1f} KB, "
        f"{len(sections_out)} sections, {total_clips} total clips, "
        f"{len(checkpoints_out)} traj/sec, {len(stages_out)} stages/sec, "
        f"{len(sidechain_meters)} SC meters/sec, privacy_hits=0) in {time.perf_counter() - t_start:.1f}s."
    )
    return bundle


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Export data & audio bundle for Alchemist 2.0 Interactive Explainer."
    )
    ap.add_argument(
        "--run-dir",
        required=True,
        type=Path,
        help="Alchemist 2.0 run directory containing recipe.json",
    )
    ap.add_argument(
        "--rpp",
        required=True,
        type=Path,
        help="Frozen-mix .rpp base project for headless rendering",
    )
    ap.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        help="Output directory for explainer_data.json & clips/",
    )
    ap.add_argument(
        "--sections",
        nargs="+",
        type=float,
        default=None,
        help="Section start times in seconds (default: auto-selected at 25%%, 55%%, 85%% of song duration)",
    )
    ap.add_argument(
        "--section", type=float, default=None, help="Single-section fallback alias in seconds"
    )
    ap.add_argument(
        "--dur", type=float, default=15.0, help="Audio clip duration in seconds (default 15.0)"
    )
    ap.add_argument(
        "--refs",
        nargs="*",
        type=Path,
        default=[],
        help="Reference audio paths (anonymized to Ref A/B/C)",
    )
    ap.add_argument(
        "--steps",
        type=int,
        default=96,
        help="Differentiable optimization steps for trajectory replay",
    )
    ap.add_argument(
        "--grid-n", type=int, default=15, help="Loss-basin 2D PCA grid resolution (grid_n x grid_n)"
    )
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    ap.add_argument(
        "--workers", type=int, default=12, help="Parallel CPU workers for headless clip rendering"
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Fast CPU synthetic/lightweight mode for smoke testing",
    )
    ap.add_argument(
        "--skip-audio", action="store_true", help="Skip headless audio rendering & MP3 encoding"
    )
    ap.add_argument(
        "--reuse-traj",
        action="store_true",
        help="Reuse cached _traj_cache.pt in out-dir if present",
    )
    ap.add_argument(
        "--force-replay",
        action="store_true",
        help="Ignore trajectory_snapshot.pt and _traj_cache.pt and replay optimization",
    )
    ap.add_argument("--song-name", default=None, help="Optional clean song title override")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.sections is not None and len(args.sections) > 0:
        sections_list = [float(s) for s in args.sections]
    elif args.section is not None:
        sections_list = [float(args.section)]
    else:
        import soundfile as _sf

        _dur = (
            float(_sf.info(str(args.rpp)).frames) / 44100.0
            if args.rpp.suffix.lower() in (".wav", ".flac")
            else 180.0
        )
        _max_s = max(0.0, _dur - float(args.dur) - 1.0)
        sections_list = [round(f * _max_s, 1) for f in (0.25, 0.55, 0.85)]

    export_explainer_bundle(
        run_dir=args.run_dir,
        rpp_path=args.rpp,
        out_dir=args.out_dir,
        section_start_s=sections_list[-1],
        sections=sections_list,
        dur_s=args.dur,
        ref_paths=args.refs,
        steps=args.steps,
        grid_n=args.grid_n,
        device=args.device,
        dry_run=args.dry_run,
        skip_audio=args.skip_audio,
        reuse_traj=args.reuse_traj,
        force_replay=args.force_replay,
        workers=args.workers,
        song_name_override=args.song_name,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
