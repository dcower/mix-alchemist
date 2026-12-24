"""Unit tests for full_song_anomaly_scanner (synthetic 0-FP + 100%-recall + WAV parity)."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from mix_alchemist.engine.full_song_anomaly_scanner import (
    SCHEMA_VERSION,
    scan_full_song_anomalies,
    scan_waveform_arrays,
)

SR = 44100


def _make_clean_baseline(dur_s: float = 16.0, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(dur_s * SR))
    t = np.arange(n, dtype=np.float64) / SR
    # 70 Hz bass + 250 Hz guitar + wide stereo uncorrelated pad + gentle broadband texture
    bass = 0.14 * np.sin(2.0 * np.pi * 70.0 * t)
    gtr = 0.12 * np.sin(2.0 * np.pi * 250.0 * t)
    pad_l = 0.10 * np.sin(2.0 * np.pi * 520.0 * t) + 0.06 * np.sin(2.0 * np.pi * 1100.0 * t + 0.4)
    pad_r = 0.10 * np.sin(2.0 * np.pi * 523.5 * t + 1.1) + 0.06 * np.sin(
        2.0 * np.pi * 1104.0 * t + 2.0
    )
    tex_l = 0.03 * rng.standard_normal(n)
    tex_r = 0.03 * rng.standard_normal(n)
    x = np.stack([bass + gtr + pad_l + tex_l, bass + gtr + pad_r + tex_r], axis=1)
    return x.astype(np.float32)


def test_clean_baseline_zero_fp() -> None:
    ref = _make_clean_baseline()
    rep = scan_waveform_arrays(ref.copy(), SR, x_ref=ref)
    assert rep["schema_version"] == SCHEMA_VERSION
    assert rep["status"] == "PASS", f"Expected PASS, got {rep}"
    assert sum(rep["counts"].values()) == 0
    assert rep["lag_samples"] == 0


def test_commercial_0dbfs_limiter_zero_clip_fp() -> None:
    ref = _make_clean_baseline(dur_s=8.0, seed=11)
    # Hard-limit near 0.0 dBFS (peak 0.995 = -0.04 dBFS), simulating commercial masters
    loud = np.clip(ref * 5.0, -0.995, 0.995).astype(np.float32)
    rep = scan_waveform_arrays(loud, SR)
    assert rep["counts"]["sub_ceiling_clipping_burst"] == 0, f"Unexpected 0 dBFS FP: {rep}"
    assert rep["status"] == "PASS"


def test_inject_narrowband_phase_dip() -> None:
    rng = np.random.default_rng(13)
    dur_s = 16.0
    n = int(round(dur_s * SR))
    t = np.arange(n, dtype=np.float64) / SR
    tone200 = 0.28 * np.sin(2.0 * np.pi * 200.0 * t)
    pad_l = 0.08 * np.sin(2.0 * np.pi * 650.0 * t) + 0.02 * rng.standard_normal(n)
    pad_r = 0.08 * np.sin(2.0 * np.pi * 654.0 * t + 0.9) + 0.02 * rng.standard_normal(n)
    ref = np.stack([tone200 + pad_l, tone200 + pad_r], axis=1).astype(np.float32)
    mix = ref.copy()
    s, e = int(6.0 * SR), int(6.3 * SR)
    # Simulate destructive narrowband phase cancellation: inverted 200 Hz + -6 dB dip
    mix[s:e, 0] = -0.35 * tone200[s:e].astype(np.float32) + 0.5 * pad_l[s:e].astype(np.float32)
    mix[s:e, 1] = -0.35 * tone200[s:e].astype(np.float32) + 0.5 * pad_r[s:e].astype(np.float32)
    rep = scan_waveform_arrays(mix, SR, x_ref=ref)
    evs = [ev for ev in rep["timeline"] if ev["kind"] == "narrowband_phase_dip"]
    assert evs, f"Missed narrowband_phase_dip: {rep}"
    assert any(ev["severity"] == "CRITICAL" and 5.7 <= ev["t_start_s"] <= 6.2 for ev in evs), evs


def test_inject_stereo_side_collapse() -> None:
    ref = _make_clean_baseline(seed=17)
    mix = ref.copy()
    s, e = int(5.0 * SR), int(8.0 * SR)
    mid = 0.5 * (mix[s:e, 0] + mix[s:e, 1])
    side = 0.5 * (mix[s:e, 0] - mix[s:e, 1]) * (10.0 ** (-8.0 / 20.0))
    mix[s:e, 0] = mid + side
    mix[s:e, 1] = mid - side
    rep = scan_waveform_arrays(mix, SR, x_ref=ref)
    evs = [ev for ev in rep["timeline"] if ev["kind"] == "stereo_side_collapse"]
    assert evs, f"Missed stereo_side_collapse: {rep}"
    assert any(ev["severity"] == "CRITICAL" and 4.5 <= ev["t_start_s"] <= 5.5 for ev in evs), evs
    assert rep["summary_stats"]["side_collapsed_total_s"] >= 2.0


def test_inject_lr_whip_and_phase_flip() -> None:
    ref = _make_clean_baseline(seed=19)
    mix = ref.copy()
    s, e = int(7.0 * SR), int(7.4 * SR)
    # Invert R relative to L and apply +5 dB L/R whip
    mix[s:e, 0] *= 10.0 ** (2.5 / 20.0)
    mix[s:e, 1] = -mix[s:e, 1] * (10.0 ** (-2.5 / 20.0))
    rep = scan_waveform_arrays(mix, SR, x_ref=ref)
    evs = [ev for ev in rep["timeline"] if ev["kind"] == "lr_whip_and_phase_flip"]
    assert evs, f"Missed lr_whip_and_phase_flip: {rep}"
    assert any(ev["severity"] == "CRITICAL" and 6.8 <= ev["t_start_s"] <= 7.2 for ev in evs), evs


def test_inject_sub_aligned_ducking() -> None:
    ref = _make_clean_baseline(seed=23)
    mix = ref.copy()
    s, e = int(9.0 * SR), int(9.2 * SR)
    t = np.arange(e - s, dtype=np.float64) / SR
    sub_burst = (0.24 * np.sin(2.0 * np.pi * 60.0 * t)).astype(np.float32)
    # Simulate a sub-spike-triggered broadband duck relative to a louder ref hit
    mix[s:e] = mix[s:e] * 0.25 + sub_burst[:, None]
    ref[s:e] *= 1.8
    rep = scan_waveform_arrays(mix, SR, x_ref=ref)
    evs = [ev for ev in rep["timeline"] if ev["kind"] == "sub_aligned_ducking"]
    assert evs, f"Missed sub_aligned_ducking: {rep['timeline']}"
    assert any(8.8 <= ev["t_start_s"] <= 9.2 for ev in evs), evs


def test_inject_sub_ceiling_clipping_burst() -> None:
    ref = _make_clean_baseline(seed=29)
    mix = ref.copy()
    s, e = int(10.0 * SR), int(11.0 * SR)
    # Asymmetric right-channel hard-clipping wall at -1.88 dBFS (0.805)
    t = np.arange(e - s, dtype=np.float64) / SR
    mix[s:e, 1] = np.clip(1.6 * np.sin(2.0 * np.pi * 110.0 * t), -0.805, 0.805).astype(np.float32)
    mix[s:e, 0] *= 0.5
    rep = scan_waveform_arrays(mix, SR, x_ref=ref)
    evs = [ev for ev in rep["timeline"] if ev["kind"] == "sub_ceiling_clipping_burst"]
    assert evs, f"Missed sub_ceiling_clipping_burst: {rep}"
    assert any(ev["severity"] == "CRITICAL" and ev["t_start_s"] == 10.0 for ev in evs), evs


def test_array_vs_wav_equivalence_and_lag_alignment() -> None:
    ref = _make_clean_baseline(dur_s=12.0, seed=31)
    # Shift mix by +8 samples relative to ref (benign latency)
    mix = np.zeros_like(ref)
    mix[8:] = ref[:-8]
    with tempfile.TemporaryDirectory() as td:
        mp = Path(td) / "mix.wav"
        rp = Path(td) / "ref.wav"
        out_j = Path(td) / "anomalies.json"
        sf.write(mp, mix, SR, subtype="FLOAT")
        sf.write(rp, ref, SR, subtype="FLOAT")
        r_arr = scan_waveform_arrays(mix, SR, x_ref=ref)
        r_wav = scan_full_song_anomalies(mp, ref_wav_or_arr=rp, out_json=out_j)
        assert out_j.is_file()
    assert r_arr["lag_samples"] == 8, r_arr["lag_samples"]
    assert r_wav["lag_samples"] == 8, r_wav["lag_samples"]
    assert r_arr["status"] == r_wav["status"] == "PASS"
    assert r_arr["counts"] == r_wav["counts"]
    assert r_arr["critical_counts"] == r_wav["critical_counts"]
    assert r_arr["summary_stats"] == r_wav["summary_stats"]


def main() -> int:
    t0 = time.perf_counter()
    tests = [
        test_clean_baseline_zero_fp,
        test_commercial_0dbfs_limiter_zero_clip_fp,
        test_inject_narrowband_phase_dip,
        test_inject_stereo_side_collapse,
        test_inject_lr_whip_and_phase_flip,
        test_inject_sub_aligned_ducking,
        test_inject_sub_ceiling_clipping_burst,
        test_array_vs_wav_equivalence_and_lag_alignment,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    elapsed = time.perf_counter() - t0
    print(f"ALL {len(tests)}/{len(tests)} PASSED in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
