#!/usr/bin/env python3
"""Deterministic 4-stem 10s synthetic fixture generator (pure numpy/scipy).

Creates four stereo 48 kHz WAV stems with intentional, audible mix flaws:
  01_drums.wav  - 120 BPM kick + snare + hi-hat, -6 dB quiet with 350 Hz boxiness
  02_bass.wav   - Saw/sine bassline masking kick at 60-100 Hz with wide sub stereo
  03_chords.wav - Detuned stereo power-chord pad with harsh 4.8 kHz peak & mid clash
  04_lead.wav   - Melodic pluck lead slightly off-center and buried under chords
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 48000
DUR_S = 10.0
BPM = 120.0


def _biquad_peak(
    x: np.ndarray, freq_hz: float, q: float, gain_db: float, sr: int = SR
) -> np.ndarray:
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq_hz / sr
    alpha = np.sin(w0) / (2.0 * q)
    b0, b1, b2 = 1.0 + alpha * a, -2.0 * np.cos(w0), 1.0 - alpha * a
    a0, a1, a2 = 1.0 + alpha / a, -2.0 * np.cos(w0), 1.0 - alpha / a
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    return signal.sosfilt(sos, x, axis=0)


def _make_drums(t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(t)
    beat_s = 60.0 / BPM
    mono = np.zeros(n, dtype=np.float64)
    for b in range(int(DUR_S / beat_s)):
        s0 = int(round(b * beat_s * SR))
        # Kick on every beat (sine pitch drop 110 -> 45 Hz)
        kn = min(int(0.28 * SR), n - s0)
        kt = np.arange(kn) / SR
        f_inst = 45.0 + 65.0 * np.exp(-kt * 28.0)
        phase = 2.0 * np.pi * np.cumsum(f_inst) / SR
        mono[s0 : s0 + kn] += 0.85 * np.sin(phase) * np.exp(-kt * 9.5)
        # Snare on beats 2 & 4
        if b % 2 == 1:
            sn = min(int(0.20 * SR), n - s0)
            st = np.arange(sn) / SR
            body = 0.35 * np.sin(2.0 * np.pi * 200.0 * st) * np.exp(-st * 22.0)
            noise = 0.45 * rng.standard_normal(sn) * np.exp(-st * 18.0)
            sos_bp = signal.butter(2, [900.0, 7500.0], btype="bandpass", fs=SR, output="sos")
            mono[s0 : s0 + sn] += body + signal.sosfilt(sos_bp, noise)
        # Eighth-note hi-hat
        for sub in (0.0, 0.5):
            hs0 = int(round((b + sub) * beat_s * SR))
            if hs0 >= n:
                continue
            hn = min(int(0.06 * SR), n - hs0)
            ht = np.arange(hn) / SR
            sos_hp = signal.butter(2, 6500.0, btype="highpass", fs=SR, output="sos")
            hat = signal.sosfilt(sos_hp, rng.standard_normal(hn)) * np.exp(-ht * 55.0)
            mono[hs0 : hs0 + hn] += 0.14 * hat
    # Intentional flaws: 350 Hz boxiness + -6 dB too quiet
    stereo = np.stack([mono, mono], axis=1)
    stereo = _biquad_peak(stereo, 350.0, q=2.2, gain_db=6.5)
    return (stereo * 0.35).astype(np.float32)


def _make_bass(t: np.ndarray) -> np.ndarray:
    roots = [55.0, 55.0, 65.41, 49.0]  # A1, A1, C2, G1 (1 bar per root)
    bar_s = 4.0 * 60.0 / BPM
    bar_idx = np.clip((t // bar_s).astype(int), 0, len(roots) - 1)
    freqs = np.array([roots[i] for i in bar_idx], dtype=np.float64)
    phase = 2.0 * np.pi * np.cumsum(freqs) / SR
    sub = 0.55 * np.sin(phase) + 0.25 * signal.sawtooth(phase)
    sos_lp = signal.butter(3, 520.0, btype="lowpass", fs=SR, output="sos")
    base = signal.sosfilt(sos_lp, sub)
    # Intentional flaw: excessive stereo width below 120 Hz + kick-masking 75 Hz bump
    phase_r = phase + 1.15
    base_r = signal.sosfilt(sos_lp, 0.55 * np.sin(phase_r) + 0.25 * signal.sawtooth(phase_r))
    stereo = np.stack([base, base_r], axis=1)
    stereo = _biquad_peak(stereo, 75.0, q=1.5, gain_db=5.5)
    return (stereo * 0.48).astype(np.float32)


def _make_chords(t: np.ndarray) -> np.ndarray:
    chords = [
        (110.0, 164.81, 220.0),
        (110.0, 164.81, 261.63),
        (130.81, 196.0, 261.63),
        (98.0, 146.83, 196.0),
    ]
    bar_s = 4.0 * 60.0 / BPM
    bar_idx = np.clip((t // bar_s).astype(int), 0, len(chords) - 1)
    left = np.zeros_like(t)
    right = np.zeros_like(t)
    for k in range(3):
        f = np.array([chords[i][k] for i in bar_idx], dtype=np.float64)
        ph_l = 2.0 * np.pi * np.cumsum(f * 0.996) / SR
        ph_r = 2.0 * np.pi * np.cumsum(f * 1.004) / SR
        left += signal.sawtooth(ph_l) * 0.14
        right += signal.sawtooth(ph_r) * 0.14
    sos = signal.butter(2, [180.0, 9500.0], btype="bandpass", fs=SR, output="sos")
    stereo = signal.sosfilt(sos, np.stack([left, right], axis=1), axis=0)
    # Intentional flaws: harsh 4.8 kHz resonance + loud 2.1 kHz clash with lead
    stereo = _biquad_peak(stereo, 4800.0, q=3.8, gain_db=9.0)
    stereo = _biquad_peak(stereo, 2100.0, q=1.8, gain_db=5.0)
    return (stereo * 0.72).astype(np.float32)


def _make_lead(t: np.ndarray) -> np.ndarray:
    notes = [440.0, 523.25, 659.25, 587.33, 523.25, 493.88, 392.0, 440.0]
    step_s = 0.5
    out = np.zeros_like(t)
    for idx in range(int(DUR_S / step_s)):
        s0 = int(round(idx * step_s * SR))
        sn = min(int(step_s * SR), len(t) - s0)
        lt = np.arange(sn) / SR
        f = notes[idx % len(notes)]
        env = (1.0 - np.exp(-lt * 120.0)) * np.exp(-lt * 4.5)
        mod = 1.6 * np.exp(-lt * 9.0) * np.sin(2.0 * np.pi * (f * 2.0) * lt)
        out[s0 : s0 + sn] = 0.45 * np.sin(2.0 * np.pi * f * lt + mod) * env
    # Intentional flaws: off-center pan + buried volume
    stereo = np.stack([out * 0.85, out * 0.35], axis=1)
    return (stereo * 0.38).astype(np.float32)


def _write_wav24(path: Path, stereo: np.ndarray, sr: int = SR) -> None:
    clipped = np.clip(stereo, -0.9999, 0.9999)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    wavfile.write(str(path), sr, pcm16)


def generate_stems(out_dir: Path, seed: int = 42) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    t = np.arange(int(round(DUR_S * SR)), dtype=np.float64) / SR
    stems = {
        "01_drums.wav": _make_drums(t, rng),
        "02_bass.wav": _make_bass(t),
        "03_chords.wav": _make_chords(t),
        "04_lead.wav": _make_lead(t),
    }
    paths: dict[str, Path] = {}
    for name, arr in stems.items():
        p = out_dir / name
        _write_wav24(p, arr, SR)
        paths[name] = p
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate 4 deterministic 10s synthetic mix stems.")
    ap.add_argument("--out", type=Path, default=Path("/tmp/demo_stems"), help="Output directory")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    args = ap.parse_args(argv)
    paths = generate_stems(args.out, seed=args.seed)
    for name, p in paths.items():
        print(f"Wrote {p} ({p.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
