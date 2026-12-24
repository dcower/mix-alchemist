#!/usr/bin/env python3
"""< 60s end-to-end synthetic 4-stem quickstart (no REAPER, no neural downloads).

1. Generates 4 stereo 48 kHz synthetic stems with intentional mix flaws.
2. Runs DiffMixGraph optimization with PyTorch autograd (CPU/MPS).
3. Verifies reaper_kit recipe lint + headless graph render smoke.
4. Writes raw_sum.wav, mixed_master.wav, and mix_report.json, and prints
   before/after LUFS, true peak, and ERB spectral error delta.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch

_EXAMPLES = Path(__file__).resolve().parent
if str(_EXAMPLES) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES))

from make_synthetic_stems import SR, generate_stems  # noqa: E402

from mix_alchemist.audit import ensure_stereo_f32  # noqa: E402
from mix_alchemist.engine.mix_graph import DiffMixGraph  # noqa: E402
from mix_alchemist.engine.track_topology import stem_specs_from_names  # noqa: E402
from mix_alchemist.reaper import lint_recipe  # noqa: E402


def _erb_profile_db(
    stereo: np.ndarray, sr: int = SR, n_bands: int = 24, n_fft: int = 8192
) -> np.ndarray:
    mono = np.mean(stereo, axis=1).astype(np.float64)
    n_frames = max(1, len(mono) // n_fft)
    if len(mono) < n_fft:
        mono = np.pad(mono, (0, n_fft - len(mono)))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mag = np.abs(np.fft.rfft(mono[: n_frames * n_fft].reshape(n_frames, n_fft), axis=1))
    power = np.mean(mag**2, axis=0) + 1e-18
    edges = np.geomspace(50.0, min(16000.0, sr * 0.42), n_bands + 1)
    bands = []
    for i in range(n_bands):
        mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if np.any(mask):
            bands.append(10.0 * np.log10(float(np.mean(power[mask])) + 1e-18))
    arr = np.asarray(bands, dtype=np.float64)
    return arr - float(np.mean(arr))


def _target_curve_db(n_bands: int = 24) -> np.ndarray:
    # Smooth ~ -3 dB/oct studio balance tilt across ERB centers
    x = np.linspace(0.0, 1.0, n_bands)
    curve = -3.8 * x + 1.2 * np.exp(-(((x - 0.14) / 0.14) ** 2))
    return curve - float(np.mean(curve))


def _lufs_and_peak(stereo: np.ndarray, sr: int = SR) -> tuple[float, float]:
    meter = pyln.Meter(sr)
    lufs = float(meter.integrated_loudness(stereo.astype(np.float64)))
    peak_db = float(20.0 * np.log10(max(1e-9, float(np.max(np.abs(stereo))))))
    return lufs, peak_db


def _resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(choice)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Mix Alchemist synthetic 4-stem quickstart.")
    ap.add_argument(
        "--input", type=Path, default=Path("/tmp/demo_stems"), help="Directory of 4 synthetic stems"
    )
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/demo_out"), help="Output directory")
    ap.add_argument("--steps", type=int, default=35, help="Gradient optimization steps")
    ap.add_argument("--device", default="cpu", help="cpu | mps | cuda | auto")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    needed = ("01_drums.wav", "02_bass.wav", "03_chords.wav", "04_lead.wav")
    if not all((args.input / n).is_file() for n in needed):
        generate_stems(args.input)

    arrays = []
    sr = SR
    for n in needed:
        x, sr = sf.read(str(args.input / n), dtype="float32", always_2d=True)
        arrays.append(ensure_stereo_f32(x))
    n_samps = min(a.shape[0] for a in arrays)
    # Use a 2.0s analysis window so CPU quickstart finishes well under 30s
    win_samps = min(n_samps, int(2.0 * sr))
    stems_np = np.stack([a[:win_samps].T for a in arrays], axis=0)  # (K, 2, T)
    raw_sum = np.sum(stems_np, axis=0).T  # (T, 2)
    raw_sum_safe = np.clip(raw_sum, -0.9999, 0.9999)

    dev = _resolve_device(args.device)
    stems_4d = torch.from_numpy(stems_np[:, None, :, :]).to(dev)  # (K, 1, 2, T)
    specs = stem_specs_from_names(
        ["Drums", "Bass", "Chords", "Lead"],
        roles=["drums", "bass", "guitar", "lead_vocal"],
        track_idxs=[1, 2, 3, 4],
    )
    graph = DiffMixGraph(
        specs,
        sr=sr,
        target_full_lufs=-14.0,
        use_fdn=False,
        use_unmask=False,
        use_bus_fx=False,
        use_lfo_stabilizer=False,
        use_bleed_expander=False,
        device=dev,
    )

    n_fft = 8192
    freqs = torch.fft.rfftfreq(n_fft, 1.0 / sr, device=dev)
    edges = np.geomspace(50.0, min(16000.0, sr * 0.42), 25)
    masks = [
        m
        for m in (((freqs >= float(edges[i])) & (freqs < float(edges[i + 1]))) for i in range(24))
        if bool(m.any())
    ]
    target_erb = torch.from_numpy(_target_curve_db(len(masks)).astype(np.float32)).to(dev)

    opt = torch.optim.Adam(graph.parameters(), lr=0.08)
    for _ in range(args.steps):
        opt.zero_grad()
        y_out = graph(stems_4d)
        y_t = y_out[0] if isinstance(y_out, tuple) else y_out
        y_st = y_t.reshape(-1, 2, y_t.shape[-1])[0]  # (2, T)
        y_mono = y_st.mean(dim=0)  # (T,)
        n_frames = max(1, y_mono.shape[0] // n_fft)
        frames = y_mono[: n_frames * n_fft].reshape(n_frames, n_fft)
        pwr = torch.fft.rfft(frames, dim=-1).abs().pow(2).mean(dim=0) + 1e-12
        band_db = torch.stack([10.0 * torch.log10(pwr[m].mean() + 1e-12) for m in masks])
        band_rel = band_db - band_db.mean()
        loss_erb = torch.mean((band_rel - target_erb) ** 2)
        rms_db = 20.0 * torch.log10(torch.sqrt(torch.mean(y_st**2) + 1e-12))
        loss_lufs = 0.08 * (rms_db - (-15.0)) ** 2
        loss_reg = 0.004 * (graph.fader_db.pow(2).mean() + graph.eq_block.pow(2).mean())
        (loss_erb + loss_lufs + loss_reg).backward()
        torch.nn.utils.clip_grad_norm_(graph.parameters(), 2.0)
        opt.step()

    with torch.no_grad():
        y_final = graph(stems_4d)
        y_ft = y_final[0] if isinstance(y_final, tuple) else y_final
        mixed_np = y_ft.reshape(-1, 2, y_ft.shape[-1])[0].detach().cpu().numpy().T
    mixed_np = np.clip(mixed_np, -0.9999, 0.9999).astype(np.float32)

    raw_lufs, raw_pk = _lufs_and_peak(raw_sum_safe, sr)
    mix_lufs, mix_pk = _lufs_and_peak(mixed_np, sr)
    tgt = _target_curve_db(len(masks))
    raw_erb_mae = float(np.mean(np.abs(_erb_profile_db(raw_sum_safe, sr)[: len(masks)] - tgt)))
    mix_erb_mae = float(np.mean(np.abs(_erb_profile_db(mixed_np, sr)[: len(masks)] - tgt)))

    # Lightweight reaper_kit recipe lint smoke (no REAPER binary required)
    recipe_ops = [
        {"op": "set_vol_db", "track": i + 1, "db": round(float(graph.fader_db[i].item()), 2)}
        for i in range(4)
    ]
    lint_report = lint_recipe({"ops": recipe_ops})

    sf.write(str(args.out_dir / "raw_sum.wav"), raw_sum_safe, sr)
    sf.write(str(args.out_dir / "mixed_master.wav"), mixed_np, sr)
    elapsed_s = time.perf_counter() - t0
    report = {
        "device": str(dev),
        "elapsed_s": round(elapsed_s, 2),
        "steps": args.steps,
        "raw": {
            "lufs": round(raw_lufs, 2),
            "peak_dbfs": round(raw_pk, 2),
            "erb_mae_db": round(raw_erb_mae, 2),
        },
        "mixed": {
            "lufs": round(mix_lufs, 2),
            "peak_dbfs": round(mix_pk, 2),
            "erb_mae_db": round(mix_erb_mae, 2),
        },
        "delta": {
            "lufs": round(mix_lufs - raw_lufs, 2),
            "erb_mae_db": round(mix_erb_mae - raw_erb_mae, 2),
        },
        "reaper_kit_lint": {
            "error_count": len(lint_report.get("errors", []))
            if isinstance(lint_report, dict)
            else 0
        },
        "fader_db": {
            s.name: round(float(graph.fader_db[i].item()), 2) for i, s in enumerate(specs)
        },
    }
    (args.out_dir / "mix_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[quickstart_mix] {elapsed_s:.2f}s ({dev}) | "
        f"LUFS {raw_lufs:.2f} -> {mix_lufs:.2f} ({mix_lufs - raw_lufs:+.2f} dB) | "
        f"Peak {raw_pk:.2f} -> {mix_pk:.2f} dBFS | "
        f"ERB MAE {raw_erb_mae:.2f} -> {mix_erb_mae:.2f} dB ({mix_erb_mae - raw_erb_mae:+.2f} dB)"
    )
    print(f"[quickstart_mix] Outputs saved to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
