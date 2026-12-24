"""Fast CPU-only unit tests for `integrity_detectors` and `full_song_integrity_audit`."""

from __future__ import annotations

import numpy as np

from mix_alchemist.audit import full_song_integrity_audit as fsia
from mix_alchemist.audit import integrity_detectors as det


def _make_tone_bed(sr: int = 44100, dur_s: float = 8.0) -> np.ndarray:
    t = np.arange(int(sr * dur_s), dtype=np.float32) / float(sr)
    low = 0.14 * np.sin(2.0 * np.pi * 110.0 * t)
    mid = 0.08 * np.sin(2.0 * np.pi * 440.0 * t)
    hi = 0.04 * np.sin(2.0 * np.pi * 2200.0 * t)
    left = (low + mid + hi).astype(np.float32)
    right = (low + 0.96 * mid + 1.04 * hi).astype(np.float32)
    return np.stack([left, right], axis=1)


def test_public_surface_and_private_harness_removed() -> None:
    assert det.DETECTOR_NAMES == fsia.DETECTOR_NAMES
    assert len(det.DETECTOR_NAMES) == 6
    assert det.fmt_mmss(125.5) == "02:05.50"
    for removed in (
        "WORK_DIR",
        "DEFAULT_VALIDATE_ITERS",
        "evaluate_recall_vs_user_15",
        "validate_six_masters",
        "print_validation_summary",
    ):
        assert not hasattr(fsia, removed), f"expected {removed} to be removed"


def test_identity_and_clean_gain_produce_zero_flags() -> None:
    sr = 44100
    orig = _make_tone_bed(sr=sr, dur_s=8.0)
    res_id = fsia.audit_audio_integrity(orig, orig, sr=sr, label="identity")
    assert res_id["total_flags"] == 0
    assert res_id["coverage_pct"] == 100.0
    assert sum(res_id["counts_by_detector"].values()) == 0

    ctx = fsia.precompute_reference_context(orig, sr=sr)
    # Uniform gentle gain scale stays clean across detectors.
    clean_scaled = (orig * 1.05).astype(np.float32)
    flags = det.evaluate_integrity_detectors(clean_scaled, ctx, sr=sr)
    assert isinstance(flags, list)
    assert len(flags) == 0


def test_clipped_and_clicky_buffer_triggers_detectors() -> None:
    sr = 44100
    orig = _make_tone_bed(sr=sr, dur_s=10.0)
    ctx = fsia.precompute_reference_context(orig, sr=sr)

    corrupted = orig.copy()
    # Hard clip a 2-second burst near mid-song.
    i0, i1 = 3 * sr, 5 * sr
    corrupted[i0:i1] = np.clip(corrupted[i0:i1] * 8.0, -0.99, 0.99)
    # Inject a sharp standalone impulse click in L channel.
    corrupted[int(7.2 * sr), 0] = 0.99
    corrupted[int(7.2 * sr) + 1, 0] = -0.99

    res = fsia.audit_audio_integrity(corrupted, None, sr=sr, orig_ctx=ctx, label="clipped")
    assert res["total_flags"] >= 1
    assert any(f["detector"] in det.DETECTOR_NAMES for f in res["flags"])
    assert sum(res["counts_by_detector"].values()) == res["total_flags"]


def test_abrupt_dropout_step_triggers_seam_detector() -> None:
    sr = 44100
    orig = _make_tone_bed(sr=sr, dur_s=8.0)
    ctx = fsia.precompute_reference_context(orig, sr=sr)

    dropped = orig.copy()
    dropped[3 * sr : 5 * sr] *= 0.05  # sharp -26 dB dropout step
    res = fsia.audit_audio_integrity(dropped, None, sr=sr, orig_ctx=ctx, label="dropout")
    assert res["total_flags"] >= 1
    assert res["counts_by_detector"]["seam_discontinuity"] >= 1
