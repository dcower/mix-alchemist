"""Compatibility re-export shim delegating to ``mix_alchemist.audit.anomaly_scanner``."""

from __future__ import annotations

from mix_alchemist.audit.anomaly_scanner import (
    DETECTOR_KINDS,
    SCHEMA_VERSION,
    _scan_clip_block,
    scan_full_song_anomalies,
    scan_waveform_arrays,
)

__all__ = [
    "DETECTOR_KINDS",
    "SCHEMA_VERSION",
    "_scan_clip_block",
    "scan_full_song_anomalies",
    "scan_waveform_arrays",
]
