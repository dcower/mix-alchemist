"""Pure-DSP audio auditing primitives (zero PyTorch, zero upward engine imports)."""

from .anomaly_scanner import (
    DETECTOR_KINDS,
    SCHEMA_VERSION,
    scan_full_song_anomalies,
    scan_waveform_arrays,
)
from .integrity_core import (
    CROSSBAND_OCTAVE_EDGES,
    SR_DEFAULT,
    IntegrityEvent,
    compute_crossband_5ms_envelopes,
    detect_crossband_delta_seams_from_envelopes,
    detect_standalone_micro_clicks,
    ensure_stereo_f32,
)
from .translation import (
    DEFAULT_SR,
    SYSTEMS,
    apply_playback_system,
    band_db,
    high_shelf_sos,
    low_shelf_sos,
    midrange_band_profile,
    normalize_to_lufs,
    peaking_sos,
    safe_lufs,
    spectral_sharpness_centroid,
    welch_psd_mono,
)

__all__ = [
    "CROSSBAND_OCTAVE_EDGES",
    "DEFAULT_SR",
    "DETECTOR_KINDS",
    "SCHEMA_VERSION",
    "SR_DEFAULT",
    "SYSTEMS",
    "IntegrityEvent",
    "apply_playback_system",
    "band_db",
    "compute_crossband_5ms_envelopes",
    "detect_crossband_delta_seams_from_envelopes",
    "detect_standalone_micro_clicks",
    "ensure_stereo_f32",
    "high_shelf_sos",
    "low_shelf_sos",
    "midrange_band_profile",
    "normalize_to_lufs",
    "peaking_sos",
    "safe_lufs",
    "scan_full_song_anomalies",
    "scan_waveform_arrays",
    "spectral_sharpness_centroid",
    "welch_psd_mono",
]
