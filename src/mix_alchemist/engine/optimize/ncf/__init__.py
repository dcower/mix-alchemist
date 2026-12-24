"""Continuous Low-Rank Neural Mix Control Field (`ncf`) package."""

from __future__ import annotations

from mix_alchemist.engine.optimize.ncf.ncf_export import (
    _compress_with_slew_guarantee,
    build_control_channel_specs,
    build_stage3_control_channel_specs,
    compile_control_field_to_ops,
)
from mix_alchemist.engine.optimize.ncf.ncf_model import (
    _FORBIDDEN_FX_TOKENS,
    _FORBIDDEN_LABEL_TOKENS,
    _MIX_KEYS,
    CONTROL_FIELD_SLEW_CAP_DB_S,
    CORE_RIDE_KEYS,
    CORE_RIDE_ROLES,
    DEFAULT_RANK,
    PHI8_NAMES,
    CompiledControlField,
    ControlChannelSpec,
    NeuralMixControlField,
    Trajectory8D,
    _extract_stereo_block_features,
    _load_or_sum_mix_stereo,
    _smoothstep,
    _stereo64,
    extract_8d_musical_state_trajectory,
    extract_window_phi_8d,
)
from mix_alchemist.engine.optimize.ncf.ncf_train import (
    DiffMacroArcLoss,
    _coerce_topology_for_control,
    _is_phase_safe_channel,
    _resolve_ride_track_map,
    resolve_unprotected_control_role_tracks,
)

__all__ = [
    "CONTROL_FIELD_SLEW_CAP_DB_S",
    "CORE_RIDE_KEYS",
    "CORE_RIDE_ROLES",
    "DEFAULT_RANK",
    "PHI8_NAMES",
    "_FORBIDDEN_FX_TOKENS",
    "_FORBIDDEN_LABEL_TOKENS",
    "_MIX_KEYS",
    "CompiledControlField",
    "ControlChannelSpec",
    "DiffMacroArcLoss",
    "NeuralMixControlField",
    "Trajectory8D",
    "_coerce_topology_for_control",
    "_compress_with_slew_guarantee",
    "_extract_stereo_block_features",
    "_is_phase_safe_channel",
    "_load_or_sum_mix_stereo",
    "_resolve_ride_track_map",
    "_smoothstep",
    "_stereo64",
    "build_control_channel_specs",
    "build_stage3_control_channel_specs",
    "compile_control_field_to_ops",
    "extract_8d_musical_state_trajectory",
    "extract_window_phi_8d",
    "resolve_unprotected_control_role_tracks",
]
