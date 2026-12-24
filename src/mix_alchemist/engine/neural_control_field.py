"""Backward-compatible shim re-exporting `mix_alchemist.engine.optimize.ncf`."""

from __future__ import annotations

from mix_alchemist.engine.optimize.ncf import *  # noqa: F403
from mix_alchemist.engine.optimize.ncf import _FORBIDDEN_FX_TOKENS as _FORBIDDEN_FX_TOKENS
from mix_alchemist.engine.optimize.ncf import _FORBIDDEN_LABEL_TOKENS as _FORBIDDEN_LABEL_TOKENS
from mix_alchemist.engine.optimize.ncf import _MIX_KEYS as _MIX_KEYS
from mix_alchemist.engine.optimize.ncf import (
    _coerce_topology_for_control as _coerce_topology_for_control,
)
from mix_alchemist.engine.optimize.ncf import (
    _compress_with_slew_guarantee as _compress_with_slew_guarantee,
)
from mix_alchemist.engine.optimize.ncf import (
    _extract_stereo_block_features as _extract_stereo_block_features,
)
from mix_alchemist.engine.optimize.ncf import _is_phase_safe_channel as _is_phase_safe_channel
from mix_alchemist.engine.optimize.ncf import _load_or_sum_mix_stereo as _load_or_sum_mix_stereo
from mix_alchemist.engine.optimize.ncf import _resolve_ride_track_map as _resolve_ride_track_map
from mix_alchemist.engine.optimize.ncf import _smoothstep as _smoothstep
from mix_alchemist.engine.optimize.ncf import _stereo64 as _stereo64
