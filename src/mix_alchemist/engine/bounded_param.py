"""Compatibility re-export shim delegating to ``dsp_graph._core_helpers.bounded_param``."""

from __future__ import annotations

from dsp_graph._core_helpers.bounded_param import (
    BoundedParamModule,
    bounded_sigmoid,
    bounded_tanh_asym,
    interior_gate,
    inv_bounded_sigmoid,
    soft_min_cap,
)

__all__ = [
    "BoundedParamModule",
    "bounded_sigmoid",
    "bounded_tanh_asym",
    "interior_gate",
    "inv_bounded_sigmoid",
    "soft_min_cap",
]
