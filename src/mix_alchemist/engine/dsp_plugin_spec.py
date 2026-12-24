"""Compatibility re-export shim delegating to ``dsp_graph._core_helpers.dsp_plugin_spec``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dsp_graph._core_helpers import dsp_plugin_spec as _spec
from dsp_graph._core_helpers.dsp_plugin_spec import (
    DEAD_FX_RULES,
    DSP_PLUGIN_SPECS,
    DspPluginSpec,
    SliderSpec,
    build_parser,
    evaluate_dead_fx,
    get_slider_val,
    main,
    parse_jsfx_header,
    set_slider_vals,
    slider_idx0,
    validate_recipe_ops_sliders,
)


def _find_default_jsfx_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (
        here.parents[3] / "jsfx",
        here.parents[2] / "jsfx",
        here.parents[1] / "jsfx",
        Path.cwd() / "jsfx",
    ):
        if candidate.is_dir():
            return candidate
    return here.parents[3] / "jsfx"


_DEFAULT_JSFX_ROOT = _find_default_jsfx_root()


def resolve_jsfx_file(js_path: str, jsfx_root: Path | str | None = None) -> Path:
    """Resolve a JSFX file using ``mix-alchemist``'s ``jsfx/`` root by default."""
    root = Path(jsfx_root) if jsfx_root is not None else _find_default_jsfx_root()
    return _spec.resolve_jsfx_file(js_path, jsfx_root=root)


def audit_jsfx_spec(
    spec: DspPluginSpec,
    *,
    jsfx_root: Path | str | None = None,
    tol: float = 0.0001,
) -> list[str]:
    """Audit a single JSFX header against its spec using ``mix-alchemist``'s ``jsfx/`` root."""
    root = Path(jsfx_root) if jsfx_root is not None else _find_default_jsfx_root()
    return _spec.audit_jsfx_spec(spec, jsfx_root=root, tol=tol)


def audit_all_jsfx_specs(
    *,
    jsfx_root: Path | str | None = None,
    specs: Mapping[str, DspPluginSpec] | None = None,
    ops: Sequence[Mapping[str, Any]] | None = None,
    tol: float = 0.0001,
) -> dict[str, Any]:
    """Audit all JSFX headers against specs using ``mix-alchemist``'s ``jsfx/`` root."""
    root = Path(jsfx_root) if jsfx_root is not None else _find_default_jsfx_root()
    return _spec.audit_all_jsfx_specs(jsfx_root=root, specs=specs, ops=ops, tol=tol)


def sync_all_jsfx_headers(
    jsfx_root: Path | str | None = None,
    *,
    specs: Mapping[str, DspPluginSpec] | None = None,
    dry_run: bool = True,
    tol: float = 0.0001,
) -> dict[str, Any]:
    """Synchronize JSFX headers from specs using ``mix-alchemist``'s ``jsfx/`` root."""
    root = Path(jsfx_root) if jsfx_root is not None else _find_default_jsfx_root()
    return _spec.sync_all_jsfx_headers(jsfx_root=root, specs=specs, dry_run=dry_run, tol=tol)


__all__ = [
    "DEAD_FX_RULES",
    "DSP_PLUGIN_SPECS",
    "DspPluginSpec",
    "SliderSpec",
    "audit_all_jsfx_specs",
    "audit_jsfx_spec",
    "build_parser",
    "evaluate_dead_fx",
    "get_slider_val",
    "main",
    "parse_jsfx_header",
    "resolve_jsfx_file",
    "set_slider_vals",
    "slider_idx0",
    "sync_all_jsfx_headers",
    "validate_recipe_ops_sliders",
]
