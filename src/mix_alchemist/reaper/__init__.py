"""One-way re-export seam exposing standalone zero-PyTorch ``reaper_kit`` under ``mix_alchemist.reaper``."""

from __future__ import annotations

import importlib
from typing import Any

import reaper_kit as _rk
from reaper_kit import (
    BlastRadiusError,
    ChunkCodec,
    ChunkCodecRegistry,
    JsfxSearchPath,
    PluginMeta,
    PluginRegistry,
    ProtectionPolicy,
    ReaperKitConfig,
    RppIndex,
    RppPatcher,
    __version__,
    analyze_album,
    analyze_bloat,
    analyze_routing,
    analyze_song,
    apply_patch_recipe,
    audit_song,
    build_slim_clone,
    build_spliced_rpp,
    config,
    default_config,
    default_jsfx_search_paths,
    default_plugin_registry,
    diff_projects,
    lint_recipe,
    lint_recipe_file,
    prepare_render_clone,
    rpp,
    validate_rpp_balance,
)

_LAZY_SUBMODULES = frozenset({"render", "stems"})


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f"reaper_kit.{name}")
    return getattr(_rk, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_SUBMODULES)


__all__ = list(_rk.__all__)
