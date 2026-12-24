"""Adapter registering Alchemist JSFX directories, plugin metadata, and policies into reaper_kit."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from reaper_kit.config import PluginMeta, PluginRegistry, ProtectionPolicy

from mix_alchemist.engine.dsp_plugin_spec import DSP_PLUGIN_SPECS


def find_jsfx_root() -> Path:
    """Locate the ``jsfx/`` directory across repo checkouts and wheel/editable installs."""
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


_DEFAULT_JSFX_ROOT = find_jsfx_root()

_PHASE_OR_IIR_SPECS: frozenset[str] = frozenset(
    {
        "alchemist/auditory_unmask_eq",
        "alchemist/band_loudness_shaper",
        "alchemist/bark_unmask_eq",
        "alchemist/djent_lowend_lock",
        "alchemist/dyn_lowmid_clarity",
        "alchemist/elliptical_ms_eq",
        "alchemist/kick_bass_apf_pultec",
        "alchemist/mb4_lr4_dyn",
        "alchemist/ms_tube_side_sculpt",
        "alchemist/split_band_bass",
        "alchemist/spectral_tilt_microeq_v2",
        "alchemist/sub_contour",
        "alchemist/sub_pocket_sc",
        "alchemist/tonal_fizz_suppressor",
        "alchemist/velvet_detune_stage",
        "alchemist/dyn_punch_deharsh",
    }
)

_NONLINEAR_SPECS: frozenset[str] = frozenset(
    {
        "alchemist/band_loudness_shaper",
        "alchemist/console_bus_sat",
        "alchemist/hf_air_exciter",
        "alchemist/adaptive_dual_limiter",
        "alchemist/ms_tube_side_sculpt",
        "alchemist/rear_parallel_bus",
        "alchemist/vca_glue_clip",
    }
)

_DEFAULT_CEILING_SLIDER_TOKENS: tuple[str, ...] = ("ceiling", "ceil", "out_ceil", "limit_db")


def _find_ceiling_slider_idx0(spec: Any) -> int | None:
    for slider in getattr(spec, "sliders", ()):
        key = f"{getattr(slider, 'key', '')} {getattr(slider, 'name', '')}".lower()
        if any(tok in key for tok in _DEFAULT_CEILING_SLIDER_TOKENS):
            return int(slider.idx) - 1
    return None


def register_alchemist_plugins(
    registry: PluginRegistry,
    *,
    jsfx_root: Path | str | None = None,
) -> PluginRegistry:
    """Register `jsfx/alchemist/`, `jsfx/alchemist_gen/`, and `DSP_PLUGIN_SPECS` metadata."""
    root = Path(jsfx_root).expanduser() if jsfx_root is not None else find_jsfx_root()
    if root.is_dir():
        registry.add_search_dir(root)
    for sub in ("alchemist", "alchemist_gen"):
        sub_dir = root / sub
        if sub_dir.is_dir():
            registry.add_search_dir(sub_dir, prefix=sub)

    for js_path, spec in sorted(DSP_PLUGIN_SPECS.items()):
        key = js_path.lower()
        prev = registry.get(key)
        registry.register(
            PluginMeta(
                js_path=key,
                is_phase_or_iir=(key in _PHASE_OR_IIR_SPECS) or bool(prev and prev.is_phase_or_iir),
                is_nonlinear=(key in _NONLINEAR_SPECS) or bool(prev and prev.is_nonlinear),
                ceiling_slider_idx=_find_ceiling_slider_idx0(spec)
                if key in _NONLINEAR_SPECS
                else None,
            )
        )
    return registry


def build_alchemist_plugin_registry(
    *,
    jsfx_root: Path | str | None = None,
    proxy_limiter_js_path: str = "alchemist/adaptive_dual_limiter",
) -> PluginRegistry:
    """Construct a fresh `PluginRegistry` populated with stock REAPER + Alchemist JSFX."""
    reg = PluginRegistry.default()
    reg.proxy_limiter_js_path = proxy_limiter_js_path
    return register_alchemist_plugins(reg, jsfx_root=jsfx_root)


def build_protection_policy(
    *,
    protected_paths: Iterable[Path | str] = (),
    protected_filenames: Iterable[str] = (),
    protected_fx_slots: Iterable[tuple[int, int]] = (),
    protect_automated_fx: bool = True,
    core_bus_tracks: Iterable[int] | None = None,
    utility_fx_tokens: tuple[str, ...] = (
        "reaeq",
        "reacomp",
        "reaxcomp",
        "utility/volume",
        "alchemist/",
    ),
) -> ProtectionPolicy:
    """Build a configurable `ProtectionPolicy` for `mix-alchemist` workflows."""
    return ProtectionPolicy(
        no_overwrite_source=True,
        protected_paths=frozenset(Path(p).expanduser().resolve() for p in protected_paths),
        protected_filenames=frozenset(protected_filenames),
        protected_fx_slots=frozenset((int(t), int(s)) for t, s in protected_fx_slots),
        protect_automated_fx=protect_automated_fx,
        utility_fx_tokens=utility_fx_tokens,
        core_bus_tracks=frozenset(int(t) for t in core_bus_tracks)
        if core_bus_tracks is not None
        else None,
    )


__all__ = [
    "build_alchemist_plugin_registry",
    "build_protection_policy",
    "register_alchemist_plugins",
]
