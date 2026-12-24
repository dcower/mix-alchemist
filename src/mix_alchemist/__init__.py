"""Mix Alchemist: differentiable multitrack mixing and mastering engine for REAPER projects."""

from __future__ import annotations

import importlib
from types import ModuleType

from . import audit, reaper

__version__ = "0.1.0"

_LAZY_SUBMODULES = frozenset({"engine", "reporting"})


def __getattr__(name: str) -> ModuleType:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_SUBMODULES)


__all__ = ["__version__", "audit", "engine", "reaper"]
