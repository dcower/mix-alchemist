"""Architectural boundary, hygiene, and API invariant tests for ``mix_alchemist``."""

from __future__ import annotations

import ast
from pathlib import Path

import mix_alchemist
from mix_alchemist import audit, cli
from mix_alchemist.engine.reaper_plugin_adapter import find_jsfx_root

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "mix_alchemist"
AUDIT_ROOT = SRC_ROOT / "audit"
ENGINE_ROOT = SRC_ROOT / "engine"

_FORBIDDEN_EXTS = frozenset(
    {".rpp", ".wav", ".flac", ".aif", ".pt", ".pth", ".ckpt", ".dylib", ".so", ".dll", ".o"}
)


def _iter_py(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


# Pre-existing lazy optional hooks inside audit/ that may not be expanded or made top-level.
_ALLOWED_LAZY_AUDIT_ENGINE_IMPORTS = frozenset(
    {
        ("full_audit.py", "mix_alchemist.engine.mix_score_v3"),
        ("neural_worker.py", "mix_alchemist.engine.ref_stem_dna"),
    }
)
_ALLOWED_LAZY_AUDIT_TORCH_FILES = frozenset({"full_audit.py", "neural_worker.py", "rating_v2.py"})


def _is_forbidden_audit_import(filename: str, mod: str, is_top: bool) -> bool:
    if mod.startswith(("mix_alchemist.engine", "mix_alchemist.reporting")):
        return is_top or (filename, mod) not in _ALLOWED_LAZY_AUDIT_ENGINE_IMPORTS
    if mod.startswith("torch"):
        return is_top or filename not in _ALLOWED_LAZY_AUDIT_TORCH_FILES
    return False


def test_audit_has_no_upward_imports_or_torch() -> None:
    violations: list[str] = []
    for path in _iter_py(AUDIT_ROOT):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        top_level_nodes = set(tree.body)
        for node in ast.walk(tree):
            is_top = node in top_level_nodes
            if isinstance(node, ast.Import):
                violations.extend(
                    f"{path.name}:{node.lineno}: import {alias.name}"
                    for alias in node.names
                    if _is_forbidden_audit_import(path.name, alias.name, is_top)
                )
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module
                and _is_forbidden_audit_import(path.name, node.module, is_top)
            ):
                violations.append(f"{path.name}:{node.lineno}: from {node.module}")
    assert violations == [], f"Upward/PyTorch imports in audit/: {violations}"


def test_no_bare_except_pass() -> None:
    violations = [
        f"{path.relative_to(REPO_ROOT)}:{node.lineno}"
        for path in _iter_py(SRC_ROOT)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        if isinstance(node, ast.ExceptHandler)
        and node.type is None
        and len(node.body) == 1
        and isinstance(node.body[0], ast.Pass)
    ]
    assert violations == [], f"Bare except: pass handlers found: {violations}"


def test_public_api_exports_and_lazy_engine() -> None:
    assert "engine" in mix_alchemist.__all__
    assert mix_alchemist.engine is not None
    private_audit_exports = [name for name in audit.__all__ if name.startswith("_")]
    assert private_audit_exports == [], (
        f"Private names leaked in audit.__all__: {private_audit_exports}"
    )


def test_jsfx_root_resolution() -> None:
    jsfx_root = find_jsfx_root()
    alch_dir = cli._resolve_jsfx_dir()
    assert jsfx_root.is_dir(), f"JSFX root missing: {jsfx_root}"
    assert alch_dir.is_dir(), f"alchemist JSFX dir missing: {alch_dir}"
    assert len([p for p in alch_dir.iterdir() if p.is_file()]) >= 47


def test_dedup_shims_and_dead_module_removed() -> None:
    assert not (AUDIT_ROOT / "dsp_v6_cpu.py").exists()
    for shim in (
        "bounded_param.py",
        "diff_ar_ops.py",
        "dsp_plugin_spec.py",
        "full_song_anomaly_scanner.py",
        "stage3b_polish.py",
    ):
        p = ENGINE_ROOT / shim
        assert p.is_file(), f"Missing compat shim: {p}"
        n_lines = len(p.read_text(encoding="utf-8").splitlines())
        assert n_lines <= 100, f"Compat shim {shim} grew too large ({n_lines} LOC)"


def _iter_target_names(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        out: list[str] = []
        for elt in node.elts:
            out.extend(_iter_target_names(elt))
        return out
    if isinstance(node, ast.Starred):
        return _iter_target_names(node.value)
    return []


def test_no_stale_loop_target_shadowing() -> None:
    """Catch B007-style bugs where ``for _x in ...`` still reads stale ``x``."""
    violations: list[str] = []
    for path in _iter_py(SRC_ROOT) + _iter_py(REPO_ROOT / "tests"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.For, ast.AsyncFor)):
                continue
            prefixed = [
                name
                for name in _iter_target_names(node.target)
                if name.startswith("_") and len(name) > 1 and not name.startswith("__")
            ]
            if not prefixed:
                continue
            loaded: dict[str, list[int]] = {}
            for stmt in [*node.body, *node.orelse]:
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                        loaded.setdefault(sub.id, []).append(sub.lineno)
            for name in prefixed:
                bare = name[1:]
                if bare in loaded:
                    lines = sorted(set(loaded[bare]))
                    violations.append(
                        f"{path.relative_to(REPO_ROOT)}:{node.lineno}: {name} shadows loaded {bare} at lines {lines}"
                    )
    assert violations == [], f"Stale loop target shadowing found: {violations}"


def test_repo_hygiene_no_forbidden_binaries_or_large_blobs() -> None:
    hits: list[str] = []
    for p in REPO_ROOT.rglob("*"):
        if ".git" in p.parts or ".venv" in p.parts or not p.is_file():
            continue
        if p.suffix.lower() in _FORBIDDEN_EXTS or p.name == ".DS_Store":
            hits.append(f"ext:{p.relative_to(REPO_ROOT)}")
        elif p.stat().st_size > 5 * 1024 * 1024:
            hits.append(f"size:{p.relative_to(REPO_ROOT)}")
    assert hits == [], f"Repo hygiene violations: {hits}"
