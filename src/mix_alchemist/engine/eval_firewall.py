"""Anti-Goodhart Evaluation Firewall, AST Purity Gate (MG8) & Held-Out Neural Backends.

Enforces strict two-way isolation between the optimization domain (DiffJudge, SCBO,
DiffMixGraph, HyperNet) and the held-out evaluation domain (MixScore v3):
  - Optimizer modules MUST NOT import MixScore v3 or held-out models (MERT, CLAP-PAM, EnCodec-48k).
  - Evaluator modules MUST NOT import or silently fall back to optimizer critics
    (Audiobox-Aesthetics, Fx-Encoder++, AFx-Rep, DAC-44k, OrthBTv7, Rating_v2).
"""

from __future__ import annotations

import ast
import importlib.util
import logging
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_LOG = logging.getLogger(__name__)

OPTIMIZER_GLOB_PATTERNS: tuple[str, ...] = (
    "diff_*.py",
    "stage*.py",
    "neural_*.py",
    "subspace_*.py",
    "hypernet_*.py",
    "mix_hypernet.py",
    "alchemist_2.py",
    "bounded_param.py",
    "dsp_plugin_spec.py",
)

EVALUATOR_GLOB_PATTERNS: tuple[str, ...] = (
    "eval_firewall*.py",
    "mix_score_v3*.py",
)

_NON_OPTIMIZER_UTILITY_STEMS: frozenset[str] = frozenset(
    {
        "__init__",
        "audition_pack",
        "auto_curves",
        "contracts",
        "dsp_chain_introspect",
        "dsp_utils",
        "eval_parity",
        "gates",
        "gen_api_index",
        "gen_dsp_chain_svg",
        "human_align_eval",
        "human_pref_dataset",
        "ingest_blind_judge",
        "ledger",
        "meta_metrics",
        "meta_metrics_data",
        "meta_metrics_html",
        "mix_director",
        "neutral_stem_stripper",
        "pref_ui",
        "ref_curves",
        "ref_stem_dna",
        "reference_profiler",
        "song_session",
        "universal_freeze",
    }
)

_POLICY_AST_OPTIMIZER_IMPORT_HINTS: frozenset[str] = frozenset(
    {
        "diff_judge",
        "diff_mix_graph",
        "diff_ar_ops",
        "diff_bus_stage",
        "diff_dynamics",
        "diff_p1_studio",
        "diff_fdn",
        "diff_deharsh",
        "diff_master_chain",
        "bounded_param",
    }
)


def _ast_looks_like_optimizer_module(py_path: Path) -> bool:
    """AST-inspect a Python module to auto-discover new optimizer/DSP modules."""
    try:
        tree = ast.parse(
            py_path.read_text(encoding="utf-8", errors="ignore"), filename=str(py_path)
        )
    except SyntaxError:
        return True  # Fail-closed: syntax errors must not bypass MG8
    for _, sym in _extract_imported_roots(tree):
        if sym in _POLICY_AST_OPTIMIZER_IMPORT_HINTS:
            return True
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                bname = (
                    base.attr
                    if isinstance(base, ast.Attribute)
                    else (base.id if isinstance(base, ast.Name) else "")
                )
                if bname in ("Module", "BoundedParamModule"):
                    return True
    return False


def discover_evaluator_modules(hc_dir: Path | str | None = None) -> tuple[str, ...]:
    """Dynamically discover held-out evaluator modules via glob patterns."""
    base = Path(hc_dir) if hc_dir is not None else Path(__file__).resolve().parent
    found: set[str] = set()
    for pat in EVALUATOR_GLOB_PATTERNS:
        for p in base.glob(pat):
            if p.is_file() and not p.name.startswith("test_"):
                found.add(p.stem)
    return tuple(sorted(found))


def discover_optimizer_modules(hc_dir: Path | str | None = None) -> tuple[str, ...]:
    """Dynamically discover all optimizer/DSP modules via glob patterns + AST inspection."""
    base = Path(hc_dir) if hc_dir is not None else Path(__file__).resolve().parent
    eval_set = set(discover_evaluator_modules(base))
    found: set[str] = set()
    for pat in OPTIMIZER_GLOB_PATTERNS:
        for p in base.glob(pat):
            if p.is_file() and not p.name.startswith("test_") and p.stem not in eval_set:
                found.add(p.stem)
    for p in sorted(base.glob("*.py")):
        if not p.is_file() or p.name.startswith("test_"):
            continue
        if p.stem in eval_set or p.stem in found or p.stem in _NON_OPTIMIZER_UTILITY_STEMS:
            continue
        if _ast_looks_like_optimizer_module(p):
            found.add(p.stem)
    return tuple(sorted(found))


# Policy tables (excluded from string-literal self-match inside eval_firewall.py only)
_POLICY_FORBIDDEN_IN_OPTIMIZER_MODS: frozenset[str] = frozenset(
    {
        "mix_score_v3",
        "mix_score_v3_dsp",
        "mix_score_v3_manifold",
        "mix_score_v3_integrity",
        "eval_firewall",
        "eval_firewall_backends",
        "laion_clap",
        "encodec",
    }
)

_POLICY_FORBIDDEN_IN_OPTIMIZER_TOKENS: tuple[str, ...] = (
    "m-a-p/MERT",
    "MERT-v1",
    "larger_clap",
    "clap-htsat-unfused",
    "encodec_48khz",
    "PAMMix",
    "CLAP48kPAMBackend",
    "EnCodec48kStereoBackend",
    "MERTv1HeldOutBackend",
    "HeldOutPerceptualHub",
    "score_mix_v3",
)

_POLICY_FORBIDDEN_IN_EVALUATOR_MODS: frozenset[str] = frozenset(
    {
        "diff_judge",
        "diff_ref_metrics",
        "stage3b_polish",
        "subspace_bo_polish",
        "rating_v2",
        "user_pref_bt",
        "audiobox_aesthetics",
        "dac",
    }
)

_POLICY_FORBIDDEN_IN_EVALUATOR_TOKENS: tuple[str, ...] = (
    "audiobox-aesthetics",
    "audiobox_aesthetics",
    "DiffAudioBoxPQ",
    "FastFxEncoderPlusPlus",
    "FastAFxRepCnn14",
    "DiffDAC44k",
    "DiffOrthBTv7",
    "afx-rep",
    "fx-encoder",
    "dac_44khz",
    "orthbtv7",
    "bt_v7",
)

# Held-out perceptual backend classes live in eval_firewall_backends.py (scanned by MG8)


@dataclass(frozen=True)
class BackendAvailability:
    """Explicit availability report for a held-out perceptual model backend."""

    name: str
    available: bool
    status: str  # available_local | unavailable_not_cached | unavailable_pkg_missing | disabled
    sample_rate_hz: int
    channels: int
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FirewallAuditReport:
    """Structured result of the AST-based MG8_FIREWALL_PURITY check."""

    passed: bool
    violation_count: int
    violations: list[dict[str, Any]] = field(default_factory=list)
    optimizer_modules_checked: list[str] = field(default_factory=list)
    evaluator_modules_checked: list[str] = field(default_factory=list)
    heldout_backends: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GoodhartDriftReport:
    """Automated Goodhart Drift Alarm output comparing optimizer vs held-out MixScore v3."""

    alert: bool
    warn: bool
    opt_delta: float
    v3_delta: float
    goodhart_ratio: float
    spearman_rho: float | None
    n_checkpoints: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_imported_roots(tree: ast.AST) -> list[tuple[int, str]]:
    """Return (lineno, module_or_symbol) pairs for all Import and ImportFrom nodes."""
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.append((int(node.lineno), alias.name))
                for part in alias.name.split("."):
                    out.append((int(node.lineno), part))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod:
                out.append((int(node.lineno), mod))
                for part in mod.split("."):
                    out.append((int(node.lineno), part))
            for alias in node.names:
                out.append((int(node.lineno), alias.name))
    return out


OPTIMIZER_MODULES: tuple[str, ...] = discover_optimizer_modules()
EVALUATOR_MODULES: tuple[str, ...] = discover_evaluator_modules()


def _is_policy_assign_node(node: ast.AST) -> bool:
    if isinstance(node, ast.Assign):
        return any(isinstance(t, ast.Name) and t.id.startswith("_POLICY_") for t in node.targets)
    if isinstance(node, ast.AnnAssign):
        return isinstance(node.target, ast.Name) and node.target.id.startswith("_POLICY_")
    return False


def _iter_non_policy_nodes(tree: ast.Module, skip_policy_assigns: bool) -> list[ast.AST]:
    nodes: list[ast.AST] = []
    for stmt in tree.body:
        if skip_policy_assigns and _is_policy_assign_node(stmt):
            continue
        nodes.extend(ast.walk(stmt))
    return nodes


def _scan_module_for_violations(
    py_path: Path,
    direction: str,
    forbidden_mods: frozenset[str],
    forbidden_tokens: tuple[str, ...],
) -> list[dict[str, Any]]:
    src = py_path.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(src, filename=str(py_path))
    except SyntaxError as exc:
        return [
            {
                "file": py_path.name,
                "line": int(exc.lineno or 0),
                "direction": direction,
                "symbol": "SyntaxError",
                "detail": f"Cannot parse {py_path.name}: {exc.msg}",
            }
        ]

    violations: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    rel = py_path.name

    # 1. Check imports unconditionally (never exempt even in eval_firewall.py)
    for lineno, sym in _extract_imported_roots(tree):
        if sym in forbidden_mods or any(tok.lower() == sym.lower() for tok in forbidden_tokens):
            key = (lineno, sym)
            if key not in seen:
                seen.add(key)
                violations.append(
                    {
                        "file": rel,
                        "line": lineno,
                        "direction": direction,
                        "symbol": sym,
                        "detail": f"Forbidden {direction} import '{sym}'",
                    }
                )

    # 2. Check attribute names, call targets, and string model IDs (skipping _POLICY_* definitions in eval_firewall.py)
    skip_policy = py_path.stem == "eval_firewall"
    lower_tokens = tuple((tok, tok.lower()) for tok in forbidden_tokens)
    for node in _iter_non_policy_nodes(tree, skip_policy_assigns=skip_policy):
        if isinstance(node, ast.Name):
            for tok, ltok in lower_tokens:
                if node.id.lower() == ltok:
                    key = (int(node.lineno), tok)
                    if key not in seen:
                        seen.add(key)
                        violations.append(
                            {
                                "file": rel,
                                "line": int(node.lineno),
                                "direction": direction,
                                "symbol": tok,
                                "detail": f"Forbidden {direction} symbol reference '{node.id}'",
                            }
                        )
        elif isinstance(node, ast.Attribute):
            for tok, ltok in lower_tokens:
                if node.attr.lower() == ltok:
                    key = (int(node.lineno), tok)
                    if key not in seen:
                        seen.add(key)
                        violations.append(
                            {
                                "file": rel,
                                "line": int(node.lineno),
                                "direction": direction,
                                "symbol": tok,
                                "detail": f"Forbidden {direction} attribute reference '{node.attr}'",
                            }
                        )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val_l = node.value.lower()
            # Ignore module/function docstrings
            if len(val_l) > 160 or "\n" in val_l:
                continue
            for tok, ltok in lower_tokens:
                if ltok in val_l:
                    key = (int(node.lineno), tok)
                    if key not in seen:
                        seen.add(key)
                        violations.append(
                            {
                                "file": rel,
                                "line": int(node.lineno),
                                "direction": direction,
                                "symbol": tok,
                                "detail": f"Forbidden {direction} model literal matching '{tok}'",
                            }
                        )
    return violations


def scan_firewall_purity(hc_dir: Path | str | None = None) -> FirewallAuditReport:
    """AST-scan dynamically discovered optimizer & evaluator modules to verify 0 shared critics (MG8)."""
    base = Path(hc_dir) if hc_dir is not None else Path(__file__).resolve().parent
    violations: list[dict[str, Any]] = []
    opt_checked: list[str] = []
    eval_checked: list[str] = []
    opt_mods = discover_optimizer_modules(base)
    eval_mods = discover_evaluator_modules(base)

    for mod in opt_mods:
        p = base / f"{mod}.py"
        if p.exists():
            opt_checked.append(p.name)
            violations.extend(
                _scan_module_for_violations(
                    p,
                    "optimizer_to_evaluator",
                    _POLICY_FORBIDDEN_IN_OPTIMIZER_MODS,
                    _POLICY_FORBIDDEN_IN_OPTIMIZER_TOKENS,
                )
            )

    for mod in eval_mods:
        p = base / f"{mod}.py"
        if p.exists():
            eval_checked.append(p.name)
            violations.extend(
                _scan_module_for_violations(
                    p,
                    "evaluator_to_optimizer",
                    _POLICY_FORBIDDEN_IN_EVALUATOR_MODS,
                    _POLICY_FORBIDDEN_IN_EVALUATOR_TOKENS,
                )
            )

    backends = probe_heldout_backends()
    return FirewallAuditReport(
        passed=(len(violations) == 0),
        violation_count=len(violations),
        violations=violations,
        optimizer_modules_checked=opt_checked,
        evaluator_modules_checked=eval_checked,
        heldout_backends={k: v.to_dict() for k, v in backends.items()},
    )


def _hf_cache_has_model(repo_id: str) -> bool:
    slug = "models--" + repo_id.replace("/", "--")
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / slug / "snapshots"
    if not hub_dir.is_dir():
        return False
    for snap in hub_dir.iterdir():
        if snap.is_dir() and any(snap.iterdir()):
            return True
    return False


def _probe_clap_local_ckpt() -> Path | None:
    candidates = [
        Path.home() / ".cache" / "laion_clap",
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--laion--larger_clap_music_and_speech"
        / "snapshots",
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--laion--clap-htsat-unfused"
        / "snapshots",
    ]
    for root in candidates:
        if root.is_dir():
            for ext in ("*.pt", "*.bin", "*.safetensors"):
                hits = list(root.rglob(ext))
                if hits:
                    return hits[0]
    return None


def probe_heldout_backends() -> dict[str, BackendAvailability]:
    """Probe local availability of held-out perceptual backends without network fetches."""
    mert_pkg = (
        importlib.util.find_spec("transformers") is not None
        and importlib.util.find_spec("torch") is not None
    )
    mert_cached = _hf_cache_has_model("m-a-p/MERT-v1-95M")
    if mert_pkg and mert_cached:
        mert_avail = BackendAvailability(
            name="mert_v1_95m",
            available=True,
            status="available_local",
            sample_rate_hz=24000,
            channels=1,
            detail="m-a-p/MERT-v1-95M cached locally (24 kHz music manifold)",
        )
    elif not mert_pkg:
        mert_avail = BackendAvailability(
            name="mert_v1_95m",
            available=False,
            status="unavailable_pkg_missing",
            sample_rate_hz=24000,
            channels=1,
            detail="transformers or torch not installed",
        )
    else:
        mert_avail = BackendAvailability(
            name="mert_v1_95m",
            available=False,
            status="unavailable_not_cached",
            sample_rate_hz=24000,
            channels=1,
            detail="m-a-p/MERT-v1-95M not present in local HF cache",
        )

    clap_pkg = (
        importlib.util.find_spec("laion_clap") is not None
        or importlib.util.find_spec("transformers") is not None
    )
    clap_ckpt = _probe_clap_local_ckpt()
    if clap_pkg and clap_ckpt is not None:
        clap_avail = BackendAvailability(
            name="clap_48k_pam",
            available=True,
            status="available_local",
            sample_rate_hz=48000,
            channels=1,
            detail=f"Local CLAP-48k checkpoint found: {clap_ckpt.name}",
        )
    elif not clap_pkg:
        clap_avail = BackendAvailability(
            name="clap_48k_pam",
            available=False,
            status="unavailable_pkg_missing",
            sample_rate_hz=48000,
            channels=1,
            detail="laion_clap / transformers missing (never falls back to optimizer critics)",
        )
    else:
        clap_avail = BackendAvailability(
            name="clap_48k_pam",
            available=False,
            status="unavailable_not_cached",
            sample_rate_hz=48000,
            channels=1,
            detail="CLAP-48k checkpoint not cached locally (explicitly skipped; zero fallback)",
        )

    enc_pkg = (
        importlib.util.find_spec("encodec") is not None
        or importlib.util.find_spec("transformers") is not None
    )
    enc_cached = _hf_cache_has_model("facebook/encodec_48khz")
    if enc_pkg and enc_cached:
        enc_avail = BackendAvailability(
            name="encodec_48k_stereo",
            available=True,
            status="available_local",
            sample_rate_hz=48000,
            channels=2,
            detail="facebook/encodec_48khz cached locally (48 kHz true-stereo manifold)",
        )
    elif not enc_pkg:
        enc_avail = BackendAvailability(
            name="encodec_48k_stereo",
            available=False,
            status="unavailable_pkg_missing",
            sample_rate_hz=48000,
            channels=2,
            detail="encodec / transformers missing (never falls back to optimizer codec)",
        )
    else:
        enc_avail = BackendAvailability(
            name="encodec_48k_stereo",
            available=False,
            status="unavailable_not_cached",
            sample_rate_hz=48000,
            channels=2,
            detail="facebook/encodec_48khz not cached locally (explicitly skipped; zero fallback)",
        )

    demucs_pkg = importlib.util.find_spec("demucs") is not None
    demucs_cached = (
        _hf_cache_has_model("adefossez/HTDemucs-6s")
        or (Path.home() / ".cache" / "torch" / "hub" / "checkpoints").is_dir()
    )
    demucs_avail = BackendAvailability(
        name="htdemucs_6s",
        available=bool(demucs_pkg and demucs_cached),
        status="available_local"
        if (demucs_pkg and demucs_cached)
        else ("unavailable_pkg_missing" if not demucs_pkg else "unavailable_not_cached"),
        sample_rate_hz=44100,
        channels=2,
        detail="HTDemucs-6s blind stem separator"
        if (demucs_pkg and demucs_cached)
        else "HTDemucs-6s unavailable locally",
    )

    return {
        "mert_v1_95m": mert_avail,
        "clap_48k_pam": clap_avail,
        "encodec_48k_stereo": enc_avail,
        "htdemucs_6s": demucs_avail,
    }


def _rankdata(xs: np.ndarray) -> np.ndarray:
    order = np.argsort(xs)
    ranks = np.empty_like(xs, dtype=np.float64)
    i = 0
    n = len(xs)
    while i < n:
        j = i
        while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def compute_goodhart_drift_alarm(
    opt_delta: float,
    v3_delta: float,
    opt_series: Sequence[float] | None = None,
    v3_series: Sequence[float] | None = None,
) -> GoodhartDriftReport:
    """Detect optimizer reward hacking (Goodhart drift) against held-out MixScore v3."""
    eps = 0.25
    ratio = float(v3_delta / max(float(opt_delta), eps)) if opt_delta > 0 else 1.0
    rho: float | None = None
    n_pts = 0
    if opt_series is not None and v3_series is not None:
        pts = [
            (float(a), float(b))
            for a, b in zip(opt_series, v3_series)
            if math.isfinite(a) and math.isfinite(b)
        ]
        n_pts = len(pts)
        if n_pts >= 3:
            xa = np.array([p[0] for p in pts], dtype=np.float64)
            ya = np.array([p[1] for p in pts], dtype=np.float64)
            if float(np.std(xa)) > 1e-9 and float(np.std(ya)) > 1e-9:
                rho = float(np.corrcoef(_rankdata(xa), _rankdata(ya))[0, 1])
            else:
                rho = 0.0

    overfit_delta = (opt_delta > 3.0) and (v3_delta < 0.5)
    overfit_rank = (rho is not None) and (rho < 0.50)
    alert = bool(overfit_delta or overfit_rank)
    warn = bool(
        (not alert) and ((opt_delta > 2.0 and ratio < 0.35) or (rho is not None and rho < 0.65))
    )
    reasons: list[str] = []
    if overfit_delta:
        reasons.append(
            f"GOODHART_OVERFIT_ALERT: opt_delta={opt_delta:+.2f} while v3_delta={v3_delta:+.2f}"
        )
    if overfit_rank:
        reasons.append(f"GOODHART_RANK_COLLAPSE: rho={rho:+.3f} < 0.50 (n={n_pts})")
    if warn and not reasons:
        reasons.append(f"GOODHART_DRIFT_WARN: ratio={ratio:.2f}, rho={rho}")
    return GoodhartDriftReport(
        alert=alert,
        warn=warn,
        opt_delta=round(float(opt_delta), 3),
        v3_delta=round(float(v3_delta), 3),
        goodhart_ratio=round(ratio, 3),
        spearman_rho=round(rho, 4) if rho is not None else None,
        n_checkpoints=n_pts,
        reason="; ".join(reasons) if reasons else "aligned",
    )
