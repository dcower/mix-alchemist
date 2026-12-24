"""Single-Source-of-Truth (SSOT) JSFX Plugin Spec Registry, Rails, Packing & Header Sync.

Defines `SliderSpec` and `DspPluginSpec` for every `jsfx/alchemist/*`
JSFX used by Alchemist 2.0:
  - `to_rails(param_names, overrides=None)` derives bounded PyTorch optimization rails
    directly from JSFX slider bounds (strictly validating any tightened/neutral overrides).
  - `pack_sliders(**named_values)` packs ordered JSFX slider lists strictly by parameter
    name/key so off-by-one positional swaps are impossible.
  - `sync_jsfx_header(jsfx_root, dry_run=True)` + CLI (`--sync-headers [--apply]`)
    synchronizes `sliderN:def<min,max,step>` lines in `.jsfx` from `DSP_PLUGIN_SPECS`.
  - `audit_all_jsfx_specs` and `validate_recipe_ops_sliders` enforce header & recipe parity.
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

_SLIDER_RX = re.compile(r"^slider(\d+)\s*:\s*([^<\r\n]+)<([^,]+),([^,]+),([^>]+)>(.*)$", re.M)
_SLIDER_LINE_RX = re.compile(r"^slider(\d+)(\s*:\s*)([^<\r\n]+)<([^,]+),([^,]+),([^>]+)>(.*)$")
_DEFAULT_JSFX_ROOT = Path(__file__).resolve().parents[1] / "jsfx"


def _slugify_key(label: str, idx: int) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_")
    if not slug:
        return f"slider{idx}"
    if slug[0].isdigit():
        slug = f"s_{slug}"
    return slug


def _format_like(new_val: float, old_tok: str) -> str:
    """Format `new_val` preserving `old_tok`'s decimal/integer style without losing precision."""
    tok = old_tok.strip()
    if "." in tok:
        decimals = len(tok.split(".", 1)[1])
        cand = f"{new_val:.{decimals}f}"
        if abs(float(cand) - new_val) <= 1e-7:
            return cand
        return f"{new_val:g}"
    if abs(new_val - round(new_val)) <= 1e-7:
        return str(int(round(new_val)))
    return f"{new_val:g}"


@dataclass(frozen=True)
class SliderSpec:
    """Typed specification for one 1-indexed JSFX `sliderN:` parameter."""

    idx: int
    name: str
    min_val: float
    max_val: float
    default: float
    key: str = ""

    def __post_init__(self) -> None:
        if int(self.idx) < 1:
            raise ValueError(f"SliderSpec.idx must be >= 1, got {self.idx}")
        if not self.name or not self.name.strip():
            raise ValueError(f"SliderSpec.name must be non-empty for slider{self.idx}")
        if not (
            math.isfinite(self.min_val)
            and math.isfinite(self.max_val)
            and math.isfinite(self.default)
        ):
            raise ValueError(
                f"SliderSpec slider{self.idx} ({self.name}) has non-finite bounds/default"
            )
        if self.min_val > self.max_val:
            raise ValueError(
                f"SliderSpec slider{self.idx} ({self.name}): min_val={self.min_val} > max_val={self.max_val}"
            )
        if not (self.min_val - 1e-6 <= self.default <= self.max_val + 1e-6):
            raise ValueError(
                f"SliderSpec slider{self.idx} ({self.name}): default={self.default} outside [{self.min_val}, {self.max_val}]"
            )
        if not self.key:
            object.__setattr__(self, "key", _slugify_key(self.name, int(self.idx)))
        elif not self.key.isidentifier():
            raise ValueError(
                f"SliderSpec slider{self.idx}: key={self.key!r} must be a valid Python identifier"
            )

    @property
    def index(self) -> int:
        return self.idx


@dataclass(frozen=True)
class DspPluginSpec:
    """Single-source-of-truth specification for one Alchemist 2.0 JSFX plugin."""

    js_path: str
    sliders: tuple[SliderSpec, ...]
    category: str = "bus"
    module_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.js_path or not self.js_path.strip():
            raise ValueError("DspPluginSpec.js_path must be non-empty")
        if not self.sliders:
            raise ValueError(f"DspPluginSpec({self.js_path}) must define >= 1 slider")
        idxs = [s.idx for s in self.sliders]
        expected = list(range(1, len(self.sliders) + 1))
        if idxs != expected:
            raise ValueError(
                f"DspPluginSpec({self.js_path}) has non-contiguous slider indices: {idxs} != {expected}"
            )
        keys = [s.key for s in self.sliders]
        if len(set(keys)) != len(keys):
            raise ValueError(f"DspPluginSpec({self.js_path}) has duplicate slider keys: {keys}")

    @property
    def n_sliders(self) -> int:
        return len(self.sliders)

    def slider_keys(self) -> tuple[str, ...]:
        """Return ordered canonical Python parameter keys for sliders `1..N`."""
        return tuple(s.key for s in self.sliders)

    def default_sliders(self) -> list[float]:
        return [float(s.default) for s in self.sliders]

    def get_slider(self, name_or_key: str) -> SliderSpec:
        """Look up a `SliderSpec` by canonical `key` or exact JSFX header `name`."""
        for s in self.sliders:
            if s.key == name_or_key:
                return s
        for s in self.sliders:
            if s.name == name_or_key:
                return s
        raise KeyError(
            f"{self.js_path}: unknown slider {name_or_key!r}; valid keys: {list(self.slider_keys())}"
        )

    def to_rails(
        self,
        param_names: Sequence[str | tuple[str, str]] | None = None,
        overrides: Mapping[str, tuple[float, float, float]] | None = None,
        *,
        tol: float = 1e-6,
    ) -> tuple[tuple[str, float, float, float], ...]:
        """Return ordered `(name, lo, hi, init)` rail tuples derived directly from `SliderSpec`.

        Each element of `param_names` is either a slider `key`/`name` string or a
        `(rail_name, slider_ref)` 2-tuple when the PyTorch parameter name aliases a slider.
        Optional `overrides={name: (lo, hi, init)}` tighten bounds or shift neutral init
        strictly inside `[spec.min_val, spec.max_val]` (out-of-bounds raises `ValueError`).
        """
        items: Sequence[str | tuple[str, str]] = (
            self.slider_keys() if param_names is None else param_names
        )
        ov_map = dict(overrides or {})
        consumed_ov: set[str] = set()
        rails: list[tuple[str, float, float, float]] = []

        for item in items:
            if isinstance(item, str):
                rail_name, slider_ref = item, item
            elif (
                isinstance(item, tuple) and len(item) == 2 and all(isinstance(x, str) for x in item)
            ):
                rail_name, slider_ref = item
            else:
                raise TypeError(
                    f"{self.js_path}.to_rails: param_names entry must be str or (rail_name, slider_ref), got {item!r}"
                )
            spec = self.get_slider(slider_ref)
            ov_key: str | None = None
            if rail_name in ov_map:
                ov_key = rail_name
            elif slider_ref in ov_map:
                ov_key = slider_ref

            if ov_key is not None:
                consumed_ov.add(ov_key)
                ov = ov_map[ov_key]
                if not isinstance(ov, Sequence) or isinstance(ov, (str, bytes)) or len(ov) != 3:
                    raise ValueError(
                        f"{self.js_path}.to_rails({rail_name!r}): override must be (lo, hi, init), got {ov!r}"
                    )
                o_lo, o_hi, o_init = float(ov[0]), float(ov[1]), float(ov[2])
                if not (math.isfinite(o_lo) and math.isfinite(o_hi) and math.isfinite(o_init)):
                    raise ValueError(
                        f"{self.js_path}.to_rails({rail_name!r}): non-finite override {(o_lo, o_hi, o_init)}"
                    )
                if o_lo > o_hi:
                    raise ValueError(
                        f"{self.js_path}.to_rails({rail_name!r}): override lo={o_lo} > hi={o_hi}"
                    )
                if not (o_lo - tol <= o_init <= o_hi + tol):
                    raise ValueError(
                        f"{self.js_path}.to_rails({rail_name!r}): override init={o_init} outside [{o_lo}, {o_hi}]"
                    )
                if o_lo < spec.min_val - tol or o_hi > spec.max_val + tol:
                    raise ValueError(
                        f"{self.js_path}.to_rails({rail_name!r}): override [{o_lo}, {o_hi}] exceeds "
                        f"JSFX slider{spec.idx} bounds [{spec.min_val}, {spec.max_val}]"
                    )
                rails.append((rail_name, o_lo, o_hi, o_init))
            else:
                rails.append(
                    (rail_name, float(spec.min_val), float(spec.max_val), float(spec.default))
                )

        unused_ov = sorted(set(ov_map) - consumed_ov)
        if unused_ov:
            raise KeyError(f"{self.js_path}.to_rails: unknown override key(s) {unused_ov}")
        return tuple(rails)

    def pack_sliders(self, **named_values: float) -> list[float]:
        """Build the ordered `1..N` slider list by parameter name (omitted sliders default to `spec.default`).

        Raises `KeyError` on unknown slider names and `ValueError` on duplicate assignments,
        non-finite inputs, or out-of-bounds values.
        """
        by_key = {s.key: i for i, s in enumerate(self.sliders)}
        by_name = {s.name: i for i, s in enumerate(self.sliders)}
        vals = self.default_sliders()
        assigned: set[int] = set()
        tol = 1e-4

        for k, raw_v in named_values.items():
            idx = by_key.get(k)
            if idx is None:
                idx = by_name.get(k)
            if idx is None:
                raise KeyError(
                    f"{self.js_path}.pack_sliders: unknown slider {k!r}; valid keys: {list(by_key)}"
                )
            if idx in assigned:
                raise ValueError(
                    f"{self.js_path}.pack_sliders: duplicate assignment for slider{idx + 1} ({k!r})"
                )
            assigned.add(idx)
            fv = float(raw_v)
            spec = self.sliders[idx]
            if not math.isfinite(fv):
                raise ValueError(
                    f"{self.js_path} slider{spec.idx} ({spec.key}): non-finite value {raw_v!r}"
                )
            if not (spec.min_val - tol <= fv <= spec.max_val + tol):
                raise ValueError(
                    f"{self.js_path} slider{spec.idx} ({spec.key}): {fv} outside [{spec.min_val}, {spec.max_val}]"
                )
            vals[idx] = fv
        return vals

    def validate_sliders(self, values: Sequence[float], *, tol: float = 1e-4) -> list[str]:
        """Validate slider count, finiteness, and `[min_val, max_val]` bounds."""
        errors: list[str] = []
        vals = list(values)
        if len(vals) != len(self.sliders):
            errors.append(f"{self.js_path}: slider count {len(vals)} != spec {len(self.sliders)}")
            return errors
        for val, spec in zip(vals, self.sliders):
            fv = float(val)
            if not math.isfinite(fv):
                errors.append(
                    f"{self.js_path} slider{spec.idx} ({spec.name}): non-finite value {val!r}"
                )
            elif not (spec.min_val - tol <= fv <= spec.max_val + tol):
                errors.append(
                    f"{self.js_path} slider{spec.idx} ({spec.name}): {fv} outside [{spec.min_val}, {spec.max_val}]"
                )
        return errors

    def sync_jsfx_header(
        self,
        jsfx_root: Path | str | None = None,
        dry_run: bool = True,
        *,
        tol: float = 1e-4,
    ) -> dict[str, Any]:
        """Sync `sliderN:def<min,max,step>` lines in the `.jsfx` file from this spec.

        Preserves each line's step/enum `{...}` block, numeric formatting when unchanged,
        and label / inline `//` comments. When `dry_run=True` (default), reports diffs
        without modifying disk.
        """
        fpath = resolve_jsfx_file(self.js_path, jsfx_root=jsfx_root)
        raw_text = fpath.read_text(encoding="utf-8", errors="replace")
        lines = raw_text.splitlines(keepends=True)
        by_idx = {s.idx: s for s in self.sliders}
        found_idxs: set[int] = set()
        diffs: list[dict[str, Any]] = []
        new_lines: list[str] = []

        for raw_line in lines:
            if raw_line.endswith("\r\n"):
                body, eol = raw_line[:-2], "\r\n"
            elif raw_line.endswith("\n"):
                body, eol = raw_line[:-1], "\n"
            else:
                body, eol = raw_line, ""

            m = _SLIDER_LINE_RX.match(body)
            if m is None:
                new_lines.append(raw_line)
                continue

            idx = int(m.group(1))
            if idx not in by_idx:
                raise ValueError(
                    f"{self.js_path} ({fpath}): unexpected slider{idx} not in DspPluginSpec"
                )
            found_idxs.add(idx)
            spec = by_idx[idx]
            colon, old_def, old_min, old_max, old_step, old_tail = (
                m.group(2),
                m.group(3),
                m.group(4),
                m.group(5),
                m.group(6),
                m.group(7),
            )

            new_def = (
                old_def
                if abs(float(old_def.strip()) - spec.default) <= tol
                else _format_like(spec.default, old_def)
            )
            new_min = (
                old_min
                if abs(float(old_min.strip()) - spec.min_val) <= tol
                else _format_like(spec.min_val, old_min)
            )
            new_max = (
                old_max
                if abs(float(old_max.strip()) - spec.max_val) <= tol
                else _format_like(spec.max_val, old_max)
            )

            if "//" in old_tail:
                label_part, comment_rest = old_tail.split("//", 1)
                comment_suffix = "//" + comment_rest
            else:
                label_part, comment_suffix = old_tail, ""

            if label_part.strip().lower() == spec.name.strip().lower():
                new_tail = old_tail
            else:
                lead_ws = label_part[: len(label_part) - len(label_part.lstrip())]
                trail_ws = label_part[len(label_part.rstrip()) :] if comment_suffix else ""
                new_tail = f"{lead_ws}{spec.name}{trail_ws}{comment_suffix}"

            new_body = f"slider{idx}{colon}{new_def}<{new_min},{new_max},{old_step}>{new_tail}"
            if new_body != body:
                diffs.append({"slider": idx, "old": body, "new": new_body})
            new_lines.append(new_body + eol)

        missing = sorted(set(by_idx) - found_idxs)
        if missing:
            raise ValueError(
                f"{self.js_path} ({fpath}): missing sliderN lines in JSFX header: {missing}"
            )

        if diffs and not dry_run:
            fpath.write_text("".join(new_lines), encoding="utf-8")

        return {
            "js_path": self.js_path,
            "file": str(fpath),
            "dry_run": bool(dry_run),
            "changed": bool(diffs),
            "n_diffs": len(diffs),
            "diffs": diffs,
        }


def _s(idx: int, key: str, name: str, min_val: float, max_val: float, default: float) -> SliderSpec:
    return SliderSpec(
        idx=idx,
        key=key,
        name=name,
        min_val=float(min_val),
        max_val=float(max_val),
        default=float(default),
    )


def _spec(
    js_path: str,
    rows: Sequence[tuple[int, str, str, float, float, float]],
    *,
    category: str = "bus",
    module_names: tuple[str, ...] = (),
) -> DspPluginSpec:
    return DspPluginSpec(
        js_path=js_path,
        sliders=tuple(_s(*r) for r in rows),
        category=category,
        module_names=module_names,
    )


def _build_registry_from_dsp_graph() -> dict[str, DspPluginSpec]:
    """Derive all 30 `alchemist/<name>` specs directly from `dsp_graph.build_all_plugins()`."""
    from dsp_graph.plugins import build_all_plugins, load_all_plugins

    load_all_plugins()
    return {
        f"alchemist/{graph.name}": graph.to_plugin_spec(js_path=f"alchemist/{graph.name}")
        for graph in build_all_plugins().values()
    }


class _LazySpecRegistry(dict[str, DspPluginSpec]):
    """Zero-cycle lazy `dict` populated once on first access from `dsp_graph`."""

    def __init__(self) -> None:
        super().__init__()
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            super().update(_build_registry_from_dsp_graph())
            self._loaded = True

    def __getitem__(self, key: str) -> DspPluginSpec:
        self._ensure_loaded()
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        self._ensure_loaded()
        return super().get(key, default)

    def __contains__(self, key: object) -> bool:
        self._ensure_loaded()
        return super().__contains__(key)

    def __iter__(self):
        self._ensure_loaded()
        return super().__iter__()

    def __len__(self) -> int:
        self._ensure_loaded()
        return super().__len__()

    def __bool__(self) -> bool:
        self._ensure_loaded()
        return super().__bool__()

    def keys(self):
        self._ensure_loaded()
        return super().keys()

    def values(self):
        self._ensure_loaded()
        return super().values()

    def items(self):
        self._ensure_loaded()
        return super().items()

    def copy(self) -> dict[str, DspPluginSpec]:
        self._ensure_loaded()
        return dict(super().items())

    def __repr__(self) -> str:
        self._ensure_loaded()
        return super().__repr__()

    def __eq__(self, other: object) -> bool:
        self._ensure_loaded()
        return super().__eq__(other)

    def __ne__(self, other: object) -> bool:
        self._ensure_loaded()
        return super().__ne__(other)


DSP_PLUGIN_SPECS: dict[str, DspPluginSpec] = _LazySpecRegistry()


def slider_idx0(js_path: str, key: str) -> int:
    """Return the 0-indexed REAPER `PARMENV` slider index for `(js_path, key)`."""
    jp = str(js_path).strip()
    spec = DSP_PLUGIN_SPECS[jp]
    return spec.get_slider(key).idx - 1


def get_slider_val(
    js_path: str,
    sliders: Sequence[float] | None,
    key: str,
    default: float | None = None,
) -> float | None:
    """Read a slider value from `sliders` by canonical `key` (returns `default` if absent)."""
    if sliders is None:
        return default
    spec = DSP_PLUGIN_SPECS.get(str(js_path).strip())
    if spec is None:
        return default
    idx0 = spec.get_slider(key).idx - 1
    if 0 <= idx0 < len(sliders):
        return float(sliders[idx0])
    return default


def set_slider_vals(
    op: dict[str, Any],
    updates: Mapping[str, float],
    *,
    delta: bool = False,
    clamp_to_spec: bool = True,
) -> dict[str, Any]:
    """Update `op["sliders"]` by canonical slider keys (optionally relative `delta` and clamped)."""
    jp = str(op.get("js_path", "")).strip()
    spec = DSP_PLUGIN_SPECS[jp]
    raw_sl = op.get("sliders")
    if raw_sl is None or len(raw_sl) < spec.n_sliders:
        sl = spec.default_sliders()
        if raw_sl is not None:
            for i, v in enumerate(raw_sl[: spec.n_sliders]):
                sl[i] = float(v)
    else:
        sl = [float(v) for v in raw_sl]
    for key, raw_v in updates.items():
        s = spec.get_slider(key)
        idx0 = s.idx - 1
        nv = (sl[idx0] + float(raw_v)) if delta else float(raw_v)
        if clamp_to_spec:
            nv = max(s.min_val, min(s.max_val, nv))
        sl[idx0] = nv
    op["sliders"] = sl
    return op


# Canonical declarative dead/no-op JSFX rules:
#   js_path -> (combinator: "all"|"any", tuple[(key, op, threshold), ...])
# where op in ("le", "abs_le").
DEAD_FX_RULES: Mapping[str, tuple[str, tuple[tuple[str, str, float], ...]]] = {
    "alchemist/split_band_bass": (
        "all",
        (
            ("sub_ratio", "le", 1.03),
            ("grit_pct", "le", 0.5),
            ("clank_db", "abs_le", 0.15),
            ("mud_max_db", "le", 0.2),
        ),
    ),
    "alchemist/console_bus_sat": (
        "all",
        (("sat_pct", "le", 0.5), ("silk_pct", "le", 0.5)),
    ),
    "alchemist/rear_parallel_bus": (
        "all",
        (("wet_db", "le", -50.0),),
    ),
    "alchemist/vca_glue_clip": (
        "all",
        (("ratio", "le", 1.03), ("par_mix_pct", "le", 0.5), ("sat_pct", "le", 0.5)),
    ),
    "alchemist/vocal_serial_deess": (
        "all",
        (("fet_ratio", "le", 1.05), ("opto_cap_db", "le", 0.2), ("deess_max_cut_db", "le", 0.2)),
    ),
    "alchemist/drum_bleed_expander": (
        "any",
        (("ratio", "le", 1.03), ("max_atten_db", "le", 0.2)),
    ),
    "alchemist/ducked_stereo_delay": (
        "all",
        (("wet_mix_pct", "le", 0.5),),
    ),
    "alchemist/djent_lowend_lock": (
        "all",
        (("sub_ratio", "le", 1.03), ("chug_max_db", "le", 0.2)),
    ),
}


def evaluate_dead_fx(op: Mapping[str, Any]) -> str | None:
    """Return a human-readable reason if an `insert_jsfx` op is a dead no-op, else `None`."""
    if not isinstance(op, Mapping) or op.get("op") != "insert_jsfx" or op.get("bypassed"):
        return None
    jp = str(op.get("js_path", "")).strip()
    if jp.startswith("alchemist_gen/"):
        jp = "alchemist/" + jp.split("/", 1)[1]
    rule = DEAD_FX_RULES.get(jp)
    if rule is None:
        return None
    spec = DSP_PLUGIN_SPECS.get(jp)
    sl = op.get("sliders")
    if (
        spec is None
        or not isinstance(sl, Sequence)
        or isinstance(sl, (str, bytes))
        or len(sl) < spec.n_sliders
    ):
        return None
    comb, conds = rule
    matches: list[bool] = []
    parts: list[str] = []
    for key, cmp_op, thr in conds:
        val = float(sl[spec.get_slider(key).idx - 1])
        ok = (abs(val) <= thr) if cmp_op == "abs_le" else (val <= thr)
        matches.append(ok)
        parts.append(f"{key}={val:.2f}")
    is_dead = all(matches) if comb == "all" else any(matches)
    return ", ".join(parts) if is_dead else None


def resolve_jsfx_file(js_path: str, jsfx_root: Path | str | None = None) -> Path:
    """Resolve an `alchemist/...` JSFX path to its on-disk file."""
    root = Path(jsfx_root) if jsfx_root is not None else _DEFAULT_JSFX_ROOT
    direct = root / js_path
    if direct.is_file():
        return direct
    with_ext = root / f"{js_path}.jsfx"
    if with_ext.is_file():
        return with_ext
    raise FileNotFoundError(f"JSFX file not found for {js_path!r} under {root}")


def parse_jsfx_header(jsfx_file: Path | str) -> list[SliderSpec]:
    """Parse all `sliderN:default<min,max,step...>label` declarations from a JSFX file."""
    p = Path(jsfx_file)
    txt = p.read_text(encoding="utf-8", errors="replace")
    parsed: list[SliderSpec] = []
    for m in _SLIDER_RX.finditer(txt):
        idx = int(m.group(1))
        default = float(m.group(2).strip())
        min_val = float(m.group(3).strip())
        max_val = float(m.group(4).strip())
        label = m.group(6).strip() or f"slider{idx}"
        parsed.append(
            SliderSpec(idx=idx, name=label, min_val=min_val, max_val=max_val, default=default)
        )
    parsed.sort(key=lambda s: s.idx)
    if not parsed:
        raise ValueError(f"No sliderN: declarations found in JSFX {p}")
    idxs = [s.idx for s in parsed]
    if idxs != list(range(1, len(parsed) + 1)):
        raise ValueError(f"Non-contiguous JSFX slider indices in {p}: {idxs}")
    return parsed


def audit_jsfx_spec(
    spec: DspPluginSpec,
    *,
    jsfx_root: Path | str | None = None,
    tol: float = 1e-4,
) -> list[str]:
    """Audit one `DspPluginSpec` against its on-disk JSFX `sliderN:` header."""
    errors: list[str] = []
    try:
        fpath = resolve_jsfx_file(spec.js_path, jsfx_root=jsfx_root)
    except FileNotFoundError as exc:
        return [str(exc)]
    try:
        hdr = parse_jsfx_header(fpath)
    except ValueError as exc:
        return [str(exc)]
    if len(hdr) != len(spec.sliders):
        errors.append(f"{spec.js_path}: header slider count {len(hdr)} != spec {len(spec.sliders)}")
        return errors
    for h, s in zip(hdr, spec.sliders):
        if h.idx != s.idx:
            errors.append(f"{spec.js_path}: slider idx mismatch header={h.idx} vs spec={s.idx}")
        if abs(h.min_val - s.min_val) > tol:
            errors.append(
                f"{spec.js_path} slider{s.idx} ({s.name}): min mismatch header={h.min_val} vs spec={s.min_val}"
            )
        if abs(h.max_val - s.max_val) > tol:
            errors.append(
                f"{spec.js_path} slider{s.idx} ({s.name}): max mismatch header={h.max_val} vs spec={s.max_val}"
            )
        if abs(h.default - s.default) > tol:
            errors.append(
                f"{spec.js_path} slider{s.idx} ({s.name}): default mismatch header={h.default} vs spec={s.default}"
            )
        if h.name.strip().lower() != s.name.strip().lower():
            errors.append(
                f"{spec.js_path} slider{s.idx}: name mismatch header={h.name!r} vs spec={s.name!r}"
            )
    return errors


def audit_all_jsfx_specs(
    *,
    jsfx_root: Path | str | None = None,
    specs: Mapping[str, DspPluginSpec] | None = None,
    ops: Sequence[Mapping[str, Any]] | None = None,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Audit every registered JSFX `sliderN:` header against its spec and optional emitted ops."""
    reg = specs if specs is not None else DSP_PLUGIN_SPECS
    errors: list[str] = []
    sliders_checked = 0
    for spec in reg.values():
        sliders_checked += spec.n_sliders
        errors.extend(audit_jsfx_spec(spec, jsfx_root=jsfx_root, tol=tol))
    ops_checked = 0
    if ops is not None:
        jsfx_ops = [o for o in ops if o.get("op") == "insert_jsfx"]
        ops_checked = len(jsfx_ops)
        errors.extend(
            validate_recipe_ops_sliders(
                jsfx_ops,
                specs=reg,
                jsfx_root=jsfx_root,
                require_registered=True,
                tol=tol,
            )
        )
    return {
        "passed": len(errors) == 0,
        "plugins_checked": len(reg),
        "sliders_checked": sliders_checked,
        "ops_checked": ops_checked,
        "errors": errors,
    }


def sync_all_jsfx_headers(
    jsfx_root: Path | str | None = None,
    *,
    specs: Mapping[str, DspPluginSpec] | None = None,
    dry_run: bool = True,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Run `sync_jsfx_header` across every plugin in `DSP_PLUGIN_SPECS`."""
    reg = specs if specs is not None else DSP_PLUGIN_SPECS
    results: list[dict[str, Any]] = []
    total_diffs = 0
    changed_files: list[str] = []
    for spec in reg.values():
        res = spec.sync_jsfx_header(jsfx_root=jsfx_root, dry_run=dry_run, tol=tol)
        results.append(res)
        total_diffs += int(res["n_diffs"])
        if res["changed"]:
            changed_files.append(spec.js_path)
    return {
        "dry_run": bool(dry_run),
        "plugins_checked": len(reg),
        "changed_plugins": len(changed_files),
        "total_diffs": total_diffs,
        "changed_files": changed_files,
        "results": results,
    }


def validate_recipe_ops_sliders(
    ops: Sequence[Mapping[str, Any]],
    *,
    specs: Mapping[str, DspPluginSpec] | None = None,
    jsfx_root: Path | str | None = None,
    require_registered: bool = False,
    tol: float = 1e-4,
) -> list[str]:
    """Verify every `insert_jsfx` op emitted by `compile_to_recipe_ops` has in-bounds sliders."""
    reg = specs if specs is not None else DSP_PLUGIN_SPECS
    errors: list[str] = []
    for idx_op, op in enumerate(ops):
        if op.get("op") != "insert_jsfx":
            continue
        jp = str(op.get("js_path", "")).strip()
        sliders = op.get("sliders")
        if not isinstance(sliders, Sequence) or isinstance(sliders, (str, bytes)):
            errors.append(
                f"op[{idx_op}] ({jp}): sliders must be a sequence, got {type(sliders).__name__}"
            )
            continue
        spec = reg.get(jp)
        if spec is not None:
            for err in spec.validate_sliders(sliders, tol=tol):
                errors.append(f"op[{idx_op}] {err}")
        elif jp.startswith("alchemist/"):
            if require_registered:
                errors.append(
                    f"op[{idx_op}]: unregistered Alchemist JSFX {jp!r} missing from DSP_PLUGIN_SPECS"
                )
            else:
                try:
                    hdr = parse_jsfx_header(resolve_jsfx_file(jp, jsfx_root=jsfx_root))
                    tmp_spec = DspPluginSpec(js_path=jp, sliders=tuple(hdr))
                    for err in tmp_spec.validate_sliders(sliders, tol=tol):
                        errors.append(f"op[{idx_op}] {err}")
                except (FileNotFoundError, ValueError) as exc:
                    errors.append(f"op[{idx_op}] ({jp}): {exc}")
    return errors


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Alchemist 2.0 JSFX SSOT Spec Auditor & Header Sync CLI"
    )
    ap.add_argument(
        "--sync-headers",
        action="store_true",
        help="Check or update sliderN headers in JSFX files from DSP_PLUGIN_SPECS",
    )
    ap.add_argument(
        "--apply", action="store_true", help="Write header updates in-place (default is dry-run)"
    )
    ap.add_argument(
        "--audit", action="store_true", help="Run full header<->spec audit across DSP_PLUGIN_SPECS"
    )
    ap.add_argument(
        "--jsfx-root",
        type=str,
        default=None,
        help="Optional JSFX root directory (defaults to jsfx/)",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.sync_headers:
        rep = sync_all_jsfx_headers(jsfx_root=args.jsfx_root, dry_run=not args.apply)
        mode = "apply" if args.apply else "dry-run"
        print(
            f"[dsp_plugin_spec] sync-headers ({mode}): plugins={rep['plugins_checked']} "
            f"changed={rep['changed_plugins']} diffs={rep['total_diffs']}"
        )
        for res in rep["results"]:
            for d in res["diffs"][:3]:
                print(f"  {res['js_path']} slider{d['slider']}: {d['old']} -> {d['new']}")
        return 0
    rep_a = audit_all_jsfx_specs(jsfx_root=args.jsfx_root)
    print(
        f"[dsp_plugin_spec] audit: passed={rep_a['passed']} plugins={rep_a['plugins_checked']} "
        f"sliders={rep_a['sliders_checked']} errors={len(rep_a['errors'])}"
    )
    for err in rep_a["errors"][:10]:
        print(f"  ERR: {err}")
    return 0 if rep_a["passed"] else 1


__all__ = [
    "SliderSpec",
    "DspPluginSpec",
    "DSP_PLUGIN_SPECS",
    "DEAD_FX_RULES",
    "slider_idx0",
    "get_slider_val",
    "set_slider_vals",
    "evaluate_dead_fx",
    "resolve_jsfx_file",
    "parse_jsfx_header",
    "audit_jsfx_spec",
    "audit_all_jsfx_specs",
    "sync_all_jsfx_headers",
    "validate_recipe_ops_sliders",
    "build_parser",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
