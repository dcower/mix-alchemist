"""Typed Stage Boundary Contracts for Alchemist 2.0 (`mix_alchemist.engine.contracts`).

Unit-explicit `@dataclass` contracts (`RefMetaContract`, `Stage1Context`, `Stage3Output`,
`Stage3BOutput`, `Stage5Output`) with `__post_init__` invariant validation and
backwards-compatible `Mapping`/dict serialization (`to_dict()`, `[]`, `.get()`).
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

if TYPE_CHECKING:
    from mix_alchemist.engine.reference_profiler import ReferenceProfile
    from mix_alchemist.engine.song_session import SongSession
    from mix_alchemist.engine.track_topology import TrackTopology

OpDict = dict[str, Any]
JsonDict = dict[str, Any]


def _require_finite(name: str, val: float) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Contract invariant violated: {name} must be finite, got {val!r}")
    return fval


def _validate_stereo_2d(name: str, arr: Any) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise TypeError(
            f"Contract invariant violated: {name} must be np.ndarray, got {type(arr).__name__}"
        )
    if arr.ndim != 2 or 2 not in arr.shape or arr.size == 0:
        raise ValueError(
            f"Contract invariant violated: {name} must be non-empty 2-D stereo, got shape={arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Contract invariant violated: {name} contains NaN/Inf values")
    return arr


def _validate_ops_list(name: str, ops: Any) -> None:
    if not isinstance(ops, list):
        raise TypeError(
            f"Contract invariant violated: {name} must be list[dict], got {type(ops).__name__}"
        )
    for idx, op in enumerate(ops):
        if not isinstance(op, Mapping) or not str(op.get("op", "")).strip():
            raise ValueError(
                f"Contract invariant violated: {name}[{idx}] must be a mapping with non-empty 'op'"
            )


def validate_required_handoff(
    payload: Mapping[str, Any] | _ContractMappingMixin,
    required_fields: Sequence[str],
    stage_name: str,
    *,
    allow_none: Sequence[str] = (),
) -> None:
    """Validate that a cross-stage handoff payload contains all required fields."""
    if not isinstance(payload, (Mapping, _ContractMappingMixin)):
        raise TypeError(
            f"{stage_name} handoff must be a contract or mapping, got {type(payload).__name__}"
        )
    allowed = set(allow_none)
    missing: list[str] = []
    null_fields: list[str] = []
    for k in required_fields:
        if k not in payload:
            missing.append(k)
        elif k not in allowed and payload[k] is None:
            null_fields.append(k)
    if missing or null_fields:
        parts = []
        if missing:
            parts.append(f"missing={missing}")
        if null_fields:
            parts.append(f"null={null_fields}")
        raise ValueError(f"{stage_name} handoff invariant violated: {', '.join(parts)}")


_CONTROL_FIELD_HANDOFF_KEYS: tuple[str, ...] = (
    "in_dim",
    "rank",
    "hidden_dim",
    "channel_keys",
    "fc1_weight",
    "fc1_bias",
    "fc2_weight",
    "fc2_bias",
    "skip_weight",
    "W_by_key",
)


class _ContractMappingMixin:
    """Read-only Mapping + JSON-friendly serialization adapter over typed dataclass fields."""

    _KEY_ALIASES: ClassVar[dict[str, str]] = {}

    def _resolve_attr(self, key: str) -> str:
        mapped = self._KEY_ALIASES.get(key, key)
        if hasattr(self, mapped):
            return mapped
        raise KeyError(key)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, self._resolve_attr(key))

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        mapped = self._KEY_ALIASES.get(key, key)
        return hasattr(self, mapped)

    def keys(self) -> list[str]:
        return [f.name for f in fields(self)]  # type: ignore[arg-type]

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def __len__(self) -> int:
        return len(fields(self))  # type: ignore[arg-type]

    def field_items(self) -> list[tuple[str, Any]]:
        return [(k, getattr(self, k)) for k in self.keys()]

    def field_values(self) -> list[Any]:
        return [getattr(self, k) for k in self.keys()]

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields(self):  # type: ignore[arg-type]
            v = getattr(self, f.name)
            if isinstance(v, _ContractMappingMixin):
                out[f.name] = v.to_dict()
            elif isinstance(v, Path):
                out[f.name] = str(v)
            elif isinstance(v, tuple) and all(isinstance(x, Path) for x in v):
                out[f.name] = [str(x) for x in v]
            else:
                out[f.name] = v
        return out


@dataclass
class RefMetaContract(_ContractMappingMixin):
    """Typed reference-target & genre-tolerance contract produced by Stage 1."""

    _KEY_ALIASES: ClassVar[dict[str, str]] = {
        "ref_lufs": "ref_lufs_target",
    }

    ref_lufs_target: float = -11.5
    ref_ms_floor_db: float = -5.5
    ref_ms_ceil_db: float = -3.5
    ref_plr_min_db: float = 9.5
    ref_plr_max_db: float = 14.0
    sub_mono_min: float = 0.85
    adaptive_tolerances: dict[str, float] = field(default_factory=dict)
    ref_profile: ReferenceProfile | None = None
    diff_ref_bundle: JsonDict | None = None
    master_rails: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    ref_paths: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        self.ref_lufs_target = _require_finite("ref_lufs_target", self.ref_lufs_target)
        if not (-45.0 <= self.ref_lufs_target <= -1.0):
            raise ValueError(
                f"ref_lufs_target out of physical bounds [-45, -1] LUFS: {self.ref_lufs_target}"
            )
        self.ref_ms_floor_db = _require_finite("ref_ms_floor_db", self.ref_ms_floor_db)
        self.ref_ms_ceil_db = _require_finite("ref_ms_ceil_db", self.ref_ms_ceil_db)
        self.ref_plr_min_db = _require_finite("ref_plr_min_db", self.ref_plr_min_db)
        self.ref_plr_max_db = _require_finite("ref_plr_max_db", self.ref_plr_max_db)
        if self.ref_plr_min_db < 0.0 or self.ref_plr_max_db < self.ref_plr_min_db:
            raise ValueError(
                f"Invalid PLR bounds: ref_plr_min_db={self.ref_plr_min_db} > ref_plr_max_db={self.ref_plr_max_db}"
            )
        self.sub_mono_min = _require_finite("sub_mono_min", self.sub_mono_min)
        if not (-1.0 <= self.sub_mono_min <= 1.0):
            raise ValueError(f"sub_mono_min out of [-1, 1]: {self.sub_mono_min}")
        self.ref_paths = tuple(Path(p) for p in self.ref_paths)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | RefMetaContract) -> RefMetaContract:
        if isinstance(raw, cls):
            return raw
        return cls(
            ref_lufs_target=float(raw.get("ref_lufs_target", raw.get("ref_lufs", -11.5))),
            ref_ms_floor_db=float(raw.get("ref_ms_floor_db", -5.5)),
            ref_ms_ceil_db=float(raw.get("ref_ms_ceil_db", -3.5)),
            ref_plr_min_db=float(raw.get("ref_plr_min_db", 9.5)),
            ref_plr_max_db=float(raw.get("ref_plr_max_db", 14.0)),
            sub_mono_min=float(raw.get("sub_mono_min", 0.85)),
            adaptive_tolerances=dict(raw.get("adaptive_tolerances") or {}),
            ref_profile=raw.get("ref_profile"),
            diff_ref_bundle=raw.get("diff_ref_bundle"),
            master_rails=dict(raw.get("master_rails") or {}),
            ref_paths=tuple(Path(p) for p in (raw.get("ref_paths") or ())),
        )


@dataclass
class Stage1Context(_ContractMappingMixin):
    """Typed Stage-1 ingest, director, reference & hierarchical window extraction contract."""

    _KEY_ALIASES: ClassVar[dict[str, str]] = {
        "stems_4d": "stems_4d_stereo",
        "res_other": "res_other_stereo",
        "crop_lufs_0": "crop_lufs_0_lufs",
        "section_lufs_0": "section_lufs_0_lufs",
        "orig_ms": "orig_ms_db",
        "orig_gtr_rel": "orig_gtr_rel_db",
        "orig_other_vs_gtr": "orig_other_vs_gtr_db",
        "orig_drums_rel": "orig_drums_rel_db",
        "orig_bass_rel": "orig_bass_rel_db",
        "pre_gain": "pre_gain_linear",
        "base_vols": "base_vols_db",
    }

    session: SongSession
    items: list[dict[str, object]]
    stems_4d_stereo: np.ndarray
    res_other_stereo: np.ndarray | None
    parent_map: dict[int, int | None]
    pol_allowed: list[bool] | None
    has_native_room: bool
    crop_lufs_0_lufs: list[float]
    section_lufs_0_lufs: list[float]
    train_sec_ids: list[str]
    strata: list[str]
    orig_ms_db: list[float] | None
    orig_gtr_rel_db: list[float] | None
    orig_other_vs_gtr_db: list[float] | None
    orig_drums_rel_db: list[float] | None
    orig_bass_rel_db: list[float] | None
    kick_peaks: np.ndarray | list[np.ndarray] | None
    pre_gain_linear: float
    zero_point_parity_db: JsonDict
    curves_input: dict[str, np.ndarray]
    base_vols_db: dict[int, float]
    deharsh_tracks: list[int]
    aux_track: int | None
    ref_meta: RefMetaContract
    protected_fx: list[JsonDict]
    director_ops: list[OpDict]
    director_plan: JsonDict | None
    director_report: JsonDict
    vst_unlock: JsonDict
    stripped_graph: object
    x0_window_cache: dict[str, np.ndarray] = field(default_factory=dict)
    song_has_vocals: bool = False
    is_raw_multitrack: bool = False
    is_neutral_stems: bool = False
    neutralize_audit: JsonDict = field(default_factory=dict)
    topology: TrackTopology | None = None

    def __post_init__(self) -> None:
        if not self.items:
            raise ValueError("Stage1Context invariant violated: items must be non-empty")
        for idx, it in enumerate(self.items):
            if not isinstance(it, Mapping):
                raise TypeError(f"Stage1Context invariant violated: items[{idx}] must be a mapping")
            for req_k in ("orig", "name", "role"):
                if req_k not in it or it[req_k] is None:
                    raise ValueError(
                        f"Stage1Context invariant violated: items[{idx}] missing required field {req_k!r}"
                    )
        arr = self.stems_4d_stereo
        if not isinstance(arr, np.ndarray) or arr.ndim != 4:
            raise ValueError(
                f"Stage1Context invariant violated: stems_4d_stereo must be 4-D [K, W, 2, N], got "
                f"{getattr(arr, 'shape', type(arr).__name__)}"
            )
        k_stems, n_win, n_ch, n_samp = arr.shape
        if k_stems != len(self.items):
            raise ValueError(
                f"Stage1Context invariant violated: stems_4d K={k_stems} != len(items)={len(self.items)}"
            )
        if n_ch != 2:
            raise ValueError(
                f"Stage1Context invariant violated: stems_4d_stereo must be stereo (C=2), got C={n_ch}"
            )
        if n_win < 1 or n_samp < 1:
            raise ValueError(
                f"Stage1Context invariant violated: empty window/sample axis in stems_4d {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(
                "Stage1Context invariant violated: stems_4d_stereo contains NaN/Inf values"
            )
        if self.res_other_stereo is not None:
            r = self.res_other_stereo
            if not isinstance(r, np.ndarray) or r.ndim != 3 or r.shape != (n_win, 2, n_samp):
                raise ValueError(
                    f"Stage1Context invariant violated: res_other_stereo shape {getattr(r, 'shape', type(r).__name__)} "
                    f"!= expected {(n_win, 2, n_samp)}"
                )
            if not np.all(np.isfinite(r)):
                raise ValueError(
                    "Stage1Context invariant violated: res_other_stereo contains NaN/Inf values"
                )
        if len(self.crop_lufs_0_lufs) != n_win or len(self.section_lufs_0_lufs) != n_win:
            raise ValueError(
                f"Stage1Context invariant violated: crop_lufs_0 ({len(self.crop_lufs_0_lufs)}) / "
                f"section_lufs_0 ({len(self.section_lufs_0_lufs)}) length != n_win ({n_win})"
            )
        for v_name, seq in (
            ("crop_lufs_0_lufs", self.crop_lufs_0_lufs),
            ("section_lufs_0_lufs", self.section_lufs_0_lufs),
        ):
            for i_w, val in enumerate(seq):
                _require_finite(f"{v_name}[{i_w}]", val)
        if len(self.train_sec_ids) != n_win:
            raise ValueError(
                f"Stage1Context invariant violated: len(train_sec_ids)={len(self.train_sec_ids)} != {n_win}"
            )
        if len(self.strata) != n_win:
            raise ValueError(
                f"Stage1Context invariant violated: len(strata)={len(self.strata)} != {n_win}"
            )
        for opt_nm in (
            "orig_ms_db",
            "orig_gtr_rel_db",
            "orig_other_vs_gtr_db",
            "orig_drums_rel_db",
            "orig_bass_rel_db",
        ):
            opt_v = getattr(self, opt_nm)
            if opt_v is not None and len(opt_v) != n_win:
                raise ValueError(
                    f"Stage1Context invariant violated: len({opt_nm})={len(opt_v)} != {n_win}"
                )
        for tid, vdb in self.base_vols_db.items():
            _require_finite(f"base_vols_db[{tid}]", vdb)
        _validate_ops_list("Stage1Context.director_ops", self.director_ops)
        self.pre_gain_linear = _require_finite("pre_gain_linear", self.pre_gain_linear)
        if self.pre_gain_linear <= 0.0:
            raise ValueError(
                f"Stage1Context invariant violated: pre_gain_linear must be > 0, got {self.pre_gain_linear}"
            )
        if not isinstance(self.ref_meta, RefMetaContract):
            self.ref_meta = RefMetaContract.from_mapping(self.ref_meta)


@dataclass
class Stage3Output(_ContractMappingMixin):
    """Typed Stage-3 unified differentiable mix-graph optimization output contract."""

    _KEY_ALIASES: ClassVar[dict[str, str]] = {
        "ops": "recipe_ops",
        "opt_mix": "opt_mix_stereo",
        "base_mix": "base_mix_stereo",
    }

    recipe_ops: list[OpDict]
    opt_mix_stereo: np.ndarray
    base_mix_stereo: np.ndarray
    target_full_lufs: float
    diff_judge_loss: float
    subspace_basis: object = None
    vst_mutations: list[JsonDict] = field(default_factory=list)
    diagnostics: JsonDict = field(default_factory=dict)
    control_field_state: JsonDict | None = None

    def __post_init__(self) -> None:
        _validate_ops_list("Stage3Output.recipe_ops", self.recipe_ops)
        _validate_stereo_2d("opt_mix_stereo", self.opt_mix_stereo)
        _validate_stereo_2d("base_mix_stereo", self.base_mix_stereo)
        self.target_full_lufs = _require_finite("target_full_lufs", self.target_full_lufs)
        if not (-45.0 <= self.target_full_lufs <= -1.0):
            raise ValueError(
                f"Stage3Output invariant violated: target_full_lufs={self.target_full_lufs}"
            )
        self.diff_judge_loss = _require_finite("diff_judge_loss", self.diff_judge_loss)
        if not isinstance(self.diagnostics, Mapping):
            raise TypeError(
                f"Stage3Output invariant violated: diagnostics must be a mapping, got {type(self.diagnostics).__name__}"
            )
        if self.control_field_state is not None:
            validate_required_handoff(
                self.control_field_state,
                _CONTROL_FIELD_HANDOFF_KEYS,
                "Stage3->Stage4 control_field_state",
            )


@dataclass
class Stage3BOutput(_ContractMappingMixin):
    """Typed Stage-3B real-oracle polish output contract (SCBO or legacy)."""

    _KEY_ALIASES: ClassVar[dict[str, str]] = {
        "ops": "winner_ops",
        "tp": "tp_dbtp",
        "kp3": "kp3_db",
        "ms_floor": "ms_floor_db",
        "ms_ceil": "ms_ceil_db",
    }

    enabled: bool
    winner_ops: list[dict[str, Any]]
    solver: str = "disabled"
    feasible: bool = True
    lufs: float | None = None
    tp_dbtp: float | None = None
    kp3_db: float | None = None
    ms_floor_db: float | None = None
    ms_ceil_db: float | None = None
    yield_n: int = 0
    yield_feas: int = 0
    yield_rate_pct: float | None = None
    wall_s: float = 0.0
    raw_report: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_ops_list("Stage3BOutput.winner_ops", self.winner_ops)
        if not str(self.solver or "").strip():
            raise ValueError("Stage3BOutput invariant violated: solver must be a non-empty string")
        if self.yield_n < 0 or self.yield_feas < 0 or self.yield_feas > self.yield_n:
            raise ValueError(
                f"Stage3BOutput invariant violated: invalid yield counts feas={self.yield_feas}, n={self.yield_n}"
            )
        self.wall_s = _require_finite("wall_s", self.wall_s)
        if self.wall_s < 0.0:
            raise ValueError(f"Stage3BOutput invariant violated: wall_s={self.wall_s} < 0")
        for nm in ("lufs", "tp_dbtp", "kp3_db", "ms_floor_db", "ms_ceil_db"):
            v = getattr(self, nm)
            if v is not None:
                setattr(self, nm, _require_finite(nm, v))

    @classmethod
    def disabled(cls, ops: list[dict[str, Any]]) -> Stage3BOutput:
        return cls(
            enabled=False, winner_ops=list(ops), solver="disabled", raw_report={"enabled": False}
        )

    @classmethod
    def from_polish_result(
        cls, ops: list[dict[str, Any]], info: Mapping[str, Any]
    ) -> Stage3BOutput:
        rep = dict(info)
        yn = int(rep.get("yield_n") or 0)
        yf = int(rep.get("yield_feas") or 0)
        yr = float(rep["yield_rate_pct"]) if rep.get("yield_rate_pct") is not None else None
        return cls(
            enabled=bool(rep.get("enabled", False)),
            winner_ops=list(ops),
            solver=str(rep.get("solver", "disabled" if not rep.get("enabled") else "unknown")),
            feasible=bool(rep.get("feasible", True)),
            lufs=float(rep["lufs"]) if rep.get("lufs") is not None else None,
            tp_dbtp=float(rep["tp"]) if rep.get("tp") is not None else None,
            kp3_db=float(rep["kp3"]) if rep.get("kp3") is not None else None,
            ms_floor_db=float(rep["ms_floor"]) if rep.get("ms_floor") is not None else None,
            ms_ceil_db=float(rep["ms_ceil"]) if rep.get("ms_ceil") is not None else None,
            yield_n=yn,
            yield_feas=yf,
            yield_rate_pct=yr,
            wall_s=float(rep.get("wall_s") or 0.0),
            raw_report=rep,
        )

    def to_report_dict(self) -> dict[str, Any]:
        return (
            dict(self.raw_report)
            if self.raw_report
            else {"enabled": self.enabled, "solver": self.solver}
        )


@dataclass
class Stage4Output(_ContractMappingMixin):
    """Typed Stage-4 continuous automation (AutoCurves / NeuralMixControlField) output contract."""

    ops: list[OpDict]
    parmenv_ops: list[OpDict] = field(default_factory=list)
    vol_envelopes: list[JsonDict] = field(default_factory=list)
    traj: object = None
    telemetry: JsonDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_ops_list("Stage4Output.ops", self.ops)
        if not isinstance(self.parmenv_ops, list):
            raise TypeError(
                f"Stage4Output invariant violated: parmenv_ops must be list, got {type(self.parmenv_ops).__name__}"
            )
        if not isinstance(self.vol_envelopes, list):
            raise TypeError(
                f"Stage4Output invariant violated: vol_envelopes must be list, got {type(self.vol_envelopes).__name__}"
            )
        if not isinstance(self.telemetry, Mapping):
            raise TypeError(
                f"Stage4Output invariant violated: telemetry must be a mapping, got {type(self.telemetry).__name__}"
            )


@dataclass
class Stage5Output(_ContractMappingMixin):
    """Typed Stage-5 verification, MixScore_v2 & release-audit output contract."""

    song_name: str
    mode: str
    dry_run: bool
    recipe_path: str
    report_path: str
    harness_report_path: str
    pref_ui_path: str | None
    mix_score_v2: float
    baseline_mix_score_v2: float
    score_lift: float
    lufs: float
    tp_dbtp: float
    plr_db: float
    sub_mono: float
    ms_ratio_db: float
    kp3_db: float
    clips: int
    feasible: bool
    hard_failures: list[str]
    artist_fx_safe: bool
    ysfx_verified: bool
    stage_timings_s: dict[str, float]
    mix_score_v2_detail: dict[str, float] = field(default_factory=dict)
    artist_fx_audit: dict[str, Any] = field(default_factory=dict)
    stage5_release_audit: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        for req_s in ("song_name", "mode", "recipe_path", "report_path", "harness_report_path"):
            if not str(getattr(self, req_s) or "").strip():
                raise ValueError(f"Stage5Output invariant violated: {req_s} must be non-empty")
        for st_k, st_v in self.stage_timings_s.items():
            fv = _require_finite(f"stage_timings_s[{st_k}]", st_v)
            if fv < 0.0:
                raise ValueError(
                    f"Stage5Output invariant violated: stage_timings_s[{st_k}]={fv} < 0"
                )
        self.mix_score_v2 = _require_finite("mix_score_v2", self.mix_score_v2)
        self.baseline_mix_score_v2 = _require_finite(
            "baseline_mix_score_v2", self.baseline_mix_score_v2
        )
        self.score_lift = _require_finite("score_lift", self.score_lift)
        if not (0.0 <= self.mix_score_v2 <= 100.0):
            raise ValueError(
                f"Stage5Output invariant violated: mix_score_v2={self.mix_score_v2} outside [0, 100]"
            )
        if not (0.0 <= self.baseline_mix_score_v2 <= 100.0):
            raise ValueError(
                f"Stage5Output invariant violated: baseline_mix_score_v2={self.baseline_mix_score_v2} outside [0, 100]"
            )
        self.lufs = _require_finite("lufs", self.lufs)
        self.tp_dbtp = _require_finite("tp_dbtp", self.tp_dbtp)
        self.plr_db = _require_finite("plr_db", self.plr_db)
        self.sub_mono = _require_finite("sub_mono", self.sub_mono)
        self.ms_ratio_db = _require_finite("ms_ratio_db", self.ms_ratio_db)
        self.kp3_db = _require_finite("kp3_db", self.kp3_db)
        if not (-1.01 <= self.sub_mono <= 1.01):
            raise ValueError(
                f"Stage5Output invariant violated: sub_mono={self.sub_mono} outside [-1, 1]"
            )
        if self.clips < 0:
            raise ValueError(f"Stage5Output invariant violated: clips={self.clips} < 0")
        if self.feasible != (len(self.hard_failures) == 0):
            raise ValueError(
                f"Stage5Output invariant violated: feasible={self.feasible} inconsistent with "
                f"hard_failures={self.hard_failures}"
            )
        if not self.artist_fx_safe:
            raise ValueError("Stage5Output invariant violated: artist_fx_safe must be True")
