"""Unified Mix Brief & Human Steering (`alchemist_steering_v1`) schema and deterministic compiler."""

from __future__ import annotations

import datetime
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from mix_alchemist.engine import mix_critique as mc

STEERING_SCHEMA = "alchemist_steering_v1"
STEERING_KINDS: tuple[str, ...] = ("brief", "steering")
STEERING_PRESETS: tuple[str, ...] = ("neutral", "rock", "metal", "electronic", "acoustic")
DYNAMICS_FEELS: tuple[str, ...] = ("open", "punchy", "balanced", "glue", "dense")
STEERING_FAMILIES: tuple[str, ...] = ("drums", "bass", "guitars", "vocals_leads", "synths", "fx")
GRAFT_ROLES: tuple[str, ...] = ("drums", "bass", "guitars", "vocals", "space", "master")

FAMILY_ROLE_SETS: dict[str, frozenset[str]] = {
    "drums": frozenset(
        {"kick", "snare", "drums", "cymbals", "overheads", "room", "tom", "toms", "perc"}
    ),
    "bass": frozenset({"bass", "sub", "808"}),
    "guitars": frozenset({"guitar", "rhythm_gtr", "lead_guitar"}),
    "vocals_leads": frozenset({"vocal", "vocals", "lead_vocal", "bg_vocals", "lead"}),
    "synths": frozenset({"synth", "pad", "keys"}),
    "fx": frozenset({"sfx", "fx", "other"}),
}
FAMILY_CRITIQUE_ROLE: dict[str, str] = {
    "drums": "drums",
    "bass": "bass",
    "guitars": "guitars",
    "vocals_leads": "vocals",
    "synths": "other",
    "fx": "other",
}
_FAMILY_BOUNDS: tuple[tuple[str, float, float, float], ...] = (
    ("level_db", -6.0, 6.0, 0.0),
    ("low_db", -6.0, 6.0, 0.0),
    ("mid_db", -6.0, 6.0, 0.0),
    ("high_db", -6.0, 6.0, 0.0),
    ("width_pct", 0.0, 200.0, 100.0),
    ("punch", -3.0, 3.0, 0.0),
    ("room", -3.0, 3.0, 0.0),
)
_DYNAMICS_FEEL_TABLE: dict[str, tuple[float, float, float, float]] = {
    # (plr_min_offset, w_punch_bonus, lufs_offset, master_glue_drive_nudge)
    "open": (1.5, 0.4, 0.0, 0.0),
    "punchy": (0.8, 0.8, 0.0, 0.0),
    "balanced": (0.0, 0.0, 0.0, 0.0),
    "glue": (-0.4, 0.0, 0.0, 0.15),
    "dense": (-0.8, 0.0, 0.6, 0.0),
}
_PRESET_TWEAKS: dict[str, tuple[list[str], dict[str, Any], dict[str, dict[str, float]]]] = {
    "neutral": (["balanced tonal contour", "clean headroom"], {}, {}),
    "rock": (
        ["punchy drums", "forward midrange guitars", "warm cohesive master"],
        {"dynamics_feel": "punchy", "master_punch": 0.6, "master_warmth": 0.4},
        {
            "drums": {"level_db": 0.8, "punch": 0.8, "room": 0.4},
            "bass": {"level_db": 0.4, "low_db": 0.5, "mid_db": 0.4},
            "guitars": {"level_db": 0.5, "width_pct": 112.0},
        },
    ),
    "metal": (
        ["tight low-end", "articulate bass mids", "wide rhythm guitars", "clear drums"],
        {"dynamics_feel": "punchy", "master_punch": 0.9, "master_warmth": 0.2},
        {
            "drums": {"level_db": 1.0, "high_db": 0.6, "punch": 1.0, "room": 0.2},
            "bass": {"level_db": 0.5, "mid_db": 1.0, "width_pct": 95.0},
            "guitars": {"level_db": -0.3, "low_db": -0.5, "high_db": -0.5, "width_pct": 115.0},
        },
    ),
    "electronic": (
        ["controlled sub weight", "wide synths", "crisp transients"],
        {"dynamics_feel": "dense", "master_punch": 0.7, "master_warmth": 0.1},
        {
            "drums": {"level_db": 0.8, "low_db": 0.6, "punch": 0.9},
            "bass": {"level_db": 0.6, "low_db": 0.8, "width_pct": 90.0},
            "synths": {"width_pct": 120.0, "high_db": 0.5},
        },
    ),
    "acoustic": (
        ["open dynamic range", "natural room depth", "clear vocal presence"],
        {"dynamics_feel": "open", "master_punch": 0.0, "master_warmth": 0.5},
        {
            "vocals_leads": {"level_db": 0.8, "high_db": 0.5, "room": 0.5},
            "drums": {"room": 0.6, "punch": -0.2},
            "guitars": {"low_db": -0.4, "width_pct": 108.0},
        },
    ),
}


def _utc_now() -> str:
    return (
        datetime.datetime.now(datetime.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _req_num(val: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a number in [{lo}, {hi}], got {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or not (lo <= fv <= hi):
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {fv}")
    return fv


def default_steering_preset(preset: str = "neutral", *, kind: str = "brief") -> dict[str, Any]:
    """Return a valid `alchemist_steering_v1` document for the requested preset."""
    p_key, k_key = str(preset).strip().lower(), str(kind).strip().lower()
    if p_key not in _PRESET_TWEAKS:
        raise ValueError(f"Unknown preset {preset!r}; expected one of {STEERING_PRESETS}")
    if k_key not in STEERING_KINDS:
        raise ValueError(f"Unknown steering kind {kind!r}; expected one of {STEERING_KINDS}")
    goals, tgt_ov, fam_ov = _PRESET_TWEAKS[p_key]
    fams = {
        f: {k: d for k, _, _, d in _FAMILY_BOUNDS} | dict(fam_ov.get(f, {}))
        for f in STEERING_FAMILIES
    }
    tgts = {
        "lufs": None,
        "true_peak_dbtp": -1.0,
        "dynamics_feel": "balanced",
        "plr_offset_db": 0.0,
        "stereo_width_bias": 0.0,
        "master_punch": 0.0,
        "master_warmth": 0.0,
        **tgt_ov,
    }
    return {
        "schema": STEERING_SCHEMA,
        "kind": k_key,
        "created_at": _utc_now(),
        "source_run_dir": None,
        "intent": {"preset": p_key, "goals": list(goals), "notes": ""},
        "references": {"mix_refs": [], "ref_stems_dir": None, "ref_weight": 1.0},
        "targets": tgts,
        "graft": {"base": None, "donors": {}},
        "families": fams,
        "guards": {
            "preserve_automated_fx": True,
            "lock_track_roles": [],
            "lock_fader_tracks": [],
            "max_fader_move_db": 3.0,
            "max_eq_move_db": 4.5,
            "avoid_harsher_upper_mids": True,
        },
        "explicit_critiques": [],
        "pairwise_votes": [],
        "studio_snapshot": {"active_section": None, "base_direction": None, "lufs_matched": True},
    }


def validate_steering(
    doc: Mapping[str, Any], *, allow_studio_fader_range: bool = False
) -> dict[str, Any]:
    """Validate and normalize an `alchemist_steering_v1` mapping against hard safety rails."""
    if not isinstance(doc, Mapping):
        raise ValueError(f"Steering doc must be a mapping, got {type(doc).__name__}")
    schema = str(doc.get("schema", "")).strip()
    if schema != STEERING_SCHEMA:
        raise ValueError(f"Invalid steering schema {schema!r}; expected {STEERING_SCHEMA!r}")
    kind = str(doc.get("kind", "brief")).strip().lower()
    if kind not in STEERING_KINDS:
        raise ValueError(f"Invalid kind {kind!r}; expected one of {STEERING_KINDS}")
    intent_in = dict(doc.get("intent") or {})
    preset = str(intent_in.get("preset", "neutral")).strip().lower()
    if preset not in STEERING_PRESETS:
        raise ValueError(f"Invalid preset {preset!r}; expected one of {STEERING_PRESETS}")

    refs_in = dict(doc.get("references") or {})
    ref_w = _clamp(
        _req_num(refs_in.get("ref_weight", 1.0), "references.ref_weight", 0.1, 4.0), 0.25, 2.0
    )
    tgt_in = dict(doc.get("targets") or {})
    lufs_raw = tgt_in.get("lufs")
    lufs_val = None if lufs_raw is None else _req_num(lufs_raw, "targets.lufs", -24.0, -5.0)
    dyn_feel = str(tgt_in.get("dynamics_feel", "balanced")).strip().lower()
    if dyn_feel not in DYNAMICS_FEELS:
        raise ValueError(
            f"Invalid targets.dynamics_feel {dyn_feel!r}; expected one of {DYNAMICS_FEELS}"
        )

    graft_in = dict(doc.get("graft") or {})
    donors_clean: dict[str, str] = {}
    for rk, rv in dict(graft_in.get("donors") or {}).items():
        r_norm = str(rk).strip().lower()
        if r_norm not in GRAFT_ROLES:
            raise ValueError(f"Invalid graft donor role {rk!r}; expected one of {GRAFT_ROLES}")
        if rv is not None and str(rv).strip():
            donors_clean[r_norm] = str(rv).strip()

    fam_in = dict(doc.get("families") or {})
    fader_lo = -12.0 if allow_studio_fader_range else -6.0
    families = {
        fam: {
            k: _req_num(
                dict(fam_in.get(fam) or {}).get(k, d),
                f"families.{fam}.{k}",
                fader_lo if k == "level_db" else lo,
                hi,
            )
            for k, lo, hi, d in _FAMILY_BOUNDS
        }
        for fam in STEERING_FAMILIES
    }
    g_in = dict(doc.get("guards") or {})
    if not bool(g_in.get("preserve_automated_fx", True)):
        raise ValueError(
            "guards.preserve_automated_fx cannot be disabled (non-bypassable safety rail)"
        )
    mf, meq = g_in.get("max_fader_move_db", 3.0), g_in.get("max_eq_move_db", 4.5)
    guards = {
        "preserve_automated_fx": True,
        "lock_track_roles": [
            str(r).strip().lower() for r in (g_in.get("lock_track_roles") or ()) if str(r).strip()
        ],
        "lock_fader_tracks": [int(t) for t in (g_in.get("lock_fader_tracks") or ())],
        "max_fader_move_db": None
        if mf is None
        else _req_num(mf, "guards.max_fader_move_db", 0.25, 6.0),
        "max_eq_move_db": None if meq is None else _req_num(meq, "guards.max_eq_move_db", 0.5, 6.0),
        "avoid_harsher_upper_mids": bool(g_in.get("avoid_harsher_upper_mids", True)),
    }
    raw_cr = list(doc.get("explicit_critiques") or ())
    if raw_cr:
        mc.parse_critiques(raw_cr)

    votes_clean: list[dict[str, str]] = []
    for vi, vt in enumerate(doc.get("pairwise_votes") or ()):
        if not isinstance(vt, Mapping):
            raise ValueError(f"pairwise_votes[{vi}] must be a mapping")
        w, loser = str(vt.get("winner", "")).strip(), str(vt.get("loser", "")).strip()
        if not w or not loser or w == loser:
            raise ValueError(f"pairwise_votes[{vi}] requires distinct non-empty winner/loser")
        row = {"winner": w, "loser": loser}
        if vt.get("role"):
            row["role"] = str(vt["role"]).strip().lower()
        if vt.get("section"):
            row["section"] = str(vt["section"]).strip()
        votes_clean.append(row)

    return {
        "schema": STEERING_SCHEMA,
        "kind": kind,
        "created_at": str(doc.get("created_at") or _utc_now()),
        "source_run_dir": str(doc["source_run_dir"]) if doc.get("source_run_dir") else None,
        "intent": {
            "preset": preset,
            "goals": [str(g).strip() for g in (intent_in.get("goals") or ()) if str(g).strip()],
            "notes": str(intent_in.get("notes") or "").strip(),
        },
        "references": {
            "mix_refs": [str(p) for p in (refs_in.get("mix_refs") or ()) if str(p).strip()],
            "ref_stems_dir": str(refs_in["ref_stems_dir"])
            if refs_in.get("ref_stems_dir")
            else None,
            "ref_weight": round(ref_w, 4),
        },
        "targets": {
            "lufs": lufs_val,
            "true_peak_dbtp": _req_num(
                tgt_in.get("true_peak_dbtp", -1.0), "targets.true_peak_dbtp", -3.0, -0.3
            ),
            "dynamics_feel": dyn_feel,
            "plr_offset_db": _req_num(
                tgt_in.get("plr_offset_db", 0.0), "targets.plr_offset_db", -3.0, 3.0
            ),
            "stereo_width_bias": _req_num(
                tgt_in.get("stereo_width_bias", 0.0), "targets.stereo_width_bias", -3.0, 3.0
            ),
            "master_punch": _req_num(
                tgt_in.get("master_punch", 0.0), "targets.master_punch", -3.0, 3.0
            ),
            "master_warmth": _req_num(
                tgt_in.get("master_warmth", 0.0), "targets.master_warmth", -3.0, 3.0
            ),
        },
        "graft": {
            "base": str(graft_in["base"]).strip() if graft_in.get("base") else None,
            "donors": donors_clean,
        },
        "families": families,
        "guards": guards,
        "explicit_critiques": [str(c) if isinstance(c, str) else dict(c) for c in raw_cr],
        "pairwise_votes": votes_clean,
        "studio_snapshot": dict(doc.get("studio_snapshot") or {}),
    }


def load_steering(path: str | Path, *, allow_studio_fader_range: bool = False) -> dict[str, Any]:
    """Read and validate an `alchemist_steering_v1` JSON file."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Steering file not found: {p}")
    return validate_steering(
        json.loads(p.read_text(encoding="utf-8")), allow_studio_fader_range=allow_studio_fader_range
    )


def save_steering(doc: Mapping[str, Any], path: str | Path) -> Path:
    """Validate and atomically write an `alchemist_steering_v1` JSON file."""
    clean = validate_steering(doc)
    out_p = Path(path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".steering_", suffix=".tmp", dir=str(out_p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(clean, fh, indent=2)
        os.replace(tmp_name, out_p)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return out_p


@dataclass
class CompiledSteering:
    """Deterministic compiled representation of an `alchemist_steering_v1` document."""

    schema: str
    kind: str
    preset: str
    has_human_tweaks: bool
    fader_deltas_db: dict[str, float] = field(default_factory=dict)
    fader_warmstart_db: dict[str, float] = field(default_factory=dict)
    eq_deltas_db: dict[str, dict[str, float]] = field(default_factory=dict)
    width_nudges: dict[str, float] = field(default_factory=dict)
    punch_nudges: dict[str, float] = field(default_factory=dict)
    room_nudges: dict[str, float] = field(default_factory=dict)
    stem_anchor_shifts_db: dict[str, float] = field(default_factory=dict)
    critiques: list[mc.MixCritique] = field(default_factory=list)
    target_lufs: float | None = None
    true_peak_dbtp: float = -1.0
    dynamics_feel: str = "balanced"
    plr_min_offset_db: float = 0.0
    lufs_offset_db: float = 0.0
    w_punch_bonus: float = 0.0
    master_glue_drive_nudge: float = 0.0
    master_warmth_nudge: float = 0.0
    stereo_width_bias: float = 0.0
    ref_paths: list[str] = field(default_factory=list)
    ref_stems_dir: str | None = None
    ref_weight: float = 1.0
    w_critique: float = 6.0
    graft_base: str | None = None
    graft_donors: dict[str, str] = field(default_factory=dict)
    pairwise_votes: list[dict[str, str]] = field(default_factory=list)
    max_fader_move_db: float | None = 3.0
    max_eq_move_db: float | None = 4.5
    lock_track_roles: list[str] = field(default_factory=list)
    lock_fader_tracks: list[int] = field(default_factory=list)
    avoid_harsher_upper_mids: bool = True
    preserve_automated_fx: bool = True
    goals: list[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "critiques": [c.to_dict() for c in self.critiques]}


def _family_energy_weights(topology: Any) -> dict[str, float]:
    if topology is None:
        return {"synths": 0.5, "fx": 0.5}
    e_syn = e_fx = 0.0
    for tr in getattr(topology, "graph_tracks", ()) or ():
        role, rms = (
            str(getattr(tr, "role", "")).strip().lower(),
            float(getattr(tr, "rms_lin", 0.0) or 0.0),
        )
        p = rms * rms if rms > 0.0 else 1.0
        if role in FAMILY_ROLE_SETS["synths"]:
            e_syn += p
        elif role in FAMILY_ROLE_SETS["fx"]:
            e_fx += p
    tot = e_syn + e_fx
    return {"synths": e_syn / tot, "fx": e_fx / tot} if tot > 0.0 else {"synths": 0.5, "fx": 0.5}


def compile_steering(doc: Mapping[str, Any], *, topology: Any = None) -> CompiledSteering:
    """Pure deterministic compiler mapping `alchemist_steering_v1` to engine primitives."""
    v = validate_steering(doc, allow_studio_fader_range=True)
    fader_d, fader_w, eq_d, width_n, punch_n, room_n, anchors = {}, {}, {}, {}, {}, {}, {}
    critiques: list[mc.MixCritique] = []
    other_w = _family_energy_weights(topology)
    o_num = o_den = 0.0

    for fam in STEERING_FAMILIES:
        fc, c_role = v["families"][fam], FAMILY_CRITIQUE_ROLE[fam]
        d_lvl = _clamp(fc["level_db"], -4.5, 4.5)
        if abs(d_lvl) > 1e-6:
            fader_d[fam], fader_w[fam] = round(d_lvl, 4), round(0.75 * d_lvl, 4)
            if fam not in ("synths", "fx"):
                anchors[c_role] = round(_clamp(d_lvl, -4.0, 4.0), 4)
        if fam in ("synths", "fx"):
            o_num += other_w[fam] * _clamp(d_lvl, -4.0, 4.0)
            o_den += other_w[fam]
        if abs(d_lvl) >= 0.25:
            critiques.append(
                mc.MixCritique(
                    c_role,
                    "level",
                    _clamp(d_lvl / 1.5, -2.5, 2.5),
                    min(2.5, 0.8 + 0.45 * abs(d_lvl)),
                )
            )
        d_low, d_mid, d_high = fc["low_db"], fc["mid_db"], fc["high_db"]
        if any(abs(x) > 1e-6 for x in (d_low, d_mid, d_high)):
            eq_d[fam] = {
                "col_0": round(0.5 * d_low, 4),
                "g_lm": round(0.65 * d_low, 4),
                "g_mid": round(0.8 * d_mid, 4),
                "g_pr": round(0.35 * d_high, 4),
                "g_air": round(0.75 * d_high, 4),
            }
        if abs(d_low) >= 0.4:
            critiques.append(mc.MixCritique(c_role, "low_mid", d_low / 2.0, 1.2))
            if c_role in ("drums", "bass"):
                critiques.append(mc.MixCritique(c_role, "sub", d_low / 2.5, 0.9))
        if abs(d_mid) >= 0.4:
            critiques.append(mc.MixCritique(c_role, "mids", d_mid / 2.0, 1.4))
        if abs(d_high) >= 0.4:
            critiques.extend(
                [
                    mc.MixCritique(c_role, "air", d_high / 2.0, 1.2),
                    mc.MixCritique(c_role, "presence", 0.4 * (d_high / 2.0), 1.0),
                ]
            )
        dw = (fc["width_pct"] - 100.0) / 50.0
        if abs(dw) >= 0.1:
            width_n[fam] = round(0.35 * dw, 4)
            critiques.append(mc.MixCritique(c_role, "width", _clamp(dw, -2.0, 2.0), 1.2))
        if abs(fc["punch"]) >= 0.2:
            punch_n[fam] = round(0.20 * fc["punch"], 4)
            critiques.append(mc.MixCritique(c_role, "punch", fc["punch"], 1.5))
        if abs(fc["room"]) >= 0.2:
            room_n[fam] = round(0.04 * fc["room"], 4)
            critiques.append(mc.MixCritique(c_role, "room", fc["room"], 1.2))
    if o_den > 0.0 and ("synths" in fader_d or "fx" in fader_d):
        anchors["other"] = round(_clamp(o_num / o_den, -4.0, 4.0), 4)

    tgt = v["targets"]
    plr_f, w_punch, lufs_off, glue_drv = _DYNAMICS_FEEL_TABLE[tgt["dynamics_feel"]]
    plr_off = plr_f + float(tgt["plr_offset_db"]) + 0.35 * float(tgt["master_punch"])
    if tgt["dynamics_feel"] == "punchy":
        critiques.append(mc.MixCritique("master", "punch", 0.8, 1.4))
    if abs(tgt["master_punch"]) >= 0.1:
        critiques.extend(
            [
                mc.MixCritique("master", "punch", tgt["master_punch"], 1.3),
                mc.MixCritique("drums", "punch", 0.6 * tgt["master_punch"], 1.1),
            ]
        )
    if abs(tgt["master_warmth"]) >= 0.1:
        critiques.extend(
            [
                mc.MixCritique("master", "low_mid", 0.5 * tgt["master_warmth"], 1.1),
                mc.MixCritique("master", "air", -0.35 * tgt["master_warmth"], 1.0),
            ]
        )
    if abs(tgt["stereo_width_bias"]) >= 0.1:
        critiques.append(
            mc.MixCritique("master", "width", _clamp(tgt["stereo_width_bias"], -2.0, 2.0), 1.0)
        )
    if v["explicit_critiques"]:
        critiques.extend(mc.parse_critiques(v["explicit_critiques"]))

    has_tweaks = bool(
        critiques
        or fader_d
        or eq_d
        or width_n
        or punch_n
        or room_n
        or tgt["dynamics_feel"] != "balanced"
        or abs(tgt["plr_offset_db"]) > 1e-6
        or abs(tgt["master_punch"]) > 1e-6
        or abs(tgt["master_warmth"]) > 1e-6
        or v["graft"]["donors"]
        or v["pairwise_votes"]
    )
    return CompiledSteering(
        schema=v["schema"],
        kind=v["kind"],
        preset=v["intent"]["preset"],
        has_human_tweaks=has_tweaks,
        fader_deltas_db=fader_d,
        fader_warmstart_db=fader_w,
        eq_deltas_db=eq_d,
        width_nudges=width_n,
        punch_nudges=punch_n,
        room_nudges=room_n,
        stem_anchor_shifts_db=anchors,
        critiques=critiques,
        target_lufs=tgt["lufs"],
        true_peak_dbtp=float(tgt["true_peak_dbtp"]),
        dynamics_feel=tgt["dynamics_feel"],
        plr_min_offset_db=round(plr_off, 4),
        lufs_offset_db=round(lufs_off, 4),
        w_punch_bonus=round(w_punch, 4),
        master_glue_drive_nudge=round(glue_drv, 4),
        master_warmth_nudge=round(0.18 * float(tgt["master_warmth"]), 4),
        stereo_width_bias=float(tgt["stereo_width_bias"]),
        ref_paths=list(v["references"]["mix_refs"]),
        ref_stems_dir=v["references"]["ref_stems_dir"],
        ref_weight=float(v["references"]["ref_weight"]),
        w_critique=(12.0 if has_tweaks else 6.0),
        graft_base=v["graft"]["base"],
        graft_donors=dict(v["graft"]["donors"]),
        pairwise_votes=list(v["pairwise_votes"]),
        max_fader_move_db=v["guards"]["max_fader_move_db"],
        max_eq_move_db=v["guards"]["max_eq_move_db"],
        lock_track_roles=list(v["guards"]["lock_track_roles"]),
        lock_fader_tracks=list(v["guards"]["lock_fader_tracks"]),
        avoid_harsher_upper_mids=bool(v["guards"]["avoid_harsher_upper_mids"]),
        goals=list(v["intent"]["goals"]),
        notes=v["intent"]["notes"],
    )


def apply_steering_to_floor_and_weights(
    compiled: CompiledSteering, floor_cfg: Any, weights: Any
) -> tuple[Any, Any]:
    """Apply compiled dynamics feel, harshness guard, and reference weighting to judge configs."""
    floor_cfg.plr_min_db = max(6.0, float(floor_cfg.plr_min_db) + compiled.plr_min_offset_db)
    floor_cfg.tp_max_dbtp = min(float(floor_cfg.tp_max_dbtp), compiled.true_peak_dbtp - 0.18)
    if compiled.lufs_offset_db:
        floor_cfg.lufs_target = float(floor_cfg.lufs_target) + compiled.lufs_offset_db
    if compiled.avoid_harsher_upper_mids:
        floor_cfg.kp3_max_db = max(1.0, float(floor_cfg.kp3_max_db) - 0.35)
    rw = _clamp(compiled.ref_weight, 0.25, 2.0)
    for attr in ("w_pq", "w_ce", "w_bt", "w_era", "w_v2", "w_scos"):
        if hasattr(weights, attr):
            setattr(weights, attr, float(getattr(weights, attr)) * rw)
    weights.w_critique = float(compiled.w_critique)
    return floor_cfg, weights


def resolve_steering_family_indices(graph: Any, family: str) -> list[int]:
    """Return top-level (or fallback sub-role) stem indices matching a steering family."""
    roles = FAMILY_ROLE_SETS.get(family, frozenset())
    roots = [
        i
        for i, sp in enumerate(graph.specs)
        if sp.parent_idx is None
        or sp.parent_idx not in graph.idx_by_tid
        or graph.idx_by_tid[sp.parent_idx] == i
    ]
    hits = [i for i in roots if str(graph.specs[i].role).strip().lower() in roles]
    return hits or [i for i, sp in enumerate(graph.specs) if str(sp.role).strip().lower() in roles]


def _nudge_module_param(mod: nn.Module, key: str, delta: float) -> None:
    if hasattr(mod, "keys") and hasattr(mod, "raw_u") and key in mod.keys:
        idx = list(mod.keys).index(key)
        nxt = _clamp(float(torch.sigmoid(mod.raw_u.data[idx]).item()) + delta, 0.05, 0.95)
        mod.raw_u.data[idx] = math.log(nxt / (1.0 - nxt))


@torch.no_grad()
def apply_steering_warmstart(graph: Any, compiled: CompiledSteering) -> dict[str, Any]:
    """Apply compiled steering warmstarts, rail caps, and fader lock grad masks safely."""
    if compiled.max_fader_move_db is not None:
        cap = float(compiled.max_fader_move_db)
        graph.fader_lo.data.copy_(
            torch.maximum(graph.fader_lo.data, torch.full_like(graph.fader_lo, -cap))
        )
        graph.fader_lim.data.copy_(
            torch.minimum(graph.fader_lim.data, torch.full_like(graph.fader_lim, cap))
        )
    if compiled.max_eq_move_db is not None:
        ecap = float(compiled.max_eq_move_db)
        graph.eq_lim.data.copy_(
            torch.minimum(graph.eq_lim.data, torch.full_like(graph.eq_lim, ecap))
        )
        if hasattr(graph, "g_air_hi"):
            graph.g_air_hi.data.copy_(
                torch.minimum(graph.g_air_hi.data, torch.full_like(graph.g_air_hi, ecap))
            )

    applied_faders: dict[str, float] = {}
    for fam, d_db in compiled.fader_warmstart_db.items():
        idxs = resolve_steering_family_indices(graph, fam)
        for i in idxs:
            graph.fader_db.data[i] = _clamp(
                float(graph.fader_db.data[i].item()) + d_db,
                float(graph.fader_lo[i].item()),
                float(graph.fader_lim[i].item()),
            )
        if idxs:
            applied_faders[fam] = d_db

    applied_eq: dict[str, dict[str, float]] = {}
    bcol = {
        "g_lm": 1,
        "g_mid": (2 if graph.n_eq_bands == 5 else 1),
        "g_pr": graph.n_eq_bands - 2,
        "g_air": graph.n_eq_bands - 1,
    }
    for fam, bands in compiled.eq_deltas_db.items():
        idxs = resolve_steering_family_indices(graph, fam)
        for i in idxs:
            lim = float(graph.eq_lim[i].item())
            if lim < 1e-4:
                continue
            for bname, db_val in bands.items():
                if bname == "col_0":
                    graph.eq_block.data[i, 0] = _clamp(
                        float(graph.eq_block.data[i, 0].item()) - 0.05 * db_val, 0.0, 0.35
                    )
                    graph.eq_block.data[i, 1] = _clamp(
                        float(graph.eq_block.data[i, 1].item()) + 0.5 * db_val / lim, -0.95, 0.95
                    )
                    continue
                denom = (
                    float(graph.g_air_hi[i].item())
                    if (bname == "g_air" and db_val > 0.0 and hasattr(graph, "g_air_hi"))
                    else lim
                )
                if denom >= 1e-4:
                    sc = 0.5 if (bname == "g_mid" and graph.n_eq_bands != 5) else 1.0
                    graph.eq_block.data[i, bcol[bname]] = _clamp(
                        float(graph.eq_block.data[i, bcol[bname]].item()) + sc * db_val / denom,
                        -0.95,
                        0.95,
                    )
        if idxs:
            applied_eq[fam] = dict(bands)

    bfx = getattr(graph, "bus_fx", {})
    for fam, dw in compiled.width_nudges.items():
        mk = "gtr_ms_stage" if fam == "guitars" else ("synth_ms_stage" if fam == "synths" else None)
        if mk and mk in bfx:
            if hasattr(bfx[mk], "raw") and bfx[mk].raw.numel() >= 7:
                bfx[mk].raw.data[5:7] += dw
            elif hasattr(bfx[mk], "raw_u"):
                _nudge_module_param(bfx[mk], "side_width_db", 0.5 * dw)
    for fam, dp in compiled.punch_nudges.items():
        if fam == "drums":
            for mk in ("drum_punch", "kick_punch"):
                if mk in bfx:
                    _nudge_module_param(bfx[mk], "low_punch_db", dp)
                    _nudge_module_param(bfx[mk], "snap_db", dp)
    for fam, dr in compiled.room_nudges.items():
        for i in [
            j
            for j in resolve_steering_family_indices(graph, fam)
            if float(graph.room_mask[j].item()) > 0.5
        ]:
            cap_i = (
                float(graph.room_send_cap[i].item()) if hasattr(graph, "room_send_cap") else 0.12
            )
            graph.room_send.data[i] = _clamp(float(graph.room_send.data[i].item()) + dr, 0.0, cap_i)
    if compiled.master_glue_drive_nudge and getattr(graph, "master_glue", None) is not None:
        _nudge_module_param(graph.master_glue, "thresh_db", -compiled.master_glue_drive_nudge)
        _nudge_module_param(graph.master_glue, "sat_pct", compiled.master_glue_drive_nudge)
    if compiled.master_warmth_nudge and getattr(graph, "master_rack", None) is not None:
        for mk in ("mid_triode_pct", "side_pentode_pct", "mid_tilt_db"):
            _nudge_module_param(graph.master_rack, mk, compiled.master_warmth_nudge)

    l_roles, l_tids = set(compiled.lock_track_roles), set(compiled.lock_fader_tracks)
    locked_idxs = sorted(
        {
            i
            for i, sp in enumerate(graph.specs)
            if int(sp.track_idx) in l_tids or str(sp.role).strip().lower() in l_roles
        }
    )
    graph._steering_locked_fader_indices = locked_idxs
    if locked_idxs:
        mask = torch.ones_like(graph.fader_db)
        mask[locked_idxs] = 0.0
        graph.fader_db.register_hook(lambda grad, m=mask: grad * m.to(grad.device, grad.dtype))
    return {"faders": applied_faders, "eq": applied_eq, "locked_fader_indices": locked_idxs}


def format_steering_explanation(compiled: CompiledSteering) -> str:
    """Format a compact <= 20-line human/LLM-readable explanation of compiled steering."""
    lines = [
        f"Steering [{compiled.kind}] schema={compiled.schema} preset={compiled.preset} tweaks={compiled.has_human_tweaks}",
        f"Targets: lufs={compiled.target_lufs} tp={compiled.true_peak_dbtp:.2f} feel={compiled.dynamics_feel} "
        f"plr_off={compiled.plr_min_offset_db:+.2f} ref_w={compiled.ref_weight:.2f} w_critique={compiled.w_critique:.1f}",
    ]
    if compiled.fader_warmstart_db:
        lines.append(
            "Fader warmstart (dB): "
            + ", ".join(f"{k}:{v:+.2f}" for k, v in compiled.fader_warmstart_db.items())
        )
    if compiled.stem_anchor_shifts_db:
        lines.append(
            "Anchor shifts (dB): "
            + ", ".join(f"{k}:{v:+.2f}" for k, v in compiled.stem_anchor_shifts_db.items())
        )
    if compiled.eq_deltas_db:
        lines.append(
            "EQ deltas: "
            + "; ".join(
                f"{k}({','.join(f'{b}:{v:+.2f}' for b, v in bs.items() if abs(v) > 1e-4)})"
                for k, bs in compiled.eq_deltas_db.items()
            )[:180]
        )
    if compiled.width_nudges or compiled.punch_nudges or compiled.room_nudges:
        parts = (
            [f"w:{k}={v:+.2f}" for k, v in compiled.width_nudges.items()]
            + [f"p:{k}={v:+.2f}" for k, v in compiled.punch_nudges.items()]
            + [f"r:{k}={v:+.2f}" for k, v in compiled.room_nudges.items()]
        )
        lines.append("Bus nudges: " + ", ".join(parts[:8]))
    if compiled.master_glue_drive_nudge or compiled.master_warmth_nudge:
        lines.append(
            f"Master nudges: glue={compiled.master_glue_drive_nudge:+.2f} warmth={compiled.master_warmth_nudge:+.2f}"
        )
    if compiled.graft_donors:
        lines.append(f"Graft: base={compiled.graft_base} donors={compiled.graft_donors}")
    if compiled.critiques:
        lines.append(
            f"Critiques ({len(compiled.critiques)}): "
            + " | ".join(c.spec_str for c in compiled.critiques[:8])
        )
    if compiled.pairwise_votes:
        lines.append(f"Pairwise votes: {len(compiled.pairwise_votes)}")
    lines.append(
        f"Guards: preserve_fx={compiled.preserve_automated_fx} deharsh={compiled.avoid_harsher_upper_mids} max_fader={compiled.max_fader_move_db} max_eq={compiled.max_eq_move_db}"
    )
    return "\n".join(lines[:18])


def write_run_context(
    out_dir: str | Path,
    *,
    kind: str,
    song_name: str,
    input_path: str | Path,
    ref_paths: Sequence[str | Path] = (),
    ref_stems_dir: str | Path | None = None,
    mode: str = "standard",
    target_lufs: float | None = None,
    sr: int | None = None,
    duration_s: float | None = None,
    sections: Sequence[Any] = (),
    brief_path: str | Path | None = None,
    steering_path: str | Path | None = None,
    neural_profile: str = "auto",
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Persist a self-describing `run_context.json` so `studio` and `iterate` need no re-passed flags."""
    od = Path(out_dir).expanduser().resolve()
    od.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema": "alchemist_run_context_v1",
        "kind": str(kind),
        "song_name": str(song_name),
        "input_path": str(Path(input_path).expanduser().resolve()),
        "ref_paths": [str(Path(p).expanduser().resolve()) for p in ref_paths if str(p).strip()],
        "ref_stems_dir": str(Path(ref_stems_dir).expanduser().resolve()) if ref_stems_dir else None,
        "mode": str(mode),
        "target_lufs": (None if target_lufs is None else float(target_lufs)),
        "sr": (None if sr is None else int(sr)),
        "duration_s": (None if duration_s is None else round(float(duration_s), 3)),
        "sections": list(sections),
        "brief_path": str(Path(brief_path).expanduser().resolve()) if brief_path else None,
        "steering_path": str(Path(steering_path).expanduser().resolve()) if steering_path else None,
        "neural_profile": str(neural_profile),
        "created_at": _utc_now(),
    }
    if extra:
        payload.update(dict(extra))
    out_p = od / "run_context.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_p


__all__ = [
    "DYNAMICS_FEELS",
    "FAMILY_CRITIQUE_ROLE",
    "FAMILY_ROLE_SETS",
    "GRAFT_ROLES",
    "STEERING_FAMILIES",
    "STEERING_KINDS",
    "STEERING_PRESETS",
    "STEERING_SCHEMA",
    "CompiledSteering",
    "apply_steering_to_floor_and_weights",
    "apply_steering_warmstart",
    "compile_steering",
    "default_steering_preset",
    "format_steering_explanation",
    "load_steering",
    "resolve_steering_family_indices",
    "save_steering",
    "validate_steering",
    "write_run_context",
]
