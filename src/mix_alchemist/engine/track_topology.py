"""Immutable single-source-of-truth TrackTopology model & role/routing queries (`<= 550 LOC`)."""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import torch

_LOG = logging.getLogger(__name__)
SR_DEFAULT, SCHEMA_VERSION = 44100, "track_topology_v1"
HARD_PAN_LOCK_DB, SPARSE_MIN_DUTY_CYCLE, QUIET_MAX_REL_RMS_DB = 10.0, 0.15, 24.0
FEATURED_LEAD_ROLES: frozenset[str] = frozenset({"lead_vocal", "lead_guitar", "synth_lead", "lead"})
_ROOM_TOKS = ("room", "reverb", "ambience", "amb_")
_CYMBAL_ROLES = frozenset({"cymbals", "overheads"})
_BLEED_CANDIDATE_ROLES = frozenset({"kick", "snare", "tom", "toms", "drums"})
_CENTER_ANCHOR_ROLES = frozenset(
    {
        "kick",
        "snare",
        "bass",
        "sub",
        "bass_di",
        "bass_amp",
        "bass_distorted",
        "bass_sub",
        "808",
        "sfx",
    }
)
_RHYTHM_GTR_ROLES = frozenset({"rhythm_gtr", "rhythm_guitar", "rhythm_guitars", "gtr_rhythm"})
_LEAD_SOLO_GTR_ROLES = frozenset(
    {
        "lead_guitar",
        "lead_guitars",
        "guitar_lead",
        "guitars_lead",
        "solo",
        "gtr_lead",
        "lead_gtr",
        "guitar_solo",
        "gtr_solo",
        "solo_guitar",
        "solo_gtr",
        "lead_gtr_solo",
    }
)
_GTR_FAMILY_RAW_ROLES = frozenset(
    {"guitar", "guitars", "gtr", "dist_guitars", *_LEAD_SOLO_GTR_ROLES}
)
_NON_GTR_RAW_ROLES = frozenset(
    {
        "vocal",
        "vocals",
        "lead_vocals",
        "lead_vocal",
        "backing_vocals",
        "bg_vocals",
        "synth",
        "synths",
        "synths_leads",
        "synths_pads",
        "pad",
        "keys",
        "piano",
        "bass",
        "bass_di",
        "bass_amp",
        "bass_sub",
        "bass_solo",
        "808",
        "sub",
        "drums",
        "drum",
        "kick",
        "snare",
        "toms",
        "tom",
        "cymbals",
        "overheads",
        "room",
        "drum_room",
        "reverb",
        "reverb_drums",
        "perc",
        "percussion",
        "sfx",
        "rhythm_gtr",
        "rhythm_guitar",
        "rhythm_guitars",
        "gtr_rhythm",
        "clean_guitars",
        "clean_gtr",
        "acoustic_guitars",
    }
)
_LFO_EXCLUDED_ROLES = frozenset(
    {
        "kick",
        "snare",
        "drums",
        "cymbals",
        "overheads",
        "toms",
        "tom",
        "perc",
        "bass",
        "bass_di",
        "bass_amp",
        "bass_distorted",
        "bass_sub",
        "sub",
        "808",
        "guitar",
        "rhythm_gtr",
        "lead",
        "lead_guitar",
        "synth_lead",
        "vocal",
        "vocals",
        "lead_vocal",
        "bg_vocals",
        "room",
        "reverb",
    }
)
_ROLE_FAMILIES: dict[str, frozenset[str]] = {
    "drums": frozenset(
        {"kick", "snare", "drums", "cymbals", "overheads", "room", "toms", "tom", "perc", "reverb"}
    ),
    "bass": frozenset({"bass", "sub", "808", "bass_di", "bass_amp", "bass_distorted", "bass_sub"}),
    "vocal": frozenset({"vocal", "vocals", "lead_vocal", "bg_vocals"}),
    "guitar": frozenset({"guitar", "rhythm_gtr", "lead", "lead_guitar"}),
    "synth": frozenset({"synth", "synth_lead", "pad", "keys"}),
}
_ROLE_FREQS: dict[str, tuple[float, float, float, float, float]] = {
    "kick": (30.0, 230.0, 580.0, 3500.0, 7500.0),
    "snare": (75.0, 215.0, 700.0, 3300.0, 8200.0),
    "drums": (55.0, 270.0, 850.0, 3400.0, 8500.0),
    "cymbals": (160.0, 380.0, 1200.0, 4200.0, 9500.0),
    "overheads": (110.0, 320.0, 1100.0, 3800.0, 9500.0),
    "room": (85.0, 310.0, 950.0, 3600.0, 8200.0),
    "bass": (34.0, 220.0, 720.0, 2200.0, 6500.0),
    "rhythm_gtr": (82.0, 220.0, 820.0, 3000.0, 7800.0),
    "guitar": (85.0, 250.0, 850.0, 3100.0, 8000.0),
    "lead": (95.0, 280.0, 900.0, 2900.0, 8200.0),
    "lead_guitar": (95.0, 280.0, 900.0, 2900.0, 8200.0),
    "vocal": (90.0, 280.0, 1000.0, 3200.0, 9500.0),
    "lead_vocal": (90.0, 280.0, 1000.0, 3200.0, 9500.0),
    "synth": (75.0, 290.0, 900.0, 2700.0, 8800.0),
    "synth_lead": (85.0, 290.0, 950.0, 2800.0, 8800.0),
    "pad": (65.0, 280.0, 850.0, 2600.0, 8800.0),
    "other": (70.0, 280.0, 850.0, 3000.0, 8500.0),
}
_NORM_ROLE_MAP: dict[str, str] = {
    "gtr": "guitar",
    "guitars": "guitar",
    "dist_guitars": "guitar",
    "clean_guitars": "guitar",
    "clean_gtr": "guitar",
    "acoustic_guitars": "guitar",
    "lead_guitars": "guitar",
    "lead_guitar": "guitar",
    "guitar_lead": "guitar",
    "gtr_lead": "guitar",
    "lead_gtr": "guitar",
    "guitar_solo": "guitar",
    "gtr_solo": "guitar",
    "solo": "guitar",
    "rhythm": "rhythm_gtr",
    "rhythm_guitars": "rhythm_gtr",
    "rhythm_guitar": "rhythm_gtr",
    "gtr_rhythm": "rhythm_gtr",
    "drum": "drums",
    "drum_bus": "drums",
    "drums_bus": "drums",
    "drum_room": "room",
    "reverb_drums": "reverb",
    "drum_reverb": "reverb",
    "percussion": "perc",
    "tom": "toms",
    "kick_in": "kick",
    "kick_out": "kick",
    "snare_top": "snare",
    "snare_bot": "snare",
    "cymbal": "cymbals",
    "hihat": "cymbals",
    "oh_cymbals": "cymbals",
    "overhead": "overheads",
    "oh": "overheads",
    "808": "bass",
    "sub_bass": "bass",
    "sub": "bass",
    "bass_di": "bass",
    "bass_amp": "bass",
    "bass_distorted": "bass",
    "bass_sub": "bass",
    "vocals": "vocal",
    "lead_vocals": "lead_vocal",
    "lead_vox": "lead_vocal",
    "main_vocal": "lead_vocal",
    "main_vox": "lead_vocal",
    "synths": "synth",
    "synths_leads": "synth_lead",
    "synth_leads": "synth_lead",
    "lead_synth": "synth_lead",
    "synths_pads": "synth",
    "keys": "synth",
    "piano": "synth",
}
_FROZEN_RE = re.compile(r"^\[FROZEN\]\s*", re.I)
_CENTER_ANCHOR_NAME_RE = re.compile(r"\b(kick|snare|bass|sub|808)\b", re.I)
_HARD_PANNED_NAME_RE = re.compile(
    r"(?:rhythm[_\s-]*[lr]\b|gtr[_\s-]*[lr]\b|\b[lr][_\s-]*rhythm\b|\b(?:hard|pan)[_\s-]*[lr]\b|(?:_|\s|-)[lr]$)",
    re.I,
)
_LR_SIB_NAME_RE = re.compile(r"^(.*?)(?:[\s_-]+(?:hard|pan))?[\s_-]+(l|r|left|right)$", re.I)
_RHYTHM_DOUBLES_ONLY_RE = re.compile(r"\b(double|doubles|dbl)\b", re.I)
_CLEAN_AMBIENT_NAME_RE = re.compile(r"\b(clean|acoustic|ambient|amb|atmo|pad|pads)\b", re.I)
_LEAD_SOLO_NAME_RE = re.compile(r"\b(solo|lead|pre[-\s]?climax|preclimax)\b", re.I)
_LEAD_SOLO_EXCLUDE_RE = re.compile(
    r"\b(rhythm|rhy|double|doubles|dbl|ambient|amb|atmo|pad|pads|clean|acoustic)\b", re.I
)
_NON_GTR_NAME_RE = re.compile(
    r"\b(vocal|vocals|vox|voice|synth|synths|keys|piano|bass|drum|drums|kick|snare|tom|toms|cymbal|cymbals|overhead|overheads|perc|percussion|sfx|tabla|room|reverb)\b",
    re.I,
)
_GTR_NAME_RE = re.compile(r"\b(guitar|guitars|gtr|flangey)\b", re.I)
_RHYTHM_GTR_NAME_RE = re.compile(r"\b(rhythm|gtr[\s-]*rhythm|rhythm[\s-]*gtr|chug)\b", re.I)
_VOLENV2_ROLE_SPECS = (
    (
        "guitars",
        ("rhythm_guitars", "rhythm_gtr", "guitars", "guitar"),
        ("guitar", "gtr"),
        True,
        True,
        ("clean", "acoustic", "solo", "lead"),
        (),
    ),
    ("drums", ("drums", "drum_bus"), ("drum bus", "drum inner"), True, False, (), ()),
    (
        "lead",
        (
            "lead_guitars",
            "lead_guitar",
            "lead_gtr",
            "lead_vocals",
            "lead_vocal",
            "lead",
            "synths_leads",
            "synth_lead",
        ),
        ("lead", "solo"),
        True,
        True,
        (),
        ("lead_guitars", "lead_guitar", "lead_gtr", "lead_vocals", "lead_vocal", "lead"),
    ),
    (
        "bass",
        ("bass", "bass_bus", "bass_amp", "bass_di"),
        ("bass",),
        True,
        True,
        ("bass drum",),
        (),
    ),
    ("kick", ("kick",), ("kick", "kik", "bass drum"), False, True, (), ()),
    ("snare", ("snare",), ("snare", "snr"), False, True, (), ()),
    (
        "clean_gtr",
        ("clean_guitars", "clean_gtr", "acoustic_guitars", "acoustic_gtr"),
        (
            "clean gtr",
            "clean guitar",
            "clean_gtr",
            "clean_guitar",
            "acoustic gtr",
            "acoustic guitar",
        ),
        False,
        True,
        ("rhythm", "dist"),
        (),
    ),
    (
        "synths",
        ("synths", "synth", "synths_pads", "synths_leads", "synth_lead", "keys", "pad"),
        ("synth", "pad", "keys", "piano"),
        True,
        True,
        (),
        (),
    ),
)


@dataclass(frozen=True)
class StemSpec:
    track_idx: int
    name: str
    role: str = "other"
    parent_idx: int | None = None
    is_bus: bool = False
    fader_lim_db: float = 5.0
    pan_ok: bool = True
    delay_ok: bool = False
    pol_ok: bool = False
    room_ok: bool = True
    init_freqs: tuple[float, ...] = (70.0, 280.0, 850.0, 3000.0, 8500.0)
    fader_lo_db: float | None = None


@dataclass(frozen=True)
class UnmaskEdge:
    src_idx: int
    dst_idx: int
    kind: str
    lo_hz: float = 20.0
    hi_hz: float = 160.0
    mode: str = "full"
    att_ms: float = 5.0
    rel_ms: float = 55.0
    transient_trig_pct: float = 0.0
    sc_gate_db: float = -52.0


@dataclass(frozen=True)
class TrackInfo:
    tid: int
    raw_tid: int
    name: str
    role: str
    raw_role: str
    coarse_role: str
    family: str
    parent_tid: int | None
    is_bus: bool
    muted: bool = False
    has_artist_volenv: bool = False
    has_protected_fx: bool = False
    has_stem_wav: bool = False
    vol_db: float = 0.0
    rms_db: float | None = None
    rel_rms_db: float | None = None
    peak_rms_db: float | None = None
    active_frac: float | None = None
    lr_diff_db: float | None = None
    crest_db: float | None = None
    lfo_pump_ratio: float | None = None
    is_sparse_quiet: bool = False
    is_featured_lead: bool = False
    is_hard_panned: bool = False
    is_center_anchor: bool = False
    pol_allowed: bool = False
    in_mix_graph: bool = True


def _clean_name(name):
    return _FROZEN_RE.sub("", str(name or "").strip()).strip()


def _role_family(role):
    return next(
        (f for f, rs in _ROLE_FAMILIES.items() if str(role or "").strip().lower() in rs), "other"
    )


def _coarse_role_for(role):
    return {"guitar": "guitars", "vocal": "vocals"}.get(
        (f := _role_family(role)), f if f in ("drums", "bass") else "other"
    )


def default_max_eq_for_nodes(n_nodes):
    return max(1, int(n_nodes) // 2)


def default_max_unmask_edges_for_nodes(n_nodes):
    return max(4, min(8, max(0, int(n_nodes)) // 5))


def is_featured_lead_solo_guitar(
    name: str, role: str = "", *, parent_role: str | None = None
) -> bool:
    raw_r, cn = str(role or "").strip().lower(), _clean_name(name).replace("_", " ")
    if (
        _LEAD_SOLO_EXCLUDE_RE.search(cn)
        or raw_r in _NON_GTR_RAW_ROLES
        or _NON_GTR_NAME_RE.search(cn)
    ):
        return False
    if raw_r in _LEAD_SOLO_GTR_ROLES:
        return True
    pr = str(parent_role or "").strip().lower()
    return bool(
        (raw_r in _GTR_FAMILY_RAW_ROLES or pr in _GTR_FAMILY_RAW_ROLES or _GTR_NAME_RE.search(cn))
        and _LEAD_SOLO_NAME_RE.search(cn)
    )


def _is_rhythm_guitar_like(name: str, role: str) -> bool:
    rl = str(role or "").strip().lower()
    if rl in _RHYTHM_GTR_ROLES:
        return True
    if is_featured_lead_solo_guitar(name, role):
        return False
    return bool(
        rl in ("guitar", "guitars", "gtr", "other")
        and _RHYTHM_GTR_NAME_RE.search(_clean_name(name).replace("_", " "))
        and not _NON_GTR_NAME_RE.search(_clean_name(name).replace("_", " "))
    )


def is_center_anchor_stem(name: str, raw_role: str = "", norm_role: str = "") -> bool:
    if (
        str(raw_role or "").strip().lower() in _CENTER_ANCHOR_ROLES
        or str(norm_role or "").strip().lower() in _CENTER_ANCHOR_ROLES
    ):
        return True
    return bool(
        _CENTER_ANCHOR_NAME_RE.search(_clean_name(name).replace("_", " ").replace("-", " "))
    )


def is_hard_panned_name(name):
    return bool(_HARD_PANNED_NAME_RE.search(_clean_name(name)))


def is_pan_locked_stem(name, raw_role="", norm_role=""):
    return is_center_anchor_stem(name, raw_role, norm_role) or is_hard_panned_name(name)


def is_mono_or_hard_panned_leaf(spec, hard_panned_tids=()):
    return (not spec.is_bus) and (
        spec.track_idx in hard_panned_tids or is_hard_panned_name(spec.name)
    )


def _norm_role(raw: str, name: str, *, parent_role: str | None = None) -> str:
    if is_featured_lead_solo_guitar(name, raw, parent_role=parent_role):
        return "lead_guitar"
    s, nm = (
        (raw.strip().lower() if raw else ""),
        name.strip().lower().replace("-", " ").replace("_", " "),
    )
    if not s or s == "other":
        if any(t in nm for t in ("lead vocal", "lead vox", "main vocal", "main vox")):
            s = "lead_vocal"
        elif any(t in nm for t in ("synth lead", "synths lead", "lead synth")):
            s = "synth_lead"
        else:
            s = next(
                (
                    k
                    for k in (
                        "kick",
                        "snare",
                        "cymbal",
                        "overhead",
                        "room",
                        "reverb",
                        "808",
                        "bass",
                        "rhythm_gtr",
                        "gtr_rhythm",
                        "rhythm_guitar",
                        "rhythm",
                        "guitar",
                        "gtr",
                        "vocal",
                        "lead",
                        "synth",
                        "pad",
                        "keys",
                        "piano",
                        "sfx",
                        "drum",
                    )
                    if k in name.lower()
                ),
                "other",
            )
    norm = _NORM_ROLE_MAP.get(s, s or "other")
    if "bus" not in nm:
        if (
            norm == "vocal"
            and any(t in nm for t in ("lead", "main"))
            and not any(t in nm for t in ("backing", "bgv", "bg "))
        ):
            return "lead_vocal"
        if norm == "synth" and any(t in nm for t in ("lead", "solo")) and "pad" not in nm:
            return "synth_lead"
    return norm


def stem_specs_from_names(
    names: Sequence[str],
    *,
    roles: Mapping[str, str] | Sequence[str] | None = None,
    track_idxs: Sequence[int] | None = None,
    parent_map: Mapping[int, int | None] | None = None,
    pol_allowed: Sequence[bool] | None = None,
) -> list[StemSpec]:
    pmap = {int(k): (None if v is None else int(v)) for k, v in (parent_map or {}).items()}
    parents = {v for v in pmap.values() if v is not None}
    tids = [int(track_idxs[i]) if track_idxs is not None else (i + 1) for i in range(len(names))]
    raw_roles = [
        str(roles.get(nm, "other"))
        if isinstance(roles, Mapping)
        else (str(roles[i]) if roles is not None else "")
        for i, nm in enumerate(names)
    ]
    raw_by_tid, name_by_tid = (
        {tids[i]: raw_roles[i] for i in range(len(names))},
        {tids[i]: str(names[i]) for i in range(len(names))},
    )
    out: list[StemSpec] = []
    for i, nm in enumerate(names):
        tid, raw_r, pid = tids[i], raw_roles[i], pmap.get(tids[i])
        p_raw = raw_by_tid.get(pid) if pid is not None else None
        if (
            (not p_raw or p_raw.lower() == "other")
            and pid in name_by_tid
            and _GTR_NAME_RE.search(name_by_tid[pid].replace("_", " "))
        ):
            p_raw = "guitars"
        rl = _norm_role(raw_r, str(nm), parent_role=p_raw)
        is_bus = (tid in parents) or ("bus" in str(nm).lower()) or (raw_r.lower() == "bus")
        pol_ok = (
            bool(pol_allowed[i])
            if pol_allowed is not None
            else (not is_bus and rl in ("bass", "drums", "snare", "overheads"))
        )
        flim = 3.5 if is_bus else 5.0
        flo = (
            0.0
            if (
                rl in FEATURED_LEAD_ROLES
                or is_featured_lead_solo_guitar(str(nm), raw_r, parent_role=p_raw)
            )
            else (
                -flim
                if rl in ("kick", "snare", "drums", "cymbals", "overheads", "room", "bass", "sfx")
                else (-2.5 if rl in ("synth", "pad") else -3.5)
            )
        )
        out.append(
            StemSpec(
                tid,
                str(nm),
                rl,
                pid,
                is_bus,
                flim,
                (not is_bus) and not is_pan_locked_stem(str(nm), raw_r, rl),
                not is_bus and rl in ("kick", "snare", "bass", "drums", "overheads"),
                pol_ok,
                not is_bus
                and rl not in ("kick", "bass", "sfx", "cymbals", "overheads", "room", "reverb"),
                _ROLE_FREQS.get(rl, _ROLE_FREQS["other"]),
                flo,
            )
        )
    return out


def _coerce_spec(s: StemSpec | Mapping[str, Any], idx: int) -> StemSpec:
    if isinstance(s, StemSpec):
        return s
    raw_r, nm = str(s.get("role", s.get("role_hint", "other"))), str(s.get("name", f"stem_{idx}"))
    rl = _norm_role(raw_r, nm)
    freqs = tuple(float(x) for x in s.get("init_freqs", _ROLE_FREQS.get(rl, _ROLE_FREQS["other"])))
    raw_lo, is_bus = s.get("fader_lo_db"), bool(s.get("is_bus", False))
    flo = (
        (max(0.0, float(raw_lo)) if raw_lo is not None else 0.0)
        if (rl in FEATURED_LEAD_ROLES or is_featured_lead_solo_guitar(nm, raw_r))
        else (None if raw_lo is None else float(raw_lo))
    )
    pan_ok = bool(
        s.get("pan_ok", (not is_bus) and not is_pan_locked_stem(nm, raw_r, rl))
    ) and not is_pan_locked_stem(nm, raw_r, rl)
    return StemSpec(
        int(s.get("track_idx", s.get("orig", idx + 1))),
        nm,
        rl,
        s.get("parent_idx"),
        is_bus,
        float(s.get("fader_lim_db", 5.0)),
        pan_ok,
        bool(s.get("delay_ok", False)),
        bool(s.get("pol_ok", False)),
        bool(s.get("room_ok", True)),
        freqs,
        flo,
    )


def _detect_native_room_families(
    specs: Sequence[StemSpec], idx_by_tid: Mapping[int, int], has_native_room: bool | None
) -> frozenset[str]:
    if has_native_room is False:
        return frozenset()
    fams: set[str] = set()
    for s in specs:
        nm = s.name.lower()
        if not (any(t in nm for t in _ROOM_TOKS) or s.role in ("room", "reverb")):
            continue
        if any(t in nm for t in ("voc", "vox", "sing")):
            fams.add("vocal")
        elif any(t in nm for t in ("gtr", "guit", "amp", "cab")):
            fams.add("guitar")
        elif any(t in nm for t in ("syn", "pad", "key", "piano")):
            fams.add("synth")
        elif (
            any(t in nm for t in ("drum", "kit", "snare", "tom", "perc", "oh", "cym"))
            or s.role == "room"
            or "room" in nm
        ):
            fams.add("drums")
        elif s.parent_idx is not None and s.parent_idx in idx_by_tid:
            fams.add(_role_family(specs[idx_by_tid[s.parent_idx]].role))
        else:
            fams.add("all")
    if has_native_room is True and not fams:
        fams.add("drums")
    return frozenset(fams)


def _dedup_nested_tids(
    tids: Sequence[int], specs: Sequence[StemSpec], idx_by_tid: Mapping[int, int]
) -> tuple[int, ...]:
    tid_set, kept = {int(t) for t in tids if int(t) in idx_by_tid}, []
    for ti in (int(t) for t in tids):
        if ti not in tid_set or ti in kept:
            continue
        cur, nested, seen = specs[idx_by_tid[ti]].parent_idx, False, {ti}
        while cur is not None and cur in idx_by_tid and cur not in seen:
            seen.add(cur)
            if cur in tid_set:
                nested = True
                break
            cur = specs[idx_by_tid[cur]].parent_idx
        if not nested:
            kept.append(ti)
    return tuple(kept)


def _build_topo_maps(
    tracks: tuple[TrackInfo, ...],
) -> tuple[
    Mapping[int, TrackInfo], Mapping[int, int], Mapping[int, tuple[int, ...]], tuple[int, ...]
]:
    by_tid, idx_by_tid = {t.tid: t for t in tracks}, {t.tid: i for i, t in enumerate(tracks)}
    kids: dict[int, list[int]] = {t.tid: [] for t in tracks}
    roots: list[int] = []
    for t in tracks:
        if t.parent_tid is not None and t.parent_tid in by_tid and t.parent_tid != t.tid:
            kids[t.parent_tid].append(t.tid)
        else:
            roots.append(t.tid)
    return (
        MappingProxyType(by_tid),
        MappingProxyType(idx_by_tid),
        MappingProxyType({k: tuple(v) for k, v in kids.items()}),
        tuple(roots),
    )


@torch.no_grad()
def _measure_audio_stats(
    stems: torch.Tensor | np.ndarray,
    tracks: Sequence[TrackInfo],
    *,
    sr: int = SR_DEFAULT,
    min_duty_cycle: float = SPARSE_MIN_DUTY_CYCLE,
    max_rel_rms_db: float = QUIET_MAX_REL_RMS_DB,
    hard_pan_db: float = HARD_PAN_LOCK_DB,
) -> dict[int, dict[str, Any]]:
    x = (
        stems.detach().float()
        if isinstance(stems, torch.Tensor)
        else torch.as_tensor(np.asarray(stems), dtype=torch.float32)
    )
    x = x.unsqueeze(1) if x.ndim == 3 else x
    K = len(tracks)
    if x.ndim != 4 or x.shape[0] != K or K == 0:
        return {}
    _k, S, C, N = x.shape
    frame_n = max(1, min(N, int(round(0.050 * max(1, int(sr))))))
    nf = max(1, N // frame_n)
    use_n = nf * frame_n
    by_tid = {t.tid: i for i, t in enumerate(tracks)}
    children: dict[int, list[int]] = {i: [] for i in range(K)}
    for i, t in enumerate(tracks):
        if t.parent_tid is not None and t.parent_tid in by_tid and by_tid[t.parent_tid] != i:
            children[by_tid[t.parent_tid]].append(i)
    leaf_idxs = (
        [i for i in range(K) if not children[i] and not tracks[i].is_bus]
        or [i for i in range(K) if not children[i]]
        or list(range(K))
    )
    node_e = (
        x[:, :, :, :use_n].reshape(K, S, C, nf, frame_n).pow(2).mean(dim=(2, 4)).reshape(K, S * nf)
    )
    mix_f_e = (
        x[leaf_idxs, :, :, :use_n]
        .sum(dim=0)
        .reshape(S, C, nf, frame_n)
        .pow(2)
        .mean(dim=(1, 3))
        .reshape(S * nf)
    )
    floor_e = 10.0 ** (-55.0 / 10.0)
    mix_act = mix_f_e > floor_e
    has_mix = bool(mix_act.any().item())
    mix_rms = float(mix_f_e[mix_act].mean().sqrt().item()) if has_mix else 0.0
    mix_rms_db = 20.0 * math.log10(max(mix_rms, 1e-12)) if mix_rms > 1e-6 else -120.0
    stem_floor_e = (
        max(floor_e, (mix_rms * (10.0 ** (-32.0 / 20.0))) ** 2) if mix_rms > 1e-6 else floor_e
    )
    agg_e: dict[int, torch.Tensor] = {i: node_e[i] for i in range(K) if not children[i]}
    pending = [i for i in range(K) if i not in agg_e]
    for _ in range(K + 1):
        if not pending:
            break
        nxt = []
        for b in pending:
            if all(c in agg_e for c in children[b]):
                agg_e[b] = node_e[b] + sum(agg_e[c] for c in children[b])
            else:
                nxt.append(b)
        if len(nxt) == len(pending):
            for b in nxt:
                agg_e[b] = node_e[b]
            break
        pending = nxt
    out: dict[int, dict[str, Any]] = {}
    for i, t in enumerate(tracks):
        sf_e = agg_e[i][mix_act] if has_mix else agg_e[i]
        s_rms = math.sqrt(max(float(sf_e.mean().item()), 0.0))
        rms_db = 20.0 * math.log10(max(s_rms, 1e-12))
        rel_db = rms_db - mix_rms_db if (has_mix and mix_rms > 1e-6) else 0.0
        pk_e = float(sf_e.max().item()) if sf_e.numel() else 0.0
        peak_rms_db = 10.0 * math.log10(max(pk_e, 1e-12))
        duty = (
            float((sf_e > max(stem_floor_e, pk_e * (10.0 ** (-24.0 / 10.0)))).float().mean().item())
            if (has_mix and pk_e > floor_e)
            else 0.0
        )
        crest_db = (20.0 * math.log10(max(float(x[i].abs().max().item()), 1e-12))) - rms_db
        lr_diff: float | None = None
        if C >= 2 and not t.is_bus:
            act_s = x[i].pow(2).mean(dim=(1, 2)) > 1e-7
            if bool(act_s.any().item()):
                lr_diff = round(
                    10.0
                    * math.log10(
                        (float(x[i, act_s, 0].pow(2).mean().item()) + 1e-12)
                        / (float(x[i, act_s, 1].pow(2).mean().item()) + 1e-12)
                    ),
                    2,
                )
        is_feat = t.is_featured_lead or peak_rms_db > -20.0
        out[t.tid] = {
            "rms_db": round(rms_db, 2),
            "rel_rms_db": round(rel_db, 2),
            "peak_rms_db": round(peak_rms_db, 2),
            "active_frac": round(duty, 4),
            "lr_diff_db": lr_diff,
            "crest_db": round(crest_db, 2),
            "is_sparse_quiet": bool(
                (not t.is_bus)
                and (duty < float(min_duty_cycle) or rel_db < -abs(float(max_rel_rms_db)))
                and not is_feat
            ),
            "is_hard_panned": bool(
                (not t.is_bus)
                and (
                    t.is_hard_panned
                    or is_hard_panned_name(t.name)
                    or (lr_diff is not None and abs(lr_diff) > float(hard_pan_db))
                )
            ),
        }
    return out


@torch.no_grad()
def compute_stem_activity_stats(
    stems: torch.Tensor,
    specs: Sequence[StemSpec],
    *,
    sr: int = SR_DEFAULT,
    min_duty_cycle: float = SPARSE_MIN_DUTY_CYCLE,
    max_rel_rms_db: float = QUIET_MAX_REL_RMS_DB,
) -> dict[int, dict[str, Any]]:
    if stems.ndim != 4 or stems.shape[0] != len(specs) or len(specs) < 2:
        return {}
    topo = TrackTopology.from_stem_specs(specs, stems=stems, sr=sr)
    return {
        sp.track_idx: {
            "name": sp.name,
            "duty_cycle": t.active_frac,
            "rel_rms_db": t.rel_rms_db,
            "peak_rms_db": t.peak_rms_db,
            "is_sparse": (is_sp := (t.active_frac or 0.0) < float(min_duty_cycle)),
            "is_quiet": (
                is_q := (t.rel_rms_db if t.rel_rms_db is not None else -120.0)
                < -abs(float(max_rel_rms_db))
            ),
            "is_featured_loud": (
                is_fl := bool(
                    (t.peak_rms_db is not None and t.peak_rms_db > -20.0) or t.is_featured_lead
                )
            ),
            "sparse_or_quiet": bool((is_sp or is_q) and not is_fl),
        }
        for sp in specs
        if not sp.is_bus
        for t in (topo.by_tid[sp.track_idx],)
    }


def _make_track_info(
    tid: int,
    raw_tid: int,
    name: str,
    raw_role: str,
    norm_role: str,
    parent_tid: int | None,
    is_bus: bool,
    *,
    muted: bool = False,
    has_artist_volenv: bool = False,
    has_protected_fx: bool = False,
    has_stem_wav: bool = False,
    vol_db: float = 0.0,
    pol_allowed: bool = False,
    in_mix_graph: bool = True,
    parent_role: str | None = None,
    lr_diff_db: float | None = None,
) -> TrackInfo:
    is_feat = (norm_role in FEATURED_LEAD_ROLES) or is_featured_lead_solo_guitar(
        name, raw_role, parent_role=parent_role
    )
    is_hp = (not is_bus) and (
        is_hard_panned_name(name)
        or (lr_diff_db is not None and abs(float(lr_diff_db)) > HARD_PAN_LOCK_DB)
    )
    return TrackInfo(
        int(tid),
        int(raw_tid),
        str(name).strip(),
        norm_role,
        str(raw_role),
        _coarse_role_for(norm_role),
        _role_family(norm_role),
        None if parent_tid is None else int(parent_tid),
        bool(is_bus),
        bool(muted),
        bool(has_artist_volenv),
        bool(has_protected_fx),
        bool(has_stem_wav),
        float(vol_db),
        lr_diff_db=None if lr_diff_db is None else float(lr_diff_db),
        is_featured_lead=bool(is_feat),
        is_hard_panned=bool(is_hp),
        is_center_anchor=is_center_anchor_stem(name, raw_role, norm_role),
        pol_allowed=bool(pol_allowed),
        in_mix_graph=bool(in_mix_graph),
    )


@dataclass(frozen=True)
class TrackTopology:
    tracks: tuple[TrackInfo, ...]
    by_tid: Mapping[int, TrackInfo]
    idx_by_tid: Mapping[int, int]
    children_by_tid: Mapping[int, tuple[int, ...]]
    roots: tuple[int, ...]
    native_room_families: frozenset[str]
    audio_scanned: bool = False
    schema_version: str = SCHEMA_VERSION

    @property
    def graph_tracks(self) -> tuple[TrackInfo, ...]:
        return tuple(t for t in self.tracks if t.in_mix_graph)

    @classmethod
    def _assemble(
        cls,
        tracks: Sequence[TrackInfo],
        *,
        has_native_room: bool | None = None,
        audio_scanned: bool = False,
    ) -> TrackTopology:
        tup = tuple(tracks)
        by_tid, idx_by_tid, children, roots = _build_topo_maps(tup)
        return cls(
            tup,
            by_tid,
            idx_by_tid,
            children,
            roots,
            _detect_native_room_families(
                [StemSpec(t.tid, t.name, t.role, t.parent_tid, t.is_bus) for t in tup],
                idx_by_tid,
                has_native_room,
            ),
            bool(audio_scanned),
        )

    @classmethod
    def from_stem_specs(
        cls,
        specs: Sequence[StemSpec | Mapping[str, Any]],
        *,
        stems: torch.Tensor | np.ndarray | None = None,
        sr: int = SR_DEFAULT,
        has_native_room: bool | None = None,
        protected_vol_tids: Sequence[int] = (),
        hard_panned_tids: Sequence[int] | set[int] | frozenset[int] = (),
    ) -> TrackTopology:
        coerced = [_coerce_spec(s, i) for i, s in enumerate(specs)]
        prot_vol, hp_set, child_p = (
            {int(t) for t in protected_vol_tids},
            {int(t) for t in hard_panned_tids},
            {s.parent_idx for s in coerced if s.parent_idx is not None},
        )
        tracks = [
            replace(
                _make_track_info(
                    s.track_idx,
                    s.track_idx,
                    s.name,
                    s.role,
                    s.role,
                    s.parent_idx,
                    (ib := s.is_bus or (s.track_idx in child_p)),
                    has_artist_volenv=s.track_idx in prot_vol,
                    pol_allowed=s.pol_ok,
                ),
                is_hard_panned=(not ib) and (s.track_idx in hp_set or is_hard_panned_name(s.name)),
            )
            for s in coerced
        ]
        topo = cls._assemble(tracks, has_native_room=has_native_room)
        return topo.with_audio_stats(stems, sr=sr) if stems is not None else topo

    @classmethod
    def from_stage1(
        cls,
        base_graph: Any,
        session: Any,
        items: Sequence[Mapping[str, Any]],
        stems_4d: torch.Tensor | np.ndarray | None = None,
        *,
        sr: int = SR_DEFAULT,
        parent_map: Mapping[int, int | None] | None = None,
        pol_allowed: Sequence[bool] | None = None,
        has_native_room: bool | None = None,
        protected_fx: Sequence[Mapping[str, Any]] = (),
    ) -> TrackTopology:
        bg_tracks = getattr(base_graph, "tracks", None) or {}
        o2t = getattr(base_graph, "orig_to_tid", None) or {}
        t2o = {int(v): int(k) for k, v in o2t.items()}
        rmap = {
            int(k): str(v)
            for k, v in (getattr(session, "role_map", None) or {}).items()
            if str(k).lstrip("-").isdigit()
        }
        prot_fx = {
            int(p.get("track", -1))
            for p in list(getattr(session, "protected_fx", None) or ()) + list(protected_fx)
            if isinstance(p, Mapping)
        }
        pmap = {int(k): (None if v is None else int(v)) for k, v in (parent_map or {}).items()}
        active_ch = {
            int(t2o.get(int(tr["parent"]), int(tr["parent"])))
            for tr in bg_tracks.values()
            if not tr.get("muted") and int(tr.get("parent") or 0) > 0
        } | {int(p) for p in pmap.values() if p is not None}

        def _mk(
            orig: int,
            raw_tid: int,
            tr: Mapping[str, Any],
            it: Mapping[str, Any] | None,
            idx: int | None,
        ) -> TrackInfo:
            nm = str((it.get("name") if it else None) or tr.get("name") or f"T{orig}")
            par_raw = tr.get("parent")
            par = (
                pmap[orig]
                if orig in pmap
                else (
                    int(t2o.get(int(par_raw), int(par_raw))) if par_raw not in (None, 0) else None
                )
            )
            raw_r, p_raw = (
                str(
                    (it.get("role") if it else None)
                    or rmap.get(orig)
                    or rmap.get(raw_tid)
                    or "other"
                ),
                (rmap.get(par) if par is not None else None),
            )
            rl, is_bus = (
                _norm_role(raw_r, nm, parent_role=p_raw),
                bool((it.get("is_bus") if it else False) or tr.get("isbus") or (orig in active_ch)),
            )
            stem_p = (it.get("stem") if it else None) or tr.get("stem")
            vol_db = (
                float(it["vol_db"])
                if (it and it.get("vol_db") is not None)
                else round(20.0 * math.log10(max(float(tr.get("vol", 1.0)), 1e-6)), 4)
            )
            pol_ok = (
                bool(pol_allowed[idx])
                if (pol_allowed is not None and idx is not None and idx < len(pol_allowed))
                else (not is_bus and rl in ("bass", "drums", "snare", "overheads"))
            )
            return _make_track_info(
                orig,
                raw_tid,
                nm,
                raw_r,
                rl,
                par,
                is_bus,
                muted=bool(tr.get("muted", False)),
                has_artist_volenv=(tr.get("volenv") is not None),
                has_protected_fx=(orig in prot_fx),
                has_stem_wav=bool(stem_p and Path(str(stem_p)).exists()),
                vol_db=vol_db,
                pol_allowed=pol_ok,
                in_mix_graph=(it is not None),
                parent_role=p_raw,
            )

        ordered, seen = [], set()
        for i, it in enumerate(items):
            orig = int(it.get("orig", it.get("track_idx", i + 1)))
            raw_tid = int(it.get("tid", o2t.get(orig, orig)))
            ordered.append(_mk(orig, raw_tid, bg_tracks.get(raw_tid, {}), it, i))
            seen.add(orig)
        for raw_tid, tr in sorted(bg_tracks.items()):
            orig = int(t2o.get(int(raw_tid), int(raw_tid)))
            if orig not in seen:
                ordered.append(_mk(orig, int(raw_tid), tr, None, None))
                seen.add(orig)
        topo = cls._assemble(ordered, has_native_room=has_native_room)
        return topo.with_audio_stats(stems_4d, sr=sr) if stems_4d is not None else topo

    @classmethod
    def from_report_and_rpp(cls, report: Mapping[str, Any]) -> TrackTopology:
        diag = report.get("diagnostics") if isinstance(report.get("diagnostics"), Mapping) else {}
        if isinstance(diag.get("track_topology"), Mapping):
            return cls.from_dict(diag["track_topology"])
        opt = diag.get("optimizer") if isinstance(diag.get("optimizer"), Mapping) else {}
        role_map = (
            {str(k): str(v) for k, v in (opt.get("role_map") or {}).items()}
            if isinstance(opt.get("role_map"), Mapping)
            else {}
        )
        hp_cfg, sparse_cfg = (
            {int(t) for t in (opt.get("hard_panned_tracks") or ()) if t is not None},
            {int(t) for t in (opt.get("sparse_quiet_tracks") or ()) if t is not None},
        )
        entries, order = {}, []
        for it in diag.get("stage1_items") if isinstance(diag.get("stage1_items"), list) else ():
            if not isinstance(it, Mapping) or it.get("orig", it.get("tid")) is None:
                continue
            tid, par = int(it.get("orig", it.get("tid"))), it.get("parent")
            entries[tid] = {
                "tid": tid,
                "raw_tid": int(it.get("tid", tid)),
                "name": str(it.get("name") or f"T{tid}"),
                "raw_role": str(it.get("role") or role_map.get(str(tid), "other")),
                "parent": int(par) if par not in (None, 0) else None,
                "is_bus": bool(it.get("is_bus", False)),
                "muted": bool(it.get("muted", False)),
                "has_stem_wav": bool(it.get("stem")),
                "lr_diff_db": float(it["lr_diff_db"]) if it.get("lr_diff_db") is not None else None,
                "in_mix_graph": True,
            }
            order.append(tid)
        for rk, rv in role_map.items():
            if rk.lstrip("-").isdigit() and (tid := int(rk)) not in entries:
                entries[tid] = {
                    "tid": tid,
                    "raw_tid": tid,
                    "name": f"T{tid}",
                    "raw_role": rv,
                    "parent": None,
                    "is_bus": False,
                    "muted": False,
                    "has_stem_wav": False,
                    "lr_diff_db": None,
                    "in_mix_graph": False,
                }
                order.append(tid)
        src_raw = (
            diag.get("neutralize_audit")
            if isinstance(diag.get("neutralize_audit"), Mapping)
            else {}
        ).get("src_path")
        if src_raw and Path(str(src_raw)).exists() and Path(str(src_raw)).suffix.lower() == ".rpp":
            try:
                from reaper_kit.render import renderer as hfm

                g = hfm.Graph.from_rpp(Path(str(src_raw)))
                t2a = {int(v): int(k) for k, v in (g.orig_to_tid or {}).items()}
                child_p = {
                    int(t2a.get(int(tr["parent"]), int(tr["parent"])))
                    for tr in g.tracks.values()
                    if tr.get("parent") and int(tr["parent"]) != 0
                }
                for r_tid, tr in sorted(g.tracks.items()):
                    addr, pr = int(t2a.get(int(r_tid), int(r_tid))), tr.get("parent")
                    par = int(t2a.get(int(pr), int(pr))) if (pr and int(pr) != 0) else None
                    if addr not in entries:
                        entries[addr] = {
                            "tid": addr,
                            "raw_tid": int(r_tid),
                            "name": str(tr.get("name") or f"T{addr}"),
                            "raw_role": role_map.get(str(addr), "other"),
                            "parent": par,
                            "is_bus": bool(tr.get("isbus") or addr in child_p),
                            "muted": bool(tr.get("muted", False)),
                            "has_stem_wav": bool(tr.get("stem")),
                            "lr_diff_db": None,
                            "in_mix_graph": False,
                        }
                        order.append(addr)
                    else:
                        if entries[addr]["name"] == f"T{addr}":
                            entries[addr]["name"] = str(tr.get("name") or f"T{addr}")
                        if entries[addr]["parent"] is None and par is not None:
                            entries[addr]["parent"] = par
                        if addr in child_p or tr.get("isbus"):
                            entries[addr]["is_bus"] = True
                    entries[addr]["has_artist_volenv"] = tr.get("volenv") is not None
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                _LOG.warning("TrackTopology.from_report_and_rpp RPP enrichment skipped (%s)", exc)
        return cls._assemble(
            [
                replace(
                    _make_track_info(
                        e["tid"],
                        e["raw_tid"],
                        e["name"],
                        e["raw_role"],
                        _norm_role(e["raw_role"], e["name"]),
                        e["parent"],
                        e["is_bus"],
                        muted=e["muted"],
                        has_artist_volenv=bool(e.get("has_artist_volenv", False)),
                        has_stem_wav=bool(e.get("has_stem_wav", False)),
                        in_mix_graph=bool(e.get("in_mix_graph", False)),
                        lr_diff_db=e.get("lr_diff_db"),
                    ),
                    is_hard_panned=(not e["is_bus"])
                    and (
                        e["tid"] in hp_cfg
                        or is_hard_panned_name(e["name"])
                        or (e["lr_diff_db"] is not None and abs(e["lr_diff_db"]) > HARD_PAN_LOCK_DB)
                    ),
                    is_sparse_quiet=(not e["is_bus"]) and (e["tid"] in sparse_cfg),
                )
                for e in (entries[t] for t in order)
            ]
        )

    def with_audio_stats(
        self,
        stems: torch.Tensor | np.ndarray,
        *,
        sr: int = SR_DEFAULT,
        min_duty_cycle: float = SPARSE_MIN_DUTY_CYCLE,
        max_rel_rms_db: float = QUIET_MAX_REL_RMS_DB,
        hard_pan_db: float = HARD_PAN_LOCK_DB,
    ) -> TrackTopology:
        stats = _measure_audio_stats(
            stems,
            self.graph_tracks,
            sr=sr,
            min_duty_cycle=min_duty_cycle,
            max_rel_rms_db=max_rel_rms_db,
            hard_pan_db=hard_pan_db,
        )
        return (
            self
            if not stats
            else TrackTopology._assemble(
                [replace(t, **stats[t.tid]) if t.tid in stats else t for t in self.tracks],
                has_native_room=bool(self.native_room_families) or None,
                audio_scanned=True,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "audio_scanned": self.audio_scanned,
            "native_room_families": sorted(self.native_room_families),
            "tracks": [{k: getattr(t, k) for k in t.__dataclass_fields__} for t in self.tracks],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrackTopology:
        tracks = tuple(
            TrackInfo(**{k: d[k] for k in TrackInfo.__dataclass_fields__ if k in d})
            for d in (data.get("tracks") or ())
        )
        by_tid, idx_by_tid, children, roots = _build_topo_maps(tracks)
        return cls(
            tracks,
            by_tid,
            idx_by_tid,
            children,
            roots,
            frozenset(str(x) for x in (data.get("native_room_families") or ())),
            bool(data.get("audio_scanned", False)),
            str(data.get("schema_version") or SCHEMA_VERSION),
        )

    def ancestors(self, tid: int) -> tuple[int, ...]:
        if tid not in self.by_tid:
            return ()
        out, cur, seen = [], self.by_tid[tid].parent_tid, {tid}
        while cur is not None and cur in self.by_tid and cur not in seen:
            out.append(cur)
            seen.add(cur)
            cur = self.by_tid[cur].parent_tid
        return tuple(out)

    def descendants(self, tid: int) -> tuple[int, ...]:
        if tid not in self.by_tid:
            return ()
        out, stack, seen = [], list(reversed(self.children_by_tid.get(tid, ()))), {tid}
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            out.append(cur)
            stack.extend(reversed(self.children_by_tid.get(cur, ())))
        return tuple(out)

    def serial_ancestor_pairs(self) -> tuple[tuple[int, int], ...]:
        g_idx = {t.tid: i for i, t in enumerate(self.graph_tracks)}
        return tuple(
            (g_idx[a], d_i)
            for d_i, t in enumerate(self.graph_tracks)
            for a in self.ancestors(t.tid)
            if a in g_idx and self.by_tid[a].is_bus
        )

    def role_family(self, tid_or_role):
        return (
            (self.by_tid[tid_or_role].family if tid_or_role in self.by_tid else "other")
            if isinstance(tid_or_role, int)
            else _role_family(tid_or_role)
        )

    def is_mono_or_hard_panned(self, tid):
        return bool((t := self.by_tid.get(tid)) is not None and (not t.is_bus) and t.is_hard_panned)

    def _lead_gtr_tids(self):
        return tuple(
            t.tid
            for t in self.tracks
            if t.role == "lead_guitar" or is_featured_lead_solo_guitar(t.name, t.role)
        )

    def promote_to_stereo_parent(
        self, tid: int | None, *, forbid_lead_descendants: bool = True
    ) -> int | None:
        if tid is None or tid not in self.by_tid:
            return None
        if not self.is_mono_or_hard_panned(tid):
            return tid
        leads = set(self._lead_gtr_tids()) if forbid_lead_descendants else set()
        for anc in self.ancestors(tid):
            if self.by_tid[anc].is_bus and not self.is_mono_or_hard_panned(anc):
                return (
                    None
                    if (forbid_lead_descendants and any(d in leads for d in self.descendants(anc)))
                    else anc
                )
        return None

    def lr_sibling_pairs(self) -> tuple[tuple[int, int], ...]:
        pairs, by_p = [], {}
        for t in self.tracks:
            if not t.is_bus and not t.muted:
                by_p.setdefault(t.parent_tid, []).append(t)
        for sibs in by_p.values():
            used, named = set(), {}
            for t in sibs:
                if m := _LR_SIB_NAME_RE.match(_clean_name(t.name)):
                    named.setdefault(
                        m.group(1).strip().lower().replace("_", " ").replace("-", " "), {}
                    )["l" if m.group(2).lower().startswith("l") else "r"] = t.tid
            for sides in named.values():
                if "l" in sides and "r" in sides:
                    pairs.append((sides["l"], sides["r"]))
                    used.update((sides["l"], sides["r"]))
            rem_l = [
                t
                for t in sibs
                if t.tid not in used
                and t.lr_diff_db is not None
                and t.lr_diff_db > HARD_PAN_LOCK_DB
            ]
            rem_r = [
                t
                for t in sibs
                if t.tid not in used
                and t.lr_diff_db is not None
                and t.lr_diff_db < -HARD_PAN_LOCK_DB
            ]
            for tl in rem_l:
                tr = next(
                    (x for x in rem_r if x.tid not in used and x.role == tl.role), None
                ) or next((x for x in rem_r if x.tid not in used), None)
                if tr is not None:
                    pairs.append((tl.tid, tr.tid))
                    used.update((tl.tid, tr.tid))
        return tuple(pairs)

    def stereo_bus_for(
        self,
        role_or_family: str | tuple[str, ...],
        *,
        exclude: Sequence[int | None] | set[int | None] = (),
        prefer_bus: bool = True,
        allow_graph_only: bool = True,
    ) -> int | None:
        roles, ex = (
            ((role_or_family,) if isinstance(role_or_family, str) else tuple(role_or_family)),
            {int(x) for x in exclude if x is not None},
        )
        cands = sorted(
            [
                t
                for t in (self.graph_tracks if allow_graph_only else self.tracks)
                if not t.muted and (t.role in roles or t.family in roles)
            ],
            key=lambda t: (0 if t.is_bus else 1) if prefer_bus else (1 if t.is_bus else 0),
        )
        return next(
            (
                c
                for t in cands
                for c in (
                    self.promote_to_stereo_parent(t.tid)
                    if self.is_mono_or_hard_panned(t.tid)
                    else t.tid,
                )
                if c is not None and c not in ex
            ),
            None,
        )

    def _stereo_tiered(
        self,
        tiers: tuple[tuple[str, ...], ...],
        *,
        exclude: Sequence[int | None] = (),
        prefer_bus: bool = True,
    ) -> int | None:
        ex = {int(x) for x in exclude if x is not None}
        for rs in tiers:
            cands = sorted(
                [t for t in self.graph_tracks if not t.muted and t.role in rs],
                key=lambda t: (0 if t.is_bus else 1) if prefer_bus else (1 if t.is_bus else 0),
            )
            if (
                hit := next(
                    (
                        c
                        for t in cands
                        for c in (
                            self.promote_to_stereo_parent(t.tid)
                            if self.is_mono_or_hard_panned(t.tid)
                            else t.tid,
                        )
                        if c is not None and c not in ex
                    ),
                    None,
                )
            ) is not None:
                return hit
        return None

    def _core_buses(self) -> tuple[int | None, int | None, int | None, int | None]:
        return (
            self._stereo_tiered((("guitar", "rhythm_gtr"),)),
            self._stereo_tiered((("vocal", "vocals"), ("lead_vocal",))),
            self._stereo_tiered((("drums",),)),
            self._stereo_tiered((("bass",),)),
        )

    def rhythm_guitar_target(self) -> int | None:
        leads, gtr_bus, cands, seen = (
            set(self._lead_gtr_tids()),
            self._stereo_tiered((("guitar", "rhythm_gtr"),)),
            [],
            set(),
        )
        for t in self.graph_tracks:
            cn = _clean_name(t.name).replace("_", " ")
            if (
                t.muted
                or t.tid in leads
                or _NON_GTR_NAME_RE.search(cn)
                or _CLEAN_AMBIENT_NAME_RE.search(cn)
                or (
                    t.role not in ("rhythm_gtr", "guitar")
                    and not _is_rhythm_guitar_like(t.name, t.role)
                )
            ):
                continue
            eff_tid = (
                self.promote_to_stereo_parent(t.tid)
                if self.is_mono_or_hard_panned(t.tid)
                else t.tid
            )
            if (
                eff_tid is None
                or eff_tid in seen
                or eff_tid in leads
                or any(d in leads for d in self.descendants(eff_tid))
                or (eff_tid == gtr_bus and any(d in leads for d in self.descendants(eff_tid)))
            ):
                continue
            seen.add(eff_tid)
            et = self.by_tid[eff_tid]
            is_dbl = bool(_RHYTHM_DOUBLES_ONLY_RE.search(_clean_name(et.name).replace("_", " ")))
            duty = float(
                et.active_frac
                if et.active_frac is not None
                else (t.active_frac if t.active_frac is not None else 0.5)
            )
            rel_db = float(
                et.rel_rms_db
                if et.rel_rms_db is not None
                else (t.rel_rms_db if t.rel_rms_db is not None else -20.0)
            )
            cands.append(
                (
                    0
                    if (t.role == "rhythm_gtr" and not is_dbl and not et.is_sparse_quiet)
                    else (
                        1
                        if (not is_dbl and not et.is_sparse_quiet)
                        else (2 if not et.is_sparse_quiet else 3)
                    ),
                    -duty,
                    -rel_db,
                    0 if et.is_bus else 1,
                    eff_tid,
                )
            )
        return min(cands)[4] if cands else None

    def gtr_ms_target(self) -> int | None:
        if (gtr_bus := self._stereo_tiered((("guitar", "rhythm_gtr"),))) is None:
            return None
        if not any(d in set(self._lead_gtr_tids()) for d in self.descendants(gtr_bus)):
            return gtr_bus
        return (
            rhy
            if ((rhy := self.rhythm_guitar_target()) is not None and gtr_bus in self.ancestors(rhy))
            else gtr_bus
        )

    def cymbal_deharsh_target(self) -> int | None:
        cands = [
            (
                -(t.rel_rms_db if t.rel_rms_db is not None else -60.0),
                0 if t.role == "overheads" else 1,
                t.tid,
            )
            for t in self.graph_tracks
            if not t.is_bus
            and not t.muted
            and t.role in _CYMBAL_ROLES
            and not t.is_sparse_quiet
            and (t.active_frac is None or t.active_frac >= SPARSE_MIN_DUTY_CYCLE)
        ]
        return min(cands)[2] if cands else None

    def lead_bus(self) -> int | None:
        gtr_b, v_b, drum_b, _ = self._core_buses()
        return self._stereo_tiered(
            (("lead_guitar", "lead_vocal", "lead"), ("synth_lead",)), exclude=(v_b, gtr_b, drum_b)
        )

    def synth_bus(self) -> int | None:
        gtr_b, v_b, drum_b, bass_b = self._core_buses()
        return self._stereo_tiered(
            (("synth", "pad", "keys"), ("synth_lead",)),
            exclude=(gtr_b, v_b, self.lead_bus(), drum_b, bass_b),
        )

    def top_level_aux_candidates(self) -> tuple[int, ...]:
        return tuple(
            t.tid
            for t in self.tracks
            if not t.muted
            and t.parent_tid is None
            and not t.is_bus
            and not self.children_by_tid.get(t.tid)
            and not t.has_stem_wav
            and not t.has_protected_fx
            and "drum" not in t.name.lower()
            and any(k in t.name.lower() for k in ("reverb", "aux", "room"))
        )

    def same_role_active_siblings(self, tid: int) -> tuple[int, ...]:
        """Return non-bus, unmuted, non-sparse siblings under the same parent sharing the same instrument role."""
        ent = self.by_tid.get(int(tid))
        if ent is None or ent.is_bus or ent.parent_tid is None:
            return ()
        return tuple(
            cid
            for cid in self.children_by_tid.get(ent.parent_tid, ())
            if (c := self.by_tid.get(cid)) is not None
            and not c.is_bus
            and not c.muted
            and not c.is_sparse_quiet
            and c.role == ent.role
        )

    def is_unsafe_sibling_volenv_target(
        self, tid: int, *, protected_vol_tids: Sequence[int] | set[int] | frozenset[int] = ()
    ) -> bool:
        """True iff `tid` is a leaf track splitting >=2 active same-role sibling layers under a parent bus."""
        ent = self.by_tid.get(int(tid))
        if ent is None or ent.is_bus:
            return False
        prot = {int(t) for t in protected_vol_tids} | {
            t.tid for t in self.tracks if t.has_artist_volenv
        }
        return (ent.tid in prot) or (len(self.same_role_active_siblings(ent.tid)) >= 2)

    def volenv2_target_for(
        self, role: str, *, protected_vol_tids: Sequence[int] | set[int] | frozenset[int] = ()
    ) -> int | None:
        prot, rk = (
            {int(t) for t in protected_vol_tids}
            | {t.tid for t in self.tracks if t.has_artist_volenv},
            str(role or "").strip().lower(),
        )
        spec = next((s for s in _VOLENV2_ROLE_SPECS if s[0] == rk), None)
        role_toks, name_toks, prefer_bus, allow_leaf, excl, prio = (
            spec[1:] if spec else ((rk,), (rk,), True, True, (), ())
        )
        cands = []
        for t in self.tracks:
            if t.muted or t.tid in prot or (not t.is_bus and not allow_leaf):
                continue
            if not t.is_bus and self.is_unsafe_sibling_volenv_target(
                t.tid, protected_vol_tids=prot
            ):
                continue
            nm, rf, rc, rr = (
                t.name.lower(),
                t.role.lower(),
                t.coarse_role.lower(),
                t.raw_role.lower(),
            )
            if excl and any(tok in nm for tok in excl):
                continue
            if (
                rf in role_toks
                or rc in role_toks
                or rr in role_toks
                or (name_toks and any(tok in nm for tok in name_toks))
            ):
                cands.append(
                    (
                        0 if t.in_mix_graph else 1,
                        0 if (prio and (rf in prio or rr in prio)) else (1 if prio else 0),
                        (0 if t.is_bus else 1) if prefer_bus else (1 if t.is_bus else 0),
                        0 if (rf in role_toks or rr in role_toks) else 1,
                        len(self.ancestors(t.tid)),
                        t.tid,
                    )
                )
        return min(cands)[5] if cands else None

    def lfo_stabilizer_excluded(self, tid):
        return (
            True
            if (t := self.by_tid.get(tid)) is None
            else bool(
                t.is_bus
                or t.is_sparse_quiet
                or self.is_mono_or_hard_panned(tid)
                or t.role in _LFO_EXCLUDED_ROLES
            )
        )

    def to_stem_specs(self) -> tuple[StemSpec, ...]:
        return tuple(
            StemSpec(
                t.tid,
                t.name,
                t.role,
                t.parent_tid,
                t.is_bus,
                (fl := 3.5 if t.is_bus else 5.0),
                (not t.is_bus)
                and not t.is_sparse_quiet
                and not t.is_hard_panned
                and not is_pan_locked_stem(t.name, t.raw_role, t.role),
                (not t.is_bus)
                and not t.is_sparse_quiet
                and t.role in ("kick", "snare", "bass", "drums", "overheads"),
                bool(t.pol_allowed),
                (not t.is_bus)
                and t.role not in ("kick", "bass", "sfx", "cymbals", "overheads", "room", "reverb"),
                _ROLE_FREQS.get(t.role, _ROLE_FREQS["other"]),
                0.0
                if t.is_featured_lead
                else (
                    -fl
                    if t.role
                    in ("kick", "snare", "drums", "cymbals", "overheads", "room", "bass", "sfx")
                    else (-2.5 if t.role in ("synth", "pad") else -3.5)
                ),
            )
            for t in self.graph_tracks
        )

    def eligible_unmask_pairs(
        self, compiled_plan: Mapping[str, Any] | Any | None = None, *, max_edges: int | None = None
    ) -> tuple[UnmaskEdge, ...]:
        return tuple(
            _infer_unmask_edges_impl(
                self, self.to_stem_specs(), compiled_plan=compiled_plan, max_edges=max_edges
            )
        )


def infer_unmask_edges(
    stem_specs: Sequence[StemSpec],
    compiled_plan: Mapping[str, Any] | Any | None = None,
    *,
    max_edges: int | None = None,
    hard_panned_tids: Sequence[int] | set[int] | frozenset[int] = (),
) -> list[UnmaskEdge]:
    return _infer_unmask_edges_impl(
        TrackTopology.from_stem_specs(stem_specs, hard_panned_tids=hard_panned_tids),
        stem_specs,
        compiled_plan=compiled_plan,
        max_edges=max_edges,
    )


def _infer_unmask_edges_impl(
    topo: TrackTopology,
    stem_specs: Sequence[StemSpec],
    *,
    compiled_plan: Mapping[str, Any] | Any | None = None,
    max_edges: int | None = None,
) -> list[UnmaskEdge]:
    idx_by_tid, by_role = {s.track_idx: i for i, s in enumerate(stem_specs)}, {}
    for i, s in enumerate(stem_specs):
        by_role.setdefault(s.role, []).append(i)
        if s.role != "lead_guitar" and is_featured_lead_solo_guitar(s.name, s.role):
            by_role.setdefault("lead_guitar", []).append(i)
        if s.role != "rhythm_gtr" and _is_rhythm_guitar_like(s.name, s.role):
            by_role.setdefault("rhythm_gtr", []).append(i)
    if "lead_guitar" in by_role:
        by_role["lead_guitar"] = [
            idx_by_tid[t]
            for t in _dedup_nested_tids(
                [stem_specs[i].track_idx for i in by_role["lead_guitar"]], stem_specs, idx_by_tid
            )
        ]
    n_lf = (
        int(bool(by_role.get("vocal") or by_role.get("lead_vocal")))
        + int(bool(by_role.get("lead_guitar") or by_role.get("lead")))
        + int(bool(by_role.get("synth_lead")))
    )
    eff_max = (
        min(8, max(default_max_unmask_edges_for_nodes(len(stem_specs)), 3 + n_lf))
        if max_edges is None
        else int(max_edges)
    )
    lead_gtr_idxs = [
        i
        for i, sp in enumerate(stem_specs)
        if sp.role == "lead_guitar" or is_featured_lead_solo_guitar(sp.name, sp.role)
    ]

    def _is_anc(ai, ni):
        return stem_specs[ai].track_idx in topo.ancestors(stem_specs[ni].track_idx)

    def _has_lead_desc(ni):
        return any(_is_anc(ni, li) for li in lead_gtr_idxs)

    def _prom(ni, fld=True):
        return (
            idx_by_tid.get(pt)
            if (
                pt := topo.promote_to_stereo_parent(
                    stem_specs[ni].track_idx, forbid_lead_descendants=fld
                )
            )
            is not None
            else None
        )

    rhy_tid = topo.rhythm_guitar_target()
    pref_rhy = {idx_by_tid[rhy_tid]} if (rhy_tid in idx_by_tid) else set()

    def _reroute_sg(di):
        return (
            idx_by_tid[rhy_tid]
            if (_has_lead_desc(di) and rhy_tid in idx_by_tid and _is_anc(di, idx_by_tid[rhy_tid]))
            else di
        )

    raw = (
        (
            (
                compiled_plan.get("cross_stem_unmasking_edges")
                or compiled_plan.get("unmasking_edges")
            )
            if isinstance(compiled_plan, Mapping)
            else getattr(compiled_plan, "unmasking_edges", None)
        )
        if compiled_plan is not None
        else None
    )
    edges, seen, rejected, _lsr = (
        [],
        set(),
        0,
        ("vocal", "lead_vocal", "lead_guitar", "lead", "synth_lead"),
    )
    for e in raw or ():
        if not isinstance(e, Mapping) or len(edges) >= eff_max:
            continue
        si, di = (
            idx_by_tid.get(int(e.get("src_track", -999))),
            idx_by_tid.get(int(e.get("dst_track", -999))),
        )
        if si is None or di is None or si == di or _is_anc(di, si) or _is_anc(si, di):
            continue
        lo, hi = (float(x) for x in (e.get("band_hz") or (20.0, 160.0))[:2])
        kind = "sub_pocket" if hi <= 220.0 else "mid_unmask"
        si_p, di_p = _prom(si, True), _prom(di, True)
        if (
            si_p is None
            or di_p is None
            or si_p == di_p
            or _is_anc(di_p, si_p)
            or _is_anc(si_p, di_p)
        ):
            rejected += 1
            continue
        si, di = si_p, di_p
        sr_rl, dr_rl = stem_specs[si].role, stem_specs[di].role
        if sr_rl == "snare" and kind == "mid_unmask" and dr_rl in ("guitar", "rhythm_gtr"):
            di = _reroute_sg(di)
            dr_rl = stem_specs[di].role
        if sr_rl == "snare" and (
            dr_rl == "bass"
            or (
                dr_rl in ("guitar", "rhythm_gtr")
                and hi < 1200.0
                and float(e.get("transient_trig_pct", 0.0)) < 50.0
            )
        ):
            rejected += 1
            continue
        is_lg = (
            sr_rl == "lead_guitar" or is_featured_lead_solo_guitar(stem_specs[si].name, sr_rl)
        ) and kind == "mid_unmask"
        is_ol = (not is_lg) and sr_rl in _lsr and kind == "mid_unmask"
        if (si, di, kind) not in seen:
            seen.add((si, di, kind))
            edges.append(
                UnmaskEdge(
                    si,
                    di,
                    kind,
                    lo,
                    hi,
                    str(e.get("mode", "mid_only" if kind == "mid_unmask" else "full")),
                    float(
                        e.get(
                            "att_ms",
                            3.0
                            if (sr_rl == "snare" and kind == "mid_unmask")
                            else (8.0 if is_lg else (4.0 if is_ol else 5.0)),
                        )
                    ),
                    float(
                        e.get(
                            "rel_ms",
                            42.0
                            if (sr_rl == "snare" and kind == "mid_unmask")
                            else (60.0 if is_lg else (50.0 if is_ol else 55.0)),
                        )
                    ),
                    float(
                        e.get(
                            "transient_trig_pct",
                            100.0
                            if (sr_rl == "snare" and kind == "mid_unmask")
                            else (25.0 if is_lg else (65.0 if is_ol else 0.0)),
                        )
                    ),
                    float(e.get("sc_gate_db", -46.0 if is_lg else -52.0)),
                )
            )
    has_kb = any(
        stem_specs[e.src_idx].role == "kick" and stem_specs[e.dst_idx].role == "bass" for e in edges
    )
    has_kr = any(
        stem_specs[e.src_idx].role == "kick"
        and stem_specs[e.dst_idx].role in ("rhythm_gtr", "guitar")
        for e in edges
    )
    has_sg = any(
        stem_specs[e.src_idx].role == "snare"
        and stem_specs[e.dst_idx].role in ("rhythm_gtr", "guitar")
        and e.hi_hz >= 1500.0
        for e in edges
    )
    has_vg = any(
        stem_specs[e.src_idx].role in ("vocal", "lead_vocal")
        and stem_specs[e.dst_idx].role in ("rhythm_gtr", "guitar", "synth", "pad")
        for e in edges
    )
    has_lg = any(
        (
            stem_specs[e.src_idx].role in ("lead_guitar", "lead")
            or is_featured_lead_solo_guitar(stem_specs[e.src_idx].name, stem_specs[e.src_idx].role)
        )
        and (
            _is_rhythm_guitar_like(stem_specs[e.dst_idx].name, stem_specs[e.dst_idx].role)
            or stem_specs[e.dst_idx].role in ("rhythm_gtr", "guitar", "synth", "pad")
        )
        and e.kind == "mid_unmask"
        for e in edges
    )
    has_slg = any(
        stem_specs[e.src_idx].role == "synth_lead"
        and stem_specs[e.dst_idx].role in ("rhythm_gtr", "guitar", "pad", "synth")
        for e in edges
    )
    has_gb = any(
        (
            _is_rhythm_guitar_like(stem_specs[e.src_idx].name, stem_specs[e.src_idx].role)
            or stem_specs[e.src_idx].role in ("rhythm_gtr", "guitar")
        )
        and stem_specs[e.dst_idx].role == "bass"
        and e.kind == "mid_unmask"
        for e in edges
    )
    had_valid, sg_dst = (
        bool(edges),
        (("rhythm_gtr", "guitar") if lead_gtr_idxs else ("guitar", "rhythm_gtr")),
    )
    for sr_r, dst_rs, pb, kind, lo, hi, mode, att, rel, trig, gate, req in (
        (
            "kick",
            ("bass",),
            True,
            "sub_pocket",
            20.0,
            160.0,
            "full",
            1.0,
            22.0,
            0.0,
            -52.0,
            not has_kb,
        ),
        (
            "snare",
            sg_dst,
            True,
            "mid_unmask",
            150.0,
            4500.0,
            "mid_only",
            3.0,
            42.0,
            100.0,
            -52.0,
            not has_sg,
        ),
        (
            "vocal",
            ("guitar", "rhythm_gtr", "synth", "pad"),
            True,
            "mid_unmask",
            1200.0,
            3800.0,
            "mid_only",
            4.0,
            50.0,
            65.0,
            -52.0,
            not has_vg,
        ),
        (
            "lead_vocal",
            ("guitar", "rhythm_gtr", "synth", "pad"),
            True,
            "mid_unmask",
            1200.0,
            3800.0,
            "mid_only",
            4.0,
            50.0,
            65.0,
            -52.0,
            not has_vg and "vocal" not in by_role,
        ),
        (
            "lead_guitar",
            ("rhythm_gtr", "guitar", "synth", "pad"),
            True,
            "mid_unmask",
            1200.0,
            3800.0,
            "mid_only",
            8.0,
            60.0,
            25.0,
            -46.0,
            not has_lg,
        ),
        (
            "rhythm_gtr",
            ("bass",),
            True,
            "mid_unmask",
            400.0,
            1500.0,
            "mid_only",
            10.0,
            80.0,
            15.0,
            -44.0,
            not has_gb,
        ),
        (
            "lead",
            ("rhythm_gtr", "guitar", "synth", "pad"),
            False,
            "mid_unmask",
            1200.0,
            3800.0,
            "mid_only",
            4.0,
            50.0,
            65.0,
            -52.0,
            (not had_valid or rejected > 0) and not has_lg and "lead_guitar" not in by_role,
        ),
        (
            "synth_lead",
            ("rhythm_gtr", "guitar", "pad", "synth"),
            False,
            "mid_unmask",
            1200.0,
            3800.0,
            "mid_only",
            4.0,
            50.0,
            65.0,
            -52.0,
            not has_slg,
        ),
        (
            "kick",
            ("rhythm_gtr", "guitar"),
            False,
            "sub_pocket",
            20.0,
            170.0,
            "full",
            1.0,
            22.0,
            0.0,
            -52.0,
            (not had_valid or rejected > 0) and not has_kr,
        ),
    ):
        if not req:
            continue
        mid_dsts, lim = (
            {e.dst_idx for e in edges if e.kind == "mid_unmask"},
            (2 if sr_r == "lead_guitar" else 1),
        )
        raw_s = (
            by_role.get(sr_r, ())[:lim]
            if sr_r == "lead_guitar"
            else sorted(
                by_role.get(sr_r, ()),
                key=lambda i: (
                    (0 if stem_specs[i].is_bus else 1) if pb else (1 if stem_specs[i].is_bus else 0)
                ),
            )
        )
        srcs = []
        for s_raw in raw_s:
            if (
                sp_i := _prom(s_raw, sr_r not in ("lead_guitar", "lead", "lead_vocal"))
            ) is not None and sp_i not in srcs:
                srcs.append(sp_i)
            if len(srcs) >= lim:
                break
        for si in srcs:
            cands = [
                jp
                for r in dst_rs
                for jr in by_role.get(r, ())
                for jp in (_prom(jr, True),)
                if jp is not None
                and jp != si
                and not _is_anc(jp, si)
                and not _is_anc(si, jp)
                and not (kind == "sub_pocket" and jp in mid_dsts)
            ]
            for di in sorted(
                dict.fromkeys(cands),
                key=lambda j: (
                    0 if (sr_r == "snare" and j in pref_rhy) else 1,
                    1 if (sr_r == "snare" and _has_lead_desc(j)) else 0,
                    dst_rs.index(stem_specs[j].role)
                    if stem_specs[j].role in dst_rs
                    else len(dst_rs),
                    (0 if stem_specs[j].is_bus else 1)
                    if pb
                    else (1 if stem_specs[j].is_bus else 0),
                    0 if stem_specs[j].parent_idx is None else 1,
                ),
            )[:1]:
                if (
                    sr_r == "snare"
                    and kind == "mid_unmask"
                    and (di := _prom(_reroute_sg(di), True)) is None
                ):
                    continue
                if (si, di, kind) not in seen and len(edges) < eff_max:
                    seen.add((si, di, kind))
                    edges.append(UnmaskEdge(si, di, kind, lo, hi, mode, att, rel, trig, gate))
    return edges
