"""Role taxonomy, regex classifiers, and stem-role heuristics for TrackTopology.

Split from `track_topology.py` so role classification rules stay decoupled from
the immutable `TrackTopology` DAG and serialization logic.
"""

from __future__ import annotations

import re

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
