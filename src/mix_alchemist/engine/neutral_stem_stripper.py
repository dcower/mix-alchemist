"""Non-destructive 3-Tier REAPER (.rpp) Neutral-Stem Stripper.

Parses any REAPER ``.rpp`` read-only in a single streaming byte-offset pass and
classifies every FX slot into three safety-ordered tiers:

- **Tier 1 (``KEEP_CREATIVE_TONE``)**: ANY FX with ``<PARMENV>`` automation or
  ``<PROGRAMENV>`` modulation (sacred), virtual instruments/drums (``VSTi``,
  ``VST3i``, ``AUi``, drum samplers, synthesizers, etc.), amps/cabs/IR loaders
  (amp simulators, cab sims, IR loaders, etc.), creative/mod/time/
  fuzz/wah/pitch/delay/reverb FX, noise gates (ReaGate, Pro-G, Gate, etc.), and
  unrecognized leaf-track FX (fail-safe keep).
- **Tier 2 (``STRIP_BUS_MASTER``)**: All non-Tier-1 Master FX and all
  non-Tier-1 FX on folder/bus tracks (``ISBUS 1`` or bus-named tracks).
- **Tier 3 (``STRIP_INNER_STATIC``)**: Non-Tier-1 static utility EQs,
  compressors, limiters, clippers, saturators, wideners, channel strips, and
  de-harshers on leaf tracks with zero ``<PARMENV>`` / ``<PROGRAMENV>``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

TIER_1_KEEP = "KEEP_CREATIVE_TONE"
TIER_2_BUS_MASTER = "STRIP_BUS_MASTER"
TIER_3_INNER_STATIC = "STRIP_INNER_STATIC"

_FX_OPEN_TAGS = frozenset({"VST", "VST3", "AU", "JS", "CLAP", "LV2", "DX"})
_VOL_ENV_TAGS = frozenset({"VOLENV", "VOLENV2", "MASTERVOLENV2"})
_INSTRUMENT_PREFIXES = ("vsti:", "vst3i:", "aui:", "clapi:", "lv2i:", "dxi:")
_BYTE_OFFSET_KEYS = frozenset(
    {
        "bypass_line_start",
        "bypass_line_end",
        "fx_byte_start",
        "fx_byte_end",
        "volpan_line_start",
        "volpan_line_end",
    }
)


def _word_rx(tokens: str) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(tokens.split()) + r")\b", re.IGNORECASE)


_INSTRUMENT_RX = _word_rx(
    r"vsti vst3i aui clapi lv2i dxi reasynth reasamplomatic(?:5000)? superior(?:\s+drummer)? sd3 "
    r"ezdrummer ezbass ezkeys battery(?:\s*\d+)? addictive\s+(?:drums|keys) steven\s+slate\s+drums ssd\s*\d? "
    r"ggd getgood\s+drums modo\s+(?:bass|drum) trilian keyscape vital massive(?:\s+x)? diva "
    r"sylenth\d? pigments spire nexus halion groove\s+agent bfd\d? maschine spitfire sine\s+player eastwest "
    r"pianoteq dexed surge(?:\s+xt)? zebra\d? repro phase\s+plant fm8 absynth reaktor analog\s+lab falcon "
    r"mellotron synthesizer synth sampler drum\s+machine kick\s*2 sublab tr-?808 tr-?909 mt\s+power\s+drumkit"
)
_AMP_CAB_IR_RX = _word_rx(
    r"archetype fortin amplitube guitar\s*rig bias\s*(?:amp|fx) helix(?:\s+native)? "
    r"pod\s*farm tonex neural\s*amp nam\s+player kemper ignite\s*amps emissary nadir lecab two\s*notes "
    r"wall\s+of\s+sound torpedo genome mercuriall kuassa mikko bogren ampknob stl\s+tones tonality amphub "
    r"sansamp darkglass ampeg svt b7k parallax cab[\s_-]?sim cabsim cab[\s_-]?ir cabir "
    r"ir[\s_-]?loader speaker[\s_-]?sim amp[\s_-]?sim ampsim guitar\s+amp bass\s+amp impulse[\s_-]?response "
    r"ownhammer 5150 jcm\s*800 plexi"
)
_NOISE_GATE_RX = _word_rx(
    r"reagate pro-?g noise[\s_-]?gate noisegate gate g-?gate zuul decimator silencer ns1 "
    r"de-?bleed debleed drum\s+gate smart:?gate oxford\s+gate c1\s+gate"
)
_CREATIVE_MOD_TIME_RX = _word_rx(
    r"delay readelay echoboy h-?delay timeless replika tape\s+echo space\s+echo re-?201 slapback "
    r"ping[\s_-]?pong echo reverb reaverb reaverbate "
    r"pro-?r seventh\s+heaven altiverb raum blackhole lexicon bricasti "
    r"spring\s+verb plate\s+verb hall\s+verb room\s+verb shimmer microverb convology fdn_depth convolver "
    r"chorus flanger phaser tremolo vibrato rotary leslie uni-?vibe auto-?pan panman effectrix "
    r"portal infiltrator filterfreak microshift doubler harmonizer detune ensemble dimension\s*[cd]? "
    r"ring[\s_-]?mod ringmod fuzz big\s+muff tube\s*screamer ts-?808 ts-?9 klon overdrive auto-?wah wah "
    r"cry\s*baby envelope\s+filter bitcrush(?:er)? decimort lo-?fi vinyl rc-?20 sketchcassette pitch reapitch "
    r"reatune superpitch pitchdown auto-?tune waves\s+tune little\s+alterboy alterboy whammy octaver "
    r"octave sub-?octave pitchproof elastique vocoder formant midi_transpose midi_humanizer arpeggiator "
    r"guitar/distortion loser/ppp"
)
_STATIC_LEAF_UTILITY_RX = _word_rx(
    r"reaeq reafir reaxcomp pro-?q equalizer equaliser eq pultec eqp-?1a meq-?5 maag kirchhoff crave\s+eq "
    r"tdr\s+nova nova slickeq pro-?mb f6 q10 q8 q4 q3 q2 req h-?eq puigtec api\s*550\w? api\s*560 neve\s*1073 "
    r"1073 1081 soothe\d? spiff gullfoss smooth\s+operator dseq de-?ess(?:er)? pro-?ds sibilance "
    r"highpass lowpass hpf lpf spectral_tilt auditory_unmask tonal_fizz diff_soothe dyn_lowmid reacomp pro-?c "
    r"compressor comp 1176 cla-?76 fet\s*comp la-?2a la-?3a cla-?2a opto distressor arousor fairchild puigchild "
    r"vari-?mu shadow\s+hills api\s*2500 ssl g-?master bus\s+comp glue dbx\s*160 rcomp rvox c4 c6 mv2 kotelnikov "
    r"molot presswerk mjuc dc8c vulf devil-?loc ott multiband transient smack\s+attack transx envolution "
    r"weiss_dyn shell_authority sub_pocket djent_lowend channel\s+strip realimit pro-?l limiter maximizer "
    r"maximiser l1 l2 l3 stealth\s+limiter invisible\s+limiter elevate oxford\s+limiter barricade clipper kclip "
    r"standardclip flatline gclip gold\s+clip freeclip softclip hardclip loudmax master_lim saturator "
    r"saturation saturn radiator black\s+box hg-?2 tape j37 kramer studer atr-?102 oxide vtm vcc "
    r"vmr virtual\s+tape virtual\s+mix\s+rack console nls britchannel neve inflator band_inflator exciter "
    r"fresh\s+air revival sub_contour kick_bass_apf tube-?tech cl\s*1b ferox reelbus satin widener "
    r"imager s1\s+imager wider stereoizer sidewidener stereoenhancer stereo\s+enhancer msed mid-?side "
    r"banded_ms mono\s+maker basslane stereo\s+width bx_stereomaker bx_solo bx_digital bx_console bx_townhouse "
    r"bx_masterdesk bx_subfilter span youlean tbc2 tonal\s+balance loudness\s+meter vumetergfx vu\s*meter "
    r"correlometer oscilloscope spectrogram"
)
_BUS_NAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    _word_rx(
        r"buss?e?s? submix mixbus 2-?bus two-?bus print\s+bus stem\s+bus sum\s+bus master\s+bus group\s+bus "
        r"all\s+(?:drums|guitars|gtrs|bass|vocals|vox|keys|synths|instruments)"
    ),
    re.compile(
        r"(?:mix|drums?|bass|gtr|guitars?|vox|vocals?|synth|keys|inst|all|sub|master|"
        r"music|band|rhythm|lead|perc|brass|strings|stereo|two|2)[\s_-]?buss?\b",
        re.IGNORECASE,
    ),
)
_FX_RETURN_NAME_RX = _word_rx(r"reverb verb delay echo plate hall room shimmer fx\s+ret(?:urn)?")


def _prune_offsets(obj: Any, include_byte_offsets: bool) -> Any:
    if isinstance(obj, dict):
        return {
            k: _prune_offsets(v, include_byte_offsets)
            for k, v in obj.items()
            if include_byte_offsets or k not in _BYTE_OFFSET_KEYS
        }
    if isinstance(obj, (list, tuple)):
        return [_prune_offsets(item, include_byte_offsets) for item in obj]
    return obj


class _PlanDictMixin:
    def to_dict(self, *, include_byte_offsets: bool = False) -> dict[str, Any]:
        return _prune_offsets(asdict(self), include_byte_offsets)  # type: ignore[arg-type]


# Typed dataclass contracts


@dataclass(frozen=True)
class FxSlotClassification(_PlanDictMixin):
    """Classification and byte-location metadata for a single REAPER FX slot."""

    track_idx: int
    track_name: str
    is_master: bool
    is_bus: bool
    slot_idx: int
    plugin_type: str
    name: str
    custom_name: str
    js_path: str
    preset_name: str
    fx_guid: str
    was_bypassed: bool
    was_offline: bool
    parmenv_count: int
    parmenv_params: tuple[str, ...]
    programenv_count: int
    tier: int
    tier_name: str
    reason: str
    keep_in_tier2: bool
    keep_in_tier3: bool
    bypass_line_start: int
    bypass_line_end: int
    fx_byte_start: int
    fx_byte_end: int


@dataclass(frozen=True)
class TrackSummary(_PlanDictMixin):
    """Parsed REAPER track (or Master track_idx=0) with classified FX slots."""

    track_idx: int
    name: str
    is_master: bool
    is_bus: bool
    bus_reason: str
    isbus_type: int
    isbus_delta: int
    parent_idx: int | None
    vol_db: float
    pan: float
    has_vol_env: bool
    volpan_line_start: int
    volpan_line_end: int
    fx_slots: tuple[FxSlotClassification, ...]


@dataclass(frozen=True)
class StripPlan(_PlanDictMixin):
    """Complete read-only 3-Tier FX classification plan for a REAPER .rpp."""

    src_rpp: str
    rpp_size_bytes: int
    track_count: int
    bus_track_count: int
    total_fx_count: int
    tier1_keep_count: int
    tier2_bus_master_count: int
    tier3_inner_static_count: int
    automated_fx_count: int
    tracks: tuple[TrackSummary, ...]

    def all_fx(self) -> list[FxSlotClassification]:
        """Return a flat list of all classified FX slots in track/slot order."""
        return [fx for tr in self.tracks for fx in tr.fx_slots]


@dataclass(frozen=True)
class FaderResetEntry:
    """Record of one bus/master fader reset to 0.0 dB."""

    track_idx: int
    track_name: str
    old_vol_db: float
    new_vol_db: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StripReport:
    """Execution report emitted by ``write_neutral_rpp``."""

    src_rpp: str
    out_rpp: str
    manifest_path: str
    tier: int
    reset_bus_faders: bool
    total_fx_count: int
    kept_count: int
    bypassed_count: int
    already_bypassed_count: int
    tier1_kept_count: int
    tier2_targeted_count: int
    tier3_targeted_count: int
    parmenv_blocks_preserved: int
    faders_reset: tuple[FaderResetEntry, ...]
    rpp_balance_valid: bool
    plan: StripPlan

    def to_dict(self) -> dict[str, Any]:
        fx_manifest: list[dict[str, Any]] = []
        for fx in self.plan.all_fx():
            targeted = _is_slot_targeted(fx, self.tier)
            action = (
                "kept" if not targeted else ("already_bypassed" if fx.was_bypassed else "bypassed")
            )
            entry = fx.to_dict(include_byte_offsets=False)
            entry["action"] = action
            fx_manifest.append(entry)
        return {
            "src_rpp": self.src_rpp,
            "out_rpp": self.out_rpp,
            "manifest_path": self.manifest_path,
            "tier": self.tier,
            "reset_bus_faders": self.reset_bus_faders,
            "summary": {
                k: getattr(self, k)
                for k in (
                    "total_fx_count",
                    "kept_count",
                    "bypassed_count",
                    "already_bypassed_count",
                    "tier1_kept_count",
                    "tier2_targeted_count",
                    "tier3_targeted_count",
                    "parmenv_blocks_preserved",
                    "rpp_balance_valid",
                )
            }
            | {"faders_reset_count": len(self.faders_reset)},
            "faders_reset": [e.to_dict() for e in self.faders_reset],
            "fx_manifest": fx_manifest,
            "tracks": [tr.to_dict(include_byte_offsets=False) for tr in self.plan.tracks],
        }


# Internal tokenization, classification & streaming parser


_RPP_TOKEN_RX = re.compile(r'"([^"]*)"|\'([^\']*)\'|`([^`]*)`|([^\s]+)')


def _split_rpp_tokens(line: str) -> list[str]:
    """Split a REAPER .rpp line honoring double, single, and backtick quotes."""
    return [next(g for g in m.groups() if g is not None) for m in _RPP_TOKEN_RX.finditer(line)]


def _lin_to_db(val: float) -> float:
    return -150.0 if val <= 1e-9 else round(20.0 * math.log10(val), 3)


def _is_bus_name(track_name: str) -> bool:
    return bool(track_name) and any(rx.search(track_name) is not None for rx in _BUS_NAME_PATTERNS)


def _normalize_plugin_type(tag: str, name: str) -> str:
    low = name.strip().lower()
    for prefix, canonical in (
        ("vst3i:", "VST3i"),
        ("vsti:", "VSTi"),
        ("vst3:", "VST3"),
        ("aui:", "AUi"),
        ("clapi:", "CLAPi"),
        ("lv2i:", "LV2i"),
        ("dxi:", "DXi"),
    ):
        if low.startswith(prefix):
            return canonical
    return tag


def _classify_fx_tier(
    *, is_master: bool, is_bus: bool, bus_reason: str, fx: dict[str, Any]
) -> tuple[int, str, str]:
    """Classify one FX slot into (tier_num, tier_name, reason)."""
    if fx["parmenv_count"] > 0:
        return (1, TIER_1_KEEP, "automated_parmenv")
    if fx["programenv_count"] > 0:
        return (1, TIER_1_KEEP, "automated_programenv")

    searchable = " ".join(p for p in (fx["name"], fx["custom_name"], fx["js_path"]) if p).strip()
    low_name = fx["name"].strip().lower()

    if (
        fx["plugin_type"].endswith("i")
        or low_name.startswith(_INSTRUMENT_PREFIXES)
        or _INSTRUMENT_RX.search(searchable)
    ):
        return (1, TIER_1_KEEP, "virtual_instrument")
    if _AMP_CAB_IR_RX.search(searchable):
        return (1, TIER_1_KEEP, "amp_cab_ir")
    if _NOISE_GATE_RX.search(searchable):
        return (1, TIER_1_KEEP, "noise_gate")
    if _CREATIVE_MOD_TIME_RX.search(searchable):
        return (1, TIER_1_KEEP, "creative_mod_time_fx")

    if is_master:
        return (2, TIER_2_BUS_MASTER, "master_fx")
    if is_bus:
        return (
            2,
            TIER_2_BUS_MASTER,
            "bus_folder_fx" if bus_reason == "isbus_1" else "bus_named_fx",
        )

    if _STATIC_LEAF_UTILITY_RX.search(searchable):
        return (3, TIER_3_INNER_STATIC, "static_leaf_utility_fx")
    return (1, TIER_1_KEEP, "leaf_unknown_safe_keep")


def _is_slot_targeted(slot: FxSlotClassification, tier: int) -> bool:
    if tier == 2:
        return slot.tier == 2
    if tier == 3:
        return slot.tier in (2, 3)
    raise ValueError(f"Unsupported strip tier {tier!r}; expected 2 or 3.")


def _new_track(track_idx: int, name: str = "", is_master: bool = False) -> dict[str, Any]:
    return {
        "track_idx": track_idx,
        "name": name,
        "is_master": is_master,
        "isbus_type": 0,
        "isbus_delta": 0,
        "vol_db": 0.0,
        "pan": 0.0,
        "has_vol_env": False,
        "volpan_line_start": -1,
        "volpan_line_end": -1,
        "fx": [],
    }


def _parse_volpan_line(rec: dict[str, Any], parts: list[str], start: int, end: int) -> None:
    if len(parts) < 3:
        return
    try:
        rec["vol_db"] = _lin_to_db(float(parts[1]))
        rec["pan"] = round(float(parts[2]), 4)
        rec["volpan_line_start"], rec["volpan_line_end"] = start, end
    except ValueError:
        pass


def _parse_raw_rpp(rpp_path: Path) -> tuple[int, list[dict[str, Any]]]:
    """Stream-parse a REAPER .rpp read-only into track and FX records with byte spans."""
    if not rpp_path.exists():
        raise FileNotFoundError(f"RPP file not found: {rpp_path}")
    if not rpp_path.is_file():
        raise ValueError(f"RPP path is not a file: {rpp_path}")

    rpp_size = rpp_path.stat().st_size
    master_rec = _new_track(0, "Master", is_master=True)
    tracks: list[dict[str, Any]] = [master_rec]

    stack: list[str] = []
    cur_track: dict[str, Any] | None = None
    in_master_fx = in_fxchain = False
    skip_flat_kind: str | None = None  # "fx" or "comment"
    skip_nested_depth = 0  # <ITEM>, <PARMENV>, <PROGRAMENV>, <VOLENV*>
    pending_bypass: tuple[bool, bool, int, int] | None = None
    last_fx: dict[str, Any] | None = None
    slot_counters: dict[int, int] = {}

    with open(rpp_path, "rb") as fh:
        line_end = 0
        for raw_line in fh:
            line_start = line_end
            line_end += len(raw_line)
            stripped_b = raw_line.lstrip(b" \t")
            if not stripped_b or stripped_b in (b"\n", b"\r\n"):
                continue
            b0 = stripped_b[0]

            if skip_flat_kind is not None:
                if b0 == 62:
                    if skip_flat_kind == "fx" and last_fx is not None:
                        last_fx["fx_byte_end"] = line_end
                    skip_flat_kind = None
                    if stack:
                        stack.pop()
                continue

            if skip_nested_depth > 0:
                if b0 == 60:
                    stack.append(stripped_b[1:].split(None, 1)[0].decode("ascii", errors="replace"))
                elif b0 == 62:
                    if stack:
                        stack.pop()
                    if len(stack) < skip_nested_depth:
                        skip_nested_depth = 0
                continue

            text_line = stripped_b.decode("utf-8", errors="replace").strip()

            if b0 == 60:  # '<'
                toks = _split_rpp_tokens(text_line)
                tag = toks[0][1:] if toks else ""
                stack.append(tag)
                if tag == "MASTERFXLIST" and len(stack) == 2:
                    in_master_fx, last_fx, pending_bypass = True, None, None
                elif tag == "MASTERVOLENV2" and cur_track is None:
                    master_rec["has_vol_env"] = True
                    skip_nested_depth = len(stack)
                elif tag == "TRACK" and len(stack) == 2:
                    in_master_fx = in_fxchain = False
                    last_fx = pending_bypass = None
                    cur_track = _new_track(len(tracks))
                    tracks.append(cur_track)
                elif tag == "ITEM" and cur_track is not None:
                    skip_nested_depth = len(stack)
                elif tag == "FXCHAIN" and cur_track is not None and len(stack) == 3:
                    in_fxchain, last_fx, pending_bypass = True, None, None
                elif tag in _VOL_ENV_TAGS and cur_track is not None and not in_fxchain:
                    cur_track["has_vol_env"] = True
                    skip_nested_depth = len(stack)
                elif tag == "COMMENT" and (in_master_fx or in_fxchain):
                    skip_flat_kind = "comment"
                elif tag == "PARMENV" and (in_master_fx or in_fxchain):
                    if last_fx is not None:
                        last_fx["parmenv_count"] += 1
                        pid = toks[1] if len(toks) >= 2 else ""
                        plabel = toks[5] if len(toks) >= 6 else pid
                        last_fx["parmenv_params"].append(plabel or pid or "param")
                    skip_nested_depth = len(stack)
                elif tag == "PROGRAMENV" and (in_master_fx or in_fxchain):
                    if last_fx is not None:
                        last_fx["programenv_count"] += 1
                    skip_nested_depth = len(stack)
                elif tag in _FX_OPEN_TAGS and (in_master_fx or in_fxchain):
                    target = master_rec if in_master_fx else cur_track
                    assert target is not None
                    t_idx = target["track_idx"]
                    slot_idx = slot_counters.get(t_idx, 0) + 1
                    slot_counters[t_idx] = slot_idx
                    name = toks[1] if len(toks) >= 2 else ""
                    custom = (
                        toks[2]
                        if (tag == "JS" and len(toks) >= 3)
                        else toks[3]
                        if (tag == "AU" and len(toks) >= 4)
                        else toks[4]
                        if (tag not in ("JS", "AU") and len(toks) >= 5)
                        else ""
                    )
                    byp, off, byp_s, byp_e = (
                        pending_bypass if pending_bypass is not None else (False, False, -1, -1)
                    )
                    pending_bypass = None
                    fx_rec = {
                        "track_idx": t_idx,
                        "slot_idx": slot_idx,
                        "plugin_type": _normalize_plugin_type(tag, name),
                        "name": name,
                        "custom_name": custom,
                        "js_path": name if tag == "JS" else "",
                        "preset_name": "",
                        "fx_guid": "",
                        "was_bypassed": byp,
                        "was_offline": off,
                        "parmenv_count": 0,
                        "parmenv_params": [],
                        "programenv_count": 0,
                        "bypass_line_start": byp_s,
                        "bypass_line_end": byp_e,
                        "fx_byte_start": line_start,
                        "fx_byte_end": line_end,
                    }
                    target["fx"].append(fx_rec)
                    last_fx = fx_rec
                    skip_flat_kind = "fx"
                continue

            if b0 == 62:  # '>'
                if stack:
                    closed = stack.pop()
                    if closed in ("MASTERFXLIST", "FXCHAIN", "TRACK"):
                        last_fx = pending_bypass = None
                        if closed == "MASTERFXLIST":
                            in_master_fx = False
                        elif closed == "FXCHAIN":
                            in_fxchain = False
                        elif closed == "TRACK":
                            cur_track, in_fxchain = None, False
                continue

            if in_master_fx or in_fxchain:
                if text_line.startswith("BYPASS "):
                    parts = text_line.split()
                    pending_bypass = (
                        len(parts) >= 2 and parts[1] == "1",
                        len(parts) >= 3 and parts[2] == "1",
                        line_start,
                        line_end,
                    )
                elif text_line.startswith("FXID ") and last_fx is not None:
                    parts = text_line.split()
                    if len(parts) >= 2:
                        last_fx["fx_guid"] = parts[1]
                elif text_line.startswith("PRESETNAME ") and last_fx is not None:
                    toks = _split_rpp_tokens(text_line)
                    if len(toks) >= 2:
                        last_fx["preset_name"] = toks[1]
                continue

            if cur_track is not None and len(stack) == 2:
                if text_line.startswith("NAME ") and not cur_track["name"]:
                    toks = _split_rpp_tokens(text_line)
                    if len(toks) >= 2:
                        cur_track["name"] = toks[1]
                elif text_line.startswith("ISBUS "):
                    parts = text_line.split()
                    if len(parts) >= 3:
                        with contextlib.suppress(ValueError):
                            cur_track["isbus_type"], cur_track["isbus_delta"] = (
                                int(parts[1]),
                                int(parts[2]),
                            )
                elif text_line.startswith("VOLPAN ") and cur_track["volpan_line_start"] < 0:
                    _parse_volpan_line(cur_track, text_line.split(), line_start, line_end)
            elif cur_track is None and len(stack) == 1 and text_line.startswith("MASTER_VOLUME "):
                _parse_volpan_line(master_rec, text_line.split(), line_start, line_end)

    return rpp_size, tracks


# Public API


def classify_rpp_fx(rpp_path: str | Path) -> StripPlan:
    """Parse any REAPER ``.rpp`` read-only and classify every FX slot into Tiers 1-3."""
    src_path = Path(rpp_path).expanduser().resolve()
    rpp_size, raw_tracks = _parse_raw_rpp(src_path)

    folder_stack: list[int] = []
    summaries: list[TrackSummary] = []
    tier_counts = {1: 0, 2: 0, 3: 0}
    auto_cnt = bus_cnt = 0

    for tr in raw_tracks:
        is_master = bool(tr["is_master"])
        if is_master:
            parent_idx: int | None = None
            is_bus, bus_reason = True, "master"
        else:
            parent_idx = folder_stack[-1] if folder_stack else 0
            if tr["isbus_type"] == 1:
                is_bus, bus_reason = True, "isbus_1"
                folder_stack.append(tr["track_idx"])
            else:
                is_bus = _is_bus_name(tr["name"])
                bus_reason = "bus_name" if is_bus else ""
                if tr["isbus_type"] == 2 and tr["isbus_delta"] < 0:
                    del folder_stack[max(0, len(folder_stack) - abs(tr["isbus_delta"])) :]
            if is_bus:
                bus_cnt += 1

        classified_fx: list[FxSlotClassification] = []
        for fx in tr["fx"]:
            if fx["parmenv_count"] > 0 or fx["programenv_count"] > 0:
                auto_cnt += 1
            tier, tier_name, reason = _classify_fx_tier(
                is_master=is_master,
                is_bus=is_bus,
                bus_reason=bus_reason,
                fx=fx,
            )
            tier_counts[tier] += 1
            classified_fx.append(
                FxSlotClassification(
                    track_name=tr["name"],
                    is_master=is_master,
                    is_bus=is_bus,
                    tier=tier,
                    tier_name=tier_name,
                    reason=reason,
                    keep_in_tier2=(tier != 2),
                    keep_in_tier3=(tier == 1),
                    **{k: (tuple(v) if k == "parmenv_params" else v) for k, v in fx.items()},
                )
            )

        summaries.append(
            TrackSummary(
                is_bus=is_bus,
                bus_reason=bus_reason,
                parent_idx=parent_idx,
                fx_slots=tuple(classified_fx),
                **{k: v for k, v in tr.items() if k != "fx"},
            )
        )

    return StripPlan(
        src_rpp=str(src_path),
        rpp_size_bytes=rpp_size,
        track_count=max(0, len(summaries) - 1),
        bus_track_count=bus_cnt,
        total_fx_count=sum(tier_counts.values()),
        tier1_keep_count=tier_counts[1],
        tier2_bus_master_count=tier_counts[2],
        tier3_inner_static_count=tier_counts[3],
        automated_fx_count=auto_cnt,
        tracks=tuple(summaries),
    )


def validate_rpp_balance(rpp_path: str | Path) -> bool:
    """Verify structural ``<`` / ``>`` block balance on a REAPER ``.rpp`` file."""
    depth, saw_root = 0, False
    with open(rpp_path, "rb") as fh:
        for raw_line in fh:
            s = raw_line.lstrip(b" \t")
            if not s:
                continue
            if s[0] == 60:
                if saw_root and depth == 0:
                    return False
                depth, saw_root = depth + 1, True
            elif s[0] == 62:
                depth -= 1
                if depth < 0:
                    return False
    return saw_root and depth == 0


def _count_parmenv_blocks(rpp_path: Path) -> int:
    with open(rpp_path, "rb") as fh:
        return sum(1 for ln in fh if ln.lstrip(b" \t").startswith(b"<PARMENV"))


def _read_line_indent_eol(fh: Any, start: int, end: int) -> tuple[bytes, bytes, bytes]:
    fh.seek(start)
    raw = fh.read(max(0, end - start))
    indent = raw[: len(raw) - len(raw.lstrip(b" \t"))]
    eol = b"\r\n" if raw.endswith(b"\r\n") else b"\n"
    return raw, indent, eol


def _apply_byte_edits(src_path: Path, out_path: Path, edits: list[tuple[int, int, bytes]]) -> None:
    edits.sort(key=lambda e: (e[0], e[1]))
    for i in range(1, len(edits)):
        if edits[i][0] < edits[i - 1][1]:
            raise ValueError(f"Overlapping RPP byte edits: {edits[i - 1][:2]} vs {edits[i][:2]}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(src_path, "rb") as fin, open(out_path, "wb") as fout:
        cursor = 0
        for start, end, repl in edits:
            if start > cursor:
                fin.seek(cursor)
                rem = start - cursor
                while rem > 0 and (chunk := fin.read(min(1 << 20, rem))):
                    fout.write(chunk)
                    rem -= len(chunk)
            fout.write(repl)
            cursor = end
        fin.seek(cursor)
        while chunk := fin.read(1 << 20):
            fout.write(chunk)


def write_neutral_rpp(
    src_rpp: str | Path,
    out_rpp: str | Path,
    tier: int = 2,
    reset_bus_faders: bool = False,
    *,
    manifest_path: str | Path | None = None,
) -> StripReport:
    """Create a non-destructive neutral-stem ``.rpp`` copy with targeted FX bypassed."""
    if tier not in (2, 3):
        raise ValueError(f"Unsupported strip tier {tier!r}; expected 2 or 3.")

    src_path = Path(src_rpp).expanduser().resolve()
    out_path = Path(out_rpp).expanduser().resolve()
    if out_path == src_path:
        raise ValueError("Refusing to overwrite source .rpp in place; specify a distinct out_rpp.")

    plan = classify_rpp_fx(src_path)
    src_parmenv_count = _count_parmenv_blocks(src_path)

    edits: list[tuple[int, int, bytes]] = []
    kept = bypassed = already_byp = t1_kept = t2_tgt = t3_tgt = 0
    faders_reset: list[FaderResetEntry] = []

    with open(src_path, "rb") as fh:
        default_eol = b"\r\n" if b"\r\n" in fh.read(4096) else b"\n"

        for fx in plan.all_fx():
            if not _is_slot_targeted(fx, tier):
                kept += 1
                t1_kept += int(fx.tier == 1)
                continue
            t2_tgt += int(fx.tier == 2)
            t3_tgt += int(fx.tier == 3)
            if fx.was_bypassed:
                already_byp += 1
                continue

            bypassed += 1
            offline_flag = int(fx.was_offline)
            if fx.bypass_line_start >= 0 and fx.bypass_line_end > fx.bypass_line_start:
                _, indent, eol = _read_line_indent_eol(fh, fx.bypass_line_start, fx.bypass_line_end)
                edits.append(
                    (
                        fx.bypass_line_start,
                        fx.bypass_line_end,
                        indent + f"BYPASS 1 {offline_flag} 0".encode("ascii") + eol,
                    )
                )
            else:
                fh.seek(fx.fx_byte_start)
                fx_head = fh.readline()
                indent = fx_head[: len(fx_head) - len(fx_head.lstrip(b" \t"))]
                eol = b"\r\n" if fx_head.endswith(b"\r\n") else default_eol
                edits.append(
                    (
                        fx.fx_byte_start,
                        fx.fx_byte_start,
                        indent + f"BYPASS 1 {offline_flag} 0".encode("ascii") + eol,
                    )
                )

        if reset_bus_faders:
            for tr in plan.tracks:
                if not tr.is_bus or tr.has_vol_env or abs(tr.vol_db) <= 1e-4:
                    continue
                if not tr.is_master and _FX_RETURN_NAME_RX.search(tr.name):
                    continue
                if tr.volpan_line_start < 0 or tr.volpan_line_end <= tr.volpan_line_start:
                    continue
                raw_ln, indent, eol = _read_line_indent_eol(
                    fh, tr.volpan_line_start, tr.volpan_line_end
                )
                parts = raw_ln.decode("utf-8", errors="replace").strip().split()
                if len(parts) >= 3:
                    parts[1] = "1"
                    edits.append(
                        (
                            tr.volpan_line_start,
                            tr.volpan_line_end,
                            indent + " ".join(parts).encode("ascii") + eol,
                        )
                    )
                    faders_reset.append(FaderResetEntry(tr.track_idx, tr.name, tr.vol_db, 0.0))

    _apply_byte_edits(src_path, out_path, edits)

    balance_ok = validate_rpp_balance(out_path)
    if not balance_ok:
        raise ValueError(f"Output RPP failed structural < / > balance check: {out_path}")

    out_parmenv_count = _count_parmenv_blocks(out_path)
    if out_parmenv_count != src_parmenv_count:
        raise ValueError(
            f"<PARMENV> count mismatch after strip ({out_parmenv_count} != {src_parmenv_count})"
        )

    man_path = (
        Path(manifest_path).expanduser().resolve()
        if manifest_path is not None
        else out_path.with_name(f"{out_path.stem}.strip_manifest.json")
    )
    report = StripReport(
        src_rpp=str(src_path),
        out_rpp=str(out_path),
        manifest_path=str(man_path),
        tier=tier,
        reset_bus_faders=reset_bus_faders,
        total_fx_count=plan.total_fx_count,
        kept_count=kept,
        bypassed_count=bypassed,
        already_bypassed_count=already_byp,
        tier1_kept_count=t1_kept,
        tier2_targeted_count=t2_tgt,
        tier3_targeted_count=t3_tgt,
        parmenv_blocks_preserved=out_parmenv_count,
        faders_reset=tuple(faders_reset),
        rpp_balance_valid=balance_ok,
        plan=plan,
    )
    man_path.parent.mkdir(parents=True, exist_ok=True)
    man_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    return report


# CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neutral_stem_stripper",
        description="Non-destructive 3-Tier REAPER (.rpp) Neutral-Stem Stripper.",
    )
    parser.add_argument("--src", required=True, help="Source REAPER .rpp path (read-only).")
    parser.add_argument(
        "--out", default=None, help="Destination neutral .rpp path (omit to plan only)."
    )
    parser.add_argument(
        "--tier",
        type=int,
        choices=(2, 3),
        default=2,
        help="Strip tier: 2=Master/Bus, 3=+static leaf.",
    )
    parser.add_argument(
        "--reset-bus-faders",
        action="store_true",
        help="Reset unautomated bus/master faders to 0 dB.",
    )
    parser.add_argument("--manifest", default=None, help="Optional manifest JSON output path.")
    parser.add_argument(
        "--json", action="store_true", dest="emit_json", help="Emit compact JSON summary."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.out is None:
        plan = classify_rpp_fx(args.src)
        if args.manifest is not None:
            man_path = Path(args.manifest).expanduser().resolve()
            man_path.parent.mkdir(parents=True, exist_ok=True)
            man_path.write_text(json.dumps(plan.to_dict(), indent=2) + "\n", encoding="utf-8")
        summary = {
            "src_rpp": plan.src_rpp,
            "tracks": plan.track_count,
            "buses": plan.bus_track_count,
            "total_fx": plan.total_fx_count,
            "tier1_keep": plan.tier1_keep_count,
            "tier2_bus_master": plan.tier2_bus_master_count,
            "tier3_inner_static": plan.tier3_inner_static_count,
            "automated_fx": plan.automated_fx_count,
        }
        print(
            json.dumps(summary)
            if args.emit_json
            else (
                f"NeutralStripPlan src={Path(plan.src_rpp).name} tracks={plan.track_count} "
                f"buses={plan.bus_track_count} fx={plan.total_fx_count} "
                f"[T1_keep={plan.tier1_keep_count} (auto={plan.automated_fx_count}), "
                f"T2_bus_master={plan.tier2_bus_master_count}, T3_leaf_static={plan.tier3_inner_static_count}]"
            )
        )
        return 0

    report = write_neutral_rpp(
        args.src,
        args.out,
        tier=args.tier,
        reset_bus_faders=args.reset_bus_faders,
        manifest_path=args.manifest,
    )
    summary = {
        "out_rpp": report.out_rpp,
        "manifest_path": report.manifest_path,
        "tier": report.tier,
        "kept": report.kept_count,
        "bypassed": report.bypassed_count,
        "already_bypassed": report.already_bypassed_count,
        "parmenv_preserved": report.parmenv_blocks_preserved,
        "faders_reset": len(report.faders_reset),
        "balance_valid": report.rpp_balance_valid,
    }
    print(
        json.dumps(summary)
        if args.emit_json
        else (
            f"NeutralStripDone tier={report.tier} out={Path(report.out_rpp).name} "
            f"kept={report.kept_count} bypassed={report.bypassed_count} "
            f"already_byp={report.already_bypassed_count} parmenv_ok={report.parmenv_blocks_preserved} "
            f"faders_reset={len(report.faders_reset)} manifest={report.manifest_path}"
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
