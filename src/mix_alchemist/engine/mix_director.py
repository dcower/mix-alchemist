"""Blind Multimodal Audio-LLM Mix Director: Schema, Neutral Manifest & Safe Compiler.

Pure CPU (`numpy`/`scipy` + `RppIndex` + `patcher.lint_recipe`). Promotes Phase-0 Spike 3:
1. `DIRECTOR_PLAN_SCHEMA` & `validate_director_plan()` for typed audio-LLM plans.
2. `build_blind_manifest()` extracting a 100% neutral RPP topology + FX automation flags
   (including Master `T0` `<MASTERFXLIST`) with zero data leakage.
3. `compile_director_plan_to_ops()` deterministically compiling plans into `patcher.py`
   recipe ops with hard automated artist-FX protection and core-bus scope guard (`0` lint errors).
"""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from reaper_kit.rpp.indexer import RppIndex
from reaper_kit.rpp.linter import infer_core_bus_tracks, lint_recipe
from scipy.signal import butter, sosfiltfilt

_VALID_ACTIONS = frozenset(
    {
        "trim_vol_db",
        "hpf_lpf_band_split",
        "surgical_eq_cut",
        "hf_deharsh_or_shelf",
        "amp_room_hygiene",
        "bus_comp_or_punch",
        "other",
    }
)
_ROLE_KEYS = (
    "kick",
    "snare",
    "oh_cymbals",
    "room",
    "bass_di",
    "bass_amp",
    "rhythm_gtr",
    "lead_solo",
    "synth_pad",
    "fx_amb",
)


def _arr_obj(req: list[str], props: dict[str, Any]) -> dict[str, Any]:
    return {"type": "array", "items": {"type": "object", "required": req, "properties": props}}


DIRECTOR_PLAN_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Blind Audio-LLM Mix Director Plan",
    "type": "object",
    "required": [
        "listening_summary",
        "fx_bypasses",
        "polarity_flips",
        "semantic_roles",
        "cross_stem_unmasking_edges",
        "spatial_depth_sends",
        "problem_stems_and_surgical_fixes",
        "dynamic_arc_notes",
    ],
    "properties": {
        "listening_summary": {
            "type": "object",
            "required": ["mix_vs_ref", "solo_stem_findings"],
            "properties": {
                "mix_vs_ref": {"type": "string"},
                "solo_stem_findings": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                },
            },
        },
        "fx_bypasses": _arr_obj(
            ["track", "fx", "fx_name", "reason"],
            {
                "track": {"type": "integer"},
                "fx": {"type": "integer"},
                "fx_name": {"type": "string"},
                "reason": {"type": "string"},
            },
        ),
        "polarity_flips": _arr_obj(
            ["track", "track_name", "reason"],
            {
                "track": {"type": "integer"},
                "track_name": {"type": "string"},
                "reason": {"type": "string"},
            },
        ),
        "semantic_roles": {
            "type": "object",
            "required": list(_ROLE_KEYS),
            "properties": {k: {"type": "array", "items": {"type": "integer"}} for k in _ROLE_KEYS},
        },
        "cross_stem_unmasking_edges": _arr_obj(
            ["src_track", "dst_track", "band_hz", "mode", "reason"],
            {
                "src_track": {"type": "integer"},
                "dst_track": {"type": "integer"},
                "band_hz": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                },
                "mode": {"type": "string", "enum": ["full", "mid_only"]},
                "reason": {"type": "string"},
            },
        ),
        "spatial_depth_sends": _arr_obj(
            ["track", "aux", "intent"],
            {
                "track": {"type": "integer"},
                "aux": {"type": "string", "enum": ["room", "hall"]},
                "intent": {"type": "string"},
            },
        ),
        "problem_stems_and_surgical_fixes": _arr_obj(
            ["track", "issue", "action", "params"],
            {
                "track": {"type": "integer"},
                "issue": {"type": "string"},
                "action": {"type": "string", "enum": sorted(_VALID_ACTIONS)},
                "params": {"type": "object"},
            },
        ),
        "dynamic_arc_notes": {
            "type": "object",
            "required": ["recommended_section_rides"],
            "properties": {
                "recommended_section_rides": _arr_obj(
                    ["section", "tracks", "intent"],
                    {
                        "section": {"type": "string"},
                        "tracks": {"type": "array", "items": {"type": "integer"}},
                        "intent": {"type": "string"},
                    },
                )
            },
        },
    },
}


def validate_director_plan(plan: Mapping[str, Any]) -> list[str]:
    """Validate a Director plan dict against `DIRECTOR_PLAN_SCHEMA`; returns error strings."""
    if not isinstance(plan, Mapping):
        return ["plan must be a mapping/object"]
    errs = [
        f"missing required top-level key: {k}"
        for k in DIRECTOR_PLAN_SCHEMA["required"]
        if k not in plan
    ]
    ls = plan.get("listening_summary")
    if isinstance(ls, Mapping):
        errs.extend(
            f"listening_summary missing {k}"
            for k in ("mix_vs_ref", "solo_stem_findings")
            if k not in ls
        )
    for i, b in enumerate(plan.get("fx_bypasses", ())):
        if not isinstance(b, Mapping) or not {"track", "fx", "fx_name", "reason"}.issubset(b):
            errs.append(f"fx_bypasses[{i}] missing required fields")
    for i, e in enumerate(plan.get("cross_stem_unmasking_edges", ())):
        if not isinstance(e, Mapping) or not {
            "src_track",
            "dst_track",
            "band_hz",
            "mode",
            "reason",
        }.issubset(e):
            errs.append(f"cross_stem_unmasking_edges[{i}] missing required fields")
        elif e.get("mode") not in ("full", "mid_only") or len(e.get("band_hz", ())) != 2:
            errs.append(f"cross_stem_unmasking_edges[{i}] invalid mode or band_hz")
    for i, s in enumerate(plan.get("spatial_depth_sends", ())):
        if not isinstance(s, Mapping) or not {"track", "aux", "intent"}.issubset(s):
            errs.append(f"spatial_depth_sends[{i}] missing required fields")
        elif s.get("aux") not in ("room", "hall"):
            errs.append(f"spatial_depth_sends[{i}] invalid aux: {s.get('aux')!r}")
    for i, f in enumerate(plan.get("problem_stems_and_surgical_fixes", ())):
        if not isinstance(f, Mapping) or not {"track", "issue", "action", "params"}.issubset(f):
            errs.append(f"problem_stems_and_surgical_fixes[{i}] missing required fields")
        elif f.get("action") not in _VALID_ACTIONS:
            errs.append(
                f"problem_stems_and_surgical_fixes[{i}] invalid action: {f.get('action')!r}"
            )
    return errs


def _db(x: float, floor: float = -120.0) -> float:
    return floor if x <= 1e-12 else round(float(20.0 * math.log10(x)), 2)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float | None:
    a64, b64 = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    n = min(len(a64), len(b64))
    if n < 128:
        return None
    a64, b64 = a64[:n] - np.mean(a64[:n]), b64[:n] - np.mean(b64[:n])
    denom = float(np.sqrt(np.dot(a64, a64) * np.dot(b64, b64)))
    return None if denom < 1e-12 else round(float(np.dot(a64, b64) / denom), 3)


def analyze_stereo_window(x: np.ndarray, sr: int = 44100) -> dict[str, Any]:
    """Compute generic, neutral per-window stereo DSP statistics (pure CPU)."""
    arr = np.asarray(x, dtype=np.float64)
    arr = np.stack([arr, arr], axis=1) if arr.ndim == 1 else arr[:, :2]
    left, right = arr[:, 0], arr[:, 1]
    rms_all = float(np.sqrt(np.mean(arr**2)))
    rms_l, rms_r = float(np.sqrt(np.mean(left**2))), float(np.sqrt(np.mean(right**2)))
    peak, peak_l, peak_r = (
        float(np.max(np.abs(arr))),
        float(np.max(np.abs(left))),
        float(np.max(np.abs(right))),
    )
    rms_db, peak_db, nyq = _db(rms_all), _db(peak), 0.5 * sr
    bands = {
        "sub_lt150hz": (None, 150.0),
        "lowmid_150_600hz": (150.0, 600.0),
        "mid_600_2khz": (600.0, 2000.0),
        "pres_2k_6khz": (2000.0, 6000.0),
        "hf_gt6khz": (6000.0, None),
    }
    rel_bands, sub_corr = {}, None
    if rms_all > 1e-7 and len(arr) >= 64:
        for bname, (lo, hi) in bands.items():
            sos = (
                butter(4, min(float(hi) / nyq, 0.99), btype="low", output="sos")
                if lo is None
                else butter(4, max(float(lo) / nyq, 1e-4), btype="high", output="sos")
                if hi is None
                else butter(
                    4, [max(lo / nyq, 1e-4), min(hi / nyq, 0.99)], btype="band", output="sos"
                )
            )
            bx = sosfiltfilt(sos, arr, axis=0)
            rel_bands[f"{bname}_rel_db"] = round(_db(float(np.sqrt(np.mean(bx**2)))) - rms_db, 2)
            if bname == "sub_lt150hz":
                sub_corr = _safe_corr(bx[:, 0], bx[:, 1])
    else:
        rel_bands = {f"{b}_rel_db": -120.0 for b in bands}
    return {
        "rms_dbfs": rms_db,
        "peak_dbfs": peak_db,
        "crest_db": round(peak_db - rms_db, 2) if rms_db > -110.0 else 0.0,
        "lr_rms_delta_db": round(_db(rms_l) - _db(rms_r), 2)
        if (rms_l > 1e-9 or rms_r > 1e-9)
        else 0.0,
        "lr_peak_delta_db": round(_db(peak_l) - _db(peak_r), 2)
        if (peak_l > 1e-9 or peak_r > 1e-9)
        else 0.0,
        "stereo_corr": _safe_corr(left, right),
        "sub_corr_lt150hz": sub_corr,
        "sample_clips_ge_0995": int(np.sum(np.abs(arr) >= 0.995)),
        "sharp_step_jumps_gt_035": int(np.sum(np.abs(np.diff(arr, axis=0)) > 0.35)),
        **rel_bands,
    }


def _extract_iphase_map(raw: bytes, tracks: list[dict[str, Any]]) -> dict[int, int]:
    out: dict[int, int] = {}
    for tr in tracks:
        bs, be = tr.get("byte_start"), tr.get("byte_end")
        m = (
            re.search(rb"\bIPHASE\s+(\d+)", raw[bs : min(be, bs + 4096)])
            if (bs is not None and be is not None and be > bs)
            else None
        )
        out[int(tr["idx"])] = int(m.group(1)) if m else 0
    return out


def build_blind_manifest(
    rpp_path: str | Path,
    *,
    song_name: str | None = None,
    frozen_manifest: Mapping[str, Any] | None = None,
    include_master_fx: bool = True,
    extra_sections: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract a 100% neutral, zero-leakage RPP track/FX/send manifest for Audio-LLM Direction."""
    path = Path(rpp_path)
    raw = path.read_bytes()
    with RppIndex(path) as idx:
        track_map = {int(t["idx"]): t for t in idx.get_tracks()}
        all_fx, all_sends = idx.get_fx(), idx.get_sends()
        all_envs, all_pmods = idx.get_all_envelopes(active_only=False), idx.get_param_mods()
        if song_name:
            song = idx.find_song(song_name)
            song_start, song_end = float(song["start_s"]), float(song["end_s"])
            items = idx.get_items_in_range(song_start, song_end, unmuted_only=False)
        else:
            items = idx.get_items_in_range(0.0, 1e9, unmuted_only=False)
            song_start = min((float(it.get("pos_s", 0.0)) for it in items), default=0.0)
            song_end = max(
                (float(it.get("pos_s", 0.0)) + float(it.get("len_s", 0.0)) for it in items),
                default=0.0,
            )

    item_counts: dict[int, int] = {}
    for it in items:
        item_counts[int(it["track_idx"])] = item_counts.get(int(it["track_idx"]), 0) + 1
    fx_env_map: dict[int, list[str]] = {}
    for env in all_envs:
        if (fid := env.get("fx_id")) is not None and int(env.get("point_count") or 0) > 0:
            fx_env_map.setdefault(int(fid), []).append(
                f"{env.get('env_type')}:{env.get('param_name') or env.get('param_idx')}({env.get('point_count')}pts)"
            )
    fx_pmod_map: dict[int, list[str]] = {}
    for pm in all_pmods:
        if (fid := pm.get("fx_id")) is not None and (
            pm.get("lfo_enabled") or pm.get("audioctl_enabled")
        ):
            fx_pmod_map.setdefault(int(fid), []).append(
                f"PARAMMOD:{pm.get('param_name') or pm.get('param_idx')}"
            )

    frozen_tracks, track_to_stem = set(), {}
    for sid, sinfo in (frozen_manifest or {}).get("stems", {}).items():
        if sinfo.get("target_bus"):
            frozen_tracks.add(int(sinfo["target_bus"]))
        for dt in sinfo.get("direct_tracks", ()):
            frozen_tracks.add(int(dt))
            track_to_stem[int(dt)] = str(sid)

    relevant: set[int] = {0} | set(item_counts) | frozen_tracks
    changed = True
    while changed:
        changed = False
        for tid in list(relevant):
            tr = track_map.get(tid)
            if tr and tr.get("parent_idx") is not None and int(tr["parent_idx"]) not in relevant:
                relevant.add(int(tr["parent_idx"]))
                changed = True
        for s in all_sends:
            if int(s["src_idx"]) in relevant and int(s["dst_idx"]) not in relevant:
                relevant.add(int(s["dst_idx"]))
                changed = True

    iphase_map = _extract_iphase_map(raw, [track_map[t] for t in relevant if t in track_map])
    fx_by_track: dict[int, list[dict[str, Any]]] = {}
    for fx in all_fx:
        if (tidx := int(fx["track_idx"])) not in relevant:
            continue
        fid = int(fx["id"])
        reasons = (
            (["WET_ENV"] if fx.get("has_wet_env") else [])
            + (["BYPASS_ENV"] if fx.get("has_bypass_env") else [])
            + fx_env_map.get(fid, [])
            + fx_pmod_map.get(fid, [])
        )
        bs, be = fx.get("byte_start"), fx.get("byte_end")
        if bs is not None and be is not None and be > bs:
            chunk = raw[bs:be]
            if b"<PROGRAMENV" in chunk:
                reasons.append("PROGRAMENV")
            if b"<PARMENV" in chunk and not any("PARMENV" in r for r in reasons):
                reasons.append("PARMENV_RAW")
        entry: dict[str, Any] = {
            "slot": int(fx["slot_idx"]) + 1,
            "name": fx.get("name") or "",
            "has_automation": bool(reasons),
        }
        if fx.get("bypassed"):
            entry["bypassed"] = True
        if fx.get("custom_name") and fx["custom_name"] != fx.get("name"):
            entry["custom_name"] = fx["custom_name"]
        if fx.get("preset_name"):
            entry["preset_name"] = fx["preset_name"]
        if reasons:
            entry["automation_tags"] = reasons[:4]
        fx_by_track.setdefault(tidx, []).append(entry)

    sends_by_src: dict[int, list[dict[str, Any]]] = {}
    for s in all_sends:
        src, dst = int(s["src_idx"]), int(s["dst_idx"])
        if src in relevant and dst in relevant and not s.get("muted"):
            sends_by_src.setdefault(src, []).append(
                {"dst": dst, "db": round(float(s["vol_db"]), 2), "ch": int(s["dst_chan"])}
            )

    audible = {0} | {
        tid
        for tid in relevant
        if (tr := track_map.get(tid)) and not (tr.get("muted") or tr.get("effective_muted"))
    }
    for tid in list(audible):
        cur = track_map.get(tid)
        while cur and cur.get("parent_idx") is not None:
            audible.add(int(cur["parent_idx"]))
            cur = track_map.get(int(cur["parent_idx"]))

    tracks_out: list[dict[str, Any]] = []
    if include_master_fx and 0 not in track_map:
        m_obj: dict[str, Any] = {"idx": 0, "name": "Master", "parent": None, "bus": True}
        if fx_by_track.get(0):
            m_obj["fx"] = sorted(fx_by_track[0], key=lambda x: x["slot"])
        tracks_out.append(m_obj)

    for tid in sorted(audible):
        if not (tr := track_map.get(tid)):
            continue
        t_obj: dict[str, Any] = {
            "idx": tid,
            "name": tr.get("name") or ("Master" if tid == 0 else ""),
            "parent": tr.get("parent_idx"),
        }
        if tr.get("isbus_type") == 1:
            t_obj["bus"] = True
        if abs(vdb := round(float(tr.get("vol_db") or 0.0), 2)) > 0.01:
            t_obj["vol_db"] = vdb
        if abs(pan := round(float(tr.get("pan") or 0.0), 3)) > 0.005:
            t_obj["pan"] = pan
        if iphase_map.get(tid, 0) != 0:
            t_obj["iphase"] = 1
        if item_counts.get(tid, 0) > 0:
            t_obj["items"] = int(item_counts[tid])
        if tid in track_to_stem:
            t_obj["stem"] = track_to_stem[tid]
        if active_sends := [s for s in sends_by_src.get(tid, ()) if s["dst"] in audible]:
            t_obj["sends"] = active_sends
        if fxs := sorted(fx_by_track.get(tid, ()), key=lambda x: x["slot"]):
            t_obj["fx"] = fxs
        tracks_out.append(t_obj)

    manifest: dict[str, Any] = {
        "session_metadata": {
            "song_duration_s": round(max(0.0, song_end - song_start), 2),
            "fx_slot_indexing": "1-indexed (REAPER / patcher.py)",
            "defaults_omitted": "vol_db=0, pan=0, iphase=0, bypassed=false, bus=false, items=0",
            "tracks_count": len(tracks_out),
        },
        "rpp_tracks": tracks_out,
    }
    if extra_sections:
        manifest.update(extra_sections)
    return manifest


def infer_core_bus_tracks_from_manifest(
    manifest: Mapping[str, Any], *, rpp_path: str | Path | None = None
) -> frozenset[int]:
    """Infer core mix-bus tracks generically from RPP or manifest topology."""
    if rpp_path is not None:
        src = Path(rpp_path)
        with RppIndex(src) as idx:
            return infer_core_bus_tracks(idx, {int(t["idx"]): t for t in idx.get_tracks()})
    raw_tracks = manifest.get("rpp_tracks") or manifest.get("tracks") or ()
    tmap_m = {
        int(t.get("idx", t.get("track_idx", -1))): t
        for t in raw_tracks
        if t.get("idx", t.get("track_idx")) is not None
    }
    buses: set[int] = {0}
    for tid, tr in tmap_m.items():
        if tid < 0:
            continue
        if tr.get("bus"):
            buses.add(tid)
        if tr.get("parent") is not None and int(tr["parent"]) in tmap_m and int(tr["parent"]) > 0:
            buses.add(int(tr["parent"]))
        buses.update(
            int(s["dst"])
            for s in tr.get("sends", ())
            if int(s.get("dst", 0)) in tmap_m and int(s.get("dst", 0)) > 0
        )
    return frozenset(buses)


def compile_director_plan_to_ops(
    plan: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    enforce_core_bus_scope: bool = True,
    core_bus_tracks: Collection[int] | None = None,
    rpp_path: str | Path | None = None,
    spatial_jsfx: str = "alchemist/prog_room_depth",
    iteration: str = "director_compiled",
    label: str = "Audio-LLM Director Compiled Recipe",
    discrete_only: bool = False,
    max_bypasses: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile a typed Director plan into `patcher.py` recipe ops with strict safety guards."""
    raw_tracks = manifest.get("rpp_tracks") or manifest.get("tracks") or ()
    track_map = {
        int(t.get("idx", t.get("track_idx", -1))): t
        for t in raw_tracks
        if t.get("idx", t.get("track_idx")) is not None
    }
    effective_core = (
        frozenset(int(x) for x in core_bus_tracks)
        if core_bus_tracks is not None
        else infer_core_bus_tracks_from_manifest(manifest, rpp_path=rpp_path)
    )
    ops, blocked_auto, filtered_non_core = [], [], []
    added_sc = {
        (int(t.get("idx", t.get("track_idx", 0))), int(s["dst"]))
        for t in raw_tracks
        for s in t.get("sends", ())
        if int(s.get("ch", 0)) >= 2
    }
    byp_cap = (16 if max_bypasses is None else int(max_bypasses)) if discrete_only else max_bypasses
    for b in plan.get("fx_bypasses", ()):
        tidx, slot = int(b["track"]), int(b["fx"])
        fx_match = next(
            (
                f
                for f in track_map.get(tidx, {}).get("fx", ())
                if int(f.get("slot", int(f.get("idx", -2)) + 1)) == slot
            ),
            None,
        )
        if fx_match and fx_match.get("has_automation"):
            blocked_auto.append({"track": tidx, "fx": slot, "name": fx_match.get("name", "")})
        elif enforce_core_bus_scope and tidx not in effective_core:
            filtered_non_core.append({"track": tidx, "fx": slot, "name": b.get("fx_name", "")})
        elif discrete_only:
            if (
                not fx_match
                or fx_match.get("bypassed")
                or (byp_cap is not None and len(ops) >= byp_cap)
            ):
                continue
            req_toks = {
                w
                for w in re.findall(r"[a-z0-9]+", str(b.get("fx_name", "")).lower())
                if len(w) >= 3 and w not in ("vst", "vst3", "cockos")
            }
            if req_toks and not any(
                tok in str(fx_match.get("name", "")).lower() for tok in req_toks
            ):
                continue
            ops.append(
                {
                    "op": "set_fx_bypass",
                    "track": tidx,
                    "fx": f"#{slot}",
                    "bypassed": True,
                    "optional": True,
                    "note": str(b.get("reason", ""))[:140],
                }
            )
        else:
            ops.append(
                {
                    "op": "set_fx_bypass",
                    "track": tidx,
                    "fx": f"#{slot}",
                    "bypassed": True,
                    "note": str(b.get("reason", ""))[:140],
                }
            )
    for pf in plan.get("polarity_flips", ()):
        tidx = int(pf["track"])
        if discrete_only and track_map and tidx not in track_map:
            continue
        ops.append(
            {
                "op": "set_track_phase",
                "track": tidx,
                "inverted": int(track_map.get(tidx, {}).get("iphase", 0)) == 0,
                "note": str(pf.get("reason", ""))[:140],
            }
        )
    if discrete_only:
        topo = {
            k: (dict(plan.get(k) or {}) if k == "semantic_roles" else list(plan.get(k) or ()))
            for k in ("semantic_roles", "cross_stem_unmasking_edges", "spatial_depth_sends")
        }
        return {"iteration": iteration, "label": label, "ops": ops}, {
            "op_count": len(ops),
            "discrete_only": True,
            "core_bus_tracks": sorted(effective_core),
            "blocked_automated_fx": blocked_auto,
            "filtered_non_core_bypasses": filtered_non_core,
            "topology": topo,
            "schema_errors": validate_director_plan(plan),
        }

    for edge in plan.get("cross_stem_unmasking_edges", ()):
        src, dst = int(edge["src_track"]), int(edge["dst_track"])
        lo, hi, mode = (
            float(edge["band_hz"][0]),
            float(edge["band_hz"][1]),
            str(edge.get("mode", "full")),
        )
        if (src, dst) not in added_sc:
            ops.append(
                {
                    "op": "add_send",
                    "track": dst,
                    "src_track": src,
                    "vol_db": 0.0,
                    "mode": 3,
                    "src_chan": 0,
                    "dst_chan": 2,
                    "note": f"Sidechain T{src}->T{dst} ({lo:.0f}-{hi:.0f}Hz {mode})",
                }
            )
            added_sc.add((src, dst))
        if hi <= 220.0:
            ops.append(
                {
                    "op": "insert_jsfx",
                    "track": dst,
                    "js_path": "alchemist/sub_pocket_sc",
                    "sliders": [hi, -20.0, 2.0, 0.8, 14.0, 0, 1 if mode == "full" else 0],
                    "custom_name": f"Director SC T{src}->T{dst} <{hi:.0f}Hz",
                }
            )
        else:
            ops.append(
                {
                    "op": "insert_jsfx",
                    "track": dst,
                    "js_path": "alchemist/bark_unmask_eq",
                    "sliders": [
                        lo,
                        hi,
                        3.0,
                        70,
                        2.0,
                        3,
                        20,
                        100 if mode == "mid_only" else 0,
                        90,
                        -44,
                        100,
                    ],
                    "custom_name": f"Director Bark SC T{src}->T{dst} {lo:.0f}-{hi:.0f}Hz",
                }
            )

    for sp in plan.get("spatial_depth_sends", ()):
        tidx, aux = int(sp["track"]), str(sp.get("aux", "room"))
        sliders = (
            (
                [26.0, 1.85, 5800.0, 200.0, 1.2, -10.0]
                if aux == "hall"
                else [18.0, 0.72, 5200.0, 220.0, 1.05, -8.0]
            )
            if spatial_jsfx == "alchemist/fdn_depth"
            else (
                [22.0, 0.65, 340, 5800, 9.0, 6.0, 95, 0.50]
                if aux == "hall"
                else [18.0, 0.45, 320, 5200, 7.0, 5.0, 95, 0.45]
            )
        )
        ops.append(
            {
                "op": "insert_jsfx",
                "track": tidx,
                "js_path": spatial_jsfx,
                "sliders": sliders,
                "custom_name": f"Director 3D {aux.title()} Depth (T{tidx})",
            }
        )

    vol_deltas: dict[int, float] = {}
    eq_pairs = (
        ("freq_hz", "gain_db", "bw_oct"),
        ("secondary_freq_hz", "secondary_gain_db", "bw_oct"),
        ("deharsh_freq_hz", "deharsh_gain_db", "bw_oct"),
        ("sub_boost_hz", "sub_boost_db", None),
        ("mud_cut_hz", "mud_cut_db", None),
        ("box_cut_hz", "box_cut_db", None),
        ("lowmid_cut_hz", "lowmid_cut_db", None),
        ("click_boost_hz", "click_boost_db", None),
        ("crack_boost_hz", "crack_boost_db", None),
        ("attack_boost_hz", "attack_boost_db", None),
        ("presence_boost_hz", "presence_boost_db", None),
    )
    for fix in plan.get("problem_stems_and_surgical_fixes", ()):
        tidx, action, params = (
            int(fix["track"]),
            str(fix.get("action", "")),
            fix.get("params") or {},
        )
        if "delta_db" in params:
            vol_deltas[tidx] = vol_deltas.get(tidx, 0.0) + float(params["delta_db"])
        if action == "hpf_lpf_band_split":
            hpf, lpf = float(params.get("hpf_hz", 20.0)), float(params.get("lpf_hz", 20000.0))
            ops.append(
                {
                    "op": "insert_jsfx",
                    "track": tidx,
                    "js_path": "alchemist/clean_hpflpf",
                    "sliders": [hpf, lpf, 0],
                    "custom_name": f"Director BandSplit {hpf:.0f}-{lpf:.0f}Hz (T{tidx})",
                }
            )
        elif action == "hf_deharsh_or_shelf":
            ops.append(
                {
                    "op": "insert_jsfx",
                    "track": tidx,
                    "js_path": "alchemist/tonal_fizz_suppressor",
                    "sliders": [
                        1200,
                        6500,
                        float(params.get("deharsh_freq_hz", 4500)),
                        float(params.get("hf_shelf_hz", 8500)),
                        22,
                        20,
                        70,
                        70,
                        95,
                        -34,
                        100,
                    ],
                    "custom_name": f"Director HF De-Harsh (T{tidx})",
                }
            )
        elif action == "other" and "mono_below_hz" in params:
            hz = float(params["mono_below_hz"])
            ops.append(
                {
                    "op": "insert_jsfx",
                    "track": tidx,
                    "js_path": "alchemist/elliptical_ms_eq",
                    "sliders": [hz, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100, 0],
                    "custom_name": f"Director <{hz:.0f}Hz Sub-Mono (T{tidx})",
                }
            )
        bands = (
            [{"type": "hpf", "freq_hz": float(params["hpf_hz"]), "gain_db": 0.0, "bw_oct": 1.0}]
            if ("hpf_hz" in params and action != "hpf_lpf_band_split")
            else []
        )
        bands += [
            {
                "type": "band",
                "freq_hz": float(params[fk]),
                "gain_db": float(params[gk]),
                "bw_oct": float(params.get(bk, 0.9)) if bk else 0.9,
            }
            for fk, gk, bk in eq_pairs
            if fk in params and gk in params
        ]
        bands += [
            {
                "type": "highshelf",
                "freq_hz": float(params[sfk]),
                "gain_db": float(params[sgk]),
                "bw_oct": 1.0,
            }
            for sfk, sgk in (("hf_shelf_hz", "hf_shelf_db"), ("air_shelf_hz", "air_shelf_db"))
            if sfk in params and sgk in params
        ]
        if "lpf_hz" in params and action != "hpf_lpf_band_split":
            bands.append(
                {"type": "lpf", "freq_hz": float(params["lpf_hz"]), "gain_db": 0.0, "bw_oct": 1.0}
            )
        if bands:
            ops.append(
                {
                    "op": "insert_reaeq",
                    "track": tidx,
                    "bands": bands,
                    "custom_name": f"Director Surgical EQ (T{tidx})",
                }
            )

    for tidx, delta in sorted(vol_deltas.items()):
        orig_vol = float(track_map.get(tidx, {}).get("vol_db", 0.0))
        ops.append(
            {
                "op": "set_track_vol",
                "track": tidx,
                "vol_db": round(max(-18.0, min(11.5, orig_vol + delta)), 2),
                "note": f"Director trim {delta:+.2f} dB from {orig_vol:+.2f} dB",
            }
        )

    recipe = {"iteration": iteration, "label": label, "ops": ops}
    report = {
        "op_count": len(ops),
        "core_bus_tracks": sorted(effective_core),
        "blocked_automated_fx": blocked_auto,
        "filtered_non_core_bypasses": filtered_non_core,
        "schema_errors": validate_director_plan(plan),
    }
    return recipe, report


def lint_compiled_recipe(recipe: Mapping[str, Any], src_rpp: str | Path) -> dict[str, Any]:
    """Run `patcher.lint_recipe()` in-process on a compiled Director recipe."""
    return lint_recipe(dict(recipe), src_rpp=Path(src_rpp))
