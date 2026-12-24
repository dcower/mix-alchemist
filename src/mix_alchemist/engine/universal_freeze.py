#!/usr/bin/env python3
"""Song-agnostic DAG min-cut auto-freezer for ANY arbitrary REAPER `.rpp` project."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import soundfile as sf
from reaper_kit.render import renderer as hfm
from reaper_kit.rpp.indexer import RppIndex
from reaper_kit.rpp.indexer import split_rpp_tokens as _split_rpp_tokens
from reaper_kit.rpp.patcher import RppPatcher, validate_rpp_balance
from reaper_kit.stems.freeze_plan import AutoDagPartitionStrategy
from scipy import signal

from mix_alchemist.engine.dsp_utils import (
    compute_fast_true_peak_dbtp,
    ensure_stereo_f32,
    measure_lufs,
)
from mix_alchemist.engine.reaper_plugin_adapter import build_alchemist_plugin_registry

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class TapEdge:
    src_track: int
    mode: int = 0
    src_chan: int = 0
    vol_db: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "src_track": self.src_track,
            "mode": self.mode,
            "src_chan": self.src_chan,
            "vol_db": round(self.vol_db, 4),
        }


@dataclass
class FreezeStemTap:
    stem_id: str
    target_bus: int
    dst_chan: int
    taps: list[TapEdge]
    direct_tracks: list[int]
    dep_tracks: list[int]
    fingerprint_sha256: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "stem_id": self.stem_id,
            "target_bus": self.target_bus,
            "dst_chan": self.dst_chan,
            "taps": [t.to_dict() for t in self.taps],
            "direct_tracks": list(self.direct_tracks),
            "dep_tracks": list(self.dep_tracks),
            "fingerprint_sha256": self.fingerprint_sha256,
            "notes": self.notes,
        }


@dataclass
class FreezePlan:
    rpp_path: Path
    start_s: float
    end_s: float
    sr: int
    audible_tracks: list[int]
    freeze_upstream: list[int]
    live_buses: list[int]
    stems: list[FreezeStemTap]
    dirty_reasons: dict[int, list[str]] = field(default_factory=dict)
    master_non_emulatable_fx: list[str] = field(default_factory=list)
    unmapped_tracks: list[int] = field(default_factory=list)
    double_counted_tracks: list[int] = field(default_factory=list)
    plan_sha256: str = ""

    @property
    def duration_s(self) -> float:
        return max(0.0, float(self.end_s) - float(self.start_s))

    def to_dict(self) -> dict[str, Any]:
        return {
            "rpp_path": str(self.rpp_path),
            "start_s": round(self.start_s, 6),
            "end_s": round(self.end_s, 6),
            "duration_s": round(self.duration_s, 6),
            "sr": self.sr,
            "audible_count": len(self.audible_tracks),
            "freeze_upstream_count": len(self.freeze_upstream),
            "live_bus_count": len(self.live_buses),
            "stem_count": len(self.stems),
            "live_buses": list(self.live_buses),
            "freeze_upstream": list(self.freeze_upstream),
            "stems": [s.to_dict() for s in self.stems],
            "dirty_reasons": {str(k): v for k, v in sorted(self.dirty_reasons.items())},
            "master_non_emulatable_fx": list(self.master_non_emulatable_fx),
            "unmapped_tracks": list(self.unmapped_tracks),
            "double_counted_tracks": list(self.double_counted_tracks),
            "plan_sha256": self.plan_sha256,
        }


def _slugify(name: str, fallback: str = "stem") -> str:
    return re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")[:36] or fallback


def _new_guid() -> str:
    return "{" + str(uuid.uuid4()).upper() + "}"


def is_fx_emulatable(
    fx: dict[str, Any], fx_envs: Sequence[dict[str, Any]] = ()
) -> tuple[bool, str]:
    """Return `(emulatable, reason)` matching `headless_frozen_mix` native DSP support exactly."""
    if fx.get("offline"):
        return True, "offline"
    if not fx.get("is_active") and not fx.get("has_bypass_env"):
        return True, "inactive"
    ptype, name = str(fx.get("plugin_type") or "").upper(), str(fx.get("name") or "")
    name_lo = name.lower()
    pidxs = [
        str(e.get("param_idx") or "").split(":", 1)[0]
        for e in fx_envs
        if not str(e.get("param_idx") or "").endswith((":wet", ":bypass"))
    ]
    if ptype == "JS":
        jp = str(fx.get("js_path") or "").strip()
        if jp == "utility/volume":
            return True, "utility_volume"
        try:
            hfm.resolve_jsfx(jp)
            pins = hfm.jsfx_in_pins(jp)
        except (FileNotFoundError, OSError, ValueError) as exc:
            _LOG.debug("Unresolved JSFX %s during freeze planning: %s", jp, exc)
            return False, f"unresolved_jsfx:{jp}"
        return (True, "jsfx") if pins > 0 else (False, f"generator_jsfx:{jp}")
    if ptype == "VST" and "reaeq" in name_lo and "reaxcomp" not in name_lo:
        return (
            (False, "reaeq_gain_env")
            if any(p.isdigit() and (int(p) % 3) == 1 for p in pidxs)
            else (True, "reaeq")
        )
    if ptype == "VST" and "reacomp" in name_lo and "reaxcomp" not in name_lo:
        return (False, "reacomp_param_env") if pidxs else (True, "reacomp")
    return False, f"non_emulatable_fx:{ptype}:{name}"


def _group_fx_envs(envs: Sequence[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    out: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for e in envs:
        if e.get("fx_id") is not None:
            out[int(e["fx_id"])].append(e)
    return out


def _detect_song_bounds(idx: RppIndex) -> tuple[float, float]:
    tmap = idx.get_track_map()
    if aud := [
        it
        for it in idx.get_items_in_range(0.0, 1e12, unmuted_only=True)
        if (t := tmap.get(it["track_idx"])) and not t["effective_muted"]
    ]:
        if (s1 := max(float(it["end_s"]) for it in aud)) > (
            s0 := min(float(it["pos_s"]) for it in aud)
        ):
            return s0, s1
    if len(rr := str(idx.get_meta().get("render_range", "")).split()) >= 3 and float(rr[2]) > float(
        rr[1]
    ):
        return float(rr[1]), float(rr[2])
    if regs := [r for r in idx.get_regions() if float(r["end_s"]) > float(r["start_s"])]:
        return min(float(r["start_s"]) for r in regs), max(float(r["end_s"]) for r in regs)
    raise ValueError(
        "Cannot auto-detect song bounds: no audible items, render range, or regions found."
    )


def _items_require_freeze(items: Sequence[dict[str, Any]]) -> str | None:
    if not items:
        return None
    if len(items) > 1:
        return f"multi_items:{len(items)}"
    it = items[0]
    if str(it.get("active_type") or "").upper() != "WAVE":
        return f"non_wave_item:{it.get('active_type')}"
    if int(it.get("sm_count") or 0) > 0:
        return "stretch_markers"
    if (
        abs(float(it.get("playrate") or 1.0) - 1.0) > 1e-4
        or abs(float(it.get("pitch_st") or 0.0)) > 1e-4
    ):
        return "rate_or_pitch"
    if float(it.get("fadein_s") or 0.0) > 1e-5 or float(it.get("fadeout_s") or 0.0) > 1e-5:
        return "item_fades"
    return (
        "item_gain"
        if (
            abs(float(it.get("vol_db") or 0.0)) > 1e-3
            or abs(float(it.get("take_vol_db") or 0.0)) > 1e-3
        )
        else None
    )


def _compute_stem_sha256(
    rpp_path: Path,
    stem_id: str,
    taps: Sequence[TapEdge],
    dep_tracks: Sequence[int],
    tmap: dict[int, dict[str, Any]],
    items_by_track: dict[int, list[dict[str, Any]]],
    start_s: float,
    end_s: float,
) -> str:
    h = hashlib.sha256(f"{stem_id}|{start_s:.6f}|{end_s:.6f}|".encode("utf-8"))
    for tp in taps:
        h.update(f"tap:{tp.src_track}:{tp.mode}:{tp.src_chan}:{tp.vol_db:.4f}|".encode("utf-8"))
    media: set[str] = set()
    with open(rpp_path, "rb") as f:
        for ti in sorted(dep_tracks):
            if (tr := tmap.get(ti)) is None:
                continue
            h.update(f"T{ti}:".encode("ascii"))
            f.seek(int(tr["byte_start"]))
            h.update(f.read(max(0, int(tr["byte_end"]) - int(tr["byte_start"]))))
            media.update(
                str(it["active_file"]) for it in items_by_track.get(ti, []) if it.get("active_file")
            )
    for mf in sorted(media):
        mp = Path(mf) if Path(mf).is_absolute() else (rpp_path.parent / mf)
        try:
            st = os.stat(mp)
            h.update(f"M:{mf}:{st.st_size}:{st.st_mtime_ns}|".encode("utf-8"))
        except OSError:
            h.update(f"M:{mf}:missing|".encode("utf-8"))
    return h.hexdigest()


def compute_min_cut_freeze_plan(
    rpp_path: str | Path,
    start_s: float | None = None,
    end_s: float | None = None,
    *,
    cache_dir: str | Path | None = None,
) -> FreezePlan:
    """Compute the exact song-agnostic DAG min-cut freeze plan via `reaper_kit.stems.freeze_plan`."""
    reg = build_alchemist_plugin_registry(jsfx_root=getattr(hfm, "ALCH_DIR", None))
    rk_plan = AutoDagPartitionStrategy(plugins=reg, jsfx_in_pins_fn=hfm.jsfx_in_pins).plan(
        rpp_path,
        start_s=start_s,
        end_s=end_s,
        cache_dir=cache_dir,
        plugins=reg,
    )
    stems = [
        FreezeStemTap(
            stem_id=s.stem_id,
            target_bus=s.target_bus,
            dst_chan=s.dst_chan,
            taps=[TapEdge(tp.src_track, tp.mode, tp.src_chan, tp.vol_db) for tp in s.taps],
            direct_tracks=list(s.direct_tracks),
            dep_tracks=list(s.dep_tracks),
            fingerprint_sha256=s.fingerprint_sha256,
            notes=s.notes,
        )
        for s in rk_plan.stems
    ]
    return FreezePlan(
        rpp_path=rk_plan.rpp_path,
        start_s=rk_plan.start_s,
        end_s=rk_plan.end_s,
        sr=rk_plan.sr,
        audible_tracks=list(rk_plan.audible_tracks),
        freeze_upstream=list(rk_plan.freeze_upstream),
        live_buses=list(rk_plan.live_buses),
        stems=stems,
        dirty_reasons={int(k): list(v) for k, v in rk_plan.dirty_reasons.items()},
        master_non_emulatable_fx=list(rk_plan.master_non_emulatable_fx),
        unmapped_tracks=list(rk_plan.unmapped_tracks),
        double_counted_tracks=list(rk_plan.double_counted_tracks),
        plan_sha256=rk_plan.plan_sha256,
    )


def _build_tap_track_block(stem: FreezeStemTap) -> bytes:
    tg = _new_guid()
    lns = [
        f"  <TRACK {tg}",
        f'    NAME "{stem.stem_id}"',
        "    VOLPAN 1 0 -1 -1 1",
        "    MUTESOLO 0 0 0",
        "    IPHASE 0",
        "    ISBUS 0 0",
        "    SEL 1",
        "    NCHAN 2",
        "    FX 1",
        f"    TRACKID {tg}",
        "    MAINSEND 0 0",
    ]
    lns.extend(
        f"    AUXRECV {int(tp.src_track) - 1} {int(tp.mode)} {10.0 ** (float(tp.vol_db) / 20.0):.14g} 0 0 0 0 {int(tp.src_chan)} 0 -1:U 0 -1 ''"
        for tp in stem.taps
    )
    return ("\n".join(lns) + "\n  >\n").encode("utf-8")


def build_universal_freeze_export_rpp(
    plan: FreezePlan, out_rpp: str | Path, out_dir: str | Path
) -> dict[str, Any]:
    """Build a valid balanced `RENDER_STEMS=3` 32-bit float WAV stem export `.rpp`."""
    out_p, out_d = Path(out_rpp).expanduser().resolve(), Path(out_dir).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with RppIndex(plan.rpp_path) as idx:
        patcher = RppPatcher(plan.rpp_path)
        patcher.configure_render(
            idx,
            out_dir=str(out_d),
            pattern="$track",
            start_s=plan.start_s,
            end_s=plan.end_s,
            mode="stems",
            tail_ms=0,
            fmt="wav32",
            selected_track_idxs=[999999],
        )
        if (close_pos := plan.rpp_path.read_bytes().rfind(b">")) < 0:
            raise ValueError(f"Invalid RPP missing closing '>': {plan.rpp_path}")
        patcher.insert_at(close_pos, b"".join(_build_tap_track_block(s) for s in plan.stems))
        patcher.save_copy(out_p)
    validate_rpp_balance(out_p)
    return {
        "out_rpp": str(out_p),
        "out_dir": str(out_d),
        "num_stems": len(plan.stems),
        "stem_ids": [s.stem_id for s in plan.stems],
        "start_s": plan.start_s,
        "end_s": plan.end_s,
    }


def _build_stem_track_block(
    stem_id: str,
    wav_path: str,
    pos_s: float,
    length_s: float,
    isbus: tuple[int, int],
    mainsend: int,
    iid: int,
) -> bytes:
    tg, ig, tkg = _new_guid(), _new_guid(), _new_guid()
    return (
        "\n".join(
            [
                f"  <TRACK {tg}",
                f'    NAME "[FROZEN] {stem_id}"',
                "    VOLPAN 1 0 -1 -1 1",
                "    MUTESOLO 0 0 0",
                "    IPHASE 0",
                f"    ISBUS {isbus[0]} {isbus[1]}",
                "    SEL 0",
                "    NCHAN 2",
                "    FX 1",
                f"    TRACKID {tg}",
                f"    MAINSEND {mainsend} 0",
                "    <ITEM",
                f"      POSITION {pos_s:.6f}",
                "      SNAPOFFS 0",
                f"      LENGTH {length_s:.6f}",
                "      LOOP 0",
                "      ALLTAKES 0",
                "      FADEIN 1 0 0 1 0 0 0",
                "      FADEOUT 1 0 0 1 0 0 0",
                "      MUTE 0 0",
                "      SEL 0",
                f"      IGUID {ig}",
                f"      IID {iid}",
                f'      NAME "{Path(wav_path).name}"',
                "      VOLPAN 1 0 1 -1",
                "      SOFFS 0 0",
                "      PLAYRATE 1 1 0 -1 0 0.0025",
                "      CHANMODE 0",
                f"      GUID {tkg}",
                "      <SOURCE WAVE",
                f'        FILE "{wav_path}"',
                "      >",
                "    >",
                "  >",
            ]
        )
        + "\n"
    ).encode("utf-8")


def _strip_fx_slots_from_block(block: bytes, drop_slots: set[int]) -> bytes:
    if not drop_slots:
        return block
    out, in_ch, depth, slot, skip = [], False, 0, -1, False
    for ln in block.splitlines(keepends=True):
        s = ln.strip()
        if not in_ch:
            out.append(ln)
            if s.startswith((b"<FXCHAIN", b"<MASTERFXLIST")):
                in_ch, depth, slot, skip = True, 1, -1, False
            continue
        if depth == 1 and s.startswith(b"BYPASS "):
            slot += 1
            skip = slot in drop_slots
        if s.startswith(b"<"):
            depth += 1
            if not skip:
                out.append(ln)
        elif s == b">":
            depth -= 1
            if depth == 0:
                in_ch = skip = False
                out.append(ln)
            elif not skip:
                out.append(ln)
        elif not skip:
            out.append(ln)
    return b"".join(out)


def _rewrite_live_track(
    track_bytes: bytes,
    new_isbus: tuple[int, int],
    orig_to_new: dict[int, int],
    drop_fx: set[int],
    extra_sc: list[tuple[int, int]],
) -> bytes:
    min_nc, out = max([2] + [dc + 2 for _, dc in extra_sc]), []
    for ln in _strip_fx_slots_from_block(track_bytes, drop_fx).splitlines(keepends=True):
        st = ln.lstrip(b" \t")
        ind, eol = ln[: len(ln) - len(st)], (b"\r\n" if ln.endswith(b"\r\n") else b"\n")
        if st.startswith(b"ISBUS "):
            out.append(ind + f"ISBUS {new_isbus[0]} {new_isbus[1]}".encode("ascii") + eol)
        elif st.startswith(b"NCHAN "):
            toks = st.decode("ascii", errors="ignore").split()
            out.append(
                ind
                + f"NCHAN {max(int(toks[1]) if len(toks) >= 2 and toks[1].isdigit() else 2, min_nc)}".encode(
                    "ascii"
                )
                + eol
            )
        elif st.startswith(b"AUXRECV "):
            toks = _split_rpp_tokens(st.decode("utf-8", errors="replace"))
            if (
                len(toks) >= 2
                and toks[1].lstrip("-").isdigit()
                and (int(toks[1]) + 1) in orig_to_new
            ):
                toks[1] = str(orig_to_new[int(toks[1]) + 1] - 1)
                out.append(ind + " ".join(toks).encode("utf-8") + eol)
        else:
            out.append(ln)
    res = b"".join(out)
    if extra_sc:
        cp = res.rfind(b">")
        res = (
            res[:cp]
            + "".join(
                f"    AUXRECV {sn - 1} 0 1 0 0 0 0 0 {dc} -1:U 0 -1 ''\n" for sn, dc in extra_sc
            ).encode("utf-8")
            + res[cp:]
        )
    return res


def build_universal_frozen_mix_rpp(
    plan: FreezePlan, stems_dir: str | Path, out_rpp: str | Path
) -> dict[str, Any]:
    """Build a zero-3rd-party native `.rpp` loadable directly by `headless_frozen_mix.Graph.from_rpp`."""
    sdir, out_p = Path(stems_dir).expanduser().resolve(), Path(out_rpp).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    raw = plan.rpp_path.read_bytes()
    with RppIndex(plan.rpp_path) as idx:
        tmap, fx_rows, envs = (
            idx.get_track_map(),
            idx.get_fx(),
            idx.get_all_envelopes(active_only=True),
        )
    fx_envs, drop_by_t = _group_fx_envs(envs), defaultdict(set)
    for fx in fx_rows:
        ok, _ = is_fx_emulatable(fx, fx_envs.get(int(fx["id"]), ()))
        nm_lo = str(fx.get("name") or "").lower()
        is_nat = (
            fx.get("plugin_type") == "JS"
            or ("reaeq" in nm_lo and "reaxcomp" not in nm_lo)
            or ("reacomp" in nm_lo and "reaxcomp" not in nm_lo)
        )
        if (not ok) or (not fx.get("is_active") and not fx.get("has_bypass_env") and not is_nat):
            drop_by_t[int(fx["track_idx"])].add(int(fx["slot_idx"]))
    first_t = min(int(tr["byte_start"]) for tr in tmap.values()) if tmap else raw.rfind(b">")
    header = _strip_fx_slots_from_block(raw[:first_t], drop_by_t.get(0, set()))
    rr_ln = f"  RENDER_RANGE 0 {plan.start_s:.6f} {plan.end_s:.6f} 0 0\n".encode("ascii")
    header = (
        re.sub(rb"[ \t]*RENDER_RANGE [^\r\n]*\r?\n", rr_ln, header, count=1)
        if b"RENDER_RANGE " in header
        else (header[: header.find(b"\n") + 1] + rr_ln + header[header.find(b"\n") + 1 :])
    )
    live_set, child_stems, sc_stems = set(plan.live_buses), defaultdict(list), []
    for st in plan.stems:
        (sc_stems if st.dst_chan >= 2 else child_stems[st.target_bus]).append(st)

    def _eff_depth(ti: int) -> int:
        d, cur = 0, int(tmap[ti]["parent_idx"] or 0)
        while cur:
            if cur in live_set:
                d += 1
            cur = int(tmap[cur]["parent_idx"] or 0)
        return d

    entries: list[dict[str, Any]] = []
    for ti in sorted(plan.live_buses):
        dh = _eff_depth(ti)
        entries.append({"kind": "live", "orig_idx": ti, "depth": dh})
        entries.extend(
            {"kind": "stem", "stem": st, "depth": dh + 1, "mainsend": 1}
            for st in child_stems.get(ti, ())
        )
    entries.extend(
        {"kind": "stem", "stem": st, "depth": 0, "mainsend": 1} for st in child_stems.get(0, ())
    )
    entries.extend({"kind": "stem", "stem": st, "depth": 0, "mainsend": 0} for st in sc_stems)
    orig_to_new, sc_by_dst = {0: 0}, defaultdict(list)
    for ni, ent in enumerate(entries, start=1):
        if ent["kind"] == "live":
            orig_to_new[ent["orig_idx"]] = ni
        elif ent["stem"].dst_chan >= 2:
            sc_by_dst[ent["stem"].target_bus].append((ni, ent["stem"].dst_chan))
    n_e = len(entries)
    isbus = [
        (1, 1)
        if (dn := (entries[i + 1]["depth"] if i + 1 < n_e else 0)) > (dc := entries[i]["depth"])
        else ((2, dn - dc) if dn < dc else (0, 0))
        for i in range(n_e)
    ]
    blocks, iid = [], 1
    for ent, ib in zip(entries, isbus):
        if ent["kind"] == "live":
            ti = ent["orig_idx"]
            tr = tmap[ti]
            blocks.append(
                _rewrite_live_track(
                    raw[int(tr["byte_start"]) : int(tr["byte_end"])],
                    ib,
                    orig_to_new,
                    drop_by_t.get(ti, set()),
                    sc_by_dst.get(ti, []),
                )
            )
        else:
            st = ent["stem"]
            blocks.append(
                _build_stem_track_block(
                    st.stem_id,
                    str(sdir / f"{st.stem_id}.wav"),
                    plan.start_s,
                    plan.duration_s,
                    ib,
                    ent["mainsend"],
                    iid,
                )
            )
            iid += 1
    out_p.write_bytes(header + b"".join(blocks) + b">\n")
    validate_rpp_balance(out_p)
    with RppIndex(out_p) as chk:
        ce = _group_fx_envs(chk.get_all_envelopes(active_only=True))
        if bad := [
            f"T{fx['track_idx']}#{int(fx['slot_idx']) + 1}:{rsn}"
            for fx in chk.get_fx()
            for ok, rsn in [is_fx_emulatable(fx, ce.get(int(fx["id"]), ()))]
            if not ok
        ]:
            raise RuntimeError(f"Generated frozen mix RPP still contains non-emulatable FX: {bad}")
    return {
        "out_rpp": str(out_p),
        "track_count": len(entries),
        "live_bus_count": len(plan.live_buses),
        "stem_count": len(plan.stems),
        "orig_to_new": {str(k): v for k, v in sorted(orig_to_new.items())},
        "native_ready": True,
    }


_CANONICAL_BUS_ROLES = ("drums", "bass", "guitars", "vocals", "synths", "other")
_UTILITY_FX_TOKENS = (
    "reaeq",
    "reacomp",
    "reaxcomp",
    "master_rack",
    "tonal balance",
    "utility/volume",
    "alchemist/",
    "sstillwell/",
    "loser/",
)
_MIX_JS_TOKENS = ("alchemist/", "sstillwell/", "loser/")
_CREATIVE_TOKENS = (
    "distortion",
    "reverb",
    "delay",
    "chorus",
    "phaser",
    "flanger",
    "amp_sim",
    "plate_verb",
    "amp",
    "cab",
)


def _read_stem_slice_uf(
    path: str | Path, start_s: float, dur_s: float
) -> tuple[np.ndarray | None, int]:
    try:
        with sf.SoundFile(str(path), "r") as f:
            sr, total = int(f.samplerate), int(f.frames)
            if total <= 0:
                return None, sr
            s0 = max(0, min(total - 1, int(round(start_s * sr))))
            f.seek(s0)
            arr = f.read(
                max(1, min(total - s0, int(round(dur_s * sr)))), dtype="float32", always_2d=True
            )
            return (
                (ensure_stereo_f32(arr[:, :2] if arr.shape[1] >= 2 else arr[:, 0]), sr)
                if arr.shape[0] > 0
                else (None, sr)
            )
    except (OSError, RuntimeError, sf.LibsndfileError) as exc:
        _LOG.warning("Failed reading stem slice %s during Day-0 hygiene: %s", path, exc)
        return None, 44100


def _scan_bus_peak_full(leaves: list[tuple[str, float, float]]) -> float:
    valid = [
        (sp, float(gn), float(pos))
        for sp, gn, pos in leaves
        if sp and abs(gn) > 1e-9 and Path(sp).exists()
    ]
    if not valid:
        return 0.0
    if len(valid) == 1:
        sp, gn, _ = valid[0]
        mx = 0.0
        for blk in sf.blocks(sp, blocksize=262144, dtype="float32", always_2d=True):
            if blk.size and (v := float(np.max(np.abs(blk)))) > mx:
                mx = v
        return mx * abs(gn)
    if (max(p for _, _, p in valid) - min(p for _, _, p in valid)) > 1e-3:
        return sum(_scan_bus_peak_full([leaf]) for leaf in valid)
    gens = [sf.blocks(sp, blocksize=262144, dtype="float32", always_2d=True) for sp, _, _ in valid]
    mx = 0.0
    try:
        for blks in zip_longest(*gens, fillvalue=None):
            acc = None
            for blk, (_, gn, _) in zip(blks, valid):
                if blk is None or blk.size == 0:
                    continue
                b2 = blk[:, :2] if blk.shape[1] >= 2 else np.repeat(blk[:, :1], 2, axis=1)
                if acc is None:
                    acc = b2 * np.float32(gn)
                else:
                    n = max(len(acc), len(b2))
                    if len(acc) < n:
                        acc = np.pad(acc, ((0, n - len(acc)), (0, 0)))
                    acc[: len(b2)] += b2 * np.float32(gn)
            if acc is not None and acc.size and (v := float(np.max(np.abs(acc)))) > mx:
                mx = v
    finally:
        for git in gens:
            git.close()
    return mx


def _analyze_day0_hygiene(
    *,
    g: hfm.Graph,
    role_map: dict[int, str],
    coarse_map: dict[int, str],
    bus_tracks: dict[str, int],
    src_rpp: Path | None,
    rpp_path: Path | None,
    duration_s: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Inspect FX protection, bus FX issues, <250 Hz polarity, & Day-0 headroom."""
    protected_fx, hygiene_ops, rpp_hygiene_ops, flagged_bus_fx, polarity_checks, headroom_trims = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    tid_to_addr = {int(tid): int(orig) for orig, tid in g.orig_to_tid.items()}
    parent_tids = {
        int(tr.get("parent") or 0) for tr in g.tracks.values() if int(tr.get("parent") or 0) > 0
    }
    send_dst_tids = {int(s["dst"]) for s in g.sends if not s.get("muted")}
    bus_addr_set = {0} | {
        int(v)
        for k, v in bus_tracks.items()
        if k not in ("reverb_drums", "fx_return", "reverb", "delay")
    }
    for pt in parent_tids | send_dst_tids:
        if pt in tid_to_addr and not any(
            tok in str(g.tracks[pt].get("name", "")).lower() for tok in ("reverb", "delay")
        ):
            bus_addr_set.add(tid_to_addr[pt])
    seen_hyg: set[tuple[int, str]] = set()

    def _inspect_fx(
        addr: int, tname: str, is_core_bus: bool, fx_list: list[dict[str, Any]]
    ) -> None:
        cr = coarse_map.get(addr, "other")
        for si, fx in enumerate(fx_list):
            if fx.get("bypassed") or fx.get("offline"):
                continue
            fn, fp = str(fx.get("name", "")), str(fx.get("path") or fx.get("js_path") or "")
            is_util = any(tok in f"{fn} {fp}".lower() for tok in _UTILITY_FX_TOKENS) or fx.get(
                "kind"
            ) in ("reaeq", "reacomp")
            reason = (
                "automated_artist_fx"
                if (fx.get("param_envs") or fx.get("wet_env") or fx.get("byp_env"))
                else (
                    "leaf_track_immutable"
                    if not is_core_bus
                    else ("creative_artist_fx" if not is_util else None)
                )
            )
            if reason is not None:
                protected_fx.append(
                    {
                        "track": addr,
                        "track_name": tname,
                        "slot": si + 1,
                        "fx_name": fn,
                        "reason": reason,
                    }
                )
                continue
            if (
                fx.get("kind") == "reacomp"
                and (rel := float((fx.get("comp") or {}).get("release_ms", 0.0))) > 150.0
                and (addr, fn) not in seen_hyg
            ):
                seen_hyg.add((addr, fn))
                flagged_bus_fx.append(
                    {
                        "track": addr,
                        "track_name": tname,
                        "slot": si + 1,
                        "fx_name": fn,
                        "issue": f"bus_comp_slow_release_pump (release={rel:.1f}ms > 150ms)",
                    }
                )
                hygiene_ops.append(
                    {
                        "op": "set_fx_bypass",
                        "track": addr,
                        "fx": fn,
                        "bypassed": True,
                        "note": f"Day-0 hygiene: bypass slow-release bus ReaComp ({rel:.0f}ms) on {tname}",
                    }
                )
            elif fx.get("kind") == "reaeq" and not fx.get("inert"):
                if (
                    bad := [
                        b
                        for b in (fx.get("bands") or [])
                        if b.get("enabled", True)
                        and (
                            (
                                float(b.get("freq_hz", 1000.0)) < 250.0
                                and float(b.get("gain_db", 0.0)) < -3.0
                            )
                            or (
                                str(b.get("type", "")) == "HPF"
                                and cr in ("bass", "drums", "master")
                                and float(b.get("freq_hz", 0.0)) > 55.0
                            )
                        )
                    ]
                ) and (addr, fn) not in seen_hyg:
                    seen_hyg.add((addr, fn))
                    b0 = bad[0]
                    flagged_bus_fx.append(
                        {
                            "track": addr,
                            "track_name": tname,
                            "slot": si + 1,
                            "fx_name": fn,
                            "issue": f"bus_low_cut ({b0.get('type')} {b0.get('freq_hz')}Hz {b0.get('gain_db')}dB)",
                        }
                    )
                    hygiene_ops.append(
                        {
                            "op": "set_fx_bypass",
                            "track": addr,
                            "fx": fn,
                            "bypassed": True,
                            "note": f"Day-0 hygiene: bypass destructive low-cut ReaEQ on {tname}",
                        }
                    )

    _inspect_fx(0, "MASTER", True, g.master.get("fx") or [])
    for tid, tr in sorted(g.tracks.items()):
        if (addr := tid_to_addr.get(tid)) is None:
            continue
        tn = str(tr["name"])
        is_fx_ret = role_map.get(addr) in ("reverb_drums", "fx_return", "reverb", "delay") or any(
            tok in tn.lower() for tok in ("reverb", "delay")
        )
        _inspect_fx(
            addr,
            tn,
            (not is_fx_ret)
            and (addr in bus_addr_set)
            and (tid in parent_tids or tid in send_dst_tids or tr.get("stem") is None),
            tr.get("fx") or [],
        )
    if src_rpp is not None and src_rpp.exists() and src_rpp != rpp_path:
        try:
            with RppIndex(src_rpp) as idx:
                tmap, aids = (
                    idx.get_track_map(),
                    {
                        int(e["fx_id"])
                        for e in idx.get_all_envelopes(active_only=True)
                        if e.get("fx_id") is not None
                    },
                )
                for r in idx.get_fx():
                    if int(r["id"]) in aids and not r.get("bypassed"):
                        ti = int(r["track_idx"])
                        protected_fx.append(
                            {
                                "track": ti,
                                "track_name": tmap[ti]["name"]
                                if ti in tmap
                                else ("MASTER" if ti == 0 else f"T{ti}"),
                                "slot": int(r["slot_idx"]) + 1,
                                "fx_name": r.get("custom_name")
                                or r.get("js_path")
                                or r.get("name"),
                                "reason": "src_rpp_automated_parmenv",
                            }
                        )
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            _LOG.warning("Failed indexing source RPP %s for protected FX: %s", src_rpp, exc)
    pairs = (
        [("bass_di_vs_amp", bus_tracks["bass_amp"], bus_tracks["bass_di"])]
        if ("bass_di" in bus_tracks and "bass_amp" in bus_tracks)
        else []
    )
    if (
        not pairs
        and len(
            bs := [
                tid_to_addr[t]
                for t, tr in g.tracks.items()
                if tr.get("stem") and t in tid_to_addr and coarse_map.get(tid_to_addr[t]) == "bass"
            ]
        )
        >= 2
    ):
        pairs.append(("bass_pair", bs[0], bs[1]))
    for label, aa, ab in pairs:
        try:
            sa, sb = g.tracks[g.tid(aa)].get("stem"), g.tracks[g.tid(ab)].get("stem")
            if not (sa and sb and Path(sa).exists() and Path(sb).exists()):
                continue
            pt, pd = max(0.0, duration_s * 0.35), min(4.0, max(1.0, duration_s * 0.25))
            (xa, sra), (xb, _) = _read_stem_slice_uf(sa, pt, pd), _read_stem_slice_uf(sb, pt, pd)
            if xa is None or xb is None or min(len(xa), len(xb)) < 256:
                continue
            n, sos = (
                min(len(xa), len(xb)),
                signal.butter(4, 250.0 / (0.5 * sra), btype="low", output="sos"),
            )
            la, lb = (
                signal.sosfiltfilt(sos, 0.5 * (xa[:n, 0] + xa[:n, 1])),
                signal.sosfiltfilt(sos, 0.5 * (xb[:n, 0] + xb[:n, 1])),
            )
            if (na := float(np.linalg.norm(la))) > 1e-5 and (
                nb := float(np.linalg.norm(lb))
            ) > 1e-5:
                corr = float(np.dot(la, lb) / (na * nb))
                polarity_checks.append(
                    {
                        "pair": label,
                        "track_a": aa,
                        "track_b": ab,
                        "corr_lt250hz": round(corr, 3),
                        "polarity_inverted": corr < -0.25,
                    }
                )
                if corr < -0.25:
                    rpp_hygiene_ops.append(
                        {
                            "op": "set_track_phase",
                            "track": ab,
                            "inverted": True,
                            "note": f"Day-0 hygiene: invert polarity on T{ab} ({label} <250Hz corr={corr:+.3f})",
                        }
                    )
        except (OSError, ValueError) as exc:
            _LOG.warning("Polarity check skipped for %s: %s", label, exc)
            continue
    raw_bus_jobs, dyn_bus_jobs = [], []
    for cr in _CANONICAL_BUS_ROLES:
        if not (ba := bus_tracks.get(cr)):
            continue
        btid, leaves, has_dyn = g.tid(ba), [], False
        for tid, tr in g.tracks.items():
            if not tr.get("stem") or tr.get("muted"):
                continue
            cur, gn, seen, path_dyn = tid, 1.0, set(), False
            while cur and cur not in seen:
                seen.add(cur)
                ctr = g.tracks[cur]
                if ctr.get("muted"):
                    break
                if ctr.get("volenv") is not None or any(
                    (not f.get("bypassed") and not f.get("offline")) for f in (ctr.get("fx") or [])
                ):
                    path_dyn = True
                gn *= float(ctr.get("vol", 1.0))
                if cur == btid:
                    leaves.append((str(tr["stem"]), gn, float(tr.get("stem_pos", 0.0))))
                    has_dyn = has_dyn or path_dyn
                    break
                cur = int(ctr.get("parent") or 0) if ctr.get("mainsend", True) else 0
        if leaves:
            (dyn_bus_jobs if (has_dyn and duration_s >= 2.0) else raw_bus_jobs).append(
                (cr, ba) if (has_dyn and duration_s >= 2.0) else (cr, ba, leaves)
            )
    bus_peaks_dbfs, bus_max_vol_db, measured_pks = {}, {}, []
    if raw_bus_jobs:
        pks = (
            [_scan_bus_peak_full(raw_bus_jobs[0][2])]
            if len(raw_bus_jobs) == 1
            else list(
                ThreadPoolExecutor(max_workers=min(6, len(raw_bus_jobs))).map(
                    lambda j: _scan_bus_peak_full(j[2]), raw_bus_jobs
                )
            )
        )
        measured_pks.extend((cr, ba, bpk) for (cr, ba, _), bpk in zip(raw_bus_jobs, pks))
    outs: list[dict[str, Any]] = []
    if dyn_bus_jobs or (rpp_path is not None and duration_s >= 2.0):
        taps, pdur = (
            tuple(sorted({ba for _, ba in dyn_bus_jobs})),
            min(3.0, max(0.5, duration_s * 0.15)),
        )
        fracs = (0.12, 0.28, 0.45, 0.655, 0.78, 0.92) if duration_s >= 30.0 else (0.15, 0.50, 0.80)
        ren = hfm.Renderer(preroll_s=0.5, cache_mb=64.0, disk_cache_dir=None)
        try:
            outs = ren.render_batch(
                [
                    {
                        "graph": g,
                        "t0_s": max(0.0, min(duration_s - pdur, fr * duration_s)),
                        "dur_s": pdur,
                        "taps": taps,
                        "post_fader_taps": True,
                        "return_premaster": True,
                    }
                    for fr in fracs
                ],
                workers=min(6, len(fracs)),
            )
        finally:
            ren.close()
        for cr, ba in dyn_bus_jobs:
            measured_pks.append(
                (
                    cr,
                    ba,
                    max(
                        (
                            float(np.max(np.abs(o["taps"][ba])))
                            for o in outs
                            if ba in o.get("taps", {}) and o["taps"][ba].size
                        ),
                        default=0.0,
                    ),
                )
            )
    pm_peak_dbtp = pm_min_loud_plr = pm_uniform_trim_db = None
    if rpp_path is not None and outs:
        m_util_db = sum(
            float((fx.get("sliders") or [0.0])[0])
            for fx in (g.master.get("fx") or [])
            if not (
                fx.get("bypassed") or fx.get("offline") or fx.get("param_envs") or fx.get("byp_env")
            )
            and "utility/volume" in f"{fx.get('name', '')} {fx.get('js_path', '')}".lower()
        )
        if (mv := float(g.master.get("vol", 1.0))) > 1e-6:
            m_util_db += 20.0 * math.log10(mv)
        tps, plrs = [], []
        for o in outs:
            pm, mx = o.get("premaster"), o.get("mix")
            pm_tp = (
                (compute_fast_true_peak_dbtp(pm) + m_util_db)
                if (pm is not None and pm.size)
                else -120.0
            )
            mx_tp = compute_fast_true_peak_dbtp(mx) if (mx is not None and mx.size) else -120.0
            tps.append(max(pm_tp, mx_tp))
            pm_lu0 = measure_lufs(pm, sr=g.sr) if (pm is not None and pm.size) else -120.0
            mx_lu = measure_lufs(mx, sr=g.sr) if (mx is not None and mx.size) else -120.0
            if (sl_lu := max((pm_lu0 + m_util_db) if pm_lu0 > -65.0 else -120.0, mx_lu)) > -13.0:
                plrs.append(min(-1.15 - sl_lu, (mx_tp - mx_lu) if mx_lu > -65.0 else 99.0))
        if tps:
            pm_peak_dbtp = round(max(tps), 2)
        if plrs:
            pm_min_loud_plr = round(min(plrs), 2)
    bus_ceil = 0.5 if rpp_path is not None else -1.5
    active_pks = [
        (cr, ba, 20.0 * math.log10(bpk), float(g.track_vol_db(ba)))
        for cr, ba, bpk in measured_pks
        if bpk > 1e-6
    ]
    for cr, ba, pk_db, cur_db in active_pks:
        bus_peaks_dbfs[cr] = round(pk_db, 2)
        bus_max_vol_db[cr] = round(min(12.0, cur_db + (bus_ceil - pk_db)), 3)
    if (
        active_pks
        and rpp_path is not None
        and (
            (pm_peak_dbtp is not None and pm_peak_dbtp > 1.0)
            or (pm_min_loud_plr is not None and pm_min_loud_plr < 8.6)
        )
    ):
        t_tp = max(-4.0, min(-1.5, -1.0 - (pm_peak_dbtp if pm_peak_dbtp is not None else 1.5)))
        pm_uniform_trim_db = round(
            min(
                t_tp,
                max(-4.0, min(-1.5, -(8.8 - pm_min_loud_plr)))
                if (pm_min_loud_plr is not None and pm_min_loud_plr < 8.6)
                else t_tp,
            ),
            2,
        )
        for cr, ba, pk_db, cur_db in active_pks:
            headroom_trims.append(
                {
                    "role": cr,
                    "track": ba,
                    "peak_dbfs": round(pk_db, 2),
                    "post_trim_peak_dbfs": round(pk_db + pm_uniform_trim_db, 2),
                    "recommended_trim_db": pm_uniform_trim_db,
                    "uniform": True,
                    "premaster_guard": True,
                }
            )
            hygiene_ops.append(
                {
                    "op": "set_track_vol",
                    "track": ba,
                    "vol_db": round(cur_db + pm_uniform_trim_db, 3),
                    "note": f"Day-0 hygiene: uniform pre-master headroom trim {cr} ({pm_uniform_trim_db:+.2f} dB, pm_tp={pm_peak_dbtp} dBTP, min_plr={pm_min_loud_plr})",
                }
            )
    elif active_pks and ((rpp_path is None) or (not dyn_bus_jobs)):
        if (max_pk := max(pk_db for _, _, pk_db, _ in active_pks)) > -1.0:
            u_trim = round(max(-24.0, min(0.0, -4.5 - max_pk)), 2)
            for cr, ba, pk_db, cur_db in active_pks:
                headroom_trims.append(
                    {
                        "role": cr,
                        "track": ba,
                        "peak_dbfs": round(pk_db, 2),
                        "post_trim_peak_dbfs": round(pk_db + u_trim, 2),
                        "recommended_trim_db": u_trim,
                        "uniform": True,
                    }
                )
                hygiene_ops.append(
                    {
                        "op": "set_track_vol",
                        "track": ba,
                        "vol_db": round(cur_db + u_trim, 3),
                        "note": f"Day-0 hygiene: uniform trim {cr} bus ({u_trim:+.2f} dB, max_pk={max_pk:+.2f} dBFS -> -4.5 dBFS)",
                    }
                )
    elif active_pks:
        for cr, ba, pk_db, cur_db in active_pks:
            if pk_db > 0.5:
                trim_db = round(max(-24.0, -4.5 - pk_db), 2)
                headroom_trims.append(
                    {
                        "role": cr,
                        "track": ba,
                        "peak_dbfs": round(pk_db, 2),
                        "post_trim_peak_dbfs": round(pk_db + trim_db, 2),
                        "recommended_trim_db": trim_db,
                    }
                )
                hygiene_ops.append(
                    {
                        "op": "set_track_vol",
                        "track": ba,
                        "vol_db": round(cur_db + trim_db, 3),
                        "note": f"Day-0 hygiene: clamp {cr} bus ({pk_db:+.2f} dBFS -> -4.5 dBFS)",
                    }
                )
    return (
        protected_fx,
        hygiene_ops,
        rpp_hygiene_ops,
        {
            "flagged_bus_fx": flagged_bus_fx,
            "polarity_checks": polarity_checks,
            "headroom_trims": headroom_trims,
            "bus_peaks_dbfs": bus_peaks_dbfs,
            "bus_max_vol_db": bus_max_vol_db,
            "premaster_peak_dbtp": pm_peak_dbtp,
            "premaster_min_loud_plr_db": pm_min_loud_plr,
            "premaster_uniform_trim_db": pm_uniform_trim_db,
            "protected_fx_count": len(protected_fx),
        },
    )
