"""Universal Song Ingest (`.rpp` + `.wav`/`.flac` folders), Auto-Segmentation & Real-LUFS Re-Stratification."""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from reaper_kit.render import renderer as hfm

from mix_alchemist.engine.dsp_utils import (
    _read_stem_slice,
    compute_acoustic_fingerprint,
)
from mix_alchemist.engine.universal_freeze import _analyze_day0_hygiene

_LOG = logging.getLogger(__name__)

CANONICAL_BUS_ROLES: tuple[str, ...] = ("drums", "bass", "guitars", "vocals", "synths", "other")
FINE_TO_COARSE_ROLE: dict[str, str] = {
    f: c
    for c, fs in (
        ("master", ("master",)),
        (
            "drums",
            (
                "drums",
                "kick",
                "snare",
                "toms",
                "cymbals",
                "overheads",
                "drum_room",
                "percussion",
                "parallel_drums",
                "reverb_drums",
            ),
        ),
        ("bass", ("bass", "bass_di", "bass_amp", "bass_sub", "bass_solo")),
        (
            "guitars",
            ("guitars", "rhythm_guitars", "lead_guitars", "clean_guitars", "acoustic_guitars"),
        ),
        ("vocals", ("vocals", "lead_vocals", "backing_vocals")),
        ("synths", ("synths", "synths_leads", "synths_pads", "keys")),
        ("other", ("sfx", "other")),
    )
    for f in fs
}
_ROLE_NAME_RULES: tuple[tuple[re.Pattern[str], str, float], ...] = tuple(
    (re.compile(p, re.I), r, c)
    for p, r, c in (
        (r"\b(kick|kik|bd|bass[\s_-]*drum)\b", "kick", 0.96),
        (r"\b(snare|snr|sd|rimshot)\b", "snare", 0.96),
        (r"\b(tom|toms|rack[\s_-]*tom|floor[\s_-]*tom)\b", "toms", 0.94),
        (r"\b(hi[\s_-]*hat|hh|hat|ride|crash|cymbal|cymb|china|splash|bell)\b", "cymbals", 0.92),
        (r"\b(overhead|oh\b|o/h)\b", "overheads", 0.93),
        (r"\b(parallel[\s_-]*drum|drum[\s_-]*par|crush[\s_-]*drum)\b", "parallel_drums", 0.95),
        (
            r"\b(reverb[\s_-]*drum|drum[\s_-]*rev|drum[\s_-]*verb|drum[\s_-]*fx)\b",
            "reverb_drums",
            0.92,
        ),
        (r"\b(drum[\s_-]*room|kit[\s_-]*room)\b", "drum_room", 0.92),
        (
            r"\b(tabla|perc|percussion|shaker|tambourine|conga|bongo|clap|timpani)\b",
            "percussion",
            0.92,
        ),
        (r"\b(master[\s_-]*drum|drum[\s_-]*bus|drums|drum[\s_-]*inner|kit)\b", "drums", 0.94),
        (r"\b(bass[\s_-]*di|sub[\s_-]*di)\b", "bass_di", 0.96),
        (
            r"\b(bass[\s_-]*amp|bass[\s_-]*grit|bass[\s_-]*dist|bass[\s_-]*dirty)\b",
            "bass_amp",
            0.95,
        ),
        (r"\b(bass[\s_-]*sub|sub[\s_-]*bass|808)\b", "bass_sub", 0.94),
        (r"\b(bass[\s_-]*solo)\b", "bass_solo", 0.94),
        (r"\b(all[\s_-]*bass|bass[\s_-]*bus|bass)\b", "bass", 0.92),
        (r"\b(lead[\s_-]*vox|lead[\s_-]*voc|main[\s_-]*vox|main[\s_-]*voc)\b", "lead_vocals", 0.96),
        (r"\b(bgv|backing[\s_-]*voc|harmony|choir|double[\s_-]*vox)\b", "backing_vocals", 0.94),
        (r"\b(vocal|vocals|vox|voice|singer|rap|scream)\b", "vocals", 0.94),
        (
            r"\b(rhythm[\s_-]*(gtr|guitar)|gtr[\s_-]*rhythm|distorted[\s_-]*guitar|heavy[\s_-]*gtr|chug)\b",
            "rhythm_guitars",
            0.94,
        ),
        (
            r"\b(clean[\s_-]*(?:(?:lead|solo|rhythm)[\s_-]*)?(gtr|guitar)|gtr[\s_-]*clean)\b",
            "clean_guitars",
            0.93,
        ),
        (
            r"\b(acoustic[\s_-]*(?:(?:lead|solo|rhythm)[\s_-]*)?(gtr|guitar)|ac[\s_-]*gtr)\b",
            "acoustic_guitars",
            0.93,
        ),
        (
            r"\b((gtr|guitar)[\s_-]*(solo|lead|pre[\s_-]*climax)|(solo|lead|pre[\s_-]*climax)[\s_-]*(gtr|guitar)|flangey[\s_-]*solo)\b",
            "lead_guitars",
            0.94,
        ),
        (r"\b(all[\s_-]*guitar|guitar[\s_-]*bus|guitars|guitar|gtr)\b", "guitars", 0.90),
        (r"\b(synth[\s_-]*lead|synths?:\s*lead|lead[\s_-]*synth|arp)\b", "synths_leads", 0.93),
        (
            r"\b(synth[\s_-]*pad|synths?:\s*pad|pad|pads|atmo|drone|quiet[\s_-]*bit)\b",
            "synths_pads",
            0.91,
        ),
        (r"\b(piano|keys|keyboard|rhodes|wurli|organ|clav|mellotron)\b", "keys", 0.92),
        (r"\b(synth|synths|modular|polysynth)\b", "synths", 0.91),
        (r"\b(sfx|fx|riser|impact|rain|noise|foley|ambience|sound[\s_-]*effect)\b", "sfx", 0.90),
        (r"\b(solo)\b", "lead_guitars", 0.72),
        (r"\b(room)\b", "drum_room", 0.65),
        (r"\b(di)\b", "bass_di", 0.65),
    )
)
_KEY_FINE_ROLES = (
    "kick",
    "snare",
    "parallel_drums",
    "bass_amp",
    "bass_di",
    "rhythm_guitars",
    "lead_guitars",
    "clean_guitars",
    "lead_vocals",
    "synths_leads",
    "synths_pads",
    "sfx",
)
_SUB_EXCLUDE_RE = re.compile(
    r"\b(verb|reverb|delay|echo|fx|sfx|reverse|parallel|crush|comparison|comparisons|reference|disabled|old)\b",
    re.I,
)
_KICK_RE, _SNARE_RE = (
    re.compile(r"\b(kick|kik|bd|bass[\s_-]*drum)\b", re.I),
    re.compile(r"\b(snare|snr|sd)\b", re.I),
)
_CYMB_RE, _OH_RE = (
    re.compile(r"\b(cymbal|cymbals|cymb|hi[\s_-]*hat|hh|ride|crash|china|splash)\b", re.I),
    re.compile(r"\b(overhead|overheads|oh|o/h)\b", re.I),
)
_BASS_DI_RE, _GTR_RHY_RE = (
    re.compile(r"\b(bass[\s_-]*di|sub[\s_-]*di|clean[\s_-]*di|di)\b", re.I),
    re.compile(
        r"\b(rhythm[\s_-]*(gtr|guitar|guitars|bus)|gtr[\s_-]*rhythm|guitar[\s_-]*rhythm)\b", re.I
    ),
)
_GTR_LR_CHILD_RE, _GTR_DIST_RE = (
    re.compile(
        r"(\bgtr[\s_-]*rhythm[\s_-]*[lr]\b|\b(guitar|gtr)[\s_-]*[lr][\s_-]*amp\b|\brhythm[\s_-]*[lr]\b)",
        re.I,
    ),
    re.compile(
        r"\b(distorted[\s_-]*(gtr|guitar|guitars)|heavy[\s_-]*(gtr|guitar|guitars))\b", re.I
    ),
)
_GTR_NOT_RHY_RE, _SUB_SYNTH_RE = (
    re.compile(
        r"\b(solo|lead|clean|acoustic|ghost|whine|wah|drone|tapping|pre[\s_-]*climax|intro)\b", re.I
    ),
    re.compile(
        r"\b(sub[\s_-]*synth|synth[\s_-]*sub|synths?:\s*pads?|synth[\s_-]*pads?|ambient[\s_-]*sub|pad[\s_-]*bus|pads)\b",
        re.I,
    ),
)


def _invert_orig_to_tid(g: hfm.Graph) -> dict[int, int]:
    return {int(tid): int(orig) for orig, tid in g.orig_to_tid.items()}


def _match_name_role(name: str, parent_hint: str | None = None) -> tuple[str | None, float]:
    clean = (
        re.sub(r"^\[FROZEN\]\s*", "", name.strip(), flags=re.I).replace("_", " ").replace("-", " ")
    )
    if parent_hint == "bass" and re.search(r"\bdi\b", clean, re.I):
        return "bass_di", 0.96
    if (
        parent_hint == "guitars"
        and re.search(r"\b(solo|lead|pre[\s_-]*climax|preclimax)\b", clean, re.I)
        and not re.search(
            r"\b(rhythm|rhy|double|doubles|dbl|ambient|amb|clean|acoustic|all|synth|vox|vocal|bass|drum)\b",
            clean,
            re.I,
        )
    ):
        return "lead_guitars", 0.94
    if (
        parent_hint == "guitars"
        and re.search(r"\b(guitar|gtr)\b", clean, re.I)
        and not re.search(
            r"\b(solo|lead|pre[\s_-]*climax|preclimax|clean|acoustic|ambient|all)\b", clean, re.I
        )
    ):
        return "rhythm_guitars", 0.92
    if parent_hint == "drums" and re.search(r"\b(room|reverb)\b", clean, re.I):
        return ("reverb_drums" if "reverb" in clean.lower() else "drum_room"), 0.92
    for pat, role, conf in _ROLE_NAME_RULES:
        if pat.search(clean):
            if role == "lead_guitars" and re.search(
                r"\b(rhythm|rhy|double|doubles|dbl|ambient|amb|clean|acoustic)\b", clean, re.I
            ):
                continue
            return role, conf
    return None, 0.0


def _classify_from_fingerprint(fp: dict[str, float]) -> tuple[str, float]:
    if not fp or fp.get("rms_db", -120.0) < -80.0:
        return "other", 0.25
    sub, low, mid, high, c, cr, w, flx, flt = (
        fp["sub_ratio"],
        fp["low_ratio"],
        fp["mid_ratio"],
        fp["high_ratio"],
        fp["centroid_hz"],
        fp["crest_db"],
        fp["stereo_width"],
        fp["onset_flux"],
        fp["flatness"],
    )
    if (cr >= 14.5 or flx >= 1.2) and (sub >= 0.35 or (low >= 0.45 and c < 600.0)):
        return "kick", 0.78
    if (cr >= 14.0 and flx >= 1.0) or (flx >= 1.5 and c >= 600.0):
        return ("cymbals" if high >= 0.45 and c >= 3500.0 else "snare"), 0.74
    if (sub + low) >= 0.50 and c < 550.0 and w < 0.35:
        return "bass", 0.80
    if mid >= 0.42 and 450.0 <= c <= 3400.0 and w >= 0.22:
        return "guitars", 0.68
    if mid >= 0.40 and 450.0 <= c <= 3500.0 and w < 0.22 and flt < 0.15:
        return "vocals", 0.64
    return ("synths", 0.58) if (flx < 0.6 and (w >= 0.25 or flt < 0.12)) else ("other", 0.40)


def classify_stem_role(
    name: str,
    *,
    parent_role: str | None = None,
    audio_path: str | Path | None = None,
    duration_s: float | None = None,
    sr: int | None = None,
) -> tuple[str, str, float, dict[str, float]]:
    p_c = FINE_TO_COARSE_ROLE.get(parent_role or "")
    nr, nc = _match_name_role(name, parent_hint=p_c)
    if nr is not None and nc >= 0.85:
        return nr, FINE_TO_COARSE_ROLE.get(nr, "other"), nc, {}
    fp = (
        compute_acoustic_fingerprint(audio_path, duration_s=duration_s, sr=sr)
        if audio_path is not None
        else {}
    )
    if nr is not None:
        return nr, FINE_TO_COARSE_ROLE.get(nr, "other"), nc, fp
    if fp:
        ar, ac = _classify_from_fingerprint(fp)
        return (
            (p_c, p_c, 0.70, fp)
            if (p_c in CANONICAL_BUS_ROLES and ac < 0.75)
            else (ar, FINE_TO_COARSE_ROLE.get(ar, "other"), ac, fp)
        )
    return (p_c, p_c, 0.65, fp) if p_c in CANONICAL_BUS_ROLES else ("other", "other", 0.20, fp)


def _refine_roles_with_demucs(
    g: hfm.Graph,
    role_map: dict[int, str],
    coarse_map: dict[int, str],
    bus_tracks: dict[str, int],
    duration_s: float,
) -> None:
    t2a = _invert_orig_to_tid(g)
    if duration_s < 4.0 or not any(
        tr.get("stem") and coarse_map.get(t2a.get(t, -1)) == "other" for t, tr in g.tracks.items()
    ):
        return
    try:
        import tempfile

        from mix_alchemist.audit import neural_client as nc

        if not nc.is_daemon_alive() or min(10.0, duration_s * 0.6) < 3.0:
            return
        ren = hfm.Renderer(preroll_s=1.0, cache_mb=64.0, disk_cache_dir=None)
        try:
            mix = ren.render(g, max(0.0, duration_s * 0.4), min(10.0, duration_s * 0.6))["mix"]
        finally:
            ren.close()
        with tempfile.TemporaryDirectory(prefix="hc_demucs_roles_") as td:
            p = Path(td) / "mix.wav"
            sf.write(str(p), mix, g.sr, subtype="FLOAT")
            nc.score_demucs_sections(paths=[p])
    except (ImportError, OSError, TimeoutError, RuntimeError) as exc:
        _LOG.warning("Demucs role refinement unavailable (%s); keeping heuristic roles", exc)
        return


def _resolve_graph_roles_and_buses(
    g: hfm.Graph, *, use_demucs_roles: bool = False, duration_s: float = 0.0
) -> tuple[dict[int, str], dict[int, str], dict[str, int]]:
    tid_to_addr, children, tid_f, tid_c, tid_cf = _invert_orig_to_tid(g), {}, {}, {}, {}
    for tid, tr in g.tracks.items():
        children.setdefault(int(tr.get("parent") or 0), []).append(int(tid))

    def _top(tid: int, pr: str | None) -> None:
        tr = g.tracks[tid]
        nr, nc = _match_name_role(tr["name"], parent_hint=FINE_TO_COARSE_ROLE.get(pr or ""))
        tid_f[tid], tid_c[tid], tid_cf[tid], _ = classify_stem_role(
            tr["name"],
            parent_role=pr,
            audio_path=tr.get("stem") if (nr is None or nc < 0.85) else None,
            duration_s=duration_s,
            sr=g.sr,
        )
        for c in children.get(tid, []):
            _top(c, tid_f[tid])

    def _vote(tid: int) -> str:
        kids = children.get(tid, [])
        kroles = [_vote(c) for c in kids]
        if (
            kids
            and tid_cf.get(tid, 0.0) < 0.70
            and (votes := {kr: kroles.count(kr) for kr in set(kroles) if kr != "other"})
        ):
            tid_c[tid] = tid_f[tid] = max(votes.items(), key=lambda kv: kv[1])[0]
            tid_cf[tid] = 0.80
        return tid_c[tid]

    for root in sorted(children.get(0, [])):
        _top(root, None)
        _vote(root)
    role_map, coarse_map = (
        {0: "master", **{tid_to_addr[t]: tid_f[t] for t in sorted(g.tracks) if t in tid_to_addr}},
        {0: "master", **{tid_to_addr[t]: tid_c[t] for t in sorted(g.tracks) if t in tid_to_addr}},
    )

    def _depth(tid: int) -> int:
        d, cur, seen = 0, tid, set()
        while cur and cur not in seen:
            seen.add(cur)
            p = int(g.tracks[cur].get("parent") or 0)
            if p == 0:
                break
            d, cur = d + 1, p
        return d

    bus_tracks: dict[str, int] = {"master": 0}
    for cr in CANONICAL_BUS_ROLES:
        if cands := [
            (
                -(1 if g.tracks[t].get("mainsend", True) else 0),
                -(1 if tid_f[t] == cr else 0),
                -(1 if children.get(t) else 0),
                _depth(t),
                tid_to_addr[t],
            )
            for t in g.tracks
            if t in tid_to_addr and tid_c[t] == cr
        ]:
            bus_tracks[cr] = min(cands)[4]
    for fr in _KEY_FINE_ROLES:
        if cands_f := [
            (-(1 if children.get(t) else 0), _depth(t), tid_to_addr[t])
            for t in g.tracks
            if t in tid_to_addr and tid_f[t] == fr
        ]:
            bus_tracks[fr] = min(cands_f)[2]
    if use_demucs_roles:
        _refine_roles_with_demucs(g, role_map, coarse_map, bus_tracks, duration_s)
    return role_map, coarse_map, bus_tracks


def discover_sub_bus_tracks(
    g: Any,
    role_map: Mapping[int, str],
    coarse_map: Mapping[int, str],
    bus_tracks: Mapping[str, int],
) -> dict[str, int]:
    """Generic regex + folder-hierarchy discovery of surgical sub-buses (zero hardcoded track IDs)."""
    tracks = getattr(g, "tracks", None) or {}
    t2a = {
        int(tid): int(orig) for orig, tid in (getattr(g, "orig_to_tid", None) or {}).items()
    } or {int(tid): int(tid) for tid in tracks}
    a2t, children = {v: k for k, v in t2a.items()}, {}
    for tid, tr in tracks.items():
        children.setdefault(int(tr.get("parent") or 0), []).append(int(tid))

    def _anc(tid: int) -> list[int]:
        out, cur, seen = [], int(tid), set()
        while cur and cur not in seen and cur in tracks:
            seen.add(cur)
            out.append(cur)
            cur = int(tracks[cur].get("parent") or 0)
        return out

    def _excl(tid: int) -> bool:
        return any(
            tracks[a].get("muted")
            or re.search(
                r"\b(comparison|comparisons|reference)\b", str(tracks[a].get("name", "")), re.I
            )
            for a in _anc(tid)
        ) or bool(_SUB_EXCLUDE_RE.search(str(tracks[tid].get("name", ""))))

    def _under(tid: int, role: str) -> bool:
        bt = bus_tracks.get(role)
        return (
            (coarse_map.get(t2a.get(tid, -1)) == role)
            if bt is None
            else (a2t.get(int(bt), int(bt)) in _anc(tid))
        )

    def _clean(tid):
        return re.sub(r"^\[FROZEN\]\s*", "", str(tracks[tid].get("name", "")).strip(), flags=re.I)

    sub, valid = {}, [int(t) for t in sorted(tracks) if int(t) in t2a and not _excl(int(t))]
    drum_a, bass_a, gtr_a, syn_a = (
        bus_tracks.get("drums"),
        bus_tracks.get("bass"),
        bus_tracks.get("guitars"),
        bus_tracks.get("synths"),
    )
    for rk, pat in (
        ("kick", _KICK_RE),
        ("snare", _SNARE_RE),
        ("cymbals", _CYMB_RE),
        ("overheads", _OH_RE),
    ):
        if cands := [
            (
                (
                    0 if _clean(t).lower() in (rk, rk.rstrip("s"), "overhead") else 1,
                    -(1 if children.get(t) else 0),
                    len(_anc(t)),
                    t2a[t],
                ),
                t2a[t],
            )
            for t in valid
            if t2a[t] != drum_a and _under(t, "drums") and pat.search(_clean(t))
        ]:
            sub[rk] = min(cands)[1]
    if bdi := [
        (
            (0 if _clean(t).lower() in ("di", "bass di", "bass_di") else 1, len(_anc(t)), t2a[t]),
            t2a[t],
        )
        for t in valid
        if t2a[t] != bass_a
        and _under(t, "bass")
        and _BASS_DI_RE.search(_clean(t))
        and not re.search(r"\b(amp|dist|distorted|dirty|grit)\b", _clean(t), re.I)
    ]:
        sub["bass_di"] = min(bdi)[1]
    rhy = []
    for t in valid:
        addr, nm = t2a[t], _clean(t)
        if addr == gtr_a or not _under(t, "guitars") or _GTR_NOT_RHY_RE.search(nm):
            continue
        kids = children.get(t, [])
        lr_k = sum(1 for c in kids if _GTR_LR_CHILD_RE.search(_clean(c)))
        if _GTR_RHY_RE.search(nm) and not re.search(r"[\s_-][lr]\b", nm, re.I):
            rhy.append(((0, -(1 if kids else 0), len(_anc(t)), addr), addr))
        elif lr_k >= 2:
            rhy.append(((1, -lr_k, len(_anc(t)), addr), addr))
        elif _GTR_DIST_RE.search(nm) and kids:
            rhy.append(((2, len(_anc(t)), addr), addr))
    if rhy:
        sub["gtr_rhythm"] = min(rhy)[1]
    if ss := [
        (
            (0 if t2a[t] != syn_a else 1, -(1 if children.get(t) else 0), len(_anc(t)), t2a[t]),
            t2a[t],
        )
        for t in valid
        if not re.search(r"\b(lead|leads|solo)\b", _clean(t), re.I)
        and coarse_map.get(t2a[t]) not in ("drums", "bass", "guitars", "vocals")
        and _SUB_SYNTH_RE.search(_clean(t))
    ]:
        sub["sub_synth"] = min(ss)[1]
    return sub


_AUDIO_EXTENSIONS: frozenset[str] = frozenset({".wav", ".flac", ".aif", ".aiff"})


@dataclass
class SectionWindow:
    """One labeled time window within a song (optimization, holdout, or hotspot)."""

    id: str
    start_s: float
    dur_s: float
    stratum: str
    active_roles: list[str]
    rms_db: float
    active_stems: list[int] = field(default_factory=list)

    @property
    def end_s(self) -> float:
        return float(self.start_s + self.dur_s)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "start_s": round(float(self.start_s), 3),
            "dur_s": round(float(self.dur_s), 3),
            "stratum": self.stratum,
            "active_roles": list(self.active_roles),
            "rms_db": round(float(self.rms_db), 2),
        }
        if self.active_stems:
            out["active_stems"] = [int(t) for t in self.active_stems]
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SectionWindow:
        return cls(
            str(d["id"]),
            float(d["start_s"]),
            float(d["dur_s"]),
            str(d["stratum"]),
            [str(r) for r in d.get("active_roles", [])],
            float(d.get("rms_db", -60.0)),
            [int(t) for t in d.get("active_stems", [])],
        )


def calibrate_premaster_strata(
    section_lufs: Sequence[float],
    *,
    quiet_drop_db: float = 5.5,
    peak_drop_db: float = 2.5,
    merge_spread_db: float = 4.0,
) -> list[str]:
    """Calibrate section strata from rendered premaster LUFS (`quiet` iff `lu < max_lu - 5.5`)."""
    vals = [float(v) for v in section_lufs]
    if not vals:
        return []
    fin = [v for v in vals if math.isfinite(v) and v > -70.0] or [
        v for v in vals if math.isfinite(v)
    ]
    if not fin:
        return ["mid"] * len(vals)
    if len(fin) == 1:
        return ["peak"]
    max_lu, min_lu = max(fin), min(fin)
    if (max_lu - min_lu) < float(merge_spread_db):
        return ["body"] * len(vals)
    return [
        "quiet"
        if (not math.isfinite(lu) or lu < max_lu - float(quiet_drop_db))
        else ("peak" if lu >= max_lu - float(peak_drop_db) else "mid")
        for lu in vals
    ]


def restratify_sections(
    sections: Sequence[SectionWindow],
    rendered_lufs_by_id: Mapping[str, float],
    *,
    exclude_near_silent: bool = True,
    min_active_rel_db: float = 24.0,
    min_active_abs_lufs: float = -32.0,
    quiet_drop_db: float = 12.0,
    mid_drop_db: float = 4.0,
) -> list[SectionWindow]:
    """Re-stratify sections using actual rendered `X_0` LUFS (`>=12 dB -> quiet`, `>=4 -> mid`, else `peak`)."""
    if not sections:
        return []
    measured = [
        float(rendered_lufs_by_id[w.id])
        for w in sections
        if w.id in rendered_lufs_by_id
        and math.isfinite(float(rendered_lufs_by_id[w.id]))
        and not w.stratum.startswith("hotspot_")
    ]
    if not measured:
        return [
            SectionWindow(
                w.id,
                w.start_s,
                w.dur_s,
                w.stratum,
                list(w.active_roles),
                w.rms_db,
                list(w.active_stems),
            )
            for w in sections
        ]
    peak_lufs = max(measured)
    silence_floor = max(peak_lufs - float(min_active_rel_db), float(min_active_abs_lufs))
    active_vals = [v for v in measured if v >= silence_floor] or measured
    if active_vals is measured:
        silence_floor = min(measured) - 1.0
    merge_body, kept, dropped = (
        len(active_vals) >= 2 and (max(active_vals) - min(active_vals)) < 4.0,
        [],
        [],
    )
    for w in sections:
        lv = float(rendered_lufs_by_id.get(w.id, w.rms_db))
        lufs = lv if math.isfinite(lv) else float(w.rms_db)
        if w.stratum.startswith("hotspot_"):
            kept.append(
                SectionWindow(
                    w.id,
                    w.start_s,
                    w.dur_s,
                    w.stratum,
                    list(w.active_roles),
                    round(lufs, 2),
                    list(w.active_stems),
                )
            )
        elif exclude_near_silent and lufs < silence_floor:
            dropped.append(
                (
                    lufs,
                    SectionWindow(
                        w.id,
                        w.start_s,
                        w.dur_s,
                        "quiet",
                        list(w.active_roles),
                        round(lufs, 2),
                        list(w.active_stems),
                    ),
                )
            )
        else:
            kept.append(
                SectionWindow(
                    w.id,
                    w.start_s,
                    w.dur_s,
                    "body"
                    if merge_body
                    else (
                        "quiet"
                        if (peak_lufs - lufs) >= quiet_drop_db
                        else ("mid" if (peak_lufs - lufs) >= mid_drop_db else "peak")
                    ),
                    list(w.active_roles),
                    round(lufs, 2),
                    list(w.active_stems),
                )
            )
    if not kept and dropped:
        kept.append(max(dropped, key=lambda it: it[0])[1])
    return kept


@dataclass
class SongSession:
    """Universal representation of a song ready for automated hillclimbing."""

    song_name: str
    mode: str
    base_graph: hfm.Graph
    src_rpp: Path | None
    role_map: dict[int, str]
    bus_tracks: dict[str, int]
    sections_opt: list[SectionWindow]
    sections_holdout: list[SectionWindow]
    hotspots: list[SectionWindow]
    hygiene_ops: list[dict[str, Any]]
    protected_fx: list[dict[str, Any]]
    duration_s: float
    sr: int
    coarse_role_map: dict[int, str] = field(default_factory=dict)
    hygiene_report: dict[str, Any] = field(default_factory=dict)
    rpp_hygiene_ops: list[dict[str, Any]] = field(default_factory=list)
    sub_bus_tracks: dict[str, int] = field(default_factory=dict)
    non_trivial_stem_ids: list[int] = field(default_factory=list)
    stem_peak_window_s: dict[int, tuple[float, float]] = field(default_factory=dict)

    def all_sections(self) -> list[SectionWindow]:
        return sorted(self.sections_opt + self.sections_holdout, key=lambda s: s.start_s)

    def core_bus_track_ids(self) -> set[int]:
        out: set[int] = {0} | {
            int(tid)
            for r, tid in self.bus_tracks.items()
            if r in CANONICAL_BUS_ROLES
            or r in ("master", "parallel_drums", "rhythm_guitars", "bass_amp", "bass_di")
        }
        t2a = _invert_orig_to_tid(self.base_graph)
        for pt in {
            int(tr["parent"])
            for tr in self.base_graph.tracks.values()
            if int(tr.get("parent") or 0) > 0
        }:
            if pt in t2a and not any(
                tok in str(self.base_graph.tracks[pt].get("name", "")).lower()
                for tok in ("reverb", "delay")
            ):
                out.add(t2a[pt])
        return out

    def track_for_role(self, role: str) -> int | None:
        if role == "master":
            return 0
        if role in self.bus_tracks:
            return int(self.bus_tracks[role])
        if role in self.sub_bus_tracks:
            return int(self.sub_bus_tracks[role])
        coarse = FINE_TO_COARSE_ROLE.get(role)
        return int(self.bus_tracks[coarse]) if (coarse and coarse in self.bus_tracks) else None

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "song_name": self.song_name,
            "mode": self.mode,
            "src_rpp": str(self.src_rpp) if self.src_rpp else None,
            "duration_s": round(float(self.duration_s), 3),
            "sr": int(self.sr),
            "bus_tracks": dict(self.bus_tracks),
            "sub_bus_tracks": dict(self.sub_bus_tracks),
            "role_map": {str(k): v for k, v in sorted(self.role_map.items())},
            "coarse_role_map": {str(k): v for k, v in sorted(self.coarse_role_map.items())},
            "sections_opt": [s.to_dict() for s in self.sections_opt],
            "sections_holdout": [s.to_dict() for s in self.sections_holdout],
            "hotspots": [s.to_dict() for s in self.hotspots],
            "hygiene_ops": list(self.hygiene_ops),
            "rpp_hygiene_ops": list(self.rpp_hygiene_ops),
            "protected_fx_count": len(self.protected_fx),
            "hygiene_report": self.hygiene_report,
        }

    @classmethod
    def _finalize(
        cls,
        *,
        song_name: str,
        mode: str,
        g: hfm.Graph,
        src_rpp: Path | None,
        rpp_path: Path | None,
        role_map: dict[int, str],
        coarse_map: dict[int, str],
        bus_tracks: dict[str, int],
        duration_s: float,
        sr: int,
        run_hygiene: bool,
        auto_segment: bool,
        win_s: float | None,
        segment_mode: str,
        n_opt: int | None,
        n_holdout: int | None,
        n_hotspots: int | None,
    ) -> SongSession:
        prot, hyg_ops, rpp_hyg, hyg_rep = (
            _analyze_day0_hygiene(
                g=g,
                role_map=role_map,
                coarse_map=coarse_map,
                bus_tracks=bus_tracks,
                src_rpp=src_rpp,
                rpp_path=rpp_path,
                duration_s=duration_s,
            )
            if run_hygiene
            else ([], [], [], {})
        )
        cov_meta: dict[str, Any] = {}
        s_opt, s_hold, hs = (
            _auto_segment_graph(
                g,
                coarse_map,
                role_map,
                duration_s,
                win_s=win_s,
                segment_mode=segment_mode,
                n_opt=n_opt,
                n_holdout=n_holdout,
                n_hotspots=n_hotspots,
                coverage_out=cov_meta,
            )
            if auto_segment
            else ([], [], [])
        )
        return cls(
            song_name,
            mode,
            g,
            src_rpp,
            role_map,
            bus_tracks,
            s_opt,
            s_hold,
            hs,
            hyg_ops,
            prot,
            duration_s,
            int(sr),
            coarse_map,
            hyg_rep,
            rpp_hyg,
            discover_sub_bus_tracks(g, role_map, coarse_map, bus_tracks),
            list(cov_meta.get("non_trivial_stem_ids") or ()),
            dict(cov_meta.get("stem_peak_window_s") or {}),
        )

    @classmethod
    def from_frozen_rpp(
        cls,
        rpp_path: str | Path,
        src_rpp: str | Path | None = None,
        song_name: str | None = None,
        *,
        use_demucs_roles: bool = False,
        run_hygiene: bool = True,
        auto_segment: bool = True,
        cache_dir: str | Path | None = None,
        win_s: float | None = None,
        segment_mode: str = "release",
        n_opt: int | None = None,
        n_holdout: int | None = None,
        n_hotspots: int | None = None,
    ) -> SongSession:
        rpp_p = Path(rpp_path).expanduser().resolve()
        if not rpp_p.exists():
            raise FileNotFoundError(f"Frozen RPP not found: {rpp_p}")
        g = hfm.Graph.from_rpp(rpp_p, cache_dir=cache_dir)
        mapped_tids = set(g.orig_to_tid.values())
        has_unmapped_root = any(
            int(tr.get("parent") or 0) == 0 and int(tid) not in mapped_tids
            for tid, tr in g.tracks.items()
        )
        if not g.orig_to_tid or has_unmapped_root:
            g.orig_to_tid = {int(tid): int(tid) for tid in g.tracks}
        else:
            by_par: dict[int, list[int]] = {}
            for tid, tr in sorted(g.tracks.items()):
                if int(tid) not in mapped_tids and tr.get("stem") and not tr.get("muted"):
                    by_par.setdefault(int(tr.get("parent") or 0), []).append(int(tid))
            for kids in by_par.values():
                if len(kids) >= 2 and not (
                    len(kids) == 2
                    and all(
                        re.search(r"_[lr]$", str(g.tracks[k].get("name", "")).strip(), re.I)
                        for k in kids
                    )
                ):
                    for k in kids:
                        g.orig_to_tid[10000 + int(k)] = int(k)
        is_remapped = len(g.orig_to_tid) > 0 and any(k != v for k, v in g.orig_to_tid.items())
        res_src = (
            Path(src_rpp).expanduser().resolve()
            if src_rpp is not None
            else (None if is_remapped else rpp_p)
        )
        dur_s = float(g.song_len) if g.song_len > 0.0 else _infer_graph_duration_s(g)
        if g.song_len <= 0.0:
            g.song_len = dur_s
        rm, cm, bt = _resolve_graph_roles_and_buses(
            g, use_demucs_roles=use_demucs_roles, duration_s=dur_s
        )
        return cls._finalize(
            song_name=song_name or rpp_p.stem.replace("_frozen_native", "").replace("_frozen", ""),
            mode="frozen_rpp",
            g=g,
            src_rpp=res_src,
            rpp_path=rpp_p,
            role_map=rm,
            coarse_map=cm,
            bus_tracks=bt,
            duration_s=dur_s,
            sr=g.sr,
            run_hygiene=run_hygiene,
            auto_segment=auto_segment,
            win_s=win_s,
            segment_mode=segment_mode,
            n_opt=n_opt,
            n_holdout=n_holdout,
            n_hotspots=n_hotspots,
        )

    @classmethod
    def from_wav_dir(
        cls,
        wav_dir: str | Path,
        song_name: str | None = None,
        *,
        sr: int | None = None,
        use_demucs_roles: bool = False,
        run_hygiene: bool = True,
        auto_segment: bool = True,
        win_s: float | None = None,
        segment_mode: str = "release",
        n_opt: int | None = None,
        n_holdout: int | None = None,
        n_hotspots: int | None = None,
    ) -> SongSession:
        wdir = Path(wav_dir).expanduser().resolve()
        if not wdir.is_dir():
            raise FileNotFoundError(f"Stem directory not found: {wdir}")
        stems = sorted(
            p
            for p in wdir.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in _AUDIO_EXTENSIONS
        )
        if not stems:
            raise ValueError(f"No audio stems ({sorted(_AUDIO_EXTENSIONS)}) found in {wdir}")
        infos, sr_cnt, max_dur = [], {}, 0.0
        for p in stems:
            info = sf.info(str(p))
            s_sr, s_dur = int(info.samplerate), float(info.frames) / max(1, int(info.samplerate))
            infos.append((p, s_sr, s_dur))
            sr_cnt[s_sr] = sr_cnt.get(s_sr, 0) + 1
            max_dur = max(max_dur, s_dur)
        chosen_sr = int(sr) if sr is not None else max(sr_cnt.items(), key=lambda kv: kv[1])[0]
        infos, dropped_buses = _deduplicate_redundant_parent_buses(infos, chosen_sr)
        max_dur = max((d for _, _, d in infos), default=max_dur)
        leaves = [
            {"path": p, "name": p.stem, "fine": fr, "coarse": cr}
            for p, s_sr, s_dur in infos
            for fr, cr, _, _ in [
                classify_stem_role(p.stem, audio_path=p, duration_s=s_dur, sr=s_sr)
            ]
        ]
        g = hfm.Graph()
        g.sr, g.song_t0, g.song_len, g.master, g.sends = (
            chosen_sr,
            0.0,
            max_dur,
            {"vol": 1.0, "volenv": None, "fx": []},
            [],
        )
        bt, rm, cm, next_tid, c2b = {"master": 0}, {0: "master"}, {0: "master"}, 1, {}

        def _mk(nm, par, st):
            return {
                "name": nm,
                "parent": par,
                "vol": 1.0,
                "pan": 0.0,
                "muted": False,
                "mainsend": True,
                "nchan": 2,
                "stem": st,
                "stem_pos": 0.0,
                "volenv": None,
                "panenv": None,
                "fx": [],
            }

        for cr in [r for r in CANONICAL_BUS_ROLES if any(s["coarse"] == r for s in leaves)]:
            b = next_tid
            next_tid += 1
            g.tracks[b] = _mk(f"Bus: {cr.capitalize()}", 0, None)
            g.orig_to_tid[b] = b
            c2b[cr] = bt[cr] = b
            rm[b] = cm[b] = cr
        for s in leaves:
            leaf_tid = next_tid
            next_tid += 1
            g.tracks[leaf_tid] = _mk(s["name"], c2b[s["coarse"]], str(s["path"]))
            g.orig_to_tid[leaf_tid] = leaf_tid
            rm[leaf_tid], cm[leaf_tid] = s["fine"], s["coarse"]
            if s["fine"] not in bt and s["fine"] != s["coarse"]:
                bt[s["fine"]] = leaf_tid
        if use_demucs_roles:
            _refine_roles_with_demucs(g, rm, cm, bt, max_dur)
        sess = cls._finalize(
            song_name=song_name or wdir.name,
            mode="wav_dir",
            g=g,
            src_rpp=None,
            rpp_path=None,
            role_map=rm,
            coarse_map=cm,
            bus_tracks=bt,
            duration_s=max_dur,
            sr=chosen_sr,
            run_hygiene=run_hygiene,
            auto_segment=auto_segment,
            win_s=win_s,
            segment_mode=segment_mode,
            n_opt=n_opt,
            n_holdout=n_holdout,
            n_hotspots=n_hotspots,
        )
        sess.hygiene_report["dropped_redundant_buses"] = dropped_buses
        return sess


def _deduplicate_redundant_parent_buses(
    infos: list[tuple[Path, int, float]], chosen_sr: int
) -> tuple[list[tuple[Path, int, float]], list[dict[str, Any]]]:
    """Drop WAV stems reconstructed as a sum of >=2 other stems (rel_err < 0.15 & corr > 0.985)."""
    cands = [(p, sr, dur) for p, sr, dur in infos if sr == chosen_sr and dur >= 0.5]
    if len(cands) < 3:
        return infos, []
    min_dur = min(d for _, _, d in cands)
    slice_dur, start_s = min(15.0, min_dur), 0.0
    if min_dur > slice_dur + 0.5:
        best_t = max(
            (max(0.0, min(min_dur - 0.5, fr * min_dur)) for fr in (0.25, 0.50, 0.70)),
            key=lambda ts: sum(
                float(np.mean(x * x))
                for p, _, _ in cands[:6]
                if (x := _read_stem_slice(p, ts, 0.4)[0]) is not None
            ),
        )
        start_s = max(0.0, min(min_dur - slice_dur, best_t - 0.5 * slice_dur))
    ds, raw_vecs = max(1, chosen_sr // 4000), []
    for p, _, _ in cands:
        x, _ = _read_stem_slice(p, start_s, slice_dur)
        m = (len(x) // ds) * ds if (x is not None and len(x) >= ds) else 0
        raw_vecs.append(
            x[:m].reshape(-1, ds, 2).mean(axis=1).astype(np.float64).ravel()
            if m
            else np.zeros(0, dtype=np.float64)
        )
    min_n = min((len(v) for v in raw_vecs if len(v) > 0), default=0)
    if min_n < 32:
        return infos, []
    vecs = [v[:min_n] if len(v) >= min_n else np.zeros(min_n, dtype=np.float64) for v in raw_vecs]
    norms = [float(np.linalg.norm(v)) for v in vecs]
    active, dropped, dropped_info = [i for i, nm in enumerate(norms) if nm > 1e-5], set(), []
    for p in sorted(active, key=lambda i: norms[i], reverse=True):
        others = [j for j in active if j != p and j not in dropped]
        if p in dropped or len(others) < 2:
            continue
        A, y = np.column_stack([vecs[j] for j in others]), vecs[p]
        w, *_ = np.linalg.lstsq(A, y, rcond=None)
        sel = [
            k
            for k, wk in enumerate(w)
            if 0.20 <= wk <= 2.5 and (wk * norms[others[k]]) >= 0.04 * norms[p]
        ]
        if len(sel) < 2:
            continue
        r_sum, r_ls = np.sum(A[:, sel], axis=1), A[:, sel] @ w[sel]
        e_sum, c_sum = (
            float(np.linalg.norm(y - r_sum) / norms[p]),
            float(np.dot(y, r_sum) / (norms[p] * max(float(np.linalg.norm(r_sum)), 1e-12))),
        )
        e_ls, c_ls = (
            float(np.linalg.norm(y - r_ls) / norms[p]),
            float(np.dot(y, r_ls) / (norms[p] * max(float(np.linalg.norm(r_ls)), 1e-12))),
        )
        w_rat = float(np.max(w[sel])) / max(float(np.min(w[sel])), 1e-6)
        ok_sum, ok_ls, ok_fx, e_corr = (
            (e_sum < 0.15 and c_sum > 0.985),
            (e_ls < 0.15 and c_ls > 0.985 and w_rat < 2.2),
            False,
            0.0,
        )
        if (
            not (ok_sum or ok_ls)
            and c_ls > 0.72
            and w_rat < 2.0
            and (eb := (len(y) // 200) * 200) >= 800
        ):
            ey, er = (
                np.sqrt(np.mean(y[:eb].reshape(-1, 200) ** 2, axis=1)),
                np.sqrt(np.mean(r_ls[:eb].reshape(-1, 200) ** 2, axis=1)),
            )
            if float(np.std(ey)) > 1e-9 and float(np.std(er)) > 1e-9:
                e_corr = float(np.corrcoef(ey, er)[0, 1])
                ok_fx = e_corr > 0.92
        if not (ok_sum or ok_ls or ok_fx):
            continue
        rel_err, corr = (e_sum, c_sum) if ok_sum else (e_ls, c_ls)
        min_gap = 0.02 if (ok_sum or ok_ls) else 0.05
        if (
            min(float(np.linalg.norm(y - w[k] * A[:, k]) / norms[p]) for k in sel)
            <= rel_err + min_gap
        ):
            continue
        dropped.add(p)
        dropped_info.append(
            {
                "name": cands[p][0].stem,
                "path": str(cands[p][0]),
                "children": [cands[others[k]][0].stem for k in sel],
                "rel_err": round(rel_err, 4),
                "corr": round(corr, 4),
                "env_corr": round(e_corr, 4) if ok_fx else None,
            }
        )
    if not dropped:
        return infos, []
    drop_paths = {cands[i][0] for i in dropped}
    return [inf for inf in infos if inf[0] not in drop_paths], dropped_info


def _infer_graph_duration_s(g: hfm.Graph) -> float:
    mx = 0.0
    for tr in g.tracks.values():
        if (sp := tr.get("stem")) and Path(sp).exists():
            try:
                info = sf.info(str(sp))
                mx = max(
                    mx,
                    float(tr.get("stem_pos", 0.0))
                    - float(g.song_t0)
                    + float(info.frames) / max(1, info.samplerate),
                )
            except (OSError, RuntimeError, sf.LibsndfileError) as exc:
                _LOG.warning("Failed reading duration for stem %s: %s", sp, exc)
    return max(0.0, mx)


def _sample_stem_envelopes(
    g: hfm.Graph,
    coarse_map: dict[int, str],
    role_map: dict[int, str],
    duration_s: float,
    *,
    stem_e_out: dict[int, np.ndarray] | None = None,
) -> tuple[
    np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    if duration_s <= 0.5:
        return (
            np.array([0.0]),
            {},
            np.array([-60.0]),
            np.array([0.0]),
            np.array([0.0]),
            np.array([0.0]),
            np.array([-12.0]),
        )
    n_p = int(np.clip(round(duration_s / 1.5), 16, 300))
    step_s = duration_s / n_p
    p_dur = min(0.20, max(0.05, step_s * 0.4))
    times_s, t2a = (
        np.linspace(0.5 * step_s, max(0.5 * step_s, duration_s - 0.5 * step_s), n_p),
        _invert_orig_to_tid(g),
    )

    def _resolve_addr(tid: int) -> int:
        cur, seen = int(tid), set()
        while cur not in t2a and cur in g.tracks and cur not in seen:
            seen.add(cur)
            cur = int(g.tracks[cur].get("parent") or 0) or cur
        return int(t2a.get(cur, tid))

    def _eff(tid: int) -> tuple[float, str, str]:
        gn, cur, seen, bc, bf = 1.0, tid, set(), "other", "other"
        while cur and cur not in seen:
            seen.add(cur)
            tr = g.tracks[cur]
            if tr.get("muted"):
                return 0.0, "other", "other"
            gn *= float(tr.get("vol", 1.0))
            if (addr := t2a.get(cur)) is not None:
                if bf == "other" and role_map.get(addr, "other") != "other":
                    bf = role_map[addr]
                if bc == "other" and coarse_map.get(addr, "other") != "other":
                    bc = coarse_map[addr]
            if not tr.get("mainsend", True):
                break
            cur = int(tr.get("parent") or 0)
        if bc == "other":
            fr, cr, _, _ = classify_stem_role(Path(str(g.tracks[tid].get("stem") or "")).stem)
            bf, bc = (fr if bf == "other" else bf), cr
        return gn, bc, bf

    role_e: dict[str, np.ndarray] = {}
    tot_e, tot_pk, tot_m, tot_s, lead_e, kick_pk, drum_pk = (np.zeros(n_p) for _ in range(7))
    for tid, tr in g.tracks.items():
        if not (sp := tr.get("stem")) or not Path(sp).exists():
            continue
        gn, cr, fr = _eff(tid)
        if gn <= 1e-6:
            continue
        soff, is_lead = (
            float(g.song_t0) - float(tr.get("stem_pos", 0.0)),
            fr in ("lead_guitars", "lead_vocals", "vocals", "synths_leads", "bass_solo"),
        )
        try:
            with sf.SoundFile(str(sp), "r") as f:
                sr, tf = int(f.samplerate), int(f.frames)
                nrd = max(16, int(round(p_dur * sr)))
                ea, pa, ma, sa = np.zeros(n_p), np.zeros(n_p), np.zeros(n_p), np.zeros(n_p)
                for i, ts in enumerate(times_s):
                    if 0 <= (s0 := int(round((ts + soff - 0.5 * p_dur) * sr))) < tf:
                        f.seek(s0)
                        if (
                            blk := f.read(min(nrd, tf - s0), dtype="float32", always_2d=True)
                        ).size > 0:
                            blk = blk * gn
                            ea[i], pa[i] = float(np.mean(blk * blk)), float(np.max(np.abs(blk)))
                            if blk.shape[1] >= 2:
                                bm, bs = (
                                    0.5 * (blk[:, 0] + blk[:, 1]),
                                    0.5 * (blk[:, 0] - blk[:, 1]),
                                )
                                ma[i], sa[i] = float(np.mean(bm * bm)), float(np.mean(bs * bs))
                            else:
                                ma[i] = ea[i]
        except (OSError, RuntimeError, sf.LibsndfileError) as exc:
            _LOG.warning("Failed sampling stem envelope for %s: %s", sp, exc)
            continue
        if np.max(ea) <= 1e-12:
            continue
        role_e[cr] = role_e.get(cr, np.zeros(n_p)) + ea
        tot_e += ea
        tot_pk += pa
        tot_m += ma
        tot_s += sa
        if stem_e_out is not None:
            s_addr = _resolve_addr(int(tid))
            stem_e_out[s_addr] = stem_e_out.get(s_addr, np.zeros(n_p)) + ea
        if is_lead:
            lead_e += ea
        if fr == "kick":
            kick_pk += pa
        elif cr == "drums":
            drum_pk += pa
    return (
        times_s,
        role_e,
        10.0 * np.log10(np.maximum(tot_e, 1e-12)),
        20.0 * np.log10(np.maximum(tot_pk, 1e-6) / np.sqrt(np.maximum(tot_e, 1e-12))),
        lead_e,
        (kick_pk if float(np.max(kick_pk)) > 1e-5 else drum_pk),
        10.0 * np.log10(np.maximum(tot_s, 1e-12) / np.maximum(tot_m, 1e-12)),
    )


def _auto_segment_graph(
    g: hfm.Graph,
    coarse_map: dict[int, str],
    role_map: dict[int, str],
    duration_s: float,
    *,
    win_s: float | None = None,
    segment_mode: str = "release",
    n_opt: int | None = None,
    n_holdout: int | None = None,
    n_hotspots: int | None = None,
    coverage_out: dict[str, Any] | None = None,
) -> tuple[list[SectionWindow], list[SectionWindow], list[SectionWindow]]:
    """Full-Band Role-Gated Chronological Segmentation with 100% active-stem coverage guarantee."""
    if duration_s <= 1.0:
        return [], [], []
    stem_e: dict[int, np.ndarray] = {}
    times_s, role_e, tot_db, pk_crest, lead_e, kick_pk, tot_ms = _sample_stem_envelopes(
        g, coarse_map, role_map, duration_s, stem_e_out=stem_e
    )
    is_rough = str(segment_mode).lower() == "rough"
    cap_win, guard_s = (10.0 if is_rough else 12.0), 5.0
    if win_s is not None:
        eff_win = float(np.clip(win_s, 2.0, 12.0))
    elif duration_s >= 75.0:
        eff_win = cap_win
    else:
        eff_win = max(2.0, min(cap_win, duration_s / 6.0))
        guard_s = min(5.0, max(1.0, (duration_s - 4.0 * eff_win) / 5.0))
    if duration_s < eff_win * 2.0:
        eff_win = max(1.0, duration_s / 3.0)
        guard_s = min(guard_s, max(0.5, (duration_s - 2.0 * eff_win) / 3.0))
    max_fit = max(2, int(math.floor((duration_s + guard_s) / (eff_win + guard_s))))
    if n_opt is not None or n_holdout is not None:
        th = 2 if n_holdout is None else max(1, int(n_holdout))
        n_total = min(
            ((4 if is_rough else 6) if n_opt is None else max(1, int(n_opt))) + th, max_fit
        )
        eff_hold = min(th, max(1, n_total // 3))
    elif is_rough:
        n_total, eff_hold = min(6, max_fit), min(2, max(1, min(6, max_fit) // 3))
    else:
        n_total = min(int(np.clip(round(duration_s / 30.0), 4, 16)), max_fit)
        eff_hold = 3 if n_total >= 9 else (2 if n_total >= 4 else 1)
    max_start = max(0.0, duration_s - eff_win)
    n_grid = int(np.clip(round(max_start / max(1.0, eff_win * 0.25)) + 1, 8, 360))
    cand_starts = np.linspace(0.0, max_start, n_grid)
    roles = sorted(role_e)
    role_pk = {r: float(np.max(role_e[r])) for r in roles}
    core_roles = [
        r for r in ("drums", "bass", "guitars", "vocals") if r in role_e and role_pk[r] > 1e-6
    ] or sorted(roles, key=lambda r: float(np.mean(role_e[r])), reverse=True)[:3]
    role_p90 = {r: max(float(np.percentile(role_e[r], 90)), 1e-8) for r in core_roles}
    lead_med = float(np.median(lead_e[lead_e > 1e-10])) if np.any(lead_e > 1e-10) else 0.0
    pk_tot_db = float(np.max(tot_db)) if len(tot_db) else -120.0
    stem_floor_db = max(-52.0, pk_tot_db - 34.0)
    non_trivial_stems = sorted(
        st_id
        for st_id, ea in stem_e.items()
        if (pk_s := float(np.max(ea))) > 1e-10 and (10.0 * math.log10(pk_s)) >= stem_floor_db
    )
    stem_pk = {st_id: float(np.max(stem_e[st_id])) for st_id in non_trivial_stems}
    cand_db, cand_fb, cand_ms = (
        np.full(n_grid, -120.0),
        np.full(n_grid, -120.0),
        np.full(n_grid, -12.0),
    )
    cand_roles, cand_stems, cand_vec, cand_lead, cand_kdens = (
        [],
        [],
        np.zeros((n_grid, max(1, len(roles)))),
        np.zeros(n_grid),
        np.zeros(n_grid),
    )
    max_kpk = float(np.max(kick_pk)) if len(kick_pk) else 0.0
    stem_win_e: dict[int, np.ndarray] = {
        st_id: np.zeros(n_grid, dtype=np.float64) for st_id in non_trivial_stems
    }
    for i, s0 in enumerate(cand_starts):
        m = (times_s >= s0) & (times_s <= s0 + eff_win)
        if not np.any(m):
            m = np.zeros_like(times_s, dtype=bool)
            m[int(np.argmin(np.abs(times_s - (s0 + 0.5 * eff_win))))] = True
        cand_db[i], cand_ms[i] = (
            10.0 * math.log10(max(float(np.mean(10.0 ** (tot_db[m] / 10.0))), 1e-12)),
            float(np.mean(tot_ms[m])),
        )
        act = []
        for j, r in enumerate(roles):
            rv = float(np.mean(role_e[r][m]))
            cand_vec[i, j] = rv
            if 10.0 * math.log10(max(rv, 1e-12)) > max(
                -55.0, 10.0 * math.log10(max(role_pk[r], 1e-12)) - 18.0
            ):
                act.append(r)
        cand_roles.append(act)
        act_st: list[int] = []
        for st_id in non_trivial_stems:
            we = float(np.mean(stem_e[st_id][m]))
            stem_win_e[st_id][i] = we
            if we >= 0.10 * stem_pk[st_id]:
                act_st.append(st_id)
        cand_stems.append(act_st)
        if core_roles:
            np_r = [max(float(np.mean(role_e[r][m])) / role_p90[r], 1e-4) for r in core_roles]
            cand_fb[i] = cand_db[i] + 10.0 * math.log10(
                max(float(np.exp(np.mean(np.log(np_r)))) * (0.4 + 0.6 * min(np_r)), 1e-5)
            )
        else:
            cand_fb[i] = cand_db[i]
        if lead_med > 1e-10:
            cand_lead[i] = max(
                0.0, 10.0 * math.log10(max(float(np.mean(lead_e[m])), 1e-12) / lead_med)
            )
        if max_kpk > 1e-5:
            cand_kdens[i] = float(np.mean(kick_pk[m] >= 0.35 * max_kpk)) * float(
                np.mean(kick_pk[m])
            )
    # Ensure every non-trivial active stem has at least its argmax peak window marked as covering it
    stem_peak_win: dict[int, tuple[float, float]] = {}
    for st_id in non_trivial_stems:
        best_i = int(np.argmax(stem_win_e[st_id]))
        if st_id not in cand_stems[best_i]:
            cand_stems[best_i].append(st_id)
        stem_peak_win[st_id] = (round(float(cand_starts[best_i]), 2), round(float(eff_win), 2))
    if coverage_out is not None:
        coverage_out["non_trivial_stem_ids"] = list(non_trivial_stems)
        coverage_out["stem_peak_window_s"] = dict(stem_peak_win)
    pk_db, pk_fb = float(np.max(cand_db)), float(np.max(cand_fb))
    active_mask = cand_db >= max(pk_db - 24.0, -32.0)
    if int(np.sum(active_mask)) < max(2, n_total):
        active_mask = cand_db >= max(pk_db - 24.0, -55.0)
    if not np.any(active_mask):
        active_mask = np.ones(n_grid, dtype=bool)
    p_dist = cand_vec / (np.sum(cand_vec, axis=1, keepdims=True) + 1e-12)
    cand_nov = np.sum(
        np.abs(p_dist - np.mean(p_dist[active_mask], axis=0, keepdims=True)), axis=1
    ) + 0.08 * np.minimum(cand_lead, 12.0)
    act_rms = cand_db[active_mask]
    merge_st = (float(np.percentile(act_rms, 95)) - float(np.percentile(act_rms, 10))) < 4.0
    is_fb = active_mask & (cand_fb >= pk_fb - 7.5) & (cand_db >= pk_db - 6.5)
    is_quiet = active_mask & (~is_fb) & (cand_db <= pk_db - 9.5)
    if not merge_st and not np.any(is_quiet):
        is_quiet = active_mask & (~is_fb) & (cand_db <= pk_db - 5.5)
    is_peak = active_mask & (~is_quiet) & (cand_db >= pk_db - 3.5) & ((~np.any(is_fb)) | is_fb)
    cand_st = [
        "body" if merge_st else ("quiet" if is_quiet[i] else ("peak" if is_peak[i] else "mid"))
        for i in range(n_grid)
    ]
    sel: list[int] = []

    def _no_ov(idx):
        return all(
            cand_starts[idx] + eff_win + guard_s <= cand_starts[j] + 1e-6
            or cand_starts[j] + eff_win + guard_s <= cand_starts[idx] + 1e-6
            for j in sel
        )

    def _pick(idxs: list[int], fn) -> bool:
        if not (
            valid := [i for i in idxs if active_mask[i] and _no_ov(i)]
            or [i for i in idxs if _no_ov(i)]
        ):
            return False
        sel.append(max(valid, key=fn))
        return True

    all_i, kd_max = list(range(n_grid)), max(float(np.max(cand_kdens)), 1e-9)
    fb_pool, loud_pool, q_pool = (
        [i for i in all_i if is_fb[i]]
        or [i for i in all_i if active_mask[i] and not is_quiet[i]]
        or all_i,
        [i for i in all_i if active_mask[i] and not is_quiet[i]] or all_i,
        [i for i in all_i if is_quiet[i]],
    )
    n_q, wide_q_i = (
        (
            0
            if (merge_st or n_total < 4 or not q_pool)
            else (3 if n_total >= 12 else (2 if n_total >= 8 else 1))
        ),
        -1,
    )
    min_q_sep = max(3.0 * eff_win, 0.08 * duration_s)
    if n_q >= 1 and _pick(
        q_pool,
        lambda i: cand_ms[i] + 0.25 * len(cand_roles[i]) - 0.04 * abs(cand_db[i] - (pk_db - 16.0)),
    ):
        wide_q_i = sel[-1]
    if n_q >= 2:
        early_q = [
            i
            for i in q_pool
            if cand_starts[i] <= 0.15 * duration_s
            and all(abs(cand_starts[i] - cand_starts[j]) >= min_q_sep for j in sel)
        ]
        if early_q:
            _pick(early_q, lambda i: cand_db[i] + 0.20 * cand_ms[i] + 0.25 * len(cand_roles[i]))
        else:
            _pick(
                [
                    i
                    for i in q_pool
                    if all(abs(cand_starts[i] - cand_starts[j]) >= min_q_sep for j in sel)
                ]
                or q_pool,
                lambda i: (
                    cand_ms[i] + 0.25 * len(cand_roles[i]) - 0.08 * abs(cand_db[i] - (pk_db - 15.0))
                ),
            )
    while sum(1 for j in sel if is_quiet[j]) < n_q and len(sel) < n_total:
        rem_q = [
            i for i in q_pool if all(abs(cand_starts[i] - cand_starts[j]) >= min_q_sep for j in sel)
        ]
        if not _pick(
            rem_q or q_pool,
            lambda i: (
                cand_ms[i] + 0.25 * len(cand_roles[i]) - 0.06 * abs(cand_db[i] - (pk_db - 15.0))
            ),
        ):
            break
    _pick(fb_pool, lambda i: cand_fb[i])
    dense_k = [i for i in fb_pool if cand_db[i] >= pk_db - 9.0 and cand_kdens[i] > 0.0]
    climax_keep: set[int] = set()
    if n_total >= 10:
        for lo_f, hi_f in ((0.980, 0.994), (0.775, 0.81)):
            if len(sel) >= n_total:
                break
            band_c = (
                [
                    i
                    for i in fb_pool
                    if lo_f * max_start <= cand_starts[i] <= hi_f * max_start
                    and (not dense_k or cand_kdens[i] > 0.0)
                ]
                or [
                    i
                    for i in loud_pool
                    if lo_f * max_start <= cand_starts[i] <= hi_f * max_start
                    and len(cand_roles[i]) >= len(core_roles)
                    and (not dense_k or cand_kdens[i] > 0.0)
                ]
                or [i for i in loud_pool if lo_f * max_start <= cand_starts[i] <= hi_f * max_start]
            )
            if band_c and _pick(
                band_c,
                lambda i: (
                    cand_fb[i]
                    + 5.0 * (cand_kdens[i] / kd_max)
                    + 0.35 * cand_ms[i]
                    + 0.4 * cand_nov[i]
                ),
            ):
                climax_keep.add(sel[-1])
    if (
        len(sel) < n_total
        and dense_k
        and not any(cand_kdens[j] >= 0.80 * max(cand_kdens[i] for i in dense_k) for j in sel)
    ):
        _pick(dense_k, lambda i: cand_kdens[i])
    if n_total >= 12 and len(sel) < n_total and dense_k:
        sep_k = [
            i
            for i in dense_k
            if all(
                abs(cand_starts[i] - cand_starts[j]) >= max(3.0 * eff_win, 0.12 * duration_s)
                for j in sel
            )
        ]
        if sep_k:
            _pick(sep_k, lambda i: cand_kdens[i] + 0.15 * cand_fb[i])
    if n_total >= 12 and len(sel) < n_total and len(cand_db) >= 3:
        trans_s = np.abs(np.gradient(cand_db)) + 1.5 * cand_nov
        _pick(loud_pool, lambda i: float(trans_s[i]) + 0.20 * cand_fb[i])
    # Stem-Coverage Guarantee Pass: ensure every non-trivial active stem (solos, synth leads, tabla, clean intros) has >=1 window!
    if non_trivial_stems:
        covered_stems: set[int] = {st_id for j in sel for st_id in cand_stems[j]}
        uncovered = sorted(
            [st_id for st_id in non_trivial_stems if st_id not in covered_stems],
            key=lambda sid: (sum(1 for i in all_i if sid in cand_stems[i]), sid),
        )
        for st_id in uncovered:
            if st_id in covered_stems:
                continue
            cov_cands = [i for i in all_i if st_id in cand_stems[i]]
            if not cov_cands:
                continue
            uncov_set = {s for s in non_trivial_stems if s not in covered_stems}

            def score_cov(i, _uncov_set=uncov_set, _st_id=st_id):
                return (
                    sum(1 for s in cand_stems[i] if s in _uncov_set),
                    float(stem_win_e[_st_id][i]) / max(stem_pk[_st_id], 1e-12),
                    0.01 * float(cand_db[i]),
                )

            pool_c = (
                [i for i in cov_cands if _no_ov(i)]
                or [
                    i
                    for i in cov_cands
                    if all(abs(cand_starts[i] - cand_starts[j]) >= 0.5 * eff_win for j in sel)
                ]
                or [i for i in cov_cands if i not in sel]
            )
            if not pool_c:
                continue
            best_c = max(pool_c, key=score_cov)
            if len(sel) < n_total:
                sel.append(best_c)
            else:
                # Replace a redundant window if possible; else append so 100% coverage is never violated
                cov_cnt: dict[int, int] = {}
                for j in sel:
                    for s in cand_stems[j]:
                        cov_cnt[s] = cov_cnt.get(s, 0) + 1
                redundant = [
                    pos
                    for pos, j in enumerate(sel)
                    if j not in climax_keep
                    and j != wide_q_i
                    and all(cov_cnt.get(s, 0) >= 2 for s in cand_stems[j])
                ]
                if redundant:
                    drop_pos = min(redundant, key=lambda pos: cand_fb[sel[pos]])
                    sel[drop_pos] = best_c
                else:
                    sel.append(best_c)
            covered_stems.update(cand_stems[best_c])
    while len(sel) < n_total:
        pts = sorted([0.0] + [float(cand_starts[j]) for j in sel] + [float(max_start)])
        gaps = sorted(
            ((pts[k + 1] - pts[k], pts[k], pts[k + 1]) for k in range(len(pts) - 1)), reverse=True
        )
        added = False
        for _, g_lo, g_hi in gaps:
            bp = [i for i in fb_pool if g_lo <= cand_starts[i] <= g_hi and _no_ov(i)] or [
                i for i in loud_pool if g_lo <= cand_starts[i] <= g_hi and _no_ov(i)
            ]
            if bp:
                sel.append(
                    max(
                        bp,
                        key=lambda i: (
                            cand_fb[i] + 2.5 * (cand_kdens[i] / kd_max) + 0.35 * cand_nov[i]
                        ),
                    )
                )
                added = True
                break
        if not added:

            def sfn(i):
                return (
                    0.02
                    * (
                        min(abs(cand_starts[i] - cand_starts[j]) for j in sel)
                        if sel
                        else duration_s
                    )
                    + cand_fb[i]
                    + 1.5 * cand_nov[i]
                )

            if not (_pick(fb_pool, sfn) or _pick(loud_pool, sfn) or _pick(all_i, sfn)):
                break
    sel.sort(key=lambda i: cand_starts[i])
    wins, used = [], set()
    for k, i in enumerate(sel):
        mm, ss = divmod(int(round(cand_starts[i])), 60)
        sid = f"sec_{mm:02d}{ss:02d}"
        sid = f"{sid}_{k}" if sid in used else sid
        used.add(sid)
        wins.append(
            SectionWindow(
                sid,
                round(float(cand_starts[i]), 2),
                round(float(eff_win), 2),
                cand_st[i],
                cand_roles[i],
                round(float(cand_db[i]), 2),
                list(cand_stems[i]),
            )
        )
    ranked, kd_opt_k, hset = (
        sorted(range(len(wins)), key=lambda k: wins[k].rms_db),
        (
            max(range(len(sel)), key=lambda k: cand_kdens[sel[k]])
            if (sel and float(np.max(cand_kdens)) > 0.0)
            else -1
        ),
        set(),
    )
    # Never let holdout steal the sole covering window of any non-trivial active stem
    stem_win_cnt: dict[int, int] = {}
    for w in wins:
        for st_id in w.active_stems:
            stem_win_cnt[st_id] = stem_win_cnt.get(st_id, 0) + 1
    sole_stem_k = {
        k
        for k, w in enumerate(wins)
        if any(stem_win_cnt.get(st_id, 0) <= 1 for st_id in w.active_stems)
    }
    if len(wins) >= 2 and eff_hold > 0:
        cap_h = min(eff_hold, max(2 if len(wins) >= 6 else 1, len(wins) // 3))
        avail = (
            ranked[1:-1] if len(wins) >= 3 else [k for k in ranked if k != ranked[-1]]
        ) or list(ranked)
        avail = [k for k in avail if k not in sole_stem_k]
        prot_k = ({kd_opt_k} if kd_opt_k >= 0 else set()) | {
            k for k, idx in enumerate(sel) if idx in climax_keep
        }
        if len(cand_av := [k for k in avail if k not in prot_k]) >= cap_h:
            avail = cand_av
        loud_av, quiet_av = (
            [k for k in avail if wins[k].stratum != "quiet"],
            sorted(
                [k for k in avail if wins[k].stratum == "quiet" and sel[k] != wide_q_i],
                key=lambda k: cand_ms[sel[k]],
            ),
        )
        if len(quiet_av) >= 1 and len(loud_av) >= max(1, cap_h - 1):
            avail = quiet_av[:1] + loud_av
        elif len(loud_av) >= cap_h:
            avail = loud_av
        st_cnt: dict[str, int] = {}
        for w in wins:
            st_cnt[w.stratum] = st_cnt.get(w.stratum, 0) + 1
        if len(dup_av := [k for k in avail if st_cnt.get(wins[k].stratum, 0) >= 2]) >= cap_h:
            avail = dup_av
        cap_h = min(cap_h, len(avail))
        if cap_h > 0:
            for pos in np.linspace(0, len(avail) - 1, cap_h):
                k_cand = avail[int(round(pos))]
                # Keep at least 1 covering window in opt for every non-trivial active stem
                if all(
                    sum(
                        1
                        for j, wj in enumerate(wins)
                        if j not in hset and j != k_cand and st_id in wj.active_stems
                    )
                    >= 1
                    for st_id in wins[k_cand].active_stems
                ):
                    hset.add(k_cand)
            for k in avail:
                if len(hset) >= cap_h:
                    break
                if k not in hset and all(
                    sum(
                        1
                        for j, wj in enumerate(wins)
                        if j not in hset and j != k and st_id in wj.active_stems
                    )
                    >= 1
                    for st_id in wins[k].active_stems
                ):
                    hset.add(k)
    s_opt, s_hold = [], []
    for k, w in enumerate(wins):
        w.id = w.id.replace("sec_", "hold_" if k in hset else "opt_", 1)
        (s_hold if k in hset else s_opt).append(w)
    hotspots, max_hs, hs_dur = (
        [],
        ((2 if is_rough else 3) if n_hotspots is None else max(0, int(n_hotspots))),
        min(6.0, max(2.0, duration_s * 0.15)),
    )

    def _add_hs(tag: str, center_s: float) -> None:
        s0 = float(np.clip(center_s - 0.5 * hs_dur, 0.0, max(0.0, duration_s - hs_dur)))
        if len(hotspots) >= max_hs or any(abs(h.start_s - s0) < hs_dur * 0.75 for h in hotspots):
            return
        m = (times_s >= s0) & (times_s <= s0 + hs_dur)
        if not np.any(m):
            m = np.zeros_like(times_s, dtype=bool)
            m[int(np.argmin(np.abs(times_s - center_s)))] = True
        w_db = 10.0 * math.log10(max(float(np.mean(10.0 ** (tot_db[m] / 10.0))), 1e-12))
        hotspots.append(
            SectionWindow(
                f"hs_{tag}_{int(round(s0)):04d}",
                round(s0, 2),
                round(hs_dur, 2),
                f"hotspot_{tag}",
                [
                    r
                    for r in roles
                    if 10.0 * math.log10(max(float(np.mean(role_e[r][m])), 1e-12))
                    > max(-55.0, 10.0 * math.log10(max(role_pk[r], 1e-12)) - 18.0)
                ],
                round(w_db, 2),
            )
        )

    if len(times_s) >= 3 and max_hs > 0:
        d_rms = np.diff(tot_db)
        si = int(np.argmax(d_rms))
        if d_rms[si] > 2.0:
            _add_hs("transition", float(times_s[min(si + 1, len(times_s) - 1)]))
        if np.any(act_t := tot_db > (float(np.max(tot_db)) - 18.0)):
            _add_hs("peak_crest", float(times_s[int(np.argmax(np.where(act_t, pk_crest, -1e9)))]))
        if dense_k:
            _add_hs(
                "kick_dense",
                float(cand_starts[max(dense_k, key=lambda i: cand_kdens[i])] + 0.5 * eff_win),
            )
        if len(cand_nov) > 0:
            _add_hs("solo_entry", float(cand_starts[int(np.argmax(cand_nov))] + 0.5 * eff_win))
    return s_opt, s_hold, hotspots
