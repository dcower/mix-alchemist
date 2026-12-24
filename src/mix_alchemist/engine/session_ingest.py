"""Stem-role classification, sub-bus discovery, and redundant-bus deduplication for SongSession."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from reaper_kit.render import renderer as hfm

from mix_alchemist.engine.dsp_utils import (
    _read_stem_slice,
    compute_acoustic_fingerprint,
)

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
