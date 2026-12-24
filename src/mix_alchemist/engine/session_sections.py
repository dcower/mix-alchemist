"""Section windowing, auto-segmentation, and real-LUFS pre-master stratification."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from reaper_kit.render import renderer as hfm

from mix_alchemist.engine.session_ingest import (
    _invert_orig_to_tid,
    classify_stem_role,
)

_LOG = logging.getLogger(__name__)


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
