"""Alchemist 2.0 unified end-to-end mix orchestrator and CLI (5-stage linear DAG)."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import inspect
import json
import logging
import math
import re
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import soundfile as sf
import torch

from mix_alchemist.engine.contracts import (
    RefMetaContract,
    Stage1Context,
    Stage3BOutput,
    Stage3Output,
    Stage4Output,
    Stage5Output,
)

_FORBIDDEN_JSFX = ("_quiet_", "macro_arc")
_FX_MUTATION_OPS = frozenset(
    {"bypass_fx", "set_jsfx_slider", "set_jsfx_sliders", "insert_parmenv", "remove_fx"}
)
_DEHARSH_ROLES = frozenset(
    {
        "rhythm_guitars",
        "rhythm_gtr",
        "guitars",
        "guitar",
        "lead_guitars",
        "lead_guitar",
        "cymbals",
        "overheads",
        "vocals",
        "lead_vocal",
        "lead_vocals",
    }
)


def _lazy(name: str, *, pkg: str = "mix_alchemist.engine", required: bool = True) -> Any:
    try:
        return importlib.import_module(f"{pkg}.{name}" if pkg else name)
    except ImportError:
        if required:
            raise
        return None


@dataclass
class Alchemist2Config:
    input_path: Path
    out_dir: Path
    ref_paths: tuple[Path, ...] = ()
    mode: str = "standard"
    device: str = "auto"
    director_plan_path: Path | None = None
    no_director: bool = False
    user_pref_path: Path | None = None
    hypernet_ckpt: Path | None = None
    use_hypernet: bool = True
    use_auto_curves: bool = True
    use_neural_control_field: bool = True
    use_fdn: bool = True
    use_deharsh: bool = True
    use_unmask: bool = True
    graph_mode: str = "auto"
    use_stage3b_polish: bool | None = None
    polish_solver: str = "scbo"
    extended_bus_fx: bool = False
    target_lufs: float | None = None
    render_final: bool | None = None
    export_pref_ui: bool = False
    refresh_meta_metrics: bool = False
    dry_run: bool = False
    raw_strip: bool = False
    seed: int = 42
    steps: int | None = None
    lr: float = 0.065
    lasso_lam: float = 0.25
    song_name: str | None = None
    protected_fx: tuple[dict[str, Any], ...] = ()
    unlock_vst: str | None = None
    source_rpp: Path | None = None
    vst_tracks: tuple[int, ...] = ()
    parent_dir: Path | None = None
    vst_nodes: Mapping[int, Any] | None = None
    cab_ir_bank: Path | None = None
    critiques: tuple[str, ...] = ()
    critique_file: Path | None = None
    critique_memory_path: Path | None = None
    neutralize_audit_only: bool = False
    skip_stage5_audit: bool = False
    use_asha_soup: bool = False

    def __post_init__(self) -> None:
        if self.steps is None:
            self.steps = 24 if self.mode == "fast" else 36


@dataclass
class Alchemist2Result:
    song_name: str
    mode: str
    dry_run: bool
    recipe_path: str
    report_path: str
    pref_ui_path: str | None
    mix_score_v2: dict[str, float]
    artist_fx_audit: dict[str, Any]
    stages: list[str]
    diagnostics: dict[str, Any] = field(default_factory=dict)


def assert_artist_fx_safe(
    ops: Sequence[Mapping[str, Any]],
    protected_fx: Sequence[Mapping[str, Any]] = (),
    *,
    src_rpp: Path | None = None,
    recipe_path: Path | None = None,
) -> dict[str, Any]:
    """Enforce zero automated artist-FX touches and zero legacy reactive JSFX."""
    slots = {
        (int(it["track"]), int(it.get("fx", it.get("fx_idx"))))
        for it in protected_fx
        if "track" in it and (it.get("fx") is not None or it.get("fx_idx") is not None)
    }
    names = {
        (int(it["track"]), str(it.get("fx_name") or it.get("name") or "").strip().lower())
        for it in protected_fx
        if "track" in it and str(it.get("fx_name") or it.get("name") or "").strip()
    }
    violations: list[str] = []
    for i, op in enumerate(ops):
        js = str(op.get("js_path", "")).lower()
        if any(f in js for f in _FORBIDDEN_JSFX):
            violations.append(f"op[{i}]: forbidden reactive JSFX '{js}'")
        if str(op.get("op", "")) in _FX_MUTATION_OPS and op.get("track") is not None:
            t, fx_i, fx_m = (
                int(op["track"]),
                op.get("fx", op.get("fx_idx")),
                str(op.get("fx_match") or op.get("fx_name") or "").strip().lower(),
            )
            if fx_i is not None and (t, int(fx_i)) in slots:
                violations.append(f"op[{i}]: touches protected artist FX (T{t} #{int(fx_i)})")
            if fx_m and any(pt == t and (nm in fx_m or fx_m in nm) for pt, nm in names):
                violations.append(f"op[{i}]: touches protected artist FX '{fx_m}' on T{t}")
    rpp_lint: dict[str, Any] | None = None
    if (
        src_rpp is not None
        and Path(src_rpp).exists()
        and (sp := _lazy("splicer", pkg="reaper_kit.rpp", required=False))
    ):
        rpp_lint = sp.lint_recipe({"iteration": "alchemist2", "ops": list(ops)}, src_rpp=src_rpp)
        violations.extend(f"rpp_lint: {e}" for e in rpp_lint.get("errors", ()))
        if recipe_path is not None and Path(recipe_path).exists():
            violations.extend(
                f"artist_fx_audit: {v}"
                for v in sp.audit_recipe_artist_fx_touches(src_rpp, recipe_path).get(
                    "violations", ()
                )
            )
    if violations:
        raise ValueError("Artist-FX / recipe safety violation: " + "; ".join(violations[:6]))
    return {
        "passed": True,
        "op_count": len(ops),
        "protected_slots": len(slots) + len(names),
        "violations": [],
        "rpp_lint": rpp_lint,
    }


def _load_stereo_stem(path: Path, target_sr: int, max_samples: int | None = None) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = (data.T if data.shape[1] >= 2 else np.repeat(data.T, 2, axis=0))[:2]
    if sr != target_sr and x.shape[1] > 1:
        xq, xp = (
            np.linspace(
                0.0, 1.0, max(1, int(round(x.shape[1] * target_sr / sr))), dtype=np.float64
            ),
            np.linspace(0.0, 1.0, x.shape[1], dtype=np.float64),
        )
        x = np.stack([np.interp(xq, xp, x[c]).astype(np.float32) for c in range(2)], axis=0)
    return x[:, :max_samples] if (max_samples is not None and x.shape[1] > max_samples) else x


def _load_user_pref_vec(path: Path | None) -> np.ndarray | None:
    if path is None:
        return None
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return np.asarray(raw, dtype=np.float32)
    for k in ("w_phys_resid", "user_pref_vec", "w_stem_8d", "delta_w_pc", "w_pc"):
        if isinstance(raw.get(k), list):
            return np.asarray(raw[k], dtype=np.float32)
    raise ValueError(f"Unrecognized user preference JSON schema in {path}")


def _stem_win_rms_db(
    sess: Any,
    st_id: int,
    start_s: float,
    dur_s: float,
    cache: dict[tuple[int, float, float], float | None],
) -> float | None:
    key = (int(st_id), round(float(start_s), 2), round(float(dur_s), 2))
    if key in cache:
        return cache[key]
    bg = getattr(sess, "base_graph", None)
    if bg is None or not getattr(bg, "tracks", None):
        cache[key] = None
        return None
    o2t = getattr(bg, "orig_to_tid", None) or {}
    tids = (
        [int(o2t[st_id])]
        if int(st_id) in o2t
        else ([int(st_id)] if int(st_id) in bg.tracks else [])
    )
    paths = [
        (
            str(bg.tracks[t]["stem"]),
            float(getattr(bg, "song_t0", 0.0)) - float(bg.tracks[t].get("stem_pos", 0.0)),
        )
        for t in tids
        if t in bg.tracks and bg.tracks[t].get("stem") and Path(str(bg.tracks[t]["stem"])).exists()
    ]
    if not paths:
        cache[key] = None
        return None
    tot_e = 0.0
    for sp, soff in paths:
        try:
            with sf.SoundFile(sp, "r") as f:
                fsr, tf = int(f.samplerate), int(f.frames)
                s0 = max(0, int(round((float(start_s) + soff) * fsr)))
                n_fr = min(max(1, int(round(float(dur_s) * fsr))), max(0, tf - s0))
                if n_fr > 0:
                    f.seek(s0)
                    blk = f.read(n_fr, dtype="float32", always_2d=True)
                    if blk.size > 0:
                        tot_e += float(np.mean(blk.astype(np.float64) ** 2))
        except (OSError, RuntimeError, sf.LibsndfileError):
            pass
    val = (10.0 * math.log10(max(tot_e, 1e-12))) if tot_e > 0.0 else -120.0
    cache[key] = val
    return val


def _select_train_sections(sess: Any, n_win: int = 14) -> list[tuple[str, float, float, str]]:
    """Stratified 12-16 window coverage bank guaranteeing >=1 active window within 12 dB of peak RMS per stem."""
    secs = list(sess.sections_opt) or list(sess.all_sections())
    all_secs = list(sess.all_sections()) if hasattr(sess, "all_sections") else list(secs)
    if secs:
        quiet = [s for s in secs if getattr(s, "stratum", "") == "quiet"]
        climax = [s for s in secs if getattr(s, "stratum", "") in ("peak", "climax")]
        mid = [s for s in secs if s not in quiet and s not in climax]
        picked: list[Any] = []
        q_cap, c_cap = (
            min(1 if n_win <= 4 else 3, len(quiet)),
            min(
                max(1, n_win - min(1 if n_win <= 4 else 3, len(quiet))) if n_win <= 4 else 9,
                len(climax),
            ),
        )
        for grp, cap in (
            (quiet, q_cap),
            (sorted(climax, key=lambda s: float(getattr(s, "rms_db", -60.0)), reverse=True), c_cap),
            (sorted(mid, key=lambda s: float(getattr(s, "rms_db", -60.0)), reverse=True), n_win),
        ):
            for s in grp[:cap]:
                if len(picked) < n_win and s not in picked:
                    picked.append(s)
        for s in sorted(secs, key=lambda s: float(getattr(s, "rms_db", -60.0)), reverse=True):
            if len(picked) < n_win and s not in picked:
                picked.append(s)
        req_stems: list[int] = sorted(
            {int(t) for t in (getattr(sess, "non_trivial_stem_ids", None) or ())}
            | {int(t) for s in all_secs for t in (getattr(s, "active_stems", None) or ())}
        )
        extra_cov: list[tuple[str, float, float, str]] = []
        if req_stems:
            peak_wins: Mapping[int, tuple[float, float]] = (
                getattr(sess, "stem_peak_window_s", None) or {}
            )
            peak_rms_attr: Mapping[int, float] = getattr(sess, "stem_peak_rms_db", None) or {}
            cand_pool, rms_cache = list(secs) + [s for s in all_secs if s not in secs], {}

            def _sec_stem_rms(s: Any, st_id: int) -> float | None:
                m = getattr(s, "stem_rms_db", None)
                if isinstance(m, Mapping) and st_id in m:
                    return float(m[st_id])
                return _stem_win_rms_db(sess, st_id, float(s.start_s), float(s.dur_s), rms_cache)

            stem_pk_db: dict[int, float | None] = {}
            for st_id in req_stems:
                vals = [float(peak_rms_attr[st_id])] if st_id in peak_rms_attr else []
                if st_id in peak_wins:
                    pv = _stem_win_rms_db(
                        sess, st_id, peak_wins[st_id][0], peak_wins[st_id][1], rms_cache
                    )
                    if pv is not None:
                        vals.append(pv)
                for s in cand_pool:
                    if st_id in (getattr(s, "active_stems", None) or ()) or isinstance(
                        getattr(s, "stem_rms_db", None), Mapping
                    ):
                        sv = _sec_stem_rms(s, st_id)
                        if sv is not None:
                            vals.append(sv)
                stem_pk_db[st_id] = max(vals) if vals else None

            def _covers(s: Any, st_id: int) -> bool:
                pk_db = stem_pk_db.get(st_id)
                if pk_db is not None and pk_db > -80.0:
                    sv = _sec_stem_rms(s, st_id)
                    if sv is not None:
                        return sv >= pk_db - 12.0
                return st_id in (getattr(s, "active_stems", None) or ())

            covered: set[int] = {
                st_id for st_id in req_stems if any(_covers(s, st_id) for s in picked)
            }
            for st_id in [t for t in req_stems if t not in covered]:
                if st_id in covered:
                    continue
                matches = [s for s in cand_pool if s not in picked and _covers(s, st_id)]
                if matches:
                    uncov_set = {t for t in req_stems if t not in covered}
                    best_s = max(
                        matches,
                        key=lambda s: (
                            sum(1 for t in uncov_set if _covers(s, t)),
                            float(_sec_stem_rms(s, st_id) or getattr(s, "rms_db", -60.0)),
                        ),
                    )
                    if len(picked) < n_win:
                        picked.append(best_s)
                    else:
                        stem_cnt = {t: sum(1 for sp in picked if _covers(sp, t)) for t in req_stems}
                        peak_cnt = sum(
                            1 for sp in picked if getattr(sp, "stratum", "") in ("peak", "climax")
                        )
                        redundant = [
                            idx
                            for idx, sp in enumerate(picked)
                            if all(
                                stem_cnt.get(int(t), 0) >= 2 for t in req_stems if _covers(sp, t)
                            )
                            and (
                                getattr(sp, "stratum", "") not in ("peak", "climax")
                                or peak_cnt >= 2
                            )
                        ]
                        if redundant:
                            picked[
                                min(
                                    redundant,
                                    key=lambda idx: float(getattr(picked[idx], "rms_db", -60.0)),
                                )
                            ] = best_s
                        else:
                            picked.append(best_s)
                    covered.update(t for t in req_stems if _covers(best_s, t))
                elif st_id in peak_wins:
                    st0, dur0 = float(peak_wins[st_id][0]), float(peak_wins[st_id][1])
                    if not any(abs(st0 - float(ex[1])) < 2.0 for ex in extra_cov):
                        extra_cov.append((f"cov_t{st_id}", st0, dur0, "mid"))
                    covered.add(st_id)
        out = [
            (str(s.id), float(s.start_s), float(s.dur_s), str(getattr(s, "stratum", "mid")))
            for s in picked
        ] + extra_cov
        return sorted(out, key=lambda tup: tup[1])
    dur = max(1.0, float(sess.duration_s))
    w = min(12.0, dur)
    return (
        [("win_00", 0.0, dur, "peak")]
        if dur <= w + 1.0
        else [
            (f"win_{i:02d}", float(st), w, "mid")
            for i, st in enumerate(
                np.linspace(0.0, max(0.0, dur - w), min(n_win, max(1, int(dur // w))))
            )
        ]
    )


def _select_stratified_window_indices(strata: Sequence[str], max_windows: int = 4) -> list[int]:
    """Select up to `max_windows` stratified window indices covering quiet/mid/loud/peak."""
    n_tot = len(strata)
    cap = max(1, min(int(max_windows), n_tot))
    if n_tot <= cap:
        return list(range(n_tot))
    picked: list[int] = []
    for tags in (("quiet",), ("mid", "steady", "transition"), ("loud",), ("peak", "climax")):
        if len(picked) >= cap:
            break
        if matches := [
            i for i, st in enumerate(strata) if str(st).lower() in tags and i not in picked
        ]:
            picked.append(matches[len(matches) // 2])
    for i in np.linspace(0, n_tot - 1, num=n_tot, dtype=int).tolist():
        if len(picked) >= cap:
            break
        if i not in picked:
            picked.append(int(i))
    return sorted(picked)


def _make_stratified_minibatch_sampler(
    strata: Sequence[str], batch_size: int = 6, seed: int = 42
) -> Any:
    """Return deterministic full-coverage stratified sampler pairing quiet + non-quiet on EVERY micro-batch.

    When both `quiet` and non-quiet (`mid`/`peak`) windows exist and `batch_size >= 2`, every
    micro-batch includes at least 1 `quiet` window paired with non-quiet windows cycled without
    replacement across interleaved `mid` and `peak` pools. This guarantees `diff_macro_arc`
    receives live quiet-vs-loud contrast gradients on 100% of micro-batches while achieving
    100% coverage of all `mid`, `peak`, and `quiet` windows.
    """
    n_tot = len(strata)
    bs = max(1, int(batch_size))
    if n_tot <= bs:
        return None
    q_base = [i for i, st in enumerate(strata) if str(st).lower() == "quiet"]
    p_base = [i for i, st in enumerate(strata) if str(st).lower() in ("peak", "climax")]
    m_base = [i for i, st in enumerate(strata) if i not in q_base and i not in p_base]
    non_q_groups = [(off, grp) for off, grp in ((0.0, m_base), (0.5, p_base)) if grp]
    rng = np.random.default_rng(int(seed))
    cached_batches: list[list[int]] = []

    if q_base and non_q_groups and bs >= 2:
        q_pool: list[int] = []
        non_q_pool: list[int] = []
        p_pool: list[int] = []
        n_q_take = min(len(q_base), 1 if bs <= 3 else max(1, bs // 4))

        def _refill_q() -> None:
            q_pool.extend(int(i) for i in rng.permutation(q_base))

        def _refill_non_q() -> None:
            placed: list[tuple[float, int, int]] = []
            for g_ord, (off, grp) in enumerate(non_q_groups):
                perm = [int(i) for i in rng.permutation(grp)]
                m = len(perm)
                for j, idx in enumerate(perm):
                    placed.append(((j + off) / float(m), g_ord, idx))
            placed.sort(key=lambda tup: (tup[0], tup[1]))
            non_q_pool.extend(idx for _, _, idx in placed)

        def _refill_p() -> None:
            p_pool.extend(int(i) for i in rng.permutation(p_base))

        def _pop_unique(pool: list[int], refill_fn: Any, chosen: list[int]) -> int:
            deferred: list[int] = []
            while True:
                if not pool:
                    refill_fn()
                nxt = pool.pop(0)
                if nxt not in chosen:
                    if deferred:
                        pool[:0] = deferred
                    return nxt
                deferred.append(nxt)

        def _sample(step: int) -> list[int]:
            target_s = max(0, int(step))
            while len(cached_batches) <= target_s:
                chosen: list[int] = []
                for _ in range(n_q_take):
                    chosen.append(_pop_unique(q_pool, _refill_q, chosen))
                need_non_q = bs - len(chosen)
                for _ in range(need_non_q):
                    chosen.append(_pop_unique(non_q_pool, _refill_non_q, chosen))
                # For bs >= 3, guarantee at least 1 peak window when peak windows exist
                if bs >= 3 and p_base and not any(idx in p_base for idx in chosen):
                    pk_idx = _pop_unique(p_pool, _refill_p, chosen)
                    # Replace the last non-quiet slot and push it back to front of non_q_pool
                    replaced = chosen.pop()
                    non_q_pool.insert(0, replaced)
                    if pk_idx in non_q_pool:
                        non_q_pool.remove(pk_idx)
                    chosen.append(pk_idx)
                cached_batches.append(sorted(chosen))
            return list(cached_batches[target_s])

        return _sample

    groups = [(off, grp) for off, grp in ((0.0, q_base), (0.33, m_base), (0.67, p_base)) if grp]
    flat_pool: list[int] = []

    def _refill_epoch() -> None:
        placed: list[tuple[float, int, int]] = []
        for g_ord, (off, grp) in enumerate(groups):
            perm = [int(i) for i in rng.permutation(grp)]
            m = len(perm)
            for j, idx in enumerate(perm):
                pos = (j + off) / float(m)
                placed.append((pos, g_ord, idx))
        placed.sort(key=lambda tup: (tup[0], tup[1]))
        flat_pool.extend(idx for _, _, idx in placed)

    def _sample_fallback(step: int) -> list[int]:
        target_s = max(0, int(step))
        while len(cached_batches) <= target_s:
            chosen: list[int] = []
            deferred: list[int] = []
            while len(chosen) < bs:
                if not flat_pool:
                    _refill_epoch()
                nxt = flat_pool.pop(0)
                if nxt not in chosen:
                    chosen.append(nxt)
                else:
                    deferred.append(nxt)
            if deferred:
                flat_pool[:0] = deferred
            cached_batches.append(sorted(chosen))
        return list(cached_batches[target_s])

    return _sample_fallback


def _safe_apply_ops(g: Any, ops: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for o in ops:
        if o.get("op") in ("insert_vol_automation", "insert_parmenv"):
            continue
        try:
            g.apply_ops([o])
            kept.append(dict(o))
        except KeyError:
            if o.get("op") not in ("set_fx_bypass", "bypass_fx") and (
                o.get("track") in g.orig_to_tid or o.get("track") in (None, 0)
            ):
                raise
    return kept


def _resolve_orig(g: Any, tid2orig: Mapping[int, int], tid: int) -> int:
    cur, seen = int(tid), set()
    while cur not in tid2orig and cur in g.tracks and cur not in seen:
        seen.add(cur)
        cur = int(g.tracks[cur].get("parent") or 0) or cur
    return tid2orig.get(cur, int(tid))


def _stage1_ingest_and_director(cfg: Alchemist2Config) -> Stage1Context:
    ss, inp = _lazy("song_session"), Path(cfg.input_path).expanduser().resolve()
    sess = (ss.SongSession.from_wav_dir if inp.is_dir() else ss.SongSession.from_frozen_rpp)(
        inp, song_name=cfg.song_name, run_hygiene=not cfg.dry_run, auto_segment=not cfg.dry_run
    )
    bg = sess.base_graph
    tid2orig = {int(v): int(k) for k, v in (getattr(bg, "orig_to_tid", {}) or {}).items()}
    has_omap = bool(tid2orig)
    leaves_by_orig: dict[int, dict[str, Any]] = {}
    for tid, tr in sorted(bg.tracks.items()):
        ti, sp, nm = int(tid), tr.get("stem"), str(tr.get("name") or f"stem_{tid}")
        if not sp:
            continue
        if not Path(sp).exists() or tr.get("muted"):
            continue
        if ti in tid2orig:
            orig, was_m = tid2orig[ti], True
        else:
            orig, was_m = ((10000 + ti) if has_omap else ti), False
            if isinstance(getattr(bg, "orig_to_tid", None), dict):
                bg.orig_to_tid[orig] = ti
            tid2orig[ti] = orig
        if orig in leaves_by_orig:
            leaves_by_orig[orig]["stem_paths"].append(str(sp))
            continue
        t_eff = int(bg.orig_to_tid.get(orig, ti)) if getattr(bg, "orig_to_tid", None) else ti
        tr_eff = bg.tracks.get(t_eff, tr)
        if orig in sess.role_map:
            fine, coarse = (
                str(sess.role_map[orig]),
                str(sess.coarse_role_map.get(orig, sess.role_map[orig])),
            )
        elif was_m:
            fine, coarse = (
                str(sess.role_map.get(t_eff, "other")),
                str(sess.coarse_role_map.get(t_eff, sess.role_map.get(t_eff, "other"))),
            )
        else:
            fine, coarse, _, _ = ss.classify_stem_role(
                str(tr_eff.get("name") or Path(str(sp)).stem)
            )
            if coarse == "other":
                coarse = str(
                    sess.coarse_role_map.get(
                        _resolve_orig(bg, tid2orig, int(tr_eff.get("parent") or 0)), coarse
                    )
                )
            sess.role_map[orig], sess.coarse_role_map[orig] = str(fine), str(coarse)
        leaves_by_orig[orig] = {
            "tid": t_eff,
            "orig": orig,
            "name": str(tr_eff.get("name") or nm),
            "stem": str(sp),
            "stem_paths": [str(sp)],
            "is_frozen": False,
            "is_bus": False,
            "role": fine,
            "coarse": coarse,
            "vol_db": round(20.0 * math.log10(max(float(tr_eff.get("vol", 1.0)), 1e-6)), 4),
        }
    leaves = list(leaves_by_orig.values())
    if not leaves:
        raise ValueError(f"No readable stem WAV files found for {inp}")

    ref_meta_raw: dict[str, Any] = {
        "ref_lufs_target": -11.5,
        "ref_ms_floor_db": -5.5,
        "ref_ms_ceil_db": -3.5,
        "ref_plr_min_db": 9.5,
        "ref_plr_max_db": 14.0,
        "sub_mono_min": 0.85,
        "adaptive_tolerances": {},
        "ref_profile": None,
        "diff_ref_bundle": None,
        "master_rails": {},
        "ref_paths": tuple(cfg.ref_paths),
    }
    if cfg.ref_paths:
        prof = _lazy("reference_profiler").compile_reference_profile(
            [str(p) for p in cfg.ref_paths],
            use_neural=not cfg.dry_run,
            sr=sess.sr,
            fast_mode=(cfg.mode == "fast"),
        )
        tol = dict(getattr(prof, "adaptive_tolerances", None) or {})
        drb = prof.to_diff_ref_bundle() if hasattr(prof, "to_diff_ref_bundle") else None
        ref_meta_raw.update(
            {
                "ref_lufs_target": float(getattr(prof, "ref_lufs", -11.5)),
                "ref_ms_floor_db": float(getattr(prof, "ref_ms_floor_db", -5.5)),
                "ref_ms_ceil_db": float(getattr(prof, "ref_ms_ceil_db", -3.5)),
                "ref_plr_min_db": float(getattr(prof, "ref_plr_min_db", 9.5)),
                "ref_plr_max_db": float(getattr(prof, "ref_plr_max_db", 14.0)),
                "sub_mono_min": float(tol.get("sub_mono_min", 0.85)),
                "adaptive_tolerances": tol,
                "ref_profile": prof,
                "diff_ref_bundle": drb,
                "master_rails": dict(getattr(prof, "master_rails", None) or {}),
            }
        )
    if cfg.target_lufs is not None:
        ref_meta_raw["ref_lufs_target"] = float(cfg.target_lufs)
    ref_meta = RefMetaContract.from_mapping(ref_meta_raw)

    vst_summary: dict[str, Any] = {"enabled": False}
    if cfg.vst_nodes:
        vst_summary = {
            "enabled": True,
            "mode": "live_tr_ara",
            "unlock_vst": str(cfg.unlock_vst or "prebuilt"),
            "mounted": sorted(int(k) for k in cfg.vst_nodes),
        }
    elif cfg.unlock_vst and not cfg.dry_run and not inp.is_dir():
        vst_summary = _lazy("vst_live_node").prepare_live_vst_plan(
            cfg, sess, leaves, list(sess.protected_fx) + [dict(p) for p in cfg.protected_fx]
        )

    protected, director_ops, director_plan, director_report = (
        list(sess.protected_fx) + [dict(p) for p in cfg.protected_fx],
        [],
        None,
        {"enabled": False},
    )
    if cfg.director_plan_path is not None and not cfg.no_director:
        md = _lazy("mix_director")
        director_plan = json.loads(Path(cfg.director_plan_path).read_text(encoding="utf-8"))
        if sess.src_rpp and Path(sess.src_rpp).exists():
            manifest = md.build_blind_manifest(sess.src_rpp, song_name=sess.song_name)
        else:
            rpp_tr = [
                {
                    "idx": tid2orig.get(int(tid), int(tid)),
                    "name": tr.get("name", f"T{tid}"),
                    "bus": bool(tr.get("isbus")),
                    "parent": tid2orig.get(int(tr["parent"]), int(tr["parent"]))
                    if tr.get("parent")
                    else None,
                    "fx": [
                        {
                            "slot": i + 1,
                            "name": fx.get("name", ""),
                            "bypassed": bool(fx.get("bypassed")),
                            "has_automation": bool(
                                fx.get("param_envs")
                                or fx.get("wet_env")
                                or fx.get("byp_env")
                                or any(
                                    int(p.get("track", -1)) == tid2orig.get(int(tid), int(tid))
                                    and int(p.get("fx", p.get("fx_idx", -1))) == i
                                    for p in protected
                                )
                            ),
                        }
                        for i, fx in enumerate(tr.get("fx", ()))
                    ],
                }
                for tid, tr in sorted(bg.tracks.items())
            ]
            manifest = {
                "song_name": sess.song_name,
                "rpp_tracks": [{"idx": 0, "name": "Master", "bus": True, "fx": []}] + rpp_tr,
            }
        core = (
            set(sess.core_bus_track_ids())
            if hasattr(sess, "core_bus_track_ids")
            else set(sess.bus_tracks.values())
        )
        rec, director_report = md.compile_director_plan_to_ops(
            director_plan,
            manifest,
            enforce_core_bus_scope=True,
            core_bus_tracks=core or None,
            rpp_path=sess.src_rpp,
            discrete_only=True,
        )
        director_ops, director_report["enabled"] = list(rec.get("ops", ())), True
        assert_artist_fx_safe(director_ops, protected, src_rpp=sess.src_rpp)
        rm = {
            int(t): rk
            for rk, ts in (director_plan.get("semantic_roles") or {}).items()
            for t in (ts or ())
        }
        for it in leaves:
            if it["orig"] in rm:
                it["role"] = str(rm[it["orig"]])

    if cfg.raw_strip and not inp.is_dir():
        strip_ops = [
            o
            for o in _lazy("gates").build_raw_strip_ops_impl(sess)
            if not str(o.get("fx", "")).lower().startswith(("vst:", "vst3:", "au:"))
        ]
    else:
        p0_sl = {
            int(p.get("slot", p.get("fx", -1))) - 1
            for p in protected
            if int(p.get("track", -1)) == 0 and (p.get("slot") or p.get("fx")) is not None
        }
        strip_ops = [
            {
                "op": "set_fx_bypass",
                "track": 0,
                "fx": str(fx.get("name")),
                "bypassed": True,
                "optional": True,
                "note": "raw_strip: bypass prior T0",
            }
            for i, fx in enumerate(bg.master.get("fx") or ())
            if i not in p0_sl
            and not fx.get("bypassed")
            and not fx.get("param_envs")
            and not fx.get("wet_env")
            and not fx.get("byp_env")
            and fx.get("name")
        ]
    seen_b = {
        (int(o["track"]), str(o.get("fx", "")).lower())
        for o in strip_ops
        if o.get("op") == "set_fx_bypass"
    }
    director_ops = strip_ops + [
        o
        for o in director_ops
        if not (
            o.get("op") == "set_fx_bypass"
            and (
                (int(o["track"]), str(o.get("fx", "")).lower()) in seen_b
                or (cfg.raw_strip and str(o.get("fx", "")).startswith("#"))
            )
        )
    ]
    g_stripped = bg.clone()
    if strip_ops:
        _safe_apply_ops(g_stripped, strip_ops)
    g_work = bg.clone()
    if director_ops:
        _safe_apply_ops(g_work, director_ops)

    if cfg.dry_run:
        du = _lazy("dsp_utils")
        arrs = [
            _load_stereo_stem(Path(it["stem"]), int(sess.sr), max_samples=int(sess.sr * 2.0))
            for it in leaves
        ]
        min_n = min(a.shape[1] for a in arrs)
        nodes: dict[int, dict[str, Any]] = {int(it["orig"]): dict(it) for it in leaves}
        arr_by_orig = {int(it["orig"]): a[:, :min_n] for it, a in zip(leaves, arrs)}
        for leaf in leaves:
            cur, seen = (
                (
                    int(g_work.tracks[leaf["tid"]].get("parent") or 0)
                    if leaf["tid"] in g_work.tracks
                    else 0
                ),
                set(),
            )
            while cur and cur not in seen and cur in g_work.tracks:
                seen.add(cur)
                tr_p = g_work.tracks[cur]
                if tr_p.get("muted"):
                    break
                if (po := tid2orig.get(cur)) is not None:
                    if po in nodes:
                        nodes[po]["is_bus"], nodes[po]["is_frozen"] = True, False
                    else:
                        fine = str(sess.role_map.get(po, sess.role_map.get(cur, "other")))
                        nodes[po] = {
                            "tid": cur,
                            "orig": po,
                            "name": str(tr_p.get("name") or f"Bus_{po}"),
                            "stem": None,
                            "stem_paths": [],
                            "is_frozen": False,
                            "is_bus": True,
                            "role": fine,
                            "coarse": str(
                                sess.coarse_role_map.get(po, sess.coarse_role_map.get(cur, fine))
                            ),
                            "vol_db": round(
                                20.0 * math.log10(max(float(tr_p.get("vol", 1.0)), 1e-6)), 4
                            ),
                        }
                cur = int(tr_p.get("parent") or 0)
        dry_items = (
            [n for n in nodes.values() if n["is_bus"]]
            + [n for n in nodes.values() if not n["is_bus"]]
        )[:128]
        sel_origs, dry_pmap, dry_children = (
            {int(it["orig"]) for it in dry_items},
            {},
            {int(it["orig"]): [] for it in dry_items},
        )
        for it in dry_items:
            cur, p_found, seen = (
                (
                    int(g_work.tracks[it["tid"]].get("parent") or 0)
                    if it["tid"] in g_work.tracks
                    else 0
                ),
                None,
                {it["tid"]},
            )
            while cur and cur not in seen and cur in g_work.tracks:
                seen.add(cur)
                po = tid2orig.get(cur)
                if po is not None and po in sel_origs and po != it["orig"]:
                    p_found = po
                    break
                cur = int(g_work.tracks[cur].get("parent") or 0)
            dry_pmap[it["orig"]] = it["parent_idx"] = p_found
            if p_found is not None:
                dry_children[p_found].append(it["orig"])
        for it in dry_items:
            if dry_children[it["orig"]]:
                it["is_bus"] = True
        zero_st = np.zeros((2, min_n), dtype=np.float32)
        stems_4d = np.stack(
            [arr_by_orig.get(int(it["orig"]), zero_st) for it in dry_items], axis=0
        )[:, None, :, :]
        lu0, by_role = (
            float(du.measure_lufs(sum(arr_by_orig.values(), zero_st.copy()).T, sr=int(sess.sr))),
            {},
        )
        for it, a in zip(leaves, arrs):
            r = it["coarse"]
            by_role[r] = (by_role[r] + a[:, :min_n]) if r in by_role else a[:, :min_n].copy()
        wd = {
            "stems_4d": stems_4d,
            "res_other": None,
            "items": dry_items,
            "parent_map": dry_pmap,
            "pol_allowed": None,
            "has_native_room": False,
            "crop_lufs_0": [lu0],
            "section_lufs_0": [lu0],
            "train_sec_ids": ["dry_00"],
            "strata": ["peak"],
            "orig_ms": None,
            "orig_gtr_rel": None,
            "orig_other_vs_gtr": None,
            "orig_drums_rel": None,
            "orig_bass_rel": None,
            "kick_peaks": None,
            "pre_gain": 1.0,
            "zero_point_parity_db": {},
            "curves_input": by_role,
        }
    else:
        s3b = _lazy("stage3b_polish")
        wd = s3b.extract_hierarchical_bus_windows(
            sess,
            g_work,
            _select_train_sections(sess, n_win=(3 if cfg.mode == "fast" else 14)),
            crop_s=(4.0 if cfg.mode == "fast" else 6.0),
            max_tracks=128,
        )
        if cfg.graph_mode == "4bus" and len(wd["items"]) > 4:
            grp: dict[str, list[int]] = {}
            for i, it in enumerate(wd["items"]):
                if wd["parent_map"].get(it["orig"]) is None:
                    grp.setdefault(
                        it["coarse"] if it["coarse"] in ("drums", "bass", "guitars") else "other",
                        [],
                    ).append(i)
            if len(grp) >= 2:
                ni, nc_arr = [], []
                for rk, idxs in grp.items():
                    bt = sess.bus_tracks.get(rk)
                    orig = int(bt) if bt is not None else int(wd["items"][idxs[0]]["orig"])
                    ni.append(
                        {
                            "name": f"Bus_{rk}",
                            "orig": orig,
                            "role": rk,
                            "coarse": rk,
                            "is_bus": True,
                            "vol_db": float(wd["items"][idxs[0]]["vol_db"]) if bt is None else 0.0,
                            "stem": wd["items"][idxs[0]].get("stem"),
                        }
                    )
                    nc_arr.append(wd["stems_4d"][idxs].sum(axis=0))
                wd.update(
                    {
                        "stems_4d": np.stack(nc_arr, axis=0),
                        "items": ni,
                        "parent_map": {},
                        "pol_allowed": None,
                    }
                )
    items = wd["items"]
    bvols = {
        it["orig"]: round(
            20.0 * math.log10(max(float(g_work.tracks[it["tid"]].get("vol", 1.0)), 1e-6)), 4
        )
        if "tid" in it and it["tid"] in g_work.tracks
        else float(it["vol_db"])
        for it in items
    }
    topo = _lazy("track_topology").TrackTopology.from_stage1(
        g_work,
        sess,
        items,
        wd["stems_4d"],
        sr=int(sess.sr),
        parent_map=wd["parent_map"],
        pol_allowed=wd["pol_allowed"],
        has_native_room=bool(wd["has_native_room"]),
        protected_fx=protected,
    )
    aux_track = next(iter(topo.top_level_aux_candidates()), None)
    _gtr_s = topo.stereo_bus_for("guitar")
    deharsh_tids = (
        [_gtr_s]
        if _gtr_s is not None
        else [
            t.tid
            for t in sorted(
                topo.graph_tracks,
                key=lambda x: (
                    0 if x.is_bus else 1,
                    0 if x.coarse_role in ("guitars", "vocals") else 1,
                ),
            )
            if t.role in _DEHARSH_ROLES or t.coarse_role in ("guitars", "vocals")
        ][:1]
    )
    s0_mod = _lazy("stage0_neutralize_audit")
    neutralize_rep = s0_mod.audit_input_neutralize(inp, src_rpp=sess.src_rpp)
    neutralize_dict = neutralize_rep.to_dict()
    is_neutral_stems = bool(
        inp.is_dir()
        or cfg.raw_strip
        or neutralize_rep.already_neutral
        or "_t3_" in inp.name.lower()
        or "neutral" in inp.name.lower()
    )
    return Stage1Context(
        session=sess,
        items=items,
        stems_4d_stereo=wd["stems_4d"],
        res_other_stereo=wd["res_other"],
        parent_map=wd["parent_map"],
        pol_allowed=wd["pol_allowed"],
        has_native_room=bool(wd["has_native_room"]),
        crop_lufs_0_lufs=list(wd["crop_lufs_0"]),
        section_lufs_0_lufs=list(wd["section_lufs_0"]),
        train_sec_ids=list(wd["train_sec_ids"]),
        strata=list(wd["strata"]),
        orig_ms_db=wd["orig_ms"],
        orig_gtr_rel_db=wd["orig_gtr_rel"],
        orig_other_vs_gtr_db=wd["orig_other_vs_gtr"],
        orig_drums_rel_db=wd["orig_drums_rel"],
        orig_bass_rel_db=wd["orig_bass_rel"],
        kick_peaks=wd["kick_peaks"],
        pre_gain_linear=float(wd["pre_gain"]),
        zero_point_parity_db=dict(wd["zero_point_parity_db"]),
        curves_input=wd["curves_input"],
        base_vols_db=bvols,
        deharsh_tracks=deharsh_tids,
        aux_track=aux_track,
        ref_meta=ref_meta,
        protected_fx=protected,
        director_ops=director_ops,
        director_plan=director_plan,
        director_report=director_report,
        vst_unlock=vst_summary,
        stripped_graph=g_stripped,
        x0_window_cache={},
        song_has_vocals=any(t.family == "vocal" for t in topo.graph_tracks),
        is_raw_multitrack=bool(inp.is_dir()),
        is_neutral_stems=is_neutral_stems,
        neutralize_audit=neutralize_dict,
        topology=topo,
    )


def _stage2_hypernet_warmstart(
    cfg: Alchemist2Config,
    items: Sequence[Mapping[str, Any]],
    stems_4d: np.ndarray,
    sr: int,
    *,
    ref_paths: Sequence[Path | str] = (),
) -> dict[str, Any]:
    if not cfg.use_hypernet or cfg.hypernet_ckpt is None or not Path(cfg.hypernet_ckpt).exists():
        return {"enabled": False, "reason": "no_checkpoint" if cfg.use_hypernet else "disabled"}
    hb = _lazy("hypernet_bridge", required=False)
    if hb is None:
        return {"enabled": False, "reason": "unavailable"}
    return hb.predict_alchemist2_warmstart(
        cfg, items, stems_4d, sr, ref_paths=ref_paths or cfg.ref_paths
    )


def _resample_opt_tensor(x: Any, sr_in: int, sr_out: int) -> Any:
    if int(sr_in) == int(sr_out):
        return x
    import torchaudio

    return torchaudio.functional.resample(x.detach().cpu(), int(sr_in), int(sr_out)).to(x.device)


def _select_checkpoint_steps(
    n_steps: int, *, sa_override: int | None = None
) -> tuple[list[int], int]:
    """Choose 8 informative milestone steps spanning init, explore, pre-prune, prune cliff, polish."""
    sa = max(1, int(sa_override)) if sa_override is not None else max(1, (n_steps * 2) // 3)
    sa = min(max(1, n_steps), sa)
    if n_steps <= 12:
        raw = [0, max(1, n_steps // 4), max(2, sa - 2), sa - 1, n_steps - 1]
    else:
        raw = [
            0,
            min(4, max(0, sa - 3)),
            max(6, sa // 5),
            max(12, (2 * sa) // 5),
            max(24, (3 * sa) // 4),
            max(1, sa - 2),
            sa - 1,
            n_steps - 1,
        ]
    uniq = sorted({max(0, min(n_steps - 1, int(s))) for s in raw})
    return uniq, sa - 1


def _stage3_unified_optimize(
    cfg: Alchemist2Config,
    s1: Stage1Context | Mapping[str, Any],
    warm: Mapping[str, Any],
    *,
    opt_sr_override: int | None = None,
    steps_override: int | None = None,
    seed_delta: Mapping[str, Any] | None = None,
    seed_override: int | None = None,
) -> Stage3Output:
    if seed_override is not None:
        np.random.seed(int(seed_override))
        torch.manual_seed(int(seed_override))
    dj, dmg_m, fdn_m = (
        _lazy("diff_judge"),
        _lazy("diff_mix_graph"),
        _lazy("diff_fdn", required=False),
    )
    sess, items = s1["session"], s1["items"]
    names = [str(it["name"]) for it in items]
    dev = (
        torch.device("cpu")
        if (cfg.dry_run or cfg.device == "cpu")
        else torch.device(
            "mps"
            if (cfg.device in ("auto", "mps") and torch.backends.mps.is_available())
            else "cpu"
        )
    )
    has_vst_opt = bool(cfg.vst_nodes or (s1.get("vst_unlock") or {}).get("enabled"))
    if opt_sr_override is not None:
        opt_sr = int(opt_sr_override) if not has_vst_opt else int(sess.sr)
    else:
        opt_sr = (
            24000
            if (cfg.mode == "fast" and not cfg.dry_run and not has_vst_opt and int(sess.sr) > 24000)
            else int(sess.sr)
        )
    target_lufs = float(s1["ref_meta"]["ref_lufs"])
    lufs_off = (
        0.0
        if cfg.dry_run
        else _lazy("stage3b_polish")._estimate_lufs_offset(
            sess,
            s1.get("stripped_graph") or sess.base_graph,
            sess.all_sections() or sess.sections_opt,
            float(getattr(sess, "duration_s", 0.0) or 0.0),
        )
    )
    max_crop = min(-5.5, target_lufs + 1.50 + max(0.0, lufs_off))
    tgt_crop = dmg_m.calibrate_crop_lufs_targets(
        s1["crop_lufs_0"],
        s1["section_lufs_0"],
        target_full_lufs=target_lufs + max(0.0, lufs_off),
        max_crop_lufs=max_crop,
        device=dev,
    )
    user_vec = _load_user_pref_vec(cfg.user_pref_path)
    explicit_critiques = (
        _lazy("mix_critique").load_critiques(cfg.critiques, cfg.critique_file)
        if (cfg.critiques or cfg.critique_file is not None)
        else []
    )
    memory_critiques = (
        _lazy("human_pref_dataset").load_critique_memory(cfg.critique_memory_path)
        if cfg.critique_memory_path is not None
        else []
    )
    explicit_keys = {(c.stem, c.band) for c in explicit_critiques}
    parsed_critiques = [
        c for c in memory_critiques if (c.stem, c.band) not in explicit_keys
    ] + list(explicit_critiques)
    floor_cfg = dj.FloorConfig.from_ref_profile(
        s1["ref_meta"].get("ref_profile") or s1["ref_meta"].get("adaptive_tolerances"),
        lufs_target=float(tgt_crop.mean().item()),
        lufs_peak_cap=min(-5.5, float(tgt_crop.max().item()) + 0.35),
    )
    dj_init_kw: dict[str, Any] = dict(
        sr=opt_sr,
        device=dev,
        use_audiobox=not cfg.dry_run,
        use_bt7=not cfg.dry_run,
        use_dac=(not cfg.dry_run and cfg.mode == "release"),
        floor_cfg=floor_cfg,
        weights=dj.JudgeWeights(w_pq=12.0, w_ce=1.5, w_bt=0.45, w_ood=6.0),
        user_pref_vec=user_vec,
        critiques=parsed_critiques,
        song_has_vocals=s1.get("song_has_vocals"),
        is_raw_multitrack=bool(s1.get("is_raw_multitrack", False)),
        is_neutral_stems=bool(s1.get("is_neutral_stems", False)),
    )
    if (
        "ref_bundle" in inspect.signature(dj.DiffJudge.__init__).parameters
        and s1["ref_meta"].get("diff_ref_bundle") is not None
    ):
        dj_init_kw["ref_bundle"] = s1["ref_meta"]["diff_ref_bundle"]
    judge = dj.DiffJudge(**dj_init_kw)
    # Keep full stems_4d & residual on CPU; slice only active mini-batches to MPS per step to avoid 29 GiB spikes.
    stems_4d: Any = _resample_opt_tensor(
        torch.from_numpy(np.ascontiguousarray(s1["stems_4d"])), int(sess.sr), opt_sr
    )
    res_t: Any = (
        _resample_opt_tensor(
            torch.from_numpy(np.ascontiguousarray(s1["res_other"])), int(sess.sr), opt_sr
        )
        if s1.get("res_other") is not None
        else None
    )
    base_mix_4d: Any = (stems_4d.sum(dim=0) + (res_t if res_t is not None else 0.0)).unsqueeze(0)
    base_mix_np = base_mix_4d[0, 0].detach().cpu().numpy()
    strata = (
        _lazy("song_session").calibrate_premaster_strata(s1["section_lufs_0"])
        if len(s1.get("section_lufs_0") or ()) >= 2
        else list(s1.get("strata") or ["peak"] * int(stems_4d.shape[1]))
    )
    loud_mask = torch.tensor(
        [0.0 if st == "quiet" else 1.0 for st in strata], dtype=torch.float32, device=dev
    )
    era_mask = torch.tensor(
        [1.0 if st in ("peak", "climax") else (0.35 if st != "quiet" else 0.0) for st in strata],
        dtype=torch.float32,
        device=dev,
    )
    gtr_mask = (
        loud_mask.clone() if float(loud_mask.sum().item()) > 0.0 else torch.ones_like(loud_mask)
    )
    eff_steps = (
        int(steps_override)
        if steps_override is not None
        else (int(cfg.steps) if cfg.steps is not None else (24 if cfg.mode == "fast" else 36))
    )
    n_steps = min(eff_steps, 4) if cfg.dry_run else max(2, eff_steps)
    g: Any = None
    phi_win_8d: Any = None
    try:
        with torch.no_grad():
            if s1.get("orig_ms") is not None:
                orig_ms_ref = torch.tensor(s1["orig_ms"], dtype=torch.float32, device=dev)
            else:
                orig_ms_ref = judge.extract_physical(base_mix_4d.to(dev))["ms_ratio_db"][0]
        specs = dmg_m.stem_specs_from_names(
            names,
            roles=[it["role"] for it in items],
            track_idxs=[it["orig"] for it in items],
            parent_map=s1.get("parent_map"),
            pol_allowed=s1.get("pol_allowed"),
        )
        use_fdn_eff = bool(cfg.use_fdn)
        fdn_aux = (
            fdn_m.DiffFDNDepth(sr=opt_sr, device=dev)
            if (use_fdn_eff and fdn_m and hasattr(fdn_m, "DiffFDNDepth"))
            else None
        )
        live_vst_nodes: dict[int, Any] | None = None
        vst_mount_info: dict[str, Any] = {"mounted": []}
        if cfg.vst_nodes or (s1.get("vst_unlock") or {}).get("enabled"):
            live_vst_nodes, vst_mount_info = _lazy("vst_live_node").mount_live_vst_nodes(
                s1.get("vst_unlock") or {},
                items,
                s1["stems_4d"],
                sr=sess.sr,
                device=dev,
                seed=int(cfg.seed),
                prebuilt_nodes=cfg.vst_nodes,
                max_slots=2,
                n_probes=12,
                fit_steps=120,
                max_calib_s=120.0,
                use_remote_batch=(not cfg.dry_run and cfg.vst_nodes is None),
            )
        ctrl_field = None
        if (
            cfg.use_neural_control_field
            and cfg.use_auto_curves
            and (ncf := _lazy("neural_control_field", required=False)) is not None
        ):
            phi_win_8d = ncf.extract_window_phi_8d(
                base_mix_4d[0].to(dev), sr=opt_sr, loud_mask=loud_mask, device=dev
            )
            bg_s3 = getattr(sess, "base_graph", None)
            t2o_s3 = {int(v): int(k) for k, v in (getattr(bg_s3, "orig_to_tid", {}) or {}).items()}
            prot_vol_s3 = {
                int(t2o_s3.get(int(tid), int(tid)))
                for tid, tr in (getattr(bg_s3, "tracks", {}) or {}).items()
                if tr.get("volenv") is not None
            }
            role_tracks_s3 = ncf.resolve_unprotected_control_role_tracks(
                sess, specs, sorted(prot_vol_s3), topology=s1.get("topology")
            )
            stage3_ch_specs = ncf.build_stage3_control_channel_specs(
                role_tracks=role_tracks_s3, protected_vol_tracks=sorted(prot_vol_s3)
            )
            ctrl_field = ncf.NeuralMixControlField(
                stage3_ch_specs, rank=ncf.DEFAULT_RANK, device=dev
            )
        cab_simplex = None
        if cfg.cab_ir_bank is not None:
            dci = _lazy("diff_cab_ir")
            cab_bank = dci.build_cab_ir_bank_from_dir(cfg.cab_ir_bank, target_sr=opt_sr)
            cab_simplex = dci.DiffAsymmetricCabSimplex(cab_bank, device=dev)
        g = dmg_m.DiffMixGraph(
            specs,
            compiled_plan=s1["director_plan"],
            sr=opt_sr,
            safe_ceiling_dbtp=(-1.18 if cfg.mode == "fast" else -1.04),
            eq_lim_db=(4.0 if cfg.mode == "fast" else dmg_m.DEFAULT_EQ_LIM_DB),
            use_bleed_expander=(cfg.mode != "fast"),
            target_full_lufs=target_lufs,
            fdn_aux=fdn_aux,
            vst_nodes=(live_vst_nodes or None),
            deharsh_tracks=(s1["deharsh_tracks"] if cfg.use_deharsh else None),
            use_fdn=use_fdn_eff,
            use_unmask=cfg.use_unmask,
            use_bus_fx=not cfg.dry_run,
            extended_bus_fx=cfg.extended_bus_fx,
            control_field=ctrl_field,
            cab_ir_simplex=cab_simplex,
            pol_allowed=s1.get("pol_allowed"),
            has_native_room=s1.get("has_native_room"),
            master_rails=s1["ref_meta"].get("master_rails"),
            topology=s1.get("topology"),
            device=dev,
        )
        warm_idx = _select_stratified_window_indices(strata, max_windows=4)
        warm_applied = (
            _lazy("hypernet_bridge").apply_warmstart_to_graph(
                g,
                warm,
                stems_4d=stems_4d[:, warm_idx].to(dev),
                is_raw_multitrack=bool(s1.get("is_raw_multitrack", False)),
                pre_gain=float(s1.get("pre_gain", 1.0)),
                residual_mix=(res_t[warm_idx].to(dev) if res_t is not None else None),
            )
            if warm.get("enabled")
            else {"applied": False, "reason": warm.get("reason", "disabled")}
        )
        if seed_delta:
            _lazy("mix_soup").apply_archetype_seed_delta(g, seed_delta)
        j_kw: dict[str, Any] = {
            "orig_ms_ref": orig_ms_ref,
            "loud_mask": loud_mask,
            "gtr_bearing_mask": gtr_mask,
            "era_win_mask": era_mask,
            "target_crop_lufs": tgt_crop,
        }
        if s1.get("kick_peaks") is not None:
            j_kw["kick_peaks"] = s1["kick_peaks"]
        for k_s1, k_j in (
            ("orig_gtr_rel", "orig_gtr_rel"),
            ("orig_other_vs_gtr", "orig_other_vs_gtr"),
            ("orig_drums_rel", "orig_drums_rel"),
            ("orig_bass_rel", "orig_bass_rel"),
        ):
            if s1.get(k_s1) is not None:
                j_kw[k_j] = torch.tensor(s1[k_s1], dtype=torch.float32, device=dev)
        raw_sa = max(1, (n_steps * 2) // 3)
        raw_b = max(1, n_steps - raw_sa)
        eff_lr = float(cfg.lr) * 1.20 if (cfg.mode == "fast" and n_steps <= 24) else float(cfg.lr)
        mb_bs = 2 if (cfg.mode == "fast" or (dev.type == "mps" and len(items) >= 24)) else 4
        k_accum = 2 if (not cfg.dry_run and mb_bs == 2 and len(strata) >= 4) else 1
        use_full_batch_polish = not cfg.dry_run
        # Preserve ~200-240 window-pass Stage-3 budget when grad_accum_steps > 1 / full_batch_polish=True
        sa = (
            max(8, int(round(raw_sa / float(k_accum))))
            if (k_accum > 1 and raw_sa >= 12)
            else raw_sa
        )
        steps_b_eff = raw_b
        if use_full_batch_polish and len(strata) >= 8 and raw_b > 8:
            steps_b_eff = max(6, min(8, int(round(raw_b * mb_bs / float(len(strata))))))
        n_steps_eff = sa + steps_b_eff
        eff_asam_k = 3 if (use_full_batch_polish and len(strata) >= 8) else 2
        eff_lbfgs_steps = (
            2 if cfg.mode == "fast" else (3 if (use_full_batch_polish and len(strata) >= 8) else 4)
        )
        mb_fn = (
            None
            if cfg.dry_run
            else _make_stratified_minibatch_sampler(
                strata,
                batch_size=mb_bs,
                seed=int(seed_override if seed_override is not None else cfg.seed),
            )
        )
        eff_max_ops = dmg_m.default_max_ops_for_nodes(len(items))
        stereo_unmask_loss = _lazy("diff_unmask").DiffStereoUnmaskLoss(sr=opt_sr).to(dev)
        ref_stem_match_loss = None
        valid_ref_paths = [Path(p) for p in (cfg.ref_paths or ()) if Path(p).exists()]
        if valid_ref_paths and not cfg.dry_run:
            rsp_mod = _lazy("ref_stem_profile", required=False)
            if rsp_mod is not None:
                ref_stem_prof = rsp_mod.compute_or_load_ref_stem_profile(
                    valid_ref_paths, sr=int(sess.sr), allow_compute=True
                )
                if ref_stem_prof is not None and ref_stem_prof.n_refs > 0:
                    ref_stem_match_loss = rsp_mod.DiffRefStemMatchLoss(
                        ref_stem_prof, sr=opt_sr, song_has_vocals=s1.get("song_has_vocals")
                    ).to(dev)
        ysfx_calibrator = None
        if not cfg.dry_run and s1.get("train_sec_ids"):
            _sec_by_id = {
                str(sc_o.id): sc_o
                for sc_o in (list(sess.all_sections() or ()) + list(sess.sections_opt or ()))
            }
            _train_sids = list(s1.get("train_sec_ids") or ())
            _crop_s_eff = float(s1["stems_4d"].shape[-1]) / float(max(1, int(sess.sr)))
            _sess_sr = int(sess.sr)

            def _ysfx_calibrator(payload: Mapping[str, Any]) -> dict[str, float] | None:
                hfm_c = _lazy("renderer", pkg="reaper_kit.render", required=False)
                du_c = _lazy("dsp_utils", required=False)
                if hfm_c is None or du_c is None:
                    return None
                win_idxs = list(payload.get("window_indices") or ())
                lu_t_map = payload.get("torch_lufs_by_idx") or {}
                tp_t_map = payload.get("torch_tp_by_idx") or {}
                jobs_c: list[dict[str, Any]] = []
                g_mid = _build_compiled_graph(
                    sess,
                    {"ops": list(payload.get("ops") or ()), "vol_envelopes": [], "parmenv_ops": []},
                )
                for wi_c in win_idxs:
                    if wi_c < 0 or wi_c >= len(_train_sids):
                        continue
                    sc_obj = _sec_by_id.get(str(_train_sids[wi_c]))
                    if sc_obj is None:
                        continue
                    dur_c = min(float(sc_obj.dur_s), _crop_s_eff)
                    t0_c = float(sc_obj.start_s) + max(0.0, 0.5 * (float(sc_obj.dur_s) - dur_c))
                    jobs_c.append(
                        {
                            "graph": g_mid,
                            "t0_s": t0_c,
                            "dur_s": dur_c,
                            "return_premaster": False,
                            "_wi": int(wi_c),
                        }
                    )
                if not jobs_c:
                    return None
                ren_c = hfm_c.Renderer(cache_mb=256)
                try:
                    outs_c = ren_c.render_batch(jobs_c, workers=min(8, len(jobs_c)))
                finally:
                    ren_c.close()
                d_lus: list[float] = []
                d_tps: list[float] = []
                for jb_c, out_c in zip(jobs_c, outs_c):
                    wi_k = jb_c["_wi"]
                    aud_c = du_c.ensure_stereo_f32(out_c["mix"])
                    dm_c = du_c.extract_window_dsp(aud_c, sr=_sess_sr)
                    if wi_k in lu_t_map and math.isfinite(float(dm_c["lufs"])):
                        d_lus.append(float(dm_c["lufs"]) - float(lu_t_map[wi_k]))
                    if wi_k in tp_t_map and math.isfinite(float(dm_c["true_peak_dbtp"])):
                        d_tps.append(float(dm_c["true_peak_dbtp"]) - float(tp_t_map[wi_k]))
                if not d_lus and not d_tps:
                    return None
                return {
                    "delta_lufs": float(np.mean(d_lus)) if d_lus else 0.0,
                    "delta_tp_dbtp": float(np.mean(d_tps)) if d_tps else 0.0,
                    "delta_kp3_db": 0.0,
                }

            ysfx_calibrator = _ysfx_calibrator
        traj_steps: list[int] | None = None
        traj_prune_step = max(0, sa - 1)
        traj_snaps: list[dict[str, Any]] | None = None
        traj_path: list[dict[str, Any]] | None = None
        traj_grad_steps: list[int] | None = None
        if not cfg.dry_run:
            traj_steps, traj_prune_step = _select_checkpoint_steps(n_steps_eff, sa_override=sa)
            traj_snaps = []
            traj_path = []
            traj_grad_steps = sorted(
                {0, min(4, max(0, sa - 1)), max(0, sa - 2), max(0, sa - 1), max(0, n_steps_eff - 1)}
            )
        res = g.optimize(
            stems_4d,
            judge,
            steps_a=sa,
            steps_b=steps_b_eff,
            lr=eff_lr,
            lam_eq=cfg.lasso_lam,
            crop_lufs_0=s1["crop_lufs_0"],
            section_lufs_0=s1["section_lufs_0"],
            target_full_lufs=target_lufs,
            max_crop_lufs=max_crop,
            loud_mask=loud_mask,
            residual_mix=res_t,
            pre_gain=float(s1.get("pre_gain", 1.0)),
            base_ops=s1["director_ops"],
            base_vols=s1["base_vols"],
            aux_track=(s1["aux_track"] if (use_fdn_eff and g.fdn_aux is not None) else None),
            judge_kwargs=j_kw,
            max_ops=eff_max_ops,
            window_batch_fn=mb_fn,
            phi_8d=phi_win_8d,
            stereo_unmask_loss=stereo_unmask_loss,
            ref_stem_match_loss=ref_stem_match_loss,
            grad_accum_steps=k_accum,
            full_batch_polish=use_full_batch_polish,
            scale_polish_steps=False,
            ysfx_calibrator=ysfx_calibrator,
            asam_k=eff_asam_k,
            lbfgs_steps=eff_lbfgs_steps,
            trajectory_steps=traj_steps,
            trajectory_out=traj_snaps,
            trajectory_path_out=traj_path,
            trajectory_grad_steps=traj_grad_steps,
        )
        traj_snapshot_path: str | None = None
        if (
            not cfg.dry_run
            and cfg.out_dir is not None
            and traj_snaps is not None
            and traj_path is not None
        ):
            snap_dir = Path(cfg.out_dir).expanduser().resolve()
            snap_dir.mkdir(parents=True, exist_ok=True)
            snap_file = snap_dir / "trajectory_snapshot.pt"
            torch.save(
                {
                    "trajectory_snaps": traj_snaps,
                    "trajectory_path": traj_path,
                    "graph_state_dict": {k: v.detach().cpu() for k, v in g.state_dict().items()},
                    "n_steps": int(n_steps_eff),
                    "prune_step": int(traj_prune_step),
                    "opt_sr": int(opt_sr),
                    "lr": float(eff_lr),
                    "lr_history": list(res.diagnostics.get("lr_history") or []),
                    "target_lufs": float(target_lufs),
                },
                str(snap_file),
            )
            traj_snapshot_path = str(snap_file)
        vst_muts, vst_exp_info = (
            _lazy("vst_live_node").finalize_live_vst_tr_ara(
                live_vst_nodes,
                s1.get("vst_unlock") or {},
                vst_mount_info,
                sr=sess.sr,
                device=dev,
                seed=int(cfg.seed),
                use_remote_oracle=(
                    not cfg.dry_run
                    and cfg.vst_nodes is None
                    and int(vst_mount_info.get("probe_launches", 0)) > 0
                ),
                allow_local_fallback=(cfg.dry_run or cfg.vst_nodes is not None),
            )
            if live_vst_nodes
            else ([], {"exported": 0, "tr_ara_ran": 0, "reamp_trim_ops": []})
        )
        out_ops = list(res.recipe_ops)
        for tr_op in vst_exp_info.get("reamp_trim_ops") or ():
            tid_t, dv_t = int(tr_op["track"]), float((tr_op.get("sliders") or [0.0])[0])
            ex_vol = next(
                (
                    o
                    for o in out_ops
                    if o.get("op") == "set_track_vol"
                    and o.get("track") is not None
                    and int(o["track"]) == tid_t
                ),
                None,
            )
            if ex_vol is not None:
                ex_vol["vol_db"] = round(max(-6.0, min(6.0, float(ex_vol["vol_db"]) + dv_t)), 3)
            elif sum(1 for o in out_ops if not dmg_m.is_raw_strip_bypass_op(o)) < eff_max_ops:
                m_i = next(
                    (
                        i
                        for i, o in enumerate(out_ops)
                        if o.get("op") == "insert_jsfx" and int(o.get("track", -1)) == 0
                    ),
                    len(out_ops),
                )
                out_ops.insert(m_i, dict(tr_op))
        vst_mount_pub = {k: v for k, v in vst_mount_info.items() if not str(k).startswith("_")}
        with torch.no_grad():
            opt_mix_np = (
                g.forward(
                    stems_4d[:, :1].to(dev),
                    pre_gain=float(s1.get("pre_gain", 1.0)),
                    loud_mask=loud_mask[:1],
                    residual_mix=(res_t[:1].to(dev) if res_t is not None else None),
                    phi_8d=(phi_win_8d[:1] if phi_win_8d is not None else None),
                )[0][0, 0]
                .detach()
                .cpu()
                .numpy()
            )
        sub_basis = None
        if (
            not cfg.dry_run
            and str(cfg.polish_solver).lower() == "scbo"
            and (sbo := _lazy("subspace_bo_polish", required=False)) is not None
        ):
            jas_idx = _select_stratified_window_indices(
                strata, max_windows=(2 if cfg.mode == "fast" else 4)
            )
            jas_stems = stems_4d[:, jas_idx].to(dev)
            jas_res = res_t[jas_idx].to(dev) if res_t is not None else None
            sub_basis = sbo.extract_jacobian_active_subspace(
                g,
                judge,
                jas_stems,
                d=6,
                extra_kwargs={
                    "pre_gain": float(s1.get("pre_gain", 1.0)),
                    "loud_mask": loud_mask[jas_idx],
                    "residual_mix": jas_res,
                },
            )
            del jas_stems, jas_res
        trace = res.diagnostics.get("trace") or []
        final_loss = float(trace[-1]["loss"]) if trace else 0.0
        ctrl_state = (
            ctrl_field.export_state()
            if (ctrl_field is not None and hasattr(ctrl_field, "export_state"))
            else None
        )
        return Stage3Output(
            recipe_ops=out_ops,
            opt_mix_stereo=opt_mix_np,
            base_mix_stereo=base_mix_np,
            target_full_lufs=target_lufs,
            diff_judge_loss=round(final_loss, 4),
            subspace_basis=sub_basis,
            vst_mutations=vst_muts,
            control_field_state=ctrl_state,
            diagnostics={
                **dict(res.summary),
                "backend": "diff_mix_graph_v2",
                "steps": n_steps_eff,
                "opt_sr": opt_sr,
                "device": str(dev),
                "grad_accum_steps": int(res.diagnostics.get("grad_accum_steps", k_accum)),
                "full_batch_polish": bool(
                    res.diagnostics.get("full_batch_polish", use_full_batch_polish)
                ),
                "used_ema": bool(res.diagnostics.get("used_ema", False)),
                "s2r_calib": res.diagnostics.get("s2r_calib", {"applied": False}),
                "imp_waves": res.diagnostics.get("imp_waves", []),
                "n_train_windows": int(stems_4d.shape[1]),
                "target_full_lufs": target_lufs,
                "target_crop_lufs": list(res.target_crop_lufs),
                "diff_judge_loss": round(final_loss, 4),
                "fdn_active": bool(use_fdn_eff and g.fdn_aux is not None),
                "has_native_room": bool(s1.get("has_native_room")),
                "native_room_families": sorted(g.native_room_families),
                "deharsh_active": bool(cfg.use_deharsh and g.deharsh_node is not None),
                "deharsh_tracks": list(g.deharsh_tracks),
                "unmask_active": bool(cfg.use_unmask and len(g.edges) > 0),
                "n_unmask_edges": len(g.edges),
                "extended_bus_fx": bool(cfg.extended_bus_fx),
                "user_pref_active": user_vec is not None,
                "critiques": [c.to_dict() for c in parsed_critiques],
                "n_critiques": len(parsed_critiques),
                "critique_memory_path": (
                    str(Path(cfg.critique_memory_path).expanduser().resolve())
                    if cfg.critique_memory_path is not None
                    else None
                ),
                "n_memory_critiques": len(memory_critiques),
                "vst_live_mounted": vst_mount_pub.get("mounted", []),
                "vst_live_info": vst_mount_pub,
                "vst_tr_ara_export": vst_exp_info,
                "is_raw_multitrack": bool(s1.get("is_raw_multitrack", False)),
                "hypernet_applied": warm_applied,
                "zero_point_parity_db": s1.get("zero_point_parity_db", {}),
                "lfo_stabilizer_tracks": sorted(g.lfo_active_tracks),
                "sparse_quiet_tracks": sorted(g.sparse_quiet_tracks),
                "hard_panned_tracks": sorted(g.hard_panned_tracks),
                "gtr_ms_target": g.bus_slots.get("gtr_ms_target"),
                "effective_max_ops": eff_max_ops,
                "neural_control_field_active": ctrl_field is not None,
                "ref_stem_match_active": ref_stem_match_loss is not None,
                "trajectory_snapshot_path": traj_snapshot_path,
                **(
                    {
                        "cab_ir_bank_dir": str(Path(cfg.cab_ir_bank).expanduser().resolve()),
                        "cab_ir_tracks": list(g.cab_ir_tracks),
                        "cab_ir_mode": g.cab_ir_mode,
                        "cab_ir_selection": res.pruned_state.get("cab_ir_selection"),
                    }
                    if cab_simplex is not None
                    else {}
                ),
            },
        )
    finally:
        if judge is not None:
            judge.release_memory()
        g = None
        judge = None
        stems_4d = None
        res_t = None
        base_mix_4d = None
        phi_win_8d = None
        dj.release_mps()


def _stage4_auto_curves(
    cfg: Alchemist2Config,
    s1: Stage1Context | Mapping[str, Any],
    opt_ops: list[dict[str, Any]],
    *,
    traj: Any = None,
    control_field_state: Mapping[str, Any] | None = None,
) -> Stage4Output:
    if not cfg.use_auto_curves:
        return Stage4Output(
            ops=list(opt_ops),
            parmenv_ops=[],
            vol_envelopes=[],
            traj=None,
            telemetry={"enabled": False},
        )
    ac, dmg_m, sess = _lazy("auto_curves"), _lazy("diff_mix_graph"), s1["session"]
    t0_rpp = float(getattr(sess.base_graph, "song_t0", 0.0) or 0.0)
    # Zero-seam tau=4.5s AutoCurves: NEVER automate IIR elliptical_ms or STFT spectral_deharsh; use sample-accurate utility/volume + ms_tube/unmask/limiter/banded_ms!
    ops_out = list(opt_ops)
    has_drv = any(
        o.get("op") == "insert_jsfx"
        and "master_auto_drive" in str(o.get("custom_name", "")).lower()
        for o in ops_out
    )
    lim_i = next(
        (
            i
            for i, o in enumerate(ops_out)
            if o.get("op") == "insert_jsfx"
            and int(o.get("track", -1)) == 0
            and "adaptive_" in str(o.get("js_path", ""))
        ),
        None,
    )
    if not has_drv and lim_i is not None:
        eff_s4_cap = dmg_m.default_max_ops_for_nodes(len(s1.get("items") or ()))
        if sum(1 for o in ops_out if not dmg_m.is_raw_strip_bypass_op(o)) >= eff_s4_cap:
            dps = _lazy("dsp_plugin_spec")
            ti = next(
                (
                    i
                    for i, o in enumerate(ops_out)
                    if o.get("op") == "insert_jsfx"
                    and "stem_trim_align" in str(o.get("js_path", ""))
                    and float(
                        dps.get_slider_val(
                            "alchemist/stem_trim_align", o.get("sliders"), "polarity", 0.0
                        )
                        or 0.0
                    )
                    == 0.0
                ),
                None,
            )
            if ti is not None:
                ops_out.pop(ti)
                lim_i -= int(ti < lim_i)
        ops_out.insert(
            lim_i,
            {
                "op": "insert_jsfx",
                "track": 0,
                "js_path": "utility/volume",
                "sliders": [0.0, 24.0],
                "custom_name": "Alchemist:master_auto_drive@master",
            },
        )
    ref_meta = s1.get("ref_meta")
    ref_prof = ref_meta.get("ref_profile") if ref_meta is not None else None
    if (
        cfg.use_neural_control_field
        and (ncf := _lazy("neural_control_field", required=False)) is not None
    ):
        h_s4 = (
            1.0
            if (cfg.mode == "fast" and float(getattr(sess, "duration_s", 0.0) or 0.0) > 300.0)
            else (
                0.50
                if (cfg.mode == "fast" and float(getattr(sess, "duration_s", 0.0) or 0.0) > 180.0)
                else 0.25
            )
        )
        trj8 = (
            traj
            if isinstance(traj, ncf.Trajectory8D)
            else ncf.extract_8d_musical_state_trajectory(
                s1["curves_input"],
                sr=sess.sr,
                hop_s=h_s4,
                tau_s=4.5,
                max_slope_per_s=ncf.CONTROL_FIELD_SLEW_CAP_DB_S,
                song_t0_rpp=t0_rpp,
            )
        )
        bg = sess.base_graph
        tid2orig = {int(v): int(k) for k, v in (getattr(bg, "orig_to_tid", {}) or {}).items()}
        prot_vol = {
            int(tid2orig.get(int(tid), int(tid)))
            for tid, tr in (getattr(bg, "tracks", {}) or {}).items()
            if tr.get("volenv") is not None
        }
        role_tracks_s4 = ncf.resolve_unprotected_control_role_tracks(
            sess, s1.get("items") or (), sorted(prot_vol), topology=s1.get("topology")
        )
        chs, rc_diag = ncf.build_control_channel_specs(
            ops_out,
            role_tracks=role_tracks_s4,
            ref_profile=ref_prof,
            traj=trj8,
            protected_vol_tracks=sorted(prot_vol),
            max_slew_db_s=ncf.CONTROL_FIELD_SLEW_CAP_DB_S,
        )
        field = ncf.NeuralMixControlField(chs, rank=ncf.DEFAULT_RANK, device="cpu")
        load_info = (
            field.load_trained_state(control_field_state)
            if (control_field_state is not None and hasattr(field, "load_trained_state"))
            else {"loaded": False, "matched_keys": []}
        )
        comp8 = ncf.compile_control_field_to_ops(
            field,
            trj8,
            ops_out,
            max_slew_db_s=ncf.CONTROL_FIELD_SLEW_CAP_DB_S,
            protected_fx=s1["protected_fx"],
            protected_vol_tracks=sorted(prot_vol),
            song_t0_rpp=t0_rpp,
            song_name=sess.song_name,
        )
        return Stage4Output(
            ops=ops_out,
            parmenv_ops=list(comp8.parmenv_ops),
            vol_envelopes=list(comp8.vol_envelopes),
            traj=trj8,
            telemetry=dict(
                comp8.telemetry,
                tau_s=trj8.tau_s,
                max_slope_ok=trj8.max_slope_bound_ok,
                n_parmenvs=len(comp8.parmenv_ops),
                ref_curves=rc_diag,
                trained_state_loaded=bool(load_info["loaded"]),
                trained_channels_loaded=list(load_info["matched_keys"]),
            ),
        )
    trj = (
        traj
        if (traj is not None and isinstance(traj, Mapping))
        else ac.extract_musical_state_trajectory(
            s1["curves_input"], sr=sess.sr, tau_s=4.5, song_t0_rpp=t0_rpp
        )
    )
    ps, vr, rc_diag = _lazy("ref_curves").build_ref_driven_curve_specs(trj, ref_prof, ops_out)
    comp = ac.compile_context_automation_ops(
        trj["phi"],
        trj["times_s"],
        {"param_specs": ps, "vol_rides": vr},
        ops_out,
        song_t0_rpp=t0_rpp,
        zero_artist_fx_touches=True,
        protected_fx=s1["protected_fx"],
        song_name=sess.song_name,
    )
    return Stage4Output(
        ops=ops_out,
        parmenv_ops=list(comp["parmenv_ops"]),
        vol_envelopes=list(comp.get("vol_envelopes", [])),
        traj=trj,
        telemetry=dict(
            comp.get("telemetry", {}),
            enabled=True,
            tau_s=trj["tau_s"],
            max_slope_ok=trj["max_slope_bound_ok"],
            n_parmenvs=len(comp["parmenv_ops"]),
            ref_curves=rc_diag,
        ),
    )


def _build_compiled_graph(sess: Any, s4: Mapping[str, Any]) -> Any:
    ac, g_probe = _lazy("auto_curves", required=False), sess.base_graph.clone()
    valid_ops = _safe_apply_ops(g_probe, s4["ops"])
    return (
        ac.apply_compiled_to_graph(
            sess.base_graph,
            {
                "recipe": {"ops": valid_ops},
                "vol_envelopes": list(s4.get("vol_envelopes", ())),
                "parmenvs": list(s4["parmenv_ops"]),
            },
        )
        if (ac and hasattr(ac, "apply_compiled_to_graph"))
        else g_probe
    )


def _measure_metrics_cpu(
    audio: np.ndarray, sr: int, ref_meta: Mapping[str, Any], pq_mean: float = 7.0
) -> dict[str, float]:
    du = _lazy("dsp_utils")
    x = du.ensure_stereo_f32(
        audio.T if (audio.ndim == 2 and audio.shape[0] == 2 and audio.shape[1] > 2) else audio
    )
    d = du.extract_window_dsp(x, sr=sr)
    return {
        "pq_mean": float(pq_mean),
        "ref_spec_score": 82.0,
        "neural_ref_score": 80.0,
        "trans4_score": 78.0,
        "lufs": round(float(d["lufs"]), 3),
        "plr_db": round(float(d["plr_db"]), 3),
        "punch_db": round(float(d["fenton_lee_punch_db"]), 3),
        "tp_dbtp": round(float(d["true_peak_dbtp"]), 3),
        "clips": int(np.sum(np.abs(x) >= 0.9999)),
        "sub_mono": round(float(d["corr_sub_150hz"]), 4),
        "ms_ratio_db": round(float(d["ms_ratio_db"]), 3),
        "kp3_db": round(float(d["kick_pump_db"]), 3),
        "dgtr_db": 0.0,
        "int6_total": 0.0,
        "int6_crit": 0.0,
        "dur_min": max(0.1, len(x) / max(1, sr) / 60.0),
        "ref_lufs": float(ref_meta["ref_lufs"]),
        "ref_ms_floor_db": float(ref_meta["ref_ms_floor_db"]),
        "ref_plr_min_db": float(ref_meta.get("ref_plr_min_db", 9.5)),
        "ref_plr_max_db": float(ref_meta.get("ref_plr_max_db", 14.0)),
    }


def _verify_sections_parallel(
    sess: Any,
    g_opt: Any,
    ref_meta: Mapping[str, Any],
    train_ids: Sequence[str],
    *,
    ref_orig_graph: Any = None,
    x0_cache: dict[str, np.ndarray] | None = None,
    mode: str = "standard",
) -> dict[str, Any]:
    hfm, du, nc = (
        _lazy("renderer", pkg="reaper_kit.render"),
        _lazy("dsp_utils"),
        _lazy("neural_client", pkg="mix_alchemist.audit", required=False),
    )
    secs = sess.all_sections() or sess.sections_opt
    if mode == "fast" and len(secs) > 6:
        t_set = set(train_ids)
        secs = (
            [s for s in secs if str(s.id) in t_set][:4]
            + [s for s in secs if str(s.id) not in t_set][:2]
        )[:6] or secs[:6]
    if not secs:
        return {"ysfx_verified": False}
    g_base, cache_map = (
        (ref_orig_graph if ref_orig_graph is not None else sess.base_graph),
        (x0_cache if x0_cache is not None else {}),
    )
    jobs = [
        {
            "graph": g_opt,
            "t0_s": s.start_s,
            "dur_s": s.dur_s,
            "return_premaster": False,
            "_tag": "opt",
            "_sid": str(s.id),
        }
        for s in secs
    ] + [
        {
            "graph": g_base,
            "t0_s": s.start_s,
            "dur_s": s.dur_s,
            "return_premaster": False,
            "_tag": "base",
            "_sid": str(s.id),
        }
        for s in secs
        if str(s.id) not in cache_map
    ]
    ren = hfm.Renderer(cache_mb=512)
    try:
        outs = ren.render_batch(jobs, workers=min(12, len(jobs)))
    finally:
        ren.close()
    n_s, sr, opt_by_sid = len(secs), int(sess.sr), {}
    for jb, r in zip(jobs, outs):
        (opt_by_sid if jb["_tag"] == "opt" else cache_map)[jb["_sid"]] = du.ensure_stereo_f32(
            r["mix"]
        )
    opt_auds, base_auds = (
        [opt_by_sid[str(s.id)] for s in secs],
        [cache_map[str(s.id)] for s in secs],
    )
    v_refs, scr = (
        [Path(p) for p in (ref_meta.get("ref_paths") or ()) if Path(p).exists()],
        _lazy("scorer", pkg="mix_alchemist.audit", required=False),
    )
    n_era = 2 if mode == "fast" else 4

    def _run_cpu_dsp_and_era() -> tuple[
        list[dict[str, Any]], list[dict[str, Any]], list[int], float | None, float | None
    ]:
        o_dsp = [du.extract_window_dsp(a, sr=sr) for a in opt_auds]
        b_dsp = [du.extract_window_dsp(a, sr=sr) for a in base_auds]
        a_idx = [
            i
            for i, (s, d) in enumerate(zip(secs, b_dsp))
            if getattr(s, "stratum", "") != "quiet" and float(d["lufs"]) >= -28.0
        ] or list(range(n_s))

        def _era_raw(auds: list[np.ndarray]) -> float | None:
            if not (v_refs and scr is not None):
                return None
            es = [
                float(
                    scr.score_metrics_vs_ref(
                        scr.analyze_audio_array(
                            auds[i][: min(len(auds[i]), int(25.0 * sr))], sr=sr, name=f"v_{i}"
                        ),
                        rp,
                    )["score"]
                )
                for i in a_idx[:n_era]
                for rp in v_refs
            ]
            return round(float(np.mean(es)), 2) if es else None

        return o_dsp, b_dsp, a_idx, _era_raw(opt_auds), _era_raw(base_auds)

    def _run_mps_neural() -> tuple[dict[str, Any], dict[str, Any], str | None]:
        if nc is None:
            return {}, {}, None
        try:
            if mode == "release":
                with tempfile.TemporaryDirectory() as td:
                    items_n: list[dict[str, Any]] = []
                    for tag, auds in (("opt", opt_auds), ("base", base_auds)):
                        for s, a in zip(secs, auds):
                            wp = Path(td) / f"{tag}_{s.id}.wav"
                            sf.write(str(wp), np.clip(a, -1.0, 1.0), sr, subtype="PCM_24")
                            items_n.append(
                                {
                                    "id": f"{tag}:{s.id}",
                                    "path": str(wp),
                                    "section_type": "quiet"
                                    if getattr(s, "stratum", "") == "quiet"
                                    else "climax",
                                    "label": f"{tag}_{s.id}",
                                }
                            )
                    sc = nc.score_combined(
                        items=items_n,
                        include_audiobox=True,
                        include_rating_v2=True,
                        include_ml=False,
                        auto_start=False,
                    )
                    return sc.get("audiobox_by_id") or {}, sc.get("rating_v2_by_id") or {}, None
            arr_map = {
                f"{tag}:{s.id}": a
                for tag, auds in (("opt", opt_auds), ("base", base_auds))
                for s, a in zip(secs, auds)
            }
            fb = (
                nc.score_fast_embeddings(
                    arrays_by_id=arr_map,
                    sr=sr,
                    include_afx=False,
                    include_dac=False,
                    include_audiobox=True,
                    include_fx_enc=False,
                    normalize_lufs=-14.0,
                    window_s=10.0,
                    use_shm=True,
                    auto_start=False,
                ).get("by_id")
                or {}
            )
            ab_m = {
                k: (v.get("audiobox") or {"PQ": v.get("audiobox_pq"), "CE": v.get("audiobox_ce")})
                for k, v in fb.items()
            }
            rv_m = {
                k: {
                    "v2_score": round(
                        0.60
                        * max(
                            0.0,
                            min(
                                100.0,
                                50.0
                                + 18.0
                                * (
                                    float(
                                        (v.get("audiobox") or {}).get(
                                            "PQ", v.get("audiobox_pq", 6.5)
                                        )
                                    )
                                    - 6.5
                                )
                                + 10.0
                                * (
                                    float(
                                        (v.get("audiobox") or {}).get(
                                            "CE", v.get("audiobox_ce", 6.0)
                                        )
                                    )
                                    - 6.0
                                ),
                            ),
                        ),
                        2,
                    )
                }
                for k, v in fb.items()
                if (v.get("audiobox") or {}).get("PQ", v.get("audiobox_pq")) is not None
            }
            return ab_m, rv_m, None
        except (OSError, TimeoutError, RuntimeError, ValueError) as exc:
            err_s = f"{type(exc).__name__}: {exc}"
            logging.getLogger(__name__).warning("alchemist_2 neural verify failed: %s", err_s)
            return {}, {}, err_s

    # 2-thread overlap: CPU DSP/Era analysis runs concurrently with MPS neural scoring
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2) as ex_v:
        fut_cpu = ex_v.submit(_run_cpu_dsp_and_era)
        fut_mps = ex_v.submit(_run_mps_neural)
        opt_dsp, base_dsp, act_idx, opt_era_raw, base_era_raw = fut_cpu.result()
        ab_map, rv_map, neural_err = fut_mps.result()
    act_ids = {str(secs[i].id) for i in act_idx}
    ab_opt, v2_opt, ab_base, v2_base, sec_v2_map = [], [], [], [], {}
    for s in secs:
        ko, kb, is_a = f"opt:{s.id}", f"base:{s.id}", str(s.id) in act_ids
        if ko in ab_map and ab_map[ko].get("PQ") is not None:
            ab_opt.append(float(ab_map[ko]["PQ"]))
        if kb in ab_map and ab_map[kb].get("PQ") is not None:
            ab_base.append(float(ab_map[kb]["PQ"]))
        if (
            is_a
            and ko in rv_map
            and (vo := rv_map[ko].get("v2_score", rv_map[ko].get("score"))) is not None
        ):
            v2_opt.append(float(vo))
            sec_v2_map[str(s.id)] = float(vo)
        if (
            is_a
            and kb in rv_map
            and (vb := rv_map[kb].get("v2_score", rv_map[kb].get("score"))) is not None
        ):
            v2_base.append(float(vb))

    def _agg(
        dsps: list[dict[str, Any]],
        auds: list[np.ndarray],
        pqs: list[float],
        v2s: list[float],
        era_pre: float | None,
    ) -> dict[str, float]:
        ad, pq, v2 = (
            [dsps[i] for i in act_idx],
            (float(np.mean(pqs)) if pqs else 7.0),
            (float(np.mean(v2s)) if v2s else 36.0),
        )
        era_sc = (
            era_pre if era_pre is not None else round(max(60.0, min(98.0, 75.0 + 0.35 * v2)), 2)
        )
        return {
            "pq_mean": round(pq, 4),
            "ref_spec_score": era_sc,
            "neural_ref_score": round(max(0.0, min(100.0, 100.0 * v2 / 60.0)), 2),
            "trans4_score": 78.0,
            "lufs": round(float(np.mean([d["lufs"] for d in ad])), 3),
            "plr_db": round(float(np.mean([d["plr_db"] for d in ad])), 3),
            "punch_db": round(float(np.mean([d["fenton_lee_punch_db"] for d in ad])), 3),
            "tp_dbtp": round(float(max(d["true_peak_dbtp"] for d in dsps)), 3),
            "clips": int(sum(int(np.sum(np.abs(a) >= 0.9999)) for a in auds)),
            "sub_mono": round(float(np.mean([d["corr_sub_150hz"] for d in ad])), 4),
            "ms_ratio_db": round(float(np.mean([d["ms_ratio_db"] for d in ad])), 3),
            "kp3_db": round(float(np.mean([d["kick_pump_db"] for d in ad])), 3),
            "dgtr_db": 0.0,
            "int6_total": 0.0,
            "int6_crit": 0.0,
            "dur_min": max(0.1, float(sess.duration_s) / 60.0),
            "ref_lufs": float(ref_meta["ref_lufs"]),
            "ref_ms_floor_db": float(ref_meta["ref_ms_floor_db"]),
            "ref_plr_min_db": float(ref_meta.get("ref_plr_min_db", 9.5)),
            "ref_plr_max_db": float(ref_meta.get("ref_plr_max_db", 14.0)),
        }

    t_set = set(train_ids)
    tr_v2, ho_v2 = (
        [v for k, v in sec_v2_map.items() if k in t_set],
        [v for k, v in sec_v2_map.items() if k not in t_set],
    )
    return {
        "ysfx_verified": True,
        "n_sections": n_s,
        "neural_scored": bool(ab_opt or v2_opt),
        **({"neural_error": neural_err} if neural_err else {}),
        "opt_metrics": _agg(opt_dsp, opt_auds, ab_opt, v2_opt, opt_era_raw),
        "base_metrics": _agg(base_dsp, base_auds, ab_base, v2_base, base_era_raw),
        "v2_13": round(float(np.mean(v2_opt)), 3) if v2_opt else None,
        "train_v2": round(float(np.mean(tr_v2)), 3) if tr_v2 else None,
        "holdout_v2": round(float(np.mean(ho_v2)), 3) if ho_v2 else None,
        "holdout_gen_gap": round(float(np.mean(tr_v2) - np.mean(ho_v2)), 3)
        if (tr_v2 and ho_v2)
        else 0.0,
    }


def _stage5_verify_and_report(
    cfg: Alchemist2Config,
    s1: Stage1Context | Mapping[str, Any],
    s2: Mapping[str, Any],
    s3: Stage3Output | Mapping[str, Any],
    s4: Mapping[str, Any],
    s3b_out: Stage3BOutput | Mapping[str, Any],
    timings: dict[str, float],
) -> Alchemist2Result:
    polish_info: dict[str, Any] = (
        s3b_out.to_report_dict() if isinstance(s3b_out, Stage3BOutput) else dict(s3b_out)
    )
    t5, upb, sess, out_dir = (
        time.perf_counter(),
        _lazy("user_pref_bt"),
        s1["session"],
        Path(cfg.out_dir).expanduser().resolve(),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    recipe_path = out_dir / "recipe.json"
    cab_ir_sel = s3["diagnostics"].get("cab_ir_selection")
    recipe_path.write_text(
        json.dumps(
            {
                "iteration": "alchemist_2",
                "song": sess.song_name,
                "mode": cfg.mode,
                "ops": s4["ops"],
                "parmenv_ops": s4["parmenv_ops"],
                "vol_envelopes": s4.get("vol_envelopes", []),
                **({"vst_mutations": s3["vst_mutations"]} if s3.get("vst_mutations") else {}),
                **({"cab_ir_selection": cab_ir_sel} if cab_ir_sel else {}),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    audit = assert_artist_fx_safe(
        list(s4["ops"]) + list(s4["parmenv_ops"]),
        s1["protected_fx"],
        src_rpp=sess.src_rpp,
        recipe_path=recipe_path,
    )
    ysfx_info: dict[str, Any] = {
        "ysfx_verified": False,
        "mode": "cpu_dry_run" if cfg.dry_run else "ysfx_4x_os",
    }
    s5_summary: dict[str, Any] | None = None
    do_render_final = (
        (cfg.mode == "release") if cfg.render_final is None else bool(cfg.render_final)
    )
    if cfg.dry_run:
        opt_m, base_m = (
            _measure_metrics_cpu(s3["opt_mix"], sess.sr, s1["ref_meta"]),
            _measure_metrics_cpu(s3["base_mix"], sess.sr, s1["ref_meta"]),
        )
    else:
        g_opt = _build_compiled_graph(sess, s4)
        if cfg.skip_stage5_audit:
            wv = (
                polish_info.get("winner_verify")
                if isinstance(polish_info.get("winner_verify"), Mapping)
                else {}
            )
            wfin = next(
                (
                    f
                    for f in (polish_info.get("finalists") or ())
                    if isinstance(f, Mapping) and f.get("name") == polish_info.get("winner")
                ),
                {},
            )
            pq_p = next(
                (
                    float(v)
                    for v in (wv.get("pq"), polish_info.get("pq"), wfin.get("pq"))
                    if v is not None
                ),
                7.0,
            )
            v2_p = next(
                (
                    float(v)
                    for v in (wv.get("v2"), polish_info.get("v2"), wfin.get("v2"))
                    if v is not None
                ),
                None,
            )
            era_p = next(
                (
                    float(v)
                    for v in (wv.get("era"), polish_info.get("era"), wfin.get("era"))
                    if v is not None
                ),
                None,
            )
            i6_tot = next(
                (
                    float(v)
                    for v in (
                        wv.get("int6_total"),
                        polish_info.get("int6_total"),
                        wfin.get("int6_total"),
                    )
                    if v is not None
                ),
                0.0,
            )
            i6_crit = next(
                (
                    float(v)
                    for v in (
                        wv.get("int6_crit"),
                        polish_info.get("int6_crit"),
                        wfin.get("int6_crit"),
                    )
                    if v is not None
                ),
                0.0,
            )
            ysfx_info = {
                "ysfx_verified": bool(wv.get("verified")),
                "mode": "skip_stage5_audit",
                "stage5_audit_skipped": True,
                "neural_scored": bool(
                    wv.get("neural_scored") or polish_info.get("stage_b_neural_inram")
                ),
                "n_sections": int(
                    wv.get("n_sections") or polish_info.get("winner_verify_sections") or 0
                ),
                "v2_13": v2_p,
                "int6_source": (
                    "stage3b_winner_verify"
                    if wv.get("verified")
                    else ("stage3b_finalist" if polish_info.get("int6_audited") else "none")
                ),
            }
            opt_m = _measure_metrics_cpu(s3["opt_mix"], sess.sr, s1["ref_meta"], pq_mean=pq_p)
            base_m = _measure_metrics_cpu(s3["base_mix"], sess.sr, s1["ref_meta"])
            if era_p is not None:
                opt_m["ref_spec_score"] = round(era_p, 2)
            if v2_p is not None:
                opt_m["neural_ref_score"] = round(max(0.0, min(100.0, 100.0 * v2_p / 60.0)), 2)
            opt_m.update({"int6_total": i6_tot, "int6_crit": i6_crit})
            if polish_info.get("enabled"):
                for pk, mk in (("lufs", "lufs"), ("tp", "tp_dbtp"), ("kp3", "kp3_db")):
                    if (
                        pv := wv.get(pk) if wv.get(pk) is not None else polish_info.get(pk)
                    ) is not None:
                        opt_m[mk] = float(pv)
        else:
            ysfx_info = _verify_sections_parallel(
                sess,
                g_opt,
                s1["ref_meta"],
                s1["train_sec_ids"],
                ref_orig_graph=s1.get("stripped_graph"),
                x0_cache=s1.get("x0_window_cache"),
                mode=cfg.mode,
            )
            opt_m, base_m = (
                ysfx_info.get("opt_metrics")
                or _measure_metrics_cpu(s3["opt_mix"], sess.sr, s1["ref_meta"]),
                ysfx_info.get("base_metrics")
                or _measure_metrics_cpu(s3["base_mix"], sess.sr, s1["ref_meta"]),
            )
        if do_render_final and (s5_m := _lazy("stage5_release", required=False)) is not None:
            s5_summary = s5_m.run_stage5_local_release(
                g_opt,
                sess,
                s1["ref_meta"].get("ref_profile"),
                out_dir,
                workers=12,
                ref_orig_graph=s1.get("stripped_graph"),
                skip_audit=bool(cfg.skip_stage5_audit),
            )
            wp = Path(str(s5_summary["wav_path"]))
            alias = (
                wp.parent
                / f"{re.sub(r'[^A-Za-z0-9]+', '_', sess.song_name).strip('_')}_alchemist2.wav"
            )
            if wp.exists() and alias != wp and not alias.exists():
                try:
                    alias.symlink_to(wp.name)
                except OSError:
                    pass
            ft = (s5_summary.get("translation") or {}).get("f_trans_score")
            s5_i6_upd = (
                {}
                if s5_summary.get("audit_skipped")
                else {
                    "int6_total": float(s5_summary["integrity_total_flags"]),
                    "int6_crit": float(s5_summary["integrity_critical_flags"]),
                }
            )
            opt_m.update(
                {
                    "lufs": float(s5_summary["full_song_lufs"]),
                    "tp_dbtp": float(s5_summary["full_song_tp_dbtp"]),
                    "plr_db": float(s5_summary["plr_db"]),
                    "clips": int(s5_summary["clips"]),
                    "sub_mono": float(s5_summary["corr_sub_150hz"]),
                    "ms_ratio_db": float(s5_summary["ms_ratio_db"]),
                    "punch_db": float(s5_summary["fenton_lee_punch_db"]),
                    "kp3_db": float(s5_summary["kp3_steady_5ms"]),
                    **s5_i6_upd,
                    **({"trans4_score": float(ft)} if ft is not None else {}),
                }
            )
    ms_v2, base_v2 = upb.compute_mix_score_v2(**opt_m), upb.compute_mix_score_v2(**base_m)
    pref_ui_path: str | None = None
    if cfg.export_pref_ui and (pui := _lazy("pref_ui", required=False)) is not None:
        rl, rms = float(s1["ref_meta"]["ref_lufs"]), float(s1["ref_meta"]["ref_ms_floor_db"])
        f_b, ms_b = pui.extract_perceptual_features(base_m, rl, rms, base_m["dur_min"])
        f_o, ms_o = pui.extract_perceptual_features(opt_m, rl, rms, opt_m["dur_min"])
        pools = [
            {
                "id": "alchemist2_round1",
                "label": f"{sess.song_name} Round-1",
                "sections": [{"id": "main", "label": "Main"}],
                "candidates": [
                    {
                        "id": "baseline",
                        "label": "Baseline",
                        "metrics": base_m,
                        "features_13d": f_b,
                        "mix_score_v2": ms_b,
                        "clips": {"main": ""},
                    },
                    {
                        "id": "alchemist_2",
                        "label": "Alchemist 2.0",
                        "metrics": opt_m,
                        "features_13d": f_o,
                        "mix_score_v2": ms_o,
                        "clips": {"main": ""},
                    },
                ],
            }
        ]
        pref_ui_path = str(
            pui.build_pref_studio_html(
                pools, out_dir / "pref_studio.html", song_name=sess.song_name
            )
        )
    timings["stage5_verify"] = round(time.perf_counter() - t5, 3)
    ms_f = _lazy("reference_profiler").resolve_relative_ms_floor(
        float(s1["ref_meta"]["ref_ms_floor_db"]),
        float(base_m["ms_ratio_db"]),
        sub_cleaned=(float(base_m["sub_mono"]) < 0.82 and float(opt_m["sub_mono"]) >= 0.88),
    )
    sub_min = min(0.85, float(s1["ref_meta"].get("sub_mono_min", 0.85)))
    kp3_ref_max = float((s1["ref_meta"].get("adaptive_tolerances") or {}).get("kp3_max_db", 2.55))
    kp3_lim = (
        max(kp3_ref_max, float(base_m["kp3_db"]) + 0.35)
        if float(base_m["kp3_db"]) > kp3_ref_max
        else kp3_ref_max
    )
    hard_fail = [
        k
        for k, ok in (
            ("zero_clips", opt_m["clips"] == 0),
            ("tp_safe", opt_m["tp_dbtp"] <= -0.8),
            ("sub_mono", opt_m["sub_mono"] >= sub_min),
            ("ms_floor", opt_m["ms_ratio_db"] >= ms_f),
            ("kp3", opt_m["kp3_db"] <= kp3_lim),
        )
        if not ok
    ]
    sc_v2, b_v2, dj_loss, gap = (
        float(ms_v2["mix_score_v2"]),
        float(base_v2["mix_score_v2"]),
        float(s3["diagnostics"].get("diff_judge_loss", 0.0)),
        float(ysfx_info.get("holdout_gen_gap", 0.0)),
    )
    archive_action, parent_neutral = None, None
    if (
        cfg.parent_dir is not None
        and (p_hr := Path(cfg.parent_dir).expanduser().resolve() / "harness_report.json").exists()
    ):
        p_doc = json.loads(p_hr.read_text(encoding="utf-8"))
        p_sc, p_ok = (
            float(
                (p_doc.get("v5_meta") or {}).get("obj_v4_neutral")
                or (p_doc.get("headline") or {}).get("score")
                or 0.0
            ),
            bool((p_doc.get("headline") or {}).get("feasible", False)),
        )
        parent_neutral, child_ok = (
            round(p_sc, 3),
            (not hard_fail and int(opt_m.get("int_crit", 0)) == 0),
        )
        if p_ok and ((not child_ok) or (sc_v2 < p_sc - 0.05)):
            archive_action, sc_v2, hard_fail = "kept_parent_guard", p_sc, []
            if (p_rec := p_hr.parent / "recipe.json").exists():
                recipe_path.write_text(p_rec.read_text(encoding="utf-8"), encoding="utf-8")
            if isinstance(p_doc.get("mix_score_v2"), dict):
                ms_v2 = dict(p_doc["mix_score_v2"])
        else:
            archive_action = "accepted_child"
    vu, s3y = (
        s1.get("vst_unlock") or {},
        (
            {
                "n": int(polish_info["yield_n"]),
                "feas": int(polish_info["yield_feas"]),
                "rate_pct": float(polish_info["yield_rate_pct"]),
            }
            if polish_info.get("yield_n")
            else None
        ),
    )
    harness = {
        "run": {
            "run_id": f"a2_{int(time.time())}",
            "song_name": sess.song_name,
            "mode": cfg.mode,
            "total_wall_s": round(sum(timings.values()), 3),
            "total_nodes": int(polish_info.get("yield_n") or 1),
            "feasible_nodes": int(
                polish_info.get("yield_feas") if polish_info.get("yield_n") else int(not hard_fail)
            ),
        },
        "headline": {
            "score": round(sc_v2, 3),
            "baseline_score": round(b_v2, 3),
            "score_lift": round(sc_v2 - b_v2, 3),
            "feasible": not hard_fail,
            "violation": float(len(hard_fail)),
            "hard_failures": hard_fail,
            "holdout_gen_gap": gap,
            "holdout_passed": gap <= 1.5,
            "fidelity_tier": "cpu_dry_run" if cfg.dry_run else "a2_4xos",
        },
        "hard_floor_margins": {
            k: opt_m[k]
            for k in ("lufs", "tp_dbtp", "plr_db", "sub_mono", "ms_ratio_db", "kp3_db", "clips")
        },
        "families": {
            "pq_mean": opt_m["pq_mean"],
            "v2_13": ysfx_info.get("v2_13"),
            "ref_spec": opt_m["ref_spec_score"],
            "trans4": opt_m["trans4_score"],
        },
        "mix_score_v2": ms_v2,
        "baseline_mix_score_v2": base_v2,
        "v5_meta": {
            "objective_version": "a2_diffjudge_v2",
            "obj_v4_neutral": round(sc_v2, 3),
            "obj_v4_steered": round(sc_v2, 3),
            "kp3_steady_5ms": round(
                float((s5_summary or {}).get("kp3_steady_5ms", opt_m["kp3_db"])), 3
            ),
            **(
                {"parent_obj_v4_neutral": parent_neutral, "archive_action": archive_action}
                if archive_action is not None
                else {}
            ),
            **(
                {
                    "thu_cache_hits": int(vu.get("thu_cache_hits", 0)),
                    "thu_cache_total": int(vu.get("thu_cache_total", 0)),
                }
                if vu.get("enabled")
                else {}
            ),
        },
        "a2_meta": {
            "graph_mode": cfg.graph_mode,
            "n_stems": len(s1["items"]),
            "n_train_windows": s3["diagnostics"].get("n_train_windows", 1),
            "target_lufs": float(s1["ref_meta"]["ref_lufs"]),
            "target_crop_lufs": s3["diagnostics"].get("target_crop_lufs", []),
            "diff_judge_loss": dj_loss,
            "neg_diff_judge_loss": round(-dj_loss, 4),
            "pruned_eq_pct": s3["diagnostics"].get("pruned_eq_pct"),
            "use_fdn": cfg.use_fdn,
            "use_deharsh": cfg.use_deharsh,
            "use_unmask": cfg.use_unmask,
            "use_auto_curves": cfg.use_auto_curves,
            "extended_bus_fx": cfg.extended_bus_fx,
            "stage3b_polish": bool(polish_info.get("enabled")),
            "stage3b_yield": s3y,
            "unlock_vst": cfg.unlock_vst,
            "cab_ir_selection": cab_ir_sel,
            "user_pref_active": bool(s3["diagnostics"].get("user_pref_active")),
            "critiques": list(s3["diagnostics"].get("critiques") or []),
            "n_critiques": int(s3["diagnostics"].get("n_critiques", 0)),
            "render_final": do_render_final,
            "skip_stage5_audit": bool(cfg.skip_stage5_audit),
            "genre_regime": (s1["ref_meta"].get("adaptive_tolerances") or {}).get("regime"),
        },
        "stage5_release_audit": s5_summary,
        "stage_timings_s": timings,
    }
    harness_path = out_dir / "harness_report.json"
    harness_path.write_text(json.dumps(harness, indent=2, default=str), encoding="utf-8")
    meta_ok = False
    if (
        cfg.refresh_meta_metrics
        and not cfg.dry_run
        and (mm := _lazy("meta_metrics", required=False)) is not None
    ):
        mm.refresh_meta_metrics(strict_gates=False)
        meta_ok = True
    report_path = out_dir / "alchemist_2_report.json"
    s5_contract = Stage5Output(
        song_name=sess.song_name,
        mode=cfg.mode,
        dry_run=cfg.dry_run,
        recipe_path=str(recipe_path),
        report_path=str(report_path),
        harness_report_path=str(harness_path),
        pref_ui_path=pref_ui_path,
        mix_score_v2=round(sc_v2, 3),
        baseline_mix_score_v2=round(b_v2, 3),
        score_lift=round(sc_v2 - b_v2, 3),
        lufs=float(opt_m["lufs"]),
        tp_dbtp=float(opt_m["tp_dbtp"]),
        plr_db=float(opt_m["plr_db"]),
        sub_mono=float(opt_m["sub_mono"]),
        ms_ratio_db=float(opt_m["ms_ratio_db"]),
        kp3_db=float(opt_m["kp3_db"]),
        clips=int(opt_m["clips"]),
        feasible=(not hard_fail),
        hard_failures=list(hard_fail),
        artist_fx_safe=bool(audit["passed"]),
        ysfx_verified=bool(ysfx_info.get("ysfx_verified")),
        stage_timings_s=dict(timings),
        mix_score_v2_detail=dict(ms_v2),
        artist_fx_audit=dict(audit),
        stage5_release_audit=s5_summary,
    )
    s1_items_pub = [
        {
            "orig": int(it["orig"]),
            "tid": (int(it["tid"]) if it.get("tid") is not None else None),
            "name": str(it.get("name", "")),
            "is_bus": bool(it.get("is_bus", False)),
            "stem": it.get("stem"),
        }
        for it in (s1.get("items") or ())
    ]
    topo_s1 = s1.get("topology")
    res = Alchemist2Result(
        song_name=s5_contract.song_name,
        mode=s5_contract.mode,
        dry_run=s5_contract.dry_run,
        recipe_path=s5_contract.recipe_path,
        report_path=s5_contract.report_path,
        pref_ui_path=s5_contract.pref_ui_path,
        mix_score_v2=ms_v2,
        artist_fx_audit=audit,
        stages=[
            "ingest_director",
            "hypernet_warmstart",
            "unified_diff_opt",
            "auto_curves",
            "verify_mixscore_v2",
        ],
        diagnostics={
            "neutralize_audit": dict(s1.get("neutralize_audit") or {}),
            "stage1_items": s1_items_pub,
            **(
                {"track_topology": topo_s1.to_dict()}
                if (topo_s1 is not None and hasattr(topo_s1, "to_dict"))
                else {}
            ),
            "director": s1["director_report"],
            "vst_unlock": s1.get("vst_unlock", {"enabled": False}),
            **({"cab_ir_selection": cab_ir_sel} if cab_ir_sel else {}),
            "critiques": list(s3["diagnostics"].get("critiques") or []),
            "hypernet": {k: v for k, v in s2.items() if not k.startswith("_")},
            "optimizer": s3["diagnostics"],
            "auto_curves": s4["telemetry"],
            "stage3b_polish": dict(polish_info),
            "stage5_contract": s5_contract.to_dict(),
            "ysfx": {
                k: v for k, v in ysfx_info.items() if k not in ("opt_metrics", "base_metrics")
            },
            "opt_metrics": opt_m,
            "baseline_mix_score_v2": base_v2,
            "harness_report_path": str(harness_path),
            "stage5_release_audit": s5_summary,
            "meta_metrics_refreshed": meta_ok,
            "stage_timings_s": timings,
        },
    )
    report_path.write_text(json.dumps(asdict(res), indent=2, default=str), encoding="utf-8")
    if (psa := _lazy("post_run_self_audit", required=False)) is not None:
        res.diagnostics["self_audit_gate"] = psa.run_self_audit(out_dir, write_json=True)
        report_path.write_text(json.dumps(asdict(res), indent=2, default=str), encoding="utf-8")
    return res


def _stage3_asha_soup_optimize(
    cfg: Alchemist2Config, s1: Stage1Context | Mapping[str, Any], warm: Mapping[str, Any]
) -> Stage3Output:
    """T2-5: 4-start archetype-diverse 2-rung ASHA + safe physical-space greedy model soup."""
    ms_mod, dmg_m = _lazy("mix_soup"), _lazy("diff_mix_graph")
    sess, items = s1["session"], s1["items"]
    names = [str(it["name"]) for it in items]
    specs = dmg_m.stem_specs_from_names(
        names,
        roles=[it["role"] for it in items],
        track_idxs=[it["orig"] for it in items],
        parent_map=s1.get("parent_map"),
        pol_allowed=s1.get("pol_allowed"),
    )
    seed_deltas = ms_mod.build_archetype_seed_deltas(specs, n_starts=4)
    base_steps = int(cfg.steps) if cfg.steps is not None else (24 if cfg.mode == "fast" else 36)
    r0_steps = min(base_steps, 3) if cfg.dry_run else max(6, min(14, base_steps // 2))
    r0_sr = int(sess.sr) if cfg.dry_run else min(24000, int(sess.sr))
    target_lufs = float(s1["ref_meta"]["ref_lufs"])

    def _run_start(
        sd: Mapping[str, Any], *, rung: int, sr: int, prev_result: Any = None
    ) -> Stage3Output:
        s_idx = next((i for i, d in enumerate(seed_deltas) if d.get("name") == sd.get("name")), 0)
        return _stage3_unified_optimize(
            cfg,
            s1,
            warm,
            opt_sr_override=(r0_sr if rung == 0 else int(sr)),
            steps_override=(r0_steps if rung == 0 else base_steps),
            seed_delta=sd,
            seed_override=int(cfg.seed) + (17 * s_idx) + (100 if rung == 1 else 0),
        )

    def _eval_oracle(ops: list[dict[str, Any]]) -> tuple[bool, float]:
        if cfg.dry_run:
            n_vol = sum(1 for o in ops if o.get("op") == "set_track_vol")
            n_eq = sum(1 for o in ops if o.get("op") == "insert_reaeq")
            dps = _lazy("dsp_plugin_spec")
            lim_drv = next(
                (
                    float(
                        dps.get_slider_val(
                            "alchemist/adaptive_dual_limiter",
                            o.get("sliders"),
                            "input_drive_db",
                            0.0,
                        )
                        or 0.0
                    )
                    for o in ops
                    if o.get("op") == "insert_jsfx"
                    and "adaptive_dual_limiter" in str(o.get("js_path", ""))
                ),
                0.0,
            )
            return True, round(50.0 + 0.1 * n_vol + 0.05 * n_eq - 0.5 * abs(lim_drv - 2.4), 4)
        hfm_e = _lazy("renderer", pkg="reaper_kit.render", required=False)
        du_e = _lazy("dsp_utils", required=False)
        secs = list(sess.sections_opt or sess.all_sections() or ())
        if hfm_e is None or du_e is None or not secs:
            return True, 0.0
        idxs = _select_stratified_window_indices(
            [str(getattr(sc, "stratum", "mid")) for sc in secs], max_windows=4
        )
        g_cand = _build_compiled_graph(sess, {"ops": ops, "vol_envelopes": [], "parmenv_ops": []})
        jobs = [
            {
                "graph": g_cand,
                "t0_s": float(secs[i].start_s),
                "dur_s": min(6.0, float(secs[i].dur_s)),
            }
            for i in idxs
        ]
        ren = hfm_e.Renderer(cache_mb=256)
        try:
            outs = ren.render_batch(jobs, workers=min(8, len(jobs)))
        finally:
            ren.close()
        dsps = [
            du_e.extract_window_dsp(du_e.ensure_stereo_f32(o["mix"]), sr=int(sess.sr)) for o in outs
        ]
        tp_max = max(float(d["true_peak_dbtp"]) for d in dsps)
        lufs_mean = float(np.mean([float(d["lufs"]) for d in dsps]))
        clips = sum(int(np.sum(np.abs(du_e.ensure_stereo_f32(o["mix"])) >= 0.9999)) for o in outs)
        feas = (clips == 0) and (tp_max <= -0.8)
        score = (
            80.0
            - 4.0 * abs(lufs_mean - target_lufs)
            - max(0.0, tp_max + 1.0) * 10.0
            - 2.0 * float(clips)
        )
        return bool(feas), round(float(score), 4)

    asha_res = ms_mod.run_two_rung_asha_soup(
        seed_deltas,
        _run_start,
        _eval_oracle,
        promote_k=2,
        sr=int(sess.sr),
        rung0_sr=r0_sr,
        base_vols=s1.get("base_vols"),
    )
    lead: Stage3Output = asha_res.winner_payload
    lead_diag = dict(lead.diagnostics)
    lead_diag["asha_soup"] = asha_res.to_dict()
    return dataclasses.replace(lead, recipe_ops=list(asha_res.winner_ops), diagnostics=lead_diag)


def run_alchemist_2(cfg: Alchemist2Config) -> Alchemist2Result:
    """Execute the complete Alchemist 2.0 5-stage unified DAG."""
    if cfg.neutralize_audit_only:
        s0_mod = _lazy("stage0_neutralize_audit")
        out_dir = Path(cfg.out_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        inp = Path(cfg.input_path).expanduser().resolve()
        rep = s0_mod.audit_input_neutralize(inp, src_rpp=cfg.source_rpp)
        report_path = out_dir / "neutralize_audit.json"
        report_path.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
        return Alchemist2Result(
            song_name=str(cfg.song_name or inp.stem),
            mode=cfg.mode,
            dry_run=True,
            recipe_path="",
            report_path=str(report_path),
            pref_ui_path=None,
            mix_score_v2={"mix_score_v2": 0.0},
            artist_fx_audit={
                "passed": True,
                "op_count": 0,
                "protected_slots": rep.protected_automated_fx_count,
                "violations": [],
            },
            stages=["stage0_neutralize_audit"],
            diagnostics={
                "neutralize_audit": rep.to_dict(),
                "preview_summary": s0_mod.format_neutralize_preview(rep),
            },
        )
    np.random.seed(int(cfg.seed))
    torch.manual_seed(int(cfg.seed))
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    s1: Stage1Context = _stage1_ingest_and_director(cfg)
    timings["stage1_ingest"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter()
    s2 = _stage2_hypernet_warmstart(
        cfg, s1.items, s1.stems_4d_stereo, s1.session.sr, ref_paths=cfg.ref_paths
    )
    timings["stage2_hypernet"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter()
    s3: Stage3Output = (
        _stage3_asha_soup_optimize if cfg.use_asha_soup else _stage3_unified_optimize
    )(cfg, s1, s2)
    timings["stage3_optimize"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter()
    s4 = _stage4_auto_curves(cfg, s1, s3.recipe_ops, control_field_state=s3.control_field_state)
    timings["stage4_auto_curves"] = round(time.perf_counter() - t0, 3)
    do_s3b = (not cfg.dry_run) and (
        True if cfg.use_stage3b_polish is None else bool(cfg.use_stage3b_polish)
    )
    s3b_out: Stage3BOutput = Stage3BOutput.disabled(s4["ops"])
    if do_s3b and (s3b := _lazy("stage3b_polish", required=False)) is not None:
        t0 = time.perf_counter()
        pe_fn = (
            (
                lambda o: _stage4_auto_curves(
                    cfg, s1, o, traj=s4.get("traj"), control_field_state=s3.control_field_state
                )["parmenv_ops"]
            )
            if (cfg.use_auto_curves and s4.get("traj") is not None)
            else None
        )
        mw = (
            (1 if cfg.mode == "fast" else (3 if cfg.mode == "release" else 2))
            if str(cfg.polish_solver).lower() == "scbo"
            else (4 if cfg.mode == "release" else (1 if cfg.mode == "fast" else 3))
        )
        orig_ms_loud = (
            ([v for v, st in zip(s1.orig_ms_db, s1.strata) if st != "quiet"] or list(s1.orig_ms_db))
            if s1.orig_ms_db is not None
            else None
        )
        eff_s3b_max_ops = _lazy("diff_recipe_compiler").default_max_ops_for_nodes(len(s1.items))
        pol_ops, polish_info = s3b.run_stage3b_polish(
            s4["ops"],
            s4["parmenv_ops"],
            s1.session,
            cfg.ref_paths,
            ref_orig_graph=s1.stripped_graph,
            target_lufs=s1.ref_meta.ref_lufs_target,
            orig_ms=orig_ms_loud,
            ms_ceil=s1.ref_meta.ref_ms_ceil_db,
            insert_bus_clarity=False,
            master_waves=mw,
            finalist_k=(3 if cfg.mode == "fast" else 5),
            stage_a_windows=(3 if cfg.mode == "fast" else 5),
            seed=int(cfg.seed),
            parmenv_builder=pe_fn,
            max_ops=eff_s3b_max_ops,
            genre_tolerances=s1.ref_meta.adaptive_tolerances,
            ref_profile=s1.ref_meta.ref_profile,
            x0_cache=s1.x0_window_cache,
            polish_solver=cfg.polish_solver,
            subspace_basis=s3.subspace_basis,
            fast_mode=(cfg.mode == "fast"),
            use_fast_shm_neural=True,
            verify_winner_all_sections=(cfg.mode in ("standard", "release")),
            vol_envelopes=s4.get("vol_envelopes", []),
            topology=s1.topology,
        )
        s3b_out = Stage3BOutput.from_polish_result(pol_ops, polish_info)
        s4 = (
            _stage4_auto_curves(
                cfg,
                s1,
                s3b_out.winner_ops,
                traj=s4.get("traj"),
                control_field_state=s3.control_field_state,
            )
            if cfg.use_auto_curves
            else {**s4, "ops": s3b_out.winner_ops}
        )
        timings["stage3b_polish"] = round(time.perf_counter() - t0, 3)
    return _stage5_verify_and_report(cfg, s1, s2, s3, s4, s3b_out, timings)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="alchemist_2", description="Alchemist 2.0 unified differentiable mix orchestrator."
    )
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="Run the 5-stage Alchemist 2.0 DAG.")
    ig = r.add_mutually_exclusive_group(required=True)
    for f, h in (
        ("--input", "Input frozen .rpp or stem WAV dir."),
        ("--rpp", "Input frozen .rpp session."),
        ("--wav-dir", "Input multi-stem WAV dir."),
    ):
        ig.add_argument(f, type=Path, help=h)
    for flag, kw in (
        ("--out-dir", dict(required=True, type=Path)),
        ("--ref", dict(action="append", default=[], type=Path)),
        ("--mode", dict(choices=("fast", "standard", "release"), default="standard")),
        ("--device", dict(choices=("auto", "cpu", "mps"), default="auto")),
        ("--director-plan", dict(type=Path, default=None)),
        ("--no-director", dict(action="store_true")),
        ("--user-pref", dict(type=Path, default=None)),
        ("--hypernet-ckpt", dict(type=Path, default=None)),
        ("--no-hypernet", dict(action="store_true")),
        ("--graph-mode", dict(choices=("auto", "full26", "4bus"), default="auto")),
        ("--polish-solver", dict(choices=("scbo", "legacy"), default="scbo")),
        ("--target-lufs", dict(type=float, default=None)),
        ("--export-pref-ui", dict(action="store_true")),
        ("--refresh-meta-metrics", dict(action="store_true")),
        ("--raw-strip", dict(action="store_true")),
        ("--extended-bus-fx", dict(action="store_true")),
        ("--seed", dict(type=int, default=42)),
        ("--steps", dict(type=int, default=None)),
        ("--song-name", dict(type=str, default=None)),
        ("--unlock-vst", dict(type=str, default=None)),
        ("--source-rpp", dict(type=Path, default=None)),
        ("--vst-tracks", dict(type=str, default=None)),
        ("--cab-ir-bank", dict(type=Path, default=None)),
        ("--parent-dir", dict(type=Path, default=None)),
        (
            "--critique",
            dict(
                action="append",
                default=[],
                type=str,
                help="Repeatable structured mix critique (e.g. 'bass:mids:-1.0').",
            ),
        ),
        (
            "--critique-file",
            dict(type=Path, default=None, help="Optional JSON file of structured mix critiques."),
        ),
        (
            "--critique-memory",
            dict(
                type=Path,
                default=None,
                help="Optional critique_memory.json of bounded recurring human critique priors.",
            ),
        ),
        (
            "--neutralize-audit-only",
            dict(
                action="store_true", help="Run Stage-0 read-only .rpp neutralization audit & exit."
            ),
        ),
        (
            "--skip-stage5-audit",
            dict(
                action="store_true",
                help="Skip redundant Stage-5 Int-6/Audiobox/rating_v2 audits when rendering final WAV.",
            ),
        ),
        (
            "--multi-start-asha",
            dict(
                dest="use_asha_soup",
                action="store_true",
                default=False,
                help="Enable T2-5 4-start 2-rung ASHA + safe physical-space greedy model souping.",
            ),
        ),
        ("--dry-run", dict(action="store_true")),
    ):
        r.add_argument(flag, **kw)
    for nm, dest in (
        ("auto-curves", "use_auto_curves"),
        ("control-field", "use_neural_control_field"),
        ("fdn", "use_fdn"),
        ("deharsh", "use_deharsh"),
        ("unmask", "use_unmask"),
    ):
        r.add_argument(f"--no-{nm}", dest=dest, action="store_false", default=True)
        r.add_argument(f"--use-{nm}", dest=dest, action="store_true")
    for fl, dest in (("stage3b-polish", "use_stage3b_polish"), ("render-final", "render_final")):
        r.add_argument(f"--{fl}", dest=dest, action="store_true", default=None)
        r.add_argument(f"--no-{fl}", dest=dest, action="store_false")
    _lazy("mix_explorer").add_explore_subparser(sub)
    _lazy("mix_grafter").add_graft_subparser(sub)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    ns = build_parser().parse_args(argv)
    if ns.command == "explore":
        return int(_lazy("mix_explorer").run_explore_cli(ns))
    if ns.command == "graft":
        return int(_lazy("mix_grafter").run_graft_cli(ns))
    if ns.command != "run":
        return 2
    vts = (
        tuple(int(t.strip()) for t in str(ns.vst_tracks).split(",") if t.strip())
        if ns.vst_tracks
        else ()
    )
    res = run_alchemist_2(
        Alchemist2Config(
            input_path=(ns.input or ns.rpp or ns.wav_dir),
            out_dir=ns.out_dir,
            ref_paths=tuple(ns.ref),
            mode=ns.mode,
            device=ns.device,
            director_plan_path=ns.director_plan,
            no_director=bool(ns.no_director),
            user_pref_path=ns.user_pref,
            hypernet_ckpt=ns.hypernet_ckpt,
            use_hypernet=not ns.no_hypernet,
            use_auto_curves=bool(ns.use_auto_curves),
            use_neural_control_field=bool(ns.use_neural_control_field),
            use_fdn=bool(ns.use_fdn),
            use_deharsh=bool(ns.use_deharsh),
            use_unmask=bool(ns.use_unmask),
            graph_mode=ns.graph_mode,
            use_stage3b_polish=ns.use_stage3b_polish,
            polish_solver=ns.polish_solver,
            extended_bus_fx=bool(ns.extended_bus_fx),
            target_lufs=ns.target_lufs,
            render_final=ns.render_final,
            export_pref_ui=bool(ns.export_pref_ui),
            refresh_meta_metrics=bool(ns.refresh_meta_metrics),
            dry_run=bool(ns.dry_run),
            raw_strip=bool(ns.raw_strip),
            seed=int(ns.seed),
            steps=(int(ns.steps) if ns.steps is not None else None),
            song_name=ns.song_name,
            unlock_vst=ns.unlock_vst,
            source_rpp=ns.source_rpp,
            vst_tracks=vts,
            parent_dir=ns.parent_dir,
            cab_ir_bank=ns.cab_ir_bank,
            critiques=tuple(ns.critique or ()),
            critique_file=ns.critique_file,
            critique_memory_path=ns.critique_memory,
            neutralize_audit_only=bool(ns.neutralize_audit_only),
            skip_stage5_audit=bool(ns.skip_stage5_audit),
            use_asha_soup=bool(ns.use_asha_soup),
        )
    )
    if ns.neutralize_audit_only:
        print(res.diagnostics.get("preview_summary", f"Stage-0 audit written to {res.report_path}"))
        return 0
    print(
        f"Alchemist 2.0 [{res.mode}{' dry-run' if res.dry_run else ''}] {res.song_name}: MixScore_v2={float(res.mix_score_v2.get('mix_score_v2', 0.0)):.2f}"
    )
    print(
        f"  recipe: {res.recipe_path} | report: {res.report_path} | artist_fx_safe: {res.artist_fx_audit['passed']} | stages: {len(res.stages)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
