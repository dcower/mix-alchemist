"""Shared lazy-import, safety check, and stratified window sampling helpers for Alchemist 2.0."""

from __future__ import annotations

import importlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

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
        and (sp := _lazy("linter", pkg="reaper_kit.rpp", required=False))
    ):
        rpp_lint = sp.lint_recipe(
            {"iteration": "alchemist2", "ops": list(ops)},
            src_rpp=src_rpp,
            strict_budget=False,
        )
        violations.extend(f"rpp_lint: {e}" for e in rpp_lint.get("errors", ()))
        if recipe_path is not None and Path(recipe_path).exists():
            try:
                aft = sp.audit_recipe_artist_fx_touches(src_rpp, recipe_path)
            except (KeyError, ValueError):
                aft = {}
            violations.extend(f"artist_fx_audit: {v}" for v in aft.get("violations", ()))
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
        except (OSError, RuntimeError, sf.LibsndfileError):  # noqa: PERF203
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
