"""Generalized, Genre-Agnostic Post-Run Self-Audit Gate for Alchemist 2.0.

Separates objective software/pipeline bugs (hard `FAIL`, never valid on any song)
from genre-dependent musical telemetry (`WARN` only, never hard `FAIL`):
  Hard FAIL checks:
    1. `limiter_drive_rail`         — Track-0 limiter `input_drive_db` slammed within 5% of rail
    2. `collapsed_leaf_stems`       — Unmuted non-silent leaf WAV track collapsed/missing from DiffMixGraph
    3. `stage3b_unaudited_winner`   — Stage-3b winner has `int6_audited == False`
    4. `stage3b_dropped_vol_envelopes` — Stage-3b evaluated without Stage-4's `vol_envelopes`
    5. `jacobian_subspace_fallback` — `extract_jacobian_active_subspace` runtime crash/fallback
    6. `stage5_placeholder_fallback`— Stage-5 reported placeholder `pq=7.0` or 0% release integrity coverage
    7. `flat_static_volenv2`        — Flat static `VOLENV2` (dynamic range < 0.15 dB and |mean| > 0.35 dB)
  Informational WARN telemetry (NEVER hard FAIL):
    1. `grad_telemetry_summary`     — Per-loss gradient share table (WARN >55% dominance / <2% user-intent)
    2. `rail_and_dead_fx_summary`   — Master/bus EQ rail saturation & dead extended bus FX
    3. `ref_stem_corridor_summary`  — 40-8000 Hz family-by-family ref corridor deltas (WARN >3.5 dB)
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


@dataclass
class SelfAuditFinding:
    """Single structured audit finding emitted into `self_audit_gate.json`."""

    code: str
    severity: str  # "FAIL" | "WARN"
    message: str
    details: dict[str, Any] = field(default_factory=dict)


def _load_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def _resolve_limiter_drive_rails(stage3b_enabled: bool) -> tuple[float, float]:
    """Return effective optimization rails `(lo, hi)` for Track-0 `adaptive_dual_limiter.input_drive_db`."""
    rack_lo, rack_hi = -4.5, 10.5
    try:
        from mix_alchemist.engine.diff_bus_stage import CleanMasterRackV2

        for key, lo, hi, _ in CleanMasterRackV2._SPEC:
            if key == "input_drive_db":
                rack_lo, rack_hi = float(lo), float(hi)
                break
    except (ImportError, AttributeError, ValueError):
        pass
    if stage3b_enabled:
        try:
            from mix_alchemist.engine.stage3b_polish import _MASTER_SPEC

            if "lim_drv" in _MASTER_SPEC:
                _, _, s3b_lo, s3b_hi, _ = _MASTER_SPEC["lim_drv"]
                return float(s3b_lo), float(s3b_hi)
        except (ImportError, AttributeError, ValueError):
            pass
    return rack_lo, rack_hi


def _check_limiter_drive_rail(
    recipe: Mapping[str, Any], *, stage3b_enabled: bool
) -> tuple[list[SelfAuditFinding], dict[str, Any]]:
    ops = recipe.get("ops") or ()
    lim_op = next(
        (
            o
            for o in ops
            if isinstance(o, Mapping)
            and o.get("op") == "insert_jsfx"
            and int(o.get("track", -1)) == 0
            and "adaptive_" in str(o.get("js_path", "")).lower()
            and not o.get("bypassed")
        ),
        None,
    )
    if lim_op is None or not (lim_op.get("sliders") or ()):
        return [], {"checked": False, "reason": "no_track0_limiter"}
    from mix_alchemist.engine.dsp_plugin_spec import get_slider_val

    lim_val = get_slider_val(
        str(lim_op.get("js_path", "alchemist/adaptive_dual_limiter")),
        lim_op.get("sliders"),
        "input_drive_db",
    )
    if lim_val is None:
        return [], {"checked": False, "reason": "no_track0_limiter_drive_slider"}
    val = float(lim_val)
    lo, hi = _resolve_limiter_drive_rails(stage3b_enabled)
    # If a run widened rails below Stage-3b's default, widen to hardware bounds cleanly
    if val < lo - 1e-3 or val > hi + 1e-3:
        lo, hi = min(lo, -6.0), max(hi, 12.0)
    span = max(hi - lo, 1e-6)
    margin = 0.05 * span
    pos_pct = round(100.0 * (val - lo) / span, 2)
    slammed_lo = val <= (lo + margin)
    slammed_hi = val >= (hi - margin)
    info = {
        "checked": True,
        "input_drive_db": round(val, 4),
        "rail_lo_db": lo,
        "rail_hi_db": hi,
        "rail_pos_pct": pos_pct,
        "slammed": bool(slammed_lo or slammed_hi),
    }
    if slammed_lo or slammed_hi:
        side = "bottom" if slammed_lo else "top"
        return [
            SelfAuditFinding(
                code="limiter_drive_rail",
                severity="FAIL",
                message=(
                    f"Track-0 limiter input_drive_db={val:.2f} dB slammed within 5% of {side} rail "
                    f"[{lo:.1f}, {hi:.1f}] ({pos_pct:.1f}%) — broken pre-master gain staging"
                ),
                details=info,
            )
        ], info
    return [], info


def _is_wav_non_silent(path: Path, threshold_db: float = -75.0) -> bool:
    """Fast header + 24-point strided RMS probe (~0.5 ms/file) to distinguish real audio from empty stems."""
    if not path.exists():
        return False
    try:
        with sf.SoundFile(str(path), "r") as f:
            n_fr = int(f.frames)
            sr = max(1, int(f.samplerate))
            if n_fr <= 0:
                return False
            blk_n = min(n_fr, int(0.5 * sr))
            n_probes = min(24, max(1, n_fr // max(1, blk_n)))
            probes = np.linspace(0, max(0, n_fr - blk_n), num=n_probes, dtype=int)
            peak_e = 0.0
            for s0 in probes:
                f.seek(int(s0))
                blk = f.read(blk_n, dtype="float32", always_2d=True)
                if blk.size > 0:
                    peak_e = max(peak_e, float(np.mean(blk.astype(np.float64) ** 2)))
            if peak_e <= 0.0:
                return False
            return (10.0 * math.log10(peak_e)) >= threshold_db
    except (OSError, RuntimeError, sf.LibsndfileError):
        return False


def _check_collapsed_leaf_stems(
    report: Mapping[str, Any], harness: Mapping[str, Any]
) -> tuple[list[SelfAuditFinding], dict[str, Any]]:
    diag = report.get("diagnostics") if isinstance(report.get("diagnostics"), Mapping) else {}
    neut = diag.get("neutralize_audit") if isinstance(diag.get("neutralize_audit"), Mapping) else {}
    src_raw = neut.get("src_path")
    stage1_items = diag.get("stage1_items") if isinstance(diag.get("stage1_items"), list) else None
    opt = diag.get("optimizer") if isinstance(diag.get("optimizer"), Mapping) else {}
    n_stems_rep = opt.get("n_stems") or (harness.get("a2_meta") or {}).get("n_stems")
    if not src_raw:
        return [], {"checked": False, "reason": "no_src_path"}
    src_p = Path(str(src_raw))
    if not src_p.exists() or src_p.suffix.lower() != ".rpp":
        return [], {"checked": False, "reason": "src_not_local_rpp"}
    try:
        from reaper_kit.render import renderer as hfm

        g = hfm.Graph.from_rpp(src_p)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        return [], {"checked": False, "reason": f"rpp_load_failed: {exc}"}

    all_unmuted_leaves: list[tuple[int, str, Path]] = []
    unmuted_leaves: list[tuple[int, str, Path]] = []
    for tid, tr in sorted(g.tracks.items()):
        sp = tr.get("stem")
        if not sp or tr.get("muted"):
            continue
        p = Path(str(sp))
        if p.exists():
            all_unmuted_leaves.append((int(tid), str(tr.get("name") or f"T{tid}"), p))
            if _is_wav_non_silent(p):
                unmuted_leaves.append((int(tid), str(tr.get("name") or f"T{tid}"), p))

    if not unmuted_leaves:
        return [], {"checked": True, "n_unmuted_leaves": 0, "missing_leaves": []}

    missing: list[dict[str, Any]] = []
    if stage1_items is not None:
        item_tids = {
            int(it["tid"])
            for it in stage1_items
            if isinstance(it, Mapping) and it.get("tid") is not None and not it.get("is_bus")
        }
        item_stems = {
            str(Path(str(it["stem"])).resolve())
            for it in stage1_items
            if isinstance(it, Mapping) and it.get("stem") and not it.get("is_bus")
        }
        for tid, nm, p in unmuted_leaves:
            if tid not in item_tids and str(p.resolve()) not in item_stems:
                missing.append({"tid": tid, "name": nm, "stem": p.name})
    else:
        # Legacy run without `stage1_items`: detect unmapped leaf stems collapsed by old `_res_orig`
        mapped_tids = set((g.orig_to_tid or {}).values())
        if mapped_tids:
            by_par: dict[int, list[int]] = {}
            for tid, tr in sorted(g.tracks.items()):
                if int(tid) not in mapped_tids and tr.get("stem") and not tr.get("muted"):
                    by_par.setdefault(int(tr.get("parent") or 0), []).append(int(tid))
            promoted: set[int] = set()
            for kids in by_par.values():
                if len(kids) >= 2 and not (
                    len(kids) == 2
                    and all(
                        re.search(r"_[lr]$", str(g.tracks[k].get("name", "")).strip(), re.I)
                        for k in kids
                    )
                ):
                    promoted.update(kids)
            covered_tids = mapped_tids | promoted
            collapsed_cands = [
                (tid, nm, p) for tid, nm, p in unmuted_leaves if tid not in covered_tids
            ]
            anc_buses: set[int] = set()
            for tid, _, _ in all_unmuted_leaves:
                cur = int(g.tracks[tid].get("parent") or 0)
                seen: set[int] = set()
                while cur and cur not in seen and cur in g.tracks:
                    seen.add(cur)
                    if cur in mapped_tids:
                        anc_buses.add(cur)
                    cur = int(g.tracks[cur].get("parent") or 0)
            expected_total = len(all_unmuted_leaves) + len(
                anc_buses - {t for t, _, _ in all_unmuted_leaves}
            )
            if collapsed_cands and (n_stems_rep is None or int(n_stems_rep) < expected_total):
                missing = [
                    {"tid": tid, "name": nm, "stem": p.name} for tid, nm, p in collapsed_cands
                ]

    info = {
        "checked": True,
        "n_unmuted_leaves": len(unmuted_leaves),
        "n_missing_leaves": len(missing),
        "missing_leaves": missing,
    }
    if missing:
        names = ", ".join(m["name"] for m in missing[:6])
        return [
            SelfAuditFinding(
                code="collapsed_leaf_stems",
                severity="FAIL",
                message=f"{len(missing)} unmuted non-silent leaf WAV track(s) collapsed/missing from DiffMixGraph: {names}",
                details=info,
            )
        ], info
    return [], info


def _check_stage3b_integrity(
    report: Mapping[str, Any], recipe: Mapping[str, Any]
) -> tuple[list[SelfAuditFinding], dict[str, Any]]:
    diag = report.get("diagnostics") if isinstance(report.get("diagnostics"), Mapping) else {}
    s3b = diag.get("stage3b_polish") if isinstance(diag.get("stage3b_polish"), Mapping) else {}
    if not s3b or not s3b.get("enabled"):
        return [], {"checked": False, "reason": "stage3b_disabled"}
    findings: list[SelfAuditFinding] = []
    dry_run = bool(report.get("dry_run", False))
    winner_name = s3b.get("winner")
    finalists = s3b.get("finalists") if isinstance(s3b.get("finalists"), list) else []
    win_fin = next(
        (f for f in finalists if isinstance(f, Mapping) and f.get("name") == winner_name), None
    )
    # 1. Unaudited winner check
    win_audited = s3b.get("int6_audited")
    if win_audited is None and isinstance(win_fin, Mapping):
        win_audited = win_fin.get("int6_audited")
    if win_audited is False:
        findings.append(
            SelfAuditFinding(
                code="stage3b_unaudited_winner",
                severity="FAIL",
                message=f"Stage-3b winner '{winner_name}' won with int6_audited=False (unaudited winner loophole)",
                details={"winner": winner_name, "int6_audited": False},
            )
        )
    # 2. Dropped vol_envelopes check
    rec_vol_envs = (
        recipe.get("vol_envelopes") if isinstance(recipe.get("vol_envelopes"), list) else []
    )
    s4_n_ve = len(rec_vol_envs)
    if s4_n_ve == 0:
        ac_tel = diag.get("auto_curves") if isinstance(diag.get("auto_curves"), Mapping) else {}
        s4_n_ve = int(ac_tel.get("n_volenv2") or 0)
    vol_preserved = s3b.get("vol_envelopes_preserved")
    n_ve_eval = s3b.get("n_vol_envelopes_eval")
    if s4_n_ve > 0 and (
        vol_preserved is not True or (n_ve_eval is not None and int(n_ve_eval) == 0)
    ):
        findings.append(
            SelfAuditFinding(
                code="stage3b_dropped_vol_envelopes",
                severity="FAIL",
                message=(
                    f"Stage-3b evaluated candidates without Stage-4's {s4_n_ve} VOLENV2 envelope(s) "
                    f"(vol_envelopes_preserved={vol_preserved!r}, n_vol_envelopes_eval={n_ve_eval!r})"
                ),
                details={
                    "stage4_n_volenv2": s4_n_ve,
                    "vol_envelopes_preserved": vol_preserved,
                    "n_vol_envelopes_eval": n_ve_eval,
                },
            )
        )
    # 3. Jacobian Active Subspace crash/fallback check
    solver = str(s3b.get("solver", "")).lower()
    sub_src = str(s3b.get("subspace_source") or "")
    sub_err = s3b.get("subspace_fallback_error")
    opt_backend = str((diag.get("optimizer") or {}).get("backend") or "")
    if (
        not dry_run
        and solver == "scbo"
        and (sub_err or (sub_src == "physical_fallback_6d" and opt_backend == "diff_mix_graph_v2"))
    ):
        findings.append(
            SelfAuditFinding(
                code="jacobian_subspace_fallback",
                severity="FAIL",
                message=(
                    f"extract_jacobian_active_subspace fell back to '{sub_src}'"
                    + (f" ({sub_err})" if sub_err else " during live SCBO run")
                ),
                details={"subspace_source": sub_src, "subspace_fallback_error": sub_err},
            )
        )
    info = {
        "checked": True,
        "winner": winner_name,
        "winner_int6_audited": win_audited,
        "vol_envelopes_preserved": vol_preserved,
        "n_vol_envelopes_eval": n_ve_eval,
        "subspace_source": sub_src,
        "subspace_fallback_error": sub_err,
    }
    return findings, info


def _check_stage5_placeholder(
    report: Mapping[str, Any], harness: Mapping[str, Any]
) -> tuple[list[SelfAuditFinding], dict[str, Any]]:
    if bool(report.get("dry_run", False)):
        return [], {"checked": False, "reason": "dry_run"}
    diag = report.get("diagnostics") if isinstance(report.get("diagnostics"), Mapping) else {}
    opt_m = diag.get("opt_metrics") if isinstance(diag.get("opt_metrics"), Mapping) else {}
    ysfx = diag.get("ysfx") if isinstance(diag.get("ysfx"), Mapping) else {}
    s3b = diag.get("stage3b_polish") if isinstance(diag.get("stage3b_polish"), Mapping) else {}
    s5_rel = (
        diag.get("stage5_release_audit")
        if isinstance(diag.get("stage5_release_audit"), Mapping)
        else {}
    )
    mode = str(report.get("mode") or (harness.get("run") or {}).get("mode") or "")
    pq_val = opt_m.get("pq_mean")
    ref_spec = opt_m.get("ref_spec_score")
    neural_ref = opt_m.get("neural_ref_score")

    wv = s3b.get("winner_verify") if isinstance(s3b.get("winner_verify"), Mapping) else {}
    s3b_real_pq = wv.get("pq") if wv.get("pq") is not None else s3b.get("pq")
    pq_is_placeholder = (
        pq_val is not None
        and abs(float(pq_val) - 7.0) < 1e-9
        and (
            (s3b_real_pq is not None and abs(float(s3b_real_pq) - 7.0) > 1e-4)
            or (
                ref_spec is not None
                and abs(float(ref_spec) - 82.0) < 1e-9
                and neural_ref is not None
                and abs(float(neural_ref) - 80.0) < 1e-9
            )
        )
    )
    release_zero_int = (
        mode == "release"
        and bool(s5_rel.get("audit_skipped", False))
        and not bool(ysfx.get("ysfx_verified", False))
        and str(ysfx.get("int6_source") or "none") == "none"
    )
    info = {
        "checked": True,
        "mode": mode,
        "pq_mean": pq_val,
        "ref_spec_score": ref_spec,
        "neural_ref_score": neural_ref,
        "pq_is_placeholder": bool(pq_is_placeholder),
        "release_zero_integrity_coverage": bool(release_zero_int),
    }
    findings: list[SelfAuditFinding] = []
    if pq_is_placeholder or release_zero_int:
        reasons = []
        if pq_is_placeholder:
            reasons.append(
                f"placeholder pq_mean=7.0 (ref_spec={ref_spec}, stage3b_pq={s3b_real_pq})"
            )
        if release_zero_int:
            reasons.append(
                "0% integrity coverage in release mode (audit_skipped without Stage-3b verification)"
            )
        findings.append(
            SelfAuditFinding(
                code="stage5_placeholder_fallback",
                severity="FAIL",
                message="Stage-5 silent placeholder fallback: " + "; ".join(reasons),
                details=info,
            )
        )
    return findings, info


def _check_flat_static_volenv2(
    recipe: Mapping[str, Any],
) -> tuple[list[SelfAuditFinding], dict[str, Any]]:
    vol_envs = recipe.get("vol_envelopes") if isinstance(recipe.get("vol_envelopes"), list) else []
    flat_static: list[dict[str, Any]] = []
    inspected: list[dict[str, Any]] = []
    for ve in vol_envs:
        if not isinstance(ve, Mapping):
            continue
        db_min = ve.get("db_min")
        db_max = ve.get("db_max")
        db_mean = ve.get("db_mean")
        if db_min is None or db_max is None:
            pts = ve.get("points") or ()
            dbs = [20.0 * math.log10(max(float(p[1]), 1e-6)) for p in pts if len(p) >= 2]
            if not dbs:
                continue
            # Exclude 0.0 dB boundary ramp endpoints when interior points exist
            interior = dbs[2:-1] if len(dbs) >= 5 else dbs
            db_min, db_max = min(interior), max(interior)
            db_mean = float(np.mean(interior))
        dyn_range = float(db_max) - float(db_min)
        mean_est = float(db_mean) if db_mean is not None else 0.5 * (float(db_min) + float(db_max))
        rec_i = {
            "key": str(ve.get("key") or ve.get("label") or f"T{ve.get('track')}"),
            "track": ve.get("track"),
            "db_min": round(float(db_min), 4),
            "db_max": round(float(db_max), 4),
            "db_mean": round(mean_est, 4),
            "dynamic_range_db": round(dyn_range, 4),
        }
        inspected.append(rec_i)
        if dyn_range < 0.15 and abs(mean_est) > 0.35:
            flat_static.append(rec_i)
    info = {
        "checked": True,
        "n_volenv2": len(inspected),
        "n_flat_static": len(flat_static),
        "flat_static": flat_static,
    }
    if flat_static:
        summary = ", ".join(
            f"{x['key']}({x['db_mean']:+.2f}dB, rng={x['dynamic_range_db']:.3f})"
            for x in flat_static[:6]
        )
        return [
            SelfAuditFinding(
                code="flat_static_volenv2",
                severity="FAIL",
                message=f"{len(flat_static)} flat static VOLENV2 DC offset(s) detected (range<0.15 dB & |mean|>0.35 dB): {summary}",
                details=info,
            )
        ], info
    return [], info


def _warn_grad_telemetry(
    report: Mapping[str, Any],
) -> tuple[list[SelfAuditFinding], dict[str, Any]]:
    diag = report.get("diagnostics") if isinstance(report.get("diagnostics"), Mapping) else {}
    opt = diag.get("optimizer") if isinstance(diag.get("optimizer"), Mapping) else {}
    gt = opt.get("grad_telemetry")
    if not isinstance(gt, Mapping) or not gt:
        return [], {"available": False, "terms": []}
    # Accept either {"terms": {name: {"pct_non_floor": ...}}} or flat {name: pct}
    raw_terms = gt.get("terms") if isinstance(gt.get("terms"), Mapping) else gt
    table: list[dict[str, Any]] = []
    warnings: list[SelfAuditFinding] = []
    user_intent_enabled = {
        "critique_all": int(opt.get("n_critiques") or 0) > 0,
        "diff_ref_stem_match": bool(opt.get("ref_stem_match_active", False)),
        "user_pref_bt": bool(opt.get("user_pref_active", False)),
    }
    for name, val in sorted(raw_terms.items()):
        if str(name).startswith("_") or str(name) in ("step", "physical_floors_all"):
            continue
        pct = (
            float(val.get("pct_non_floor", val.get("pct", 0.0)))
            if isinstance(val, Mapping)
            else float(val)
        )
        table.append({"term": str(name), "pct_non_floor": round(pct, 2)})
        if pct > 55.0:
            warnings.append(
                SelfAuditFinding(
                    code="grad_dominance_warn",
                    severity="WARN",
                    message=f"Loss term '{name}' captures {pct:.1f}% (>55%) of non-floor gradient norm",
                    details={"term": str(name), "pct_non_floor": round(pct, 2)},
                )
            )
        if str(name) in user_intent_enabled and user_intent_enabled[str(name)] and pct < 2.0:
            warnings.append(
                SelfAuditFinding(
                    code="grad_dead_user_intent_warn",
                    severity="WARN",
                    message=f"Enabled user-intent term '{name}' contributes only {pct:.2f}% (<2.0%) of non-floor gradient norm",
                    details={"term": str(name), "pct_non_floor": round(pct, 2)},
                )
            )
    return warnings, {"available": True, "terms": table}


def _detect_dead_fx_entries(recipe: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Detect dead/no-op extended bus/leaf FX via shared SSOT `evaluate_dead_fx`."""
    from mix_alchemist.engine.dsp_plugin_spec import evaluate_dead_fx

    ops = recipe.get("ops") or ()
    dead_fx: list[dict[str, Any]] = []
    for o in ops:
        if not isinstance(o, Mapping) or o.get("op") != "insert_jsfx" or o.get("bypassed"):
            continue
        tr = int(o.get("track", -1))
        if tr <= 0:
            continue
        reason = evaluate_dead_fx(o)
        if reason is not None:
            jp = str(o.get("js_path", "")).strip()
            if jp.startswith("alchemist_gen/"):
                jp = "alchemist/" + jp.split("/", 1)[1]
            dead_fx.append({"track": tr, "js_path": jp, "reason": reason})
    return dead_fx


def _warn_rails_and_dead_fx(
    recipe: Mapping[str, Any],
) -> tuple[list[SelfAuditFinding], dict[str, Any]]:
    from mix_alchemist.engine.dsp_plugin_spec import DSP_PLUGIN_SPECS, get_slider_val

    microeq_jp = "alchemist/spectral_tilt_microeq_v2"
    microeq_bands = DSP_PLUGIN_SPECS[microeq_jp].sliders[:10]
    ops = recipe.get("ops") or ()
    eq_rails: list[dict[str, Any]] = []
    for o in ops:
        if not isinstance(o, Mapping) or o.get("op") != "insert_jsfx" or o.get("bypassed"):
            continue
        jp = str(o.get("js_path", "")).lower()
        sl = [float(x) for x in (o.get("sliders") or ())]
        tr = int(o.get("track", -1))
        if tr == 0 and "microeq_v2" in jp and len(sl) >= len(microeq_bands):
            for spec_s in microeq_bands:
                val = get_slider_val(microeq_jp, sl, spec_s.key)
                if val is None:
                    continue
                if val <= spec_s.min_val + 0.02 or val >= spec_s.max_val - 0.02:
                    eq_rails.append(
                        {
                            "band": spec_s.key,
                            "value_db": round(val, 3),
                            "rail": [spec_s.min_val, spec_s.max_val],
                        }
                    )
    dead_fx = _detect_dead_fx_entries(recipe)
    warnings: list[SelfAuditFinding] = []
    if len(eq_rails) >= 2:
        warnings.append(
            SelfAuditFinding(
                code="master_eq_rail_saturation_warn",
                severity="WARN",
                message=f"{len(eq_rails)} Track-0 microeq_v2 band(s) sitting on hard rails: "
                + ", ".join(f"{x['band']}={x['value_db']:+.2f}" for x in eq_rails[:5]),
                details={"eq_rails": eq_rails},
            )
        )
    if len(dead_fx) >= 2:
        warnings.append(
            SelfAuditFinding(
                code="dead_extended_fx_warn",
                severity="WARN",
                message=f"{len(dead_fx)} extended bus FX effectively dead/zeroed: "
                + ", ".join(f"T{x['track']}:{Path(x['js_path']).name}" for x in dead_fx[:5]),
                details={"dead_fx": dead_fx},
            )
        )
    return warnings, {"eq_rail_hits": eq_rails, "dead_extended_fx": dead_fx}


def _load_track_topology(report: Mapping[str, Any]):
    """Load frozen `TrackTopology` from report diagnostics, falling back to `from_report_and_rpp`."""
    from mix_alchemist.engine.track_topology import TrackTopology

    diag = report.get("diagnostics") if isinstance(report.get("diagnostics"), Mapping) else {}
    if isinstance(diag.get("track_topology"), Mapping):
        return TrackTopology.from_dict(diag["track_topology"])
    return TrackTopology.from_report_and_rpp(report)


def _check_structural_runtime_gates(
    report: Mapping[str, Any],
    recipe: Mapping[str, Any],
    out_dir: Path,
) -> tuple[list[SelfAuditFinding], dict[str, Any]]:
    """Enforce the permanent structural runtime HARD FAIL gates matching INV-1..INV-6."""
    diag = report.get("diagnostics") if isinstance(report.get("diagnostics"), Mapping) else {}
    opt = diag.get("optimizer") if isinstance(diag.get("optimizer"), Mapping) else {}
    ops = [o for o in (recipe.get("ops") or ()) if isinstance(o, Mapping)]
    topo = _load_track_topology(report)
    findings: list[SelfAuditFinding] = []
    info: dict[str, Any] = {}

    hard_panned_cfg = {int(t) for t in (opt.get("hard_panned_tracks") or ()) if t is not None}
    mono_hits: list[dict[str, Any]] = []
    stereo_fx_tokens = (
        "banded_ms_stage",
        "dyn_lowmid_clarity",
        "djent_lowend_lock",
        "velvet_detune_stage",
        "split_band_bass",
        "shell_authority_bus",
        "vca_glue_clip",
        "rear_parallel_bus",
        "console_bus_sat",
        "bark_unmask_eq",
        "sub_pocket_sc",
    )
    for o in ops:
        if o.get("bypassed") or o.get("op") != "insert_jsfx":
            continue
        tr = int(o.get("track", -1))
        if tr <= 0:
            continue
        jp = str(o.get("js_path") or "").lower()
        if not any(tok in jp for tok in stereo_fx_tokens):
            continue
        ent = topo.by_tid.get(tr)
        is_mono_leaf = (tr in hard_panned_cfg and not (ent and ent.is_bus)) or (
            ent is not None and topo.is_mono_or_hard_panned(tr)
        )
        ancs = topo.ancestors(tr)
        if is_mono_leaf and ancs:
            mono_hits.append(
                {
                    "track": tr,
                    "name": ent.name if ent else f"T{tr}",
                    "parent": ancs[0],
                    "js_path": jp,
                }
            )
    info["mono_leaf_stereo_fx"] = {
        "checked": bool(topo.tracks or hard_panned_cfg),
        "hits": mono_hits,
    }
    if mono_hits:
        findings.append(
            SelfAuditFinding(
                code="mono_leaf_stereo_fx_fail",
                severity="FAIL",
                message=f"{len(mono_hits)} stereo/MS/LR4/sidechain FX mounted on mono/hard-panned leaf with stereo parent: "
                + ", ".join(f"T{h['track']}:{Path(h['js_path']).name}" for h in mono_hits[:5]),
                details=info["mono_leaf_stereo_fx"],
            )
        )

    sparse_tids = {int(t) for t in (opt.get("sparse_quiet_tracks") or ()) if t is not None}
    sparse_hits: list[dict[str, Any]] = []
    for o in ops:
        if o.get("bypassed") or o.get("op") != "insert_jsfx":
            continue
        tr = int(o.get("track", -1))
        jp = str(o.get("js_path") or "").lower()
        cname = str(o.get("custom_name") or "").lower()
        ent = topo.by_tid.get(tr)
        if (tr in sparse_tids or (ent is not None and ent.is_sparse_quiet)) and any(
            tok in jp or tok in cname
            for tok in (
                "spectral_deharsh",
                "tonal_fizz_suppressor",
                "cym_deharsh",
                "cym_fizz",
                "vca_glue_clip",
                "shell_authority_bus",
                "banded_ms_stage",
                "console_bus_sat",
            )
        ):
            sparse_hits.append({"track": tr, "js_path": jp, "custom_name": cname})
    info["sparse_track_fx"] = {
        "checked": bool(sparse_tids or topo.audio_scanned),
        "hits": sparse_hits,
    }
    if sparse_hits:
        findings.append(
            SelfAuditFinding(
                code="sparse_track_fx_fail",
                severity="FAIL",
                message=f"{len(sparse_hits)} bus/cymbal FX mounted on sparse/silent track(s): "
                + ", ".join(f"T{h['track']}:{Path(h['js_path']).name}" for h in sparse_hits[:5]),
                details=info["sparse_track_fx"],
            )
        )

    fdn_hits: list[dict[str, Any]] = []
    for o in ops:
        if o.get("bypassed") or o.get("op") != "insert_jsfx":
            continue
        jp = str(o.get("js_path") or "").lower()
        if "fdn_depth" not in jp:
            continue
        tr = int(o.get("track", -1))
        ent = topo.by_tid.get(tr)
        ancs = topo.ancestors(tr)
        if ent is not None and (bool(ancs) or ent.is_bus):
            fdn_hits.append(
                {
                    "track": tr,
                    "name": ent.name,
                    "parent": ancs[0] if ancs else None,
                    "is_bus": ent.is_bus,
                }
            )
    info["fdn_nested_aux"] = {"checked": bool(topo.tracks), "hits": fdn_hits}
    if fdn_hits:
        findings.append(
            SelfAuditFinding(
                code="fdn_nested_aux_fail",
                severity="FAIL",
                message="FDN aux mounted on nested/bus track: "
                + ", ".join(
                    f"T{h['track']}({h['name']}, parent=T{h['parent']})" for h in fdn_hits[:4]
                ),
                details=info["fdn_nested_aux"],
            )
        )

    lfo_hits: list[dict[str, Any]] = []
    for o in ops:
        if o.get("bypassed") or o.get("op") != "insert_jsfx":
            continue
        if "sub_lfo_stabilizer" not in str(o.get("js_path") or "").lower():
            continue
        tr = int(o.get("track", -1))
        ent = topo.by_tid.get(tr)
        role_s = ent.role.lower() if ent is not None else ""
        nm_s = ent.name.lower() if ent is not None else ""
        if (ent is not None and topo.role_family(tr) == "bass") or "bass" in nm_s or "808" in nm_s:
            lfo_hits.append(
                {"track": tr, "name": ent.name if ent is not None else f"T{tr}", "role": role_s}
            )
    info["lfo_on_bass"] = {"checked": bool(topo.tracks), "hits": lfo_hits}
    if lfo_hits:
        findings.append(
            SelfAuditFinding(
                code="lfo_on_bass_fail",
                severity="FAIL",
                message=f"{len(lfo_hits)} sub_lfo_stabilizer instance(s) mounted on bass track(s): "
                + ", ".join(f"T{h['track']}({h['name']})" for h in lfo_hits[:5]),
                details=info["lfo_on_bass"],
            )
        )

    eq_by_tr: dict[int, list[tuple[float, float]]] = {}
    for o in ops:
        if o.get("bypassed") or o.get("op") != "insert_reaeq":
            continue
        tr = int(o.get("track", -1))
        if tr <= 0:
            continue
        for b in o.get("bands") or ():
            if not isinstance(b, Mapping) or not b.get("enabled", True):
                continue
            bt = str(b.get("type") or "").lower()
            if bt in ("hpf", "lpf"):
                continue
            g = float(b.get("gain_db", 0.0))
            fc = float(b.get("freq_hz", 0.0))
            if fc > 0.0 and abs(g) >= 0.1:
                eq_by_tr.setdefault(tr, []).append((fc, g))
    eq_stack_hits: list[dict[str, Any]] = []
    for tr, bands in sorted(eq_by_tr.items()):
        for anc in topo.ancestors(tr):
            for fc_c, g_c in bands:
                for fc_a, g_a in eq_by_tr.get(anc, ()):
                    if g_c * g_a <= 0.0:
                        continue
                    oct_dist = abs(math.log2(max(fc_c, 1.0) / max(fc_a, 1.0)))
                    if oct_dist <= 0.65 and abs(g_c + g_a) > 3.5:
                        eq_stack_hits.append(
                            {
                                "ancestor": anc,
                                "child": tr,
                                "fc_anc": round(fc_a, 1),
                                "fc_child": round(fc_c, 1),
                                "sum_db": round(g_a + g_c, 2),
                            }
                        )
    info["serial_eq_stack"] = {"checked": bool(topo.tracks and eq_by_tr), "hits": eq_stack_hits}
    if eq_stack_hits:
        findings.append(
            SelfAuditFinding(
                code="serial_eq_stack_fail",
                severity="FAIL",
                message=f"{len(eq_stack_hits)} ancestor->descendant same-sign serial EQ stack(s) exceed 3.5 dB: "
                + ", ".join(
                    f"T{h['ancestor']}->T{h['child']}({h['sum_db']:+.2f}dB@{h['fc_child']:.0f}Hz)"
                    for h in eq_stack_hits[:4]
                ),
                details=info["serial_eq_stack"],
            )
        )

    dead_fx = _detect_dead_fx_entries(recipe)
    info["dead_fx_emitted"] = {"checked": True, "n_dead": len(dead_fx), "hits": dead_fx}
    if dead_fx:
        findings.append(
            SelfAuditFinding(
                code="dead_fx_emitted_fail",
                severity="FAIL",
                message=f"{len(dead_fx)} dead/no-op extended FX emitted into recipe: "
                + ", ".join(f"T{x['track']}:{Path(x['js_path']).name}" for x in dead_fx[:5]),
                details=info["dead_fx_emitted"],
            )
        )

    sib_hits: list[dict[str, Any]] = []
    for ve in recipe.get("vol_envelopes") or ():
        if not isinstance(ve, Mapping) or ve.get("track") is None:
            continue
        tr = int(ve["track"])
        ent = topo.by_tid.get(tr)
        if ent is None or ent.is_bus:
            continue
        ancs = topo.ancestors(tr)
        if not ancs:
            continue
        par = int(ancs[0])
        same_role_sibs = topo.same_role_active_siblings(tr)
        if len(same_role_sibs) >= 2:
            sib_hits.append(
                {
                    "track": tr,
                    "name": ent.name,
                    "role": ent.role,
                    "parent": par,
                    "n_siblings": len(same_role_sibs),
                    "sibling_tids": list(same_role_sibs),
                }
            )
    info["sibling_volenv"] = {"checked": bool(topo.tracks), "hits": sib_hits}
    if sib_hits:
        findings.append(
            SelfAuditFinding(
                code="sibling_volenv_fail",
                severity="FAIL",
                message=f"{len(sib_hits)} VOLENV2 ride(s) targeting a single leaf with active siblings: "
                + ", ".join(
                    f"T{h['track']}({h['name']}, sibs={h['n_siblings']})" for h in sib_hits[:4]
                ),
                details=info["sibling_volenv"],
            )
        )

    collapse_hits: list[dict[str, Any]] = []
    ga = _load_json_if_exists(out_dir / "guardrail_audit.json")
    s3b_info = diag.get("stage3b_polish") if isinstance(diag.get("stage3b_polish"), Mapping) else {}
    for sec in ga.get("sections") or ():
        if not isinstance(sec, Mapping):
            continue
        stp = str(sec.get("stratum") or sec.get("section_type") or "").lower()
        dms = sec.get("d_ms_ratio", sec.get("delta_ms_ratio_db"))
        if stp in ("quiet", "mid", "") and dms is not None and float(dms) < -2.5:
            collapse_hits.append(
                {
                    "section": sec.get("id", "?"),
                    "stratum": stp,
                    "d_ms_ratio_db": round(float(dms), 2),
                }
            )
    if s3b_info.get("dms_drop") is not None and float(s3b_info["dms_drop"]) > 2.5:
        collapse_hits.append(
            {
                "section": "stage3b_worst",
                "stratum": "quiet_or_mid",
                "d_ms_ratio_db": round(-float(s3b_info["dms_drop"]), 2),
            }
        )
    info["quiet_stereo_collapse"] = {
        "checked": bool(ga or s3b_info.get("dms_drop") is not None),
        "hits": collapse_hits,
    }
    if collapse_hits:
        findings.append(
            SelfAuditFinding(
                code="quiet_stereo_collapse_fail",
                severity="FAIL",
                message=f"{len(collapse_hits)} quiet/mid section(s) collapsed S-M by >2.5 dB vs baseline: "
                + ", ".join(
                    f"{h['section']}({h['d_ms_ratio_db']:+.2f}dB)" for h in collapse_hits[:4]
                ),
                details=info["quiet_stereo_collapse"],
            )
        )

    return findings, info


def _warn_ref_stem_corridor(
    report: Mapping[str, Any], ref_corridor_data: Mapping[str, Any] | None = None
) -> tuple[list[SelfAuditFinding], dict[str, Any]]:
    diag = report.get("diagnostics") if isinstance(report.get("diagnostics"), Mapping) else {}
    opt = diag.get("optimizer") if isinstance(diag.get("optimizer"), Mapping) else {}
    data = ref_corridor_data or opt.get("ref_stem_corridor") or diag.get("ref_stem_corridor")
    if not isinstance(data, Mapping) or not data:
        return [], {"available": False, "ratios": {}, "families": {}}
    warnings: list[SelfAuditFinding] = []
    ratios_out: dict[str, float] = {}
    for rk in ("B-G", "D-G", "G-O", "B-D"):
        v = (data.get("ratios") or data).get(rk)
        if v is None:
            continue
        delta = (
            float(v.get("delta_db", v.get("delta_med_db", 0.0)))
            if isinstance(v, Mapping)
            else float(v)
        )
        ratios_out[rk] = round(delta, 2)
        if abs(delta) > 3.5:
            warnings.append(
                SelfAuditFinding(
                    code="ref_corridor_ratio_warn",
                    severity="WARN",
                    message=f"Cross-family ratio {rk} deviates {delta:+.2f} dB (>3.5 dB) from reference corridor",
                    details={"ratio": rk, "delta_db": round(delta, 2)},
                )
            )
    fams_out: dict[str, dict[str, float]] = {}
    raw_fams = data.get("families") if isinstance(data.get("families"), Mapping) else {}
    for fam, bands in raw_fams.items():
        if not isinstance(bands, Mapping) or not bands:
            continue
        fams_out[str(fam)] = {}
        for bname, bval in bands.items():
            if bval is None:
                continue
            delta = (
                float(bval.get("delta_db", bval.get("delta_med_db", 0.0)))
                if isinstance(bval, Mapping)
                else float(bval)
            )
            fams_out[str(fam)][str(bname)] = round(delta, 2)
            if abs(delta) > 3.5:
                warnings.append(
                    SelfAuditFinding(
                        code="ref_corridor_band_warn",
                        severity="WARN",
                        message=f"Family '{fam}' band {bname} deviates {delta:+.2f} dB (>3.5 dB) from reference corridor",
                        details={
                            "family": str(fam),
                            "band": str(bname),
                            "delta_db": round(delta, 2),
                        },
                    )
                )
    return warnings, {"available": True, "ratios": ratios_out, "families": fams_out}


def _check_full_song_anomalies(
    out_dir: Path,
) -> tuple[list[SelfAuditFinding], list[SelfAuditFinding], dict[str, Any]]:
    """Gate on `full_song_anomalies.json` (or `renders/full_song_anomalies.json`) when present."""
    anom_path = next(
        (
            p
            for p in (
                out_dir / "full_song_anomalies.json",
                out_dir / "renders" / "full_song_anomalies.json",
            )
            if p.is_file()
        ),
        None,
    )
    if anom_path is None:
        return [], [], {"checked": False, "reason": "no_full_song_anomalies_json"}
    data = _load_json_if_exists(anom_path)
    counts = data.get("counts") if isinstance(data.get("counts"), Mapping) else {}
    crit = data.get("critical_counts") if isinstance(data.get("critical_counts"), Mapping) else {}
    stats = data.get("summary_stats") if isinstance(data.get("summary_stats"), Mapping) else {}
    sc_total_s = float(stats.get("side_collapsed_total_s", 0.0) or 0.0)
    total_events = sum(int(v) for v in counts.values() if v is not None)
    critical_events = sum(int(v) for v in crit.values() if v is not None)

    fails: list[SelfAuditFinding] = []
    warns: list[SelfAuditFinding] = []
    info = {
        "checked": True,
        "path": str(anom_path),
        "status": str(data.get("status") or "UNKNOWN"),
        "total_events": total_events,
        "critical_events": critical_events,
        "side_collapsed_total_s": sc_total_s,
        "counts": dict(counts),
        "critical_counts": dict(crit),
    }

    if int(crit.get("narrowband_phase_dip", 0) or 0) > 0:
        fails.append(
            SelfAuditFinding(
                code="full_song_phase_dip_fail",
                severity="FAIL",
                message=f"{int(crit['narrowband_phase_dip'])} critical narrowband phase dip(s) (worst={stats.get('worst_phase_dip_db', 0.0)} dB)",
                details={
                    "count": int(crit["narrowband_phase_dip"]),
                    "worst_phase_dip_db": stats.get("worst_phase_dip_db"),
                },
            )
        )
    if int(crit.get("stereo_side_collapse", 0) or 0) > 0 or sc_total_s > 15.0:
        fails.append(
            SelfAuditFinding(
                code="full_song_side_collapse_fail",
                severity="FAIL",
                message=f"Critical stereo side collapse: {int(crit.get('stereo_side_collapse', 0) or 0)} critical span(s), total={sc_total_s:.1f}s (worst={stats.get('worst_dsm_1s_db', 0.0)} dB)",
                details={
                    "count": int(crit.get("stereo_side_collapse", 0) or 0),
                    "side_collapsed_total_s": sc_total_s,
                    "worst_dsm_1s_db": stats.get("worst_dsm_1s_db"),
                },
            )
        )
    if int(crit.get("sub_ceiling_clipping_burst", 0) or 0) > 0:
        fails.append(
            SelfAuditFinding(
                code="full_song_clip_burst_fail",
                severity="FAIL",
                message=f"{int(crit['sub_ceiling_clipping_burst'])} critical sub-ceiling clipping burst(s) (worst_nr92={stats.get('worst_asym_nr92', 0)})",
                details={
                    "count": int(crit["sub_ceiling_clipping_burst"]),
                    "worst_asym_nr92": stats.get("worst_asym_nr92"),
                },
            )
        )
    if int(crit.get("lr_whip_and_phase_flip", 0) or 0) > 0:
        fails.append(
            SelfAuditFinding(
                code="full_song_lr_flip_fail",
                severity="FAIL",
                message=f"{int(crit['lr_whip_and_phase_flip'])} critical L/R whip/phase flip event(s)",
                details={"count": int(crit["lr_whip_and_phase_flip"])},
            )
        )
    if not fails and total_events > 0:
        warns.append(
            SelfAuditFinding(
                code="full_song_anomaly_warn",
                severity="WARN",
                message=f"{total_events} non-critical full-song anomaly event(s): {dict(counts)}",
                details={"counts": dict(counts), "side_collapsed_total_s": sc_total_s},
            )
        )
    return fails, warns, info


def run_self_audit(
    run_dir: str | Path,
    *,
    write_json: bool = True,
    ref_corridor_data: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run generalized, genre-agnostic post-run self-audit on an Alchemist 2.0 run directory."""
    out_dir = Path(run_dir).expanduser().resolve()
    report = _load_json_if_exists(out_dir / "alchemist_2_report.json")
    recipe = _load_json_if_exists(out_dir / "recipe.json")
    harness = _load_json_if_exists(out_dir / "harness_report.json")
    diag = report.get("diagnostics") if isinstance(report.get("diagnostics"), Mapping) else {}
    s3b_enabled = bool((diag.get("stage3b_polish") or {}).get("enabled", False))

    hard_fails: list[SelfAuditFinding] = []
    warnings: list[SelfAuditFinding] = []

    f_lim, lim_info = _check_limiter_drive_rail(recipe, stage3b_enabled=s3b_enabled)
    f_leaf, leaf_info = _check_collapsed_leaf_stems(report, harness)
    f_s3b, s3b_info = _check_stage3b_integrity(report, recipe)
    f_s5, s5_info = _check_stage5_placeholder(report, harness)
    f_vol, vol_info = _check_flat_static_volenv2(recipe)
    f_struct, struct_info = _check_structural_runtime_gates(report, recipe, out_dir)
    f_anom, w_anom, anom_info = _check_full_song_anomalies(out_dir)
    hard_fails.extend(f_lim + f_leaf + f_s3b + f_s5 + f_vol + f_struct + f_anom)

    w_grad, grad_info = _warn_grad_telemetry(report)
    w_rail, rail_info = _warn_rails_and_dead_fx(recipe)
    w_ref, ref_info = _warn_ref_stem_corridor(report, ref_corridor_data=ref_corridor_data)
    warnings.extend(w_grad + w_rail + w_ref + w_anom)

    status = "FAIL" if hard_fails else ("WARN" if warnings else "PASS")
    result: dict[str, Any] = {
        "schema_version": "self_audit_gate_v1",
        "run_dir": str(out_dir),
        "song_name": str(report.get("song_name") or recipe.get("song") or out_dir.name),
        "mode": str(report.get("mode") or recipe.get("mode") or "unknown"),
        "status": status,
        "n_fails": len(hard_fails),
        "n_warnings": len(warnings),
        "hard_fail_codes": [f.code for f in hard_fails],
        "warn_codes": sorted({w.code for w in warnings}),
        "hard_fails": [asdict(f) for f in hard_fails],
        "warnings": [asdict(w) for w in warnings],
        "checks": {
            "limiter_drive_rail": lim_info,
            "collapsed_leaf_stems": leaf_info,
            "stage3b_integrity": s3b_info,
            "stage5_placeholder": s5_info,
            "flat_static_volenv2": vol_info,
            "structural_runtime_gates": struct_info,
            "full_song_anomalies": anom_info,
        },
        "telemetry": {
            "grad_telemetry_summary": grad_info,
            "rail_and_dead_fx_summary": rail_info,
            "ref_stem_corridor_summary": ref_info,
        },
    }
    if write_json and out_dir.exists():
        (out_dir / "self_audit_gate.json").write_text(
            json.dumps(result, indent=2, default=str), encoding="utf-8"
        )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Generalized Alchemist 2.0 post-run self-audit gate.")
    p.add_argument("run_dir", type=Path, help="Alchemist 2.0 run output directory.")
    p.add_argument("--no-write", action="store_true", help="Do not write self_audit_gate.json.")
    ns = p.parse_args(argv)
    res = run_self_audit(ns.run_dir, write_json=not ns.no_write)
    print(
        f"Self-Audit [{res['status']}] {res['song_name']} ({res['mode']}): fails={res['n_fails']} warns={res['n_warnings']}"
    )
    for f in res["hard_fails"][:8]:
        print(f"  [FAIL] {f['code']}: {f['message']}")
    for w in res["warnings"][:5]:
        print(f"  [WARN] {w['code']}: {w['message']}")
    return 1 if res["status"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
