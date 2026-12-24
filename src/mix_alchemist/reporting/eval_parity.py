#!/usr/bin/env python3
"""Fast renderer-vs-WAV parity probe & multi-run optimizer comparison utilities."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from reaper_kit.render import renderer as hfm
from scipy import signal

from mix_alchemist.engine.dsp_utils import (
    _compute_bs1770,
    compute_fast_true_peak_dbtp,
    ensure_stereo_f32,
)
from mix_alchemist.engine.gates import compute_kick_pump_db
from mix_alchemist.engine.ledger import FAMILY_NAMES, _op_semantic_key

_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_SECTION_FRACTIONS: tuple[float, ...] = (0.10, 0.30, 0.50, 0.72, 0.90)
_REMOTE_STEM_PREFIXES: tuple[tuple[str, str], ...] = (
    ("frozen_stems/", str(_ROOT / "frozen_stems") + "/"),
)
_FLOOR_KEYS: tuple[str, ...] = (
    "lufs",
    "true_peak_dbtp",
    "tp_headroom_db",
    "sub_mono_corr",
    "kp3_db",
    "kp3_headroom_db",
    "ms_ratio_db",
    "plr_db",
    "clips",
)


def _remap_missing_stems(graph: hfm.Graph) -> hfm.Graph:
    """Clone `graph` with remote frozen-stem paths remapped locally if missing."""
    if not any(tr.get("stem") and not Path(tr["stem"]).exists() for tr in graph.tracks.values()):
        return graph
    g = graph.clone()
    for tr in g.tracks.values():
        stem = tr.get("stem")
        if not stem or Path(stem).exists():
            continue
        for old_p, new_p in _REMOTE_STEM_PREFIXES:
            if stem.startswith(old_p):
                cand = stem.replace(old_p, new_p, 1)
                if Path(cand).exists():
                    tr["stem"] = cand
                    break
    return g


def _normalize_sections(
    sections: Sequence[Any] | None, wav_dur_s: float
) -> list[tuple[str, float, float]]:
    if sections is None:
        dur = min(10.0, max(2.0, wav_dur_s / 6.0))
        max_start = max(0.0, wav_dur_s - dur - 0.5)
        if max_start <= 0.0:
            return [("00:00", 0.0, min(dur, wav_dur_s))]
        n_sec = min(len(DEFAULT_SECTION_FRACTIONS), max(1, int(wav_dur_s // max(dur, 1.0))))
        if n_sec == 1:
            return [("00:00", 0.0, min(dur, wav_dur_s))]
        if n_sec == len(DEFAULT_SECTION_FRACTIONS):
            starts = [f * max_start for f in DEFAULT_SECTION_FRACTIONS]
        else:
            starts = [float(s) for s in np.linspace(0.0, max_start, n_sec)]
        return [
            (f"{int(s // 60):02d}:{int(s % 60):02d}", round(float(s), 2), round(dur, 2))
            for s in starts
        ]
    out: list[tuple[str, float, float]] = []
    for item in sections:
        if isinstance(item, Mapping):
            out.append(
                (
                    str(item.get("tag", item.get("name", f"s{len(out)}"))),
                    float(item["start_s"]),
                    float(item.get("dur_s", 10.0)),
                )
            )
        else:
            out.append((str(item[0]), float(item[1]), float(item[2])))
    return out


def _read_wav_window(
    sf_obj: sf.SoundFile, start_s: float, dur_s: float, target_sr: int
) -> np.ndarray:
    file_sr = int(sf_obj.samplerate)
    i0, n_req = max(0, int(round(start_s * file_sr))), max(1, int(round(dur_s * file_sr)))
    sf_obj.seek(min(i0, sf_obj.frames))
    x = ensure_stereo_f32(sf_obj.read(n_req, dtype="float32", always_2d=True))
    if len(x) < n_req:
        x = np.pad(x, ((0, n_req - len(x)), (0, 0)))
    if file_sr != target_sr:
        gcd_v = math.gcd(file_sr, target_sr)
        x = signal.resample_poly(x, target_sr // gcd_v, file_sr // gcd_v, axis=0).astype(np.float32)
    return x


def run_parity_probe(
    graph: hfm.Graph | str | Path,
    ref_wav_path: str | Path,
    sections: Sequence[Any] | None = None,
    sr: int = 44100,
    preroll_s: float = 3.0,
) -> dict[str, Any]:
    """Fast 5-15s HFM-vs-WAV parity verifier (pass: corr>0.99, lag==0, max_band_db<1.0)."""
    t0 = time.perf_counter()
    g_raw = hfm.Graph.from_rpp(graph) if isinstance(graph, (str, Path)) else graph
    g = _remap_missing_stems(g_raw)
    ref_path = Path(ref_wav_path)
    if not ref_path.is_file():
        raise FileNotFoundError(f"Reference WAV not found: {ref_path}")

    with sf.SoundFile(ref_path) as f_ref:
        sec_list = _normalize_sections(sections, float(f_ref.frames) / float(f_ref.samplerate))
        eff_sr = int(sr) if sr else int(g.sr)
        jobs = [
            {"graph": g, "t0_s": s0, "dur_s": dur, "return_premaster": False}
            for _, s0, dur in sec_list
        ]
        ren = hfm.Renderer(preroll_s=float(preroll_s), cache_mb=512.0, disk_cache_dir=None)
        try:
            rendered = ren.render_batch(jobs, workers=min(len(jobs), 8))
        finally:
            ren.close()

        per_sec: dict[str, dict[str, Any]] = {}
        active_rows: list[dict[str, Any]] = []
        for idx, (tag, s0, dur) in enumerate(sec_list):
            sim = ensure_stereo_f32(rendered[idx]["mix"])
            if int(g.sr) != eff_sr:
                gcd_v = math.gcd(int(g.sr), eff_sr)
                sim = signal.resample_poly(sim, eff_sr // gcd_v, int(g.sr) // gcd_v, axis=0).astype(
                    np.float32
                )
            ref = _read_wav_window(f_ref, s0, dur, eff_sr)
            n = min(len(sim), len(ref))
            sim, ref = sim[:n], ref[:n]

            from reaper_kit.render.master_session import parity_vs_reference

            p = parity_vs_reference(sim, ref, eff_sr)
            lufs_d = float(_compute_bs1770(sim, eff_sr)["integrated_lufs"]) - float(
                _compute_bs1770(ref, eff_sr)["integrated_lufs"]
            )
            tp_d = float(compute_fast_true_peak_dbtp(sim)) - float(compute_fast_true_peak_dbtp(ref))
            kp3_sim, kp3_ref = (
                float(compute_kick_pump_db(sim, sr=eff_sr)),
                float(compute_kick_pump_db(ref, sr=eff_sr)),
            )
            silent = (
                10.0 * math.log10(float(np.mean(ref.astype(np.float64) ** 2)) + 1e-20)
            ) < -80.0
            sec_pass = (
                True
                if silent
                else bool(
                    p["corr"] > 0.99 and p["lag_samples"] == 0 and p["max_abs_band_delta_db"] < 1.0
                )
            )
            row = {
                "start_s": s0,
                "dur_s": dur,
                "silent": silent,
                "passed": sec_pass,
                "corr": float(p["corr"]),
                "lag_samples": int(p["lag_samples"]),
                "rms_delta_db": float(p["rms_delta_db"]),
                "lufs_delta_db": round(lufs_d, 3),
                "tp_delta_db": round(tp_d, 3),
                "ms_delta_db": float(p["ms_delta_db"]),
                "peak_delta_db": float(p["peak_delta_db"]),
                "band_delta_db": dict(p["band_delta_db"]),
                "max_abs_band_delta_db": float(p["max_abs_band_delta_db"]),
                "kp3_sim_db": round(kp3_sim, 3),
                "kp3_ref_db": round(kp3_ref, 3),
                "kp3_delta_db": round(kp3_sim - kp3_ref, 3),
            }
            per_sec[tag] = row
            if not silent:
                active_rows.append(row)

    rows = active_rows or list(per_sec.values())
    return {
        "passed": bool(rows) and all(r["passed"] for r in rows),
        "ref_wav": str(ref_path),
        "sr": eff_sr,
        "preroll_s": float(preroll_s),
        "wall_s": round(time.perf_counter() - t0, 2),
        "n_sections": len(per_sec),
        "min_corr": round(min(r["corr"] for r in rows), 4) if rows else 0.0,
        "mean_corr": round(float(np.mean([r["corr"] for r in rows])), 4) if rows else 0.0,
        "max_abs_lag": max(abs(r["lag_samples"]) for r in rows) if rows else 0,
        "max_band_db": round(max(r["max_abs_band_delta_db"] for r in rows), 2) if rows else 0.0,
        "mean_rms_delta_db": round(float(np.mean([r["rms_delta_db"] for r in rows])), 3)
        if rows
        else 0.0,
        "mean_lufs_delta_db": round(float(np.mean([r["lufs_delta_db"] for r in rows])), 3)
        if rows
        else 0.0,
        "mean_tp_delta_db": round(float(np.mean([r["tp_delta_db"] for r in rows])), 3)
        if rows
        else 0.0,
        "mean_ms_delta_db": round(float(np.mean([r["ms_delta_db"] for r in rows])), 3)
        if rows
        else 0.0,
        "mean_kp3_delta_db": round(float(np.mean([r["kp3_delta_db"] for r in rows])), 3)
        if rows
        else 0.0,
        "max_abs_kp3_delta_db": round(max(abs(r["kp3_delta_db"]) for r in rows), 3)
        if rows
        else 0.0,
        "sections": per_sec,
    }


def _load_run_summary(run_dir: str | Path) -> dict[str, Any]:
    rdir = Path(run_dir).expanduser().resolve()
    rep_path, db_path, rec_path = (
        rdir / "harness_report.json",
        rdir / "ledger.db",
        rdir / "recipe.json",
    )
    if not rep_path.is_file() and not db_path.is_file():
        raise FileNotFoundError(f"Neither harness_report.json nor ledger.db found in {rdir}")

    rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else {}
    run_meta, hl = dict(rep.get("run") or {}), dict(rep.get("headline") or {})
    fams, floors, diag = (
        dict(rep.get("families") or {}),
        dict(rep.get("hard_floor_margins") or {}),
        dict(rep.get("diagnostics") or {}),
    )
    ops: list[dict[str, Any]] = (
        list((json.loads(rec_path.read_text(encoding="utf-8")) or {}).get("ops") or [])
        if rec_path.is_file()
        else []
    )

    ledger_stats: dict[str, Any] = {
        "nodes": 0,
        "feasible": 0,
        "best_feasible_score": None,
        "mean_wall_ms": None,
    }
    if db_path.is_file():
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            rid = run_meta.get("run_id")
            if not rid:
                row_r = conn.execute(
                    "SELECT run_id, song_name, mode FROM runs ORDER BY created_at DESC LIMIT 1"
                ).fetchone()
                if row_r:
                    rid = row_r["run_id"]
                    run_meta.setdefault("run_id", rid)
                    run_meta.setdefault("song_name", row_r["song_name"])
                    run_meta.setdefault("mode", row_r["mode"])
            where, params = ("WHERE run_id = ?", (rid,)) if rid else ("", ())
            agg = conn.execute(
                f"SELECT COUNT(*) AS n, SUM(feasible) AS nf, AVG(wall_ms) AS avg_ms, "
                f"MAX(CASE WHEN feasible=1 THEN score END) AS best_f FROM nodes {where}",
                params,
            ).fetchone()
            if agg:
                ledger_stats = {
                    "nodes": int(agg["n"] or 0),
                    "feasible": int(agg["nf"] or 0),
                    "best_feasible_score": round(float(agg["best_f"]), 3)
                    if agg["best_f"] is not None
                    else None,
                    "mean_wall_ms": round(float(agg["avg_ms"]), 1)
                    if agg["avg_ms"] is not None
                    else None,
                }
            if not ops and hl.get("champion_node_id"):
                row_c = conn.execute(
                    "SELECT r.recipe_json FROM nodes n JOIN recipes_blob r ON r.recipe_sha256=n.recipe_sha256 WHERE n.node_id=?",
                    (hl["champion_node_id"],),
                ).fetchone()
                if row_c:
                    ops = list((json.loads(row_c["recipe_json"]) or {}).get("ops") or [])
        finally:
            conn.close()

    n_ops = len(ops) if ops else int((diag.get("lint_recipe") or {}).get("n_ops") or 0)
    return {
        "dir": str(rdir),
        "label": rdir.name,
        "run_id": str(run_meta.get("run_id", "")),
        "song_name": str(run_meta.get("song_name", "")),
        "mode": str(run_meta.get("mode", "")),
        "wall_s": float(run_meta.get("total_wall_s", 0.0)),
        "total_nodes": int(run_meta.get("total_nodes", ledger_stats["nodes"])),
        "feasible_nodes": int(run_meta.get("feasible_nodes", ledger_stats["feasible"])),
        "feasible": bool(hl.get("feasible", False)),
        "score": float(hl.get("score", 0.0)),
        "baseline_score": float(hl.get("baseline_score", 0.0)),
        "score_lift": float(hl.get("score_lift", 0.0)),
        "violation": float(hl.get("violation", 0.0)),
        "holdout_gen_gap": float(hl["holdout_gen_gap"])
        if hl.get("holdout_gen_gap") is not None
        else None,
        "holdout_passed": bool(hl.get("holdout_passed", False)),
        "hard_failures": list(hl.get("hard_failures") or []),
        "families": {k: float(fams[k]) for k in FAMILY_NAMES if fams.get(k) is not None},
        "floors": {k: floors.get(k) for k in _FLOOR_KEYS},
        "n_ops": n_ops,
        "op_kinds": dict(
            Counter(str(o.get("op", "unknown")) for o in ops if isinstance(o, Mapping))
        ),
        "op_keys": sorted({_op_semantic_key(o) for o in ops}),
        "ledger": ledger_stats,
    }


def _num_delta(a: float | None, b: float | None, ndigits: int = 3) -> float | None:
    return None if (a is None or b is None) else round(float(b) - float(a), ndigits)


def compare_runs(run_a_dir: str | Path, run_b_dir: str | Path) -> dict[str, Any]:
    """Compare two hillclimb run directories (`harness_report.json` + `ledger.db` + `recipe.json`)."""
    a, b = _load_run_summary(run_a_dir), _load_run_summary(run_b_dir)
    keys_a, keys_b = set(a["op_keys"]), set(b["op_keys"])
    return {
        "run_a": a,
        "run_b": b,
        "deltas": {
            "wall_s": _num_delta(a["wall_s"], b["wall_s"], 2),
            "wall_pct": round((b["wall_s"] - a["wall_s"]) / max(a["wall_s"], 1e-6) * 100.0, 1)
            if a["wall_s"] > 0
            else None,
            "total_nodes": b["total_nodes"] - a["total_nodes"],
            "feasible_nodes": b["feasible_nodes"] - a["feasible_nodes"],
            "feasible_transition": f"{'PASS' if a['feasible'] else 'FAIL'}->{'PASS' if b['feasible'] else 'FAIL'}",
            "score": _num_delta(a["score"], b["score"], 3),
            "score_lift": _num_delta(a["score_lift"], b["score_lift"], 3),
            "violation": _num_delta(a["violation"], b["violation"], 3),
            "holdout_gen_gap": _num_delta(a["holdout_gen_gap"], b["holdout_gen_gap"], 3),
            "n_hard_failures": len(b["hard_failures"]) - len(a["hard_failures"]),
            "families": {
                k: _num_delta(a["families"].get(k), b["families"].get(k), 2) for k in FAMILY_NAMES
            },
            "floors": {
                k: _num_delta(a["floors"].get(k), b["floors"].get(k), 3) for k in _FLOOR_KEYS
            },
            "n_ops": b["n_ops"] - a["n_ops"],
        },
        "ops_diff": {
            "shared_count": len(keys_a & keys_b),
            "only_a_count": len(keys_a - keys_b),
            "only_b_count": len(keys_b - keys_a),
            "only_a": sorted(keys_a - keys_b),
            "only_b": sorted(keys_b - keys_a),
        },
    }


def _fmt(v: float | None, spec: str = ".2f") -> str:
    return "n/a" if v is None else format(v, spec)


def _short_label(label: str, max_len: int = 26) -> str:
    return label if len(label) <= max_len else ".." + label[-(max_len - 2) :]


def format_comparison_table(cmp: Mapping[str, Any]) -> str:
    """Format `compare_runs()` output into a compact <= 15-line comparison table."""
    a, b, d, od = cmp["run_a"], cmp["run_b"], cmp["deltas"], cmp["ops_diff"]
    lines = [
        f"A={_short_label(a['label'])}({a['mode'] or '?'}) vs B={_short_label(b['label'])}({b['mode'] or '?'})",
        f"{'Metric':<16} {'Run A':>10} {'Run B':>10} {'Delta (B-A)':>16}",
        "-" * 56,
        f"{'Wall (s)':<16} {a['wall_s']:>10.2f} {b['wall_s']:>10.2f} {_fmt(d['wall_s'], '+.2f'):>7} ({_fmt(d['wall_pct'], '+.1f')}%)",
        f"{'Feas / Nodes':<16} {str(a['feasible_nodes']) + '/' + str(a['total_nodes']):>10} {str(b['feasible_nodes']) + '/' + str(b['total_nodes']):>10} {d['feasible_transition']:>16}",
        f"{'Score / Viol':<16} {a['score']:>10.2f} {b['score']:>10.2f} {_fmt(d['score'], '+.2f'):>6} (v{_fmt(d['violation'], '+.1f')})",
        f"{'Holdout Gap':<16} {_fmt(a['holdout_gen_gap']):>10} {_fmt(b['holdout_gen_gap']):>10} {_fmt(d['holdout_gen_gap'], '+.2f'):>16}",
        f"Fam sp/st/fx     {_fmt(a['families'].get('f_spec'), '.1f')}/{_fmt(a['families'].get('f_stem'), '.1f')}/{_fmt(a['families'].get('f_fx'), '.1f')} -> "
        f"{_fmt(b['families'].get('f_spec'), '.1f')}/{_fmt(b['families'].get('f_stem'), '.1f')}/{_fmt(b['families'].get('f_fx'), '.1f')} "
        f"({_fmt(d['families'].get('f_spec'), '+.1f')}/{_fmt(d['families'].get('f_stem'), '+.1f')}/{_fmt(d['families'].get('f_fx'), '+.1f')})",
        f"Fam cd/tr        {_fmt(a['families'].get('f_codec'), '.1f')}/{_fmt(a['families'].get('f_trans'), '.1f')} -> "
        f"{_fmt(b['families'].get('f_codec'), '.1f')}/{_fmt(b['families'].get('f_trans'), '.1f')} "
        f"({_fmt(d['families'].get('f_codec'), '+.1f')}/{_fmt(d['families'].get('f_trans'), '+.1f')})",
        f"LUFS / TP        {_fmt(a['floors'].get('lufs'), '.1f')}/{_fmt(a['floors'].get('true_peak_dbtp'), '.2f')} -> "
        f"{_fmt(b['floors'].get('lufs'), '.1f')}/{_fmt(b['floors'].get('true_peak_dbtp'), '.2f')} "
        f"({_fmt(d['floors'].get('lufs'), '+.1f')}/{_fmt(d['floors'].get('true_peak_dbtp'), '+.2f')})",
        f"KP3 / SubMono    {_fmt(a['floors'].get('kp3_db'), '.2f')}/{_fmt(a['floors'].get('sub_mono_corr'), '.2f')} -> "
        f"{_fmt(b['floors'].get('kp3_db'), '.2f')}/{_fmt(b['floors'].get('sub_mono_corr'), '.2f')} "
        f"({_fmt(d['floors'].get('kp3_db'), '+.2f')}/{_fmt(d['floors'].get('sub_mono_corr'), '+.2f')})",
        f"{'Ops (sh/+B/-A)':<16} {a['n_ops']:>10d} {b['n_ops']:>10d} {d['n_ops']:>+4d} ({od['shared_count']}/+{od['only_b_count']}/-{od['only_a_count']})",
        f"{'Hard Failures':<16} {len(a['hard_failures']):>10d} {len(b['hard_failures']):>10d} {d['n_hard_failures']:>+16d}",
    ]
    return "\n".join(lines[:15])


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="HFM parity probe & hillclimb run comparison")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_pr = sub.add_parser("probe", help="Run HFM-vs-WAV parity probe")
    p_pr.add_argument("rpp")
    p_pr.add_argument("ref_wav")
    p_pr.add_argument("--preroll", type=float, default=3.0)
    p_pr.add_argument("--json-out", default="")
    p_cmp = sub.add_parser("compare", help="Compare two hillclimb run directories")
    p_cmp.add_argument("run_a")
    p_cmp.add_argument("run_b")
    p_cmp.add_argument("--json-out", default="")
    ns = ap.parse_args(argv)
    if ns.cmd == "probe":
        res = run_parity_probe(ns.rpp, ns.ref_wav, preroll_s=ns.preroll)
        if ns.json_out:
            Path(ns.json_out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(
            f"Parity {'PASS' if res['passed'] else 'FAIL'} ({res['wall_s']}s): corr={res['mean_corr']:.4f} "
            f"(min={res['min_corr']:.4f}) lag={res['max_abs_lag']} maxB={res['max_band_db']:.2f}dB "
            f"rms={res['mean_rms_delta_db']:+.2f} lufs={res['mean_lufs_delta_db']:+.2f} kp3={res['mean_kp3_delta_db']:+.3f}"
        )
        return 0 if res["passed"] else 1
    cmp_res = compare_runs(ns.run_a, ns.run_b)
    if ns.json_out:
        Path(ns.json_out).write_text(json.dumps(cmp_res, indent=2), encoding="utf-8")
    print(format_comparison_table(cmp_res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
