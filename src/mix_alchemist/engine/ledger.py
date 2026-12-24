#!/usr/bin/env python3
"""Immutable WAL-mode SQLite Experiment Ledger & Empirical-Bayes S2R Calibration."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import threading
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mix_alchemist.engine.dsp_utils import canonical_json, utc_now

FAMILY_NAMES: tuple[str, ...] = ("f_spec", "f_stem", "f_fx", "f_codec", "f_trans")
ZERO_PRIOR_S2R_MARGINS: dict[str, float] = {
    "tp_margin": -0.15,
    "kp3_margin_reacomp": -0.30,
    "kp3_margin_jsfx": -0.15,
    "sub_mono_margin": 0.02,
}

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS recipes_blob (recipe_sha256 TEXT PRIMARY KEY, recipe_json TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, song_name TEXT NOT NULL, mode TEXT NOT NULL,
    ref_ids_json TEXT NOT NULL, config_json TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS nodes (node_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id),
    parent_id TEXT REFERENCES nodes(node_id), stage TEXT NOT NULL, solver TEXT NOT NULL, fidelity_tier TEXT NOT NULL,
    u_vector_json TEXT, recipe_sha256 TEXT NOT NULL REFERENCES recipes_blob(recipe_sha256), feasible INTEGER NOT NULL,
    violation REAL NOT NULL, score REAL NOT NULL, holdout_gen_gap REAL, families_json TEXT NOT NULL,
    eval_result_json TEXT NOT NULL, wall_ms REAL NOT NULL, pareto_rank INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS branches (branch_name TEXT PRIMARY KEY, head_node_id TEXT NOT NULL REFERENCES nodes(node_id),
    weights_json TEXT, note TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS feedback (feedback_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL REFERENCES runs(run_id),
    parent_node_id TEXT, directives_json TEXT NOT NULL, note TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS s2r_pairs (pair_id INTEGER PRIMARY KEY AUTOINCREMENT, song_name TEXT NOT NULL, node_id TEXT NOT NULL,
    sim_metrics_json TEXT NOT NULL, live_metrics_json TEXT NOT NULL, residuals_json TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_nodes_run_stage  ON nodes(run_id, stage);
CREATE INDEX IF NOT EXISTS idx_nodes_run_rank   ON nodes(run_id, feasible, score DESC, violation ASC);
CREATE INDEX IF NOT EXISTS idx_nodes_run_pareto ON nodes(run_id, pareto_rank);
CREATE INDEX IF NOT EXISTS idx_nodes_parent     ON nodes(parent_id);
CREATE INDEX IF NOT EXISTS idx_nodes_recipe     ON nodes(recipe_sha256);
CREATE INDEX IF NOT EXISTS idx_feedback_run     ON feedback(run_id, feedback_id);
CREATE INDEX IF NOT EXISTS idx_s2r_song         ON s2r_pairs(song_name, pair_id);
"""


def _to_plain_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if callable(getattr(obj, "to_dict", None)):
        return dict(obj.to_dict())
    if isinstance(obj, Mapping):
        return dict(obj)
    raise TypeError(f"Expected mapping or object with .to_dict(), got {type(obj).__name__}")


def _recipe_hash(recipe: Mapping[str, Any]) -> tuple[str, str]:
    payload = canonical_json(dict(recipe))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest(), payload


def _extract_metric(metrics: Mapping[str, Any], aliases: Sequence[str]) -> float | None:
    maps: list[Mapping[str, Any]] = [metrics]
    for sub_k in ("dsp", "layer_a", "metrics"):
        sub = metrics.get(sub_k)
        if isinstance(sub, Mapping):
            maps.append(sub)
            maps.extend(
                sub[nested] for nested in ("dsp", "layer_a") if isinstance(sub.get(nested), Mapping)
            )
    for mp in maps:
        for k in aliases:
            if mp.get(k) is not None:
                try:
                    v = float(mp[k])
                    if math.isfinite(v):
                        return v
                except (TypeError, ValueError):
                    continue
    return None


def _extract_flag(metrics: Mapping[str, Any], key: str) -> bool | None:
    if metrics.get(key) is not None:
        return bool(metrics[key])
    for sub_k in ("layer_a", "metrics"):
        sub = metrics.get(sub_k)
        if isinstance(sub, Mapping) and sub.get(key) is not None:
            return bool(sub[key])
    return None


def _op_semantic_key(op: Any) -> str:
    if not isinstance(op, Mapping):
        return canonical_json(op)
    bits = [
        str(op.get("op", "unknown")),
        f"t={op.get('track', op.get('role', op.get('bus', '')))}",
        f"fx={op.get('fx', op.get('fx_idx', op.get('module', '')))}",
    ]
    bits.extend(
        f"{k}={op[k]}"
        for k in ("slider", "param", "band", "name", "preset", "target", "send")
        if op.get(k) is not None
    )
    return "|".join(bits)


def _eb_shrink_mean_std(vals: Sequence[float], prior_mean: float) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    w = float(len(arr)) / float(len(arr) + 1.0)
    return float(w * float(np.mean(arr)) + (1.0 - w) * prior_mean), (
        float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    )


class ExperimentLedger:
    """Immutable WAL-mode SQLite experiment ledger with content-addressed recipes."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path).expanduser()
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path) if str(db_path) != ":memory:" else ":memory:", check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            for p in (
                "journal_mode=WAL",
                "synchronous=NORMAL",
                "foreign_keys=ON",
                "busy_timeout=10000",
            ):
                self._conn.execute(f"PRAGMA {p};")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()

    def __enter__(self) -> ExperimentLedger:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None  # type: ignore[assignment]

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("ExperimentLedger connection is closed")
        return self._conn

    def create_run(
        self, run_id: str, song_name: str, mode: str, ref_ids: list[str], config: dict
    ) -> str:
        rid = str(run_id).strip() if run_id else f"run_{uuid.uuid4().hex[:12]}"
        with self._lock:
            c = self._require_conn()
            c.execute(
                "INSERT INTO runs (run_id, song_name, mode, ref_ids_json, config_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    rid,
                    str(song_name),
                    str(mode),
                    canonical_json([str(r) for r in (ref_ids or [])]),
                    canonical_json(_to_plain_dict(config)),
                    utc_now(),
                ),
            )
            c.commit()
        return rid

    def list_runs(self) -> list[dict]:
        with self._lock:
            rows = (
                self._require_conn()
                .execute("SELECT * FROM runs ORDER BY created_at DESC, rowid DESC")
                .fetchall()
            )
        return [
            {
                "run_id": r["run_id"],
                "song_name": r["song_name"],
                "mode": r["mode"],
                "ref_ids": json.loads(r["ref_ids_json"]),
                "config": json.loads(r["config_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def record_node(
        self,
        run_id: str,
        parent_id: str | None,
        stage: str,
        solver: str,
        fidelity_tier: str,
        u_vector: list[float] | None,
        recipe: dict,
        eval_result: dict,
        wall_ms: float,
        pareto_rank: int = 0,
    ) -> str:
        nid, now, (r_sha, r_json), ev = (
            f"n_{uuid.uuid4().hex[:12]}",
            utc_now(),
            _recipe_hash(_to_plain_dict(recipe)),
            _to_plain_dict(eval_result),
        )
        feas = 1 if bool(ev.get("feasible", False)) else 0
        hg, fams = (
            ev.get("holdout_gen_gap"),
            ev.get("families") if isinstance(ev.get("families"), Mapping) else {},
        )
        with self._lock:
            c = self._require_conn()
            c.execute(
                "INSERT OR IGNORE INTO recipes_blob (recipe_sha256, recipe_json, created_at) VALUES (?, ?, ?)",
                (r_sha, r_json, now),
            )
            c.execute(
                "INSERT INTO nodes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    nid,
                    str(run_id),
                    str(parent_id) if parent_id is not None else None,
                    str(stage),
                    str(solver),
                    str(fidelity_tier),
                    None if u_vector is None else canonical_json([float(v) for v in u_vector]),
                    r_sha,
                    feas,
                    float(ev.get("violation", 0.0 if feas else 1.0)),
                    float(ev.get("score", 0.0)),
                    float(hg) if hg is not None else None,
                    canonical_json(dict(fams)),
                    canonical_json(ev),
                    float(wall_ms),
                    int(pareto_rank),
                    now,
                ),
            )
            c.commit()
        return nid

    @staticmethod
    def _hydrate_node(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "node_id": r["node_id"],
            "run_id": r["run_id"],
            "parent_id": r["parent_id"],
            "stage": r["stage"],
            "solver": r["solver"],
            "fidelity_tier": r["fidelity_tier"],
            "u_vector": json.loads(r["u_vector_json"]) if r["u_vector_json"] is not None else None,
            "recipe_sha256": r["recipe_sha256"],
            "recipe": json.loads(r["recipe_json"]),
            "feasible": bool(r["feasible"]),
            "violation": float(r["violation"]),
            "score": float(r["score"]),
            "holdout_gen_gap": float(r["holdout_gen_gap"])
            if r["holdout_gen_gap"] is not None
            else None,
            "families": json.loads(r["families_json"]),
            "eval_result": json.loads(r["eval_result_json"]),
            "wall_ms": float(r["wall_ms"]),
            "pareto_rank": int(r["pareto_rank"]),
            "created_at": r["created_at"],
        }

    def get_node(self, node_id: str) -> dict | None:
        with self._lock:
            row = (
                self._require_conn()
                .execute(
                    "SELECT n.*, r.recipe_json FROM nodes n JOIN recipes_blob r ON n.recipe_sha256 = r.recipe_sha256 WHERE n.node_id = ?",
                    (str(node_id),),
                )
                .fetchone()
            )
        return self._hydrate_node(row) if row is not None else None

    def get_best_node(
        self, run_id: str, stage: str | None = None, feasible_only: bool = True
    ) -> dict | None:
        clauses, params = ["n.run_id = ?"], [str(run_id)]
        if stage is not None:
            clauses.append("n.stage = ?")
            params.append(str(stage))
        if feasible_only:
            clauses.append("n.feasible = 1")
            order_sql = "n.score DESC, n.violation ASC, n.created_at ASC"
        else:
            order_sql = "n.feasible DESC, CASE WHEN n.feasible = 1 THEN n.score ELSE -1e18 END DESC, n.violation ASC, n.score DESC, n.created_at ASC"
        sql = f"SELECT n.*, r.recipe_json FROM nodes n JOIN recipes_blob r ON n.recipe_sha256 = r.recipe_sha256 WHERE {' AND '.join(clauses)} ORDER BY {order_sql} LIMIT 1"
        with self._lock:
            row = self._require_conn().execute(sql, params).fetchone()
        return self._hydrate_node(row) if row is not None else None

    def get_pareto_nodes(self, run_id: str, limit: int = 12) -> list[dict]:
        lim = max(1, int(limit))
        with self._lock:
            c = self._require_conn()
            tagged = c.execute(
                "SELECT n.*, r.recipe_json FROM nodes n JOIN recipes_blob r ON n.recipe_sha256=r.recipe_sha256 "
                "WHERE n.run_id=? AND n.feasible=1 AND n.pareto_rank>0 ORDER BY n.pareto_rank ASC, n.score DESC, n.violation ASC LIMIT ?",
                (str(run_id), lim),
            ).fetchall()
            if tagged:
                return [self._hydrate_node(r) for r in tagged]
            rows = c.execute(
                "SELECT n.*, r.recipe_json FROM nodes n JOIN recipes_blob r ON n.recipe_sha256=r.recipe_sha256 "
                "WHERE n.run_id=? AND n.feasible=1 ORDER BY n.score DESC, n.violation ASC, n.created_at ASC",
                (str(run_id),),
            ).fetchall()
        nodes = [self._hydrate_node(r) for r in rows]
        if not nodes or not any(
            isinstance(n["families"], dict) and any(k in n["families"] for k in FAMILY_NAMES)
            for n in nodes
        ):
            return nodes[:lim]
        vecs = [np.array([float(n["families"].get(k, 0.0)) for k in FAMILY_NAMES]) for n in nodes]
        nd_idx, seen = [], set()
        for i, vi in enumerate(vecs):
            if nodes[i]["recipe_sha256"] in seen:
                continue
            if not any(
                i != j and bool(np.all(vj >= vi - 1e-6) and np.any(vj > vi + 1e-6))
                for j, vj in enumerate(vecs)
            ):
                nd_idx.append(i)
                seen.add(nodes[i]["recipe_sha256"])
        nd_nodes = [nodes[i] for i in nd_idx]
        if len(nd_nodes) <= lim:
            return sorted(nd_nodes, key=lambda n: (-n["score"], n["violation"]))
        nd_vecs, keep = np.stack([vecs[i] for i in nd_idx], axis=0), list(range(len(nd_nodes)))
        while len(keep) > lim:
            sub_v, crowd = nd_vecs[keep], np.zeros(len(keep))
            crowd[int(np.argmax([nd_nodes[k]["score"] for k in keep]))] = float("inf")
            for ax in range(sub_v.shape[1]):
                order = np.argsort(sub_v[:, ax])
                crowd[order[0]] = crowd[order[-1]] = float("inf")
                span = float(sub_v[order[-1], ax] - sub_v[order[0], ax])
                if span > 1e-9:
                    for p in range(1, len(keep) - 1):
                        crowd[order[p]] += (
                            sub_v[order[p + 1], ax] - sub_v[order[p - 1], ax]
                        ) / span
            keep.pop(
                min(range(len(keep)), key=lambda idx: (crowd[idx], nd_nodes[keep[idx]]["score"]))
            )
        return sorted([nd_nodes[k] for k in keep], key=lambda n: (-n["score"], n["violation"]))

    def create_branch(
        self, branch_name: str, head_node_id: str, weights: dict | None = None, note: str = ""
    ) -> None:
        bname = str(branch_name).strip()
        if not bname or self.get_node(head_node_id) is None:
            raise ValueError(f"Invalid branch {bname!r} or unknown head_node_id {head_node_id!r}")
        now = utc_now()
        w_json = canonical_json(_to_plain_dict(weights)) if weights is not None else None
        with self._lock:
            c = self._require_conn()
            c.execute(
                """INSERT INTO branches (branch_name, head_node_id, weights_json, note, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(branch_name) DO UPDATE SET head_node_id=excluded.head_node_id,
                   weights_json=excluded.weights_json, note=excluded.note, updated_at=excluded.updated_at""",
                (bname, str(head_node_id), w_json, str(note), now, now),
            )
            c.commit()

    @staticmethod
    def _hydrate_branch(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "branch_name": r["branch_name"],
            "head_node_id": r["head_node_id"],
            "weights": json.loads(r["weights_json"]) if r["weights_json"] is not None else None,
            "note": r["note"],
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
        }

    def get_branch(self, branch_name: str) -> dict | None:
        with self._lock:
            row = (
                self._require_conn()
                .execute("SELECT * FROM branches WHERE branch_name = ?", (str(branch_name),))
                .fetchone()
            )
        return self._hydrate_branch(row) if row is not None else None

    def list_branches(self) -> list[dict]:
        with self._lock:
            rows = (
                self._require_conn()
                .execute("SELECT * FROM branches ORDER BY updated_at DESC")
                .fetchall()
            )
        return [self._hydrate_branch(r) for r in rows]

    def record_feedback(
        self, run_id: str, parent_node_id: str, directives: dict, note: str = ""
    ) -> int:
        with self._lock:
            c = self._require_conn()
            cur = c.execute(
                "INSERT INTO feedback (run_id, parent_node_id, directives_json, note, created_at) VALUES (?, ?, ?, ?, ?)",
                (
                    str(run_id),
                    str(parent_node_id) if parent_node_id is not None else None,
                    canonical_json(_to_plain_dict(directives)),
                    str(note),
                    utc_now(),
                ),
            )
            c.commit()
            return int(cur.lastrowid)

    def record_s2r_pair(
        self, song_name: str, node_id: str, sim_metrics: dict, live_metrics: dict
    ) -> int:
        sim_d, live_d, res = _to_plain_dict(sim_metrics), _to_plain_dict(live_metrics), {}
        for cn, aliases in (
            ("true_peak_dbtp", ("true_peak_dbtp", "tp_dbtp", "true_peak", "tp")),
            ("kick_pump_db", ("kick_pump_db", "kp3_db", "kp3", "kick_pump")),
            ("corr_sub_150hz", ("corr_sub_150hz", "sub_mono_corr", "sub_corr", "corr_sub")),
            ("lufs", ("lufs", "integrated_lufs")),
            ("ms_ratio_db", ("ms_ratio_db", "ms_db")),
            ("plr_db", ("plr_db", "plr")),
        ):
            sv, lv = _extract_metric(sim_d, aliases), _extract_metric(live_d, aliases)
            if sv is not None and lv is not None:
                res[cn] = round(lv - sv, 5)
        for k, sv_raw in sim_d.items():
            if (
                k in res
                or k not in live_d
                or isinstance(sv_raw, bool)
                or isinstance(live_d[k], bool)
            ):
                continue
            try:
                sf_v, lf_v = float(sv_raw), float(live_d[k])
                if math.isfinite(sf_v) and math.isfinite(lf_v):
                    res[k] = round(lf_v - sf_v, 5)
            except (TypeError, ValueError):
                continue
        with self._lock:
            c = self._require_conn()
            cur = c.execute(
                "INSERT INTO s2r_pairs (song_name, node_id, sim_metrics_json, live_metrics_json, residuals_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    str(song_name),
                    str(node_id),
                    canonical_json(sim_d),
                    canonical_json(live_d),
                    canonical_json(res),
                    utc_now(),
                ),
            )
            c.commit()
            return int(cur.lastrowid)

    def get_s2r_pairs(self, song_name: str) -> list[dict]:
        with self._lock:
            rows = (
                self._require_conn()
                .execute(
                    "SELECT * FROM s2r_pairs WHERE song_name = ? ORDER BY pair_id ASC",
                    (str(song_name),),
                )
                .fetchall()
            )
        return [
            {
                "pair_id": int(r["pair_id"]),
                "song_name": r["song_name"],
                "node_id": r["node_id"],
                "sim_metrics": json.loads(r["sim_metrics_json"]),
                "live_metrics": json.loads(r["live_metrics_json"]),
                "residuals": json.loads(r["residuals_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def fit_online_s2r_offsets(self, song_name: str) -> dict:
        """Empirical-Bayes mean+std Sim-to-Real margin calibrator (zero-prior when N < 3)."""
        pairs = self.get_s2r_pairs(song_name)
        n = len(pairs)
        if n < 3:
            return {**ZERO_PRIOR_S2R_MARGINS, "calibrated_n": n}

        def _res(aliases: Sequence[str], *, reacomp: bool | None = None) -> list[float]:
            out: list[float] = []
            for p in pairs:
                sm, lm = p["sim_metrics"], p["live_metrics"]
                if reacomp is not None:
                    fl = _extract_flag(sm, "legacy_reacomp_active")
                    fl = _extract_flag(lm, "legacy_reacomp_active") if fl is None else fl
                    if fl is not None and fl != reacomp:
                        continue
                sv, lv = _extract_metric(sm, aliases), _extract_metric(lm, aliases)
                if sv is not None and lv is not None:
                    out.append(lv - sv)
            return out

        def _fit(
            vals: list[float], prior: float, lo: float, hi: float, neg: bool = True
        ) -> tuple[float, dict | None]:
            if len(vals) < 3:
                return (-prior if neg else prior), None
            mu, sd = _eb_shrink_mean_std(vals, prior)
            m = float(np.clip(mu + sd, lo, hi))
            return (-m if neg else m), {
                "n": len(vals),
                "fit_mean": round(mu, 4),
                "fit_std": round(sd, 4),
            }

        per_m: dict[str, dict[str, Any]] = {}
        tp_m, s_tp = _fit(
            _res(("true_peak_dbtp", "tp_dbtp", "true_peak", "tp")), 0.15, 0.05, 1.50, True
        )
        if s_tp:
            per_m["true_peak_dbtp"] = s_tp
        kp_a = ("kick_pump_db", "kp3_db", "kp3", "kick_pump")
        kp_js, kp_rc, kp_all = _res(kp_a, reacomp=False), _res(kp_a, reacomp=True), _res(kp_a)
        kp_js_m, s_kp = _fit(kp_js if len(kp_js) >= 3 else kp_all, 0.15, 0.05, 1.50, True)
        if s_kp:
            per_m["kick_pump_db"] = s_kp
        kp_rc_m = (
            _fit(kp_rc, 0.30, 0.10, 1.80, True)[0]
            if len(kp_rc) >= 3
            else (
                -float(np.clip(-kp_js_m + 0.15, 0.10, 1.80))
                if len(kp_all) >= 3
                else ZERO_PRIOR_S2R_MARGINS["kp3_margin_reacomp"]
            )
        )
        sub_m, s_sub = _fit(
            [-v for v in _res(("corr_sub_150hz", "sub_mono_corr", "sub_corr", "corr_sub"))],
            0.02,
            0.0,
            0.15,
            False,
        )
        if s_sub:
            per_m["corr_sub_150hz"] = s_sub
        lu_v = _res(("lufs", "integrated_lufs"))
        lu_mu, lu_sd = _eb_shrink_mean_std(lu_v, 0.0) if len(lu_v) >= 3 else (0.0, 0.0)
        return {
            "tp_margin": round(tp_m, 4),
            "kp3_margin_reacomp": round(kp_rc_m, 4),
            "kp3_margin_jsfx": round(kp_js_m, 4),
            "sub_mono_margin": round(sub_m, 4),
            "calibrated_n": n,
            "mode": "empirical_bayes",
            "lufs_offset_mean": round(lu_mu, 4),
            "lufs_offset_std": round(lu_sd, 4),
            "per_metric": per_m,
        }

    def diff_nodes(self, node_a: str, node_b: str) -> dict:
        na, nb = self.get_node(node_a), self.get_node(node_b)
        if na is None or nb is None:
            raise KeyError(f"Unknown node: {node_a if na is None else node_b}")
        fkeys = sorted(set(na["families"]) | set(nb["families"]))
        u_delta, u_l2 = None, None
        if (
            na["u_vector"] is not None
            and nb["u_vector"] is not None
            and len(na["u_vector"]) == len(nb["u_vector"])
        ):
            da = np.asarray(nb["u_vector"], dtype=np.float64) - np.asarray(
                na["u_vector"], dtype=np.float64
            )
            u_delta, u_l2 = [round(float(x), 6) for x in da], round(float(np.linalg.norm(da)), 6)
        ra = na["recipe"] if isinstance(na["recipe"], Mapping) else {}
        rb = nb["recipe"] if isinstance(nb["recipe"], Mapping) else {}

        def _idx(ops: Any) -> dict[str, Any]:
            mp: dict[str, Any] = {}
            for i, op in enumerate(ops if isinstance(ops, list) else []):
                k = _op_semantic_key(op)
                mp[f"{k}#{i}" if k in mp else k] = op
            return mp

        ma_o, mb_o = _idx(ra.get("ops")), _idx(rb.get("ops"))
        ma_e, mb_e = (
            (na["eval_result"] or {}).get("metrics") or {},
            (nb["eval_result"] or {}).get("metrics") or {},
        )
        mdeltas = {}
        for mn, al in (
            ("lufs", ("lufs", "integrated_lufs")),
            ("true_peak_dbtp", ("true_peak_dbtp", "tp_dbtp")),
            ("plr_db", ("plr_db",)),
            ("ms_ratio_db", ("ms_ratio_db",)),
            ("corr_sub_150hz", ("corr_sub_150hz",)),
            ("fenton_lee_punch_db", ("fenton_lee_punch_db",)),
            ("kick_pump_db", ("kick_pump_db", "kp3_db")),
        ):
            va, vb = _extract_metric(ma_e, al), _extract_metric(mb_e, al)
            if va is not None and vb is not None:
                mdeltas[mn] = round(vb - va, 4)
        return {
            "node_a": na["node_id"],
            "node_b": nb["node_id"],
            "stage_a": na["stage"],
            "stage_b": nb["stage"],
            "same_recipe": na["recipe_sha256"] == nb["recipe_sha256"],
            "score_delta": round(nb["score"] - na["score"], 4),
            "violation_delta": round(nb["violation"] - na["violation"], 4),
            "feasible_a": na["feasible"],
            "feasible_b": nb["feasible"],
            "family_deltas": {
                k: round(float(nb["families"].get(k, 0.0)) - float(na["families"].get(k, 0.0)), 4)
                for k in fkeys
            },
            "u_vector_delta": u_delta,
            "u_vector_l2": u_l2,
            "metric_deltas": mdeltas,
            "recipe_diff": {
                "added_ops": [v for k, v in mb_o.items() if k not in ma_o],
                "removed_ops": [v for k, v in ma_o.items() if k not in mb_o],
                "changed_ops": [
                    {"key": k, "before": ma_o[k], "after": v}
                    for k, v in mb_o.items()
                    if k in ma_o and canonical_json(ma_o[k]) != canonical_json(v)
                ],
                "unchanged_ops_count": sum(
                    1
                    for k, v in mb_o.items()
                    if k in ma_o and canonical_json(ma_o[k]) == canonical_json(v)
                ),
                "meta_added": {k: rb[k] for k in rb if k != "ops" and k not in ra},
                "meta_removed": {k: ra[k] for k in ra if k != "ops" and k not in rb},
                "meta_changed": {
                    k: {"before": ra[k], "after": rb[k]}
                    for k in ra
                    if k != "ops" and k in rb and canonical_json(ra[k]) != canonical_json(rb[k])
                },
            },
        }

    def get_run_summary(self, run_id: str) -> dict:
        rid = str(run_id)
        with self._lock:
            c = self._require_conn()
            rr = c.execute("SELECT * FROM runs WHERE run_id = ?", (rid,)).fetchone()
            if rr is None:
                raise KeyError(f"Unknown run_id: {rid}")
            agg = c.execute(
                "SELECT COUNT(*) tn, SUM(CASE WHEN feasible=1 THEN 1 ELSE 0 END) fn, COUNT(DISTINCT recipe_sha256) ur, COALESCE(SUM(wall_ms),0.0) tw FROM nodes WHERE run_id=?",
                (rid,),
            ).fetchone()
            st_rows = c.execute(
                "SELECT stage, COUNT(*) nn, SUM(CASE WHEN feasible=1 THEN 1 ELSE 0 END) nf, COALESCE(SUM(wall_ms),0.0) wm, MAX(CASE WHEN feasible=1 THEN score ELSE NULL END) bf, MAX(score) ba FROM nodes WHERE run_id=? GROUP BY stage ORDER BY MIN(created_at) ASC",
                (rid,),
            ).fetchall()
            first = c.execute(
                "SELECT node_id, stage, score, feasible FROM nodes WHERE run_id=? ORDER BY created_at ASC, rowid ASC LIMIT 1",
                (rid,),
            ).fetchone()
            fb_cnt = c.execute("SELECT COUNT(*) c FROM feedback WHERE run_id=?", (rid,)).fetchone()[
                "c"
            ]
            b_rows = c.execute(
                "SELECT b.branch_name, b.head_node_id, b.note, b.updated_at FROM branches b JOIN nodes n ON b.head_node_id=n.node_id WHERE n.run_id=? ORDER BY b.updated_at DESC",
                (rid,),
            ).fetchall()
            s2r_cnt = c.execute(
                "SELECT COUNT(*) c FROM s2r_pairs WHERE song_name=?", (rr["song_name"],)
            ).fetchone()["c"]
        best = self.get_best_node(rid, feasible_only=True) or self.get_best_node(
            rid, feasible_only=False
        )
        base_sc = float(first["score"]) if first is not None else None
        best_sc = float(best["score"]) if best is not None else None
        tn, fn = int(agg["tn"] or 0), int(agg["fn"] or 0)
        return {
            "run_id": rr["run_id"],
            "song_name": rr["song_name"],
            "mode": rr["mode"],
            "ref_ids": json.loads(rr["ref_ids_json"]),
            "config": json.loads(rr["config_json"]),
            "created_at": rr["created_at"],
            "db_path": str(self.db_path),
            "total_nodes": tn,
            "feasible_nodes": fn,
            "infeasible_nodes": tn - fn,
            "unique_recipes": int(agg["ur"] or 0),
            "total_wall_ms": round(float(agg["tw"] or 0.0), 2),
            "stage_timings_ms": {
                r["stage"]: {
                    "count": int(r["nn"]),
                    "feasible": int(r["nf"] or 0),
                    "wall_ms": round(float(r["wm"] or 0.0), 2),
                    "best_score": round(float(r["bf"] if r["bf"] is not None else r["ba"]), 4)
                    if (r["bf"] is not None or r["ba"] is not None)
                    else None,
                }
                for r in st_rows
            },
            "baseline_node_id": first["node_id"] if first is not None else None,
            "baseline_score": round(base_sc, 4) if base_sc is not None else None,
            "best_node_id": best["node_id"] if best is not None else None,
            "best_score": round(best_sc, 4) if best_sc is not None else None,
            "best_feasible": bool(best["feasible"]) if best is not None else False,
            "score_lift": round(best_sc - base_sc, 4)
            if (best_sc is not None and base_sc is not None)
            else None,
            "pareto_count": len(self.get_pareto_nodes(rid, limit=12)),
            "branches": [dict(b) for b in b_rows],
            "feedback_count": int(fb_cnt or 0),
            "s2r_calibrated_n": int(s2r_cnt or 0),
        }
