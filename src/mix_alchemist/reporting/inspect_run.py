"""Compact, byte-budgeted run-directory digest for LLM co-pilots and humans.

Produces a strict `<= max_bytes` (default 2048) UTF-8 JSON digest matching
schema ``alchemist_run_digest_v1`` across ``mix``, ``explore``, and ``iterate``
run directories without reading large report payloads into LLM context windows.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DIGEST_SCHEMA = "alchemist_run_digest_v1"
DEFAULT_MAX_BYTES = 2048


def _read_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return (data if isinstance(data, dict) else None), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"malformed:{path.name}:{type(exc).__name__}"


def _rnum(val: Any, ndigits: int = 2) -> float | None:
    ok = isinstance(val, (int, float)) and not isinstance(val, bool)
    return round(float(val), ndigits) if ok else None


def _rint(val: Any) -> int | None:
    ok = isinstance(val, (int, float)) and not isinstance(val, bool)
    return int(val) if ok else None


def _detect_kind(
    iter_r: dict[str, Any] | None,
    sep_r: dict[str, Any] | None,
    a2_r: dict[str, Any] | None,
    har_r: dict[str, Any] | None,
    ctx: dict[str, Any] | None,
) -> str:
    if iter_r is not None:
        return "iterate"
    if sep_r is not None:
        return "explore"
    if a2_r is not None or har_r is not None:
        return "mix"
    return str(ctx["kind"]) if ctx and isinstance(ctx.get("kind"), str) else "unknown"


def _extract_steering_summary(steering: dict[str, Any]) -> dict[str, Any]:
    graft_raw = steering.get("graft") if isinstance(steering.get("graft"), dict) else {}
    donors_raw = graft_raw.get("donors") if isinstance(graft_raw.get("donors"), dict) else {}
    base_dir = graft_raw.get("base")
    graft = {
        str(k): str(v) for k, v in donors_raw.items() if v is not None and str(v) != str(base_dir)
    }
    tweaks: list[str] = []
    fams = steering.get("families") if isinstance(steering.get("families"), dict) else {}
    for fam, vals in fams.items():
        if not isinstance(vals, dict):
            continue
        lvl = _rnum(vals.get("level_db"), 1)
        if lvl:
            tweaks.append(f"{fam}:{lvl:+.1f}dB")
        for band, short in (("low_db", "low"), ("mid_db", "mid"), ("high_db", "hi")):
            bv = _rnum(vals.get(band), 1)
            if bv:
                tweaks.append(f"{fam}:{short}{bv:+.1f}dB")
        width = _rnum(vals.get("width_pct"), 0)
        if width is not None and abs(width - 100.0) >= 1.0:
            tweaks.append(f"{fam}:w{int(width)}%")
        for macro in ("punch", "room"):
            mv = _rnum(vals.get(macro), 1)
            if mv:
                tweaks.append(f"{fam}:{macro}{mv:+.1f}")
    votes = steering.get("pairwise_votes")
    return {
        "graft": graft,
        "tweaks": tweaks,
        "votes": len(votes) if isinstance(votes, list) else 0,
    }


def _extract_bus_rel_db(
    manifest: dict[str, Any] | None, sep_rep: dict[str, Any] | None
) -> dict[str, float]:
    if manifest and isinstance(manifest.get("bus_rel_db"), dict):
        return {
            str(k): round(float(v), 2)
            for k, v in manifest["bus_rel_db"].items()
            if isinstance(v, (int, float))
        }
    if sep_rep and isinstance(sep_rep.get("per_direction_bus_db"), dict):
        dirs = sep_rep["per_direction_bus_db"]
        first = dirs.get("ref_balanced") or (next(iter(dirs.values())) if dirs else None)
        if isinstance(first, dict):
            return {
                str(k): round(float(v), 2) for k, v in first.items() if isinstance(v, (int, float))
            }
    return {}


def _serialize_compact(doc: dict[str, Any]) -> bytes:
    return json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def enforce_byte_budget(
    digest: dict[str, Any], max_bytes: int = DEFAULT_MAX_BYTES
) -> dict[str, Any]:
    """Deterministically trim a digest dict so compact UTF-8 JSON is <= ``max_bytes``."""
    limit = max(128, int(max_bytes))
    doc: dict[str, Any] = json.loads(json.dumps(digest))
    if len(_serialize_compact(doc)) <= limit:
        return doc

    doc["_truncated"] = True

    ss = doc.get("steering_summary")
    if isinstance(ss, dict) and isinstance(ss.get("tweaks"), list):
        while ss["tweaks"] and len(_serialize_compact(doc)) > limit:
            ss["tweaks"].pop()

    for key in ("warnings", "next_actions", "directions"):
        lst = doc.get(key)
        if isinstance(lst, list):
            while lst and len(_serialize_compact(doc)) > limit:
                lst.pop()

    if isinstance(doc.get("bus_rel_db"), dict):
        bus = doc["bus_rel_db"]
        while bus and len(_serialize_compact(doc)) > limit:
            bus.pop(next(reversed(bus)))

    if isinstance(ss, dict) and isinstance(ss.get("graft"), dict):
        gr = ss["graft"]
        while gr and len(_serialize_compact(doc)) > limit:
            gr.pop(next(reversed(gr)))

    if len(_serialize_compact(doc)) > limit:
        for k in ("run_dir", "song"):
            if isinstance(doc.get(k), str) and len(doc[k]) > 16:
                doc[k] = doc[k][-16:]
                if len(_serialize_compact(doc)) <= limit:
                    break

    while len(_serialize_compact(doc)) > limit and doc.get("metrics"):
        m = doc["metrics"]
        if isinstance(m, dict) and m:
            m.pop(next(reversed(m)))
        else:
            break

    return doc


def inspect_run_dir(run_dir: str | Path, *, max_bytes: int = DEFAULT_MAX_BYTES) -> dict[str, Any]:
    """Build a compact ``alchemist_run_digest_v1`` dict bounded to ``max_bytes`` UTF-8 bytes."""
    rd = Path(run_dir).expanduser()
    warnings: list[str] = []

    def _load(rel: str) -> dict[str, Any] | None:
        data, err = _read_json(rd / rel)
        if err:
            warnings.append(err)
        return data

    ctx = _load("run_context.json")
    a2_rep = _load("alchemist_2_report.json")
    harness = _load("harness_report.json")
    sep_rep = _load("separation_report.json")
    iter_rep = _load("iterate_report.json")
    steering = _load("human_steering.json")
    manifest = _load("studio_pack/manifest.json")

    kind = _detect_kind(iter_rep, sep_rep, a2_rep, harness, ctx)
    if not rd.exists():
        warnings.append("run_dir_missing")

    src = iter_rep or a2_rep or {}
    h_head = (harness or {}).get("headline") or {}
    h_floor = (harness or {}).get("hard_floor_margins") or {}
    h_run = (harness or {}).get("run") or {}
    fx_audit = src.get("artist_fx_audit") if isinstance(src.get("artist_fx_audit"), dict) else {}
    s3b_info = (
        src.get("stage3b_polish")
        if isinstance(src.get("stage3b_polish"), dict)
        else ((src.get("diagnostics") or {}).get("stage3b_polish") or {})
    )
    if not isinstance(s3b_info, dict):
        s3b_info = {}

    song = str(
        src.get("song_name") or (ctx or {}).get("song_name") or h_run.get("song_name") or rd.name
    )
    mode = str(src.get("mode") or (ctx or {}).get("mode") or h_run.get("mode") or "unknown")
    n_profile = str(s3b_info.get("neural_profile") or (ctx or {}).get("neural_profile") or "auto")
    b_scored = bool(s3b_info.get("stage_b_neural_inram", False))
    n_status = str(s3b_info.get("neural_status") or ("active_daemon" if b_scored else "unknown"))

    ms_v2 = src.get("mix_score_v2")
    ms_v2_val = _rnum(ms_v2.get("mix_score_v2") if isinstance(ms_v2, dict) else ms_v2, 2)
    if ms_v2_val is None:
        ms_v2_val = _rnum(h_head.get("score"), 2)
    base_v2_val = _rnum(src.get("baseline_mix_score_v2") or h_head.get("baseline_score"), 2)

    metrics = {
        "mix_score_v2": ms_v2_val,
        "baseline_v2": base_v2_val,
        "lufs": _rnum(src.get("lufs", h_floor.get("lufs")), 2),
        "tp_dbtp": _rnum(src.get("tp_dbtp", h_floor.get("tp_dbtp")), 2),
        "plr_db": _rnum(src.get("plr_db", h_floor.get("plr_db")), 2),
        "sub_mono": _rnum(src.get("sub_mono", h_floor.get("sub_mono")), 3),
        "ms_ratio_db": _rnum(src.get("ms_ratio_db", h_floor.get("ms_ratio_db")), 2),
        "kp3_db": _rnum(src.get("kp3_db", h_floor.get("kp3_db")), 2),
        "clips": _rint(src.get("clips", h_floor.get("clips"))),
        "int6_total": _rint(s3b_info.get("int6_total", src.get("int6_total"))),
        "int6_crit": _rint(s3b_info.get("int6_crit", src.get("int6_crit"))),
        "artist_fx_safe": bool(fx_audit.get("passed", True)),
    }

    dirs_raw = (sep_rep or {}).get("directions") or (manifest or {}).get("directions") or []
    directions = [str(d["name"] if isinstance(d, dict) else d) for d in dirs_raw]

    if isinstance(src.get("warnings"), list):
        warnings.extend(str(w) for w in src["warnings"])
    if isinstance(h_head.get("hard_failures"), list):
        warnings.extend(f"hard_fail:{f}" for f in h_head["hard_failures"])
    if not metrics["artist_fx_safe"]:
        warnings.append("artist_fx_audit_failed")

    steering_path = rd / "human_steering.json"
    next_actions = [f"mix-alchemist studio {rd}"]
    if steering is not None:
        next_actions.append(
            f"mix-alchemist iterate {rd} --steering {steering_path} --out {rd}_next"
        )

    digest: dict[str, Any] = {
        "schema": DIGEST_SCHEMA,
        "run_dir": str(run_dir),
        "kind": kind,
        "song": song,
        "mode": mode,
        "neural": {
            "profile": n_profile,
            "status": n_status,
            "stage_b_scored": b_scored,
        },
        "metrics": metrics,
        "directions": directions,
        "bus_rel_db": _extract_bus_rel_db(manifest, sep_rep),
        "steering_present": steering is not None,
        "steering_summary": _extract_steering_summary(steering) if steering is not None else None,
        "warnings": warnings,
        "next_actions": next_actions,
    }
    return enforce_byte_budget(digest, max_bytes=max_bytes)


def format_digest_json(digest: dict[str, Any], *, max_bytes: int = DEFAULT_MAX_BYTES) -> str:
    bounded = enforce_byte_budget(digest, max_bytes=max_bytes)
    return json.dumps(bounded, separators=(",", ":"), ensure_ascii=False)


def format_digest_human(digest: dict[str, Any]) -> str:
    m = digest.get("metrics") or {}
    n = digest.get("neural") or {}
    lines = [
        f"Run: {digest.get('run_dir')} [{digest.get('kind')}] song={digest.get('song')} mode={digest.get('mode')}",
        f"Neural: profile={n.get('profile')} status={n.get('status')} stage_b_scored={n.get('stage_b_scored')}",
        (
            f"Score: v2={m.get('mix_score_v2')} (base={m.get('baseline_v2')}) "
            f"LUFS={m.get('lufs')} TP={m.get('tp_dbtp')} PLR={m.get('plr_db')}"
        ),
        (
            f"Guards: sub_mono={m.get('sub_mono')} ms={m.get('ms_ratio_db')} "
            f"kp3={m.get('kp3_db')} clips={m.get('clips')} fx_safe={m.get('artist_fx_safe')}"
        ),
    ]
    dirs = digest.get("directions") or []
    if dirs:
        lines.append(f"Directions: {', '.join(str(d) for d in dirs)}")
    if digest.get("steering_present"):
        ss = digest.get("steering_summary") or {}
        lines.append(
            f"Steering: graft={len(ss.get('graft') or {})} tweaks={len(ss.get('tweaks') or [])} votes={ss.get('votes', 0)}"
        )
    warns = digest.get("warnings") or []
    if warns:
        lines.append(f"Warnings: {'; '.join(str(w) for w in warns[:4])}")
    lines.extend(f"Next: {act}" for act in (digest.get("next_actions") or [])[:2])
    return "\n".join(lines[:10])
