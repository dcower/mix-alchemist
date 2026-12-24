"""Zero-build stdlib HTTP server for Mix Alchemist Human-in-the-Loop Studio."""

from __future__ import annotations

import errno
import json
import logging
import mimetypes
import os
import re
import tempfile
import urllib.parse
import webbrowser
from collections.abc import Mapping
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from mix_alchemist.studio.stem_export import ensure_studio_pack

_LOG = logging.getLogger(__name__)
STEERING_SCHEMA = "alchemist_steering_v1"
MAX_REQUEST_BYTES = 262_144
MAX_PROMPT_BYTES = 2048
_VALID_FEELS = frozenset({"open", "punchy", "balanced", "glue", "dense"})
_FAMILIES = ("drums", "bass", "guitars", "vocals_leads", "synths", "fx")
_TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "templates" / "studio_template.html"
_NO_STORE_HEADERS = (
    ("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0"),
    ("Pragma", "no-cache"),
    ("Expires", "0"),
    ("X-Content-Type-Options", "nosniff"),
)
_AUDIO_MIME = {
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
}
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


def _clamp_num(val: Any, lo: float, hi: float, name: str) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Field '{name}' must be numeric") from exc
    if not lo <= f <= hi:
        raise ValueError(f"Field '{name}'={f} out of allowed range [{lo}, {hi}]")
    return round(f, 4)


def _fallback_validate_steering(payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError("Steering payload must be a JSON object")
    if str(payload.get("schema") or STEERING_SCHEMA) != STEERING_SCHEMA:
        raise ValueError(f"Unsupported schema, expected '{STEERING_SCHEMA}'")
    kind = str(payload.get("kind") or "steering")
    if kind not in ("brief", "steering"):
        raise ValueError(f"Invalid kind '{kind}'")

    rt = payload.get("targets") if isinstance(payload.get("targets"), Mapping) else {}
    feel = str(rt.get("dynamics_feel") or "balanced")
    if feel not in _VALID_FEELS:
        raise ValueError(f"Invalid dynamics_feel '{feel}'")
    targets = {
        "lufs": None
        if rt.get("lufs") is None
        else _clamp_num(rt["lufs"], -24.0, -5.0, "targets.lufs"),
        "true_peak_dbtp": _clamp_num(
            rt.get("true_peak_dbtp", -1.0), -3.0, -0.3, "targets.true_peak_dbtp"
        ),
        "dynamics_feel": feel,
        "plr_offset_db": _clamp_num(
            rt.get("plr_offset_db", 0.0), -3.0, 3.0, "targets.plr_offset_db"
        ),
        "stereo_width_bias": _clamp_num(
            rt.get("stereo_width_bias", 0.0), -2.0, 2.0, "targets.stereo_width_bias"
        ),
        "master_punch": _clamp_num(rt.get("master_punch", 0.0), -3.0, 3.0, "targets.master_punch"),
        "master_warmth": _clamp_num(
            rt.get("master_warmth", 0.0), -3.0, 3.0, "targets.master_warmth"
        ),
    }
    rf = payload.get("families") if isinstance(payload.get("families"), Mapping) else {}
    families = {
        fam: {
            "level_db": _clamp_num(e.get("level_db", 0.0), -6.0, 6.0, f"{fam}.level_db"),
            "low_db": _clamp_num(e.get("low_db", 0.0), -6.0, 6.0, f"{fam}.low_db"),
            "mid_db": _clamp_num(e.get("mid_db", 0.0), -6.0, 6.0, f"{fam}.mid_db"),
            "high_db": _clamp_num(e.get("high_db", 0.0), -6.0, 6.0, f"{fam}.high_db"),
            "width_pct": _clamp_num(e.get("width_pct", 100.0), 0.0, 200.0, f"{fam}.width_pct"),
            "punch": _clamp_num(e.get("punch", 0.0), -3.0, 3.0, f"{fam}.punch"),
            "room": _clamp_num(e.get("room", 0.0), -3.0, 3.0, f"{fam}.room"),
        }
        for fam in _FAMILIES
        for e in [rf.get(fam) if isinstance(rf.get(fam), Mapping) else {}]
    }
    rg = payload.get("guards") if isinstance(payload.get("guards"), Mapping) else {}
    ri = payload.get("intent") if isinstance(payload.get("intent"), Mapping) else {}
    rgr = payload.get("graft") if isinstance(payload.get("graft"), Mapping) else {}
    rr = payload.get("references") if isinstance(payload.get("references"), Mapping) else {}
    rs = (
        payload.get("studio_snapshot")
        if isinstance(payload.get("studio_snapshot"), Mapping)
        else {}
    )
    votes_in = (
        payload.get("pairwise_votes") if isinstance(payload.get("pairwise_votes"), list) else []
    )
    votes = [
        {
            "winner": str(v["winner"]),
            "loser": str(v["loser"]),
            "role": str(v.get("role") or "all"),
            "section": str(v.get("section") or "sec_1"),
        }
        for v in votes_in[:128]
        if isinstance(v, Mapping) and v.get("winner") and v.get("loser")
    ]
    return {
        "schema": STEERING_SCHEMA,
        "kind": kind,
        "created_at": str(payload.get("created_at") or _utc_iso()),
        "source_run_dir": payload.get("source_run_dir"),
        "intent": {
            "preset": str(ri.get("preset") or "neutral"),
            "goals": [str(g)[:120] for g in (ri.get("goals") or [])][:12],
            "notes": str(ri.get("notes") or "")[:2000],
        },
        "references": {
            "mix_refs": [str(x) for x in (rr.get("mix_refs") or [])][:16],
            "ref_stems_dir": rr.get("ref_stems_dir"),
            "ref_weight": _clamp_num(rr.get("ref_weight", 1.0), 0.25, 2.0, "references.ref_weight"),
        },
        "targets": targets,
        "graft": {
            "base": rgr.get("base"),
            "donors": {str(k): str(v) for k, v in (rgr.get("donors") or {}).items() if v}
            if isinstance(rgr.get("donors"), Mapping)
            else {},
        },
        "families": families,
        "guards": {
            "preserve_automated_fx": True,
            "lock_track_roles": [str(x) for x in (rg.get("lock_track_roles") or [])][:32],
            "lock_fader_tracks": [int(x) for x in (rg.get("lock_fader_tracks") or [])][:64],
            "max_fader_move_db": _clamp_num(
                rg.get("max_fader_move_db", 3.0), 0.5, 6.0, "guards.max_fader_move_db"
            ),
            "max_eq_move_db": _clamp_num(
                rg.get("max_eq_move_db", 4.5), 0.5, 8.0, "guards.max_eq_move_db"
            ),
            "avoid_harsher_upper_mids": bool(rg.get("avoid_harsher_upper_mids", True)),
        },
        "explicit_critiques": [str(c) for c in (payload.get("explicit_critiques") or [])][:32],
        "pairwise_votes": votes,
        "studio_snapshot": {
            "active_section": str(rs.get("active_section") or "sec_1"),
            "base_direction": rs.get("base_direction"),
            "lufs_matched": bool(rs.get("lufs_matched", True)),
        },
    }


def _build_preview(doc: Mapping[str, Any]) -> dict[str, Any]:
    critiques: list[str] = list(doc.get("explicit_critiques") or [])
    fader_prior: dict[str, float] = {}
    role_map = {"vocals_leads": "vocals", "synths": "other", "fx": "other"}
    for fam, vals in (doc.get("families") or {}).items():
        role = role_map.get(fam, fam)
        dl = float(vals.get("level_db", 0.0))
        if abs(dl) >= 0.25:
            critiques.append(
                f"{role}:level:{max(-2.5, min(2.5, dl / 1.5)):+.2f}:{min(2.5, 0.8 + 0.45 * abs(dl)):.2f}"
            )
            fader_prior[fam] = round(0.75 * max(-4.5, min(4.5, dl)), 3)
        for key, band, div, s in (
            ("low_db", "low_mid", 2.0, 1.2),
            ("mid_db", "mids", 2.0, 1.4),
            ("high_db", "air", 2.0, 1.2),
        ):
            dv = float(vals.get(key, 0.0))
            if abs(dv) >= 0.4:
                critiques.append(f"{role}:{band}:{dv / div:+.2f}:{s:.2f}")
                if key == "low_db" and fam in ("drums", "bass"):
                    critiques.append(f"{role}:sub:{dv / 2.5:+.2f}:0.90")
        dw = (float(vals.get("width_pct", 100.0)) - 100.0) / 50.0
        if abs(dw) >= 0.1:
            critiques.append(f"{role}:width:{max(-2.0, min(2.0, dw)):+.2f}:1.20")
        for key, s in (("punch", 1.5), ("room", 1.2)):
            if abs(v := float(vals.get(key, 0.0))) >= 0.2:
                critiques.append(f"{role}:{key}:{v:+.2f}:{s:.2f}")
    tgt = doc.get("targets") or {}
    feel = str(tgt.get("dynamics_feel") or "balanced")
    feel_plr = {"open": 1.5, "punchy": 0.8, "balanced": 0.0, "glue": -0.4, "dense": -0.8}.get(
        feel, 0.0
    )
    mp, mw = float(tgt.get("master_punch", 0.0)), float(tgt.get("master_warmth", 0.0))
    if feel == "punchy":
        critiques.append("master:punch:+0.80:1.40")
    if abs(mp) >= 0.15:
        critiques.append(f"master:punch:{mp:+.2f}:1.30")
    if abs(mw) >= 0.15:
        critiques.extend(
            (f"master:low_mid:{0.5 * mw:+.2f}:1.10", f"master:air:{-0.35 * mw:+.2f}:1.00")
        )
    return {
        "critiques": critiques,
        "fader_prior_db": fader_prior,
        "plr_min_offset_db": round(feel_plr + 0.35 * mp, 3),
        "w_critique": 12.0 if critiques else 6.0,
        "votes": len(doc.get("pairwise_votes") or []),
    }


def _validate_and_preview(payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        from mix_alchemist.engine import human_steering as hs

        doc = hs.validate_steering(dict(payload))
        comp = hs.compile_steering(doc)
        return doc, {
            "critiques": [str(c) for c in getattr(comp, "critiques", ())],
            "fader_prior_db": dict(getattr(comp, "fader_prior_db", {}) or {}),
            "plr_min_offset_db": float(getattr(comp, "plr_min_offset_db", 0.0)),
            "w_critique": float(getattr(comp, "w_critique", 6.0)),
            "votes": len(doc.get("pairwise_votes") or []),
        }
    except Exception:
        doc = _fallback_validate_steering(payload)
        return doc, _build_preview(doc)


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".json", delete=False
    ) as tf:
        json.dump(data, tf, indent=2)
        tf.flush()
        os.fsync(tf.fileno())
        tmp = Path(tf.name)
    os.replace(tmp, path)


def _read_telemetry(run_dir: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    try:
        from mix_alchemist.reporting.inspect_run import inspect_run_dir

        return dict(inspect_run_dir(run_dir, max_bytes=2048))
    except Exception:
        metrics: dict[str, Any] = {}
        for fn in ("iterate_report.json", "alchemist_2_report.json", "explore_summary.json"):
            fp = run_dir / fn
            if fp.is_file():
                try:
                    raw = json.loads(fp.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        metrics = dict(raw.get("final_metrics") or raw.get("mix_metrics") or {})
                        break
                except (OSError, json.JSONDecodeError):
                    continue
        return {
            "schema": "alchemist_run_digest_v1",
            "run_dir": f"./{run_dir.name}",
            "directions": [
                d["name"] for d in (manifest.get("directions") or []) if isinstance(d, dict)
            ],
            "metrics": {
                k: metrics[k] for k in ("mix_score_v2", "lufs", "tp_dbtp", "plr_db") if k in metrics
            },
        }


def _build_copilot_prompt(
    run_dir: Path, manifest: Mapping[str, Any], steering: Mapping[str, Any], next_cmd: str
) -> str:
    preview, telem = _build_preview(steering), _read_telemetry(run_dir, manifest)
    edits: list[str] = []
    if donors := (steering.get("graft") or {}).get("donors") or {}:
        edits.append("graft=" + ",".join(f"{k}:{v}" for k, v in donors.items()))
    for fam, vals in (steering.get("families") or {}).items():
        parts = [
            f"{t}{float(vals.get(k, 0.0)):+.1f}dB"
            for k, t in (
                ("level_db", "lvl"),
                ("low_db", "lo"),
                ("mid_db", "mid"),
                ("high_db", "hi"),
            )
            if abs(float(vals.get(k, 0.0))) >= 0.05
        ]
        if abs((w := float(vals.get("width_pct", 100.0))) - 100.0) >= 1.0:
            parts.append(f"w{w:.0f}%")
        if parts:
            edits.append(f"{fam}:{' '.join(parts)}")
    tgt, notes = (
        steering.get("targets") or {},
        str((steering.get("intent") or {}).get("notes") or "").strip(),
    )

    def _render(nc: int, ec: int, cc: int) -> str:
        pl = {
            "run": f"./{run_dir.name}",
            "metrics": telem.get("metrics") or {},
            "targets": {
                "lufs": tgt.get("lufs"),
                "feel": tgt.get("dynamics_feel"),
                "punch": tgt.get("master_punch"),
                "warmth": tgt.get("master_warmth"),
            },
            "edits": edits[:ec],
            "critiques": preview["critiques"][:cc],
            "votes": preview["votes"],
            "guards": {
                "fx_safe": True,
                "no_harsh_um": bool(
                    (steering.get("guards") or {}).get("avoid_harsher_upper_mids", True)
                ),
            },
            "notes": notes[:nc],
        }
        return f"## Mix Alchemist Co-Pilot Steering\nReview trade-offs (PLR, headroom, masking) before iterating:\n```json\n{json.dumps(pl, separators=(',', ':'))}\n```\nNext: `{next_cmd}`\n"

    for nc, ec, cc in ((360, 12, 12), (180, 8, 8), (80, 4, 4), (0, 2, 2)):
        if len((txt := _render(nc, ec, cc)).encode("utf-8")) <= MAX_PROMPT_BYTES:
            return txt
    return _render(0, 0, 0)[:MAX_PROMPT_BYTES]


def _parse_range(hdr: str, total: int) -> tuple[int, int] | None:
    m = _RANGE_RE.match(hdr.strip())
    if not m or m.groups() == ("", "") or total == 0:
        return None
    s_str, e_str = m.groups()
    start = max(0, total - int(e_str)) if s_str == "" else int(s_str)
    end = (total - 1) if (s_str == "" or e_str == "") else int(e_str)
    return (start, min(end, total - 1)) if (start < total and start <= end) else None


def _make_handler(run_dir: Path) -> type[BaseHTTPRequestHandler]:
    pack_dir = (run_dir / "studio_pack").resolve()
    display_dir = f"./{run_dir.name}"
    next_cmd = f"mix-alchemist iterate {display_dir} --steering {display_dir}/human_steering.json --out {display_dir}_next"

    class StudioHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            _LOG.debug(format, *args)

        def _send_bytes(
            self, status: int, body: bytes, ctype: str, extra: Mapping[str, str] | None = None
        ) -> None:
            self.send_response(status)
            for k, v in _NO_STORE_HEADERS:
                self.send_header(k, v)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, obj: Mapping[str, Any]) -> None:
            self._send_bytes(
                status,
                json.dumps(obj, separators=(",", ":")).encode("utf-8"),
                "application/json; charset=utf-8",
            )

        def do_GET(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            if path in ("/", "/index.html"):
                html_txt = _TEMPLATE_PATH.read_text(encoding="utf-8").replace(
                    "__STUDIO_TITLE__",
                    f"Mix Alchemist Studio — {run_dir.name}".replace("<", "&lt;"),
                )
                self._send_bytes(
                    HTTPStatus.OK, html_txt.encode("utf-8"), "text/html; charset=utf-8"
                )
            elif path == "/api/state":
                manifest = ensure_studio_pack(run_dir)
                sp = run_dir / "human_steering.json"
                steering = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else None
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "run_name": run_dir.name,
                        "run_dir": display_dir,
                        "next_cmd": next_cmd,
                        "manifest": manifest,
                        "telemetry": _read_telemetry(run_dir, manifest),
                        "steering": steering,
                    },
                )
            elif path.startswith("/api/audio/"):
                self._serve_audio(path[len("/api/audio/") :])
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})

        def do_POST(self) -> None:
            path = urllib.parse.urlsplit(self.path).path
            if path == "/api/steering":
                self._handle_post_steering()
            elif path == "/api/copilot-prompt":
                self._handle_post_copilot_prompt()
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})

        def _serve_audio(self, rel_raw: str) -> None:
            rel = urllib.parse.unquote(rel_raw)
            if (
                not rel
                or "\x00" in rel
                or rel.startswith("/")
                or "\\" in rel
                or ".." in Path(rel).parts
            ):
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Forbidden path"})
                return
            try:
                target = (pack_dir / rel).resolve()
            except OSError:
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Invalid path"})
                return
            if not target.is_relative_to(pack_dir):
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Path escapes pack"})
                return
            if not target.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Audio not found"})
                return
            total = target.stat().st_size
            ctype = (
                _AUDIO_MIME.get(target.suffix.lower())
                or mimetypes.guess_type(target.name)[0]
                or "application/octet-stream"
            )
            if rng_hdr := self.headers.get("Range"):
                parsed = _parse_range(rng_hdr, total)
                if parsed is None:
                    self._send_bytes(
                        HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                        b"",
                        ctype,
                        {"Content-Range": f"bytes */{total}"},
                    )
                    return
                start, end = parsed
                with target.open("rb") as fh:
                    fh.seek(start)
                    data = fh.read(end - start + 1)
                self._send_bytes(
                    HTTPStatus.PARTIAL_CONTENT,
                    data,
                    ctype,
                    {"Accept-Ranges": "bytes", "Content-Range": f"bytes {start}-{end}/{total}"},
                )
                return
            self._send_bytes(HTTPStatus.OK, target.read_bytes(), ctype, {"Accept-Ranges": "bytes"})

        def _read_json_body(self) -> dict[str, Any]:
            cl = int(self.headers.get("Content-Length") or "0")
            if cl < 0 or cl > MAX_REQUEST_BYTES:
                raise ValueError("Request body exceeds size limit")
            obj = json.loads((self.rfile.read(cl) if cl > 0 else b"{}").decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("JSON body must be an object")
            return obj

        def _handle_post_steering(self) -> None:
            try:
                doc, preview = _validate_and_preview(self._read_json_body())
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return
            doc["source_run_dir"], doc["created_at"] = display_dir, _utc_iso()
            hist = run_dir / "steering_history" / f"steering_{_utc_stamp()}.json"
            _atomic_write_json(run_dir / "human_steering.json", doc)
            _atomic_write_json(hist, doc)
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "path": f"{display_dir}/human_steering.json",
                    "history_path": f"{display_dir}/steering_history/{hist.name}",
                    "compiled_preview": preview,
                    "next_cmd": next_cmd,
                    "steering": doc,
                },
            )

        def _handle_post_copilot_prompt(self) -> None:
            try:
                body = self._read_json_body()
                raw = body.get("steering") if "steering" in body else body
                sp = run_dir / "human_steering.json"
                if not raw and sp.is_file():
                    raw = json.loads(sp.read_text(encoding="utf-8"))
                doc, _ = _validate_and_preview(raw if isinstance(raw, Mapping) else {})
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return
            prompt = _build_copilot_prompt(run_dir, ensure_studio_pack(run_dir), doc, next_cmd)
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "prompt": prompt,
                    "bytes": len(prompt.encode("utf-8")),
                    "next_cmd": next_cmd,
                },
            )

    return StudioHandler


def _try_bind_server(
    host: str, port: int, handler_cls: type[BaseHTTPRequestHandler]
) -> ThreadingHTTPServer | None:
    try:
        return ThreadingHTTPServer((host, port), handler_cls)
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            return None
        raise


def create_studio_server(
    run_dir: str | Path, *, host: str = "127.0.0.1", port: int = 8770, max_port_tries: int = 25
) -> ThreadingHTTPServer:
    """Create a bound `ThreadingHTTPServer` for `<run_dir>` with port auto-increment."""
    rdir = Path(run_dir).expanduser().resolve()
    if not rdir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {rdir}")
    handler_cls = _make_handler(rdir)
    if port == 0:
        return ThreadingHTTPServer((host, 0), handler_cls)
    for offset in range(max(1, max_port_tries)):
        srv = _try_bind_server(host, port + offset, handler_cls)
        if srv is not None:
            return srv
    raise OSError(f"No free port found in range {port}..{port + max_port_tries - 1}")


def run_studio_server(
    run_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8770,
    open_browser: bool = True,
    refresh_stems: bool = False,
) -> int:
    """Ensure Studio Pack exists, launch HTTP server, and block until interrupted."""
    rdir = Path(run_dir).expanduser().resolve()
    ensure_studio_pack(rdir, refresh=refresh_stems)
    srv = create_studio_server(rdir, host=host, port=port)
    url = f"http://{srv.server_address[0]}:{srv.server_address[1]}/"
    print(f"Mix Alchemist Studio listening at {url} (run: ./{rdir.name})")
    if open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0
