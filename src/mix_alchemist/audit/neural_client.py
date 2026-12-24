#!/usr/bin/env python3
"""Lightweight zero-PyTorch-import client for the persistent neural_daemon.

Transparently routes scoring calls over the local Unix-domain socket when
`neural_daemon.py` is alive (eliminating ~15s PyTorch cold-loads and sharing
one MPS model instance), OR falls back safely to direct local scoring wrapped in
exclusive `fcntl.flock(/tmp/alchemist_neural_scorer.lock)`.
"""

from __future__ import annotations

import atexit
import contextlib
import fcntl
import http.client
import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

NEURAL_PROFILES = ("auto", "full", "dsp-only")
WORKER_MODULE = "mix_alchemist.audit.neural_worker"


def get_runtime_dir() -> Path:
    """Return per-user XDG runtime dir (mode 0700) for neural worker socket/PID/lock."""
    xdg = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    base = Path(xdg) if xdg else (Path.home() / ".cache" / "mix_alchemist" / "runtime")
    base.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(base, 0o700)
    return base


def _uid_tag() -> str:
    return f"u{getattr(os, 'getuid', lambda: 0)()}"


def _sibling_path(socket_path: str | Path, suffix: str) -> Path:
    p = Path(socket_path).expanduser()
    return p.with_suffix(suffix) if p.suffix == ".sock" else Path(f"{p}{suffix}")


def _default_socket_path() -> str:
    override = os.environ.get("ALCHEMIST_NEURAL_SOCKET", "").strip()
    if override:
        return override
    name = f"neural_worker_{_uid_tag()}_v1.sock"
    candidate = str(get_runtime_dir() / name)
    if len(candidate.encode("utf-8")) < 100:
        return candidate
    import tempfile

    short_dir = Path(tempfile.gettempdir()) / f"ma_nw_{_uid_tag()}"
    short_dir.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(short_dir, 0o700)
    return str(short_dir / name)


DEFAULT_SOCKET = _default_socket_path()
VENV_PY = sys.executable
DAEMON_SCRIPT = Path(__file__).resolve().parent / "neural_worker.py"
DEFAULT_LOCK_PATH = str(_sibling_path(DEFAULT_SOCKET, ".lock"))
DEFAULT_PID_PATH = str(_sibling_path(DEFAULT_SOCKET, ".pid"))
DEFAULT_LOG_PATH = str(_sibling_path(DEFAULT_SOCKET, ".log"))

_FALLBACK_HUB: Any = None


class NeuralWorkerUnavailableError(RuntimeError):
    """Raised when neural scoring is required (`full` or active `auto`) but unavailable."""


def has_neural_extras() -> bool:
    """Return True if optional `audiobox_aesthetics` neural extra is importable."""
    return importlib.util.find_spec("audiobox_aesthetics") is not None


def resolve_neural_profile(
    profile: str = "auto",
    *,
    socket_path: str | Path = DEFAULT_SOCKET,
) -> tuple[str, str]:
    """Resolve ``auto|full|dsp-only`` to ``(mode, status)`` without silent fallback.

    Returns ``("skip", status)`` or ``("require", status)``.
    Raises ``NeuralWorkerUnavailableError`` when ``profile == "full"`` and neither
    a live daemon nor optional neural extras are available.
    """
    prof = str(profile or "auto").strip().lower()
    if prof not in NEURAL_PROFILES:
        raise ValueError(f"Invalid neural_profile {profile!r}; expected one of {NEURAL_PROFILES}")
    if prof == "dsp-only":
        return "skip", "skipped_by_profile"
    if is_daemon_alive(socket_path, timeout=1.5):
        info = health_check(socket_path, timeout=1.5) or {}
        return "require", ("active_daemon_mock" if info.get("mock") else "active_daemon")
    if has_neural_extras():
        return "require", "ready"
    if prof == "full":
        raise NeuralWorkerUnavailableError(
            "Neural scoring required (--profile full), but no neural worker is running and "
            "optional extras are missing. Install with: uv pip install 'mix-alchemist[neural]' "
            "or rerun with --profile dsp-only."
        )
    return "skip", "unavailable_missing_extras"


class _UnixHTTPConnection(http.client.HTTPConnection):
    """HTTP/1.1 client connection over a local AF_UNIX stream socket."""

    def __init__(self, socket_path: str | Path, timeout: float = 600.0):
        super().__init__("localhost", timeout=timeout)
        self._unix_socket_path = str(Path(socket_path).expanduser())

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._unix_socket_path)
        self.sock = sock


def _request_json(
    method: str,
    route: str,
    payload: dict[str, Any] | None = None,
    *,
    socket_path: str | Path = DEFAULT_SOCKET,
    timeout: float = 600.0,
) -> dict[str, Any]:
    conn = _UnixHTTPConnection(socket_path, timeout=timeout)
    try:
        headers = {"Connection": "close"}
        body: bytes | None = None
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
        conn.request(method, route, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        data = json.loads(raw) if raw else {}
        if resp.status >= 400:
            raise RuntimeError(
                f"neural_daemon {method} {route} -> HTTP {resp.status}: {data.get('error', raw)}"
            )
        return data
    finally:
        conn.close()


def health_check(
    socket_path: str | Path = DEFAULT_SOCKET, *, timeout: float = 2.0
) -> dict[str, Any] | None:
    """Return daemon /health JSON dict if reachable and healthy, else None."""
    sp = str(Path(socket_path).expanduser())
    if not os.path.exists(sp):
        return None
    try:
        res = _request_json("GET", "/health", socket_path=sp, timeout=timeout)
        return res if res.get("status") == "ok" else None
    except Exception:
        return None


def is_daemon_alive(socket_path: str | Path = DEFAULT_SOCKET, *, timeout: float = 2.0) -> bool:
    """Return True if neural_daemon is listening and healthy on socket_path."""
    return health_check(socket_path, timeout=timeout) is not None


def has_capability(
    cap: str, socket_path: str | Path = DEFAULT_SOCKET, *, timeout: float = 2.0
) -> bool:
    """Return True if neural_daemon is healthy and advertises `cap`."""
    info = health_check(socket_path, timeout=timeout)
    if not info:
        return False
    caps = info.get("capabilities")
    return isinstance(caps, list) and cap in caps


def ensure_daemon_running(
    socket_path: str | Path = DEFAULT_SOCKET,
    *,
    idle_timeout_s: float = 900.0,
    mock: bool = False,
    device: str | None = None,
    wait_s: float = 15.0,
    log_path: str | Path | None = None,
) -> bool:
    """Ensure bundled neural_worker is running on socket_path; spawn detached with flock guard."""
    sp = str(Path(socket_path).expanduser())
    if is_daemon_alive(sp):
        return True

    lock_file = _sibling_path(sp, ".lock")
    pid_file = _sibling_path(sp, ".pid")
    eff_log = Path(log_path).expanduser() if log_path is not None else _sibling_path(sp, ".log")
    Path(sp).parent.mkdir(parents=True, exist_ok=True)
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    eff_log.parent.mkdir(parents=True, exist_ok=True)

    deadline = time.monotonic() + max(0.5, float(wait_s))
    with open(lock_file, "a+", encoding="utf-8") as lock_fh:
        locked = False
        while time.monotonic() < deadline:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except BlockingIOError:
                if is_daemon_alive(sp, timeout=0.5):
                    return True
                time.sleep(0.05)
        if not locked:
            return is_daemon_alive(sp, timeout=1.0)
        try:
            if is_daemon_alive(sp, timeout=1.0):
                return True
            cmd = [
                sys.executable,
                "-m",
                WORKER_MODULE,
                "--socket",
                sp,
                "--idle-timeout-s",
                str(idle_timeout_s),
                "--pid-file",
                str(pid_file),
            ]
            if mock:
                cmd.append("--mock")
            if device:
                cmd.extend(["--device", device])

            with open(eff_log, "a", encoding="utf-8") as log_f:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    env=dict(os.environ),
                    start_new_session=True,
                    close_fds=True,
                )

            while time.monotonic() < deadline:
                if is_daemon_alive(sp, timeout=1.0):
                    return True
                if proc.poll() is not None:
                    return False
                time.sleep(0.05)
            return False
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def shutdown_daemon(socket_path: str | Path = DEFAULT_SOCKET, *, wait_gone_s: float = 5.0) -> bool:
    """Ask a running daemon to shut down cleanly and wait until socket closes."""
    sp = str(Path(socket_path).expanduser())
    if not is_daemon_alive(sp, timeout=1.5):
        return False
    with contextlib.suppress(Exception):
        _request_json("POST", "/shutdown", {}, socket_path=sp, timeout=5.0)
    deadline = time.monotonic() + wait_gone_s
    while time.monotonic() < deadline:
        if not os.path.exists(sp) and not is_daemon_alive(sp, timeout=0.5):
            return True
        time.sleep(0.05)
    return not is_daemon_alive(sp, timeout=0.5)


def _get_fallback_hub() -> Any:
    global _FALLBACK_HUB
    if _FALLBACK_HUB is None:
        try:
            from mix_alchemist.audit.neural_worker import NeuralWorkerHub
        except ImportError as exc:
            raise NeuralWorkerUnavailableError(
                "Bundled neural worker unavailable. Install with: "
                "uv pip install 'mix-alchemist[neural]' or rerun with --profile dsp-only."
            ) from exc

        _FALLBACK_HUB = NeuralWorkerHub(mock=False)
        atexit.register(_FALLBACK_HUB.shutdown)
    return _FALLBACK_HUB


def _call_or_fallback(
    route: str,
    payload: dict[str, Any],
    fallback_method: str,
    *,
    socket_path: str | Path = DEFAULT_SOCKET,
    auto_start: bool = False,
    timeout: float = 600.0,
) -> dict[str, Any]:
    if auto_start:
        ensure_daemon_running(socket_path)
    if is_daemon_alive(socket_path):
        return _request_json("POST", route, payload, socket_path=socket_path, timeout=timeout)
    hub = _get_fallback_hub()
    return getattr(hub, fallback_method)(payload)


def score_audiobox_batch(
    paths: list[str | Path] | None = None,
    *,
    items: list[dict[str, Any]] | None = None,
    wav_path: str | Path | None = None,
    sections: list[dict[str, Any]] | None = None,
    normalize_lufs: float | None = -14.0,
    window_s: float = 10.0,
    socket_path: str | Path = DEFAULT_SOCKET,
    auto_start: bool = False,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Score a batch of WAV paths or section slices with AudioBox-Aesthetics."""
    payload: dict[str, Any] = {"normalize_lufs": normalize_lufs, "window_s": window_s}
    if items is not None:
        payload["items"] = items
    elif wav_path is not None and sections is not None:
        payload["wav_path"] = str(wav_path)
        payload["sections"] = sections
    elif paths is not None:
        payload["paths"] = [str(p) for p in paths]
    else:
        raise ValueError("Provide paths, items, or wav_path+sections")
    return _call_or_fallback(
        "/audiobox_batch",
        payload,
        "score_audiobox_batch",
        socket_path=socket_path,
        auto_start=auto_start,
        timeout=timeout,
    )


def score_rating_v2(
    path: str | Path,
    *,
    section_type: str = "climax",
    label: str | None = None,
    renders_dir: str | Path | None = None,
    slice_start: float | None = None,
    slice_dur: float | None = None,
    ablation: str = "full",
    song_stems: Any = None,
    multi_section: bool = False,
    sections: list[tuple[str, float, float, str]] | None = None,
    sections_json: str | Path | None = None,
    socket_path: str | Path = DEFAULT_SOCKET,
    auto_start: bool = False,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Score a WAV/renders_dir (or multi-section full WAV) with RatingV2Engine."""
    payload: dict[str, Any] = {
        "path": str(path),
        "section_type": section_type,
        "label": label,
        "renders_dir": str(renders_dir) if renders_dir is not None else None,
        "slice_start": slice_start,
        "slice_dur": slice_dur,
        "ablation": ablation,
        "song_stems": str(song_stems) if isinstance(song_stems, Path) else song_stems,
        "multi_section": multi_section,
        "sections": [list(s) for s in sections] if sections is not None else None,
        "sections_json": str(sections_json) if sections_json is not None else None,
    }
    return _call_or_fallback(
        "/rating_v2",
        payload,
        "score_rating_v2",
        socket_path=socket_path,
        auto_start=auto_start,
        timeout=timeout,
    )


def score_ml(
    path: str | Path,
    *,
    slice_start_s: float | None = None,
    slice_dur_s: float | None = None,
    include_ig: bool = True,
    include_refs: bool = True,
    ref_hb_slice_start: float = 630.0,
    ref_hb_slice_dur: float = 30.0,
    label: str | None = None,
    socket_path: str | Path = DEFAULT_SOCKET,
    auto_start: bool = False,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Score a WAV with bt_verifier_v6 + perceptual DSP + Multi-Era Reference Scorer."""
    payload: dict[str, Any] = {
        "path": str(path),
        "slice_start_s": slice_start_s,
        "slice_dur_s": slice_dur_s,
        "include_ig": include_ig,
        "include_refs": include_refs,
        "ref_hb_slice_start": ref_hb_slice_start,
        "ref_hb_slice_dur": ref_hb_slice_dur,
        "label": label,
    }
    return _call_or_fallback(
        "/ml_score",
        payload,
        "score_ml",
        socket_path=socket_path,
        auto_start=auto_start,
        timeout=timeout,
    )


def score_demucs_sections(
    paths: list[str | Path] | None = None,
    *,
    items: list[dict[str, Any]] | None = None,
    full_wav: str | Path | None = None,
    sections: list[dict[str, Any]] | None = None,
    section_ids: list[str] | set[str] | None = None,
    socket_path: str | Path = DEFAULT_SOCKET,
    auto_start: bool = False,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Run htdemucs_6s stem separation and return LUFS + relative stem levels."""
    payload: dict[str, Any] = {}
    if items is not None:
        payload["items"] = items
    elif full_wav is not None:
        payload["full_wav"] = str(full_wav)
        if sections is not None:
            payload["sections"] = sections
        if section_ids is not None:
            payload["section_ids"] = sorted(section_ids)
    elif paths is not None:
        payload["paths"] = [str(p) for p in paths]
    else:
        raise ValueError("Provide paths, items, or full_wav")
    return _call_or_fallback(
        "/demucs_stems",
        payload,
        "score_demucs_stems",
        socket_path=socket_path,
        auto_start=auto_start,
        timeout=timeout,
    )


def _normalize_client_entries(
    payload: dict[str, Any], default_stp: str = "climax", default_abl: str = "full"
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if "items" in payload and isinstance(payload["items"], list):
        for it in payload["items"]:
            p = str(it["path"])
            key = str(it.get("id") or p)
            st = it.get("start_s", it.get("slice_start", it.get("slice_start_s")))
            du = it.get("dur_s", it.get("slice_dur", it.get("slice_dur_s")))
            entries.append(
                {
                    "id": key,
                    "path": p,
                    "start_s": float(st) if st is not None else None,
                    "dur_s": float(du) if du is not None else None,
                    "section_type": str(it.get("section_type", default_stp)),
                    "label": it.get("label") or key,
                    "ablation": str(it.get("ablation", default_abl)),
                    "include_ml_ig": it.get("include_ml_ig"),
                    "include_ml_refs": it.get("include_ml_refs"),
                }
            )
    elif "wav_path" in payload and isinstance(payload.get("sections"), list):
        wp = str(payload["wav_path"])
        for sec in payload["sections"]:
            if isinstance(sec, (list, tuple)):
                key = str(sec[0])
                st_s = float(sec[1])
                du_s = float(sec[2])
                stp = str(sec[3]) if len(sec) > 3 else default_stp
                lbl = key
            else:
                key = str(sec.get("id") or sec.get("name"))
                st_s = float(sec["start_s"] if "start_s" in sec else sec["rel_start_s"])
                du_s = float(sec["dur_s"])
                stp = str(sec.get("section_type", default_stp))
                lbl = str(sec.get("label") or key)
            entries.append(
                {
                    "id": key,
                    "path": wp,
                    "start_s": st_s,
                    "dur_s": du_s,
                    "section_type": stp,
                    "label": lbl,
                    "ablation": default_abl,
                    "include_ml_ig": sec.get("include_ml_ig") if isinstance(sec, dict) else None,
                    "include_ml_refs": sec.get("include_ml_refs")
                    if isinstance(sec, dict)
                    else None,
                }
            )
    elif "paths" in payload and isinstance(payload["paths"], list):
        for p in payload["paths"]:
            ps = str(p)
            entries.append(
                {
                    "id": ps,
                    "path": ps,
                    "start_s": None,
                    "dur_s": None,
                    "section_type": default_stp,
                    "label": Path(ps).stem,
                    "ablation": default_abl,
                    "include_ml_ig": None,
                    "include_ml_refs": None,
                }
            )
    return entries


def score_rating_v2_batch(
    items: list[dict[str, Any]] | None = None,
    *,
    wav_path: str | Path | None = None,
    sections: list[Any] | None = None,
    paths: list[str | Path] | None = None,
    section_type: str = "climax",
    ablation: str = "full",
    label: str | None = None,
    multi_section_summary: bool = False,
    sections_json: str | Path | None = None,
    socket_path: str | Path = DEFAULT_SOCKET,
    auto_start: bool = False,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Batch-score WAVs or sections with RatingV2Engine (parallel CPU + batched MPS)."""
    payload: dict[str, Any] = {
        "section_type": section_type,
        "ablation": ablation,
        "label": label,
        "multi_section_summary": multi_section_summary,
        "sections_json": str(sections_json) if sections_json is not None else None,
    }
    if items is not None:
        payload["items"] = items
    elif wav_path is not None and sections is not None:
        payload["wav_path"] = str(wav_path)
        payload["sections"] = [list(s) if isinstance(s, tuple) else s for s in sections]
    elif paths is not None:
        payload["paths"] = [str(p) for p in paths]
    else:
        raise ValueError("Provide items, paths, or wav_path+sections")

    if auto_start:
        ensure_daemon_running(socket_path)
    health = health_check(socket_path)
    if health and "rating_v2_batch" in (health.get("capabilities") or []):
        return _request_json(
            "POST", "/rating_v2_batch", payload, socket_path=socket_path, timeout=timeout
        )

    if health:
        # Backwards-compatible fallback to an older running daemon without /rating_v2_batch
        t0 = time.perf_counter()
        entries = _normalize_client_entries(payload, default_stp=section_type, default_abl=ablation)
        results: list[dict[str, Any]] = []
        by_id: dict[str, dict[str, Any]] = {}
        for it in entries:
            r = score_rating_v2(
                it["path"],
                section_type=it["section_type"],
                label=it["label"],
                slice_start=it["start_s"],
                slice_dur=it["dur_s"],
                ablation=it["ablation"],
                socket_path=socket_path,
                timeout=timeout,
            )
            r["id"] = it["id"]
            results.append(r)
            by_id[it["id"]] = r
        out: dict[str, Any] = {
            "results": results,
            "by_id": by_id,
            "count": len(results),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "mock": bool(health.get("mock", False)),
        }
        if multi_section_summary:
            try:
                from mix_alchemist.audit.neural_daemon import _build_multi_section_summary
            except ImportError as exc:
                raise ImportError(
                    "Optional module 'mix_alchemist.audit.neural_daemon' is required for multi_section_summary."
                ) from exc

            first_p = entries[0]["path"] if entries else ""
            out["multi_section"] = _build_multi_section_summary(
                [
                    (
                        it["id"],
                        float(it["start_s"] or 0.0),
                        float(it["dur_s"] or 30.0),
                        it["section_type"],
                        by_id[it["id"]],
                    )
                    for it in entries
                ],
                label=str(label or Path(first_p).stem),
                file_path=str(Path(first_p).expanduser()),
                ablation=ablation,
            )
        return out

    return _get_fallback_hub().score_rating_v2_batch(payload)


def score_combined(
    items: list[dict[str, Any]] | None = None,
    *,
    wav_path: str | Path | None = None,
    sections: list[Any] | None = None,
    paths: list[str | Path] | None = None,
    include_audiobox: bool = True,
    include_rating_v2: bool = True,
    include_ml: bool = True,
    include_ml_refs: bool = True,
    include_ml_ig: bool | list[str] = False,
    ml_ids: list[str] | None = None,
    demucs_ids: list[str] | None = None,
    normalize_lufs: float | None = -14.0,
    window_s: float = 10.0,
    section_type: str = "climax",
    ablation: str = "full",
    label: str | None = None,
    multi_section_summary: bool = False,
    sections_json: str | Path | None = None,
    socket_path: str | Path = DEFAULT_SOCKET,
    auto_start: bool = False,
    timeout: float = 900.0,
) -> dict[str, Any]:
    """Run unified AudioBox + RatingV2 + MLScorer (+ optional Demucs) in a single pass."""
    payload: dict[str, Any] = {
        "include_audiobox": include_audiobox,
        "include_rating_v2": include_rating_v2,
        "include_ml": include_ml,
        "include_ml_refs": include_ml_refs,
        "include_ml_ig": include_ml_ig,
        "ml_ids": ml_ids,
        "demucs_ids": demucs_ids,
        "normalize_lufs": normalize_lufs,
        "window_s": window_s,
        "section_type": section_type,
        "ablation": ablation,
        "label": label,
        "multi_section_summary": multi_section_summary,
        "sections_json": str(sections_json) if sections_json is not None else None,
    }
    if items is not None:
        payload["items"] = items
    elif wav_path is not None and sections is not None:
        payload["wav_path"] = str(wav_path)
        payload["sections"] = [list(s) if isinstance(s, tuple) else s for s in sections]
    elif paths is not None:
        payload["paths"] = [str(p) for p in paths]
    else:
        raise ValueError("Provide items, paths, or wav_path+sections")

    if auto_start:
        ensure_daemon_running(socket_path)
    health = health_check(socket_path)
    if health and "score_combined" in (health.get("capabilities") or []):
        return _request_json(
            "POST", "/score_combined", payload, socket_path=socket_path, timeout=timeout
        )

    if health:
        # Backwards-compatible fallback to older daemon endpoints without /score_combined
        t0 = time.perf_counter()
        entries = _normalize_client_entries(payload, default_stp=section_type, default_abl=ablation)
        ml_id_set = {str(x) for x in ml_ids} if ml_ids is not None else {it["id"] for it in entries}
        demucs_id_set = {str(x) for x in demucs_ids} if demucs_ids else set()

        ab_by_id: dict[str, dict[str, float]] = {}
        if include_audiobox and entries:
            ab_items = [
                {"id": it["id"], "path": it["path"], "start_s": it["start_s"], "dur_s": it["dur_s"]}
                for it in entries
            ]
            ab_by_id = score_audiobox_batch(
                items=ab_items,
                normalize_lufs=normalize_lufs,
                window_s=window_s,
                socket_path=socket_path,
                timeout=timeout,
            ).get("by_path", {})

        rv2_by_id: dict[str, dict[str, Any]] = {}
        if include_rating_v2:
            for it in entries:
                rv2_by_id[it["id"]] = score_rating_v2(
                    it["path"],
                    section_type=it["section_type"],
                    label=it["label"],
                    slice_start=it["start_s"],
                    slice_dur=it["dur_s"],
                    ablation=it["ablation"],
                    socket_path=socket_path,
                    timeout=timeout,
                )

        ml_by_id: dict[str, dict[str, Any]] = {}
        if include_ml:
            for it in entries:
                if it["id"] not in ml_id_set:
                    continue
                ig_flag = (
                    bool(it["include_ml_ig"])
                    if it.get("include_ml_ig") is not None
                    else (
                        it["id"] in set(include_ml_ig)
                        if isinstance(include_ml_ig, list)
                        else bool(include_ml_ig)
                    )
                )
                refs_flag = (
                    bool(it["include_ml_refs"])
                    if it.get("include_ml_refs") is not None
                    else include_ml_refs
                )
                ml_by_id[it["id"]] = score_ml(
                    it["path"],
                    slice_start_s=it["start_s"],
                    slice_dur_s=it["dur_s"],
                    include_ig=ig_flag,
                    include_refs=refs_flag,
                    label=it["label"],
                    socket_path=socket_path,
                    timeout=timeout,
                )

        demucs_results: dict[str, dict[str, float]] = {}
        if demucs_id_set:
            dm_items = [
                {"id": it["id"], "path": it["path"], "start_s": it["start_s"], "dur_s": it["dur_s"]}
                for it in entries
                if it["id"] in demucs_id_set
            ]
            if dm_items:
                demucs_results = score_demucs_sections(
                    items=dm_items, socket_path=socket_path, timeout=timeout
                ).get("results", {})

        results: list[dict[str, Any]] = []
        by_id: dict[str, dict[str, Any]] = {}
        for it in entries:
            key = it["id"]
            rec: dict[str, Any] = {"id": key, "path": it["path"]}
            if include_audiobox:
                rec["audiobox"] = ab_by_id[key]
            if include_rating_v2:
                rec["rating_v2"] = rv2_by_id[key]
            if include_ml and key in ml_by_id:
                rec["ml"] = ml_by_id[key]
            results.append(rec)
            by_id[key] = rec

        out: dict[str, Any] = {
            "results": results,
            "by_id": by_id,
            "audiobox_by_id": ab_by_id,
            "rating_v2_by_id": rv2_by_id,
            "ml_by_id": ml_by_id,
            "demucs_results": demucs_results,
            "count": len(results),
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "mock": bool(health.get("mock", False)),
        }
        if multi_section_summary and include_rating_v2:
            try:
                from mix_alchemist.audit.neural_daemon import _build_multi_section_summary
            except ImportError as exc:
                raise ImportError(
                    "Optional module 'mix_alchemist.audit.neural_daemon' is required for multi_section_summary."
                ) from exc

            first_p = entries[0]["path"] if entries else ""
            out["multi_section"] = _build_multi_section_summary(
                [
                    (
                        it["id"],
                        float(it["start_s"] or 0.0),
                        float(it["dur_s"] or 30.0),
                        it["section_type"],
                        rv2_by_id[it["id"]],
                    )
                    for it in entries
                ],
                label=str(label or Path(first_p).stem),
                file_path=str(Path(first_p).expanduser()),
                ablation=ablation,
            )
        return out

    return _get_fallback_hub().score_combined(payload)


def _ensure_stereo_f32_client(arr: Any) -> Any:
    import numpy as np

    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    elif x.ndim == 2 and x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    elif x.ndim == 2 and x.shape[1] > 2:
        x = x[:, :2]
    return np.ascontiguousarray(x, dtype=np.float32)


def _fallback_old_daemon_fast_embeddings(
    wav_items: list[dict[str, Any]],
    *,
    include_audiobox: bool,
    normalize_lufs: float | None,
    window_s: float,
    socket_path: str | Path,
    timeout: float,
    mock: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ab_by_id = (
        score_audiobox_batch(
            items=wav_items,
            normalize_lufs=normalize_lufs,
            window_s=window_s,
            socket_path=socket_path,
            auto_start=False,
            timeout=timeout,
        ).get("by_path", {})
        if (include_audiobox and wav_items)
        else {}
    )
    results: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for it in wav_items:
        key = str(it.get("id") or it["path"])
        ab = ab_by_id.get(key)
        rec = {
            "id": key,
            "audiobox_pq": ab["PQ"] if ab else None,
            "audiobox_ce": ab["CE"] if ab else None,
            "audiobox": ab,
            "afx_rep_mid": None,
            "afx_rep_side": None,
            "dac_latent_mean": None,
            "fx_enc_vec": None,
        }
        results.append(rec)
        by_id[key] = rec
    elapsed = time.perf_counter() - t0
    return {
        "results": results,
        "by_id": by_id,
        "count": len(results),
        "elapsed_s": round(elapsed, 4),
        "ms_per_item": round(1000.0 * elapsed / max(1, len(results)), 2),
        "used_shm": False,
        "fallback_old_daemon": True,
        "mock": mock,
    }


def score_fast_embeddings(
    items: list[dict[str, Any]] | None = None,
    *,
    arrays_by_id: dict[str, Any] | None = None,
    paths: list[str | Path] | None = None,
    sr: int = 44100,
    include_afx: bool = True,
    include_dac: bool = True,
    include_audiobox: bool = True,
    include_fx_enc: bool = False,
    normalize_lufs: float | None = -14.0,
    window_s: float = 10.0,
    batch_size: int = 8,
    use_shm: bool = True,
    socket_path: str | Path = DEFAULT_SOCKET,
    auto_start: bool = False,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Single-pass batched MPS fp32 neural embeddings (AFx-Rep M/S + DAC-44k + AudioBox + optional Fx-Encoder++).

    When `arrays_by_id` is passed with `use_shm=True`, packs all stereo float32 arrays into ONE
    POSIX SharedMemory block (cleaned up in `try/finally`) for zero temp WAV disk I/O.
    """
    if auto_start:
        ensure_daemon_running(socket_path)
    health = health_check(socket_path)
    has_fast = bool(health and "fast_embeddings_shm" in (health.get("capabilities") or []))

    base_payload: dict[str, Any] = {
        "include_afx": bool(include_afx),
        "include_dac": bool(include_dac),
        "include_audiobox": bool(include_audiobox),
        "include_fx_enc": bool(include_fx_enc),
        "normalize_lufs": normalize_lufs,
        "window_s": float(window_s),
        "batch_size": min(8, max(1, int(batch_size))),
    }

    if arrays_by_id is not None:
        if not arrays_by_id:
            return {
                "results": [],
                "by_id": {},
                "count": 0,
                "elapsed_s": 0.0,
                "ms_per_item": 0.0,
                "used_shm": False,
                "mock": bool(health.get("mock", False)) if health else False,
            }

        if use_shm and (has_fast or health is None):
            from multiprocessing import shared_memory

            prepared: list[tuple[str, Any, int]] = []
            offset = 0
            for wid, raw_arr in arrays_by_id.items():
                arr = _ensure_stereo_f32_client(raw_arr)
                prepared.append((str(wid), arr, offset))
                offset += ((arr.nbytes + 7) // 8) * 8

            shm = shared_memory.SharedMemory(create=True, size=max(8, offset))
            try:
                shm_items: list[dict[str, Any]] = []
                assert shm.buf is not None
                for wid, arr, off in prepared:
                    raw_bytes = arr.tobytes()
                    shm.buf[off : off + len(raw_bytes)] = raw_bytes
                    shm_items.append(
                        {
                            "id": wid,
                            "offset_bytes": off,
                            "shape": [int(arr.shape[0]), int(arr.shape[1])],
                            "dtype": "float32",
                        }
                    )
                payload = {
                    **base_payload,
                    "shm": {"name": shm.name, "sr": int(sr), "items": shm_items},
                }
                if has_fast:
                    return _request_json(
                        "POST",
                        "/score_fast_embeddings",
                        payload,
                        socket_path=socket_path,
                        timeout=timeout,
                    )
                return _get_fallback_hub().score_fast_embeddings(payload)
            finally:
                try:
                    shm.close()
                finally:
                    with contextlib.suppress(FileNotFoundError):
                        shm.unlink()

        import tempfile

        import soundfile as sf

        with tempfile.TemporaryDirectory(prefix="nc_fast_") as td:
            wav_items: list[dict[str, Any]] = []
            for idx, (wid, raw_arr) in enumerate(arrays_by_id.items()):
                arr = _ensure_stereo_f32_client(raw_arr)
                wp = Path(td) / f"item_{idx:04d}.wav"
                sf.write(str(wp), arr, int(sr), subtype="FLOAT")
                wav_items.append({"id": str(wid), "path": str(wp)})
            if has_fast:
                return _request_json(
                    "POST",
                    "/score_fast_embeddings",
                    {**base_payload, "items": wav_items},
                    socket_path=socket_path,
                    timeout=timeout,
                )
            if health is not None:
                return _fallback_old_daemon_fast_embeddings(
                    wav_items,
                    include_audiobox=include_audiobox,
                    normalize_lufs=normalize_lufs,
                    window_s=window_s,
                    socket_path=socket_path,
                    timeout=timeout,
                    mock=bool(health.get("mock", False)),
                )
            return _get_fallback_hub().score_fast_embeddings({**base_payload, "items": wav_items})

    payload = dict(base_payload)
    if items is not None:
        payload["items"] = items
        wav_items = items
    elif paths is not None:
        payload["paths"] = [str(p) for p in paths]
        wav_items = [{"id": str(p), "path": str(p)} for p in paths]
    else:
        raise ValueError("Provide arrays_by_id, items, or paths")

    if has_fast:
        return _request_json(
            "POST", "/score_fast_embeddings", payload, socket_path=socket_path, timeout=timeout
        )
    if health is not None:
        return _fallback_old_daemon_fast_embeddings(
            wav_items,
            include_audiobox=include_audiobox,
            normalize_lufs=normalize_lufs,
            window_s=window_s,
            socket_path=socket_path,
            timeout=timeout,
            mock=bool(health.get("mock", False)),
        )
    return _get_fallback_hub().score_fast_embeddings(payload)


def score_demucs_profiles(
    items: list[dict[str, Any]] | None = None,
    *,
    arrays_by_id: dict[str, Any] | None = None,
    sr: int = 44100,
    socket_path: str | Path = DEFAULT_SOCKET,
    auto_start: bool = False,
    allow_local_fallback: bool = False,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Extract compact per-stem HTDemucs DNA profiles via daemon `/score_demucs_profiles` (0 WAV storage)."""
    if auto_start:
        ensure_daemon_running(socket_path)
    health = health_check(socket_path)
    has_cap = bool(health and "demucs_profiles" in (health.get("capabilities") or []))
    if not has_cap and not allow_local_fallback:
        return {
            "available": False,
            "profiles": {},
            "count": 0,
            "reason": "daemon_no_demucs_profiles",
        }
    if arrays_by_id is not None:
        if not arrays_by_id:
            return {"available": True, "profiles": {}, "count": 0}
        from multiprocessing import shared_memory

        prepared, offset = [], 0
        for wid, raw_arr in arrays_by_id.items():
            arr = _ensure_stereo_f32_client(raw_arr)
            prepared.append((str(wid), arr, offset))
            offset += ((arr.nbytes + 7) // 8) * 8
        shm = shared_memory.SharedMemory(create=True, size=max(8, offset))
        try:
            shm_items = []
            assert shm.buf is not None
            for wid, arr, off in prepared:
                raw_bytes = arr.tobytes()
                shm.buf[off : off + len(raw_bytes)] = raw_bytes
                shm_items.append(
                    {
                        "id": wid,
                        "offset_bytes": off,
                        "shape": [int(arr.shape[0]), int(arr.shape[1])],
                        "dtype": "float32",
                    }
                )
            payload = {"sr": int(sr), "shm": {"name": shm.name, "sr": int(sr), "items": shm_items}}
            if has_cap:
                return _request_json(
                    "POST",
                    "/score_demucs_profiles",
                    payload,
                    socket_path=socket_path,
                    timeout=timeout,
                )
            return _get_fallback_hub().score_demucs_profiles(payload)
        finally:
            try:
                shm.close()
            finally:
                with contextlib.suppress(FileNotFoundError):
                    shm.unlink()
    if not items:
        return {"available": False, "profiles": {}, "count": 0}
    payload = {"sr": int(sr), "items": items}
    if has_cap:
        return _request_json(
            "POST", "/score_demucs_profiles", payload, socket_path=socket_path, timeout=timeout
        )
    return _get_fallback_hub().score_demucs_profiles(payload)
