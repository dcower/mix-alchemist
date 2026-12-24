"""Standalone bundled Unix-socket HTTP worker for Mix Alchemist neural scoring."""

from __future__ import annotations

import argparse
import collections
import contextlib
import fcntl
import hashlib
import http.server
import json
import logging
import os
import signal
import socketserver
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

_LOG = logging.getLogger("mix_alchemist.neural_worker")
SR_DEFAULT = 44100
CAPABILITIES = (
    "rating_v2_batch",
    "score_combined",
    "shared_hub",
    "lockfree_cpu",
    "fast_embeddings_shm",
    "demucs_profiles",
)


def _uid() -> str:
    return f"u{getattr(os, 'getuid', lambda: 0)()}"


def _runtime_dir() -> Path:
    xdg = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    base = Path(xdg) if xdg else (Path.home() / ".cache" / "mix_alchemist" / "runtime")
    base.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(base, 0o700)
    return base


def default_socket_path() -> str:
    if env := os.environ.get("ALCHEMIST_NEURAL_SOCKET", "").strip():
        return env
    name = f"neural_worker_{_uid()}_v1.sock"
    cand = str(_runtime_dir() / name)
    if len(cand.encode("utf-8")) < 100:
        return cand
    short = Path(tempfile.gettempdir()) / f"ma_nw_{_uid()}"
    short.mkdir(parents=True, exist_ok=True)
    return str(short / name)


def _sib(sock: str | Path, suffix: str) -> Path:
    p = Path(sock).expanduser()
    return p.with_suffix(suffix) if p.suffix == ".sock" else Path(f"{p}{suffix}")


@contextlib.contextmanager
def _gpu_flock(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _det(seed: str, lo: float, hi: float) -> float:
    frac = int.from_bytes(hashlib.blake2b(seed.encode(), digest_size=8).digest(), "big")
    return round(lo + (hi - lo) * (frac / float(1 << 64)), 4)


def _stereo(arr: Any) -> Any:
    import numpy as np

    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    elif x.ndim == 2 and x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    return np.ascontiguousarray(x[:, :2] if x.ndim == 2 else x, dtype=np.float32)


def _audio_key(arr: Any, sr: int = SR_DEFAULT) -> str:
    import numpy as np

    x = np.ascontiguousarray(arr, dtype=np.float32)
    h = hashlib.blake2b(f"{sr}:{x.shape}".encode("ascii"), digest_size=16)
    flat = x.reshape(-1)
    h.update(x.tobytes() if x.nbytes <= 262_144 else flat[:: max(1, flat.size // 65_536)].tobytes())
    return h.hexdigest()


def _load_slice(path: str | Path, start_s: Any = None, dur_s: Any = None) -> tuple[Any, int]:
    import soundfile as sf

    sr = int(sf.info(str(path)).samplerate)
    st = max(0, int(round(float(start_s) * sr))) if start_s is not None else 0
    nf = int(round(float(dur_s) * sr)) if dur_s is not None else -1
    data, sr_r = sf.read(str(path), start=st, frames=nf, dtype="float32", always_2d=True)
    return _stereo(data), int(sr_r)


def _load_shm(spec: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], int]:
    from multiprocessing import shared_memory

    import numpy as np

    sr, entries, amap = int(spec.get("sr", SR_DEFAULT)), [], {}
    shm = shared_memory.SharedMemory(name=str(spec["name"]))
    try:
        if shm.buf is None:
            raise RuntimeError("SharedMemory buffer unavailable")
        for it in spec.get("items") or []:
            wid, shape = str(it["id"]), tuple(int(v) for v in it["shape"])
            off, dt = int(it["offset_bytes"]), np.dtype(str(it.get("dtype", "float32")))
            nb = int(np.prod(shape)) * dt.itemsize
            arr = _stereo(np.frombuffer(shm.buf[off : off + nb], dtype=dt).reshape(shape).copy())
            amap[wid] = arr
            entries.append({"id": wid, "path": f"shm://{wid}", "content_key": _audio_key(arr, sr)})
    finally:
        with contextlib.suppress(Exception):
            shm.close()
    return entries, amap, sr


def _norm_entries(payload: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(payload.get("items"), list):
        return [
            {
                "id": str(it.get("id") or it["path"]),
                "path": str(it["path"]),
                "start_s": it.get("start_s", it.get("slice_start", it.get("slice_start_s"))),
                "dur_s": it.get("dur_s", it.get("slice_dur", it.get("slice_dur_s"))),
            }
            for it in payload["items"]
        ]
    if "wav_path" in payload and isinstance(payload.get("sections"), list):
        wp = str(payload["wav_path"])
        return [
            {
                "id": str(s[0] if isinstance(s, (list, tuple)) else (s.get("id") or s.get("name"))),
                "path": wp,
                "start_s": s[1] if isinstance(s, (list, tuple)) else s.get("start_s"),
                "dur_s": s[2] if isinstance(s, (list, tuple)) else s.get("dur_s"),
            }
            for s in payload["sections"]
        ]
    return [
        {"id": str(p), "path": str(p), "start_s": None, "dur_s": None}
        for p in (payload.get("paths") or [])
    ]


class _LRU:
    def __init__(self, maxsize: int = 256) -> None:
        self._max = max(1, int(maxsize))
        self._d: collections.OrderedDict[str, Any] = collections.OrderedDict()
        self._lk = threading.Lock()

    def get(self, key: str) -> Any | None:
        with self._lk:
            if key not in self._d:
                return None
            self._d.move_to_end(key)
            return self._d[key]

    def set(self, key: str, val: Any) -> None:
        with self._lk:
            self._d[key] = val
            self._d.move_to_end(key)
            while len(self._d) > self._max:
                self._d.popitem(last=False)

    def __len__(self) -> int:
        with self._lk:
            return len(self._d)


def _rv2(ab: dict[str, float]) -> float:
    raw = 50.0 + 18.0 * (float(ab.get("PQ", 6.5)) - 6.5) + 10.0 * (float(ab.get("CE", 6.0)) - 6.0)
    return round(0.60 * max(0.0, min(100.0, raw)), 2)


class NeuralWorkerHub:
    """Lazy, VRAM-conscious scoring hub supporting mock and real neural extras."""

    def __init__(
        self,
        *,
        mock: bool = False,
        device: str | None = None,
        cache_size: int = 256,
        lock_path: Path | None = None,
    ) -> None:
        self.mock = bool(mock)
        self._device_req = device or "auto"
        self._lock = threading.Lock()
        self._lock_path = lock_path or (_runtime_dir() / f"neural_gpu_{_uid()}.lock")
        self._ab_cache, self._dm_cache = _LRU(cache_size), _LRU(cache_size)
        self._ab_pred: Any = None
        self._demucs: tuple[Any, Any] | None = None
        self._loaded: set[str] = set()

    def loaded_models(self) -> list[str]:
        return sorted(self._loaded)

    def cache_size(self) -> int:
        return len(self._ab_cache) + len(self._dm_cache)

    def resolved_device(self) -> str:
        if self.mock:
            return "mock"
        if (req := self._device_req.lower()) != "auto":
            return req
        with contextlib.suppress(ImportError):
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
        return "cpu"

    def _ensure_audiobox(self) -> Any:
        if self._ab_pred is None:
            from audiobox_aesthetics.infer import initialize_predictor

            self._ab_pred = initialize_predictor()
            self._loaded.add("audiobox_aesthetics")
        return self._ab_pred

    def _ensure_demucs(self) -> tuple[Any, Any]:
        if self._demucs is None:
            import torch
            from demucs.pretrained import get_model

            dev = torch.device(self.resolved_device())
            model = get_model("htdemucs_6s").to(dev)
            model.eval()
            self._demucs = (model, dev)
            self._loaded.add("htdemucs_6s")
        return self._demucs

    def _load_audio(
        self, payload: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], dict[str, Any], int, bool]:
        if isinstance(payload.get("shm"), dict):
            return (*_load_shm(payload["shm"]), True)
        ent, amap, sr = _norm_entries(payload), {}, SR_DEFAULT
        if not self.mock:
            for it in ent:
                x, sr = _load_slice(it["path"], it.get("start_s"), it.get("dur_s"))
                amap[it["id"]], it["content_key"] = x, _audio_key(x, sr)
        return ent, amap, sr, False

    def _ab_items(
        self, entries: list[dict[str, Any]], amap: dict[str, Any], sr: int, nl: Any, ws: float
    ) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        miss: list[tuple[str, str, Any]] = []
        for it in entries:
            wid = it["id"]
            ck = str(
                it.get("content_key")
                or (f"ab:{wid}:{it['path']}" if self.mock else _audio_key(amap[wid], sr))
            )
            key = f"ab:{ck}:{nl}:{ws}"
            if (hit := self._ab_cache.get(key)) is not None:
                out[wid] = dict(hit)
            elif self.mock:
                rec = {
                    k: _det(f"{ck}:{k}", lo, hi)
                    for k, lo, hi in (
                        ("PQ", 6.5, 7.6),
                        ("CE", 5.5, 7.2),
                        ("CU", 6.0, 7.5),
                        ("PC", 3.5, 6.0),
                    )
                }
                self._ab_cache.set(key, rec)
                out[wid] = dict(rec)
            else:
                miss.append((wid, key, amap[wid]))
        if not miss:
            return out
        import numpy as np
        import torch

        from mix_alchemist.audit.rating_v2 import _lufs_normalize

        win_n = max(1, int(round(ws * sr)))
        with self._lock, _gpu_flock(self._lock_path):
            pred = self._ensure_audiobox()
            batch = []
            for _wid, _ck, arr in miss:
                x = _lufs_normalize(arr, sr, float(nl)) if nl is not None else arr
                if x.shape[0] > win_n:
                    s0 = (x.shape[0] - win_n) // 2
                    x = x[s0 : s0 + win_n]
                batch.append(
                    {"path": torch.from_numpy(np.ascontiguousarray(x.T)), "sample_rate": sr}
                )
            preds: list[dict[str, Any]] = []
            for start in range(0, len(batch), 8):
                preds.extend(pred.forward(batch[start : start + 8]))
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                torch.mps.empty_cache()
            for (wid, key, _arr), raw in zip(miss, preds, strict=True):
                rec = {k: round(float(raw.get(k, 0.0)), 4) for k in ("PQ", "CE", "CU", "PC")}
                self._ab_cache.set(key, rec)
                out[wid] = dict(rec)
        return out

    def score_audiobox_batch(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        ent, amap, sr, _ = self._load_audio(payload)
        ab = self._ab_items(
            ent,
            amap,
            sr,
            payload.get("normalize_lufs", -14.0),
            float(payload.get("window_s", 10.0)),
        )
        res = [{"id": it["id"], "path": it["path"], **ab[it["id"]]} for it in ent]
        mpq = round(sum(r["PQ"] for r in res) / max(1, len(res)), 4)
        return {
            "results": res,
            "by_path": ab,
            "mean_pq": mpq,
            "count": len(res),
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "mock": self.mock,
        }

    def score_fast_embeddings(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        ent, amap, sr, used_shm = self._load_audio(payload)
        ab_by = (
            self._ab_items(
                ent,
                amap,
                sr,
                payload.get("normalize_lufs", -14.0),
                float(payload.get("window_s", 10.0)),
            )
            if payload.get("include_audiobox", True) and ent
            else {}
        )
        res = [
            {
                "id": it["id"],
                "audiobox_pq": (ab := ab_by.get(it["id"])) and ab["PQ"],
                "audiobox_ce": ab and ab["CE"],
                "audiobox": ab,
                "afx_rep_mid": None,
                "afx_rep_side": None,
                "dac_latent_mean": None,
                "fx_enc_vec": None,
            }
            for it in ent
        ]
        dt = time.perf_counter() - t0
        return {
            "results": res,
            "by_id": {r["id"]: r for r in res},
            "count": len(res),
            "elapsed_s": round(dt, 4),
            "ms_per_item": round(1000.0 * dt / max(1, len(res)), 2),
            "used_shm": used_shm,
            "mock": self.mock,
        }

    def score_demucs_profiles(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        sr = int(payload.get("sr", SR_DEFAULT))
        if isinstance(payload.get("shm"), dict):
            ent, amap, sr = _load_shm(payload["shm"])
            segs = [(it["id"], amap[it["id"]]) for it in ent]
        else:
            segs = [
                (
                    str(it.get("id") or it["path"]),
                    _load_slice(it["path"], it.get("start_s"), it.get("dur_s"))[0],
                )
                for it in (payload.get("items") or [])
            ]
        if not segs:
            return {"available": False, "profiles": {}, "count": 0, "elapsed_s": 0.0}
        from mix_alchemist.engine.ref_stem_dna import extract_stem_dna_from_waveforms

        profs: dict[str, Any] = {}
        for wid, seg in segs:
            ck = f"dm:{_audio_key(seg, sr)}"
            if (hit := self._dm_cache.get(ck)) is not None:
                profs[wid] = dict(hit)
                continue
            if self.mock:
                stems = {
                    k: g * seg
                    for k, g in (
                        ("drums", 0.45),
                        ("bass", 0.35),
                        ("guitar", 0.30),
                        ("other", 0.25),
                        ("piano", 0.05),
                        ("vocals", 0.20),
                    )
                }
                dna, _ = extract_stem_dna_from_waveforms(seg, stems, sr=sr)
                dna["source"] = "htdemucs_6s_mock"
            else:
                import torch
                from demucs.apply import apply_model

                with self._lock, _gpu_flock(self._lock_path):
                    model, dev = self._ensure_demucs()
                    wt = torch.from_numpy(seg.T.copy()).unsqueeze(0).to(dev)
                    with torch.no_grad():
                        arr = (
                            apply_model(
                                model, wt, device=dev, split=True, shifts=1, progress=False
                            )[0]
                            .cpu()
                            .numpy()
                        )
                dna, _ = extract_stem_dna_from_waveforms(
                    seg, {nm: arr[i].T for i, nm in enumerate(model.sources)}, sr=sr
                )
            self._dm_cache.set(ck, dna)
            profs[wid] = dict(dna)
        return {
            "available": True,
            "profiles": profs,
            "count": len(profs),
            "elapsed_s": round(time.perf_counter() - t0, 4),
            "mock": self.mock,
        }

    def score_demucs_stems(self, payload: dict[str, Any]) -> dict[str, Any]:
        p = self.score_demucs_profiles(payload)
        return {**p, "results": p.get("profiles") or {}}

    def score_rating_v2(self, payload: dict[str, Any]) -> dict[str, Any]:
        path = str(payload.get("path", ""))
        lbl = str(payload.get("label") or Path(path).stem or "item")
        ab = self.score_audiobox_batch(
            {
                "items": [
                    {
                        "id": lbl,
                        "path": path,
                        "start_s": payload.get("slice_start"),
                        "dur_s": payload.get("slice_dur"),
                    }
                ]
            }
        )["by_path"][lbl]
        sc = _rv2(ab)
        return {
            "label": lbl,
            "path": path,
            "v2_score": sc,
            "score": sc,
            "audiobox": ab,
            "mock": self.mock,
        }

    def score_rating_v2_batch(self, payload: dict[str, Any]) -> dict[str, Any]:
        ent = _norm_entries(payload)
        ab_by = self.score_audiobox_batch({"items": ent})["by_path"]
        res = [
            {
                "id": it["id"],
                "v2_score": _rv2(ab_by[it["id"]]),
                "score": _rv2(ab_by[it["id"]]),
                "audiobox": ab_by[it["id"]],
            }
            for it in ent
        ]
        return {
            "results": res,
            "by_id": {r["id"]: r for r in res},
            "count": len(res),
            "mock": self.mock,
        }

    def score_ml(self, payload: dict[str, Any]) -> dict[str, Any]:
        p = str(payload.get("path", ""))
        return {
            "available": self.mock,
            "path": p,
            "score": _det(f"ml:{p}", 0.5, 0.9) if self.mock else None,
            "mock": self.mock,
        }

    def score_combined(self, payload: dict[str, Any]) -> dict[str, Any]:
        ent = _norm_entries(payload)
        inc_ab, inc_rv2, inc_ml = (
            bool(payload.get("include_audiobox", True)),
            bool(payload.get("include_rating_v2", True)),
            bool(payload.get("include_ml", False)),
        )
        ab_by = (
            self.score_audiobox_batch(
                {
                    "items": ent,
                    "normalize_lufs": payload.get("normalize_lufs", -14.0),
                    "window_s": payload.get("window_s", 10.0),
                }
            )["by_path"]
            if (inc_ab or inc_rv2) and ent
            else {}
        )
        rv2_by = (
            {
                it["id"]: {"v2_score": _rv2(ab_by[it["id"]]), "score": _rv2(ab_by[it["id"]])}
                for it in ent
            }
            if inc_rv2
            else {}
        )
        ml_by = {it["id"]: self.score_ml(it) for it in ent} if inc_ml else {}
        res = [
            {
                "id": it["id"],
                "path": it["path"],
                **({"audiobox": ab_by[it["id"]]} if inc_ab else {}),
                **({"rating_v2": rv2_by[it["id"]]} if inc_rv2 else {}),
                **({"ml": ml_by[it["id"]]} if inc_ml else {}),
            }
            for it in ent
        ]
        return {
            "results": res,
            "by_id": {r["id"]: r for r in res},
            "audiobox_by_id": ab_by if inc_ab else {},
            "rating_v2_by_id": rv2_by,
            "ml_by_id": ml_by,
            "demucs_results": {},
            "count": len(res),
            "mock": self.mock,
        }

    def shutdown(self) -> None:
        with self._lock:
            self._ab_pred = self._demucs = None
            self._loaded.clear()


class _UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads, allow_reuse_address = True, True


def serve_worker(
    socket_path: str | Path,
    *,
    idle_timeout_s: float = 900.0,
    mock: bool = False,
    device: str | None = None,
    pid_file: str | Path | None = None,
) -> int:
    sp = Path(socket_path).expanduser()
    sp.parent.mkdir(parents=True, exist_ok=True)
    pf = Path(pid_file).expanduser() if pid_file else _sib(sp, ".pid")
    with contextlib.suppress(OSError):
        sp.unlink(missing_ok=True)
    hub = NeuralWorkerHub(mock=mock, device=device, lock_path=_sib(sp, ".gpu.lock"))
    stop_ev, start_ts = threading.Event(), time.monotonic()
    last_ts, ts_lock = [start_ts], threading.Lock()
    routes: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
        "/audiobox_batch": hub.score_audiobox_batch,
        "/score_fast_embeddings": hub.score_fast_embeddings,
        "/score_demucs_profiles": hub.score_demucs_profiles,
        "/demucs_stems": hub.score_demucs_stems,
        "/rating_v2": hub.score_rating_v2,
        "/rating_v2_batch": hub.score_rating_v2_batch,
        "/ml_score": hub.score_ml,
        "/score_combined": hub.score_combined,
    }

    def _touch() -> float:
        with ts_lock:
            prev, last_ts[0] = last_ts[0], time.monotonic()
            return prev

    class _H(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.split("?", 1)[0] != "/health":
                return self._send(404, {"error": f"Unknown route: {self.path}"})
            last = _touch()
            self._send(
                200,
                {
                    "status": "ok",
                    "pid": os.getpid(),
                    "mock": hub.mock,
                    "device": hub.resolved_device(),
                    "capabilities": list(CAPABILITIES),
                    "loaded_models": hub.loaded_models(),
                    "cache_size": hub.cache_size(),
                    "uptime_s": round(time.monotonic() - start_ts, 3),
                    "idle_s": round(max(0.0, time.monotonic() - last), 3),
                    "idle_timeout_s": float(idle_timeout_s),
                },
            )

        def do_POST(self) -> None:
            _touch()
            route = self.path.split("?", 1)[0]
            ln = int(self.headers.get("Content-Length") or "0")
            try:
                payload = json.loads((self.rfile.read(ln) if ln > 0 else b"{}").decode("utf-8"))
            except json.JSONDecodeError as exc:
                return self._send(400, {"error": f"Invalid JSON: {exc}"})
            if route == "/shutdown":
                self._send(200, {"status": "shutting_down", "pid": os.getpid()})
                stop_ev.set()
                return
            if (fn := routes.get(route)) is None:
                return self._send(404, {"error": f"Unknown route: {route}"})
            try:
                self._send(200, fn(payload))
            except Exception as exc:
                _LOG.exception("Error handling %s", route)
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

    srv = _UnixHTTPServer(str(sp), _H)
    with contextlib.suppress(OSError):
        os.chmod(sp, 0o600)
    pf.parent.mkdir(parents=True, exist_ok=True)
    pf.write_text(f"{os.getpid()}\n", encoding="utf-8")
    for sn in ("SIGTERM", "SIGINT"):
        if (sg := getattr(signal, sn, None)) is not None:
            with contextlib.suppress(ValueError, OSError):
                signal.signal(sg, lambda *_: stop_ev.set())
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        poll_s = min(15.0, max(0.05, float(idle_timeout_s) / 10.0))
        while not stop_ev.wait(poll_s):
            with ts_lock:
                idle_s = time.monotonic() - last_ts[0]
            if idle_timeout_s > 0 and idle_s >= idle_timeout_s:
                stop_ev.set()
                break
        srv.shutdown()
    finally:
        with contextlib.suppress(Exception):
            srv.server_close()
        hub.shutdown()
        for p in (sp, pf):
            with contextlib.suppress(OSError):
                p.unlink(missing_ok=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Bundled Mix Alchemist neural scoring worker.")
    ap.add_argument("--socket", default=default_socket_path())
    ap.add_argument("--idle-timeout-s", type=float, default=900.0)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--pid-file", default=None)
    a = ap.parse_args(argv)
    return serve_worker(
        a.socket,
        idle_timeout_s=float(a.idle_timeout_s),
        mock=bool(a.mock),
        device=str(a.device),
        pid_file=a.pid_file,
    )


if __name__ == "__main__":
    raise SystemExit(main())
