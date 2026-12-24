"""Tests for the bundled neural_worker, neural_client, and Stage-B profile enforcement."""

from __future__ import annotations

import os
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mix_alchemist.audit import neural_client as nc
from mix_alchemist.engine.polish.stage_b_neural import _score_stage_b_neural_inram


@pytest.fixture()
def sock_dir() -> Iterator[Path]:
    # macOS AF_UNIX sun_path limit is 104 bytes; keep test socket paths short.
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="ma_nw_") as td:
        yield Path(td)


def _fake_audio(seed: int, n: int = 8820) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (0.1 * rng.standard_normal((n, 2))).astype(np.float32)


def test_mock_worker_health_shm_and_stop(sock_dir: Path) -> None:
    sock = sock_dir / "w.sock"
    pid_file = sock_dir / "w.pid"
    assert nc.ensure_daemon_running(sock, mock=True, idle_timeout_s=30.0, wait_s=10.0)
    try:
        health = nc.health_check(sock)
        assert health is not None
        assert health["status"] == "ok"
        assert health["mock"] is True
        assert "fast_embeddings_shm" in health["capabilities"]
        assert "demucs_profiles" in health["capabilities"]
        assert pid_file.is_file()

        # Idempotent concurrent-safe second call returns True immediately.
        assert nc.ensure_daemon_running(sock, mock=True, idle_timeout_s=30.0, wait_s=2.0)

        arr_map = {"a": _fake_audio(1), "b": _fake_audio(2)}
        res1 = nc.score_fast_embeddings(
            arrays_by_id=arr_map,
            sr=44100,
            include_afx=False,
            include_dac=False,
            include_audiobox=True,
            socket_path=sock,
            use_shm=True,
        )
        assert res1["used_shm"] is True
        assert res1["mock"] is True
        assert set(res1["by_id"].keys()) == {"a", "b"}
        pq_a1 = res1["by_id"]["a"]["audiobox_pq"]
        assert isinstance(pq_a1, float)

        # Deterministic repeat hits LRU cache.
        res2 = nc.score_fast_embeddings(
            arrays_by_id={"a": arr_map["a"]},
            sr=44100,
            include_afx=False,
            include_dac=False,
            include_audiobox=True,
            socket_path=sock,
            use_shm=True,
        )
        assert res2["by_id"]["a"]["audiobox_pq"] == pq_a1
        h2 = nc.health_check(sock)
        assert h2 is not None and h2["cache_size"] >= 2

        dm = nc.score_demucs_profiles(
            arrays_by_id={"a": _fake_audio(3, n=44100)},
            sr=44100,
            socket_path=sock,
        )
        assert dm["available"] is True
        assert "a" in dm["profiles"]
    finally:
        stopped = nc.shutdown_daemon(sock, wait_gone_s=5.0)
        assert stopped is True
    assert not sock.exists()
    assert not pid_file.exists()


def test_mock_worker_idle_auto_shutdown(sock_dir: Path) -> None:
    sock = sock_dir / "idle.sock"
    pid_file = sock_dir / "idle.pid"
    assert nc.ensure_daemon_running(sock, mock=True, idle_timeout_s=0.4, wait_s=10.0)
    assert sock.exists()
    assert pid_file.is_file()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if not sock.exists() and not nc.is_daemon_alive(sock, timeout=0.3):
            break
        time.sleep(0.05)
    assert not sock.exists()
    assert not pid_file.exists()


def test_resolve_neural_profile_semantics(sock_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sock = sock_dir / "missing.sock"
    assert nc.resolve_neural_profile("dsp-only", socket_path=sock) == (
        "skip",
        "skipped_by_profile",
    )

    monkeypatch.setattr(nc, "has_neural_extras", lambda: False)
    assert nc.resolve_neural_profile("auto", socket_path=sock) == (
        "skip",
        "unavailable_missing_extras",
    )
    with pytest.raises(nc.NeuralWorkerUnavailableError, match="mix-alchemist\\[neural\\]"):
        nc.resolve_neural_profile("full", socket_path=sock)

    with pytest.raises(ValueError, match="Invalid neural_profile"):
        nc.resolve_neural_profile("bogus", socket_path=sock)


def test_stage_b_neural_profiles(sock_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    finalists = [
        {"name": "cand_a", "era": 72.0, "dyn_sc": 80.0, "pen": 0.0, "sel_score": 60.0},
        {"name": "cand_b", "era": 70.0, "dyn_sc": 79.0, "pen": 0.0, "sel_score": 58.0},
    ]
    secs = [SimpleNamespace(id="s1", stratum="climax")]
    auds = {
        "cand_a": {"s1": _fake_audio(10)},
        "cand_b": {"s1": _fake_audio(20)},
    }

    # 1) dsp-only skips explicitly without neural calls.
    sock_miss = sock_dir / "none.sock"
    ns_dsp: dict[str, object] = {}
    out_dsp, ok_dsp = _score_stage_b_neural_inram(
        finalists,
        auds,
        secs,
        44100,
        fast_mode=True,
        neural_profile="dsp-only",
        socket_path=sock_miss,
        neural_status_out=ns_dsp,
    )
    assert ok_dsp is False
    assert len(out_dsp) == 2
    assert ns_dsp["neural_status"] == "skipped_by_profile"
    assert ns_dsp["stage_b_neural_inram"] is False

    # 2) full fails loudly when unreachable and extras are absent.
    monkeypatch.setattr(nc, "has_neural_extras", lambda: False)
    with pytest.raises(nc.NeuralWorkerUnavailableError):
        _score_stage_b_neural_inram(
            finalists,
            auds,
            secs,
            44100,
            fast_mode=True,
            neural_profile="full",
            socket_path=sock_miss,
        )

    # 3) Running mock worker scores finalists via zero-copy SHM.
    sock = sock_dir / "sb.sock"
    assert nc.ensure_daemon_running(sock, mock=True, idle_timeout_s=30.0, wait_s=10.0)
    try:
        ns_ok: dict[str, object] = {}
        out_ok, ok = _score_stage_b_neural_inram(
            finalists,
            auds,
            secs,
            44100,
            fast_mode=True,
            neural_profile="full",
            socket_path=sock,
            neural_status_out=ns_ok,
        )
        assert ok is True
        assert ns_ok["neural_status"] == "active_daemon_mock"
        assert ns_ok["stage_b_neural_inram"] is True
        assert all(item.get("neural_scored") is True for item in out_ok)
        assert all("pq" in item and "msv1" in item for item in out_ok)
    finally:
        nc.shutdown_daemon(sock, wait_gone_s=5.0)


def test_runtime_dir_permissions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rt = tmp_path / "rt"
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(rt))
    got = nc.get_runtime_dir()
    assert got == rt
    assert (os.stat(rt).st_mode & 0o777) == 0o700
