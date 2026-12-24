"""Live ephemeral-port HTTP tests for `mix_alchemist.studio.server`."""

from __future__ import annotations

import http.client
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from mix_alchemist.studio.server import MAX_PROMPT_BYTES, STEERING_SCHEMA, create_studio_server
from mix_alchemist.studio.stem_export import export_studio_pack_from_wavs


@pytest.fixture()
def studio_env(tmp_path: Path):
    sr = 48000
    n = sr * 1
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.stack([sig, sig], axis=1)
    sf.write(str(tmp_path / "final_mix.wav"), stereo, sr, subtype="PCM_16")
    sf.write(str(tmp_path / "raw_mix.wav"), stereo * 0.6, sr, subtype="PCM_16")
    manifest = export_studio_pack_from_wavs(tmp_path, clip_dur_s=1.0, max_sections=1)

    srv = create_studio_server(tmp_path, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield tmp_path, port, manifest
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3.0)


def _req(
    port: int,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, data
    finally:
        conn.close()


def test_index_state_and_no_store_headers(studio_env) -> None:
    _tmp, port, _manifest = studio_env
    status, hdrs, body = _req(port, "GET", "/")
    assert status == 200
    assert "no-store" in hdrs["cache-control"]
    assert hdrs["x-content-type-options"] == "nosniff"
    html = body.decode("utf-8")
    assert "Mix Alchemist Studio" in html
    assert "https://" not in html and "http://" not in html

    status2, hdrs2, body2 = _req(port, "GET", "/api/state")
    assert status2 == 200
    assert "no-store" in hdrs2["cache-control"]
    state = json.loads(body2.decode("utf-8"))
    assert state["ok"] is True
    assert state["manifest"]["sample_rate"] == 48000
    assert state["steering"] is None


def test_audio_range_and_path_traversal_guard(studio_env) -> None:
    tmp_path, port, manifest = studio_env
    rel = manifest["sections"][0]["stems"]["reference_mix"]
    full_bytes = (tmp_path / "studio_pack" / rel).read_bytes()

    status, hdrs, body = _req(port, "GET", f"/api/audio/{rel}?v=123")
    assert status == 200
    assert "no-store" in hdrs["cache-control"]
    assert hdrs["accept-ranges"] == "bytes"
    assert body == full_bytes

    status_r, hdrs_r, body_r = _req(
        port, "GET", f"/api/audio/{rel}", headers={"Range": "bytes=0-99"}
    )
    assert status_r == 206
    assert hdrs_r["content-range"] == f"bytes 0-99/{len(full_bytes)}"
    assert body_r == full_bytes[:100]

    status_suf, hdrs_suf, body_suf = _req(
        port, "GET", f"/api/audio/{rel}", headers={"Range": "bytes=-64"}
    )
    assert status_suf == 206
    assert body_suf == full_bytes[-64:]
    assert hdrs_suf["content-range"].endswith(f"/{len(full_bytes)}")

    status_bad, _, _ = _req(
        port, "GET", f"/api/audio/{rel}", headers={"Range": f"bytes={len(full_bytes) + 10}-"}
    )
    assert status_bad == 416

    for attack in (
        "/api/audio/../../etc/passwd",
        "/api/audio/%2e%2e/%2e%2e/secret.wav",
        "/api/audio/..%5c..%5csecret.wav",
    ):
        st, hdr, _ = _req(port, "GET", attack)
        assert st == 403
        assert "no-store" in hdr["cache-control"]


def test_post_steering_atomic_write_history_and_validation(studio_env) -> None:
    tmp_path, port, _manifest = studio_env
    payload = {
        "schema": STEERING_SCHEMA,
        "kind": "steering",
        "intent": {"preset": "neutral", "goals": ["punch"], "notes": "More kick snap."},
        "targets": {
            "lufs": -11.0,
            "dynamics_feel": "punchy",
            "master_punch": 1.0,
            "master_warmth": 0.4,
        },
        "graft": {"base": "current", "donors": {"drums": "current"}},
        "families": {
            "drums": {
                "level_db": 1.5,
                "low_db": 0.6,
                "mid_db": 0.0,
                "high_db": 0.8,
                "width_pct": 105,
            }
        },
        "guards": {"preserve_automated_fx": False, "avoid_harsher_upper_mids": True},
        "pairwise_votes": [{"winner": "a", "loser": "b", "role": "drums", "section": "sec_1"}],
    }
    raw = json.dumps(payload).encode("utf-8")
    status, hdrs, body = _req(
        port, "POST", "/api/steering", body=raw, headers={"Content-Type": "application/json"}
    )
    assert status == 200
    assert "no-store" in hdrs["cache-control"]
    resp = json.loads(body.decode("utf-8"))
    assert resp["ok"] is True
    assert resp["steering"]["guards"]["preserve_automated_fx"] is True
    assert len(resp["compiled_preview"]["critiques"]) >= 1
    assert "mix-alchemist iterate" in resp["next_cmd"]

    saved = json.loads((tmp_path / "human_steering.json").read_text(encoding="utf-8"))
    assert saved["families"]["drums"]["level_db"] == 1.5
    time.sleep(0.01)
    _req(port, "POST", "/api/steering", body=raw, headers={"Content-Type": "application/json"})
    hist = sorted((tmp_path / "steering_history").glob("steering_*.json"))
    assert len(hist) == 2

    bad = json.dumps({"targets": {"dynamics_feel": "impossible"}}).encode("utf-8")
    st_bad, _, _ = _req(
        port, "POST", "/api/steering", body=bad, headers={"Content-Type": "application/json"}
    )
    assert st_bad == 400


def test_copilot_prompt_bounded_size(studio_env) -> None:
    _tmp, port, _manifest = studio_env
    huge = {
        "schema": STEERING_SCHEMA,
        "kind": "steering",
        "intent": {"notes": "x" * 1800},
        "families": {
            f: {"level_db": 1.2, "low_db": 0.8, "mid_db": -0.7, "high_db": 0.6, "width_pct": 120}
            for f in ("drums", "bass", "guitars", "vocals_leads", "synths", "fx")
        },
        "pairwise_votes": [{"winner": "a", "loser": "b", "role": "all", "section": "sec_1"}],
    }
    st, _, body = _req(
        port,
        "POST",
        "/api/copilot-prompt",
        body=json.dumps({"steering": huge}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    assert st == 200
    data = json.loads(body.decode("utf-8"))
    assert data["ok"] is True
    assert data["bytes"] <= MAX_PROMPT_BYTES
    assert len(data["prompt"].encode("utf-8")) <= MAX_PROMPT_BYTES
    assert "Mix Alchemist Co-Pilot Steering" in data["prompt"]
