"""Tests for the flagship lazy-loading `mix-alchemist` CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mix_alchemist import cli


def test_cli_help_lists_all_subcommands_and_is_fast() -> None:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "mix_alchemist.cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert proc.returncode == 0
    for cmd in (
        "version",
        "info",
        "brief",
        "mix",
        "explore",
        "studio",
        "iterate",
        "inspect-run",
        "neural",
    ):
        assert cmd in proc.stdout
    # Allow generous CI headroom while verifying heavy torch imports stay lazy.
    assert elapsed_ms < 2000.0


def test_cli_version_and_info(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["version"]) == 0
    assert "mix-alchemist " in capsys.readouterr().out

    assert cli.main(["info"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["name"] == "mix-alchemist"
    assert isinstance(info["jsfx_plugins"], int)
    assert "neural_extras_installed" in info


def test_cli_inspect_run_json_and_human(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rd = tmp_path / "run_01"
    rd.mkdir()
    (rd / "run_context.json").write_text(
        json.dumps({"song_name": "demo_song", "mode": "fast"}), encoding="utf-8"
    )
    (rd / "alchemist_2_report.json").write_text(
        json.dumps(
            {
                "song_name": "demo_song",
                "mode": "fast",
                "mix_score_v2": {"mix_score_v2": 72.5},
                "baseline_mix_score_v2": 61.0,
                "stage3b_polish": {
                    "neural_profile": "dsp-only",
                    "neural_status": "skipped_by_profile",
                    "stage_b_neural_inram": False,
                },
            }
        ),
        encoding="utf-8",
    )

    assert cli.main(["inspect-run", str(rd), "--json"]) == 0
    raw = capsys.readouterr().out.strip()
    assert len(raw.encode("utf-8")) <= 2048
    doc = json.loads(raw)
    assert doc["schema"] == "alchemist_run_digest_v1"
    assert doc["kind"] == "mix"
    assert doc["neural"]["status"] == "skipped_by_profile"

    assert cli.main(["inspect-run", str(rd)]) == 0
    human = capsys.readouterr().out.strip()
    assert "demo_song" in human
    assert len(human.splitlines()) <= 10


def test_cli_neural_status_and_clean_errors(tmp_path: Path) -> None:
    sock = tmp_path / "absent.sock"
    env = {**os.environ, "ALCHEMIST_NEURAL_SOCKET": str(sock)}
    proc = subprocess.run(
        [sys.executable, "-m", "mix_alchemist.cli", "neural", "status", "--json"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0
    data = json.loads(proc.stdout)
    assert data["running"] is False
    assert data["socket"] == str(sock)

    assert cli.main(["inspect-run", str(tmp_path / "does_not_exist")]) == cli.EXIT_USAGE
    assert cli.main(["studio", str(tmp_path / "does_not_exist")]) == cli.EXIT_USAGE
    assert (
        cli.main(
            [
                "iterate",
                str(tmp_path / "does_not_exist"),
                "--steering",
                str(tmp_path / "s.json"),
                "--out",
                str(tmp_path / "out"),
            ]
        )
        == cli.EXIT_USAGE
    )


def test_cli_help_does_not_import_torch() -> None:
    code = (
        "import sys; from mix_alchemist.cli import build_parser; "
        "build_parser(); "
        "assert 'torch' not in sys.modules, 'torch imported eagerly!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
