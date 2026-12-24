"""Tests for compact byte-budgeted run digests (`mix_alchemist.reporting.inspect_run`)."""

from __future__ import annotations

import json
from pathlib import Path

from mix_alchemist.reporting.inspect_run import (
    DIGEST_SCHEMA,
    format_digest_human,
    format_digest_json,
    inspect_run_dir,
)


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_inspect_explore_run_schema(tmp_path: Path) -> None:
    rd = tmp_path / "iter_01"
    rd.mkdir()
    _write_json(
        rd / "run_context.json",
        {"song_name": "session_a", "mode": "fast", "neural_profile": "auto"},
    )
    _write_json(
        rd / "separation_report.json",
        {
            "directions": ["ref_balanced", "guitar_wall", "drum_punch", "bass_forward"],
            "per_direction_bus_db": {
                "ref_balanced": {
                    "drums": -4.8,
                    "bass": -7.1,
                    "guitars": -5.4,
                    "vocals_leads": -9.2,
                    "other_fx": -12.8,
                }
            },
        },
    )
    _write_json(
        rd / "harness_report.json",
        {
            "run": {"song_name": "session_a", "mode": "fast"},
            "headline": {"score": 76.4, "baseline_score": 62.1, "hard_failures": []},
            "hard_floor_margins": {
                "lufs": -11.2,
                "tp_dbtp": -1.04,
                "plr_db": 10.6,
                "sub_mono": 0.94,
                "ms_ratio_db": -4.6,
                "kp3_db": 1.8,
                "clips": 0,
            },
        },
    )
    _write_json(
        rd / "human_steering.json",
        {
            "graft": {"base": "ref_balanced", "donors": {"drums": "drum_punch"}},
            "families": {
                "drums": {"level_db": 1.2, "low_db": 0.0, "mid_db": 0.0, "high_db": 0.0},
                "bass": {"level_db": 0.0, "low_db": 0.0, "mid_db": 1.2, "high_db": 0.0},
            },
            "pairwise_votes": [{"winner": "drum_punch", "loser": "guitar_wall"}],
        },
    )

    digest = inspect_run_dir(rd)
    raw = format_digest_json(digest)
    assert len(raw.encode("utf-8")) <= 2048
    assert digest["schema"] == DIGEST_SCHEMA
    assert digest["kind"] == "explore"
    assert digest["song"] == "session_a"
    assert digest["metrics"]["mix_score_v2"] == 76.4
    assert digest["metrics"]["baseline_v2"] == 62.1
    assert digest["metrics"]["artist_fx_safe"] is True
    assert digest["steering_present"] is True
    assert digest["steering_summary"]["graft"] == {"drums": "drum_punch"}
    assert digest["steering_summary"]["votes"] == 1

    human = format_digest_human(digest)
    assert 3 <= len(human.splitlines()) <= 10


def test_inspect_enforces_2048_byte_ceiling(tmp_path: Path) -> None:
    rd = tmp_path / "bloated_run"
    rd.mkdir()
    _write_json(
        rd / "alchemist_2_report.json",
        {
            "song_name": "big_session",
            "mode": "standard",
            "mix_score_v2": {"mix_score_v2": 70.1},
            "baseline_mix_score_v2": 60.0,
            "stage3b_polish": {
                "stage_b_neural_inram": True,
                "neural_profile": "full",
                "neural_status": "active_daemon",
            },
            "warnings": [f"very_long_warning_{i}_" + ("x" * 90) for i in range(60)],
        },
    )
    _write_json(
        rd / "human_steering.json",
        {
            "graft": {"base": "ref_balanced", "donors": {f"k{i}": f"d{i}" for i in range(15)}},
            "families": {
                f"fam_{i}": {
                    "level_db": 1.5,
                    "low_db": 1.0,
                    "mid_db": -1.0,
                    "high_db": 0.5,
                    "width_pct": 120,
                    "punch": 0.8,
                }
                for i in range(12)
            },
            "pairwise_votes": [{"winner": "a", "loser": "b"}] * 5,
        },
    )

    digest = inspect_run_dir(rd, max_bytes=2048)
    raw = format_digest_json(digest, max_bytes=2048)
    assert len(raw.encode("utf-8")) <= 2048
    assert digest.get("_truncated") is True

    # Also enforce smaller custom budgets cleanly.
    small = inspect_run_dir(rd, max_bytes=512)
    assert len(format_digest_json(small, max_bytes=512).encode("utf-8")) <= 512
    assert small.get("_truncated") is True


def test_inspect_handles_malformed_json_gracefully(tmp_path: Path) -> None:
    rd = tmp_path / "broken_run"
    rd.mkdir()
    (rd / "iterate_report.json").write_text("{not valid json", encoding="utf-8")
    digest = inspect_run_dir(rd)
    assert any("malformed:iterate_report.json" in w for w in digest["warnings"])
    assert len(format_digest_json(digest).encode("utf-8")) <= 2048
