"""Tests for Stage-3 Phase B+C step-budget scaling and CLI knob wiring."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from mix_alchemist.engine import alchemist_2
from mix_alchemist.engine.pipeline.stage3_optimize import compute_stage3_step_budget
from mix_alchemist.engine.pipeline.types import Alchemist2Config, Alchemist2Result


def test_stage3_step_budget_scales_past_old_cap() -> None:
    sa_96, b_96 = compute_stage3_step_budget(
        96, n_windows=13, mb_bs=2, k_accum=2, full_batch_polish=True
    )
    sa_160, b_160 = compute_stage3_step_budget(
        160, n_windows=13, mb_bs=2, k_accum=2, full_batch_polish=True
    )
    sa_200, b_200 = compute_stage3_step_budget(
        200, n_windows=13, mb_bs=2, k_accum=2, full_batch_polish=True
    )
    sa_240, b_240 = compute_stage3_step_budget(
        240, n_windows=13, mb_bs=2, k_accum=2, full_batch_polish=True
    )

    assert (sa_96, b_96) == (32, 8)
    assert (sa_160, b_160) == (53, 14)
    assert (sa_200, b_200) == (66, 17)
    assert (sa_240, b_240) == (80, 21)
    assert 6 <= b_96 <= 8
    assert 12 <= b_160 <= 16
    assert 20 <= b_240 <= 24
    assert b_96 < b_160 < b_200 < b_240


def test_stage3_step_budget_polish_override_and_bounds() -> None:
    assert compute_stage3_step_budget(
        96, n_windows=13, mb_bs=2, k_accum=2, full_batch_polish=True, polish_steps=18
    ) == (32, 18)
    assert compute_stage3_step_budget(
        96, n_windows=13, mb_bs=2, k_accum=2, full_batch_polish=True, polish_steps=0
    ) == (32, 2)
    # Never exceeds raw_b when scaling naturally with larger mb_bs.
    _, b_capped = compute_stage3_step_budget(
        120, n_windows=8, mb_bs=8, k_accum=1, full_batch_polish=True
    )
    assert b_capped == 40
    # When full_batch_polish=False (e.g. dry_run), uses raw_b directly.
    assert compute_stage3_step_budget(
        96, n_windows=13, mb_bs=2, k_accum=2, full_batch_polish=False
    ) == (32, 32)


def test_cli_wires_polish_steps_and_lr_into_config(tmp_path: Path) -> None:
    parser = alchemist_2.build_parser()
    ns = parser.parse_args(
        [
            "run",
            "--rpp",
            str(tmp_path / "in.rpp"),
            "--out-dir",
            str(tmp_path / "out"),
            "--steps",
            "200",
            "--polish-steps",
            "18",
            "--lr",
            "0.045",
        ]
    )
    assert ns.steps == 200
    assert ns.polish_steps == 18
    assert ns.lr == 0.045

    captured: list[Alchemist2Config] = []

    def _fake_run(cfg: Alchemist2Config) -> Alchemist2Result:
        captured.append(cfg)
        return Alchemist2Result(
            song_name="stub",
            mode=cfg.mode,
            dry_run=True,
            recipe_path="",
            report_path="",
            pref_ui_path=None,
            mix_score_v2={"mix_score_v2": 0.0},
            artist_fx_audit={"passed": True, "op_count": 0, "protected_slots": 0, "violations": []},
            stages=[],
        )

    with patch.object(alchemist_2, "run_alchemist_2", side_effect=_fake_run):
        rc = alchemist_2.main(
            [
                "run",
                "--rpp",
                str(tmp_path / "in.rpp"),
                "--out-dir",
                str(tmp_path / "out"),
                "--steps",
                "200",
                "--polish-steps",
                "18",
                "--lr",
                "0.045",
            ]
        )
    assert rc == 0
    assert len(captured) == 1
    assert captured[0].steps == 200
    assert captured[0].polish_steps == 18
    assert captured[0].lr == 0.045


def test_alchemist2_config_defaults() -> None:
    cfg = Alchemist2Config(input_path=Path("in.rpp"), out_dir=Path("out"))
    assert cfg.polish_steps is None
    assert cfg.lr == 0.065
    assert cfg.steps == 36
