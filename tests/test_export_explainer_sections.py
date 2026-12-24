"""Regression tests for multi-section rendering in ``export_explainer_bundle``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from mix_alchemist.reporting import export_explainer_bundle as eeb


class _FakeGraph:
    def __init__(self, orig_to_tid: dict[int, int] | None = None) -> None:
        self.orig_to_tid = orig_to_tid or {1: 1, 2: 2}
        self.pol_hard_locked = False

    def clone(self) -> _FakeGraph:
        return _FakeGraph(dict(self.orig_to_tid))

    def apply_ops(self, _ops: list[dict[str, Any]]) -> _FakeGraph:
        return self


class _FakeDiffMixGraph:
    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.pol_hard_locked = False

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {}

    def load_state_dict(self, _state_dict: dict[str, Any], strict: bool = False) -> None:
        _ = strict


class _FakeJudge:
    def __init__(self, **_kwargs: Any) -> None:
        pass

    def extract_physical(self, _mix_4d: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"ms_ratio_db": torch.zeros((1, 4), dtype=torch.float32)}


class _FakeSession:
    sr = 24000
    base_graph = _FakeGraph()


def test_export_explainer_submits_distinct_section_t0_s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every section in ``sections`` must render at its own ``start_s``, not the last one."""
    run_dir = tmp_path / "run"
    out_dir = tmp_path / "out"
    run_dir.mkdir()
    rpp_path = tmp_path / "song.rpp"
    rpp_path.write_text("", encoding="utf-8")

    recipe = {
        "song": "Synthetic Song",
        "ops": [
            {"op": "set_track_vol", "track": 1, "vol_db": -1.0},
            {"op": "set_track_vol", "track": 2, "vol_db": 0.5},
        ],
    }
    (run_dir / "recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    (run_dir / "alchemist_2_report.json").write_text("{}", encoding="utf-8")

    console_row = {
        "track": 1,
        "name": "Kick",
        "role": "drums",
        "vol_db": 0.0,
        "pan": 0.0,
        "eq_active": False,
        "eq_bands": [],
    }
    snapshot = {
        "graph_state_dict": {},
        "trajectory_snaps": [
            {
                "step": 0,
                "phase": "explore",
                "total_loss": 1.0,
                "loss_terms": {"total": 1.0},
                "grad_shares": {},
                "ops": [],
                "console": [console_row],
            },
            {
                "step": 4,
                "phase": "refine",
                "total_loss": 0.5,
                "loss_terms": {"total": 0.5},
                "grad_shares": {},
                "ops": recipe["ops"],
                "console": [console_row],
            },
        ],
        "trajectory_path": [
            {"step": 0, "alpha": -0.5, "beta": 0.0, "total_loss": 1.0},
            {"step": 4, "alpha": 0.5, "beta": 0.0, "total_loss": 0.5},
        ],
        "n_steps": 4,
        "prune_step": 2,
        "lr": 0.05,
    }
    torch.save(snapshot, run_dir / "trajectory_snapshot.pt")

    stems = np.zeros((2, 1, 2, 2400), dtype=np.float32)
    fake_s1 = {
        "session": _FakeSession(),
        "stripped_graph": _FakeGraph(),
        "items": [
            {"name": "Kick", "role": "drums", "orig": 1},
            {"name": "Bass", "role": "bass", "orig": 2},
        ],
        "stems_4d": stems,
        "res_other": None,
        "ref_meta": {"ref_lufs": -14.0, "ref_profile": None},
        "crop_lufs_0": np.array([-14.0], dtype=np.float32),
        "section_lufs_0": np.array([-14.0], dtype=np.float32),
        "strata": ["peak"],
        "director_plan": None,
        "deharsh_tracks": (),
    }

    from mix_alchemist.engine import diff_fdn, diff_unmask, hypernet_bridge

    monkeypatch.setattr(eeb.a2, "_stage1_ingest_and_director", lambda _cfg: fake_s1)
    monkeypatch.setattr(eeb.a2, "_stage2_hypernet_warmstart", lambda *_a, **_kw: {"enabled": False})
    monkeypatch.setattr(
        eeb.a2, "_select_stratified_window_indices", lambda _strata, max_windows=2: [0]
    )
    monkeypatch.setattr(eeb.a2, "_resample_opt_tensor", lambda t, _sr0, _sr1: t)
    monkeypatch.setattr(eeb.dj, "DiffJudge", _FakeJudge)
    monkeypatch.setattr(eeb.dmg, "DiffMixGraph", _FakeDiffMixGraph)
    monkeypatch.setattr(diff_fdn, "DiffFDNDepth", lambda **_kw: None)
    monkeypatch.setattr(diff_unmask, "DiffStereoUnmaskLoss", lambda **_kw: torch.nn.Identity())
    monkeypatch.setattr(hypernet_bridge, "apply_warmstart_to_graph", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        eeb,
        "_compute_real_loss_basin",
        lambda *_a, **_kw: {
            "pc1_label": "PC1",
            "pc2_label": "PC2",
            "var_explained_pct": [60.0, 40.0],
            "grid_n": 3,
            "alphas": [-1.0, 0.0, 1.0],
            "betas": [-1.0, 0.0, 1.0],
            "z_grid": [[1.0] * 3 for _ in range(3)],
            "path": [
                {"step": 0, "alpha": -0.5, "beta": 0.0, "basin_z": 1.0},
                {"step": 4, "alpha": 0.5, "beta": 0.0, "basin_z": 0.5},
            ],
        },
    )
    monkeypatch.setattr(eeb, "_encode_mp3", lambda _mix, _sr, path: path.write_bytes(b"ID3"))

    captured_jobs: list[dict[str, Any]] = []

    class _FakeRenderer:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def render_batch(
            self, jobs: list[dict[str, Any]], workers: int = 12
        ) -> list[dict[str, Any]]:
            _ = workers
            captured_jobs.extend(jobs)
            out: list[dict[str, Any]] = []
            t = np.arange(44100, dtype=np.float32) / 44100.0
            for job in jobs:
                # Encode t0_s into clip amplitude so each section produces distinct LUFS.
                amp = 0.05 + 0.0005 * float(job["t0_s"])
                wave = (amp * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
                mix = np.stack([wave, wave], axis=1)
                out.append({"mix": mix, "taps": {}})
            return out

        def close(self) -> None:
            pass

    monkeypatch.setattr(eeb.hfm, "Renderer", _FakeRenderer)

    sections = [100.0, 250.0, 420.0]
    dur_s = 7.5
    payload = eeb.export_explainer_bundle(
        run_dir=run_dir,
        rpp_path=rpp_path,
        out_dir=out_dir,
        sections=sections,
        dur_s=dur_s,
        steps=4,
        grid_n=3,
        device="cpu",
        dry_run=True,
        skip_audio=False,
        workers=2,
    )

    assert captured_jobs, "Expected render_batch to receive jobs"
    seen_t0 = sorted({float(j["t0_s"]) for j in captured_jobs})
    assert seen_t0 == sections, f"Expected distinct section t0_s {sections}, got {seen_t0}"
    assert all(float(j["dur_s"]) == dur_s for j in captured_jobs)

    # Verify per-section buckets carry distinct audio URLs and distinct measured LUFS values.
    sec_buckets = payload["sections"]
    assert len(sec_buckets) == 3
    step0_urls = [sb["traj_clips"][0]["audio_url"] for sb in sec_buckets]
    assert len(set(step0_urls)) == 3
    assert step0_urls[0].startswith("clips/s_0140_")
    assert step0_urls[1].startswith("clips/s_0410_")
    assert step0_urls[2].startswith("clips/s_0700_")
    step0_lufs = [sb["traj_clips"][0]["lufs_i"] for sb in sec_buckets]
    assert len(set(step0_lufs)) == 3, f"Expected distinct LUFS per section, got {step0_lufs}"
