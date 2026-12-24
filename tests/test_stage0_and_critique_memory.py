"""Regression tests for Stage-0 neutralization audit, critique memory, and explainer CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from mix_alchemist.engine import mix_critique, stage0_neutralize_audit
from mix_alchemist.reporting import export_explainer_bundle as eeb


def test_stage0_neutralize_audit_on_synthetic_rpp(tmp_path: Path) -> None:
    rpp = tmp_path / "mini.rpp"
    rpp.write_text(
        "<REAPER_PROJECT 0.1\n"
        "  <MASTERFXLIST\n"
        '    <JS "alchemist/adaptive_dual_limiter" ""\n'
        "    >\n"
        "  >\n"
        "  <TRACK\n"
        '    NAME "Guitars Bus"\n'
        "    ISBUS 1 1\n"
        "    <FXCHAIN\n"
        '      <JS "alchemist/vca_glue_clip" ""\n'
        "      >\n"
        "    >\n"
        "  >\n"
        ">\n",
        encoding="utf-8",
    )
    rep = stage0_neutralize_audit.audit_input_neutralize(rpp)
    d = rep.to_dict()
    assert isinstance(d, dict)
    assert rep.active_bus_master_fx >= 1
    assert stage0_neutralize_audit.format_neutralize_preview(rep)


def test_load_critique_memory_bounds_values(tmp_path: Path) -> None:
    mem = tmp_path / "critique_memory.json"
    mem.write_text(
        json.dumps(
            [
                {"stem": "bass", "band": "mids", "direction": -1.5, "strength": 1.2},
                {"stem": "guitars", "band": "air", "direction": 0.0, "strength": 0.5},
            ]
        ),
        encoding="utf-8",
    )
    res = mix_critique.load_critique_memory(mem, max_abs_direction=0.75, max_strength=0.85)
    assert len(res) == 1
    assert res[0].stem == "bass"
    assert res[0].band == "mids"
    assert res[0].direction == -0.75
    assert res[0].strength == 0.85


def test_explainer_bundle_help_and_paths() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "mix_alchemist.reporting.export_explainer_bundle", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--run-dir" in proc.stdout
    from mix_alchemist.engine.reaper_plugin_adapter import find_jsfx_root

    cards = eeb._build_dual_inspector([])
    assert len(cards) >= 1
    has_jsfx = (find_jsfx_root() / "alchemist").is_dir()
    for card in cards:
        assert not card["py_code"].startswith("// Source not found:")
        if has_jsfx:
            assert not card["js_code"].startswith("// Source not found:")
    assert (eeb._PACKAGE_ROOT / "templates" / "explainer_template.html").is_file()


def test_mix_score_v3_and_linter_lazy_imports() -> None:
    from mix_alchemist.engine import mix_score_v3
    from mix_alchemist.engine.pipeline.windowing import _lazy

    assert mix_score_v3.HeldOutPerceptualHub is not None
    linter = _lazy("linter", pkg="reaper_kit.rpp", required=True)
    assert callable(linter.lint_recipe)
    assert callable(linter.audit_recipe_artist_fx_touches)
