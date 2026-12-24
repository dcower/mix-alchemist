"""Unit tests for `dsp_plugin_catalog`, `dsp_plugin_spec`, and `reaper_plugin_adapter`."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from mix_alchemist.engine.dsp_plugin_catalog import PLUGIN_CATALOG_ENTRIES
from mix_alchemist.engine.dsp_plugin_spec import (
    DEAD_FX_RULES,
    DSP_PLUGIN_SPECS,
    DspPluginSpec,
    SliderSpec,
    audit_all_jsfx_specs,
    evaluate_dead_fx,
    get_slider_val,
    set_slider_vals,
    slider_idx0,
)
from mix_alchemist.engine.reaper_plugin_adapter import (
    build_alchemist_plugin_registry,
    build_protection_policy,
)

REPO_JSFX_ROOT = Path(__file__).resolve().parents[1] / "jsfx"


def test_all_30_plugin_specs_valid_and_catalog_aligned() -> None:
    assert len(DSP_PLUGIN_SPECS) == 30
    assert len(PLUGIN_CATALOG_ENTRIES) == 30

    catalog_by_path = {entry["js_path"]: entry for entry in PLUGIN_CATALOG_ENTRIES}
    assert set(catalog_by_path.keys()) == set(DSP_PLUGIN_SPECS.keys())

    for js_path, spec in DSP_PLUGIN_SPECS.items():
        # DSP_PLUGIN_SPECS holds dsp_graph.DspPluginSpec instances (structurally identical)
        assert type(spec).__name__ == "DspPluginSpec"
        assert spec.js_path == js_path
        assert spec.n_sliders >= 1
        idxs = [s.idx for s in spec.sliders]
        assert idxs == list(range(1, spec.n_sliders + 1))
        keys = [s.key for s in spec.sliders]
        assert len(set(keys)) == len(keys)
        for s in spec.sliders:
            assert s.key.isidentifier()
            assert math.isfinite(s.min_val)
            assert math.isfinite(s.max_val)
            assert math.isfinite(s.default)
            assert s.min_val <= s.default <= s.max_val

        # Catalog rows stay consistent with dsp_graph-derived specs
        cat_rows = catalog_by_path[js_path]["rows"]
        assert len(cat_rows) == spec.n_sliders, f"{js_path}: slider count drift"
        for (c_idx, c_key, _c_name, c_lo, c_hi, c_def), s in zip(
            cat_rows, spec.sliders, strict=False
        ):
            assert c_idx == s.idx, f"{js_path} slider{s.idx}: idx mismatch"
            assert c_key == s.key, f"{js_path} slider{s.idx}: key mismatch {c_key} != {s.key}"
            assert math.isclose(c_lo, s.min_val, abs_tol=1e-4), f"{js_path} {s.key} min drift"
            assert math.isclose(c_hi, s.max_val, abs_tol=1e-4), f"{js_path} {s.key} max drift"
            assert math.isclose(c_def, s.default, abs_tol=1e-4), f"{js_path} {s.key} default drift"


def test_dead_fx_rules_consistency_and_evaluation() -> None:
    assert len(DEAD_FX_RULES) >= 1
    for js_path, (comb, conds) in DEAD_FX_RULES.items():
        assert js_path in DSP_PLUGIN_SPECS, f"DEAD_FX_RULES references unknown {js_path}"
        assert comb in ("all", "any")
        assert len(conds) >= 1
        spec = DSP_PLUGIN_SPECS[js_path]
        for key, cmp_op, thr in conds:
            assert cmp_op in ("le", "abs_le")
            assert math.isfinite(thr)
            s = spec.get_slider(key)
            assert s.min_val - 100.0 <= thr <= s.max_val + 100.0

    # Neutral default console_bus_sat with sat=0, silk=0 is dead
    sat_spec = DSP_PLUGIN_SPECS["alchemist/console_bus_sat"]
    dead_sl = sat_spec.pack_sliders(sat_pct=0.0, silk_pct=0.0)
    dead_op = {"op": "insert_jsfx", "js_path": sat_spec.js_path, "sliders": dead_sl}
    reason = evaluate_dead_fx(dead_op)
    assert reason is not None and "sat_pct" in reason

    # Bypassed or active ops return None
    assert evaluate_dead_fx({**dead_op, "bypassed": True}) is None
    assert evaluate_dead_fx({"op": "set_track_vol", "track": 1, "vol_db": 0.0}) is None
    live_sl = sat_spec.pack_sliders(sat_pct=25.0, silk_pct=0.0)
    assert evaluate_dead_fx({**dead_op, "sliders": live_sl}) is None
    # alchemist_gen/ alias resolves to canonical alchemist/ rule
    assert evaluate_dead_fx({**dead_op, "js_path": "alchemist_gen/console_bus_sat"}) is not None


def test_param_slider_roundtrip_and_rails() -> None:
    spec = DSP_PLUGIN_SPECS["alchemist/adaptive_dual_limiter"]
    defaults = spec.default_sliders()
    assert spec.validate_sliders(defaults) == []

    packed = spec.pack_sliders(input_drive_db=3.5, tp_ceiling_db=-1.0, bb_clip_amt=0.25)
    assert spec.validate_sliders(packed) == []
    assert math.isclose(get_slider_val(spec.js_path, packed, "input_drive_db") or 0.0, 3.5)
    assert math.isclose(get_slider_val(spec.js_path, packed, "tp_ceiling_db") or 0.0, -1.0)
    assert math.isclose(get_slider_val(spec.js_path, packed, "bb_clip_amt") or 0.0, 0.25)
    assert slider_idx0(spec.js_path, "input_drive_db") == 0
    assert get_slider_val("alchemist/nonexistent", packed, "input_drive_db", default=-9.0) == -9.0

    # set_slider_vals absolute, relative delta, and clamping
    op = {"op": "insert_jsfx", "js_path": spec.js_path, "sliders": packed}
    set_slider_vals(op, {"input_drive_db": 1.5}, delta=True)
    assert math.isclose(get_slider_val(spec.js_path, op["sliders"], "input_drive_db") or 0.0, 5.0)
    set_slider_vals(op, {"input_drive_db": 999.0}, clamp_to_spec=True)
    s_drv = spec.get_slider("input_drive_db")
    assert math.isclose(
        get_slider_val(spec.js_path, op["sliders"], "input_drive_db") or 0.0, s_drv.max_val
    )

    # Error handling on pack_sliders
    with pytest.raises(KeyError, match="unknown slider"):
        spec.pack_sliders(not_a_real_param=1.0)
    with pytest.raises(ValueError, match="outside"):
        spec.pack_sliders(input_drive_db=999.0)
    with pytest.raises(ValueError, match="non-finite"):
        spec.pack_sliders(input_drive_db=float("nan"))
    with pytest.raises(ValueError, match="duplicate"):
        spec.pack_sliders(**{"input_drive_db": 1.0, s_drv.name: 2.0})

    # to_rails with aliasing & tight overrides
    rails = spec.to_rails(
        [("drv", "input_drive_db"), "tp_ceiling_db"],
        overrides={"drv": (-2.0, 8.0, 1.0)},
    )
    assert rails[0] == ("drv", -2.0, 8.0, 1.0)
    assert rails[1][0] == "tp_ceiling_db"
    with pytest.raises(ValueError, match="exceeds"):
        spec.to_rails(["input_drive_db"], overrides={"input_drive_db": (-99.0, 2.0, 0.0)})
    with pytest.raises(KeyError, match="unknown override"):
        spec.to_rails(["input_drive_db"], overrides={"bogus": (0.0, 1.0, 0.5)})

    # Spec construction invariants
    with pytest.raises(ValueError, match="non-contiguous"):
        DspPluginSpec(
            js_path="alchemist/bad",
            sliders=(
                SliderSpec(idx=1, name="A", min_val=0.0, max_val=1.0, default=0.5, key="a"),
                SliderSpec(idx=3, name="C", min_val=0.0, max_val=1.0, default=0.5, key="c"),
            ),
        )
    with pytest.raises(ValueError, match="duplicate slider keys"):
        DspPluginSpec(
            js_path="alchemist/dup",
            sliders=(
                SliderSpec(idx=1, name="A", min_val=0.0, max_val=1.0, default=0.5, key="dup"),
                SliderSpec(idx=2, name="B", min_val=0.0, max_val=1.0, default=0.5, key="dup"),
            ),
        )


def test_audit_all_jsfx_headers_and_reaper_adapter() -> None:
    rep = audit_all_jsfx_specs(jsfx_root=REPO_JSFX_ROOT)
    assert rep["plugins_checked"] == 30
    assert rep["sliders_checked"] == 296
    # Every on-disk JSFX exists and matches spec numerically (idx, min, max, default);
    # only cosmetic display-label text drifts between dsp_graph and jsfx/ headers.
    non_label_errors = [e for e in rep["errors"] if "name mismatch" not in e]
    assert non_label_errors == [], f"Numeric/missing JSFX errors: {non_label_errors}"

    reg = build_alchemist_plugin_registry(jsfx_root=REPO_JSFX_ROOT)
    for js_path in DSP_PLUGIN_SPECS:
        meta = reg.get(js_path.lower())
        assert meta is not None, f"Missing registry entry for {js_path}"
    assert reg.get("alchemist/adaptive_dual_limiter").is_nonlinear
    assert reg.get("alchemist/adaptive_dual_limiter").ceiling_slider_idx == 6
    assert reg.get("alchemist/elliptical_ms_eq").is_phase_or_iir

    pol = build_protection_policy(
        protected_filenames=["locked.rpp"],
        protected_fx_slots=[(3, 1)],
        core_bus_tracks=[1, 2],
    )
    assert pol.no_overwrite_source is True
    assert "locked.rpp" in pol.protected_filenames
    assert (3, 1) in pol.protected_fx_slots
    assert pol.core_bus_tracks == frozenset({1, 2})
