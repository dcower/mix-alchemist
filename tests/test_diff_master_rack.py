"""Fast CPU-only unit tests for `CleanMasterRackV2` (`diff_master_rack.py`)."""

from __future__ import annotations

import torch

from mix_alchemist.engine.diff_bus_stage import CleanMasterRackV2 as BusStageRack
from mix_alchemist.engine.diff_master_rack import (
    CLEAN_MASTER_JSFX,
    CleanMasterRack,
    CleanMasterRackV2,
)


def _make_rack(use_oversampling: bool = False) -> CleanMasterRackV2:
    return CleanMasterRackV2(
        sr=44100,
        safe_ceiling_dbtp=-1.02,
        use_oversampling=use_oversampling,
        max_os_factor=2,
        device="cpu",
    )


def test_reexport_identity_and_jsfx_tuple() -> None:
    assert BusStageRack is CleanMasterRackV2
    assert CleanMasterRack is CleanMasterRackV2
    assert len(CLEAN_MASTER_JSFX) == 6


def test_forward_backward_batch2_and_param_export() -> None:
    torch.manual_seed(0)
    rack = _make_rack(use_oversampling=False)
    x = 0.1 * torch.randn(2, 1, 2, 2048, dtype=torch.float32)

    y, decoded = rack(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    assert len(decoded) == len(rack.keys)

    loss = y.pow(2).mean()
    loss.backward()
    assert rack.raw_u.grad is not None
    assert torch.isfinite(rack.raw_u.grad).all()
    assert rack.raw_u.grad.abs().sum().item() > 0.0

    params = rack.export_params()
    assert set(params.keys()) == set(rack.keys)
    assert all(isinstance(v, float) for v in params.values())

    ops = rack.to_recipe_ops(fast_screen=True)
    assert len(ops) == len(CLEAN_MASTER_JSFX)
    assert [op["js_path"] for op in ops] == list(CLEAN_MASTER_JSFX)
    assert all(isinstance(op.get("sliders"), list) and op["sliders"] for op in ops)


def test_zero_input_stability_and_ref_rails() -> None:
    rack = _make_rack(use_oversampling=False)
    zeros = torch.zeros(2, 1, 2, 2048, dtype=torch.float32)
    y, _ = rack(zeros)
    assert y.shape == zeros.shape
    assert torch.isfinite(y).all()
    assert y.abs().max().item() < 1e-3

    applied = rack.apply_ref_rails({"mid_triode_pct": 12.0, "sub_shave_db": 0.5})
    assert "mid_triode_pct" in applied
    assert applied["mid_triode_pct"] <= 12.0 + 1e-4
    assert applied["sub_shave_db"] <= 0.5 + 1e-4
