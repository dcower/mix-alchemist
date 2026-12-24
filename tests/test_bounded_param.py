"""Unit tests for `mix_alchemist.engine.bounded_param` and rail/fixed-param integration."""

from __future__ import annotations

import math

import pytest
import torch

from mix_alchemist.engine.bounded_param import (
    BoundedParamModule,
    bounded_sigmoid,
    bounded_tanh_asym,
    interior_gate,
    inv_bounded_sigmoid,
    soft_min_cap,
)
from mix_alchemist.engine.diff_deharsh import DiffSpectralDeharsh
from mix_alchemist.engine.diff_p1_studio import DiffSplitBandBass


class _DummyBounded(BoundedParamModule):
    """Minimal concrete `BoundedParamModule` for direct unit testing."""

    def __init__(
        self,
        rails: list[tuple[str, float, float, float]],
        *,
        u_eps: float = 0.02,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        self._init_rails(rails, device, u_eps=u_eps)


def test_bounded_sigmoid_roundtrip_and_gradients() -> None:
    lo = torch.tensor([-12.0, 0.0, 100.0])
    hi = torch.tensor([6.0, 100.0, 5000.0])
    target = torch.tensor([-3.5, 25.0, 1200.0])

    raw = inv_bounded_sigmoid(target, lo, hi, eps=1e-4)
    decoded = bounded_sigmoid(raw, lo, hi)
    assert torch.allclose(decoded, target, atol=1e-3, rtol=1e-4)

    # Out-of-range targets clamp strictly inside (eps, 1 - eps)
    raw_lo = inv_bounded_sigmoid(torch.tensor([-999.0, -5.0, 0.0]), lo, hi, eps=1e-3)
    raw_hi = inv_bounded_sigmoid(torch.tensor([999.0, 500.0, 99999.0]), lo, hi, eps=1e-3)
    dec_lo = bounded_sigmoid(raw_lo, lo, hi)
    dec_hi = bounded_sigmoid(raw_hi, lo, hi)
    assert torch.all(dec_lo > lo) and torch.all(dec_hi < hi)

    # Live finite gradients inside and near rails
    for mag in (0.0, 4.0, 8.0):
        x = torch.tensor([-mag, 0.0, mag], dtype=torch.float32, requires_grad=True)
        y = bounded_sigmoid(x, lo, hi).sum()
        y.backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()
        assert torch.all(x.grad > 0.0)

    with pytest.raises(ValueError, match="eps"):
        inv_bounded_sigmoid(0.5, 0.0, 1.0, eps=0.0)
    with pytest.raises(ValueError, match="eps"):
        inv_bounded_sigmoid(0.5, 0.0, 1.0, eps=0.5)


def test_bounded_tanh_asym_invariants() -> None:
    raw = torch.tensor([-6.0, -1.0, 0.0, 1.0, 6.0], requires_grad=True)
    y = bounded_tanh_asym(raw, down_cap=3.0, up_cap=6.0)
    assert torch.all(y > -3.0001) and torch.all(y < 6.0001)
    assert math.isclose(float(y[2].item()), 0.0, abs_tol=1e-7)
    y.sum().backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()
    assert math.isclose(float(raw.grad[2].item()), 1.0, abs_tol=1e-5)
    assert torch.all(raw.grad > 0.0)

    # Extreme saturation stays strictly within (-down_cap, +up_cap) with finite grads
    ext = torch.tensor([-100.0, 100.0], requires_grad=True)
    ye = bounded_tanh_asym(ext, down_cap=3.0, up_cap=6.0)
    assert torch.all(ye > -3.0001) and torch.all(ye < 6.0001)
    ye.sum().backward()
    assert ext.grad is not None and torch.isfinite(ext.grad).all()


def test_soft_min_cap_smooth_and_fast_tanh() -> None:
    for use_fast in (False, True):
        raw = torch.tensor([-2.0, 0.0, 0.5, 2.0, 10.0], requires_grad=True)
        cap = torch.tensor(3.0, requires_grad=True)
        y = soft_min_cap(raw, cap, use_fast_tanh=use_fast)
        y_det = y.detach()
        assert float(y_det[0].item()) == 0.0
        assert float(y_det[1].item()) == 0.0
        assert torch.all(y_det <= float(cap.detach().item()) + 1e-6)
        assert torch.all(y_det[2:] > 0.0)
        assert float(y_det[2].item()) < float(y_det[3].item()) <= float(y_det[4].item()) + 1e-6
        y.sum().backward()
        assert raw.grad is not None and torch.isfinite(raw.grad).all()
        assert cap.grad is not None and torch.isfinite(cap.grad).all()


def test_interior_gate_exact_value_and_grad_floor() -> None:
    raw = torch.tensor([-1.0, 0.0, 0.5, 1.0, 2.5], requires_grad=True)
    y = interior_gate(raw, lo=0.0, hi=1.0, power=2.0, grad_floor=1e-3)
    expected = torch.tensor([0.0, 0.0, 0.25, 1.0, 1.0])
    assert torch.allclose(y, expected, atol=1e-7)
    y.sum().backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()
    assert torch.all(raw.grad >= 1e-3 - 1e-7)

    with pytest.raises(ValueError, match="hi > lo"):
        interior_gate(torch.tensor(0.0), lo=1.0, hi=1.0)


def test_bounded_param_module_state_roundtrip_and_clamping() -> None:
    rails = [
        ("gain_db", -12.0, 6.0, 0.0),
        ("mix_pct", 0.0, 100.0, 100.0),
        ("freq_hz", 50.0, 500.0, 120.0),
    ]
    mod = _DummyBounded(rails, u_eps=0.02)
    dec0 = mod.decode()
    assert set(dec0.keys()) == {"gain_db", "mix_pct", "freq_hz"}
    assert abs(float(dec0["gain_db"].item()) - 0.0) < 1e-3
    # Rail-edge init (mix_pct=100.0 at hi=100.0) stays strictly interior
    assert 95.0 < float(dec0["mix_pct"].item()) < 100.0

    # set_param_values clamps out-of-bounds values inside open interval & ignores unknown keys
    mod.set_param_values({"gain_db": -999.0, "mix_pct": 50.0, "freq_hz": 9999.0, "unknown": 1.0})
    dec1 = mod.decode()
    assert -12.0 < float(dec1["gain_db"].item()) < -11.99
    assert math.isclose(float(dec1["mix_pct"].item()), 50.0, abs_tol=1e-2)
    assert 499.9 < float(dec1["freq_hz"].item()) < 500.0

    exported = mod.export_params()
    assert set(exported.keys()) == {"gain_db", "mix_pct", "freq_hz"}
    assert all(isinstance(v, float) and math.isfinite(v) for v in exported.values())

    # state_dict / load_state_dict roundtrip
    sd = {k: v.clone() for k, v in mod.state_dict().items()}
    mod2 = _DummyBounded(rails, u_eps=0.02)
    mod2.load_state_dict(sd)
    assert mod2.export_params() == exported

    # Gradients remain finite and non-zero even right near rails
    mod.zero_grad()
    loss = sum(v for v in mod.decode().values())
    loss.backward()
    assert mod.raw_u.grad is not None
    assert torch.isfinite(mod.raw_u.grad).all()
    assert torch.all(mod.raw_u.grad > 0.0)


def test_rail_overrides_and_fixed_params_integration() -> None:
    torch.manual_seed(0)
    # DiffSplitBandBass applies rail_overrides over dsp_graph plugin defaults
    bass_mod = DiffSplitBandBass(sr=44100, device="cpu")
    dec = bass_mod.decode()
    assert float(dec["sub_ratio"].item()) >= 1.0 - 1e-4
    assert float(dec["mud_max_db"].item()) <= 6.0 + 1e-4
    x = 0.2 * torch.randn(1, 2, 512)
    y = bass_mod(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    y.pow(2).mean().backward()
    assert bass_mod.raw_u.grad is not None and torch.isfinite(bass_mod.raw_u.grad).all()

    # DiffSpectralDeharsh(learnable=False) applies fixed_params and freezes raw_u
    deharsh_fixed = DiffSpectralDeharsh(sr=44100, learnable=False, device="cpu")
    assert not deharsh_fixed._compiled.raw_u.requires_grad
    y_fix = deharsh_fixed(x)
    assert y_fix.shape == x.shape and torch.isfinite(y_fix).all()

    # learnable=True enables gradients on bounded params
    deharsh_learn = DiffSpectralDeharsh(sr=44100, learnable=True, device="cpu")
    assert deharsh_learn._compiled.raw_u.requires_grad
    y_lrn = deharsh_learn(x)
    assert y_lrn.shape == x.shape and torch.isfinite(y_lrn).all()
    y_lrn.pow(2).mean().backward()
    assert deharsh_learn._compiled.raw_u.grad is not None
    assert torch.isfinite(deharsh_learn._compiled.raw_u.grad).all()
