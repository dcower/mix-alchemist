"""Smooth Interior-Bounded Parameter Helpers & Base Module (`mix_alchemist.engine.bounded_param`).

Prevents zero-gradient dead-clamp / `torch.minimum` boundary traps on learnable
differentiable DSP parameters while preserving exact neutral-init parity and
existing `state_dict` layouts (`lo`, `hi`, `raw_u`).
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def bounded_sigmoid(
    raw: torch.Tensor,
    lo: float | torch.Tensor,
    hi: float | torch.Tensor,
) -> torch.Tensor:
    """Map unconstrained `raw` smoothly into the open interval `(lo, hi)` with live gradients everywhere."""
    lo_t = torch.as_tensor(lo, dtype=raw.dtype, device=raw.device)
    hi_t = torch.as_tensor(hi, dtype=raw.dtype, device=raw.device)
    return lo_t + torch.sigmoid(raw) * (hi_t - lo_t)


def inv_bounded_sigmoid(
    val: float | torch.Tensor,
    lo: float | torch.Tensor,
    hi: float | torch.Tensor,
    *,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Invert `bounded_sigmoid` safely inside `(eps, 1 - eps)` so Step-0 logits stay strictly interior."""
    if not (0.0 < float(eps) < 0.5):
        raise ValueError(f"eps must lie in (0, 0.5), got {eps}")
    val_t = torch.as_tensor(val, dtype=torch.float32)
    lo_t = torch.as_tensor(lo, dtype=val_t.dtype, device=val_t.device)
    hi_t = torch.as_tensor(hi, dtype=val_t.dtype, device=val_t.device)
    span = (hi_t - lo_t).clamp(min=1e-6)
    u = torch.clamp((val_t - lo_t) / span, float(eps), 1.0 - float(eps))
    return torch.log(u / (1.0 - u))


def bounded_tanh_asym(
    raw_delta: torch.Tensor,
    down_cap: float | torch.Tensor,
    up_cap: float | torch.Tensor,
    *,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Smooth C^1 asymmetric saturation into `(-down_cap, +up_cap)` with slope 1 at 0 and non-zero grad everywhere."""
    up = torch.as_tensor(up_cap, dtype=raw_delta.dtype, device=raw_delta.device).clamp(
        min=float(eps)
    )
    dn = torch.as_tensor(down_cap, dtype=raw_delta.dtype, device=raw_delta.device).clamp(
        min=float(eps)
    )
    return torch.where(
        raw_delta >= 0.0,
        up * torch.tanh(raw_delta / up),
        dn * torch.tanh(raw_delta / dn),
    )


def soft_min_cap(
    raw: torch.Tensor,
    cap: float | torch.Tensor,
    *,
    eps: float = 1e-4,
    use_fast_tanh: bool = False,
) -> torch.Tensor:
    """Smooth non-negative upper cap `cap * tanh(relu(raw) / max(cap, eps))`.

    Replaces hard `torch.minimum(cap, raw)` on learnable caps so both `raw` and `cap`
    retain smooth, non-zero gradients across the entire active regime. Set
    `use_fast_tanh=True` for bit-exact parity with JSFX rational `fast_tanh`.
    """
    cap_t = torch.as_tensor(cap, dtype=raw.dtype, device=raw.device)
    denom = cap_t.clamp(min=float(eps))
    z = F.relu(raw) / denom
    if use_fast_tanh:
        zc = torch.clamp(z, -3.0, 3.0)
        th = zc * (27.0 + zc * zc) / (27.0 + 9.0 * zc * zc)
        return cap_t * th
    return cap_t * torch.tanh(z)


def interior_gate(
    raw: torch.Tensor,
    *,
    lo: float = 0.0,
    hi: float = 1.0,
    power: float = 1.0,
    grad_floor: float = 1e-3,
) -> torch.Tensor:
    """Exact-value bounded gate `[lo, hi]` with a non-zero straight-through gradient floor at boundaries.

    Forward value equals `lo + (hi - lo) * clamp((raw - lo) / (hi - lo), 0, 1) ** power`
    bit-identically (preserving exact neutral bypass at `raw == lo`), while guaranteeing
    `d(out)/d(raw) >= grad_floor > 0` even if `raw` sits at `lo` or `hi`.
    """
    span = float(hi) - float(lo)
    if span <= 0.0:
        raise ValueError(f"interior_gate requires hi > lo, got lo={lo}, hi={hi}")
    u = torch.clamp((raw - float(lo)) / span, 0.0, 1.0)
    y_val = float(lo) + span * (u.pow(float(power)) if float(power) != 1.0 else u)
    gf = float(grad_floor)
    if gf <= 0.0:
        return y_val
    return y_val + gf * (raw - raw.detach())


class BoundedParamModule(nn.Module):
    """Shared base class for sigmoid-bounded named DSP parameters (`lo`, `hi`, `raw_u`)."""

    def _init_rails(
        self,
        rails: Sequence[tuple[str, float, float, float]],
        dev: torch.device | str,
        *,
        u_eps: float = 0.02,
    ) -> None:
        device = torch.device(dev)
        self.keys: tuple[str, ...] = tuple(k for k, *_ in rails)
        lo = torch.tensor([float(a) for _, a, _, _ in rails], dtype=torch.float32, device=device)
        hi = torch.tensor([float(b) for _, _, b, _ in rails], dtype=torch.float32, device=device)
        df = torch.tensor([float(c) for _, _, _, c in rails], dtype=torch.float32, device=device)
        self.register_buffer("lo", lo)
        self.register_buffer("hi", hi)
        self.raw_u = nn.Parameter(inv_bounded_sigmoid(df, lo, hi, eps=float(u_eps)))

    def decode(self) -> dict[str, torch.Tensor]:
        vals = bounded_sigmoid(self.raw_u, self.lo, self.hi)
        return {k: vals[i] for i, k in enumerate(self.keys)}

    @torch.no_grad()
    def set_param_values(self, values: Mapping[str, float]) -> None:
        """Set physical parameter values into `raw_u` (clamped inside open rail bounds)."""
        for k, v in values.items():
            if k not in self.keys:
                continue
            idx = self.keys.index(k)
            lo_v, hi_v = float(self.lo[idx].item()), float(self.hi[idx].item())
            u = max(1e-6, min(1.0 - 1e-6, (float(v) - lo_v) / max(hi_v - lo_v, 1e-6)))
            self.raw_u.data[idx] = math.log(u / (1.0 - u))

    def export_params(self) -> dict[str, float]:
        with torch.no_grad():
            return {k: round(float(v.item()), 4) for k, v in self.decode().items()}


__all__ = [
    "BoundedParamModule",
    "bounded_sigmoid",
    "inv_bounded_sigmoid",
    "bounded_tanh_asym",
    "soft_min_cap",
    "interior_gate",
]
