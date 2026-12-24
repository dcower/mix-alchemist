"""Differentiable Clarke-adjoint AR envelopes, Blelloch scan, Cytomic FFT LTI & ADAA1/OS2x ops.

Provides O(1)-graph-depth asymmetric 1-pole AR envelopes via a zero-copy Apple Silicon Metal
shader (`torch.mps.compile_shader`), a multi-threaded C++17 float64-adjoint backend, and a
pure-PyTorch CPU fallback, plus Cytomic half-angle FFT filters (zero <300 Hz float32 pole
cancellation), closed-form ADAA1 antiderivatives, and 2x Kaiser FIR polyphase oversampling.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import math
import subprocess
import threading
from pathlib import Path
from typing import Callable

import numpy as np
import scipy.signal as sig
import torch
import torch.nn.functional as F

_LOG = logging.getLogger(__name__)

_METAL_SRC = r"""
#include <metal_stdlib>
using namespace metal;
kernel void ar_env_fwd(device const float* x [[buffer(0)]], device const float* a_att [[buffer(1)]],
    device const float* a_rel [[buffer(2)]], device const float* init_y [[buffer(3)]],
    device float* y [[buffer(4)]], device const int* p [[buffer(5)]], uint s [[thread_position_in_grid]]) {
    int S = p[0], N = p[1], dir = p[2], tv = p[3]; if ((int)s >= S) return;
    int b = (int)s * N; float aa = a_att[s], arc = tv ? 0.0f : a_rel[s], st = init_y[s];
    for (int t = 0; t < N; ++t) {
        float xt = x[b + t], ar = tv ? a_rel[b + t] : arc;
        float a = ((dir > 0) ? (xt > st) : (xt < st)) ? aa : ar;
        st = a * st + (1.0f - a) * xt; y[b + t] = st;
    }
}
kernel void ar_env_bwd(device const float* x [[buffer(0)]], device const float* y [[buffer(1)]],
    device const float* gy [[buffer(2)]], device const float* a_att [[buffer(3)]],
    device const float* a_rel [[buffer(4)]], device const float* init_y [[buffer(5)]],
    device float* gx [[buffer(6)]], device float* gaa [[buffer(7)]], device float* gar [[buffer(8)]],
    device const int* p [[buffer(9)]], uint s [[thread_position_in_grid]]) {
    int S = p[0], N = p[1], dir = p[2], tv = p[3]; if ((int)s >= S) return;
    int b = (int)s * N; float aa = a_att[s], arc = tv ? 0.0f : a_rel[s], y0 = init_y[s];
    float adj = 0.0f, s_aa = 0.0f, s_ar = 0.0f;
    for (int t = N - 1; t >= 0; --t) {
        float xt = x[b + t], yp = (t > 0) ? y[b + t - 1] : y0, ar = tv ? a_rel[b + t] : arc;
        bool att = (dir > 0) ? (xt > yp) : (xt < yp); float a = att ? aa : ar;
        adj += gy[b + t]; gx[b + t] = (1.0f - a) * adj; float da = adj * (yp - xt);
        if (att) { s_aa += da; if (tv) gar[b + t] = 0.0f; }
        else { if (tv) gar[b + t] = da; else s_ar += da; }
        adj *= a;
    }
    gaa[s] = s_aa; if (!tv) gar[s] = s_ar;
}
"""

_CPP_SRC = r"""
#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>
extern "C" {
void cpp_ar_env_fwd(const float* x, const float* a_att, const float* a_rel, const float* iy,
                    float* y, int S, int N, int dir, int tv) {
    auto run = [&](int s0, int s1) {
        for (int s = s0; s < s1; ++s) {
            int b = s * N; float aa = a_att[s], arc = tv ? 0.0f : a_rel[s], st = iy[s];
            const float *xs = x + b, *ars = tv ? (a_rel + b) : nullptr; float* ys = y + b;
            for (int t = 0; t < N; ++t) {
                float xt = xs[t], ar = tv ? ars[t] : arc;
                float a = ((dir > 0) ? (xt > st) : (xt < st)) ? aa : ar;
                st = a * st + (1.0f - a) * xt; ys[t] = st;
            }
        }
    };
    int nt = std::min(S, (int)std::max(1u, std::thread::hardware_concurrency()));
    if (nt <= 1 || (long long)S * N < 65536) { run(0, S); return; }
    std::vector<std::thread> th; th.reserve(nt);
    for (int i = 0; i < nt; ++i) th.emplace_back(run, (i * S) / nt, ((i + 1) * S) / nt);
    for (auto& t : th) t.join();
}
void cpp_ar_env_bwd(const float* x, const float* y, const float* gy, const float* a_att,
                    const float* a_rel, const float* iy, float* gx, float* gaa, float* gar,
                    int S, int N, int dir, int tv) {
    auto run = [&](int s0, int s1) {
        for (int s = s0; s < s1; ++s) {
            int b = s * N; double aa = a_att[s], arc = tv ? 0.0 : a_rel[s], y0 = iy[s];
            const float *xs = x + b, *ys = y + b, *gys = gy + b, *ars = tv ? (a_rel + b) : nullptr;
            float *gxs = gx + b, *gars = tv ? (gar + b) : nullptr;
            double adj = 0.0, s_aa = 0.0, s_ar = 0.0;
            for (int t = N - 1; t >= 0; --t) {
                double xt = xs[t], yp = (t > 0) ? (double)ys[t - 1] : y0, ar = tv ? (double)ars[t] : arc;
                bool att = (dir > 0) ? (xt > yp) : (xt < yp); double a = att ? aa : ar;
                adj += gys[t]; gxs[t] = (float)((1.0 - a) * adj); double da = adj * (yp - xt);
                if (att) { s_aa += da; if (tv) gars[t] = 0.0f; }
                else { if (tv) gars[t] = (float)da; else s_ar += da; }
                adj *= a;
            }
            gaa[s] = (float)s_aa; if (!tv) gar[s] = (float)s_ar;
        }
    };
    int nt = std::min(S, (int)std::max(1u, std::thread::hardware_concurrency()));
    if (nt <= 1 || (long long)S * N < 65536) { run(0, S); return; }
    std::vector<std::thread> th; th.reserve(nt);
    for (int i = 0; i < nt; ++i) th.emplace_back(run, (i * S) / nt, ((i + 1) * S) / nt);
    for (auto& t : th) t.join();
}
}
"""

_INIT_LOCK = threading.Lock()
_METAL_LIB, _METAL_TRIED, _CPP_LIB, _CPP_TRIED = None, False, None, False
_F32P = ctypes.POINTER(ctypes.c_float)
_FFT_TRIG_CACHE: dict[tuple[int, str], tuple[torch.Tensor, ...]] = {}
_OS_FILTER_CACHE: dict[tuple[int, int, float, str], torch.Tensor] = {}


def _get_metal_lib():
    global _METAL_LIB, _METAL_TRIED
    if _METAL_TRIED:
        return _METAL_LIB
    with _INIT_LOCK:
        if not _METAL_TRIED:
            _METAL_TRIED = True
            if torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"):
                try:
                    _METAL_LIB = torch.mps.compile_shader(_METAL_SRC)
                except (RuntimeError, OSError) as exc:
                    _LOG.warning(
                        "Metal AR shader compile failed (%s); falling back to C++/Torch", exc
                    )
                    _METAL_LIB = None
    return _METAL_LIB


def _get_cpp_lib():
    global _CPP_LIB, _CPP_TRIED
    if _CPP_TRIED:
        return _CPP_LIB
    with _INIT_LOCK:
        if not _CPP_TRIED:
            _CPP_TRIED = True
            try:
                cdir = Path(__file__).resolve().parents[1] / ".rpp_cache" / "diff_ar_ops"
                cdir.mkdir(parents=True, exist_ok=True)
                tag = hashlib.sha256(_CPP_SRC.encode("utf-8")).hexdigest()[:12]
                cpp_p, so_p = cdir / f"diff_ar_{tag}.cpp", cdir / f"libdiff_ar_{tag}.so"
                if not so_p.exists():
                    cpp_p.write_text(_CPP_SRC, encoding="utf-8")
                    tmp_so = cdir / f".tmp_{tag}.so"
                    subprocess.run(
                        [
                            "clang++",
                            "-O3",
                            "-shared",
                            "-fPIC",
                            "-std=c++17",
                            "-pthread",
                            str(cpp_p),
                            "-o",
                            str(tmp_so),
                        ],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    tmp_so.replace(so_p)
                lib = ctypes.CDLL(str(so_p))
                lib.cpp_ar_env_fwd.argtypes = [_F32P] * 5 + [ctypes.c_int] * 4
                lib.cpp_ar_env_bwd.argtypes = [_F32P] * 9 + [ctypes.c_int] * 4
                _CPP_LIB = lib
            except (OSError, subprocess.SubprocessError) as exc:
                _LOG.warning("C++ AR kernel compile/load failed (%s); falling back to Torch", exc)
                _CPP_LIB = None
    return _CPP_LIB


class _MetalAREnvFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        a_att: torch.Tensor,
        a_rel: torch.Tensor,
        init_y: torch.Tensor,
        direction: int,
    ):
        x_c = x.contiguous()
        S, N = x_c.shape
        tv = 1 if a_rel.ndim == 2 else 0
        aa_c, ar_c, iy_c = (
            a_att.contiguous().view(S),
            (a_rel.contiguous().view(S, N) if tv else a_rel.contiguous().view(S)),
            init_y.contiguous().view(S),
        )
        y, params = (
            torch.empty_like(x_c),
            torch.tensor([S, N, int(direction), tv], dtype=torch.int32, device=x_c.device),
        )
        _get_metal_lib().ar_env_fwd(x_c, aa_c, ar_c, iy_c, y, params, threads=S)
        ctx.save_for_backward(x_c, y, aa_c, ar_c, iy_c, params)
        ctx.tv = tv
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x_c, y, aa_c, ar_c, iy_c, params = ctx.saved_tensors
        S, N = x_c.shape
        gx, gaa = torch.empty_like(x_c), torch.empty((S,), dtype=x_c.dtype, device=x_c.device)
        gar = torch.empty((S, N) if ctx.tv else (S,), dtype=x_c.dtype, device=x_c.device)
        _get_metal_lib().ar_env_bwd(
            x_c, y, grad_y.contiguous(), aa_c, ar_c, iy_c, gx, gaa, gar, params, threads=S
        )
        return gx, gaa, gar, None, None


class _CppAREnvFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        a_att: torch.Tensor,
        a_rel: torch.Tensor,
        init_y: torch.Tensor,
        direction: int,
    ):
        dev, (S, N), tv = x.device, x.shape, (1 if a_rel.ndim == 2 else 0)
        x_np = np.ascontiguousarray(x.detach().cpu().numpy(), dtype=np.float32)
        aa_np = np.ascontiguousarray(a_att.detach().cpu().numpy().reshape(S), dtype=np.float32)
        ar_np = np.ascontiguousarray(
            a_rel.detach().cpu().numpy().reshape((S, N) if tv else (S,)), dtype=np.float32
        )
        iy_np, y_np = (
            np.ascontiguousarray(init_y.detach().cpu().numpy().reshape(S), dtype=np.float32),
            np.empty_like(x_np),
        )
        _get_cpp_lib().cpp_ar_env_fwd(
            *(a.ctypes.data_as(_F32P) for a in (x_np, aa_np, ar_np, iy_np, y_np)),
            S,
            N,
            int(direction),
            tv,
        )
        ctx.saved_np, ctx.meta = (x_np, y_np, aa_np, ar_np, iy_np), (dev, S, N, int(direction), tv)
        return torch.from_numpy(y_np).to(dev)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x_np, y_np, aa_np, ar_np, iy_np = ctx.saved_np
        dev, S, N, direction, tv = ctx.meta
        gy_np = np.ascontiguousarray(grad_y.detach().cpu().numpy(), dtype=np.float32)
        gx_np, gaa_np, gar_np = (
            np.empty_like(x_np),
            np.empty((S,), dtype=np.float32),
            np.empty((S, N) if tv else (S,), dtype=np.float32),
        )
        _get_cpp_lib().cpp_ar_env_bwd(
            *(
                a.ctypes.data_as(_F32P)
                for a in (x_np, y_np, gy_np, aa_np, ar_np, iy_np, gx_np, gaa_np, gar_np)
            ),
            S,
            N,
            direction,
            tv,
        )
        return (
            torch.from_numpy(gx_np).to(dev),
            torch.from_numpy(gaa_np).to(dev),
            torch.from_numpy(gar_np).to(dev),
            None,
            None,
        )


class _TorchAREnvFn(torch.autograd.Function):
    """Pure-PyTorch float64-adjoint Clarke AR fallback (works on CPU & MPS without compiler)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        a_att: torch.Tensor,
        a_rel: torch.Tensor,
        init_y: torch.Tensor,
        direction: int,
    ):
        S, N, tv = x.shape[0], x.shape[1], (1 if a_rel.ndim == 2 else 0)
        xd, aa, ar, st = (t.detach().cpu().double() for t in (x, a_att, a_rel, init_y))
        st, yd = st.clone(), torch.empty((S, N), dtype=torch.float64)
        for t in range(N):
            xt, art = xd[:, t], (ar[:, t] if tv else ar)
            a = torch.where((xt > st) if direction > 0 else (xt < st), aa, art)
            st = a * st + (1.0 - a) * xt
            yd[:, t] = st
        y = yd.to(device=x.device, dtype=x.dtype)
        ctx.save_for_backward(x, y, a_att, a_rel, init_y)
        ctx.meta = (int(direction), tv)
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x, y, a_att, a_rel, init_y = ctx.saved_tensors
        direction, tv = ctx.meta
        S, N = x.shape
        xd, yd, gyd, aa, ar, y0 = (
            t.detach().cpu().double() for t in (x, y, grad_y, a_att, a_rel, init_y)
        )
        adj, s_aa, s_ar, z = (torch.zeros(S, dtype=torch.float64) for _ in range(4))
        gxd, gard = (
            torch.empty((S, N), dtype=torch.float64),
            (torch.empty((S, N), dtype=torch.float64) if tv else None),
        )
        for t in range(N - 1, -1, -1):
            xt, yp, art = xd[:, t], (yd[:, t - 1] if t > 0 else y0), (ar[:, t] if tv else ar)
            att = (xt > yp) if direction > 0 else (xt < yp)
            a = torch.where(att, aa, art)
            adj = adj + gyd[:, t]
            gxd[:, t] = (1.0 - a) * adj
            da = adj * (yp - xt)
            s_aa = s_aa + torch.where(att, da, z)
            if tv and gard is not None:
                gard[:, t] = torch.where(att, z, da)
            else:
                s_ar = s_ar + torch.where(att, z, da)
            adj = adj * a
        kw = {"device": x.device, "dtype": x.dtype}
        return (
            gxd.to(**kw),
            s_aa.to(**kw),
            (gard.to(**kw) if (tv and gard is not None) else s_ar.to(**kw)),
            None,
            None,
        )


def _as_t(v, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return (
        (v if (v.dtype == dtype and v.device == device) else v.to(device=device, dtype=dtype))
        if isinstance(v, torch.Tensor)
        else torch.tensor(v, dtype=dtype, device=device)
    )


def _prep_ar(x: torch.Tensor, a_att, a_rel, init_val):
    lead, N = x.shape[:-1], x.shape[-1]
    S, sh = (int(math.prod(lead)) if lead else 1), (lead if lead else (1,))
    aa = _as_t(a_att, x.dtype, x.device).expand(sh).reshape(S)
    ar_t = _as_t(a_rel, x.dtype, x.device)
    ar = (
        ar_t.expand(*lead, N).reshape(S, N)
        if (ar_t.ndim == x.ndim and ar_t.shape[-1] == N)
        else ar_t.expand(sh).reshape(S)
    )
    iy = _as_t(init_val, x.dtype, x.device).expand(sh).reshape(S)
    return lead, N, x.reshape(S, N), aa, ar, iy


def ar_env(
    x: torch.Tensor,
    a_att,
    a_rel,
    init_val: float | torch.Tensor = 0.0,
    direction: int = 1,
    backend: str = "auto",
) -> torch.Tensor:
    """Exact O(1)-depth differentiable asymmetric 1-pole AR envelope (Metal / C++ / Torch)."""
    lead, N, x2, aa, ar, iy = _prep_ar(x, a_att, a_rel, init_val)
    bk = backend.lower()
    if bk == "torch":
        fn = _TorchAREnvFn
    elif bk == "cpp" and _get_cpp_lib() is not None:
        fn = _CppAREnvFn
    elif bk in ("auto", "metal") and x.device.type == "mps" and _get_metal_lib() is not None:
        fn = _MetalAREnvFn
    elif _get_cpp_lib() is not None:
        fn = _CppAREnvFn
    else:
        fn = _TorchAREnvFn
    return fn.apply(x2, aa, ar, iy, int(direction)).reshape(*lead, N)


def _safe_pow_hop(a: torch.Tensor, hop: float) -> torch.Tensor:
    return torch.where(a > 1e-7, torch.pow(torch.clamp(a, min=1e-7), hop), torch.zeros_like(a))


def frame_ar_env(
    x: torch.Tensor,
    a_att,
    a_rel,
    *,
    hop: int = 32,
    init_val: float | torch.Tensor = 0.0,
    direction: int = 1,
    pool: str = "avg",
    backend: str = "auto",
) -> torch.Tensor:
    """Zero-copy decimated frame-rate asymmetric AR envelope (`hop=16/32/64/128`)."""
    if hop <= 1 or x.shape[-1] <= hop:
        return ar_env(x, a_att, a_rel, init_val=init_val, direction=direction, backend=backend)
    lead, N = x.shape[:-1], x.shape[-1]
    S, sh = (int(math.prod(lead)) if lead else 1), (lead if lead else (1,))
    x2 = x.reshape(S, N)
    pad = (hop - (N % hop)) % hop
    xp = F.pad(x2, (0, pad), mode="replicate") if pad else x2
    nf = xp.shape[-1] // hop
    xv = xp.view(S, nf, hop)
    xf = (
        xv.amax(dim=-1)
        if pool == "max"
        else (xv.amin(dim=-1) if pool == "min" else xv.mean(dim=-1))
    )
    aa_f = _safe_pow_hop(_as_t(a_att, x.dtype, x.device).expand(sh).reshape(S), float(hop))
    ar_t = _as_t(a_rel, x.dtype, x.device)
    if ar_t.ndim == x.ndim and ar_t.shape[-1] == N:
        ar2 = ar_t.expand(*lead, N).reshape(S, N)
        arp = F.pad(ar2, (0, pad), mode="replicate") if pad else ar2
        ar_f = _safe_pow_hop(arp.view(S, nf, hop).mean(dim=-1), float(hop))
    else:
        ar_f = _safe_pow_hop(ar_t.expand(sh).reshape(S), float(hop))
    iy = _as_t(init_val, x.dtype, x.device).expand(sh).reshape(S)
    yf = ar_env(xf, aa_f, ar_f, init_val=iy, direction=direction, backend=backend)
    return (
        F.interpolate(yf.unsqueeze(1), size=N, mode="linear", align_corners=False)
        .squeeze(1)
        .reshape(*lead, N)
    )


def blelloch_affine_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact O(log2 T) parallel associative scan for `y[t] = a[t] * y[t-1] + b[t]` (`y[-1] = 0`)."""
    T, ca, cb, step = b.shape[-1], a, b, 1
    while step < T:
        ah, bh = ca[..., step:], cb[..., step:]
        ca = torch.cat([ca[..., :step], ah * ca[..., :-step]], dim=-1)
        cb = torch.cat([cb[..., :step], ah * cb[..., :-step] + bh], dim=-1)
        step <<= 1
    return cb


def sym_onepole_scan(
    x: torch.Tensor, a: float | torch.Tensor, init_val: float | torch.Tensor = 0.0
) -> torch.Tensor:
    """Exact symmetric 1-pole smoother `y[t] = a*y[t-1] + (1-a)*x[t]` via Blelloch parallel scan."""
    at = _as_t(a, x.dtype, x.device)
    af = at.unsqueeze(-1).expand_as(x) if at.ndim < x.ndim else at.expand_as(x)
    b, iy = (1.0 - af) * x, _as_t(init_val, x.dtype, x.device)
    if (iy.ndim > 0) or (float(iy.item()) != 0.0):
        iy0 = iy.expand(x.shape[:-1]) if iy.ndim < x.ndim else iy[..., 0]
        b = torch.cat([b[..., :1] + af[..., :1] * iy0.unsqueeze(-1), b[..., 1:]], dim=-1)
    return blelloch_affine_scan(af, b)


# =============================================================================
# Zero-Padded FFT LTI & Cytomic Half-Angle SVF Helpers (Zero <300 Hz Cancellation!)
# =============================================================================
def next_fft_size(n: int, pad: int = 8192) -> int:
    return 1 << int(math.ceil(math.log2(max(2, int(n) + int(pad)))))


def get_fft_trigs(n_fft: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    key = (int(n_fft), str(device))
    if key not in _FFT_TRIG_CACHE:
        w = (2.0 * math.pi / n_fft) * torch.arange(
            n_fft // 2 + 1, dtype=torch.float32, device=device
        )
        _FFT_TRIG_CACHE[key] = (
            torch.cos(w),
            torch.sin(w),
            torch.cos(2.0 * w),
            torch.sin(2.0 * w),
            torch.cos(0.5 * w),
            torch.sin(0.5 * w),
        )
    return _FFT_TRIG_CACHE[key]


def _bf(v, device: torch.device) -> torch.Tensor:
    t = _as_t(v, torch.float32, device)
    return t.unsqueeze(-1) if t.ndim > 0 else t


def cytomic_svf_freqz(
    g: torch.Tensor, k: torch.Tensor | float, m0, m1, m2, ch: torch.Tensor, sh: torch.Tensor
) -> torch.Tensor:
    """Complex64 Cytomic trapezoidal SVF transfer function (half-angle, singularity-free)."""
    c2, s2, sc = ch * ch, sh * sh, sh * ch
    g2_c2 = (g * g) * c2
    dr, di = g2_c2 - s2, (g * k) * sc
    nr, ni = m0 * dr + m2 * g2_c2, (m0 * k + m1) * (g * sc)
    den = dr * dr + di * di + 1e-24
    return torch.complex((nr * dr + ni * di) / den, (ni * dr - nr * di) / den)


def _cytomic_gk(fc_hz, q, sr: float, device: torch.device):
    return torch.tan(
        (math.pi / float(sr)) * torch.clamp(_bf(fc_hz, device), 15.0, 0.44 * sr)
    ), 1.0 / torch.clamp(_bf(q, device), min=0.1)


def cytomic_lp2_freqz(
    fc_hz, sr: float, n_fft: int, device: torch.device, q: float = 0.7071067811865476
) -> torch.Tensor:
    g, k = _cytomic_gk(fc_hz, q, sr, device)
    return cytomic_svf_freqz(g, k, 0.0, 0.0, 1.0, *get_fft_trigs(n_fft, device)[4:])


def cytomic_hp2_freqz(
    fc_hz, sr: float, n_fft: int, device: torch.device, q: float = 0.7071067811865476
) -> torch.Tensor:
    g, k = _cytomic_gk(fc_hz, q, sr, device)
    return cytomic_svf_freqz(g, k, 1.0, -k, -1.0, *get_fft_trigs(n_fft, device)[4:])


def cytomic_ap2_freqz(
    fc_hz, sr: float, n_fft: int, device: torch.device, q: float = 0.7071067811865476
) -> torch.Tensor:
    g, k = _cytomic_gk(fc_hz, q, sr, device)
    return cytomic_svf_freqz(g, k, 1.0, -2.0 * k, 0.0, *get_fft_trigs(n_fft, device)[4:])


def cytomic_bp_freqz(fc_hz, q, sr: float, n_fft: int, device: torch.device) -> torch.Tensor:
    g, k = _cytomic_gk(fc_hz, q, sr, device)
    return cytomic_svf_freqz(g, k, 0.0, k, 0.0, *get_fft_trigs(n_fft, device)[4:])


def cytomic_elliptical_lr4_ap2(
    fc_hz: torch.Tensor, sr: float, n_fft: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact phase-matched LR4 HPF (Side) + AP2 (Mid) in half-angle Cytomic form (exact <300 Hz grads)."""
    hp2 = cytomic_hp2_freqz(fc_hz, sr, n_fft, device)
    return hp2 * hp2, cytomic_ap2_freqz(fc_hz, sr, n_fft, device)


def rbj_lowshelf_coeffs(fc: float, gain_db: torch.Tensor, sr: float = 44100.0):
    A, w0 = (
        torch.pow(10.0, gain_db / 40.0),
        2.0 * math.pi * min(float(fc), 0.45 * float(sr)) / float(sr),
    )
    sA, cw, al = torch.sqrt(A), math.cos(w0), math.sin(w0) * 0.7071067811865476
    a0 = (A + 1.0) + (A - 1.0) * cw + 2.0 * sA * al
    return (
        (A * ((A + 1.0) - (A - 1.0) * cw + 2.0 * sA * al)) / a0,
        (2.0 * A * ((A - 1.0) - (A + 1.0) * cw)) / a0,
        (A * ((A + 1.0) - (A - 1.0) * cw - 2.0 * sA * al)) / a0,
        (-2.0 * ((A - 1.0) + (A + 1.0) * cw)) / a0,
        ((A + 1.0) + (A - 1.0) * cw - 2.0 * sA * al) / a0,
    )


def rbj_highshelf_coeffs(fc: float, gain_db: torch.Tensor, sr: float = 44100.0):
    A, w0 = (
        torch.pow(10.0, gain_db / 40.0),
        2.0 * math.pi * min(float(fc), 0.45 * float(sr)) / float(sr),
    )
    sA, cw, al = torch.sqrt(A), math.cos(w0), math.sin(w0) * 0.7071067811865476
    a0 = (A + 1.0) - (A - 1.0) * cw + 2.0 * sA * al
    return (
        (A * ((A + 1.0) + (A - 1.0) * cw + 2.0 * sA * al)) / a0,
        (-2.0 * A * ((A - 1.0) + (A + 1.0) * cw)) / a0,
        (A * ((A + 1.0) + (A - 1.0) * cw - 2.0 * sA * al)) / a0,
        (2.0 * ((A - 1.0) - (A + 1.0) * cw)) / a0,
        ((A + 1.0) - (A - 1.0) * cw - 2.0 * sA * al) / a0,
    )


def fft_biquad_freqz(b0, b1, b2, a1, a2, n_fft: int, device: torch.device) -> torch.Tensor:
    cw, sw, c2w, s2w, _, _ = get_fft_trigs(n_fft, device)
    b0, b1, b2, a1, a2 = (_bf(v, device) for v in (b0, b1, b2, a1, a2))
    nr, ni, dr, di = (
        b0 + b1 * cw + b2 * c2w,
        -(b1 * sw + b2 * s2w),
        1.0 + a1 * cw + a2 * c2w,
        -(a1 * sw + a2 * s2w),
    )
    den = dr * dr + di * di + 1e-24
    return torch.complex((nr * dr + ni * di) / den, (ni * dr - nr * di) / den)


def fft_apply_lti(x: torch.Tensor, H: torch.Tensor, n_fft: int) -> torch.Tensor:
    return torch.fft.irfft(torch.fft.rfft(x, n=n_fft) * H, n=n_fft)[..., : x.shape[-1]]


# Closed-Form ADAA1 Waveshapers & 2x Kaiser FIR Polyphase Oversampler
_LN3, _FT_F1_3 = math.log(3.0), 0.5 + (4.0 / 3.0) * math.log(4.0)


def apply_adaa1(
    x: torch.Tensor,
    f0_fn: Callable[[torch.Tensor], torch.Tensor],
    F1_fn: Callable[[torch.Tensor], torch.Tensor],
    eps: float = 1e-4,
) -> torch.Tensor:
    """NaN-safe 1st-order ADAA (`0.5`-sample group delay, sanitized backward denominator)."""
    xp = F.pad(x[..., :-1], (1, 0), value=0.0)
    dx = x - xp
    sm = torch.abs(dx) < eps
    return torch.where(
        sm, f0_fn(0.5 * (x + xp)), (F1_fn(x) - F1_fn(xp)) / torch.where(sm, torch.ones_like(dx), dx)
    )


def loudness_shaper_coeffs(
    curve: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    c = torch.clamp(curve * 0.01, -0.5, 0.5)
    D = 0.0625 - 0.25 * c + 0.25 * c * c
    return 1.5 + c, -2.0 * c - D, c - 0.5 + 2.0 * D, -D


def loudness_shaper_f0(x: torch.Tensor, p1, p2, p3, p4, clip_0db: bool = False) -> torch.Tensor:
    u, d = torch.abs(x), F.relu(torch.abs(x) - 1.0)
    y_out = torch.ones_like(u) if clip_0db else (1.0 + 0.5 * (d * d) / (0.5 + d))
    return torch.sign(x) * torch.where(u <= 1.0, u * (p1 + u * (p2 + u * (p3 + u * p4))), y_out)


def loudness_shaper_F1(x: torch.Tensor, p1, p2, p3, p4, clip_0db: bool = False) -> torch.Tensor:
    u, d = torch.abs(x), F.relu(torch.abs(x) - 1.0)
    f1_1 = 0.5 * p1 + (1.0 / 3.0) * p2 + 0.25 * p3 + 0.2 * p4
    f1_out = (
        (f1_1 + d)
        if clip_0db
        else (f1_1 + 0.75 * d + 0.25 * (d * d) + 0.125 * torch.log1p(2.0 * d))
    )
    return torch.where(
        u <= 1.0,
        (u * u) * (0.5 * p1 + u * ((1.0 / 3.0) * p2 + u * (0.25 * p3 + u * 0.2 * p4))),
        f1_out,
    )


def fast_tanh(u: torch.Tensor) -> torch.Tensor:
    uc = torch.clamp(u, -3.0, 3.0)
    u2 = uc * uc
    return uc * (27.0 + u2) / (27.0 + 9.0 * u2)


def fast_tanh_F1(u: torch.Tensor) -> torch.Tensor:
    au = torch.abs(u)
    uc = torch.clamp(au, max=3.0)
    return torch.where(
        au <= 3.0,
        (1.0 / 18.0) * (uc * uc) + (4.0 / 3.0) * (torch.log(3.0 + uc * uc) - _LN3),
        _FT_F1_3 + F.relu(au - 3.0),
    )


def soft_knee_clip(x: torch.Tensor, ceil_v: torch.Tensor, knee_v: torch.Tensor) -> torch.Tensor:
    ax = torch.abs(x)
    head = torch.clamp(ceil_v - knee_v, min=1e-4)
    return torch.sign(x) * torch.where(
        ax <= knee_v, ax, knee_v + head * fast_tanh(F.relu(ax - knee_v) / head)
    )


def even_quad_f0(x: torch.Tensor) -> torch.Tensor:
    return (x * x) / (1.0 + torch.abs(x))


def even_quad_F1(x: torch.Tensor) -> torch.Tensor:
    u = torch.abs(x)
    return torch.sign(x) * (0.5 * u * u - u + torch.log1p(u))


def atan_f0(x: torch.Tensor, g_s: torch.Tensor) -> torch.Tensor:
    return torch.atan(g_s * x) / torch.clamp(g_s, min=1e-4)


def atan_F1(x: torch.Tensor, g_s: torch.Tensor) -> torch.Tensor:
    u = g_s * x
    return (u * torch.atan(u) - 0.5 * torch.log1p(u * u)) / torch.clamp(g_s * g_s, min=1e-8)


def get_kaiser_os_filter(
    factor: int = 2, taps_per_phase: int = 16, beta: float = 9.0, device: torch.device | str = "cpu"
) -> torch.Tensor:
    dev = torch.device(device)
    key = (int(factor), int(taps_per_phase), float(beta), str(dev))
    if key not in _OS_FILTER_CACHE:
        n_taps = factor * taps_per_phase + (1 - (factor * taps_per_phase) % 2)
        _OS_FILTER_CACHE[key] = (
            torch.from_numpy(
                sig.firwin(n_taps, cutoff=0.90 / factor, window=("kaiser", beta)).astype(np.float32)
            )
            .to(dev)
            .view(1, 1, -1)
        )
    return _OS_FILTER_CACHE[key]


def upsample_fir(x: torch.Tensor, factor: int, h: torch.Tensor) -> torch.Tensor:
    y = F.conv_transpose1d(x, h * float(factor), stride=factor, padding=(h.shape[-1] - 1) // 2)
    tgt = x.shape[-1] * factor
    return y[..., :tgt] if y.shape[-1] >= tgt else F.pad(y, (0, tgt - y.shape[-1]))


def downsample_fir(x: torch.Tensor, factor: int, h: torch.Tensor) -> torch.Tensor:
    return F.conv1d(x, h, stride=factor, padding=(h.shape[-1] - 1) // 2)


def apply_os2x(
    x: torch.Tensor,
    fn: Callable[[torch.Tensor], torch.Tensor],
    taps_per_phase: int = 16,
    beta: float = 9.0,
) -> torch.Tensor:
    """Apply nonlinear waveshaper `fn` inside a linear-phase 2x Kaiser FIR polyphase domain."""
    lead, N = x.shape[:-1], x.shape[-1]
    S = int(math.prod(lead)) if lead else 1
    h = get_kaiser_os_filter(2, taps_per_phase=taps_per_phase, beta=beta, device=x.device)
    x2 = upsample_fir(x.reshape(S, 1, N), 2, h).reshape(*lead, N * 2)
    return downsample_fir(fn(x2).reshape(S, 1, N * 2), 2, h).reshape(*lead, N)


SVF_BAND_FREQS_HZ: tuple[float, ...] = (
    35.0,
    70.0,
    140.0,
    280.0,
    560.0,
    1100.0,
    2200.0,
    4200.0,
    7800.0,
    13500.0,
)
SVF_BAND_QS: tuple[float, ...] = (1.35, 1.41, 1.41, 1.41, 1.41, 1.41, 1.41, 1.41, 1.41, 1.25)
SVF_BAND_MAX_DB: float = 2.5


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        dev = torch.device(device)
        return (
            torch.device("cpu")
            if (dev.type == "mps" and not torch.backends.mps.is_available())
            else dev
        )
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _cmul(
    ar: torch.Tensor, ai: torch.Tensor, br: torch.Tensor, bi: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return ar * br - ai * bi, ar * bi + ai * br


def _cdiv(
    ar: torch.Tensor, ai: torch.Tensor, br: torch.Tensor, bi: torch.Tensor, eps: float = 1e-24
) -> tuple[torch.Tensor, torch.Tensor]:
    denom = br * br + bi * bi + eps
    return (ar * br + ai * bi) / denom, (ai * br - ar * bi) / denom


def _svf_ri(
    g: torch.Tensor,
    k: torch.Tensor,
    m0: torch.Tensor | float,
    m1: torch.Tensor | float,
    m2: torch.Tensor | float,
    ch: torch.Tensor,
    sh: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    c2, s2, sc = ch * ch, sh * sh, sh * ch
    g2_c2 = (g * g) * c2
    return _cdiv(m0 * (g2_c2 - s2) + m2 * g2_c2, (m0 * k + m1) * (g * sc), g2_c2 - s2, (g * k) * sc)


def _svf_ls_ri(
    fc_hz: float, gain_db: torch.Tensor, q: float, sr: float, ch: torch.Tensor, sh: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    sr_s = max(float(sr), 8000.0)
    A = torch.pow(10.0, gain_db / 40.0)
    return _svf_ri(
        math.tan(math.pi * min(float(fc_hz), sr_s * 0.42) / sr_s) / torch.sqrt(A),
        torch.full_like(A, 1.0 / float(q)),
        1.0,
        (A - 1.0) / float(q),
        A * A - 1.0,
        ch,
        sh,
    )


def _svf_hs_ri(
    fc_hz: float,
    gain_db: torch.Tensor,
    q: float,
    sr: float,
    ch: torch.Tensor,
    sh: torch.Tensor,
    max_r: float = 0.44,
) -> tuple[torch.Tensor, torch.Tensor]:
    sr_s = max(float(sr), 8000.0)
    A = torch.pow(10.0, gain_db / 40.0)
    return _svf_ri(
        math.tan(math.pi * min(float(fc_hz), sr_s * max_r) / sr_s) * torch.sqrt(A),
        torch.full_like(A, 1.0 / float(q)),
        A * A,
        ((1.0 - A) * A) / float(q),
        1.0 - A * A,
        ch,
        sh,
    )


def master_svf_10band_response(
    bands_db: torch.Tensor,
    sr: float,
    cos_half_w: torch.Tensor,
    sin_half_w: torch.Tensor,
    *,
    mid_tilt_db: torch.Tensor | None = None,
    side_tilt_db: torch.Tensor | None = None,
    curve_scale: float = 1.0,
    clamp_bounds: bool = True,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Exact 10-band Cytomic SVF + M/S tilts matching `spectral_tilt_microeq_v2`."""
    eff_db = (
        torch.clamp(bands_db, -SVF_BAND_MAX_DB, SVF_BAND_MAX_DB) if clamp_bounds else bands_db
    ) * float(curve_scale)
    lead = eff_db.shape[:-1]
    ch = cos_half_w.view(*((1,) * len(lead)), -1)
    sh = sin_half_w.view(*((1,) * len(lead)), -1)
    vb = (*((1,) * len(lead)), 10, 1)
    sr_s = max(float(sr), 8000.0)
    fc_v = torch.tensor(SVF_BAND_FREQS_HZ, dtype=eff_db.dtype, device=eff_db.device).view(*vb)
    q_v = torch.tensor(SVF_BAND_QS, dtype=eff_db.dtype, device=eff_db.device).view(*vb)
    A = torch.pow(10.0, eff_db.unsqueeze(-1) / 40.0)
    k = 1.0 / (q_v * A)
    br, bi = _svf_ri(
        torch.tan((math.pi / sr_s) * torch.clamp(fc_v, min=15.0, max=sr_s * 0.45)),
        k,
        1.0,
        k * (A * A - 1.0),
        0.0,
        ch.unsqueeze(-2),
        sh.unsqueeze(-2),
    )
    hr, hi = br[..., 0, :], bi[..., 0, :]
    for idx in range(1, 10):
        hr, hi = _cmul(hr, hi, br[..., idx, :], bi[..., idx, :])
    hmr, hmi, hsr, hsi = hr, hi, hr, hi
    if mid_tilt_db is not None:
        mt = (torch.clamp(mid_tilt_db, -1.5, 1.5) if clamp_bounds else mid_tilt_db).reshape(
            *lead, 1
        )
        hmr, hmi = _cmul(
            *_cmul(hmr, hmi, *_svf_ls_ri(650.0, -0.5 * mt, 0.58, sr, ch, sh)),
            *_svf_hs_ri(1600.0, 0.5 * mt, 0.58, sr, ch, sh, max_r=0.42),
        )
    if side_tilt_db is not None:
        st = (torch.clamp(side_tilt_db, -2.0, 2.5) if clamp_bounds else side_tilt_db).reshape(
            *lead, 1
        )
        hsr, hsi = _cmul(
            *_cmul(hsr, hsi, *_svf_hs_ri(3200.0, st, 0.65, sr, ch, sh, max_r=0.44)),
            *_svf_ls_ri(220.0, -0.25 * st, 0.65, sr, ch, sh),
        )
    return (hmr, hmi), (hsr, hsi)


def measure_stem_lfo_pumping_ratio(x: torch.Tensor | np.ndarray, sr: int = 44100) -> float:
    """Measure 1-6 Hz envelope pumping PSD peak-to-median ratio on active stereo stem windows.

    Exact match to `rating_v2._pumping_1_6hz` (50 Hz 20 ms RMS dB envelope Welch PSD over
    1-6 Hz vs 0.5-12 Hz median background). Returns 1.0 for silent or short (<1.3 s) clips.
    """
    arr = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :] if arr.shape[0] == 2 else arr.T[None, :, :]
    elif arr.ndim != 3:
        return 1.0
    win = max(1, int(round(0.020 * sr)))
    best_ratio = 1.0
    for s_idx in range(arr.shape[0]):
        mono = 0.5 * (arr[s_idx, 0].astype(np.float64) + arr[s_idx, 1].astype(np.float64))
        nf = len(mono) // win
        if nf < 64:
            continue
        env = np.sqrt(np.mean(mono[: nf * win].reshape(nf, win) ** 2, axis=1) + 1e-12)
        if float(np.max(env)) < 10.0 ** (-58.0 / 20.0):
            continue
        env_db = 20.0 * np.log10(np.maximum(env, 1e-5))
        if float(np.std(env_db)) < 0.35:
            continue
        env_db = env_db - float(np.mean(env_db))
        freqs, psd = sig.welch(env_db, fs=50.0, nperseg=min(512, len(env_db)))
        m_band = (freqs >= 1.0) & (freqs <= 6.0)
        m_bg = (freqs >= 0.5) & (freqs <= 12.0)
        if not np.any(m_band) or not np.any(m_bg):
            continue
        peak = float(np.max(psd[m_band]))
        med = float(np.median(psd[m_bg])) + 1e-9
        best_ratio = max(best_ratio, peak / med)
    return round(float(best_ratio), 3)
