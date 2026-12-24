"""3-Head `StemSetHyperNet` <-> `DiffMixGraph` bridge & 5-genre self-play trainer (`<= 475 L`).

Single source of truth mapping all 3 `StemSetHyperNet` heads (`theta_stem`, `M_{i->j}`,
`theta_master`) into `DiffMixGraph` + `CleanMasterRackV2` for Alchemist 2.0 Stage-2/3
warm-start inference and 39-folder 5-genre `DiffMixGraph` + `DiffJudge` MPS/CPU training.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

from mix_alchemist.engine import diff_bus_stage as dbs
from mix_alchemist.engine import diff_judge as dj
from mix_alchemist.engine import diff_mix_graph as dmg
from mix_alchemist.engine import diff_ref_metrics as drm
from mix_alchemist.engine import hypernet_train as ht
from mix_alchemist.engine import mix_hypernet as mh
from mix_alchemist.engine.diff_ar_ops import resolve_device

_LOG = logging.getLogger(__name__)

_ROLE_MAP: dict[str, int] = {
    "kick": 0,
    "snare": 1,
    "drums": 2,
    "toms": 2,
    "cymbals": 2,
    "overheads": 2,
    "drum_room": 2,
    "room": 2,
    "drum_other": 2,
    "bass": 3,
    "bass_sub": 3,
    "bass_di": 3,
    "bass_amp": 4,
    "rhythm_gtr": 5,
    "guitar": 5,
    "guitars": 5,
    "lead": 6,
    "lead_gtr_solo": 6,
    "lead_guitar": 6,
    "lead_guitars": 6,
    "vocal": 7,
    "vocals": 7,
    "vocal_lead": 7,
    "lead_vocals": 7,
    "vocal_bg": 8,
    "backing_vocals": 8,
    "synth": 9,
    "synths": 9,
    "synths_leads": 9,
    "synths_pads": 9,
    "pad": 9,
    "keys": 9,
    "keys_synth_pad": 9,
    "sfx": 10,
    "perc": 10,
    "perc_sfx": 10,
}


def build_role_hints(
    items_or_roles: Sequence[Mapping[str, Any] | str],
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build `[1, K, 12]` one-hot role hints aligned with `mh.ROLE_NAMES`."""
    idxs: list[int] = []
    for it in items_or_roles:
        key = (
            (
                str(it.get("role") or it.get("coarse") or it.get("name") or "")
                if isinstance(it, Mapping)
                else str(it)
            )
            .strip()
            .lower()
        )
        idx = _ROLE_MAP.get(key)
        if idx is None:
            idx = next((v for k, v in _ROLE_MAP.items() if k in key), len(mh.ROLE_NAMES) - 1)
        idxs.append(idx)
    return (
        F.one_hot(torch.tensor(idxs, dtype=torch.long, device=device), len(mh.ROLE_NAMES))
        .to(dtype=dtype)
        .unsqueeze(0)
    )


def decode_master_params(
    master_params: torch.Tensor, *, scale: float = 1.5, cap: float = 2.8
) -> dict[str, Any]:
    """Decode normalized `[-1, 1]` `master_params (..., 41)` into `CleanMasterRackV2` + FDN deltas."""
    m = (master_params[0] if master_params.ndim >= 2 else master_params).clamp(-1.0, 1.0)
    spec = dbs.CleanMasterRackV2._SPEC
    n_m = min(len(spec), int(m.numel()))
    delta_raw_u = torch.clamp(scale * m[:n_m], -cap, cap)
    fdn_delta = (
        torch.clamp(scale * m[n_m : n_m + 3], -2.2, 2.2)
        if int(m.numel()) > n_m
        else torch.zeros(3, dtype=m.dtype, device=m.device)
    )
    preview: dict[str, float] = {}
    with torch.no_grad():
        for i, (k, lo, hi, df) in enumerate(spec[:n_m]):
            u0 = max(0.02, min(0.98, (df - lo) / max(hi - lo, 1e-6)))
            ru = max(-cap, min(cap, math.log(u0 / (1.0 - u0)) + float(delta_raw_u[i].item())))
            preview[k] = round(lo + (1.0 / (1.0 + math.exp(-ru))) * (hi - lo), 4)
    return {"delta_raw_u": delta_raw_u, "fdn_delta": fdn_delta, "preview": preview}


def compute_graph_param_targets(
    g: dmg.DiffMixGraph,
    stem_params: torch.Tensor,
    unmask_matrix: torch.Tensor,
    master_params: torch.Tensor,
    *,
    base_master_raw_u: torch.Tensor | None = None,
    fader_cap_db: float = 4.5,
    pan_cap_db: float = 0.25,
    eq_norm_cap: float = 0.85,
    master_logit_scale: float = 1.5,
    master_logit_cap: float = 2.8,
) -> dict[str, torch.Tensor]:
    """Differentiably map all 3 HyperNet heads `(theta_stem, M_{i->j}, theta_master)` to `DiffMixGraph` params."""
    dev, dt = g.fader_db.device, g.fader_db.dtype
    sp = (stem_params[0] if stem_params.ndim == 3 else stem_params).to(device=dev, dtype=dt)
    um = (unmask_matrix[0] if unmask_matrix.ndim == 4 else unmask_matrix).to(device=dev, dtype=dt)
    mp = (master_params[0] if master_params.ndim == 2 else master_params).to(device=dev, dtype=dt)
    dec = mh.decode_stem_params(sp)

    # Head 1: theta_stem -> leaf-only zero-centered fader, zero-centered clamped pan, delay, polarity, HPF/EQ, room_send, bus dynamics
    f_lo = torch.maximum(g.fader_lo, torch.full_like(g.fader_lo, -float(fader_cap_db)))
    f_hi = torch.minimum(g.fader_lim, torch.full_like(g.fader_lim, float(fader_cap_db)))
    leaf_mask = torch.tensor([0.0 if s.is_bus else 1.0 for s in g.specs], dtype=dt, device=dev)
    fader_db = torch.clamp(dec["fader_db"], f_lo, f_hi) * leaf_mask
    if float(leaf_mask.sum().item()) > 1.0:
        fader_db = (
            torch.clamp(
                (fader_db - (fader_db * leaf_mask).sum() / leaf_mask.sum()) * leaf_mask, f_lo, f_hi
            )
            * leaf_mask
        )
    pan_raw = dec["pan_db"] * g.pan_mask
    if float(g.pan_mask.sum().item()) > 1.0:
        pan_raw = (pan_raw - (pan_raw * g.pan_mask).sum() / g.pan_mask.sum()) * g.pan_mask
    pan_db = torch.clamp(pan_raw, -float(pan_cap_db), float(pan_cap_db)) * g.pan_mask
    delay_ms = torch.clamp(dec["delay_ms"], 0.0, 1.8) * g.delay_mask
    pol_theta = torch.clamp(dec["pol_theta"], 0.0, math.pi) * g.pol_mask
    eq_ok, eq_lim_s = (g.eq_lim > 1e-4).to(dt) * leaf_mask, g.eq_lim.clamp(min=1e-4)
    hpf_g = torch.clamp(dec["hpf_gate"], 0.0, 0.85) * eq_ok
    lm_n = torch.clamp(dec["eq_gains_db"][:, 0] / eq_lim_s, -eq_norm_cap, eq_norm_cap) * eq_ok
    pr_n = torch.clamp(dec["eq_gains_db"][:, 1] / eq_lim_s, -eq_norm_cap, eq_norm_cap) * eq_ok
    air_n = torch.clamp(dec["eq_gains_db"][:, 2] / eq_lim_s, -eq_norm_cap, eq_norm_cap) * eq_ok
    sh4 = torch.atanh(torch.clamp(dec["eq_freq_shift_oct"] / 0.38, -0.82, 0.82))
    if g.n_eq_bands == 5:
        eq_block = torch.stack([hpf_g, lm_n, 0.35 * (lm_n + pr_n), pr_n, air_n], dim=-1)
        eq_freq_shift = torch.stack(
            [sh4[:, 0], sh4[:, 1], 0.5 * (sh4[:, 1] + sh4[:, 2]), sh4[:, 2], sh4[:, 3]], dim=-1
        )
    else:
        eq_block, eq_freq_shift = torch.stack([hpf_g, lm_n, pr_n, air_n], dim=-1), sh4
    room_send = (
        torch.clamp(0.5 * (dec["fdn_room_send"] + dec["fdn_hall_send"]), 0.0, 0.10) * g.room_mask
    )
    targets: dict[str, torch.Tensor] = {
        "fader_db": fader_db,
        "pan_db": pan_db,
        "delay_ms": delay_ms,
        "pol_theta": pol_theta,
        "eq_block": eq_block,
        "eq_freq_shift": eq_freq_shift,
        "room_send": room_send,
    }
    if g.use_bus_fx and len(g.bus_fx) > 0:
        for mod_k, slot_k in (
            ("kick_punch", "kick_punch"),
            ("drum_punch", "drum_bus"),
            ("gtr_dyn_lm", "rhythm_gtr"),
            ("bass_loudness_shaper", "bass_bus"),
        ):
            tid = g.bus_slots.get(slot_k)
            if mod_k in g.bus_fx and tid is not None and tid in g.idx_by_tid:
                mod = g.bus_fx[mod_k]
                attr = (
                    "raw_u" if hasattr(mod, "raw_u") else ("raw" if hasattr(mod, "raw") else None)
                )
                if attr is not None:
                    base_p, si = getattr(mod, attr).detach(), g.idx_by_tid[tid]
                    n_p = int(base_p.numel())
                    dyn = torch.cat([sp[si, 5:8], sp[si, 0:2], sp[si, 4:5]], dim=0)
                    rep = dyn.repeat((n_p + dyn.numel() - 1) // dyn.numel())[:n_p]
                    targets[f"bus_fx.{mod_k}.{attr}"] = torch.clamp(
                        base_p + 0.35 * rep.clamp(-1.0, 1.0), -2.2, 2.2
                    )

    # Head 2: M_{i->j} -> pairwise unmasking matrix (edge_raw)
    # Clamp low unmask weights at 0.18 (never 0.04/-3.18 dead zone) and preserve DiffMixGraph's -0.6 init when um <= 0.15
    if len(g.edges) > 0:
        base_edge_raw = g.edge_raw.detach()
        edge_rows = []
        for ei, e in enumerate(g.edges):
            u_e = um[e.src_idx, e.dst_idx, :3]
            cand_raw = torch.logit(torch.clamp(u_e, 0.18, 0.88))
            edge_rows.append(
                torch.where(u_e > 0.15, cand_raw, base_edge_raw[ei].to(device=dev, dtype=dt))
            )
        targets["edge_raw"] = torch.stack(edge_rows, dim=0)
    else:
        targets["edge_raw"] = g.edge_raw.detach()

    # Head 3: theta_master -> CleanMasterRackV2.raw_u (38) + fdn_raw[:3] (3)
    m_cl = mp.clamp(-1.0, 1.0)
    if isinstance(g.master_rack, dbs.CleanMasterRackV2):
        n_m = int(g.master_rack.raw_u.numel())
        base_u = (
            base_master_raw_u.to(device=dev, dtype=dt)
            if base_master_raw_u is not None
            else g.master_rack.raw_u.detach()
        )
        targets["master_rack.raw_u"] = torch.clamp(
            base_u + float(master_logit_scale) * m_cl[:n_m],
            -float(master_logit_cap),
            float(master_logit_cap),
        )
    n_f = min(int(g.fdn_raw.numel()), max(0, int(m_cl.numel()) - 38))
    if n_f > 0:
        targets["fdn_raw"] = torch.cat(
            [
                torch.clamp(float(master_logit_scale) * m_cl[38 : 38 + n_f], -2.2, 2.2),
                torch.zeros(int(g.fdn_raw.numel()) - n_f, dtype=dt, device=dev),
            ],
            dim=0,
        )
    return targets


def forward_graph_with_hypernet(
    g: dmg.DiffMixGraph,
    stems_ks2n: torch.Tensor,
    stem_params: torch.Tensor,
    unmask_matrix: torch.Tensor,
    master_params: torch.Tensor,
    *,
    base_master_raw_u: torch.Tensor | None = None,
    pre_gain: float = 1.0,
    skip_master: bool = False,
    loud_mask: torch.Tensor | None = None,
    residual_mix: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run `DiffMixGraph.forward` differentiably with all 3 HyperNet head predictions."""
    overrides = compute_graph_param_targets(
        g, stem_params, unmask_matrix, master_params, base_master_raw_u=base_master_raw_u
    )
    pb: dict[str, torch.Tensor] = dict(g.named_parameters())
    pb.update(g.named_buffers())
    pb.update(overrides)
    return functional_call(
        g,
        pb,
        (stems_ks2n,),
        kwargs={
            "pre_gain": pre_gain,
            "skip_master": skip_master,
            "loud_mask": loud_mask,
            "residual_mix": residual_mix,
        },
    )


def _load_wav_window(path: Path, start_s: float, n_samples: int, sr: int) -> np.ndarray:
    info = sf.info(str(path))
    src_sr, src_n = int(info.samplerate), max(1, int(round(n_samples * int(info.samplerate) / sr)))
    st = max(0, min(int(round(float(start_s) * src_sr)), max(0, info.frames - src_n)))
    data, _ = sf.read(str(path), start=st, frames=src_n, dtype="float32", always_2d=True)
    x = (data.T if data.shape[1] >= 2 else np.repeat(data.T, 2, axis=0))[:2]
    if src_sr != sr and x.shape[1] > 1:
        xq, xp = np.linspace(0.0, 1.0, n_samples), np.linspace(0.0, 1.0, x.shape[1])
        x = np.stack([np.interp(xq, xp, x[c]).astype(np.float32) for c in range(2)], axis=0)
    if x.shape[1] < n_samples:
        x = np.pad(x, ((0, 0), (0, n_samples - x.shape[1])))
    return np.ascontiguousarray(x[:, :n_samples], dtype=np.float32)


def _load_peak_window_stereo(path: Path, n_samples: int, sr: int) -> np.ndarray:
    info = sf.info(str(path))
    dur, win_s = float(info.frames) / max(1, int(info.samplerate)), float(n_samples) / float(sr)
    best, best_rms = None, -1.0
    for frac in (0.20, 0.45, 0.70):
        w = _load_wav_window(path, max(0.0, frac * max(0.0, dur - win_s)), n_samples, sr)
        r = float(np.sqrt(np.mean(w * w) + 1e-12))
        if r > best_rms:
            best, best_rms = w, r
    return best if best is not None else np.zeros((2, n_samples), dtype=np.float32)


def _build_multi_ref_tokens(
    stems_wk: torch.Tensor,
    ref_stack: torch.Tensor,
    *,
    sr: int,
    erb_w: torch.Tensor,
    role_hints: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build native multi-token `[B, K, 308]` stem + `[B, R, 296]` ref tokens without waveform averaging."""
    B, W, K, C, N = stems_wk.shape
    R = int(ref_stack.shape[1])
    st_flat = stems_wk.reshape(B * W, K, C, N)
    pm_rms = stems_wk.sum(dim=2).pow(2).mean(dim=(-2, -1)).sqrt().clamp(min=1e-6)  # [B, W]
    rh_flat = role_hints.expand(B * W, -1, -1)
    alpha = torch.softmax(
        2.0 * torch.log(stems_wk.pow(2).mean((-2, -1)).sqrt() + 1e-6), dim=1
    ).unsqueeze(-1)
    st_list, rt_list = [], []
    for r in range(R):
        ref_rms = ref_stack[:, r].pow(2).mean(dim=(-2, -1)).sqrt()  # [B]
        scale_r = torch.where(
            ref_rms.unsqueeze(1) > 1e-5,
            (ref_rms.unsqueeze(1) / pm_rms).clamp(0.1, 10.0),
            torch.ones_like(pm_rms),
        )
        st_r = st_flat * scale_r.reshape(B * W, 1, 1, 1)
        ref_r = ref_stack[:, r].unsqueeze(1).expand(B, W, C, N).reshape(B * W, C, N)
        st_w, rt_w = ht.build_selfplay_tokens(st_r, ref_r, sr=sr, erb_w=erb_w, role_hints=rh_flat)
        st_list.append((st_w.reshape(B, W, K, -1) * alpha).sum(dim=1))
        rt_list.append(rt_w.reshape(B, W, 1, -1).mean(dim=1))
    return torch.stack(st_list, dim=1).mean(dim=1), torch.cat(rt_list, dim=1)


def predict_alchemist2_warmstart(
    cfg: Any,
    items: Sequence[Mapping[str, Any]],
    stems_4d: np.ndarray,
    sr: int,
    *,
    ref_paths: Sequence[Path | str] = (),
) -> dict[str, Any]:
    """Run trained `StemSetHyperNet` for Stage-2 warm-start (all 3 heads); never run random weights."""
    ckpt = getattr(cfg, "hypernet_ckpt", None)
    if not getattr(cfg, "use_hypernet", True) or ckpt is None or not Path(ckpt).exists():
        return {
            "enabled": False,
            "reason": "no_checkpoint" if getattr(cfg, "use_hypernet", True) else "disabled",
        }
    torch.manual_seed(int(getattr(cfg, "seed", 42)))
    t0, names = (
        time.perf_counter(),
        [str(it.get("name", f"stem_{i}")) for i, it in enumerate(items)],
    )
    w_use, n_use = min(int(stems_4d.shape[1]), 4), min(int(stems_4d.shape[-1]), 16384)
    stems_wk = torch.from_numpy(
        np.ascontiguousarray(
            np.transpose(stems_4d[:, :w_use, :, :n_use], (1, 0, 2, 3)), dtype=np.float32
        )
    ).unsqueeze(0)
    r_paths = [
        Path(p) for p in (ref_paths or getattr(cfg, "ref_paths", ()) or ()) if Path(p).exists()
    ]
    if r_paths:
        ref_stack = torch.from_numpy(
            np.stack([_load_peak_window_stereo(p, n_use, sr) for p in r_paths[:3]], axis=0).astype(
                np.float32
            )
        ).unsqueeze(0)
    else:
        ref_stack = torch.tanh(stems_wk[:, 0].sum(dim=1)).unsqueeze(1)  # [1, 1, 2, N]
    role_hints = build_role_hints(items, device="cpu", dtype=torch.float32)
    model, ckpt_meta = mh.load_checkpoint(ckpt, map_location="cpu", strict=False)
    model.eval()
    with torch.no_grad():
        ew = mh.build_erb_filterbank(n_use, sr=sr, n_bands=32)
        st_tok, rt_tok = _build_multi_ref_tokens(
            stems_wk, ref_stack, sr=sr, erb_w=ew, role_hints=role_hints
        )
        s_par, u_mat, m_par = model(st_tok, rt_tok)
        max_e = dmg.default_max_unmask_edges_for_nodes(len(items))
        dec, edges, m_dec = (
            mh.decode_stem_params(s_par[0]),
            mh.extract_sparse_unmask_edges(u_mat[0], threshold=0.35, max_edges=max_e),
            decode_master_params(m_par[0]),
        )
    faders, pans = dec["fader_db"].detach().cpu().numpy(), dec["pan_db"].detach().cpu().numpy()
    leaf_m = np.array([0.0 if it.get("is_bus") else 1.0 for it in items], dtype=np.float32)
    faders = np.clip(faders, -4.5, 4.5) * leaf_m
    if float(leaf_m.sum()) > 1.0:
        faders = np.clip(
            (faders - float((faders * leaf_m).sum() / leaf_m.sum())) * leaf_m, -4.5, 4.5
        )
    pans = np.clip(pans - (float(np.mean(pans)) if len(pans) > 1 else 0.0), -0.25, 0.25)
    return {
        "enabled": True,
        "ckpt": str(ckpt),
        "ckpt_step": int(ckpt_meta.get("step", 0)),
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "params_count": int(model.count_parameters()),
        "used_ref_audio": bool(r_paths),
        "n_ref_tokens": int(ref_stack.shape[1]),
        "heads_ready": ["theta_stem", "unmask_matrix", "theta_master"],
        "init_gains_db": {k: round(float(faders[i]), 4) for i, k in enumerate(names)},
        "init_pans_db": {k: round(float(pans[i]), 4) for i, k in enumerate(names)},
        "unmask_edges": len(edges),
        "unmask_edge_specs": edges,
        "master_preview": {
            k: m_dec["preview"][k]
            for k in (
                "mono_below_hz",
                "ellip_mono_pct",
                "mid_tilt_db",
                "side_air_tilt_db",
                "sub_contrast_pct",
                "input_drive_db",
                "tp_ceiling_db",
            )
            if k in m_dec["preview"]
        },
        "_raw_heads": {
            "stem_params": s_par.detach().cpu(),
            "unmask_matrix": u_mat.detach().cpu(),
            "master_params": m_par.detach().cpu(),
        },
    }


@torch.no_grad()
def apply_warmstart_to_graph(
    g: dmg.DiffMixGraph,
    warm: Mapping[str, Any] | None,
    *,
    stems_4d: torch.Tensor | None = None,
    is_raw_multitrack: bool = True,
    skip_fader_init: bool | None = None,
    max_pm_lufs_shift_db: float = 1.5,
    pre_gain: float = 1.0,
    residual_mix: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Safely initialize ALL 3 HyperNet heads into `DiffMixGraph` with Step-0 <=1.5 dB LUFS guard."""
    if not warm or not warm.get("enabled"):
        return {"applied": False, "reason": (warm or {}).get("reason", "disabled")}
    raw = warm.get("_raw_heads")
    if not isinstance(raw, Mapping) or "stem_params" not in raw:
        return {"applied": False, "reason": "missing_raw_heads"}
    sp, um, mp = raw["stem_params"], raw["unmask_matrix"], raw["master_params"]
    if int(sp.shape[1]) != g.K:
        return {"applied": False, "reason": f"stem_count_mismatch:{int(sp.shape[1])}!={g.K}"}
    if len(g.edges) == 0 and warm.get("unmask_edge_specs"):
        new_edges, seen = [], set()
        for e in warm["unmask_edge_specs"]:
            si, di, ch = int(e["src"]), int(e["dst"]), int(e.get("channel", 0))
            if (
                si == di
                or (si, di) in seen
                or not (0 <= si < g.K and 0 <= di < g.K)
                or (g.specs[si].role == "snare" and g.specs[di].role == "bass")
            ):
                continue
            seen.add((si, di))
            kind = "sub_pocket" if ch == 0 else "mid_unmask"
            new_edges.append(
                dmg.UnmaskEdge(
                    si,
                    di,
                    kind,
                    20.0 if kind == "sub_pocket" else 1200.0,
                    160.0 if kind == "sub_pocket" else 6000.0,
                    "full" if kind == "sub_pocket" else "mid_only",
                )
            )
            if len(new_edges) >= dmg.default_max_unmask_edges_for_nodes(g.K):
                break
        if new_edges:
            g.edges, g.edge_raw = (
                tuple(new_edges),
                nn.Parameter(
                    torch.full(
                        (len(new_edges), 3), -0.6, dtype=g.fader_db.dtype, device=g.fader_db.device
                    )
                ),
            )
    pmap = dict(g.named_parameters())
    saved = {k: p.data.clone() for k, p in pmap.items()}

    def _pm_lufs() -> float:
        pm = g.forward(stems_4d, pre_gain=pre_gain, skip_master=True, residual_mix=residual_mix)[0]
        return float(dmg.differentiable_k_lufs(pm[0], sr=g.sr).mean().item())

    pm_before = _pm_lufs() if stems_4d is not None else None
    skip_faders = (
        (not bool(is_raw_multitrack)) if skip_fader_init is None else bool(skip_fader_init)
    )
    targets, applied_keys = compute_graph_param_targets(g, sp, um, mp), []
    if skip_faders:
        targets["fader_db"] = torch.zeros_like(g.fader_db)
    for k, v in targets.items():
        if k in pmap and pmap[k].shape == v.shape and bool(torch.isfinite(v).all().item()):
            pmap[k].data.copy_(v)
            applied_keys.append(k)
    pm_after, guard_action = None, ("skipped_prebalanced_faders" if skip_faders else "ok")
    if pm_before is not None:
        pm_after = _pm_lufs()
        shift = pm_after - pm_before
        lim = float(max_pm_lufs_shift_db)
        if abs(shift) > lim and float(g.fader_db.abs().max().item()) > 1e-4:
            g.fader_db.data.mul_(0.8 * lim / max(abs(shift), 1e-6))
            pm_after = _pm_lufs()
            shift = pm_after - pm_before
            guard_action = "scaled_faders"
        if abs(shift) > lim and float(g.fader_db.abs().max().item()) > 0.0:
            g.fader_db.data.zero_()
            pm_after = _pm_lufs()
            shift = pm_after - pm_before
            guard_action = "skipped_faders"
        if abs(shift) > lim:
            for k in (
                "fader_db",
                "pan_db",
                "delay_ms",
                "pol_theta",
                "eq_block",
                "eq_freq_shift",
                "room_send",
                "edge_raw",
            ):
                if k in pmap and k in saved:
                    pmap[k].data.copy_(saved[k])
            for k in list(pmap):
                if k.startswith("bus_fx.") and k in saved:
                    pmap[k].data.copy_(saved[k])
            pm_after = _pm_lufs()
            shift = pm_after - pm_before
            guard_action = "reverted_stem_init"
    return {
        "applied": True,
        "heads_applied": ["theta_stem", "unmask_matrix", "theta_master"],
        "n_params_tensors": len(applied_keys),
        "n_edges_init": len(g.edges),
        "fader_range_db": [
            round(float(g.fader_db.min().item()), 3),
            round(float(g.fader_db.max().item()), 3),
        ],
        "pan_range_db": [
            round(float(g.pan_db.min().item()), 3),
            round(float(g.pan_db.max().item()), 3),
        ],
        "fader_init_skipped": bool(
            skip_faders or guard_action in ("skipped_faders", "reverted_stem_init")
        ),
        "master_init": "master_rack.raw_u" in applied_keys,
        "bus_fx_init": sum(1 for k in applied_keys if k.startswith("bus_fx.")),
        **(
            {
                "pm_lufs_before": round(pm_before, 3),
                "pm_lufs_after": round(pm_after, 3),
                "pm_lufs_shift_db": round(pm_after - pm_before, 3),
                "step0_guard_action": guard_action,
            }
            if pm_before is not None and pm_after is not None
            else {"step0_guard_action": guard_action}
        ),
    }


def _level_match_stems(clip_k2n: torch.Tensor, target_lufs: float) -> torch.Tensor:
    rms = float(clip_k2n.sum(dim=0).pow(2).mean().clamp(min=1e-10).sqrt().item())
    scale = max(0.15, min(6.0, (10.0 ** ((float(target_lufs) - 2.0) / 20.0)) / max(rms, 1e-5)))
    return (clip_k2n * scale).clamp(-0.98, 0.98)


def load_manifest_pool(
    manifest_path: str | Path,
    *,
    n_samples: int = 16384,
    n_windows: int = 2,
    max_folders: int | None = None,
    sr: int = 44100,
    seed: int = 42,
) -> dict[str, Any]:
    """Load 39-folder 5-genre `hypernet_train_pool` + genre-matched refs & `DiffRefBundle`s."""
    mpath = Path(manifest_path).expanduser().resolve()
    raw = json.loads(mpath.read_text(encoding="utf-8"))
    pool_raw: list[dict[str, Any]] = list(raw.get("hypernet_train_pool") or [])
    if not pool_raw:
        raise ValueError(f"Empty hypernet_train_pool in {mpath}")
    if max_folders is not None and int(max_folders) < len(pool_raw):
        by_g: dict[str, list[dict[str, Any]]] = {}
        for it in pool_raw:
            by_g.setdefault(str(it.get("genre", "other")), []).append(it)
        picked, genres_ord, idx = [], list(by_g.keys()), 0
        while len(picked) < int(max_folders):
            added = False
            for g in genres_ord:
                if idx < len(by_g[g]) and len(picked) < int(max_folders):
                    picked.append(by_g[g][idx])
                    added = True
            if not added:
                break
            idx += 1
        pool_raw = picked
    win_s, genre_refs, genre_bundles = float(n_samples) / float(sr), {}, {}
    for genre, rlist in (raw.get("references") or {}).items():
        r_wavs = [Path(r["wav"]) for r in rlist if r.get("wav") and Path(r["wav"]).exists()]
        if r_wavs:
            genre_refs[genre] = [
                torch.from_numpy(_load_peak_window_stereo(p, n_samples, sr)) for p in r_wavs
            ]
            try:
                genre_bundles[genre] = drm.compile_diff_ref_bundle([str(p) for p in r_wavs], sr=sr)
            except (OSError, ValueError, RuntimeError) as exc:
                _LOG.warning("compile_diff_ref_bundle failed for genre '%s': %s", genre, exc)
    songs: list[dict[str, Any]] = []
    for entry in pool_raw:
        sdir = Path(entry["stems_dir"])
        if not sdir.exists():
            continue
        sf_list = entry.get("stem_files") or [
            {"file": p.name, "role": "other"} for p in sorted(sdir.glob("*.wav"))
        ]
        paths, roles, names = [], [], []
        for sfi in sf_list:
            p = sdir / str(sfi["file"])
            if p.exists():
                paths.append(p)
                roles.append(str(sfi.get("role") or sfi.get("coarse_role") or "other"))
                names.append(p.stem)
        if len(paths) < 2:
            continue
        dur, n_tot = (
            max(win_s + 0.5, float(entry.get("duration_s", 20.0))),
            max(2, int(n_windows) + 1),
        )
        starts = [float(f * max(0.0, dur - win_s)) for f in np.linspace(0.12, 0.80, n_tot)]
        wins = [
            torch.from_numpy(
                np.stack([_load_wav_window(p, st, n_samples, sr) for p in paths], axis=0)
            )
            for st in starts
        ]
        genre = str(entry.get("genre", "rock_metal"))
        l_rng = ((raw.get("genre_invariants") or {}).get(genre) or {}).get(
            "expected_lufs_range"
        ) or [-12.0, -10.5]
        songs.append(
            {
                "id": str(entry.get("id", sdir.name)),
                "genre": genre,
                "names": names,
                "roles": roles,
                "train_clips": wins[:-1],
                "val_clip": wins[-1],
                "role_hints": build_role_hints(roles, device="cpu", dtype=torch.float32),
                "specs": dmg.stem_specs_from_names(names, roles=roles),
                "target_lufs": 0.5 * (float(l_rng[0]) + float(l_rng[1])),
            }
        )
    if not songs:
        raise FileNotFoundError(f"No readable stem folders loaded from {mpath}")
    return {
        "manifest_path": str(mpath),
        "sr": sr,
        "n_samples": n_samples,
        "songs": songs,
        "genre_refs": genre_refs,
        "genre_bundles": genre_bundles,
        "seed": seed,
    }


def _get_song_graph(
    song: Mapping[str, Any],
    cache: dict[str, tuple[dmg.DiffMixGraph, torch.Tensor]],
    *,
    sr: int,
    dev: torch.device,
    use_bus_fx: bool,
    use_fdn: bool,
) -> tuple[dmg.DiffMixGraph, torch.Tensor]:
    sid = str(song["id"])
    if sid not in cache:
        g = dmg.DiffMixGraph(
            song["specs"],
            sr=sr,
            target_full_lufs=float(song["target_lufs"]),
            use_fdn=use_fdn,
            use_unmask=True,
            use_bus_fx=use_bus_fx,
            device=dev,
        )
        cache[sid] = (g, g.master_rack.raw_u.detach().clone())
    return cache[sid]


def evaluate_manifest_zeroshot(
    model: mh.StemSetHyperNet,
    pool: Mapping[str, Any],
    *,
    device: str | torch.device = "cpu",
    use_bus_fx: bool = False,
    use_fdn: bool = False,
    n_trials: int = 2,
    seed: int = 777,
) -> dict[str, Any]:
    """Evaluate zero-shot 3-head recovery through `DiffMixGraph` on held-out windows across all genres."""
    dev, sr, n_s = resolve_device(device), int(pool["sr"]), int(pool["n_samples"])
    ew, gen, g_cache, was_train = (
        mh.build_erb_filterbank(n_s, sr=sr, n_bands=32).to(dev),
        torch.Generator(device="cpu").manual_seed(seed),
        {},
        model.training,
    )
    model.eval()
    by_g, b_erbs, p_erbs, fwd_ms, nans = {}, [], [], [], 0
    with torch.no_grad():
        for song in pool["songs"]:
            g, base_mu = _get_song_graph(
                song, g_cache, sr=sr, dev=dev, use_bus_fx=use_bus_fx, use_fdn=use_fdn
            )
            clip, rh = (
                _level_match_stems(song["val_clip"], float(song["target_lufs"])).unsqueeze(0),
                song["role_hints"],
            )
            for _ in range(max(1, int(n_trials))):
                b = mh.generate_degraded_selfplay_batch(
                    clip, sr=sr, generator=gen, cross_song_prob=0.0, include_tokens=False
                )
                st, rt = ht.build_selfplay_tokens(
                    b["degraded_stems"], b["clean_mix"], sr=sr, role_hints=rh
                )
                t0 = time.perf_counter()
                ts, mp, tm = model(st.to(dev), rt.to(dev))
                fwd_ms.append((time.perf_counter() - t0) * 1e3)
                pred_m = forward_graph_with_hypernet(
                    g,
                    b["degraded_stems"][0].unsqueeze(1).to(dev),
                    ts,
                    mp,
                    tm,
                    base_master_raw_u=base_mu,
                )[0][0]
                tgt_m, deg_m = b["clean_mix"].to(dev), b["degraded_mix"].to(dev)
                if not bool(torch.isfinite(pred_m).all().item()):
                    nans += 1
                    continue
                be, pe = (
                    float(
                        F.l1_loss(mh.compute_erb_db(deg_m, ew), mh.compute_erb_db(tgt_m, ew)).item()
                    ),
                    float(
                        F.l1_loss(
                            mh.compute_erb_db(pred_m, ew), mh.compute_erb_db(tgt_m, ew)
                        ).item()
                    ),
                )
                b_erbs.append(be)
                p_erbs.append(pe)
                by_g.setdefault(song["genre"], []).append((be, pe))
    if was_train:
        model.train()
    bm, pm, fwd_s = (
        (float(np.mean(b_erbs)) if b_erbs else 0.0),
        (float(np.mean(p_erbs)) if p_erbs else 0.0),
        (sorted(fwd_ms) or [0.0]),
    )
    per_genre = {
        g: {
            "n": len(v),
            "base_erb_l1": round(a := float(np.mean([x for x, _ in v])), 4),
            "pred_erb_l1": round(b := float(np.mean([y for _, y in v])), 4),
            "erb_drop_pct": round(100.0 * (a - b) / max(a, 1e-8), 2),
        }
        for g, v in sorted(by_g.items())
    }
    return {
        "n_evals": len(p_erbs),
        "nan_count": nans,
        "base_erb_l1": round(bm, 4),
        "pred_erb_l1": round(pm, 4),
        "erb_drop_pct": round(100.0 * (bm - pm) / max(bm, 1e-8), 2),
        "forward_med_ms": round(fwd_s[len(fwd_s) // 2], 3),
        "per_genre": per_genre,
    }


def train_manifest_selfplay(
    manifest_path: str | Path,
    *,
    checkpoint_path: str | Path | None = None,
    summary_json: str | Path | None = None,
    epochs: int = 12,
    steps_per_epoch: int = 40,
    lr: float = 8e-4,
    n_samples: int = 16384,
    n_windows: int = 2,
    device: str = "auto",
    use_bus_fx: bool = False,
    use_fdn: bool = False,
    use_neural_judge: bool = False,
    w_judge: float = 0.005,
    cross_song_prob: float = 0.25,
    max_folders: int | None = None,
    val_trials: int = 2,
    seed: int = 42,
    quiet: bool = False,
) -> dict[str, Any]:
    """Train 3-head `StemSetHyperNet` across 39-folder 5-genre pool under `DiffMixGraph` + `DiffJudge`."""
    t0, dev = time.perf_counter(), resolve_device(None if device == "auto" else device)
    torch.manual_seed(int(seed))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 101)
    pool = load_manifest_pool(
        manifest_path, n_samples=n_samples, n_windows=n_windows, max_folders=max_folders, seed=seed
    )
    sr, songs = int(pool["sr"]), pool["songs"]
    by_genre: dict[str, list[dict[str, Any]]] = {}
    for s in songs:
        by_genre.setdefault(s["genre"], []).append(s)
    genre_keys = sorted(by_genre.keys())
    net = mh.StemSetHyperNet().to(dev).train()
    opt = torch.optim.AdamW(net.parameters(), lr=float(lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, int(epochs) * int(steps_per_epoch)), eta_min=float(lr) * 0.05
    )
    ew = mh.build_erb_filterbank(n_samples, sr=sr, n_bands=32).to(dev)
    sp_cfg = ht.SelfPlayTrainConfig(sr=sr, w_unmask=0.05, w_delay_reg=0.10, delay_grad_scale=0.02)
    judges = {
        g: dj.DiffJudge(
            ref_bundle=pool["genre_bundles"].get(g),
            sr=sr,
            device=dev,
            use_audiobox=bool(use_neural_judge),
            use_bt7=bool(use_neural_judge),
            use_dac=False,
        )
        for g in genre_keys
    }
    g_cache, history, step, nan_steps, best_drop, best_sd = {}, [], 0, 0, -1e9, None
    try:
        for ep in range(int(epochs)):
            ep_loss = ep_sp = ep_dj = ep_erb = ep_base = 0.0
            n_ok = 0
            for _ in range(int(steps_per_epoch)):
                g_name = genre_keys[int(torch.randint(0, len(genre_keys), (1,), generator=gen))]
                song = by_genre[g_name][
                    int(torch.randint(0, len(by_genre[g_name]), (1,), generator=gen))
                ]
                clip = _level_match_stems(
                    song["train_clips"][
                        int(torch.randint(0, len(song["train_clips"]), (1,), generator=gen))
                    ],
                    float(song["target_lufs"]),
                ).unsqueeze(0)
                b = mh.generate_degraded_selfplay_batch(
                    clip, sr=sr, generator=gen, cross_song_prob=0.0, include_tokens=False
                )
                g_refs = pool["genre_refs"].get(g_name) or []
                ref_cpu = (
                    g_refs[int(torch.randint(0, len(g_refs), (1,), generator=gen))].unsqueeze(0)
                    if (g_refs and float(torch.rand((), generator=gen)) < float(cross_song_prob))
                    else b["clean_mix"]
                )
                st, rt = ht.build_selfplay_tokens(
                    b["degraded_stems"], ref_cpu, sr=sr, role_hints=song["role_hints"]
                )
                g_mod, base_mu = _get_song_graph(
                    song, g_cache, sr=sr, dev=dev, use_bus_fx=use_bus_fx, use_fdn=use_fdn
                )
                opt.zero_grad(set_to_none=True)
                ts, mp, tm = net(st.to(dev), rt.to(dev))
                a = sp_cfg.delay_grad_scale
                ts_g = torch.cat(
                    [
                        ts[..., :2],
                        a * ts[..., 2:3] + (1.0 - a) * ts[..., 2:3].detach(),
                        ts[..., 3:],
                    ],
                    dim=-1,
                )
                pred_4d, aux = forward_graph_with_hypernet(
                    g_mod,
                    b["degraded_stems"][0].unsqueeze(1).to(dev),
                    ts_g,
                    mp,
                    tm,
                    base_master_raw_u=base_mu,
                )
                pred_m, ref_d, deg_d = pred_4d[0], ref_cpu.to(dev), b["degraded_mix"].to(dev)
                l_sp, parts = ht.compute_selfplay_loss(
                    pred_m, ref_d, mp, ew, sr=sr, stem_params=ts, cfg=sp_cfg
                )
                tgt_lu = torch.tensor([float(song["target_lufs"])], dtype=torch.float32, device=dev)
                l_dj = judges[g_name](
                    pred_4d,
                    step=step,
                    target_crop_lufs=tgt_lu,
                    premaster=aux["premaster"],
                    gtr_bus=aux["y_gtr"],
                    other_bus=aux["y_other"],
                    drums_bus=aux["y_drums"],
                    bass_bus=aux["y_bass"],
                )[0].mean()
                loss = l_sp + float(w_judge) * l_dj + 0.02 * tm.pow(2).mean()
                if not bool(torch.isfinite(loss).item()):
                    nan_steps += 1
                    continue
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                step += 1
                n_ok += 1
                with torch.no_grad():
                    be = float(
                        F.l1_loss(mh.compute_erb_db(deg_d, ew), mh.compute_erb_db(ref_d, ew)).item()
                    )
                ep_loss += float(loss.detach())
                ep_sp += parts["total"]
                ep_dj += float(l_dj.detach())
                ep_erb += parts["erb_l1"]
                ep_base += be
            d = float(max(1, n_ok))
            tr_drop = 100.0 * (ep_base / d - ep_erb / d) / max(ep_base / d, 1e-8)
            ev = evaluate_manifest_zeroshot(
                net,
                pool,
                device=dev,
                use_bus_fx=use_bus_fx,
                use_fdn=use_fdn,
                n_trials=val_trials,
                seed=seed + 100 + ep,
            )
            row = {
                "epoch": ep + 1,
                "loss": round(ep_loss / d, 4),
                "sp_loss": round(ep_sp / d, 4),
                "judge_loss": round(ep_dj / d, 4),
                "train_erb_drop_pct": round(tr_drop, 2),
                "val_erb_drop_pct": ev["erb_drop_pct"],
                "val_erb_l1": ev["pred_erb_l1"],
                "val_base_erb_l1": ev["base_erb_l1"],
            }
            history.append(row)
            if ev["erb_drop_pct"] >= best_drop:
                best_drop, best_sd = (
                    ev["erb_drop_pct"],
                    {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                )
            if not quiet:
                print(
                    f"ep {ep + 1:02d}/{epochs:02d} | loss={row['loss']:.3f} sp={row['sp_loss']:.3f} dj={row['judge_loss']:.2f} | tr_erb={row['train_erb_drop_pct']:+.1f}% val_erb={row['val_erb_drop_pct']:+.1f}%",
                    flush=True,
                )
    finally:
        for jm in judges.values():
            jm.release_memory()
    if best_sd is not None:
        net.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    net.eval()
    final_eval = evaluate_manifest_zeroshot(
        net,
        pool,
        device=dev,
        use_bus_fx=use_bus_fx,
        use_fdn=use_fdn,
        n_trials=max(2, val_trials),
        seed=seed + 999,
    )
    summary: dict[str, Any] = {
        "manifest": str(manifest_path),
        "device": str(dev),
        "n_folders": len(songs),
        "genres": genre_keys,
        "epochs": int(epochs),
        "steps": step,
        "nan_steps": nan_steps,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "use_bus_fx": bool(use_bus_fx),
        "use_fdn": bool(use_fdn),
        "use_neural_judge": bool(use_neural_judge),
        "history": history,
        "final_zeroshot_eval": final_eval,
        "checkpoint_path": None,
    }
    if checkpoint_path is not None:
        summary["checkpoint_path"] = str(
            mh.save_checkpoint(
                checkpoint_path,
                net.to("cpu"),
                optimizer=opt,
                step=step,
                metadata={
                    "manifest": str(manifest_path),
                    "n_folders": len(songs),
                    "final_eval": final_eval,
                },
            )
        )
    s_path = (
        Path(summary_json)
        if summary_json is not None
        else (
            Path(checkpoint_path).with_suffix(".summary.json")
            if checkpoint_path is not None
            else None
        )
    )
    if s_path is not None:
        s_path.parent.mkdir(parents=True, exist_ok=True)
        s_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summary["summary_json"] = str(s_path)
    return summary
