"""Stem/bus chain builders, recipe bundling, and pruning helpers for `DiffMixGraph`."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn

from mix_alchemist.engine import diff_master_chain as dmc
from mix_alchemist.engine.diff_bus_stage import (
    CYMBAL_DEHARSH_RAILS,
    BoundedSpectralDeharsh,
    DiffBandedMSStage,
    DiffBandLoudnessShaper,
    DiffDjentLowEndLock,
    DiffDynLowMidClarity,
    DiffDynPunch,
    DiffKickBassResonantLC,
    DiffShellAuthority,
    DiffTonalFizz,
)
from mix_alchemist.engine.diff_dynamics import DiffBusGlueClip, DiffVocalChannel
from mix_alchemist.engine.diff_p1_studio import (
    DiffHFExciter,
    DiffQuadWidener,
    DiffSplitBandBass,
    DiffTapeSilkProxy,
)
from mix_alchemist.engine.dsp_plugin_spec import DSP_PLUGIN_SPECS
from mix_alchemist.engine.track_topology import (
    FEATURED_LEAD_ROLES,
    StemSpec,
    TrackTopology,
    is_featured_lead_solo_guitar,
)

_LOG = logging.getLogger(__name__)

_DRUM_FAMILY_ROLES = frozenset(
    {"kick", "snare", "drums", "cymbals", "overheads", "room", "tom", "toms", "perc"}
)
_CYMBAL_ROLES = frozenset({"cymbals", "overheads"})
_AIR_SENSITIVE_LPF_ROLES = frozenset(
    {"cymbals", "overheads", "drums", "room", "vocal", "lead_vocal", "lead_guitar"}
)
_BLEED_CANDIDATE_ROLES = frozenset({"kick", "snare", "tom", "toms", "drums"})
_LEAF_FX_MAP = (
    ("kick_punch", "kick_punch", "AMX:kick_punch"),
    ("cym_deharsh", "cym_deharsh", "AMX:cym_deharsh"),
    ("cym_fizz", "cym_deharsh", "AMX:cym_fizz"),
    ("gtr_dyn_lm", "rhythm_gtr", "AMX:gtr_dyn_lm"),
    ("gtr_djent", "rhythm_gtr", "AMX:gtr_djent"),
)
_BUS_FX_MAP = (
    ("drum_punch", "drum_bus", "AMX:drum_punch"),
    ("drum_glue_clip", "drum_bus", "AMX:drum_glue_clip"),
    ("drum_shell", "drum_bus", "AMX:drum_shell"),
    ("drum_tape_silk", "drum_bus", "AMX:drum_tape_silk"),
    ("snare_delay", "snare_bus", "AMX:snare_delay"),
    ("bass_loudness_shaper", "bass_bus", "AMX:bass_loudness_shaper"),
    ("bass_split_band", "bass_bus", "AMX:bass_split_band"),
    ("bass_pultec", "bass_bus", "AMX:bass_pultec"),
    ("gtr_rear_bus", "gtr_bus", "AMX:gtr_rear_bus"),
    ("synth_ms_stage", "synth_bus", "AMX:synth_ms_stage"),
    ("synth_quad_widen", "synth_bus", "AMX:synth_quad_widen"),
    ("vocal_channel", "vocal_bus", "AMX:vocal_channel"),
    ("vocal_hf_air", "vocal_bus", "AMX:vocal_hf_air"),
    ("vocal_delay", "vocal_bus", "AMX:vocal_delay"),
    ("lead_channel", "lead_bus", "AMX:lead_channel"),
    ("lead_delay", "lead_bus", "AMX:lead_delay"),
)


def _is_lead_eq_guarded_spec(sp: StemSpec) -> bool:
    return bool(
        (sp.role in FEATURED_LEAD_ROLES or is_featured_lead_solo_guitar(sp.name, sp.role))
        and sp.role != "sfx"
    )


def build_bus_slots(
    specs: Sequence[StemSpec],
    topology: TrackTopology,
    idx_by_tid: Mapping[int, int],
) -> tuple[dict[str, int | None], int | None, dict[str, int | None]]:
    """Resolve canonical bus/leaf target track IDs and control-field fallbacks."""
    kick_tid = topology.stereo_bus_for("kick", prefer_bus=False)
    drum_tid = topology.stereo_bus_for("drums", exclude=(kick_tid,), prefer_bus=True)
    snare_tid = topology.stereo_bus_for("snare", exclude=(drum_tid, kick_tid), prefer_bus=False)
    clean_gtr = next(
        (
            s.track_idx
            for s in specs
            if s.role in ("guitar", "other")
            and any(t in s.name.lower() for t in ("clean", "acoustic"))
            and "rhythm" not in s.name.lower()
        ),
        None,
    )
    raw_slots: dict[str, int | None] = {
        "kick_punch": kick_tid,
        "drum_bus": drum_tid,
        "snare_bus": snare_tid,
        "cym_deharsh": topology.cymbal_deharsh_target(),
        "bass_bus": topology.stereo_bus_for("bass", prefer_bus=True),
        "rhythm_gtr": topology.stereo_bus_for("rhythm_gtr", prefer_bus=False),
        "gtr_bus": topology.stereo_bus_for(("guitar", "rhythm_gtr"), prefer_bus=True),
        "clean_gtr": clean_gtr,
        "synth_bus": topology.synth_bus(),
        "vocal_bus": topology.stereo_bus_for(("vocal", "vocals", "lead_vocal"), prefer_bus=True),
        "lead_bus": topology.lead_bus(),
        "gtr_ms_target": topology.gtr_ms_target(),
    }
    bus_slots = {
        k: (v if (v is not None and v in idx_by_tid) else None) for k, v in raw_slots.items()
    }
    lead_ctrl_tid = topology._stereo_tiered(
        (("lead_guitar", "lead_vocal", "lead"), ("synth_lead", "vocal")),
        exclude=(bus_slots["gtr_bus"], bus_slots["drum_bus"]),
    )
    ctrl_fallback_tracks: dict[str, int | None] = {
        "bus_vol_guitars_db": bus_slots["rhythm_gtr"] or bus_slots["gtr_bus"],
        "bus_vol_lead_db": lead_ctrl_tid,
        "bus_vol_drums_db": bus_slots["drum_bus"],
        "bus_vol_bass_db": bus_slots["bass_bus"],
        "bus_vol_kick_db": bus_slots["kick_punch"],
        "bus_vol_snare_db": bus_slots["snare_bus"],
        "bus_vol_clean_gtr_db": bus_slots["clean_gtr"],
        "bus_vol_synths_db": bus_slots["synth_bus"],
    }
    return bus_slots, lead_ctrl_tid, ctrl_fallback_tracks


def build_bus_fx_modules(
    bus_slots: Mapping[str, int | None],
    *,
    sr: int,
    extended_bus_fx: bool,
    device: torch.device,
    diff_ducked_delay_cls: Any = None,
) -> tuple[nn.ModuleDict, nn.Parameter | None]:
    """Instantiate role-scoped differentiable studio bus FX modules."""
    bus_fx = nn.ModuleDict()
    drum_subc_raw: nn.Parameter | None = None
    if bus_slots["kick_punch"] is not None:
        bus_fx["kick_punch"] = DiffDynPunch(sr=sr, device=device)
    if bus_slots["drum_bus"] is not None:
        bus_fx["drum_punch"], bus_fx["drum_subc"] = (
            DiffDynPunch(sr=sr, device=device),
            dmc._DiffSubContour(sr=sr, device=device),
        )
        bus_fx["drum_glue_clip"] = DiffBusGlueClip(sr=sr, max_gr_db=12.0, device=device)
        drum_subc_raw = nn.Parameter(
            torch.tensor([-0.2, -0.8, 0.0], dtype=torch.float32, device=device)
        )
        if extended_bus_fx:
            bus_fx["drum_shell"] = DiffShellAuthority(sr=sr, device=device)
            bus_fx["drum_tape_silk"] = DiffTapeSilkProxy(sr=sr, device=device)
    if bus_slots["snare_bus"] is not None and extended_bus_fx and diff_ducked_delay_cls is not None:
        bus_fx["snare_delay"] = diff_ducked_delay_cls(sr=sr, out_mode=0, device=device)
    if bus_slots["cym_deharsh"] is not None:
        bus_fx["cym_deharsh"] = BoundedSpectralDeharsh(
            sr=sr, device=device, rails=CYMBAL_DEHARSH_RAILS
        )
        if extended_bus_fx:
            bus_fx["cym_fizz"] = DiffTonalFizz(sr=sr, device=device)
    if bus_slots["bass_bus"] is not None:
        bus_fx["bass_pultec"] = DiffKickBassResonantLC(
            sr=sr, ap2_active=(not extended_bus_fx), device=device
        )
        if extended_bus_fx:
            bus_fx["bass_split_band"] = DiffSplitBandBass(sr=sr, device=device)
        else:
            bus_fx["bass_loudness_shaper"] = DiffBandLoudnessShaper(sr=sr, device=device)
    if bus_slots["rhythm_gtr"] is not None:
        bus_fx["gtr_dyn_lm"] = DiffDynLowMidClarity(sr=sr, device=device)
        if extended_bus_fx:
            bus_fx["gtr_djent"] = DiffDjentLowEndLock(sr=sr, device=device)
    if bus_slots["gtr_ms_target"] is not None:
        bus_fx["gtr_ms_stage"] = DiffBandedMSStage(sr=sr, device=device)
    if bus_slots["gtr_bus"] is not None and extended_bus_fx:
        bus_fx["gtr_rear_bus"] = DiffBusGlueClip(
            sr=sr, dual_mono=True, rear_bus_mode=True, device=device
        )
        if diff_ducked_delay_cls is not None:
            bus_fx["gtr_delay"] = diff_ducked_delay_cls(sr=sr, out_mode=0, device=device)
    if bus_slots["synth_bus"] is not None:
        bus_fx["synth_ms_stage"] = DiffBandedMSStage(sr=sr, sub_mono_pct=0.0, device=device)
        if extended_bus_fx:
            bus_fx["synth_quad_widen"] = DiffQuadWidener(sr=sr, device=device)
    if bus_slots["vocal_bus"] is not None:
        bus_fx["vocal_channel"] = DiffVocalChannel(sr=sr, is_vocal=True, device=device)
        if extended_bus_fx:
            bus_fx["vocal_hf_air"] = DiffHFExciter(sr=sr, device=device)
        if diff_ducked_delay_cls is not None:
            bus_fx["vocal_delay"] = diff_ducked_delay_cls(sr=sr, out_mode=0, device=device)
    if bus_slots["lead_bus"] is not None:
        bus_fx["lead_channel"] = DiffVocalChannel(sr=sr, is_vocal=False, device=device)
        if diff_ducked_delay_cls is not None:
            bus_fx["lead_delay"] = diff_ducked_delay_cls(sr=sr, out_mode=0, device=device)
    return bus_fx, drum_subc_raw


def collect_recipe_ops_bundle(
    graph: Any,
    p: Mapping[str, Any],
    *,
    lock_cab: bool,
    active_masks: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Collect active leaf, bus, post-deharsh, master, and mask outputs into a recipe bundle."""
    active_eq = int((torch.linalg.norm(graph.eq_block.data, dim=1) > 1e-6).sum().item())
    leaf_ops = (
        [
            graph.bus_fx[k].to_recipe_op(tid, f"{cn}@T{tid}")
            for k, sk, cn in _LEAF_FX_MAP
            if k in graph.bus_fx and (tid := graph.bus_slots.get(sk)) is not None
        ]
        if graph.use_bus_fx
        else []
    )
    if graph.lfo_stabilizer is not None and graph.lfo_active_tracks:
        leaf_ops.extend(
            graph.lfo_stabilizer.to_recipe_op(tid, f"AMX:lfo_stab@T{tid}")
            for tid in sorted(graph.lfo_active_tracks)
        )
    if graph.bleed_expander is not None and graph.bleed_active_tracks:
        leaf_ops.extend(
            graph.bleed_expander.to_recipe_op(tid, f"AMX:bleed_exp@T{tid}")
            for tid in sorted(graph.bleed_active_tracks)
        )
    bus_ops = (
        [
            graph.bus_fx[k].to_recipe_op(tid, f"{cn}@T{tid}")
            for k, sk, cn in _BUS_FX_MAP
            if k in graph.bus_fx and (tid := graph.bus_slots.get(sk)) is not None
        ]
        if graph.use_bus_fx
        else []
    )
    if (
        graph.use_bus_fx
        and "drum_subc" in graph.bus_fx
        and (tid := graph.bus_slots.get("drum_bus")) is not None
    ):
        sc_sl = DSP_PLUGIN_SPECS["alchemist/sub_contour"].pack_sliders(
            sub_contrast_pct=round(float(p["dr_sc_pct"]), 1),
            sub_gain_db=round(float(p["dr_sc_gain"]), 3),
            sub_low_hz=30.0,
            sub_high_hz=round(float(p["dr_sc_hi"]), 1),
            mix_pct=100.0,
        )
        bus_ops.append(
            {
                "op": "insert_jsfx",
                "track": int(tid),
                "js_path": "alchemist/sub_contour",
                "sliders": sc_sl,
                "custom_name": f"AMX:drum_subc@T{tid}",
            }
        )
    post_s = (
        [graph.bus_fx["gtr_ms_stage"].to_recipe_op(tid, f"AMX:gtr_ms_stage@T{tid}")]
        if (
            graph.use_bus_fx
            and "gtr_ms_stage" in graph.bus_fx
            and (tid := (graph.bus_slots.get("gtr_ms_target") or graph.bus_slots.get("gtr_bus")))
            is not None
        )
        else []
    )
    if (
        graph.use_bus_fx
        and "gtr_delay" in graph.bus_fx
        and (tid := graph.bus_slots.get("gtr_bus")) is not None
    ):
        post_s.append(graph.bus_fx["gtr_delay"].to_recipe_op(tid, f"AMX:gtr_delay@T{tid}"))
    cab_sel = (
        graph.cab_ir_simplex.snap_winning_pair(
            lock=lock_cab, target_tracks=graph.cab_ir_tracks
        ).to_dict()
        if (
            graph.cab_ir_simplex is not None
            and graph.cab_ir_tracks
            and hasattr(graph.cab_ir_simplex, "snap_winning_pair")
        )
        else None
    )
    mg_op = (
        graph.master_glue.to_recipe_op(0, "Alchemist:vca_glue_clip@master")
        if graph.master_glue is not None
        else None
    )
    mm_op = (
        graph.master_mb.to_recipe_op(0, "Alchemist:mb4_lr4_dyn@master")
        if graph.master_mb is not None
        else None
    )
    masks_out = (
        dict(active_masks)
        if active_masks is not None
        else {
            "eq": (torch.linalg.norm(graph.eq_block.data, dim=1, keepdim=True) > 1e-6).to(
                graph.eq_block.dtype
            ),
            "lpf": (graph.lpf_gate.data > 1e-6).to(graph.lpf_gate.dtype),
            "fader": ((graph.fader_db.data - graph.fader_center).abs() > 1e-6).to(
                graph.fader_db.dtype
            ),
            "pan": (graph.pan_db.data.abs() > 1e-6).to(graph.pan_db.dtype),
            "delay": (graph.delay_ms.data.abs() > 1e-6).to(graph.delay_ms.dtype),
            "room": (graph.room_send.data > 1e-6).to(graph.room_send.dtype),
        }
    )
    return {
        "specs": graph.specs,
        "edges": graph.edges,
        "deharsh_tracks": graph.deharsh_tracks,
        "sparse_quiet_tracks": sorted(graph.sparse_quiet_tracks),
        "safe_ceiling_dbtp": graph.safe_ceiling_dbtp,
        "params": p,
        "leaf_ops": leaf_ops,
        "bus_ops": bus_ops,
        "post_deharsh_ops": post_s,
        "n_eq_bands": graph.n_eq_bands,
        "master_params": graph.master_rack.export_params(0)
        if hasattr(graph.master_rack, "export_params")
        else {},
        **({"master_glue_op": mg_op} if mg_op is not None else {}),
        **({"master_mb_op": mm_op} if mm_op is not None else {}),
        "deharsh_params": graph.deharsh_node.export_params()
        if (graph.deharsh_node is not None and hasattr(graph.deharsh_node, "export_params"))
        else None,
        **({"cab_ir_selection": cab_sel} if cab_sel is not None else {}),
        "active_eq_blocks": active_eq,
        "pruned_eq_blocks": graph.K - active_eq,
        "pruned_eq_pct": round(100.0 * (graph.K - active_eq) / graph.K, 1),
        "masks": masks_out,
    }


@torch.no_grad()
def lock_and_prune_graph(
    graph: Any,
    *,
    eq_block_tol: float = 0.06,
    hpf_tol: float = 0.40,
    lpf_tol: float = 0.65,
    fader_tol_db: float = 0.18,
    pan_tol_db: float = 0.45,
    delay_tol_ms: float = 0.04,
    room_tol: float = 0.015,
    max_eq: int | None = None,
    energy_weights: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Hard-lock polarity, prune sub-threshold EQ/LPF/fader/pan/delay/room blocks, and export bundle."""
    pol_c = torch.where(
        graph.pol_mask > 0.5,
        torch.cos(graph.pol_theta.data),
        torch.ones_like(graph.pol_theta.data),
    )
    graph.pol_hard_sign.copy_(
        torch.where(pol_c < 0.0, -torch.ones_like(pol_c), torch.ones_like(pol_c))
    )
    graph.pol_hard_locked = True
    graph.eq_block.data[:, 1:].mul_(
        (graph.eq_block.data[:, 1:].abs() >= 0.035).to(graph.eq_block.dtype)
    )
    if spairs := graph._serial_ancestor_pairs():
        pc = graph.effective_params()
        fkb = torch.stack(
            [
                pc[k].detach()
                for k in (
                    ("f_lm", "f_mid", "f_pr", "f_air")
                    if graph.n_eq_bands == 5
                    else ("f_lm", "f_pr", "f_air")
                )
            ],
            dim=1,
        )
        abd: dict[int, list[int]] = {}
        for a, d in spairs:
            abd.setdefault(d, []).append(a)
        for di in sorted(abd, key=lambda x: len(abd[x])):
            ld, ancs = (
                float(graph.eq_lim[di].item()),
                [a for a in abd[di] if float(graph.eq_lim[a].item()) > 1e-4],
            )
            if ld <= 1e-4 or not ancs:
                continue
            if any(float(graph.eq_block.data[a, 0].item()) >= hpf_tol for a in ancs):
                graph.eq_block.data[di, 0] = 0.0
            for bd in range(graph.eq_block.shape[1] - 1):
                gd = float(graph.eq_block.data[di, bd + 1].item()) * ld
                if abs(gd) < 0.25:
                    continue
                fd = float(fkb[di, bd].item())
                stk = sum(
                    float(graph.eq_block.data[a, ba + 1].item()) * float(graph.eq_lim[a].item())
                    for a in ancs
                    for ba in range(graph.eq_block.shape[1] - 1)
                    if float(graph.eq_block.data[a, ba + 1].item()) * gd > 0.0
                    and abs(math.log2(max(fd, 1.0) / max(float(fkb[a, ba].item()), 1.0))) <= 0.60
                )
                if stk * gd > 0.0 and abs(stk + gd) > 3.2:
                    graph.eq_block.data[di, bd + 1] = (
                        math.copysign(min(abs(gd), max(0.0, 3.2 - abs(stk))), gd) / ld
                    )
    gn = torch.linalg.norm(graph.eq_block.data[:, 1:], dim=1)
    keep = gn >= float(eq_block_tol)
    if max_eq is not None and int(keep.sum().item()) > int(max_eq):
        rn = torch.where(
            keep,
            (energy_weights.to(gn).clamp(min=0.0) * gn) if energy_weights is not None else gn,
            torch.full_like(gn, -1.0),
        )
        ti = torch.topk(rn, int(max_eq)).indices
        keep = torch.zeros(graph.K, dtype=torch.bool, device=graph.eq_block.device)
        keep[ti] = True
    kf, hb = (
        keep.to(graph.eq_block.dtype),
        (graph.eq_block.data[:, 0] >= hpf_tol).to(graph.eq_block.dtype),
    )
    if max_eq is None or int(keep.sum().item()) < int(max_eq):
        ho, rem = (
            (~keep) & (hb > 0.5) & (graph.eq_lim > 1e-4),
            (graph.K if max_eq is None else max(0, int(max_eq) - int(keep.sum().item()))),
        )
        if int(ho.sum().item()) > rem:
            hi = torch.nonzero(ho, as_tuple=False).reshape(-1)[:rem]
            ho = torch.zeros(graph.K, dtype=torch.bool, device=graph.eq_block.device)
            ho[hi] = True
        khf = (keep | ho).to(graph.eq_block.dtype)
    else:
        khf = kf
    graph.eq_block.data[:, 0] = hb * khf
    graph.eq_block.data[:, 1:].mul_(kf.unsqueeze(1))
    graph.lpf_gate.data = (
        (graph.lpf_gate.data >= max(float(hpf_tol), float(lpf_tol))) & keep & (graph.eq_lim > 1e-4)
    ).to(graph.lpf_gate.dtype)
    fd = graph.fader_db.data - graph.fader_center
    graph.fader_db.data.copy_(graph.fader_center + fd * (fd.abs() >= fader_tol_db).to(fd.dtype))
    for prm, tol in ((graph.pan_db, pan_tol_db), (graph.delay_ms, delay_tol_ms)):
        prm.data.mul_((prm.data.abs() >= tol).to(prm.dtype))
    for i, sp in enumerate(graph.specs):
        if sp.track_idx in graph.sparse_quiet_tracks:
            graph.pan_db.data[i] = graph.delay_ms.data[i] = 0.0
    graph.room_send.data.mul_((graph.room_send.data >= room_tol).to(graph.room_send.dtype))
    return graph._collect_recipe_ops_bundle(
        {k: v.detach().cpu().numpy() for k, v in graph.effective_params().items()}, lock_cab=True
    )
