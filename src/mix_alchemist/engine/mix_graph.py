"""Alchemist 2.0 Unified Sparse Differentiable Mix Graph (`DiffMixGraph`, consuming `TrackTopology`)."""

from __future__ import annotations

import inspect
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from mix_alchemist.engine import diff_master_chain as dmc
from mix_alchemist.engine.bounded_param import interior_gate
from mix_alchemist.engine.diff_ar_ops import next_fft_size
from mix_alchemist.engine.diff_bus_stage import (
    CYMBAL_DEHARSH_RAILS,
    LFO_PUMPING_RATIO_THRESH,
    BoundedSpectralDeharsh,
    CleanMasterRackV2,
    DiffBandedMSStage,
    DiffBandLoudnessShaper,
    DiffDjentLowEndLock,
    DiffDynLowMidClarity,
    DiffDynPunch,
    DiffKickBassResonantLC,
    DiffLFOStabilizer,
    DiffShellAuthority,
    DiffTonalFizz,
    _diff_mid_unmask,
    _diff_sub_pocket_sc,
    _rbj_band_freqz_batch,
    safe_stft_call,
)
from mix_alchemist.engine.diff_dynamics import DiffBusGlueClip, DiffMultibandDyn, DiffVocalChannel
from mix_alchemist.engine.diff_p1_studio import (
    DiffBleedExpander,
    DiffHFExciter,
    DiffQuadWidener,
    DiffSplitBandBass,
    DiffTapeSilkProxy,
)
from mix_alchemist.engine.diff_recipe_compiler import compile_to_recipe_ops
from mix_alchemist.engine.diff_unmask import DiffBarkUnmaskEdge
from mix_alchemist.engine.dsp_plugin_spec import DSP_PLUGIN_SPECS
from mix_alchemist.engine.mix_graph_losses import PAN_DB_LIMIT, apply_group_lasso_prox
from mix_alchemist.engine.mix_optimizer import optimize_mix_graph
from mix_alchemist.engine.mix_optimizer_state import (
    DiffMixResult,
    aggregate_j_info,
    apply_physical_ema,
    build_optimizer_param_groups,
    collect_bounded_raw_u_modules,
    compute_stem_energy_weights,
    snapshot_physical_state,
    update_physical_ema,
    zero_pruned_adam_state,
)
from mix_alchemist.engine.track_topology import (
    FEATURED_LEAD_ROLES,
    HARD_PAN_LOCK_DB,
    QUIET_MAX_REL_RMS_DB,
    SPARSE_MIN_DUTY_CYCLE,
    SR_DEFAULT,
    StemSpec,
    TrackTopology,
    UnmaskEdge,
    _coerce_spec,
    _dedup_nested_tids,
    _role_family,
    is_featured_lead_solo_guitar,
    is_hard_panned_name,
    is_pan_locked_stem,
)

_LOG = logging.getLogger(__name__)
try:
    from mix_alchemist.engine.diff_fdn import (
        DRUM_FDN_HPF_MAX_HZ,
        DRUM_FDN_HPF_MIN_HZ,
        DRUM_FDN_RT60_MAX_S,
        DRUM_FDN_RT60_MIN_S,
        DRUM_ROOM_SEND_CAP,
        DiffDuckedStereoDelay,
        DiffFDNDepth,
    )
except ImportError as exc:
    _LOG.warning("Optional diff_fdn unavailable (%s); DiffFDNDepth disabled", exc)
    DiffFDNDepth, DiffDuckedStereoDelay = None, None  # type: ignore[assignment]
    (
        DRUM_FDN_HPF_MIN_HZ,
        DRUM_FDN_HPF_MAX_HZ,
        DRUM_FDN_RT60_MIN_S,
        DRUM_FDN_RT60_MAX_S,
        DRUM_ROOM_SEND_CAP,
    ) = 280.0, 480.0, 0.55, 0.90, 0.24
CleanMasterRack, STEM_ALIGN_JSFX = CleanMasterRackV2, "alchemist/stem_trim_align"
DEFAULT_EQ_LIM_DB: float = 6.5
MAX_GRAPH_STEMS: int = 128
DRUM_AIR_SHELF_MAX_DB: float = 1.8
CYMBAL_AIR_SHELF_MAX_DB: float = 1.5
PAN_SEED_AMP_DB: float = 0.15
LEAD_EQ_PRESENCE_FLOOR_DB: float = -0.5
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


def _is_lead_eq_guarded_spec(sp):
    return bool(
        (sp.role in FEATURED_LEAD_ROLES or is_featured_lead_solo_guitar(sp.name, sp.role))
        and sp.role != "sfx"
    )


class DiffMixGraph(nn.Module):
    """Generic K=2..128 hierarchical differentiable console + studio bus primitives + CleanMasterRackV2."""

    def __init__(
        self,
        stem_specs: Sequence[StemSpec | Mapping[str, Any]],
        compiled_plan: Mapping[str, Any] | Any | None = None,
        *,
        topology: TrackTopology | None = None,
        sr: int = SR_DEFAULT,
        safe_ceiling_dbtp: float = -1.04,
        target_full_lufs: float = -11.5,
        fdn_aux: nn.Module | None = None,
        master_rack: nn.Module | None = None,
        vst_nodes: Mapping[int, nn.Module] | None = None,
        deharsh_tracks: Sequence[int] | None = None,
        use_fdn: bool = True,
        use_unmask: bool = True,
        use_bus_fx: bool = True,
        extended_bus_fx: bool = False,
        use_lfo_stabilizer: bool = True,
        lfo_pumping_thresh: float = LFO_PUMPING_RATIO_THRESH,
        use_bleed_expander: bool = True,
        eq_lim_db: float = DEFAULT_EQ_LIM_DB,
        control_field: nn.Module | None = None,
        cab_ir_simplex: nn.Module | None = None,
        cab_ir_tracks: Sequence[int] | None = None,
        pol_allowed: Sequence[bool] | None = None,
        has_native_room: bool | None = None,
        master_rails: Mapping[str, Any] | None = None,
        use_master_glue: bool = False,
        use_master_mb: bool = False,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        specs = tuple(_coerce_spec(s, i) for i, s in enumerate(stem_specs))
        if not (2 <= len(specs) <= MAX_GRAPH_STEMS):
            raise ValueError(f"DiffMixGraph requires 2..{MAX_GRAPH_STEMS} stems, got {len(specs)}")
        self.specs, self.K, self.sr, self.dev = specs, len(specs), int(sr), torch.device(device)
        self.safe_ceiling_dbtp, self.target_full_lufs = (
            float(safe_ceiling_dbtp),
            float(target_full_lufs),
        )
        self.use_bus_fx, self.extended_bus_fx, self.eq_lim_db = (
            bool(use_bus_fx),
            bool(extended_bus_fx),
            float(eq_lim_db),
        )
        self.idx_by_tid, self.idx_by_name = (
            {s.track_idx: i for i, s in enumerate(specs)},
            {s.name: i for i, s in enumerate(specs)},
        )
        self.n_eq_bands = 5 if all(len(s.init_freqs) >= 5 for s in specs) else 4
        init_hp = {s.track_idx for s in specs if (not s.is_bus and is_hard_panned_name(s.name))}
        topo_ok = (
            topology is not None
            and len(topology.graph_tracks) == self.K
            and all(
                t.tid == s.track_idx for t, s in zip(topology.graph_tracks, specs, strict=False)
            )
        )
        self.topology: TrackTopology = (
            topology
            if topo_ok
            else TrackTopology.from_stem_specs(
                specs, has_native_room=has_native_room, hard_panned_tids=init_hp
            )
        )
        self.hard_panned_tracks: set[int] = {
            s.track_idx for s in specs if self.topology.is_mono_or_hard_panned(s.track_idx)
        } | init_hp
        self.sparse_quiet_tracks: set[int] = {
            s.track_idx
            for s in specs
            if (t := self.topology.by_tid.get(s.track_idx)) is not None and t.is_sparse_quiet
        }
        self.edges: tuple[UnmaskEdge, ...] = (
            self.topology.eligible_unmask_pairs(compiled_plan) if use_unmask else ()
        )
        self._grid_cache: dict[tuple[int, torch.device, torch.dtype], tuple[torch.Tensor, ...]] = {}
        self.native_room_families: frozenset[str] = self.topology.native_room_families
        self.has_native_room = (
            bool(self.native_room_families) if has_native_room is None else bool(has_native_room)
        )
        sp_tids = {
            int(s["track"])
            for s in (
                (compiled_plan.get("spatial_depth_sends") or ())
                if isinstance(compiled_plan, Mapping)
                else ()
            )
            if isinstance(s, Mapping) and s.get("track") is not None
        }
        has_sp, pa = (
            bool(sp_tids & set(self.idx_by_tid)),
            (
                [bool(b) for b in pol_allowed]
                if pol_allowed is not None
                else [s.pol_ok for s in specs]
            ),
        )

        def _rm_ok(s):
            return (
                (
                    not (
                        "all" in self.native_room_families
                        or _role_family(s.role) in self.native_room_families
                    )
                )
                and s.room_ok
                and use_fdn
                and (not has_sp or s.track_idx in sp_tids)
            )

        self._fdn_drum_constrained = bool(any(s.role in _DRUM_FAMILY_ROLES for s in specs))

        def _air_hi(s):
            return (
                0.0
                if s.role == "sfx"
                else (
                    min(self.eq_lim_db, CYMBAL_AIR_SHELF_MAX_DB)
                    if s.role in _CYMBAL_ROLES
                    else (
                        min(self.eq_lim_db, DRUM_AIR_SHELF_MAX_DB)
                        if s.role in _DRUM_FAMILY_ROLES
                        else self.eq_lim_db
                    )
                )
            )

        def _flo(s):
            return (
                (max(0.0, float(s.fader_lo_db)) if s.fader_lo_db is not None else 0.0)
                if (s.role in FEATURED_LEAD_ROLES or is_featured_lead_solo_guitar(s.name, s.role))
                else (-s.fader_lim_db if s.fader_lo_db is None else float(s.fader_lo_db))
            )

        for nm, vals in (
            ("fader_lim", [s.fader_lim_db for s in specs]),
            ("fader_lo", [_flo(s) for s in specs]),
            ("fader_center", [0.0] * self.K),
            ("eq_lim", [0.0 if s.role == "sfx" else self.eq_lim_db for s in specs]),
            (
                "lpf_f_lo",
                [15500.0 if s.role in _AIR_SENSITIVE_LPF_ROLES else 6500.0 for s in specs],
            ),
            ("g_air_hi", [_air_hi(s) for s in specs]),
            (
                "room_send_cap",
                [DRUM_ROOM_SEND_CAP if s.role in _DRUM_FAMILY_ROLES else 0.30 for s in specs],
            ),
            (
                "pan_mask",
                [
                    float(
                        s.pan_ok
                        and not s.is_bus
                        and not is_pan_locked_stem(s.name, s.role, s.role)
                        and not self.topology.is_mono_or_hard_panned(s.track_idx)
                    )
                    for s in specs
                ],
            ),
            ("lead_eq_guard_mask", [float(_is_lead_eq_guarded_spec(s)) for s in specs]),
            ("delay_mask", [float(s.delay_ok) for s in specs]),
            ("pol_mask", [float(b) for b in pa]),
            ("room_mask", [float(_rm_ok(s)) for s in specs]),
            ("f_init", [tuple(s.init_freqs[: self.n_eq_bands]) for s in specs]),
            ("stem_reg_scale", [1.0] * self.K),
        ):
            self.register_buffer(nm, torch.tensor(vals, dtype=torch.float32, device=self.dev))
        for nm, sh in (
            ("fader_db", (self.K,)),
            ("pan_db", (self.K,)),
            ("delay_ms", (self.K,)),
            ("pol_theta", (self.K,)),
            ("room_send", (self.K,)),
            ("eq_block", (self.K, self.n_eq_bands)),
            ("eq_freq_shift", (self.K, self.n_eq_bands)),
            ("lpf_gate", (self.K,)),
            ("lpf_freq_shift", (self.K,)),
            ("fdn_raw", (7,)),
        ):
            setattr(self, nm, nn.Parameter(torch.zeros(sh, dtype=torch.float32, device=self.dev)))
        with torch.no_grad():
            self.eq_block.data[:, 0] = 1e-3 * (self.eq_lim > 1e-4).to(torch.float32)
            self.lpf_gate.data.copy_(1e-3 * (self.eq_lim > 1e-4).to(torch.float32))
            self.pol_theta.data.copy_(1e-3 * self.pol_mask)
            self.room_send.data.copy_(1e-5 * self.room_mask)
            sgn = 1.0
            for i in range(self.K):
                if float(self.pan_mask[i].item()) > 0.5:
                    self.pan_db.data[i] = sgn * 1.5e-5
                    sgn = -sgn
        self.lfo_stabilizer: DiffLFOStabilizer | None = (
            DiffLFOStabilizer(sr=self.sr, pumping_thresh=float(lfo_pumping_thresh), device=self.dev)
            if use_lfo_stabilizer
            else None
        )
        self.lfo_active_tracks: set[int] = set()
        self.lfo_pumping_ratios: dict[int, float] = {}
        self._lfo_scanned = False
        self.stem_activity_stats: dict[int, dict[str, Any]] = {}
        self._activity_scanned = bool(self.topology.audio_scanned)
        self.bleed_expander: DiffBleedExpander | None = (
            DiffBleedExpander(sr=self.sr, device=self.dev) if use_bleed_expander else None
        )
        self.bleed_active_tracks: set[int] = set()
        self.bleed_profiles: dict[int, dict[str, float]] = {}
        self._bleed_scanned = False
        self.control_field = control_field
        self._ctrl_bus_vol_tracks = {
            str(ch.key): int(ch.track)
            for ch in (getattr(control_field, "channels", ()) or ())
            if getattr(ch, "kind", "") == "volenv2" and int(getattr(ch, "track", 0)) > 0
        }
        self.cab_ir_simplex, self.cab_ir_tracks, self.cab_ir_mode = cab_ir_simplex, (), "none"
        if self.cab_ir_simplex is not None:
            if cab_ir_tracks is not None:
                self.cab_ir_tracks = tuple(
                    int(t) for t in cab_ir_tracks if int(t) in self.idx_by_tid
                )
                self.cab_ir_mode = (
                    "split_lr"
                    if len(self.cab_ir_tracks) == 2
                    else ("stereo_single" if len(self.cab_ir_tracks) == 1 else "none")
                )
            else:
                from mix_alchemist.engine.diff_cab_ir import select_primary_rhythm_guitar_tracks

                self.cab_ir_tracks, self.cab_ir_mode = select_primary_rhythm_guitar_tracks(specs)
        self.pol_hard_locked = False
        self.register_buffer(
            "pol_hard_sign", torch.ones(self.K, dtype=torch.float32, device=self.dev)
        )
        self.fdn_aux: nn.Module | None = (
            (
                fdn_aux
                if fdn_aux is not None
                else (
                    DiffFDNDepth(sr=self.sr, device=self.dev) if DiffFDNDepth is not None else None
                )
            )
            if (use_fdn and float(self.room_mask.sum().item()) > 0.0)
            else None
        )
        self._bark_unmask = (
            DiffBarkUnmaskEdge("src", "dst", sr=self.sr, learnable=False).to(self.dev)
            if any(e.kind != "sub_pocket" for e in self.edges)
            else None
        )
        self.edge_raw = nn.Parameter(
            torch.full((max(1, len(self.edges)), 3), -0.6, dtype=torch.float32, device=self.dev)
        )
        self.vst_nodes = nn.ModuleDict({str(int(k)): v for k, v in (vst_nodes or {}).items()})
        _kick_tid = self.topology.stereo_bus_for("kick", prefer_bus=False)
        _drum_tid = self.topology.stereo_bus_for("drums", exclude=(_kick_tid,), prefer_bus=True)
        _snare_tid = self.topology.stereo_bus_for(
            "snare", exclude=(_drum_tid, _kick_tid), prefer_bus=False
        )
        _clean_gtr = next(
            (
                s.track_idx
                for s in specs
                if s.role in ("guitar", "other")
                and any(t in s.name.lower() for t in ("clean", "acoustic"))
                and "rhythm" not in s.name.lower()
            ),
            None,
        )
        self.bus_slots: dict[str, int | None] = {
            "kick_punch": _kick_tid,
            "drum_bus": _drum_tid,
            "snare_bus": _snare_tid,
            "cym_deharsh": self.topology.cymbal_deharsh_target(),
            "bass_bus": self.topology.stereo_bus_for("bass", prefer_bus=True),
            "rhythm_gtr": self.topology.stereo_bus_for("rhythm_gtr", prefer_bus=False),
            "gtr_bus": self.topology.stereo_bus_for(("guitar", "rhythm_gtr"), prefer_bus=True),
            "clean_gtr": _clean_gtr,
            "synth_bus": self.topology.synth_bus(),
            "vocal_bus": self.topology.stereo_bus_for(
                ("vocal", "vocals", "lead_vocal"), prefer_bus=True
            ),
            "lead_bus": self.topology.lead_bus(),
            "gtr_ms_target": self.topology.gtr_ms_target(),
        }
        self.bus_slots = {
            k: (v if (v is not None and v in self.idx_by_tid) else None)
            for k, v in self.bus_slots.items()
        }
        self._lead_ctrl_tid = self.topology._stereo_tiered(
            (("lead_guitar", "lead_vocal", "lead"), ("synth_lead", "vocal")),
            exclude=(self.bus_slots["gtr_bus"], self.bus_slots["drum_bus"]),
        )
        self._ctrl_fallback_tracks = {
            "bus_vol_guitars_db": self.bus_slots["rhythm_gtr"] or self.bus_slots["gtr_bus"],
            "bus_vol_lead_db": self._lead_ctrl_tid,
            "bus_vol_drums_db": self.bus_slots["drum_bus"],
            "bus_vol_bass_db": self.bus_slots["bass_bus"],
            "bus_vol_kick_db": self.bus_slots["kick_punch"],
            "bus_vol_snare_db": self.bus_slots["snare_bus"],
            "bus_vol_clean_gtr_db": self.bus_slots["clean_gtr"],
            "bus_vol_synths_db": self.bus_slots["synth_bus"],
        }
        self.bus_fx = nn.ModuleDict()
        if self.use_bus_fx:
            if self.bus_slots["kick_punch"] is not None:
                self.bus_fx["kick_punch"] = DiffDynPunch(sr=self.sr, device=self.dev)
            if self.bus_slots["drum_bus"] is not None:
                self.bus_fx["drum_punch"], self.bus_fx["drum_subc"] = (
                    DiffDynPunch(sr=self.sr, device=self.dev),
                    dmc._DiffSubContour(sr=self.sr, device=self.dev),
                )
                self.bus_fx["drum_glue_clip"] = DiffBusGlueClip(
                    sr=self.sr, max_gr_db=12.0, device=self.dev
                )
                self.drum_subc_raw = nn.Parameter(
                    torch.tensor([-0.2, -0.8, 0.0], dtype=torch.float32, device=self.dev)
                )
                if self.extended_bus_fx:
                    self.bus_fx["drum_shell"] = DiffShellAuthority(sr=self.sr, device=self.dev)
                    self.bus_fx["drum_tape_silk"] = DiffTapeSilkProxy(sr=self.sr, device=self.dev)
            if (
                self.bus_slots["snare_bus"] is not None
                and self.extended_bus_fx
                and DiffDuckedStereoDelay is not None
            ):
                self.bus_fx["snare_delay"] = DiffDuckedStereoDelay(
                    sr=self.sr, out_mode=0, device=self.dev
                )
            if self.bus_slots["cym_deharsh"] is not None:
                self.bus_fx["cym_deharsh"] = BoundedSpectralDeharsh(
                    sr=self.sr, device=self.dev, rails=CYMBAL_DEHARSH_RAILS
                )
                if self.extended_bus_fx:
                    self.bus_fx["cym_fizz"] = DiffTonalFizz(sr=self.sr, device=self.dev)
            if self.bus_slots["bass_bus"] is not None:
                self.bus_fx["bass_pultec"] = DiffKickBassResonantLC(
                    sr=self.sr, ap2_active=(not self.extended_bus_fx), device=self.dev
                )
                if self.extended_bus_fx:
                    self.bus_fx["bass_split_band"] = DiffSplitBandBass(sr=self.sr, device=self.dev)
                else:
                    self.bus_fx["bass_loudness_shaper"] = DiffBandLoudnessShaper(
                        sr=self.sr, device=self.dev
                    )
            if self.bus_slots["rhythm_gtr"] is not None:
                self.bus_fx["gtr_dyn_lm"] = DiffDynLowMidClarity(sr=self.sr, device=self.dev)
                if self.extended_bus_fx:
                    self.bus_fx["gtr_djent"] = DiffDjentLowEndLock(sr=self.sr, device=self.dev)
            if self.bus_slots["gtr_ms_target"] is not None:
                self.bus_fx["gtr_ms_stage"] = DiffBandedMSStage(sr=self.sr, device=self.dev)
            if self.bus_slots["gtr_bus"] is not None and self.extended_bus_fx:
                self.bus_fx["gtr_rear_bus"] = DiffBusGlueClip(
                    sr=self.sr, dual_mono=True, rear_bus_mode=True, device=self.dev
                )
                if DiffDuckedStereoDelay is not None:
                    self.bus_fx["gtr_delay"] = DiffDuckedStereoDelay(
                        sr=self.sr, out_mode=0, device=self.dev
                    )
            if self.bus_slots["synth_bus"] is not None:
                self.bus_fx["synth_ms_stage"] = DiffBandedMSStage(
                    sr=self.sr, sub_mono_pct=0.0, device=self.dev
                )
                if self.extended_bus_fx:
                    self.bus_fx["synth_quad_widen"] = DiffQuadWidener(sr=self.sr, device=self.dev)
            if self.bus_slots["vocal_bus"] is not None:
                self.bus_fx["vocal_channel"] = DiffVocalChannel(
                    sr=self.sr, is_vocal=True, device=self.dev
                )
                if self.extended_bus_fx:
                    self.bus_fx["vocal_hf_air"] = DiffHFExciter(sr=self.sr, device=self.dev)
                if DiffDuckedStereoDelay is not None:
                    self.bus_fx["vocal_delay"] = DiffDuckedStereoDelay(
                        sr=self.sr, out_mode=0, device=self.dev
                    )
            if self.bus_slots["lead_bus"] is not None:
                self.bus_fx["lead_channel"] = DiffVocalChannel(
                    sr=self.sr, is_vocal=False, device=self.dev
                )
                if DiffDuckedStereoDelay is not None:
                    self.bus_fx["lead_delay"] = DiffDuckedStereoDelay(
                        sr=self.sr, out_mode=0, device=self.dev
                    )
        self.master_glue: DiffBusGlueClip | None = (
            DiffBusGlueClip(sr=self.sr, max_gr_db=3.5, device=self.dev)
            if bool(use_master_glue)
            else None
        )
        self.master_mb: DiffMultibandDyn | None = (
            DiffMultibandDyn(sr=self.sr, device=self.dev) if bool(use_master_mb) else None
        )
        raw_s = list(deharsh_tracks or ()) or (
            [self.bus_slots["gtr_bus"]]
            if (self.use_bus_fx and self.bus_slots["gtr_bus"] is not None)
            else []
        )
        self.deharsh_tracks = _dedup_nested_tids(
            [t for t in raw_s if t != self.bus_slots["cym_deharsh"]], specs, self.idx_by_tid
        )
        self._bus_fx_init = {
            k: [p.detach().clone() for p in m.parameters()] for k, m in self.bus_fx.items()
        }
        self.deharsh_node: nn.Module | None = (
            BoundedSpectralDeharsh(sr=self.sr, device=self.dev) if self.deharsh_tracks else None
        )
        self.master_rack: nn.Module = (
            master_rack
            if master_rack is not None
            else CleanMasterRackV2(
                sr=self.sr, safe_ceiling_dbtp=self.safe_ceiling_dbtp, device=self.dev
            )
        )
        if master_rails and hasattr(self.master_rack, "apply_ref_rails"):
            self.master_rack.apply_ref_rails(master_rails)

    def _get_grid(
        self, n_fft: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, ...]:
        key = (int(n_fft), device, dtype)
        if key not in self._grid_cache:
            om = torch.linspace(0.0, math.pi, n_fft // 2 + 1, dtype=dtype, device=device)
            z = torch.complex(torch.cos(-om), torch.sin(-om))
            self._grid_cache[key] = (om, z, z * z)
        return self._grid_cache[key]

    def effective_params(self) -> dict[str, torch.Tensor]:
        pol = (
            self.pol_hard_sign
            if self.pol_hard_locked
            else torch.where(
                self.pol_mask > 0.5, torch.cos(self.pol_theta), torch.ones_like(self.pol_theta)
            )
        )
        fsh, sf, eb = (
            0.38 * torch.tanh(self.eq_freq_shift),
            torch.sigmoid(self.fdn_raw),
            torch.clamp(self.eq_block[:, 1:], -1.0, 1.0),
        )
        eq_g = eb * self.eq_lim.unsqueeze(1)
        all_g = torch.cat(
            [
                eq_g[:, :-1],
                torch.where(
                    eb[:, -1] >= 0.0, eb[:, -1] * self.g_air_hi, eb[:, -1] * self.eq_lim
                ).unsqueeze(1),
            ],
            dim=1,
        )
        if float(self.lead_eq_guard_mask.sum().item()) > 0.5:
            lg_m, rp = self.lead_eq_guard_mask, all_g[:, -2]
            pc = torch.where(
                lg_m > 0.5,
                torch.clamp(rp, min=LEAD_EQ_PRESENCE_FLOOR_DB)
                + 0.05 * (rp - rp.detach()) * (rp < LEAD_EQ_PRESENCE_FLOOR_DB).to(rp.dtype),
                rp,
            )
            all_g = (
                torch.stack([all_g[:, 0], all_g[:, 1], pc, all_g[:, 3]], dim=1)
                if all_g.shape[1] == 4
                else torch.stack([all_g[:, 0], pc, all_g[:, 2]], dim=1)
            )
            hi_c, lo_c = (
                torch.cat(
                    [
                        self.eq_lim.unsqueeze(1).expand(-1, all_g.shape[1] - 1),
                        self.g_air_hi.unsqueeze(1),
                    ],
                    dim=1,
                ),
                -self.eq_lim.unsqueeze(1).expand_as(all_g),
            )
            sh = torch.clamp(
                all_g - lg_m.unsqueeze(1) * torch.clamp(all_g.mean(dim=1, keepdim=True), max=0.0),
                min=lo_c,
                max=hi_c,
            )
            sl = (hi_c - sh).clamp(min=0.0)
            all_g = sh + lg_m.unsqueeze(1) * (-sh.sum(dim=1, keepdim=True)).clamp(min=0.0) * (
                sl / (sl.sum(dim=1, keepdim=True) + 1e-6)
            )
        t60_hi, f_sp = (
            (DRUM_FDN_RT60_MAX_S if self._fdn_drum_constrained else 1.25),
            (self.fader_lim - self.fader_lo).clamp(min=1e-4),
        )
        out = {
            "fader_db": self.fader_lo
            + f_sp
            * interior_gate(
                (self.fader_db - self.fader_lo) / f_sp, lo=0.0, hi=1.0, power=1.0, grad_floor=0.05
            ),
            "pan_db": torch.clamp(self.pan_db, -PAN_DB_LIMIT, PAN_DB_LIMIT) * self.pan_mask,
            "delay_ms": torch.clamp(self.delay_ms, -2.0, 2.0) * self.delay_mask,
            "pol": pol,
            "hpf_g": interior_gate(self.eq_block[:, 0], lo=0.0, hi=1.0, power=2.0),
            "lpf_g": interior_gate(self.lpf_gate, lo=0.0, hi=1.0, power=2.0)
            * (self.eq_lim > 1e-4).to(self.lpf_gate.dtype),
            "f_lpf": torch.clamp(
                torch.maximum(
                    self.lpf_f_lo, 14500.0 * torch.pow(2.0, 0.55 * torch.tanh(self.lpf_freq_shift))
                ),
                6500.0,
                19500.0,
            ),
            "g_lm": all_g[:, 0],
            "g_pr": all_g[:, -2],
            "g_air": all_g[:, -1],
            "f_hp": torch.clamp(self.f_init[:, 0] * torch.pow(2.0, fsh[:, 0]), 22.0, 180.0),
            "f_lm": torch.clamp(self.f_init[:, 1] * torch.pow(2.0, fsh[:, 1]), 110.0, 620.0),
            "f_pr": torch.clamp(self.f_init[:, -2] * torch.pow(2.0, fsh[:, -2]), 1200.0, 5600.0),
            "f_air": torch.clamp(self.f_init[:, -1] * torch.pow(2.0, fsh[:, -1]), 5500.0, 13000.0),
            "room_s": interior_gate(
                self.room_send / self.room_send_cap.clamp(min=1e-6), lo=0.0, hi=1.0, power=1.0
            )
            * self.room_send_cap
            * self.room_mask,
            "fdn_pd": 12.0 + 26.0 * sf[0],
            "fdn_t60": DRUM_FDN_RT60_MIN_S + (t60_hi - DRUM_FDN_RT60_MIN_S) * sf[1],
            "fdn_damp": 3000.0 + 5500.0 * sf[2],
            "fdn_hp": DRUM_FDN_HPF_MIN_HZ + (DRUM_FDN_HPF_MAX_HZ - DRUM_FDN_HPF_MIN_HZ) * sf[3],
            "fdn_w": 0.70 + 0.55 * sf[4],
            "fdn_lpf": 3000.0 + 5500.0 * sf[5],
            "fdn_er_db": -40.0 + 40.0 * sf[6],
            "edge_sig": torch.sigmoid(self.edge_raw),
        }
        if self.n_eq_bands == 5:
            out["g_mid"], out["f_mid"] = (
                all_g[:, 1],
                torch.clamp(self.f_init[:, 2] * torch.pow(2.0, fsh[:, 2]), 420.0, 1700.0),
            )
        if hasattr(self, "drum_subc_raw"):
            sd = torch.sigmoid(self.drum_subc_raw)
            out["dr_sc_pct"], out["dr_sc_gain"], out["dr_sc_hi"] = (
                38.0 * sd[0],
                -0.2 + 1.4 * sd[1],
                115.0 + 80.0 * sd[2],
            )
        return out

    def compute_track_transfers(
        self,
        n_fft: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        active_indices: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        p = self.effective_params()
        om, z1, z2 = self._get_grid(n_fft, device or self.fader_db.device, dtype)
        if active_indices is not None and not active_indices:
            em = torch.empty((0, om.shape[0]), dtype=torch.complex64, device=om.device)
            return em, em, p
        idx = (
            torch.as_tensor(active_indices, dtype=torch.long, device=om.device)
            if active_indices is not None
            else None
        )
        sel = (lambda k: p[k][idx]) if idx is not None else (lambda k: p[k])
        hg, lg = sel("hpf_g"), sel("lpf_g")
        H_eq = (
            (1.0 - hg.unsqueeze(-1))
            + hg.unsqueeze(-1)
            * _rbj_band_freqz_batch(
                sel("f_hp"), torch.zeros_like(hg), 1.41, z1, z2, float(self.sr), "hpf"
            )
        ) * (
            (1.0 - lg.unsqueeze(-1))
            + lg.unsqueeze(-1)
            * _rbj_band_freqz_batch(
                sel("f_lpf"), torch.zeros_like(lg), 1.41, z1, z2, float(self.sr), "lpf"
            )
        )
        H_eq = (
            H_eq
            * _rbj_band_freqz_batch(sel("f_lm"), sel("g_lm"), 1.00, z1, z2, float(self.sr), "band")
            * _rbj_band_freqz_batch(sel("f_pr"), sel("g_pr"), 1.00, z1, z2, float(self.sr), "band")
            * _rbj_band_freqz_batch(
                sel("f_air"), sel("g_air"), 1.20, z1, z2, float(self.sr), "highshelf"
            )
        )
        if self.n_eq_bands == 5:
            H_eq = H_eq * _rbj_band_freqz_batch(
                sel("f_mid"), sel("g_mid"), 0.90, z1, z2, float(self.sr), "band"
            )
        ds = sel("delay_ms") * 0.001 * float(self.sr)
        d0 = torch.floor(ds).detach()
        fr = (ds - d0).unsqueeze(-1)
        ph = -d0.unsqueeze(-1) * om.unsqueeze(0)
        H_t = (
            H_eq * torch.complex(torch.cos(ph), torch.sin(ph)) * ((1.0 - fr) + fr * z1.unsqueeze(0))
        )
        g_l, pd = torch.pow(10.0, sel("fader_db") / 20.0) * sel("pol"), sel("pan_db")
        return (
            H_t * (g_l * torch.pow(10.0, 0.5 * pd / 20.0)).unsqueeze(-1),
            H_t * (g_l * torch.pow(10.0, -0.5 * pd / 20.0)).unsqueeze(-1),
            p,
        )

    def _normalize_stems(
        self, stems: torch.Tensor | Mapping[str | int, torch.Tensor]
    ) -> torch.Tensor:
        if isinstance(stems, Mapping):
            ref = next(iter(stems.values()))
            x = torch.stack(
                [
                    (t.unsqueeze(0) if t.ndim == 2 else t)
                    for s in self.specs
                    for t in (stems.get(s.name, stems.get(s.track_idx, torch.zeros_like(ref))),)
                ],
                dim=0,
            )
        else:
            x = stems.unsqueeze(1) if stems.ndim == 3 else stems
        if x.shape[0] != self.K:
            raise ValueError(f"Expected {self.K} stems, got {x.shape[0]}")
        return x

    @torch.no_grad()
    def compute_activity_reg_weights(
        self, stems: torch.Tensor, *, min_duty: float = SPARSE_MIN_DUTY_CYCLE
    ) -> torch.Tensor:
        fl = float(max(0.0, min(1.0, min_duty)))
        if stems.ndim != 4 or stems.shape[0] != self.K:
            return torch.ones(self.K, dtype=torch.float32, device=self.dev)
        ta = self.topology.with_audio_stats(stems, sr=self.sr, min_duty_cycle=fl)
        return torch.tensor(
            [
                max(fl, min(1.0, float(t.active_frac if t.active_frac is not None else fl)))
                for t in ta.graph_tracks
            ],
            dtype=torch.float32,
            device=self.dev,
        )

    @torch.no_grad()
    def refresh_rhythm_guitar_slots(self, stems: torch.Tensor) -> dict[str, int | None]:
        if stems.ndim == 4 and stems.shape[0] == self.K and not self.topology.audio_scanned:
            self.topology = self.topology.with_audio_stats(stems, sr=self.sr)
        best_r, gb = self.topology.rhythm_guitar_target(), self.bus_slots.get("gtr_bus")
        if (
            best_r is not None
            and best_r != gb
            and best_r in self.idx_by_tid
            and self.bus_slots.get("rhythm_gtr") is not None
        ):
            self.bus_slots["rhythm_gtr"] = best_r
        elif (
            cur := self.bus_slots.get("rhythm_gtr")
        ) is not None and self.topology.is_mono_or_hard_panned(cur):
            prom = self.topology.promote_to_stereo_parent(cur, forbid_lead_descendants=True)
            self.bus_slots["rhythm_gtr"] = prom if prom in self.idx_by_tid else None
        ms_t = self.topology.gtr_ms_target()
        self.bus_slots["gtr_ms_target"] = ms_t if ms_t in self.idx_by_tid else None
        self._ctrl_fallback_tracks["bus_vol_guitars_db"] = self.bus_slots.get("rhythm_gtr") or gb
        return {
            "rhythm_gtr": self.bus_slots.get("rhythm_gtr"),
            "gtr_ms_target": self.bus_slots.get("gtr_ms_target"),
        }

    @torch.no_grad()
    def detect_sparse_quiet_tracks(
        self,
        stems: torch.Tensor,
        *,
        min_duty_cycle: float = SPARSE_MIN_DUTY_CYCLE,
        max_rel_rms_db: float = QUIET_MAX_REL_RMS_DB,
    ) -> dict[int, dict[str, Any]]:
        self.topology = self.topology.with_audio_stats(
            stems, sr=self.sr, min_duty_cycle=min_duty_cycle, max_rel_rms_db=max_rel_rms_db
        )
        self.sparse_quiet_tracks.clear()
        self.stem_activity_stats = {}
        self._activity_scanned = True
        self.stem_reg_scale.copy_(
            torch.tensor(
                [
                    max(
                        float(min_duty_cycle),
                        min(
                            1.0,
                            float(t.active_frac if t.active_frac is not None else min_duty_cycle),
                        ),
                    )
                    for t in self.topology.graph_tracks
                ],
                dtype=torch.float32,
                device=self.dev,
            )
        )
        for i, t in enumerate(self.topology.graph_tracks):
            if not t.is_bus:
                self.stem_activity_stats[t.tid] = {
                    "name": t.name,
                    "duty_cycle": t.active_frac,
                    "rel_rms_db": t.rel_rms_db,
                    "peak_rms_db": t.peak_rms_db,
                    "is_sparse": (t.active_frac or 0.0) < float(min_duty_cycle),
                    "is_quiet": (t.rel_rms_db if t.rel_rms_db is not None else -120.0)
                    < -abs(float(max_rel_rms_db)),
                    "is_featured_loud": bool(
                        (t.peak_rms_db is not None and t.peak_rms_db > -20.0) or t.is_featured_lead
                    ),
                    "sparse_or_quiet": t.is_sparse_quiet,
                }
            if t.is_sparse_quiet:
                self.sparse_quiet_tracks.add(t.tid)
                self.pan_mask.data[i] = self.delay_mask.data[i] = self.pan_db.data[
                    i
                ] = self.delay_ms.data[i] = 0.0
        self.detect_hard_panned_tracks(stems)
        self.refresh_rhythm_guitar_slots(stems)
        if self.bus_slots.get("cym_deharsh") in self.sparse_quiet_tracks:
            self.bus_slots["cym_deharsh"] = self.topology.cymbal_deharsh_target()
        return dict(self.stem_activity_stats)

    @torch.no_grad()
    def detect_hard_panned_tracks(
        self, stems: torch.Tensor, *, hard_pan_db: float = HARD_PAN_LOCK_DB
    ) -> dict[int, float]:
        if stems.ndim != 4 or stems.shape[0] != self.K:
            return {}
        self.topology = self.topology.with_audio_stats(stems, sr=self.sr, hard_pan_db=hard_pan_db)
        locked: dict[int, float] = {}
        for i, t in enumerate(self.topology.graph_tracks):
            if not t.is_bus and t.is_hard_panned:
                self.hard_panned_tracks.add(t.tid)
                self.pan_mask.data[i] = self.pan_db.data[i] = 0.0
                locked[t.tid] = round(float(t.lr_diff_db or 0.0), 2)
        if self.edges and self.hard_panned_tracks:
            new_e, seen_e, chg = [], set(), False
            for ed in self.edges:
                s_sp, d_sp, si, di = (
                    self.specs[ed.src_idx],
                    self.specs[ed.dst_idx],
                    ed.src_idx,
                    ed.dst_idx,
                )
                if s_sp.track_idx in self.hard_panned_tracks and not s_sp.is_bus:
                    chg = True
                    if (
                        pt := self.topology.promote_to_stereo_parent(
                            s_sp.track_idx,
                            forbid_lead_descendants=(
                                s_sp.role not in ("lead_guitar", "lead", "lead_vocal")
                            ),
                        )
                    ) is None:
                        continue
                    si = self.idx_by_tid[pt]
                if d_sp.track_idx in self.hard_panned_tracks and not d_sp.is_bus:
                    chg = True
                    if (
                        pt := self.topology.promote_to_stereo_parent(
                            d_sp.track_idx, forbid_lead_descendants=True
                        )
                    ) is None:
                        continue
                    di = self.idx_by_tid[pt]
                if (
                    si == di
                    or self.specs[si].track_idx in self.topology.ancestors(self.specs[di].track_idx)
                    or self.specs[di].track_idx in self.topology.ancestors(self.specs[si].track_idx)
                    or (si, di, ed.kind) in seen_e
                ):
                    chg = True
                    continue
                seen_e.add((si, di, ed.kind))
                new_e.append(
                    UnmaskEdge(
                        si,
                        di,
                        ed.kind,
                        ed.lo_hz,
                        ed.hi_hz,
                        ed.mode,
                        ed.att_ms,
                        ed.rel_ms,
                        ed.transient_trig_pct,
                        ed.sc_gate_db,
                    )
                )
            if chg:
                self.edges = tuple(new_e)
        return locked

    @torch.no_grad()
    def detect_lfo_pumping_tracks(self, stems: torch.Tensor) -> dict[int, float]:
        self.lfo_active_tracks.clear()
        self.lfo_pumping_ratios.clear()
        self._lfo_scanned = True
        if self.lfo_stabilizer is None:
            return {}
        if not self._activity_scanned:
            self.detect_sparse_quiet_tracks(stems)
        for i, sp in enumerate(self.specs):
            if sp.is_bus:
                continue
            if (
                self.topology.lfo_stabilizer_excluded(sp.track_idx)
                or sp.track_idx in self.sparse_quiet_tracks
            ):
                self.lfo_pumping_ratios[sp.track_idx] = 0.0
                continue
            act, rat = self.lfo_stabilizer.should_activate(stems[i])
            self.lfo_pumping_ratios[sp.track_idx] = rat
            if act:
                self.lfo_active_tracks.add(sp.track_idx)
        return dict(self.lfo_pumping_ratios)

    @torch.no_grad()
    def detect_bleedy_drum_tracks(self, stems: torch.Tensor) -> dict[int, dict[str, float]]:
        self.bleed_active_tracks.clear()
        self.bleed_profiles.clear()
        self._bleed_scanned = True
        if self.bleed_expander is None:
            return {}
        for i, sp in enumerate(self.specs):
            if sp.is_bus or sp.role not in _BLEED_CANDIDATE_ROLES:
                continue
            act, prof = self.bleed_expander.should_activate(stems[i])
            self.bleed_profiles[sp.track_idx] = prof
            if act:
                self.bleed_active_tracks.add(sp.track_idx)
        return dict(self.bleed_profiles)

    def _apply_node_fx(
        self,
        tid: int,
        y: torch.Tensor,
        p: Mapping[str, torch.Tensor],
        *,
        ctrl_mod: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        S = y.shape[0]
        if self.lfo_stabilizer is not None and tid in self.lfo_active_tracks:
            y = self.lfo_stabilizer(y, force_active=True)
        if self.bleed_expander is not None and tid in self.bleed_active_tracks:
            y = self.bleed_expander(y, force_active=True)
        for mk, sk, _ in (*_LEAF_FX_MAP, *_BUS_FX_MAP):
            if tid == self.bus_slots[sk] and mk in self.bus_fx:
                y = self.bus_fx[mk](y)
        if tid == self.bus_slots["drum_bus"] and "drum_subc" in self.bus_fx:
            y = safe_stft_call(
                self.bus_fx["drum_subc"],
                y,
                4096,
                p["dr_sc_pct"].expand(S),
                p["dr_sc_gain"].expand(S),
                p["dr_sc_hi"].expand(S),
                low_freq_hz=30.0,
                q_lo_db=-90.0,
                q_hi_db=-80.0,
            )
        if self.deharsh_node is not None and tid in self.deharsh_tracks:
            y = self.deharsh_node(y)
        if tid == self.bus_slots["gtr_ms_target"] and "gtr_ms_stage" in self.bus_fx:
            y = self.bus_fx["gtr_ms_stage"](y, ctrl_mod=ctrl_mod)
        if tid == self.bus_slots["gtr_bus"] and "gtr_delay" in self.bus_fx:
            y = self.bus_fx["gtr_delay"](y)
        if ctrl_mod:
            seen: set[str] = set()
            for ck, tt in self._ctrl_bus_vol_tracks.items():
                seen.add(ck)
                if ck in ctrl_mod and tt == tid:
                    y = y * torch.pow(
                        10.0, ctrl_mod[ck].to(y.device, y.dtype).reshape(S, 1, 1) / 20.0
                    )
            for ck, ft in self._ctrl_fallback_tracks.items():
                if ck not in seen and ck in ctrl_mod and ft is not None and tid == ft:
                    y = y * torch.pow(
                        10.0, ctrl_mod[ck].to(y.device, y.dtype).reshape(S, 1, 1) / 20.0
                    )
        return y

    def _find_cyclic_edge_indices(
        self,
        children: Mapping[int, Sequence[int]],
        edges_by_dst: Mapping[int, Sequence[tuple[int, UnmaskEdge]]],
    ) -> set[int]:
        adj: dict[int, set[int]] = {i: set() for i in range(self.K)}
        for pi, ch in children.items():
            for ci in ch:
                adj[ci].add(pi)
        for di, el in edges_by_dst.items():
            for _, ed in el:
                if 0 <= ed.src_idx < self.K and 0 <= di < self.K:
                    adj[ed.src_idx].add(di)

        def _reach(s: int, t: int) -> bool:
            seen, st = set(), [s]
            while st:
                if (c := st.pop()) == t:
                    return True
                if c not in seen:
                    seen.add(c)
                    st.extend(adj.get(c, ()))
            return False

        return {
            ei
            for di, el in edges_by_dst.items()
            for ei, ed in el
            if 0 <= ed.src_idx < self.K and 0 <= di < self.K and _reach(di, ed.src_idx)
        }

    def _apply_edges(
        self,
        y: torch.Tensor,
        dst_i: int,
        edges_by_dst: Mapping[int, list[tuple[int, UnmaskEdge]]],
        nodes: Mapping[int, torch.Tensor],
        es: torch.Tensor,
        *,
        cyclic_edges: set[int] | None = None,
        executed_edges: set[int] | None = None,
        skip_dsp: bool = False,
    ) -> torch.Tensor:
        for ei, ed in edges_by_dst.get(dst_i, ()):
            if ed.src_idx in nodes:
                if not skip_dsp:
                    y = (
                        _diff_sub_pocket_sc(
                            y,
                            nodes[ed.src_idx],
                            85.0 + 95.0 * es[ei, 1],
                            4.5 * es[ei, 0],
                            24.0 * es[ei, 2],
                            self.sr,
                            is_bass=(self.specs[dst_i].role == "bass"),
                        )
                        if ed.kind == "sub_pocket"
                        else _diff_mid_unmask(
                            y,
                            nodes[ed.src_idx],
                            ed.lo_hz,
                            ed.hi_hz,
                            4.5 * es[ei, 0],
                            80.0 * es[ei, 1],
                            ed.mode == "mid_only",
                            self.sr,
                            bark_edge=self._bark_unmask,
                            att_ms=ed.att_ms,
                            rel_ms=ed.rel_ms,
                            transient_trig_pct=ed.transient_trig_pct,
                            sc_gate_db=ed.sc_gate_db,
                        )
                    )
                if executed_edges is not None:
                    executed_edges.add(ei)
            elif cyclic_edges is not None and ei in cyclic_edges:
                _LOG.warning(
                    "Skipping cyclic cross-bus unmask edge %d (%d -> %d)", ei, ed.src_idx, dst_i
                )
            else:
                raise RuntimeError(
                    f"Unscheduled non-cyclic cross-bus edge {ei} ({ed.kind}): {ed.src_idx} -> {dst_i}"
                )
        return y

    def forward(
        self,
        stems: torch.Tensor | Mapping[str | int, torch.Tensor],
        *,
        pre_gain: float = 1.0,
        skip_master: bool = False,
        apply_unmask: bool = True,
        apply_bus_fx: bool | None = None,
        loud_mask: torch.Tensor | None = None,
        residual_mix: torch.Tensor | None = None,
        vst_knobs: Mapping[int, torch.Tensor] | None = None,
        phi_8d: torch.Tensor | None = None,
        active_weights: torch.Tensor | None = None,
        ctrl_mod_override: Mapping[str, torch.Tensor] | None = None,
        skip_silent_stems: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Hierarchical bottom-up bus-tree forward pass with bit-exact silent-stem skip."""
        x = self._normalize_stems(stems)
        _K, S, _C, N = x.shape
        n_fft = next_fft_size(N, 2048)
        z_out = torch.zeros((S, 2, N), dtype=x.dtype, device=x.device)
        do_bfx = (
            bool(apply_unmask and self.use_bus_fx) if apply_bus_fx is None else bool(apply_bus_fx)
        )
        if do_bfx and not self._activity_scanned:
            self.detect_sparse_quiet_tracks(x)
        if do_bfx and self.lfo_stabilizer is not None and not self._lfo_scanned:
            self.detect_lfo_pumping_tracks(x)
        if do_bfx and self.bleed_expander is not None and not self._bleed_scanned:
            self.detect_bleedy_drum_tracks(x)
        ctrl_mod = (
            ctrl_mod_override
            if ctrl_mod_override is not None
            else (
                (
                    self.control_field.forward_deltas(
                        phi_8d,
                        active_weights=(
                            active_weights if active_weights is not None else loud_mask
                        ),
                    )
                    if "active_weights"
                    in inspect.signature(self.control_field.forward_deltas).parameters
                    else self.control_field.forward_deltas(phi_8d)
                )
                if (
                    self.control_field is not None
                    and phi_8d is not None
                    and hasattr(self.control_field, "forward_deltas")
                )
                else None
            )
        )
        vst_unc = cab_ir_reg = torch.zeros((), dtype=x.dtype, device=x.device)
        cab_ir_info: dict[str, Any] = {}
        if self.vst_nodes:
            xs = []
            for i, sp in enumerate(self.specs):
                if (k := str(sp.track_idx)) not in self.vst_nodes:
                    xs.append(x[i])
                    continue
                ov = (
                    self.vst_nodes[k](x[i], vst_knobs[sp.track_idx])
                    if (vst_knobs and sp.track_idx in vst_knobs)
                    else self.vst_nodes[k](x[i])
                )
                xs.append(ov[0] if isinstance(ov, tuple) else ov)
                if isinstance(ov, tuple):
                    vst_unc = vst_unc + ov[1]
            x = torch.stack(xs, dim=0)
        ch: dict[int, list[int]] = {i: [] for i in range(self.K)}
        roots: list[int] = []
        for i, sp in enumerate(self.specs):
            (
                ch[self.idx_by_tid[sp.parent_idx]].append(i)
                if (
                    sp.parent_idx is not None
                    and sp.parent_idx in self.idx_by_tid
                    and self.idx_by_tid[sp.parent_idx] != i
                )
                else roots.append(i)
            )
        leaves, buses, s_nodes, s_leaves = (
            [i for i in range(self.K) if not ch[i]],
            [i for i in range(self.K) if ch[i]],
            set(),
            set(),
        )
        if skip_silent_stems:
            pks = x.detach().abs().amax(dim=(1, 2, 3)).cpu().tolist()
            s_leaves = {i for i in leaves if float(pks[i]) < 1e-7}
            s_nodes = set(s_leaves)
            for _ in range(len(buses) + 1):
                if not (
                    ns := {
                        b
                        for b in buses
                        if b not in s_nodes
                        and float(pks[b]) < 1e-7
                        and all(c in s_nodes for c in ch[b])
                    }
                ):
                    break
                s_nodes |= ns
        act_leaves, act_nodes = (
            ([i for i in leaves if i not in s_leaves] if skip_silent_stems else list(leaves)),
            ([i for i in range(self.K) if i not in s_nodes] if s_nodes else None),
        )
        H_l, H_r, p = self.compute_track_transfers(
            n_fft, device=x.device, dtype=x.dtype, active_indices=act_nodes
        )
        h_pos = (
            {ni: pos for pos, ni in enumerate(act_nodes)}
            if act_nodes is not None
            else {i: i for i in range(self.K)}
        )
        cab_bus: set[int] = set()
        if self.cab_ir_simplex is not None and self.cab_ir_tracks:
            cab_lm = {
                tid: pos
                for pos, tid in enumerate(self.cab_ir_tracks)
                if not ch[self.idx_by_tid[tid]]
            }
            cab_bus = {tid for tid in self.cab_ir_tracks if ch[self.idx_by_tid[tid]]}
            if cab_lm:
                x = torch.stack(
                    [
                        (
                            (
                                self.cab_ir_simplex.forward_channel(
                                    x[i], side=("L" if cab_lm[sp.track_idx] == 0 else "R")
                                )
                                if self.cab_ir_mode == "split_lr"
                                else self.cab_ir_simplex(x[i])
                            )
                            if (sp.track_idx in cab_lm and i not in s_leaves)
                            else x[i]
                        )
                        for i, sp in enumerate(self.specs)
                    ],
                    dim=0,
                )
            if hasattr(self.cab_ir_simplex, "regularization_loss"):
                cab_ir_reg, cab_ir_info = self.cab_ir_simplex.regularization_loss()
        nodes, e_by_d, es, exec_e = {}, {}, p["edge_sig"], set()
        if apply_unmask:
            for ei, ed in enumerate(self.edges):
                if not (0 <= ed.src_idx < self.K and 0 <= ed.dst_idx < self.K):
                    raise RuntimeError(f"UnmaskEdge {ei} out of range: {ed.src_idx}->{ed.dst_idx}")
                e_by_d.setdefault(ed.dst_idx, []).append((ei, ed))
        cyc_e = self._find_cyclic_edge_indices(ch, e_by_d) if e_by_d else set()
        leaf_raw = dict.fromkeys(s_leaves, z_out)
        if act_leaves:
            it, ht = (
                torch.tensor(act_leaves, dtype=torch.long, device=x.device),
                torch.tensor([h_pos[i] for i in act_leaves], dtype=torch.long, device=x.device),
            )
            Yl = torch.fft.irfft(
                torch.fft.rfft(x[it], n=n_fft, dim=-1)
                * torch.stack([H_l[ht], H_r[ht]], dim=1).unsqueeze(1),
                n=n_fft,
                dim=-1,
            )[..., :N]
            for pos, i in enumerate(act_leaves):
                leaf_raw[i] = (
                    self._apply_node_fx(self.specs[i].track_idx, Yl[pos], p, ctrl_mod=ctrl_mod)
                    if do_bfx
                    else Yl[pos]
                )
        pend_l = [i for i in leaves if e_by_d.get(i)]
        for i in leaves:
            if not e_by_d.get(i):
                nodes[i] = leaf_raw[i]
        pend_b = list(buses)
        for _ in range(self.K * 2 + 2):
            if not pend_l and not pend_b:
                break
            for allow_c in (False, True):
                prog, nl, nb = False, [], []
                for i in pend_l:
                    if all(
                        (e.src_idx in nodes or (allow_c and ei in cyc_e))
                        for ei, e in e_by_d.get(i, ())
                    ):
                        nodes[i] = self._apply_edges(
                            leaf_raw[i],
                            i,
                            e_by_d,
                            nodes,
                            es,
                            cyclic_edges=cyc_e,
                            executed_edges=exec_e,
                            skip_dsp=(i in s_leaves),
                        )
                        prog = True
                    else:
                        nl.append(i)
                for i in pend_b:
                    if all(c in nodes for c in ch[i]) and all(
                        (e.src_idx in nodes or (allow_c and ei in cyc_e))
                        for ei, e in e_by_d.get(i, ())
                    ):
                        if i in s_nodes:
                            nodes[i] = self._apply_edges(
                                z_out,
                                i,
                                e_by_d,
                                nodes,
                                es,
                                cyclic_edges=cyc_e,
                                executed_edges=exec_e,
                                skip_dsp=True,
                            )
                        else:
                            ac = [nodes[c] for c in ch[i] if c not in s_nodes]
                            bin_ = x[i] + sum(ac) if ac else x[i]
                            if (
                                self.specs[i].track_idx in cab_bus
                                and self.cab_ir_simplex is not None
                            ):
                                bin_ = self.cab_ir_simplex(bin_)
                            yi = self._apply_edges(
                                torch.fft.irfft(
                                    torch.fft.rfft(bin_, n=n_fft, dim=-1)
                                    * torch.stack([H_l[h_pos[i]], H_r[h_pos[i]]], dim=0).unsqueeze(
                                        0
                                    ),
                                    n=n_fft,
                                    dim=-1,
                                )[..., :N],
                                i,
                                e_by_d,
                                nodes,
                                es,
                                cyclic_edges=cyc_e,
                                executed_edges=exec_e,
                            )
                            nodes[i] = (
                                self._apply_node_fx(
                                    self.specs[i].track_idx, yi, p, ctrl_mod=ctrl_mod
                                )
                                if do_bfx
                                else yi
                            )
                        prog = True
                    else:
                        nb.append(i)
                pend_l, pend_b = nl, nb
                if prog:
                    break
                if allow_c or not cyc_e:
                    raise RuntimeError(
                        f"Unscheduled DiffMixGraph dependency: pend_l={pend_l}, pend_b={pend_b}"
                    )
        if len(nodes) != self.K:
            raise RuntimeError(
                f"DiffMixGraph missing nodes: {[i for i in range(self.K) if i not in nodes]}"
            )
        if (
            apply_unmask
            and e_by_d
            and (
                miss := [
                    (ei, e.src_idx, e.dst_idx)
                    for el in e_by_d.values()
                    for ei, e in el
                    if ei not in exec_e and ei not in cyc_e
                ]
            )
        ):
            raise RuntimeError(f"Unscheduled non-cyclic unmask edges: {miss}")
        rs = p["room_s"]
        rw = (
            self.fdn_aux(
                sum(
                    (
                        rs[i] * nodes[i]
                        for i in range(self.K)
                        if self.specs[i].room_ok and i not in s_nodes
                    ),
                    z_out,
                ),
                pre_delay_ms=p["fdn_pd"],
                decay_s=p["fdn_t60"],
                hf_damp_hz=p["fdn_damp"],
                lf_hp_hz=p["fdn_hp"],
                stereo_width=p["fdn_w"],
                wet_db=0.0,
                fdn_lpf_hz=p["fdn_lpf"],
                er_db=p["fdn_er_db"],
                n_fft=n_fft,
            )
            if (
                self.fdn_aux is not None
                and (float(rs.sum().detach().item()) > 1e-8 or torch.is_grad_enabled())
            )
            else z_out
        )
        if ctrl_mod and "fdn_depth_bloom_db" in ctrl_mod and self.fdn_aux is not None:
            rw = rw * torch.pow(
                10.0, ctrl_mod["fdn_depth_bloom_db"].to(rw.device, rw.dtype).reshape(S, 1, 1) / 20.0
            )
        pm = (
            sum((nodes[i] for i in roots if i not in s_nodes), z_out)
            + rw
            + (residual_mix.to(x.device, x.dtype) if residual_mix is not None else 0.0)
        )
        pm4, pol_pen = (
            (pm * float(pre_gain)).unsqueeze(0),
            ((1.0 - p["pol"] ** 2) * self.pol_mask).sum(),
        )
        y_grp = {
            g: sum(
                (nodes[i] for i in roots if i not in s_nodes and self.specs[i].role in rset), z_out
            )
            for g, rset in (
                ("y_drums", ("kick", "snare", "drums", "cymbals", "overheads", "room")),
                ("y_bass", ("bass",)),
                ("y_gtr", ("guitar", "rhythm_gtr", "lead_guitar")),
                ("y_vocals", ("vocal", "vocals", "lead_vocal", "bg_vocals")),
            )
        }
        y_grp["y_other"] = sum(
            (
                nodes[i]
                for i in roots
                if i not in s_nodes
                and self.specs[i].role
                not in (
                    "kick",
                    "snare",
                    "drums",
                    "cymbals",
                    "overheads",
                    "room",
                    "bass",
                    "guitar",
                    "rhythm_gtr",
                    "lead_guitar",
                )
            ),
            z_out,
        )
        y_grp["y_harm"] = sum(
            (
                nodes[i]
                for i in roots
                if i not in s_nodes
                and self.specs[i].role
                not in (
                    "kick",
                    "snare",
                    "drums",
                    "cymbals",
                    "overheads",
                    "room",
                    "bass",
                    "vocal",
                    "vocals",
                    "lead_vocal",
                    "bg_vocals",
                )
            ),
            z_out,
        )
        dlm: dict[str, torch.Tensor] = {}
        for i in range(self.K):
            if i in s_nodes or self.specs[i].is_bus:
                continue
            rl = self.specs[i].role
            gk = (
                "kick"
                if rl == "kick"
                else (
                    "snare"
                    if rl == "snare"
                    else (
                        "toms"
                        if rl in ("toms", "tom")
                        else (
                            "oh_cym"
                            if rl in ("cymbals", "overheads")
                            else ("room" if rl in ("room", "reverb") else None)
                        )
                    )
                )
            )
            if gk is not None:
                dlm[gk] = nodes[i] if gk not in dlm else (dlm[gk] + nodes[i])
        aux = {
            "premaster": pm,
            "room_wet": rw,
            "ctrl_mod": ctrl_mod,
            "nodes": nodes,
            "pol_pen": pol_pen,
            "vst_unc_loss": vst_unc,
            "cab_ir_reg_loss": cab_ir_reg,
            "cab_ir_info": cab_ir_info,
            "silent_leaves_skipped": len(s_leaves),
            "silent_nodes_skipped": len(s_nodes),
            "master_params": {},
            "p": p,
            "drum_leaves": (dlm if len(dlm) >= 2 else None),
            **y_grp,
        }
        if skip_master:
            return pm4, aux
        pm_in = self.master_glue(pm4) if self.master_glue is not None else pm4
        if self.master_mb is not None:
            pm_in = self.master_mb(pm_in)
        y_mix, m_dp = (
            self.master_rack(pm_in, loud_mask=loud_mask, ctrl_mod=ctrl_mod)
            if isinstance(self.master_rack, CleanMasterRackV2)
            else self.master_rack(pm_in)
        )
        aux["master_params"] = m_dp
        return y_mix, aux

    apply_group_lasso_prox = apply_group_lasso_prox

    def _serial_ancestor_pairs(self):
        return list(self.topology.serial_ancestor_pairs())

    _build_optimizer_param_groups = build_optimizer_param_groups
    _compute_stem_energy_weights = compute_stem_energy_weights
    _zero_pruned_adam_state = zero_pruned_adam_state
    _collect_bounded_raw_u_modules = collect_bounded_raw_u_modules
    _snapshot_physical_state = snapshot_physical_state
    _update_physical_ema = update_physical_ema
    _apply_physical_ema = apply_physical_ema

    def _aggregate_j_info(self, infos, weights):
        return aggregate_j_info(infos, weights, device=self.dev)

    def _collect_recipe_ops_bundle(
        self,
        p: Mapping[str, Any],
        *,
        lock_cab: bool,
        active_masks: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        active_eq = int((torch.linalg.norm(self.eq_block.data, dim=1) > 1e-6).sum().item())
        leaf_ops = (
            [
                self.bus_fx[k].to_recipe_op(tid, f"{cn}@T{tid}")
                for k, sk, cn in _LEAF_FX_MAP
                if k in self.bus_fx and (tid := self.bus_slots.get(sk)) is not None
            ]
            if self.use_bus_fx
            else []
        )
        if self.lfo_stabilizer is not None and self.lfo_active_tracks:
            leaf_ops.extend(
                self.lfo_stabilizer.to_recipe_op(tid, f"AMX:lfo_stab@T{tid}")
                for tid in sorted(self.lfo_active_tracks)
            )
        if self.bleed_expander is not None and self.bleed_active_tracks:
            leaf_ops.extend(
                self.bleed_expander.to_recipe_op(tid, f"AMX:bleed_exp@T{tid}")
                for tid in sorted(self.bleed_active_tracks)
            )
        bus_ops = (
            [
                self.bus_fx[k].to_recipe_op(tid, f"{cn}@T{tid}")
                for k, sk, cn in _BUS_FX_MAP
                if k in self.bus_fx and (tid := self.bus_slots.get(sk)) is not None
            ]
            if self.use_bus_fx
            else []
        )
        if (
            self.use_bus_fx
            and "drum_subc" in self.bus_fx
            and (tid := self.bus_slots.get("drum_bus")) is not None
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
            [self.bus_fx["gtr_ms_stage"].to_recipe_op(tid, f"AMX:gtr_ms_stage@T{tid}")]
            if (
                self.use_bus_fx
                and "gtr_ms_stage" in self.bus_fx
                and (tid := (self.bus_slots.get("gtr_ms_target") or self.bus_slots.get("gtr_bus")))
                is not None
            )
            else []
        )
        if (
            self.use_bus_fx
            and "gtr_delay" in self.bus_fx
            and (tid := self.bus_slots.get("gtr_bus")) is not None
        ):
            post_s.append(self.bus_fx["gtr_delay"].to_recipe_op(tid, f"AMX:gtr_delay@T{tid}"))
        cab_sel = (
            self.cab_ir_simplex.snap_winning_pair(
                lock=lock_cab, target_tracks=self.cab_ir_tracks
            ).to_dict()
            if (
                self.cab_ir_simplex is not None
                and self.cab_ir_tracks
                and hasattr(self.cab_ir_simplex, "snap_winning_pair")
            )
            else None
        )
        mg_op = (
            self.master_glue.to_recipe_op(0, "Alchemist:vca_glue_clip@master")
            if self.master_glue is not None
            else None
        )
        mm_op = (
            self.master_mb.to_recipe_op(0, "Alchemist:mb4_lr4_dyn@master")
            if self.master_mb is not None
            else None
        )
        masks_out = (
            dict(active_masks)
            if active_masks is not None
            else {
                "eq": (torch.linalg.norm(self.eq_block.data, dim=1, keepdim=True) > 1e-6).to(
                    self.eq_block.dtype
                ),
                "lpf": (self.lpf_gate.data > 1e-6).to(self.lpf_gate.dtype),
                "fader": ((self.fader_db.data - self.fader_center).abs() > 1e-6).to(
                    self.fader_db.dtype
                ),
                "pan": (self.pan_db.data.abs() > 1e-6).to(self.pan_db.dtype),
                "delay": (self.delay_ms.data.abs() > 1e-6).to(self.delay_ms.dtype),
                "room": (self.room_send.data > 1e-6).to(self.room_send.dtype),
            }
        )
        return {
            "specs": self.specs,
            "edges": self.edges,
            "deharsh_tracks": self.deharsh_tracks,
            "sparse_quiet_tracks": sorted(self.sparse_quiet_tracks),
            "safe_ceiling_dbtp": self.safe_ceiling_dbtp,
            "params": p,
            "leaf_ops": leaf_ops,
            "bus_ops": bus_ops,
            "post_deharsh_ops": post_s,
            "n_eq_bands": self.n_eq_bands,
            "master_params": self.master_rack.export_params(0)
            if hasattr(self.master_rack, "export_params")
            else {},
            **({"master_glue_op": mg_op} if mg_op is not None else {}),
            **({"master_mb_op": mm_op} if mm_op is not None else {}),
            "deharsh_params": self.deharsh_node.export_params()
            if (self.deharsh_node is not None and hasattr(self.deharsh_node, "export_params"))
            else None,
            **({"cab_ir_selection": cab_sel} if cab_sel is not None else {}),
            "active_eq_blocks": active_eq,
            "pruned_eq_blocks": self.K - active_eq,
            "pruned_eq_pct": round(100.0 * (self.K - active_eq) / self.K, 1),
            "masks": masks_out,
        }

    @torch.no_grad()
    def lock_and_prune(
        self,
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
        pol_c = torch.where(
            self.pol_mask > 0.5,
            torch.cos(self.pol_theta.data),
            torch.ones_like(self.pol_theta.data),
        )
        self.pol_hard_sign.copy_(
            torch.where(pol_c < 0.0, -torch.ones_like(pol_c), torch.ones_like(pol_c))
        )
        self.pol_hard_locked = True
        self.eq_block.data[:, 1:].mul_(
            (self.eq_block.data[:, 1:].abs() >= 0.035).to(self.eq_block.dtype)
        )
        if spairs := self._serial_ancestor_pairs():
            pc = self.effective_params()
            fkb = torch.stack(
                [
                    pc[k].detach()
                    for k in (
                        ("f_lm", "f_mid", "f_pr", "f_air")
                        if self.n_eq_bands == 5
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
                    float(self.eq_lim[di].item()),
                    [a for a in abd[di] if float(self.eq_lim[a].item()) > 1e-4],
                )
                if ld <= 1e-4 or not ancs:
                    continue
                if any(float(self.eq_block.data[a, 0].item()) >= hpf_tol for a in ancs):
                    self.eq_block.data[di, 0] = 0.0
                for bd in range(self.eq_block.shape[1] - 1):
                    gd = float(self.eq_block.data[di, bd + 1].item()) * ld
                    if abs(gd) < 0.25:
                        continue
                    fd = float(fkb[di, bd].item())
                    stk = sum(
                        float(self.eq_block.data[a, ba + 1].item()) * float(self.eq_lim[a].item())
                        for a in ancs
                        for ba in range(self.eq_block.shape[1] - 1)
                        if float(self.eq_block.data[a, ba + 1].item()) * gd > 0.0
                        and abs(math.log2(max(fd, 1.0) / max(float(fkb[a, ba].item()), 1.0)))
                        <= 0.60
                    )
                    if stk * gd > 0.0 and abs(stk + gd) > 3.2:
                        self.eq_block.data[di, bd + 1] = (
                            math.copysign(min(abs(gd), max(0.0, 3.2 - abs(stk))), gd) / ld
                        )
        gn = torch.linalg.norm(self.eq_block.data[:, 1:], dim=1)
        keep = gn >= float(eq_block_tol)
        if max_eq is not None and int(keep.sum().item()) > int(max_eq):
            rn = torch.where(
                keep,
                (energy_weights.to(gn).clamp(min=0.0) * gn) if energy_weights is not None else gn,
                torch.full_like(gn, -1.0),
            )
            ti = torch.topk(rn, int(max_eq)).indices
            keep = torch.zeros(self.K, dtype=torch.bool, device=self.eq_block.device)
            keep[ti] = True
        kf, hb = (
            keep.to(self.eq_block.dtype),
            (self.eq_block.data[:, 0] >= hpf_tol).to(self.eq_block.dtype),
        )
        if max_eq is None or int(keep.sum().item()) < int(max_eq):
            ho, rem = (
                (~keep) & (hb > 0.5) & (self.eq_lim > 1e-4),
                (self.K if max_eq is None else max(0, int(max_eq) - int(keep.sum().item()))),
            )
            if int(ho.sum().item()) > rem:
                hi = torch.nonzero(ho, as_tuple=False).reshape(-1)[:rem]
                ho = torch.zeros(self.K, dtype=torch.bool, device=self.eq_block.device)
                ho[hi] = True
            khf = (keep | ho).to(self.eq_block.dtype)
        else:
            khf = kf
        self.eq_block.data[:, 0] = hb * khf
        self.eq_block.data[:, 1:].mul_(kf.unsqueeze(1))
        self.lpf_gate.data = (
            (self.lpf_gate.data >= max(float(hpf_tol), float(lpf_tol)))
            & keep
            & (self.eq_lim > 1e-4)
        ).to(self.lpf_gate.dtype)
        fd = self.fader_db.data - self.fader_center
        self.fader_db.data.copy_(self.fader_center + fd * (fd.abs() >= fader_tol_db).to(fd.dtype))
        for prm, tol in ((self.pan_db, pan_tol_db), (self.delay_ms, delay_tol_ms)):
            prm.data.mul_((prm.data.abs() >= tol).to(prm.dtype))
        for i, sp in enumerate(self.specs):
            if sp.track_idx in self.sparse_quiet_tracks:
                self.pan_db.data[i] = self.delay_ms.data[i] = 0.0
        self.room_send.data.mul_((self.room_send.data >= room_tol).to(self.room_send.dtype))
        return self._collect_recipe_ops_bundle(
            {k: v.detach().cpu().numpy() for k, v in self.effective_params().items()}, lock_cab=True
        )

    @torch.no_grad()
    def export_snapshot_state(
        self, *, active_masks: Mapping[str, torch.Tensor] | None = None
    ) -> dict[str, Any]:
        return self._collect_recipe_ops_bundle(
            {k: v.detach().cpu().numpy() for k, v in self.effective_params().items()},
            lock_cab=False,
            active_masks=active_masks,
        )

    @torch.no_grad()
    def init_lr_symmetry(
        self, stems: torch.Tensor, *, thresh_db: float = 1.2, max_hardpan_db: float = 8.0
    ) -> dict[int, float]:
        if not self._activity_scanned:
            self.detect_sparse_quiet_tracks(stems)
        out: dict[int, float] = {}
        for i, sp in enumerate(self.specs):
            if (
                float(self.pan_mask[i].item()) < 0.5
                or abs(float(self.pan_db[i].item())) > 1e-4
                or not bool(
                    (act := (xi := stems[i].float()).pow(2).mean(dim=(1, 2)) > 1e-7).any().item()
                )
            ):
                continue
            lr_db = 10.0 * math.log10(
                (float(xi[act, 0].pow(2).mean().item()) + 1e-12)
                / (float(xi[act, 1].pow(2).mean().item()) + 1e-12)
            )
            if thresh_db < abs(lr_db) <= max_hardpan_db:
                self.pan_db.data[i] = trim = max(-1.8, min(1.8, -lr_db))
                out[sp.track_idx] = round(trim, 3)
        return out

    @torch.no_grad()
    def init_spatial_pan_seed(
        self,
        stems: torch.Tensor | None = None,
        *,
        amp_db: float = PAN_SEED_AMP_DB,
        hard_pan_db: float = HARD_PAN_LOCK_DB,
    ) -> dict[int, float]:
        if stems is not None:
            self.detect_hard_panned_tracks(stems, hard_pan_db=hard_pan_db)
        seeded, sgn = {}, 1.0
        for i in sorted(
            range(self.K), key=lambda k: (0 if self.specs[k].role in FEATURED_LEAD_ROLES else 1, k)
        ):
            if (
                float(self.pan_mask[i].item()) < 0.5
                or self.specs[i].track_idx in self.sparse_quiet_tracks
            ):
                continue
            if abs(float(self.pan_db[i].item())) >= 0.05:
                sgn = -1.0 if float(self.pan_db[i].item()) > 0.0 else 1.0
                continue
            self.pan_db.data[i] = val = float(sgn * abs(float(amp_db)))
            seeded[self.specs[i].track_idx] = round(val, 4)
            sgn = -sgn
        return seeded

    def snapshot_param_vector(self) -> tuple[list[float], list[str]]:
        vals, names, bt = (
            [],
            [],
            (("lm", "mid", "pr", "air") if self.n_eq_bands == 5 else ("lm", "pr", "air")),
        )
        with torch.no_grad():
            f_db, p_db, r_s, eq_lim, eq_r = (
                self.fader_db.detach().cpu().tolist(),
                self.pan_db.detach().cpu().tolist(),
                self.room_send.detach().cpu().tolist(),
                self.eq_lim.detach().cpu().tolist(),
                self.eq_block[:, 1:].detach().cpu().tolist(),
            )
            for i, sp in enumerate(self.specs):
                lbl = f"T{sp.track_idx}:{sp.role}"
                vals.extend((float(f_db[i]), float(p_db[i]), float(r_s[i]) * 20.0))
                names.extend((f"{lbl}:fader", f"{lbl}:pan", f"{lbl}:room"))
                for t, gv in zip(bt, eq_r[i], strict=False):
                    vals.append(float(gv) * float(eq_lim[i]))
                    names.append(f"{lbl}:eq_{t}")
            if hasattr(self.master_rack, "raw_u") and hasattr(self.master_rack, "keys"):
                vals.extend(float(rv) for rv in self.master_rack.raw_u.detach().cpu().tolist())
                names.extend(f"master:{k}" for k in self.master_rack.keys)
        return vals, names

    @torch.no_grad()
    def apply_param_vector(self, vec: Sequence[float] | np.ndarray) -> None:
        arr, pos, nb, el = (
            [float(v) for v in vec],
            0,
            self.n_eq_bands - 1,
            self.eq_lim.detach().cpu().tolist(),
        )
        fv, pv, rv, er = [], [], [], []
        for i in range(self.K):
            fv.append(arr[pos])
            pv.append(arr[pos + 1])
            rv.append(arr[pos + 2] / 20.0)
            pos += 3
            li = float(el[i])
            er.append(
                [max(-1.0, min(1.0, arr[pos + j] / li)) if li > 1e-4 else 0.0 for j in range(nb)]
            )
            pos += nb
        self.fader_db.data.copy_(
            torch.tensor(fv, dtype=self.fader_db.dtype, device=self.fader_db.device).clamp(
                self.fader_lo, self.fader_lim
            )
        )
        self.pan_db.data.copy_(
            torch.tensor(pv, dtype=self.pan_db.dtype, device=self.pan_db.device).clamp(
                -PAN_DB_LIMIT, PAN_DB_LIMIT
            )
            * self.pan_mask
        )
        self.room_send.data.copy_(
            torch.minimum(
                torch.tensor(rv, dtype=self.room_send.dtype, device=self.room_send.device).clamp(
                    min=0.0
                ),
                self.room_send_cap,
            )
            * self.room_mask
        )
        self.eq_block.data[:, 1:].copy_(
            torch.tensor(er, dtype=self.eq_block.dtype, device=self.eq_block.device)
        )
        if (
            hasattr(self.master_rack, "raw_u")
            and hasattr(self.master_rack, "keys")
            and pos + len(self.master_rack.keys) <= len(arr)
        ):
            self.master_rack.raw_u.data.copy_(
                torch.tensor(
                    arr[pos : pos + len(self.master_rack.keys)],
                    dtype=self.master_rack.raw_u.dtype,
                    device=self.master_rack.raw_u.device,
                )
            )

    def snapshot_console_state(
        self, active_masks: Mapping[str, torch.Tensor] | None = None
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with torch.no_grad():
            eff = self.effective_params()
            gk, fk = (
                (("g_lm", "g_mid", "g_pr", "g_air"), ("f_lm", "f_mid", "f_pr", "f_air"))
                if self.n_eq_bands == 5
                else (("g_lm", "g_pr", "g_air"), ("f_lm", "f_pr", "f_air"))
            )
            gc, fc = (
                [eff[k].detach().cpu().tolist() for k in gk],
                [eff[k].detach().cpu().tolist() for k in fk],
            )
            f_db, p_db, r_s, hg, fh = (
                eff["fader_db"].detach().cpu().tolist(),
                eff["pan_db"].detach().cpu().tolist(),
                eff["room_s"].detach().cpu().tolist(),
                eff["hpf_g"].detach().cpu().tolist(),
                eff["f_hp"].detach().cpu().tolist(),
            )
            eq_m = (
                active_masks["eq"].detach().cpu().tolist()
                if (active_masks and "eq" in active_masks)
                else None
            )
            for i, sp in enumerate(self.specs):
                bs, fs = [round(float(c[i]), 2) for c in gc], [round(float(c[i]), 1) for c in fc]
                ea = (
                    (
                        bool(any(float(m) > 0.5 for m in eq_m[i]))
                        if isinstance(eq_m[i], list)
                        else bool(float(eq_m[i]) > 0.5)
                    )
                    if eq_m is not None
                    else any(abs(v) >= 0.30 for v in bs)
                )
                rows.append(
                    {
                        "track": int(sp.track_idx),
                        "name": str(sp.name),
                        "role": str(sp.role),
                        "is_bus": bool(sp.is_bus),
                        "parent": (int(sp.parent_idx) if sp.parent_idx is not None else None),
                        "fader_db": round(float(f_db[i]), 2),
                        "pan_db": round(float(p_db[i]), 2),
                        "room_send": round(float(r_s[i]), 3),
                        "hpf_on": bool(float(hg[i]) >= 0.35),
                        "hpf_hz": round(float(fh[i]), 1),
                        "eq_active": ea,
                        "eq_bands_db": bs,
                        "eq_freqs_hz": fs,
                    }
                )
        return rows

    def optimize(
        self,
        stems: torch.Tensor | Mapping[str | int, torch.Tensor],
        judge: Callable[..., tuple[torch.Tensor, Mapping[str, Any]]] | None = None,
        **kwargs: Any,
    ) -> DiffMixResult:
        return optimize_mix_graph(self, stems, judge=judge, **kwargs)

    def compile_to_recipe_ops(
        self, pruned_state: Mapping[str, Any] | None = None, **kwargs: Any
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        return compile_to_recipe_ops(
            pruned_state if pruned_state is not None else self.lock_and_prune(), **kwargs
        )
