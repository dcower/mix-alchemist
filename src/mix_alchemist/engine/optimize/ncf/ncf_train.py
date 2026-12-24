"""Control-field topology resolution and differentiable `DiffMacroArcLoss`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mix_alchemist.engine.optimize.ncf.ncf_model import (
    _FORBIDDEN_FX_TOKENS,
    _FORBIDDEN_LABEL_TOKENS,
    CONTROL_FIELD_SLEW_CAP_DB_S,
    ControlChannelSpec,
)
from mix_alchemist.engine.track_topology import TrackTopology


def _is_phase_safe_channel(spec: ControlChannelSpec) -> bool:
    if spec.kind == "volenv2":
        return int(spec.track) > 0
    fm = spec.fx_match.lower()
    lbl = spec.label.lower()
    if any(tok in fm for tok in _FORBIDDEN_FX_TOKENS):
        return False
    return not any(tok in lbl for tok in _FORBIDDEN_LABEL_TOKENS)


def _coerce_topology_for_control(
    sess: Any,
    specs_or_items: Sequence[Any],
    protected_vol_tracks: set[int],
    topology: TrackTopology | None,
) -> TrackTopology:
    if topology is not None:
        return topology
    norm_items: list[dict[str, Any]] = []
    for it in specs_or_items:
        if isinstance(it, Mapping):
            norm_items.append(dict(it))
        else:
            norm_items.append(
                {
                    "orig": int(getattr(it, "track_idx", 0)),
                    "name": str(getattr(it, "name", "")),
                    "role": str(getattr(it, "role", "other")),
                    "is_bus": bool(getattr(it, "is_bus", False)),
                    "parent": getattr(it, "parent_idx", None),
                }
            )
    bg = getattr(sess, "base_graph", None)
    if bg is not None and getattr(bg, "tracks", None):
        pmap = {
            int(it["orig"]): (None if it.get("parent") is None else int(it["parent"]))
            for it in norm_items
            if it.get("orig")
        }
        return TrackTopology.from_stage1(bg, sess, norm_items, parent_map=(pmap or None))
    return TrackTopology.from_stem_specs(
        specs_or_items, protected_vol_tids=sorted(protected_vol_tracks)
    )


def resolve_unprotected_control_role_tracks(
    sess: Any,
    specs_or_items: Sequence[Any] = (),
    protected_vol_tracks: Sequence[int] = (),
    *,
    topology: TrackTopology | None = None,
) -> dict[str, int]:
    """Resolve up to 8 core unprotected tracks for Stage-3 & Stage-4 VOLENV2 rides via `TrackTopology`."""
    bg = getattr(sess, "base_graph", None)
    tracks = getattr(bg, "tracks", None) or {}
    t2o = {int(v): int(k) for k, v in (getattr(bg, "orig_to_tid", None) or {}).items()}
    prot_vol = {int(t) for t in protected_vol_tracks} | {
        int(t2o.get(int(tid), int(tid)))
        for tid, tr in tracks.items()
        if tr.get("volenv") is not None
    }
    topo = _coerce_topology_for_control(sess, specs_or_items, prot_vol, topology)
    prot_vol |= {t.tid for t in topo.tracks if t.has_artist_volenv}

    out: dict[str, int] = {}
    for src_map in (
        getattr(sess, "bus_tracks", None) or {},
        getattr(sess, "sub_bus_tracks", None) or {},
    ):
        for k, v in src_map.items():
            if (
                v is not None
                and int(v) > 0
                and int(v) not in prot_vol
                and not topo.is_unsafe_sibling_volenv_target(int(v), protected_vol_tids=prot_vol)
                and str(k).lower() not in out
            ):
                out[str(k).lower()] = int(v)

    _lead_primary = ("lead_guitars", "lead_guitar", "lead_gtr", "lead_vocals", "lead_vocal", "lead")
    for key, check_keys in (
        ("guitars", ("rhythm_guitars", "rhythm_gtr", "gtr_rhythm", "guitars", "guitar")),
        ("drums", ("drums", "drum_bus")),
        ("lead", _lead_primary),
        ("bass", ("bass", "bass_bus", "bass_amp", "bass_di")),
        ("kick", ("kick",)),
        ("snare", ("snare",)),
        ("clean_gtr", ("clean_guitars", "clean_gtr", "acoustic_guitars", "acoustic_gtr")),
        ("synths", ("synths", "synth", "synths_pads", "sub_synth", "keys", "pad")),
    ):
        has_unprot = any(k in out and out[k] not in prot_vol for k in check_keys)
        if not has_unprot:
            cand = topo.volenv2_target_for(key, protected_vol_tids=prot_vol)
            if cand is not None and int(cand) > 0:
                out[key] = int(cand)
    return out


def _resolve_ride_track_map(
    role_tracks: Mapping[str, int] | None,
    protected_vol_tracks: Sequence[int] = (),
) -> dict[str, int]:
    """Map up to 8 core unprotected roles to unique non-master, non-protected track IDs."""
    prot_vol = {int(t) for t in protected_vol_tracks}
    rt = {
        str(k).lower(): int(v)
        for k, v in (role_tracks or {}).items()
        if v is not None and int(v) > 0 and int(v) not in prot_vol
    }
    used: set[int] = set()
    resolved: dict[str, int] = {}
    role_aliases: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("rhythm_gtr", ("rhythm_guitars", "rhythm_gtr", "gtr_rhythm", "guitars", "guitar")),
        (
            "lead_gtr",
            (
                "lead_guitars",
                "lead_guitar",
                "lead_gtr",
                "lead_vocals",
                "lead_vocal",
                "lead",
                "synths_leads",
                "synth_lead",
            ),
        ),
        ("drums", ("drums", "drum_bus")),
        ("bass", ("bass", "bass_bus", "bass_amp", "bass_di")),
        ("kick", ("kick",)),
        ("snare", ("snare",)),
        ("clean_gtr", ("clean_guitars", "clean_gtr", "acoustic_guitars", "acoustic_gtr")),
        (
            "synths",
            (
                "synths",
                "synth",
                "synths_pads",
                "synths_leads",
                "synth_lead",
                "sub_synth",
                "keys",
                "pad",
            ),
        ),
    )
    for canonical, keys in role_aliases:
        tid = next((rt[k] for k in keys if k in rt and rt[k] not in used), None)
        if tid is not None:
            used.add(tid)
            resolved[canonical] = tid
    return resolved


class DiffMacroArcLoss(nn.Module):
    """Differentiable Macro-Arc objective for `NeuralMixControlField`.

    Trains `NeuralMixControlField` to match:
      1. Reference quiet-to-climax LUFS contrast (`delta_l_ref` +/- corridor).
      2. Chorus / climax stereo-width lift (`+10-15%` relative side energy on climax vs quiet/verse).
      3. Quiet-breakdown spatial depth bloom (`+1.5-4.0 dB` higher FDN wet ratio / depth on quiet vs climax).
      4. Smooth Lipschitz slew regularization keeping compiled curves strictly `<= 0.15 dB/s`.

    Strictly neutral-safe: returns exact `0.0` whenever `ctrl_deltas is None` (i.e. `control_field is None`).
    """

    def __init__(
        self,
        *,
        ref_lufs_contrast_db: float = 5.5,
        lufs_contrast_tol_db: float = 1.2,
        width_lift_lo_pct: float = 10.0,
        width_lift_hi_pct: float = 15.0,
        depth_bloom_lo_db: float = 1.5,
        depth_bloom_hi_db: float = 4.0,
        w_lufs_contrast: float = 8.0,
        w_width_lift: float = 10.0,
        w_depth_bloom: float = 6.0,
        w_slew_reg: float = 0.35,
        max_slew_db_s: float = CONTROL_FIELD_SLEW_CAP_DB_S,
        sr: int = 44100,
    ) -> None:
        super().__init__()
        self.ref_lufs_contrast_db = float(np.clip(ref_lufs_contrast_db, 2.5, 11.0))
        self.lufs_contrast_tol_db = max(0.3, float(lufs_contrast_tol_db))
        self.width_lift_lo_pct = float(width_lift_lo_pct)
        self.width_lift_hi_pct = max(self.width_lift_lo_pct + 0.5, float(width_lift_hi_pct))
        self.depth_bloom_lo_db = float(depth_bloom_lo_db)
        self.depth_bloom_hi_db = max(self.depth_bloom_lo_db + 0.5, float(depth_bloom_hi_db))
        self.w_lufs_contrast = float(w_lufs_contrast)
        self.w_width_lift = float(w_width_lift)
        self.w_depth_bloom = float(w_depth_bloom)
        self.w_slew_reg = float(w_slew_reg)
        self.max_slew_db_s = min(float(max_slew_db_s), CONTROL_FIELD_SLEW_CAP_DB_S)
        self.sr = int(sr)

    @classmethod
    def from_ref_bundle(
        cls,
        ref_bundle: Mapping[str, Any] | None,
        *,
        sr: int = 44100,
    ) -> DiffMacroArcLoss:
        arc = ref_bundle.get("song_arc_ref") if isinstance(ref_bundle, Mapping) else None
        if isinstance(arc, Mapping):
            dl = float(arc.get("delta_l_p95_p10", arc.get("delta_l_ref", 5.5)))
        else:
            dl = 5.5
        return cls(ref_lufs_contrast_db=dl, sr=sr)

    @staticmethod
    def _corridor_penalty(
        val: torch.Tensor, lo: float, hi: float, *, delta: float = 1.0
    ) -> torch.Tensor:
        below = F.relu(float(lo) - val)
        above = F.relu(val - float(hi))
        dev = below + above
        return F.huber_loss(dev, torch.zeros_like(dev), reduction="none", delta=float(delta))

    @staticmethod
    def _resolve_climax_quiet_weights(
        S: int,
        dev: torch.device,
        dt: torch.dtype,
        loud_mask: torch.Tensor | None,
        phi_8d: torch.Tensor | None,
        lufs_w: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        if S < 2:
            z = torch.zeros((1, S), dtype=dt, device=dev)
            return z, z, False
        if loud_mask is not None:
            lm = loud_mask.to(dev, dt).reshape(-1)
            if lm.numel() == S:
                qm = (1.0 - lm).clamp(0.0, 1.0)
                if float(lm.sum().item()) >= 0.5 and float(qm.sum().item()) >= 0.5:
                    return lm.view(1, S), qm.view(1, S), True
        if (
            phi_8d is not None
            and phi_8d.ndim == 2
            and phi_8d.shape[0] == S
            and phi_8d.shape[1] >= 4
        ):
            p_cl = phi_8d[:, 3].to(dev, dt)
            med = torch.median(p_cl)
            hi_w = torch.sigmoid(8.0 * (p_cl - med))
            lo_w = 1.0 - hi_w
            if float((p_cl.max() - p_cl.min()).item()) > 0.08:
                return hi_w.view(1, S), lo_w.view(1, S), True
        lu_m = lufs_w.detach().mean(dim=0)
        if float((lu_m.max() - lu_m.min()).item()) > 0.5:
            med_l = torch.median(lu_m)
            hi_w = torch.sigmoid(2.0 * (lu_m - med_l))
            return hi_w.view(1, S), (1.0 - hi_w).view(1, S), True
        z = torch.zeros((1, S), dtype=dt, device=dev)
        return z, z, False

    def forward(
        self,
        x4: torch.Tensor,
        *,
        loud_mask: torch.Tensor | None = None,
        lufs_w: torch.Tensor | None = None,
        phi_8d: torch.Tensor | None = None,
        ctrl_deltas: Mapping[str, torch.Tensor] | None = None,
        room_wet: torch.Tensor | None = None,
        premaster: torch.Tensor | None = None,
        require_control_field: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = x4 if x4.ndim == 4 else x4.unsqueeze(0)
        B, S, _C, _N = x.shape
        dev, dt = x.device, x.dtype
        z0 = torch.zeros((), dtype=dt, device=dev)
        empty_info = {
            "loss_macro_arc": z0,
            "l_macro_lufs": z0,
            "l_macro_width": z0,
            "l_macro_depth": z0,
            "l_macro_slew": z0,
            "macro_lufs_contrast_db": z0,
            "macro_width_lift_pct": z0,
            "macro_depth_bloom_db": z0,
        }
        if require_control_field and not ctrl_deltas:
            return z0, empty_info

        if lufs_w is None:
            lufs_eff = 10.0 * torch.log10((x * x).mean(dim=(-2, -1)).clamp(min=1e-12)) - 0.691
        else:
            lufs_eff = lufs_w.to(dev, dt)
            if lufs_eff.ndim == 1:
                lufs_eff = lufs_eff.unsqueeze(0).expand(B, S)

        cw, qw, has_pair = self._resolve_climax_quiet_weights(
            S, dev, dt, loud_mask, phi_8d, lufs_eff
        )
        if not has_pair:
            return z0, empty_info
        cw_n = cw / cw.sum(dim=1, keepdim=True).clamp(min=1e-6)
        qw_n = qw / qw.sum(dim=1, keepdim=True).clamp(min=1e-6)

        # 1. Quiet-to-climax LUFS contrast
        lufs_climax = (lufs_eff * cw_n).sum(dim=1)
        lufs_quiet = (lufs_eff * qw_n).sum(dim=1)
        contrast_db = lufs_climax - lufs_quiet
        lo_c = max(2.0, self.ref_lufs_contrast_db - self.lufs_contrast_tol_db)
        hi_c = self.ref_lufs_contrast_db + self.lufs_contrast_tol_db
        l_lufs = (
            self.w_lufs_contrast * self._corridor_penalty(contrast_db, lo_c, hi_c, delta=1.0).mean()
        )

        # 2. Chorus / climax stereo-width lift (+10-15% relative side energy on climax vs quiet/verse)
        mid = 0.5 * (x[:, :, 0, :] + x[:, :, 1, :])
        side = 0.5 * (x[:, :, 0, :] - x[:, :, 1, :])
        e_mid = (mid * mid).mean(dim=-1)
        e_side = (side * side).mean(dim=-1)
        side_frac = e_side / (e_mid + e_side + 1e-12)
        sf_climax = (side_frac * cw_n).sum(dim=1)
        sf_quiet = (side_frac * qw_n).sum(dim=1)
        width_lift_pct = 100.0 * (sf_climax / sf_quiet.clamp(min=1e-7) - 1.0)
        # Scale percentage dev by 0.1 so 10% error is ~1.0 unit (balanced with LUFS dB)
        l_width = (
            self.w_width_lift
            * self._corridor_penalty(
                width_lift_pct * 0.1,
                self.width_lift_lo_pct * 0.1,
                self.width_lift_hi_pct * 0.1,
                delta=0.8,
            ).mean()
        )

        # 3. Quiet-breakdown spatial depth bloom (actual FDN wet ratio + control channel)
        depth_terms: list[torch.Tensor] = []
        depth_meas = z0
        if room_wet is not None and premaster is not None:
            rw4 = room_wet.unsqueeze(0) if room_wet.ndim == 3 else room_wet
            pm4 = premaster.unsqueeze(0) if premaster.ndim == 3 else premaster
            e_rw = (rw4 * rw4).mean(dim=(-2, -1))
            e_pm = (pm4 * pm4).mean(dim=(-2, -1)).clamp(min=1e-12)
            if float(e_rw.detach().max().item()) > 1e-11:
                wet_db = 10.0 * torch.log10((e_rw / e_pm).clamp(min=1e-12))
                bloom_audio = (wet_db * qw_n).sum(dim=1) - (wet_db * cw_n).sum(dim=1)
                depth_meas = bloom_audio.mean()
                depth_terms.append(
                    self._corridor_penalty(
                        bloom_audio, self.depth_bloom_lo_db, self.depth_bloom_hi_db, delta=1.0
                    ).mean()
                )
        if ctrl_deltas and "fdn_depth_bloom_db" in ctrl_deltas:
            fd_d = ctrl_deltas["fdn_depth_bloom_db"].to(dev, dt).reshape(1, S)
            bloom_ctrl = (fd_d * qw_n).sum(dim=1) - (fd_d * cw_n).sum(dim=1)
            if not depth_terms:
                depth_meas = bloom_ctrl.mean()
            depth_terms.append(
                self._corridor_penalty(
                    bloom_ctrl, self.depth_bloom_lo_db, self.depth_bloom_hi_db, delta=1.0
                ).mean()
            )
        l_depth = self.w_depth_bloom * (torch.stack(depth_terms).mean() if depth_terms else z0)

        # 4. Lipschitz smoothness / slew regularizer on control-field deltas
        l_slew = z0
        if ctrl_deltas and phi_8d is not None and phi_8d.ndim == 2 and phi_8d.shape[0] == S:
            phi_t = phi_8d.to(dev, dt)
            dphi = torch.linalg.norm(phi_t.unsqueeze(1) - phi_t.unsqueeze(0), dim=-1).clamp(
                min=0.35
            )
            slew_terms: list[torch.Tensor] = []
            # Max safe swing per unit phi change (~10s transition at <=0.15 dB/s -> <=1.5 dB per unit phi)
            max_slope_per_phi = max(0.5, 10.0 * self.max_slew_db_s)
            for k, dv in ctrl_deltas.items():
                if not k.endswith("_db"):
                    continue
                v = dv.to(dev, dt).reshape(S)
                slope = torch.abs(v.unsqueeze(1) - v.unsqueeze(0)) / dphi
                slew_terms.append((F.relu(slope - max_slope_per_phi) ** 2).mean())
            if slew_terms:
                l_slew = self.w_slew_reg * torch.stack(slew_terms).mean()

        total = l_lufs + l_width + l_depth + l_slew
        return total, {
            "loss_macro_arc": total.detach(),
            "l_macro_lufs": l_lufs.detach(),
            "l_macro_width": l_width.detach(),
            "l_macro_depth": l_depth.detach(),
            "l_macro_slew": l_slew.detach(),
            "macro_lufs_contrast_db": contrast_db.mean().detach(),
            "macro_width_lift_pct": width_lift_pct.mean().detach(),
            "macro_depth_bloom_db": depth_meas.detach(),
        }
