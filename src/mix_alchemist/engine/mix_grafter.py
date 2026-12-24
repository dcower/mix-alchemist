"""True Stem/Bus Parameter Grafting, Harmonize Polish & RLHF Preference Logging (`alchemist_2 graft`).

Loads saved direction ``graph_state.pt`` snapshots, transplants exact bus + leaf DSP
parameters per role family (``--drums``, ``--bass``, ``--guitars``, ``--vocals``,
``--space``, ``--master``), runs a short ~20-step Harmonize Polish with quadratic anchor
``lam_anchor * (theta - theta_graft)^2`` on grafted tone/dynamics while letting cross-bus
unmasking, ``+-1.5 dB`` fader balance, and master ceiling/glue re-lock cleanly, and
optionally logs per-stem pairwise preferences into ``user_pref_bt.py``.
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from mix_alchemist.engine import alchemist_2 as a2
from mix_alchemist.engine import diff_judge as dj
from mix_alchemist.engine import diff_mix_graph as dmg
from mix_alchemist.engine import mix_explorer as me
from mix_alchemist.engine import stem_pref_features as spf
from mix_alchemist.engine import user_pref_bt as upb

_LOG = logging.getLogger(__name__)

GRAFT_ROLES: tuple[str, ...] = ("drums", "bass", "guitars", "vocals", "space", "master")
STEM_GRAFT_ROLES: tuple[str, ...] = ("drums", "bass", "guitars", "vocals", "other")

PER_STEM_STATE_KEYS: tuple[str, ...] = (
    "fader_db",
    "pan_db",
    "delay_ms",
    "pol_theta",
    "pol_hard_sign",
    "eq_block",
    "eq_freq_shift",
    "lpf_gate",
    "lpf_freq_shift",
)

_BUS_FX_ROLE_PREFIXES: dict[str, tuple[str, ...]] = {
    "drums": (
        "bus_fx.kick_punch.",
        "bus_fx.drum_punch.",
        "bus_fx.drum_subc.",
        "bus_fx.drum_glue_clip.",
        "bus_fx.drum_shell.",
        "bus_fx.drum_tape_silk.",
        "bus_fx.snare_delay.",
        "bus_fx.cym_deharsh.",
        "bus_fx.cym_fizz.",
        "bus_fx.cym_hf_air.",
        "bleed_expander.",
    ),
    "bass": (
        "bus_fx.bass_pultec.",
        "bus_fx.bass_loudness_shaper.",
        "bus_fx.bass_split_band.",
    ),
    "guitars": (
        "bus_fx.gtr_dyn_lm.",
        "bus_fx.gtr_djent.",
        "bus_fx.gtr_ms_stage.",
        "bus_fx.gtr_rear_bus.",
        "bus_fx.gtr_delay.",
        "cab_ir_simplex.",
    ),
    "vocals": (
        "bus_fx.vocal_channel.",
        "bus_fx.vocal_hf_air.",
        "bus_fx.vocal_delay.",
    ),
    "other": (
        "bus_fx.synth_ms_stage.",
        "bus_fx.synth_quad_widen.",
        "lfo_stabilizer.",
    ),
}

_SPACE_STATE_EXACT: frozenset[str] = frozenset({"room_send", "fdn_raw"})
_SPACE_STATE_PREFIXES: tuple[str, ...] = ("fdn_aux.",)
_MASTER_STATE_PREFIXES: tuple[str, ...] = (
    "master_rack.",
    "master_glue.",
    "master_mb.",
    "control_field.",
)

_ROLE_BT_FEATURE_SUBSETS: dict[str, tuple[str, ...]] = {
    "bass": ("bass_mids_250_1200", "bass_sub_vs_growl", "bass_vs_gtr_db", "sub_mono"),
    "guitars": ("gtr_throat_500_1k", "gtr_fizz_3k_8k", "bass_vs_gtr_db", "width_ms", "dgtr_clean"),
    "drums": ("drum_snap_2k_5k", "drum_sub_40_120", "punch", "kp3_clean", "plr_hon"),
    "vocals": ("vocal_presence_2k_5k", "pq_norm", "ce_norm"),
    "space": ("width_ms", "ce_norm", "pq_norm"),
    "master": tuple(spf.PERCEPTUAL_FEATURE_NAMES),
}


@dataclass
class GraftConfig:
    """Configuration for stem/bus parameter grafting, Harmonize Polish & RLHF logging."""

    out_dir: Path
    explore_dir: Path | None = None
    input_path: Path | None = None
    ref_paths: tuple[Path, ...] = ()
    base_donor: str | Path | None = None
    role_donors: Mapping[str, str | Path] = field(default_factory=dict)
    harmonize_steps: int = 20
    lam_anchor: float = 4.0
    max_fader_delta_db: float = 1.5
    harmonize_lr: float = 0.035
    log_prefs_path: Path | None = None
    mode: str = "fast"
    device: str = "auto"
    target_lufs: float | None = None
    dry_run: bool = False
    seed: int = 42
    song_name: str | None = None


@dataclass
class HarmonizeStats:
    """Typed telemetry returned by Harmonize Polish."""

    steps: int
    lam_anchor: float
    max_fader_delta_db_cap: float
    measured_max_fader_delta_db: float
    mean_grafted_tone_drift: float
    unmask_edge_delta_l2: float
    master_param_delta_l2: float
    loss_initial: float
    loss_final: float
    wall_s: float


@dataclass
class GraftResult:
    """Typed output contract for `run_graft`."""

    song_name: str
    out_dir: str
    graph_state_path: str
    recipe_path: str
    report_path: str
    prefs_path: str | None
    donor_map: dict[str, str]
    transplant_summary: dict[str, Any]
    harmonize_stats: HarmonizeStats | None
    artist_fx_safe: bool


def resolve_donor_snapshot_path(spec: str | Path, explore_dir: Path | None = None) -> Path:
    """Resolve a donor direction name, directory, or explicit `graph_state.pt` path."""
    raw = Path(spec).expanduser()
    if raw.is_file():
        return raw.resolve()
    if raw.is_dir() and (raw / "graph_state.pt").is_file():
        return (raw / "graph_state.pt").resolve()
    if explore_dir is not None:
        ed = Path(explore_dir).expanduser().resolve()
        cand_dir = ed / str(spec) / "graph_state.pt"
        if cand_dir.is_file():
            return cand_dir.resolve()
        cand_file = ed / str(spec)
        if cand_file.is_file():
            return cand_file.resolve()
    raise FileNotFoundError(
        f"Could not resolve donor graph_state.pt for {spec!r} (explore_dir={explore_dir})"
    )


def _validate_donor_topology(
    base_snap: Mapping[str, Any], donor_snap: Mapping[str, Any], donor_label: str
) -> None:
    b_specs = base_snap["graph_init"]["specs"]
    d_specs = donor_snap["graph_init"]["specs"]
    if len(b_specs) != len(d_specs):
        raise ValueError(
            f"Donor {donor_label!r} stem count {len(d_specs)} != base stem count {len(b_specs)}"
        )
    b_tids = [int(s["track_idx"]) for s in b_specs]
    d_tids = [int(s["track_idx"]) for s in d_specs]
    if b_tids != d_tids:
        raise ValueError(f"Donor {donor_label!r} track_idx topology {d_tids} != base {b_tids}")


def _deharsh_owner_family(g: dmg.DiffMixGraph) -> str | None:
    if not g.deharsh_tracks:
        return None
    fams = [
        me.stem_role_family(g.specs[g.idx_by_tid[t]].role)
        for t in g.deharsh_tracks
        if t in g.idx_by_tid
    ]
    if not fams:
        return None
    return "guitars" if "guitars" in fams else fams[0]


def _lead_bus_owner_family(g: dmg.DiffMixGraph) -> str:
    lt = g.bus_slots.get("lead_bus")
    if lt is not None and lt in g.idx_by_tid:
        return me.stem_role_family(g.specs[g.idx_by_tid[lt]].role)
    return "guitars"


@torch.no_grad()
def transplant_role_parameters(
    base_snapshot: Mapping[str, Any],
    donor_snapshots: Mapping[str, Mapping[str, Any]],
    *,
    device: str | torch.device = "cpu",
) -> tuple[dmg.DiffMixGraph, dict[str, Any]]:
    """Construct a grafted `DiffMixGraph` by transplanting exact bus + leaf DSP params per role family."""
    g = me.reconstruct_graph_from_state(base_snapshot, device=device)
    new_sd = {k: v.detach().cpu().clone() for k, v in g.state_dict().items()}
    deharsh_fam = _deharsh_owner_family(g)
    lead_fam = _lead_bus_owner_family(g)

    stem_indices_by_fam: dict[str, list[int]] = {r: [] for r in STEM_GRAFT_ROLES}
    for i, sp in enumerate(g.specs):
        stem_indices_by_fam[me.stem_role_family(sp.role)].append(i)

    transplanted_records: dict[str, dict[str, Any]] = {}
    grafted_stem_indices: set[int] = set()
    grafted_param_keys: set[str] = set()

    for role, donor_snap in donor_snapshots.items():
        r_key = str(role).strip().lower()
        if r_key not in GRAFT_ROLES and r_key != "other":
            raise ValueError(f"Unknown graft role {role!r}; expected one of {GRAFT_ROLES}")
        donor_label = str(donor_snap.get("direction") or r_key)
        _validate_donor_topology(base_snapshot, donor_snap, donor_label)
        d_sd = donor_snap["state_dict"]
        copied_keys: list[str] = []
        copied_stems: list[int] = []
        max_verify_err = 0.0

        if r_key in STEM_GRAFT_ROLES:
            idxs = stem_indices_by_fam.get(r_key, [])
            copied_stems = list(idxs)
            grafted_stem_indices.update(idxs)
            for k in PER_STEM_STATE_KEYS:
                if k in new_sd and k in d_sd and idxs:
                    for i in idxs:
                        new_sd[k][i].copy_(d_sd[k][i])
                        err = float((new_sd[k][i] - d_sd[k][i]).abs().max().item())
                        max_verify_err = max(max_verify_err, err)
                    copied_keys.append(k)
                    if k != "fader_db":
                        grafted_param_keys.add(k)

            prefixes = list(_BUS_FX_ROLE_PREFIXES.get(r_key, ()))
            if r_key == "drums" and "drum_subc_raw" in new_sd and "drum_subc_raw" in d_sd:
                new_sd["drum_subc_raw"].copy_(d_sd["drum_subc_raw"])
                copied_keys.append("drum_subc_raw")
                grafted_param_keys.add("drum_subc_raw")
            if r_key == deharsh_fam:
                prefixes.append("deharsh_node.")
            if r_key == lead_fam:
                prefixes.extend(["bus_fx.lead_channel.", "bus_fx.lead_delay."])
            for k in list(new_sd.keys()):
                if any(k.startswith(pfx) for pfx in prefixes) and k in d_sd:
                    new_sd[k].copy_(d_sd[k])
                    max_verify_err = max(
                        max_verify_err, float((new_sd[k] - d_sd[k]).abs().max().item())
                    )
                    copied_keys.append(k)
                    grafted_param_keys.add(k)

        elif r_key == "space":
            for k in list(new_sd.keys()):
                if (
                    k in _SPACE_STATE_EXACT
                    or any(k.startswith(pfx) for pfx in _SPACE_STATE_PREFIXES)
                ) and k in d_sd:
                    new_sd[k].copy_(d_sd[k])
                    max_verify_err = max(
                        max_verify_err, float((new_sd[k] - d_sd[k]).abs().max().item())
                    )
                    copied_keys.append(k)
                    grafted_param_keys.add(k)

        elif r_key == "master":
            for k in list(new_sd.keys()):
                if any(k.startswith(pfx) for pfx in _MASTER_STATE_PREFIXES) and k in d_sd:
                    new_sd[k].copy_(d_sd[k])
                    max_verify_err = max(
                        max_verify_err, float((new_sd[k] - d_sd[k]).abs().max().item())
                    )
                    copied_keys.append(k)
                    grafted_param_keys.add(k)

        transplanted_records[r_key] = {
            "donor": donor_label,
            "n_stems": len(copied_stems),
            "stem_indices": copied_stems,
            "n_state_keys": len(copied_keys),
            "state_keys": sorted(set(copied_keys)),
            "max_verify_abs_err": round(max_verify_err, 9),
        }

    g.load_state_dict({k: v.to(device) for k, v in new_sd.items()}, strict=True)
    summary = {
        "base_donor": str(base_snapshot.get("direction") or "base"),
        "roles": transplanted_records,
        "grafted_stem_indices": sorted(grafted_stem_indices),
        "grafted_param_keys": sorted(grafted_param_keys),
    }
    return g, summary


def _build_master_free_mask(g: dmg.DiffMixGraph) -> torch.Tensor | None:
    """Return boolean mask over `master_rack.raw_u` where True marks ceiling/drive/glue params free to re-lock."""
    if not hasattr(g.master_rack, "keys") or not hasattr(g.master_rack, "raw_u"):
        return None
    free_tokens = ("drive", "ceil", "opto", "adl", "clip", "limit", "link", "release", "atk")
    mask = [any(tok in str(k).lower() for tok in free_tokens) for k in g.master_rack.keys]
    return torch.tensor(mask, dtype=torch.bool, device=g.master_rack.raw_u.device)


def harmonize_grafted_graph(
    g: dmg.DiffMixGraph,
    stems_4d: torch.Tensor,
    *,
    grafted_stem_indices: Sequence[int] | None = None,
    grafted_roles: Sequence[str] = (),
    judge: Callable[..., tuple[torch.Tensor, Mapping[str, Any]]] | None = None,
    judge_kwargs: Mapping[str, Any] | None = None,
    steps: int = 20,
    lam_anchor: float = 4.0,
    max_fader_delta_db: float = 1.5,
    lr: float = 0.035,
    pre_gain: float = 1.0,
    loud_mask: torch.Tensor | None = None,
    residual_mix: torch.Tensor | None = None,
    target_full_lufs: float | None = None,
    critiques: Sequence[Any] | None = None,
    floor_cfg: Any = None,
    judge_weights: Any = None,
    stem_anchor_shifts_db: Mapping[str, float] | None = None,
    locked_fader_indices: Sequence[int] | None = None,
) -> HarmonizeStats:
    """Run short Harmonize Polish with quadratic anchor `lam_anchor * (theta - theta_graft)^2`.

    Anchors grafted stem tone/dynamics (`eq_block`, `eq_freq_shift`, `lpf_*`, `pan_db`,
    `delay_ms`, `bus_fx.*`, `fdn_raw`, `room_send`) while leaving cross-bus unmasking
    (`edge_raw`), ``+-1.5 dB`` fader re-balance, and master ceiling/glue free to re-lock.
    Optional steering args (`critiques`, `floor_cfg`, `judge_weights`, `stem_anchor_shifts_db`,
    `locked_fader_indices`) guide the polish deterministically toward human intent.
    """
    from mix_alchemist.engine import mix_critique as mc

    t0 = time.perf_counter()
    dev = next(g.parameters()).device
    x = g._normalize_stems(stems_4d).to(dev)
    res_t = residual_mix.to(dev) if torch.is_tensor(residual_mix) else residual_mix
    lm = loud_mask.to(dev) if loud_mask is not None else None
    tgt_lu = float(g.target_full_lufs if target_full_lufs is None else target_full_lufs)

    parsed_critiques = mc.parse_critiques(critiques) if critiques else []
    if judge is not None:
        if floor_cfg is not None and hasattr(judge, "floors"):
            judge.floors = floor_cfg
        if judge_weights is not None and hasattr(judge, "weights"):
            judge.weights = judge_weights
        if parsed_critiques and hasattr(judge, "set_critiques"):
            judge.set_critiques(
                parsed_critiques,
                weight=(float(judge_weights.w_critique) if judge_weights is not None else None),
            )
        if stem_anchor_shifts_db and hasattr(judge, "set_stem_anchor_shifts"):
            judge.set_stem_anchor_shifts(stem_anchor_shifts_db)

    theta_graft: dict[str, torch.Tensor] = {
        name: p.detach().clone() for name, p in g.named_parameters() if p.requires_grad
    }
    fader_graft = g.fader_db.detach().clone()
    fader_min = torch.maximum(g.fader_lo, fader_graft - float(max_fader_delta_db))
    fader_max = torch.minimum(g.fader_lim, fader_graft + float(max_fader_delta_db))
    eff_locked = sorted(
        {
            *(int(i) for i in (locked_fader_indices or ())),
            *(int(i) for i in getattr(g, "_steering_locked_fader_indices", ())),
        }
    )
    for li in eff_locked:
        if 0 <= li < g.K:
            fader_min[li] = fader_graft[li]
            fader_max[li] = fader_graft[li]

    stem_mask = torch.ones(g.K, dtype=torch.float32, device=dev)
    if grafted_stem_indices is not None and len(grafted_stem_indices) > 0:
        stem_mask = torch.zeros(g.K, dtype=torch.float32, device=dev)
        for i in grafted_stem_indices:
            if 0 <= int(i) < g.K:
                stem_mask[int(i)] = 1.0
    grafted_role_set = {str(r).strip().lower() for r in grafted_roles}
    master_free_mask = _build_master_free_mask(g)

    n_steps = max(1, int(steps))
    opt = torch.optim.Adam(g.parameters(), lr=float(lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=float(lr) * 0.2)

    loss_initial = float("nan")
    loss_final = float("nan")
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for step in range(n_steps):
        opt.zero_grad(set_to_none=True)
        y_mix, aux = g.forward(
            x, pre_gain=pre_gain, skip_master=False, loud_mask=lm, residual_mix=res_t
        )
        lufs_w = dmg.differentiable_k_lufs(y_mix[0], sr=g.sr)
        tgt_t = torch.full_like(lufs_w, tgt_lu)
        l_lufs = dmg.compute_calibrated_lufs_loss(
            lufs_w, tgt_t, active_mask=lm, weight=10.0, delta=0.35
        )
        tp_approx_db = 20.0 * torch.log10(y_mix.abs().amax().clamp(min=1e-6))
        l_ceil = 40.0 * (F.relu(tp_approx_db - float(g.safe_ceiling_dbtp)) ** 2)

        # Quadratic anchor lam_anchor * (theta - theta_graft)^2 on grafted tone/dynamics
        l_anchor = torch.zeros((), dtype=y_mix.dtype, device=dev)
        for name, param in g.named_parameters():
            if not param.requires_grad or name not in theta_graft:
                continue
            diff = param - theta_graft[name]
            if name == "edge_raw":
                # Cross-bus unmasking stays 100% free to re-lock
                continue
            if name == "fader_db":
                # Faders stay free inside +-max_fader_delta_db with a tiny tie-breaker
                l_anchor = l_anchor + (0.08 * float(lam_anchor)) * (diff * diff).mean()
                continue
            if name in ("eq_block", "eq_freq_shift"):
                w_row = stem_mask.view(-1, 1)
                l_anchor = l_anchor + float(lam_anchor) * ((diff * diff) * w_row).sum()
                continue
            if name in ("lpf_gate", "lpf_freq_shift", "pan_db", "delay_ms", "pol_theta"):
                l_anchor = l_anchor + float(lam_anchor) * ((diff * diff) * stem_mask).sum()
                continue
            if name in ("room_send", "fdn_raw") or name.startswith("fdn_aux."):
                w_sp = (
                    float(lam_anchor)
                    if ("space" in grafted_role_set or not grafted_role_set)
                    else 0.25 * float(lam_anchor)
                )
                l_anchor = l_anchor + w_sp * (diff * diff).sum()
                continue
            if (
                name.startswith("master_rack.raw_u")
                and master_free_mask is not None
                and master_free_mask.shape == diff.shape
            ):
                # Ceiling/drive/glue free to re-lock; light anchor on grafted master tone only
                w_mt = (
                    0.25 * float(lam_anchor)
                    if "master" in grafted_role_set
                    else 0.05 * float(lam_anchor)
                )
                tone_m = (~master_free_mask).to(diff.dtype)
                l_anchor = l_anchor + w_mt * ((diff * diff) * tone_m).sum()
                continue
            if name.startswith(("master_glue.", "master_mb.")):
                # Master glue/multiband free to re-lock
                continue
            # All bus/leaf DSP FX modules (bus_fx.*, drum_subc_raw, deharsh_node.*, bleed_expander.*)
            l_anchor = l_anchor + float(lam_anchor) * (diff * diff).sum()

        if judge is not None:
            jk = dict(judge_kwargs or {})
            jk.setdefault("loud_mask", lm)
            jk.setdefault("premaster", aux["premaster"])
            jk.setdefault("gtr_bus", aux["y_gtr"])
            jk.setdefault("other_bus", aux["y_other"])
            jk.setdefault("drums_bus", aux["y_drums"])
            jk.setdefault("bass_bus", aux["y_bass"])
            jk.setdefault("vocals_bus", aux["y_vocals"])
            jk.setdefault("harm_bus", aux["y_harm"])
            j_loss, _ = judge(y_mix, step=step, **jk)
            loss = (
                j_loss.mean()
                + (0.0 if getattr(judge, "_has_ref_bundle", False) else l_lufs)
                + l_ceil
                + l_anchor
            )
        else:
            l_cr = torch.zeros((), dtype=y_mix.dtype, device=dev)
            if parsed_critiques:
                l_cr, _ = mc.compute_diff_critique_loss(
                    parsed_critiques,
                    {
                        "y_drums": aux.get("y_drums"),
                        "y_bass": aux.get("y_bass"),
                        "y_gtr": aux.get("y_gtr"),
                        "y_vocals": aux.get("y_vocals"),
                        "y_other": aux.get("y_other"),
                    },
                    y_mix,
                    sr=int(g.sr),
                    loud_mask=lm,
                    premaster_tensor=aux.get("premaster"),
                    room_wet_tensor=aux.get("room_wet"),
                    base_weight=(
                        float(judge_weights.w_critique) if judge_weights is not None else 12.0
                    ),
                )
            loss = l_lufs + l_ceil + l_anchor + l_cr

        lv = float(loss.detach().item())
        if step == 0:
            loss_initial = lv
        loss_final = lv
        if math.isfinite(lv) and lv < best_loss:
            best_loss = lv
            best_state = {k: v.detach().clone() for k, v in g.state_dict().items()}

        loss.backward()
        torch.nn.utils.clip_grad_norm_(g.parameters(), max_norm=2.5)
        opt.step()
        sched.step()

        with torch.no_grad():
            g.fader_db.data.copy_(torch.clamp(g.fader_db.data, fader_min, fader_max))
            g.pan_db.data.clamp_(-1.8, 1.8).mul_(g.pan_mask)
            g.room_send.data.clamp_(0.0, 0.30).mul_(g.room_mask)

    if best_state is not None:
        g.load_state_dict(best_state)
        with torch.no_grad():
            g.fader_db.data.copy_(torch.clamp(g.fader_db.data, fader_min, fader_max))

    with torch.no_grad():
        max_fd = float((g.fader_db.detach() - fader_graft).abs().max().item())
        tone_drifts: list[float] = []
        for name in ("eq_block", "eq_freq_shift"):
            if name in theta_graft:
                p = getattr(g, name)
                tone_drifts.append(float((p.detach() - theta_graft[name]).abs().mean().item()))
        for name, p in g.named_parameters():
            if name.startswith("bus_fx.") and name in theta_graft:
                tone_drifts.append(float((p.detach() - theta_graft[name]).abs().mean().item()))
        mean_tone_drift = float(np.mean(tone_drifts)) if tone_drifts else 0.0
        edge_delta = (
            float(torch.linalg.norm(g.edge_raw.detach() - theta_graft["edge_raw"]).item())
            if "edge_raw" in theta_graft
            else 0.0
        )
        m_deltas = [
            float(torch.linalg.norm(p.detach() - theta_graft[nm]).item())
            for nm, p in g.named_parameters()
            if nm.startswith(("master_rack.", "master_glue.", "master_mb.")) and nm in theta_graft
        ]
        master_delta = float(sum(m_deltas))

    return HarmonizeStats(
        steps=n_steps,
        lam_anchor=float(lam_anchor),
        max_fader_delta_db_cap=float(max_fader_delta_db),
        measured_max_fader_delta_db=round(max_fd, 4),
        mean_grafted_tone_drift=round(mean_tone_drift, 5),
        unmask_edge_delta_l2=round(edge_delta, 5),
        master_param_delta_l2=round(master_delta, 5),
        loss_initial=round(loss_initial, 4),
        loss_final=round(best_loss if math.isfinite(best_loss) else loss_final, 4),
        wall_s=round(time.perf_counter() - t0, 3),
    )


def _snapshot_to_21d_features(snapshot: Mapping[str, Any]) -> np.ndarray:
    """Convert a saved direction `graph_state.pt` snapshot into its 21-d `user_pref_bt` vector."""
    mix_m = dict(snapshot.get("mix_metrics") or {})
    bm = dict(snapshot.get("bus_metrics") or {})
    if "mix_lufs" in bm and "lufs" not in mix_m:
        mix_m["lufs"] = float(bm["mix_lufs"])
    s8 = bm.get("stem_features_8d")
    stem_metrics: dict[str, float] | None = None
    if isinstance(s8, Sequence) and len(s8) == len(spf.STEM_FEATURE_NAMES):
        stem_metrics = {nm: float(v) for nm, v in zip(spf.STEM_FEATURE_NAMES, s8, strict=False)}
    return upb.extract_perceptual_features(
        mix_m,
        ref_lufs=float(mix_m.get("ref_lufs", -11.5)),
        ref_ms_floor_db=float(mix_m.get("ref_ms_floor_db", -5.5)),
        dur_min=float(mix_m.get("dur_min", 4.0)),
        stem_metrics=stem_metrics,
        include_stems=True,
    )


def log_graft_preferences(
    donor_choices: Mapping[str, str],
    candidate_snapshots: Mapping[str, Mapping[str, Any]],
    log_path: str | Path,
    *,
    lam: float = 0.15,
) -> dict[str, Any]:
    """Record chosen stem winners as pairwise preferences into `user_pref_bt.py` and persist JSON."""
    out_p = Path(log_path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    feat_names = list(spf.COMBINED_FEATURE_NAMES)
    name_to_idx = {nm: i for i, nm in enumerate(feat_names)}

    cand_names = sorted(candidate_snapshots.keys())
    if len(cand_names) < 2:
        raise ValueError(
            f"log_graft_preferences requires >= 2 candidate snapshots, got {len(cand_names)}"
        )
    feat_by_cand = {nm: _snapshot_to_21d_features(candidate_snapshots[nm]) for nm in cand_names}

    prior_comps: list[dict[str, Any]] = []
    if out_p.is_file():
        prev = json.loads(out_p.read_text(encoding="utf-8"))
        if isinstance(prev, dict) and isinstance(prev.get("comparisons"), list):
            prior_comps = list(prev["comparisons"])

    ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
    new_comps: list[dict[str, Any]] = []
    for role, winner in donor_choices.items():
        r_key = str(role).strip().lower()
        if winner not in feat_by_cand:
            continue
        mask = np.zeros(len(feat_names), dtype=np.float64)
        for fn in _ROLE_BT_FEATURE_SUBSETS.get(r_key, tuple(feat_names)):
            if fn in name_to_idx:
                mask[name_to_idx[fn]] = 1.0
        if float(mask.sum()) <= 0.0:
            mask[:] = 1.0
        phi_w = feat_by_cand[winner]
        for loser in cand_names:
            if loser == winner:
                continue
            delta = mask * (phi_w - feat_by_cand[loser])
            if float(np.linalg.norm(delta)) < 1e-8:
                continue
            new_comps.append(
                {
                    "role": r_key,
                    "winner": str(winner),
                    "loser": str(loser),
                    "y": 1.0,
                    "delta_21d": [round(float(v), 6) for v in delta.tolist()],
                    "delta_l2": round(float(np.linalg.norm(delta)), 6),
                    "timestamp": ts,
                }
            )

    all_comps = prior_comps + new_comps
    deltas = [
        np.asarray(c["delta_21d"], dtype=np.float64)
        for c in all_comps
        if isinstance(c.get("delta_21d"), list) and len(c["delta_21d"]) == len(feat_names)
    ]
    ys = [
        float(c.get("y", 1.0))
        for c in all_comps
        if isinstance(c.get("delta_21d"), list) and len(c["delta_21d"]) == len(feat_names)
    ]

    # Fit direct 21-d Ridge Bradley-Terry MAP via user_pref_bt.fit_bt_preference
    w_prior_21 = np.zeros(len(feat_names), dtype=np.float64)
    w_map_21, _cov_21 = upb.fit_bt_preference(deltas, ys, lam=float(lam), w_prior=w_prior_21)

    # Also build WhitenedPCABasis + ActiveBTPreferenceSession over the candidate pool
    X_pool = np.stack([feat_by_cand[nm] for nm in cand_names], axis=0)
    n_comp = max(1, min(4, len(cand_names) - 1))
    basis = upb.WhitenedPCABasis.fit(X_pool, n_components=n_comp, feature_names=feat_names)
    Z_pool = basis.transform(X_pool)
    cand_to_i = {nm: i for i, nm in enumerate(cand_names)}
    bt_sess = upb.ActiveBTPreferenceSession(basis, lam=float(lam), use_v2_prior=True)
    for comp in all_comps:
        wi = cand_to_i.get(str(comp.get("winner", "")))
        li = cand_to_i.get(str(comp.get("loser", "")))
        if wi is not None and li is not None and wi != li:
            bt_sess.record_comparison(wi, li, Z_pool[wi], Z_pool[li], winner="a")
    bt_export = bt_sess.export_diff_judge_residual(scale=1.0)

    by_name = {nm: round(float(v), 6) for nm, v in zip(feat_names, w_map_21, strict=False)}
    payload = {
        "version": "alchemist2_graft_prefs_v1",
        "updated_at": ts,
        "feature_names": feat_names,
        "w_phys_resid": [round(float(v), 6) for v in w_map_21.tolist()],
        "w_phys_by_name": by_name,
        "w_global_13d": [
            round(float(v), 6) for v in w_map_21[: len(spf.PERCEPTUAL_FEATURE_NAMES)].tolist()
        ],
        "w_stem_8d": [by_name[nm] for nm in spf.STEM_FEATURE_NAMES],
        "w_stem_by_name": {nm: by_name[nm] for nm in spf.STEM_FEATURE_NAMES},
        "phys_l2_norm": round(float(np.linalg.norm(w_map_21)), 6),
        "n_comparisons": len(all_comps),
        "n_new_comparisons": len(new_comps),
        "donor_choices": {str(k): str(v) for k, v in donor_choices.items()},
        "candidate_directions": cand_names,
        "bt_session_export": bt_export,
        "comparisons": all_comps,
    }
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _discover_pool_snapshots(
    explore_dir: Path | None,
    loaded_by_label: Mapping[str, Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    pool: dict[str, Mapping[str, Any]] = dict(loaded_by_label)
    if explore_dir is not None:
        ed = Path(explore_dir).expanduser().resolve()
        if ed.is_dir():
            for child in sorted(ed.iterdir()):
                sp = child / "graph_state.pt"
                if child.is_dir() and sp.is_file():
                    snap = me.load_graph_state(sp)
                    lbl = str(snap.get("direction") or child.name)
                    pool.setdefault(lbl, snap)
    return pool


def run_graft(cfg: GraftConfig) -> GraftResult:
    """Load donor `graph_state.pt` snapshots, transplant exact role DSP params, harmonize & log prefs."""
    np.random.seed(int(cfg.seed))
    torch.manual_seed(int(cfg.seed))
    out_dir = Path(cfg.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = (
        torch.device("cpu")
        if (cfg.dry_run or cfg.device == "cpu")
        else torch.device(
            "mps"
            if (cfg.device in ("auto", "mps") and torch.backends.mps.is_available())
            else "cpu"
        )
    )

    if not cfg.role_donors and cfg.base_donor is None:
        raise ValueError(
            "run_graft requires at least one role donor (--drums/--bass/--guitars/--vocals/--space/--master) or --base"
        )

    # Resolve and load base + role donor snapshots
    loaded_by_path: dict[Path, dict[str, Any]] = {}
    loaded_by_label: dict[str, dict[str, Any]] = {}

    def _get_snap(spec: str | Path) -> tuple[str, dict[str, Any]]:
        p = resolve_donor_snapshot_path(spec, cfg.explore_dir)
        if p not in loaded_by_path:
            snap = me.load_graph_state(p)
            loaded_by_path[p] = snap
            lbl = str(snap.get("direction") or p.parent.name)
            loaded_by_label[lbl] = snap
        snap = loaded_by_path[p]
        return str(snap.get("direction") or p.parent.name), snap

    if cfg.base_donor is not None:
        base_label, base_snap = _get_snap(cfg.base_donor)
    elif (
        cfg.explore_dir is not None
        and (Path(cfg.explore_dir) / "ref_balanced" / "graph_state.pt").is_file()
    ):
        base_label, base_snap = _get_snap("ref_balanced")
    else:
        first_spec = next(iter(cfg.role_donors.values()))
        base_label, base_snap = _get_snap(first_spec)

    donor_snaps: dict[str, dict[str, Any]] = {}
    donor_map: dict[str, str] = {"base": base_label}
    for role, spec in cfg.role_donors.items():
        lbl, snap = _get_snap(spec)
        donor_snaps[str(role).strip().lower()] = snap
        donor_map[str(role).strip().lower()] = lbl

    g, transplant_summary = transplant_role_parameters(base_snap, donor_snaps, device=dev)

    song_name = cfg.song_name or str(base_snap.get("song_name") or "grafted_song")
    cmeta = dict(base_snap.get("compile_meta") or {})
    protected_fx: list[dict[str, Any]] = []
    src_rpp: Path | None = None
    harm_stats: HarmonizeStats | None = None
    bus_metrics: dict[str, Any] = {}
    mix_metrics: dict[str, float] = {}

    if cfg.input_path is not None and int(cfg.harmonize_steps) > 0:
        a2_cfg = a2.Alchemist2Config(
            input_path=cfg.input_path,
            out_dir=out_dir,
            ref_paths=tuple(cfg.ref_paths),
            mode=cfg.mode,
            device=cfg.device,
            target_lufs=cfg.target_lufs,
            dry_run=cfg.dry_run,
            seed=cfg.seed,
            song_name=song_name,
        )
        s1 = a2._stage1_ingest_and_director(a2_cfg)
        protected_fx = list(s1.protected_fx)
        src_rpp = s1.session.src_rpp
        opt_sr = int(g.sr)
        stems_opt = a2._resample_opt_tensor(
            torch.from_numpy(np.ascontiguousarray(s1.stems_4d_stereo)), int(s1.session.sr), opt_sr
        )
        res_opt = (
            a2._resample_opt_tensor(
                torch.from_numpy(np.ascontiguousarray(s1.res_other_stereo)),
                int(s1.session.sr),
                opt_sr,
            )
            if s1.res_other_stereo is not None
            else None
        )
        strata = list(s1.strata or ["peak"] * int(stems_opt.shape[1]))
        loud_mask = torch.tensor(
            [0.0 if st == "quiet" else 1.0 for st in strata], dtype=torch.float32, device=dev
        )

        judge = None
        if cfg.ref_paths and s1.ref_meta.diff_ref_bundle is not None:
            fl_cfg = dj.FloorConfig.from_ref_profile(
                s1.ref_meta.ref_profile or s1.ref_meta.adaptive_tolerances, dgtr_max_db=3.5
            )
            judge = dj.DiffJudge(
                ref_bundle=s1.ref_meta.diff_ref_bundle,
                sr=opt_sr,
                device=dev,
                use_audiobox=not cfg.dry_run,
                use_bt7=not cfg.dry_run,
                use_dac=False,
                floor_cfg=fl_cfg,
                song_has_vocals=s1.song_has_vocals,
                is_raw_multitrack=bool(s1.is_raw_multitrack),
            )
        try:
            harm_stats = harmonize_grafted_graph(
                g,
                stems_opt[:, : min(4, stems_opt.shape[1])],
                grafted_stem_indices=transplant_summary["grafted_stem_indices"],
                grafted_roles=list(donor_snaps.keys()),
                judge=judge,
                steps=int(cfg.harmonize_steps),
                lam_anchor=float(cfg.lam_anchor),
                max_fader_delta_db=float(cfg.max_fader_delta_db),
                lr=float(cfg.harmonize_lr),
                pre_gain=float(s1.pre_gain_linear),
                loud_mask=loud_mask[: min(4, stems_opt.shape[1])],
                residual_mix=(
                    res_opt[: min(4, stems_opt.shape[1])] if res_opt is not None else None
                ),
                target_full_lufs=float(
                    cfg.target_lufs if cfg.target_lufs is not None else s1.ref_meta.ref_lufs_target
                ),
            )
            bm = me.measure_graph_bus_metrics(
                g,
                stems_opt[:, : min(4, stems_opt.shape[1])],
                pre_gain=float(s1.pre_gain_linear),
                loud_mask=loud_mask[: min(4, stems_opt.shape[1])],
                residual_mix=(
                    res_opt[: min(4, stems_opt.shape[1])] if res_opt is not None else None
                ),
            )
            mix_metrics = a2._measure_metrics_cpu(bm["mix_stereo_win0"], opt_sr, s1.ref_meta)
            mix_metrics["lufs"] = float(bm["mix_lufs"])
            bus_metrics = {k: v for k, v in bm.items() if k != "mix_stereo_win0"}
        finally:
            if judge is not None:
                judge.release_memory()
            dj.release_mps()

    pruned = g.lock_and_prune()
    ops, op_summary = g.compile_to_recipe_ops(
        pruned,
        base_ops=cmeta.get("base_ops"),
        base_vols={int(k): float(v) for k, v in (cmeta.get("base_vols") or {}).items()} or None,
        aux_track=cmeta.get("aux_track"),
        include_master=True,
        max_ops=(int(cmeta["max_ops"]) if cmeta.get("max_ops") is not None else None),
    )
    recipe_path = out_dir / "recipe.json"
    recipe_path.write_text(
        json.dumps(
            {
                "iteration": "alchemist_2_graft",
                "song": song_name,
                "donor_map": donor_map,
                "ops": ops,
                "parmenv_ops": [],
                "vol_envelopes": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    audit = a2.assert_artist_fx_safe(ops, protected_fx, src_rpp=src_rpp, recipe_path=recipe_path)

    state_path = me.save_graph_state(
        g,
        out_dir / "graph_state.pt",
        direction="grafted",
        song_name=song_name,
        bus_metrics=bus_metrics,
        mix_metrics=mix_metrics,
        compile_meta=cmeta,
    )

    prefs_out_path: str | None = None
    prefs_summary: dict[str, Any] | None = None
    if cfg.log_prefs_path is not None:
        pool = _discover_pool_snapshots(cfg.explore_dir, loaded_by_label)
        if len(pool) >= 2:
            role_choices = {k: v for k, v in donor_map.items() if k != "base"}
            prefs_summary = log_graft_preferences(role_choices, pool, cfg.log_prefs_path)
            prefs_out_path = str(Path(cfg.log_prefs_path).expanduser().resolve())
        else:
            _LOG.warning(
                "Skipping --log-prefs: need >=2 candidate snapshots in pool, found %d", len(pool)
            )

    report_path = out_dir / "graft_report.json"
    res = GraftResult(
        song_name=song_name,
        out_dir=str(out_dir),
        graph_state_path=str(state_path),
        recipe_path=str(recipe_path),
        report_path=str(report_path),
        prefs_path=prefs_out_path,
        donor_map=donor_map,
        transplant_summary=transplant_summary,
        harmonize_stats=harm_stats,
        artist_fx_safe=bool(audit["passed"]),
    )
    report_path.write_text(
        json.dumps(
            {
                **asdict(res),
                "op_summary": op_summary,
                "bus_metrics": bus_metrics,
                "mix_metrics": mix_metrics,
                "prefs_summary": (
                    {
                        k: prefs_summary[k]
                        for k in (
                            "n_comparisons",
                            "n_new_comparisons",
                            "phys_l2_norm",
                            "w_stem_by_name",
                        )
                    }
                    if prefs_summary is not None
                    else None
                ),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    return res


def add_graft_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Register the `alchemist_2 graft` CLI subcommand."""
    gp = subparsers.add_parser(
        "graft", help="Transplant stem/bus DSP params from explored directions + Harmonize Polish."
    )
    gp.add_argument("--out-dir", required=True, type=Path)
    gp.add_argument(
        "--explore-dir",
        type=Path,
        default=None,
        help="Directory containing per-direction graph_state.pt subdirs.",
    )
    gp.add_argument(
        "--base", type=str, default=None, help="Fallback donor direction or graph_state.pt path."
    )
    for role in GRAFT_ROLES:
        gp.add_argument(
            f"--{role}",
            dest=f"donor_{role}",
            type=str,
            default=None,
            help=f"Donor direction or graph_state.pt for {role}.",
        )
    ig = gp.add_mutually_exclusive_group(required=False)
    for flag, htxt in (
        ("--input", "Input frozen .rpp or stem WAV dir for Harmonize Polish."),
        ("--rpp", "Input frozen .rpp session."),
        ("--wav-dir", "Input multi-stem WAV dir."),
    ):
        ig.add_argument(flag, type=Path, default=None, help=htxt)
    gp.add_argument(
        "--ref",
        action="append",
        default=[],
        type=Path,
        help="Optional reference track(s) for Harmonize Polish.",
    )
    gp.add_argument(
        "--harmonize-steps",
        type=int,
        default=20,
        help="Harmonize Polish optimization steps (default: 20).",
    )
    gp.add_argument(
        "--lam-anchor",
        type=float,
        default=4.0,
        help="Quadratic anchor strength on grafted tone/dynamics.",
    )
    gp.add_argument(
        "--max-fader-delta",
        type=float,
        default=1.5,
        help="Max +-dB fader re-balance during Harmonize Polish.",
    )
    gp.add_argument(
        "--log-prefs",
        type=Path,
        default=None,
        help="Log chosen stem winners as pairwise prefs into user_pref_bt JSON.",
    )
    gp.add_argument("--mode", choices=("fast", "standard", "release"), default="fast")
    gp.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    gp.add_argument("--target-lufs", type=float, default=None)
    gp.add_argument("--seed", type=int, default=42)
    gp.add_argument("--song-name", type=str, default=None)
    gp.add_argument("--dry-run", action="store_true")
    return gp


def run_graft_cli(ns: argparse.Namespace) -> int:
    """Execute `alchemist_2 graft` from parsed CLI arguments."""
    role_donors = {
        role: getattr(ns, f"donor_{role}")
        for role in GRAFT_ROLES
        if getattr(ns, f"donor_{role}", None) is not None
    }
    cfg = GraftConfig(
        out_dir=ns.out_dir,
        explore_dir=ns.explore_dir,
        input_path=(ns.input or ns.rpp or ns.wav_dir),
        ref_paths=tuple(ns.ref or ()),
        base_donor=ns.base,
        role_donors=role_donors,
        harmonize_steps=int(ns.harmonize_steps),
        lam_anchor=float(ns.lam_anchor),
        max_fader_delta_db=float(ns.max_fader_delta),
        log_prefs_path=ns.log_prefs,
        mode=ns.mode,
        device=ns.device,
        target_lufs=ns.target_lufs,
        dry_run=bool(ns.dry_run),
        seed=int(ns.seed),
        song_name=ns.song_name,
    )
    res = run_graft(cfg)
    hs = res.harmonize_stats
    h_str = (
        f"harmonize={hs.steps}st (max_dFader={hs.measured_max_fader_delta_db:.2f} dB)"
        if hs is not None
        else "harmonize=skipped"
    )
    print(
        f"Alchemist 2.0 graft [{res.song_name}]: donors={res.donor_map} | {h_str} | artist_fx_safe={res.artist_fx_safe}"
    )
    print(
        f"  recipe: {res.recipe_path} | state: {res.graph_state_path}"
        + (f" | prefs: {res.prefs_path}" if res.prefs_path else "")
    )
    return 0
