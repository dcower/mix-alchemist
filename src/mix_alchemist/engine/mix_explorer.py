"""Multi-Direction Mix Exploration (`alchemist_2 explore`) & Graph Snapshot Serialization.

Shares Stage-1 ingest + Stage-2 HyperNet ONCE, then optimizes 4 contrasting, audibly
separated (`>=1.5-3.0 dB`) musical-balance directions:
  - ``bass_forward``: Bass-Forward / Growly Mids (400-1500 Hz grind, guitars tucked)
  - ``guitar_wall``:  Guitar-Wall / Subdued-Mid Bass (wide guitars, 300-1200 Hz bass carved)
  - ``drum_punch``:   Drum-Punch / Open Pocket (punchy transients, FDN room depth, wider pocket)
  - ``ref_balanced``: Reference-Balanced neutral multi-ref baseline

Saves per-direction ``graph_state.pt``, ``recipe.json``, and a cross-direction
``separation_report.json`` measuring exact per-bus dB and bass-mid band deltas.
"""

from __future__ import annotations

import argparse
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
import torch.nn as nn
import torch.nn.functional as F

from mix_alchemist.engine import alchemist_2 as a2
from mix_alchemist.engine import diff_judge as dj
from mix_alchemist.engine import diff_mix_graph as dmg
from mix_alchemist.engine import mix_critique as mc
from mix_alchemist.engine import stem_pref_features as spf
from mix_alchemist.engine.contracts import RefMetaContract, Stage1Context

_LOG = logging.getLogger(__name__)

GRAPH_STATE_VERSION = "alchemist2_graph_state_v1"

ROLE_FAMILY_MAP: dict[str, str] = {
    "kick": "drums",
    "snare": "drums",
    "drums": "drums",
    "cymbals": "drums",
    "overheads": "drums",
    "room": "drums",
    "tom": "drums",
    "toms": "drums",
    "perc": "drums",
    "bass": "bass",
    "sub": "bass",
    "808": "bass",
    "guitar": "guitars",
    "rhythm_gtr": "guitars",
    "lead_guitar": "guitars",
    "lead": "guitars",
    "vocal": "vocals",
    "vocals": "vocals",
    "lead_vocal": "vocals",
    "bg_vocals": "vocals",
    "synth": "other",
    "pad": "other",
    "keys": "other",
    "sfx": "other",
    "other": "other",
}


def stem_role_family(role: str) -> str:
    """Map a normalized StemSpec role string to a canonical mix family."""
    return ROLE_FAMILY_MAP.get(str(role).strip().lower(), "other")


@dataclass(frozen=True)
class DirectionProfile:
    """Typed specification for one audibly distinct musical-balance mix direction."""

    name: str
    label: str
    description: str
    critiques: tuple[str, ...] = ()
    critique_weight: float = 12.0
    fader_prior_db: Mapping[str, float] = field(default_factory=dict)
    eq_prior_db: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    bass_mid_band_hz: tuple[float, float] = (400.0, 1500.0)
    bass_mid_delta_db: float = 0.0
    guitars_width_delta_db: float = 0.0
    drums_punch_delta_db: float = 0.0
    room_send_boost: float = 0.0
    fdn_decay_bias: float = 0.0
    dgtr_max_override_db: float | None = None
    plr_min_offset_db: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "description": self.description,
            "critiques": list(self.critiques),
            "critique_weight": float(self.critique_weight),
            "fader_prior_db": {k: float(v) for k, v in self.fader_prior_db.items()},
            "eq_prior_db": {
                k: {bk: float(bv) for bk, bv in v.items()} for k, v in self.eq_prior_db.items()
            },
            "bass_mid_band_hz": [float(self.bass_mid_band_hz[0]), float(self.bass_mid_band_hz[1])],
            "bass_mid_delta_db": float(self.bass_mid_delta_db),
            "guitars_width_delta_db": float(self.guitars_width_delta_db),
            "drums_punch_delta_db": float(self.drums_punch_delta_db),
            "room_send_boost": float(self.room_send_boost),
            "fdn_decay_bias": float(self.fdn_decay_bias),
            "dgtr_max_override_db": self.dgtr_max_override_db,
            "plr_min_offset_db": float(self.plr_min_offset_db),
        }


DEFAULT_DIRECTION_PROFILES: dict[str, DirectionProfile] = {
    "bass_forward": DirectionProfile(
        name="bass_forward",
        label="Bass-Forward / Growly Mids",
        description="Bass +2.5 dB with articulated 400-1500 Hz midrange grind; guitars tucked -1.0 dB.",
        critiques=("bass:level:+1.5:2.2", "bass:mids:+1.5:2.4", "guitars:level:-0.8:1.8"),
        critique_weight=12.0,
        fader_prior_db={"bass": 2.5, "guitars": -1.0},
        eq_prior_db={"bass": {"g_mid": 3.2, "g_pr": 1.2}},
        bass_mid_band_hz=(400.0, 1500.0),
        bass_mid_delta_db=2.2,
        dgtr_max_override_db=2.4,
    ),
    "guitar_wall": DirectionProfile(
        name="guitar_wall",
        label="Guitar-Wall / Balanced-Mid Bass",
        description="Guitars +2.5 dB and wider; moderate 300-1200 Hz bass-mid carve (-0.9) so bass stays present in heavy riffs.",
        critiques=("guitars:level:+1.5:2.2", "guitars:width:+1.2:1.8", "bass:mids:-0.9:2.0"),
        critique_weight=12.0,
        fader_prior_db={"guitars": 2.5, "bass": -0.1},
        eq_prior_db={"bass": {"g_mid": -1.8, "g_lm": -0.5}, "guitars": {"g_pr": 1.1, "g_air": 0.7}},
        bass_mid_band_hz=(300.0, 1200.0),
        bass_mid_delta_db=-1.2,
        guitars_width_delta_db=1.8,
        dgtr_max_override_db=3.6,
    ),
    "drum_punch": DirectionProfile(
        name="drum_punch",
        label="Drum-Punch / Tight Studio Pocket",
        description="Drums +2.0 dB with punchy transients, lively-but-tight studio room depth (0.55-0.90s), and wider dynamic pocket.",
        critiques=("drums:level:+1.4:2.2", "drums:punch:+1.5:2.2", "guitars:level:-0.6:1.4"),
        critique_weight=12.0,
        fader_prior_db={"drums": 2.0, "guitars": -0.8, "bass": -0.5},
        eq_prior_db={"drums": {"g_pr": 1.2, "g_air": 0.6}},
        drums_punch_delta_db=1.4,
        room_send_boost=0.08,
        fdn_decay_bias=-0.25,
        dgtr_max_override_db=2.2,
        plr_min_offset_db=0.8,
    ),
    "ref_balanced": DirectionProfile(
        name="ref_balanced",
        label="Reference-Balanced Baseline",
        description="Neutral multi-reference baseline for direct A/B grounding.",
        critiques=(),
        critique_weight=6.0,
        fader_prior_db={},
        eq_prior_db={},
    ),
}

DEFAULT_DIRECTION_ORDER: tuple[str, ...] = (
    "bass_forward",
    "guitar_wall",
    "drum_punch",
    "ref_balanced",
)


@dataclass
class ExploreConfig:
    """Configuration for multi-direction mix exploration."""

    input_path: Path
    out_dir: Path
    ref_paths: tuple[Path, ...] = ()
    direction_refs: Mapping[str, tuple[Path, ...]] = field(default_factory=dict)
    directions: tuple[str, ...] = DEFAULT_DIRECTION_ORDER
    mode: str = "fast"
    device: str = "auto"
    director_plan_path: Path | None = None
    no_director: bool = False
    user_pref_path: Path | None = None
    hypernet_ckpt: Path | None = None
    use_hypernet: bool = True
    use_auto_curves: bool = False
    use_neural_control_field: bool = False
    use_fdn: bool = True
    use_deharsh: bool = True
    use_unmask: bool = True
    graph_mode: str = "auto"
    extended_bus_fx: bool = False
    target_lufs: float | None = None
    dry_run: bool = False
    raw_strip: bool = False
    seed: int = 42
    steps: int | None = None
    lr: float = 0.065
    lasso_lam: float = 0.14
    song_name: str | None = None

    def __post_init__(self) -> None:
        if self.steps is None:
            self.steps = 10 if self.dry_run else (20 if self.mode == "fast" else 32)


@dataclass
class DirectionRunSummary:
    """Typed output summary for one explored mix direction."""

    direction: str
    label: str
    out_dir: str
    graph_state_path: str
    recipe_path: str
    summary_path: str
    diff_judge_loss: float
    wall_s: float
    artist_fx_safe: bool
    ref_paths: list[str]
    critiques: list[str]
    bus_metrics: dict[str, Any]
    mix_metrics: dict[str, float]


@dataclass
class ExploreResult:
    """Typed output contract for `run_explore`."""

    song_name: str
    out_dir: str
    separation_report_path: str
    explore_summary_path: str
    directions: dict[str, DirectionRunSummary]
    separation_report: dict[str, Any]
    shared_stage_timings_s: dict[str, float]


def _band_rel_db_torch(x: torch.Tensor, sr: int, f_lo: float, f_hi: float) -> torch.Tensor:
    """Differentiable relative band energy (dB vs 20-16000 Hz broadband) on `[S, C, N]` or `[B, S, C, N]`."""
    x4 = x.unsqueeze(0) if x.ndim == 3 else x
    b, s, c, n = x4.shape
    n_fft = min(4096, max(256, 1 << (n - 1).bit_length()))
    if n >= 4096:
        n_fft = 4096
    xf = x4.reshape(b * s * c, n)
    if n > n_fft:
        win = torch.hann_window(n_fft, periodic=True, dtype=xf.dtype, device=xf.device)
        Z = torch.stft(
            xf,
            n_fft=n_fft,
            hop_length=n_fft // 2,
            win_length=n_fft,
            window=win,
            center=False,
            return_complex=True,
        )
        P = (Z.real * Z.real + Z.imag * Z.imag).mean(dim=-1).reshape(b, s, c, -1).mean(dim=2)
    else:
        X = torch.fft.rfft(xf, n=n_fft, dim=-1)
        P = (X.real * X.real + X.imag * X.imag).reshape(b, s, c, -1).mean(dim=2)
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(sr), device=xf.device, dtype=xf.dtype)
    m_band = ((freqs >= float(f_lo)) & (freqs < float(f_hi))).to(xf.dtype)
    m_broad = ((freqs >= 20.0) & (freqs <= min(16000.0, 0.49 * float(sr)))).to(xf.dtype)
    p_band = (P * m_band).sum(dim=-1)
    p_broad = (P * m_broad).sum(dim=-1)
    return 10.0 * (torch.log10(p_band.clamp(min=1e-18)) - torch.log10(p_broad.clamp(min=1e-18)))


def _rms_db_torch(x: torch.Tensor) -> torch.Tensor:
    x4 = x.unsqueeze(0) if x.ndim == 3 else x
    return 10.0 * torch.log10((x4 * x4).mean(dim=(-2, -1)).clamp(min=1e-12))


def _width_db_torch(x: torch.Tensor) -> torch.Tensor:
    x4 = x.unsqueeze(0) if x.ndim == 3 else x
    mid = 0.5 * (x4[:, :, 0, :] + x4[:, :, 1, :])
    side = 0.5 * (x4[:, :, 0, :] - x4[:, :, 1, :])
    return 10.0 * torch.log10(
        ((side * side).mean(dim=-1) + 1e-8) / ((mid * mid).mean(dim=-1) + 1e-8)
    )


def _punch_db_torch(x: torch.Tensor, sr: int) -> torch.Tensor:
    x4 = x.unsqueeze(0) if x.ndim == 3 else x
    return mc._measure_critique_feature_torch(x4, "punch", sr=sr)


def _family_root_indices(g: dmg.DiffMixGraph) -> dict[str, list[int]]:
    """Return top-level (non-nested) stem indices grouped by canonical role family."""
    children: dict[int, list[int]] = {i: [] for i in range(g.K)}
    roots: list[int] = []
    for i, sp in enumerate(g.specs):
        if (
            sp.parent_idx is not None
            and sp.parent_idx in g.idx_by_tid
            and g.idx_by_tid[sp.parent_idx] != i
        ):
            children[g.idx_by_tid[sp.parent_idx]].append(i)
        else:
            roots.append(i)
    by_fam: dict[str, list[int]] = {
        "drums": [],
        "bass": [],
        "guitars": [],
        "vocals": [],
        "other": [],
    }
    for i in roots:
        by_fam[stem_role_family(g.specs[i].role)].append(i)
    # Fallback: if a family only appears as children under a generic root, include its members
    for i, sp in enumerate(g.specs):
        fam = stem_role_family(sp.role)
        if not by_fam[fam]:
            by_fam[fam].append(i)
    return by_fam


def _set_bounded_param_nudge(mod: nn.Module, key: str, delta_frac: float) -> None:
    """Nudge a bounded DSP module named parameter inside its safe interior logit space."""
    with torch.no_grad():
        if hasattr(mod, "keys") and hasattr(mod, "raw_u") and key in mod.keys:
            idx = mod.keys.index(key)
            cur_u = float(torch.sigmoid(mod.raw_u.data[idx]).item())
            nxt_u = max(0.05, min(0.95, cur_u + float(delta_frac)))
            mod.raw_u.data[idx] = math.log(nxt_u / (1.0 - nxt_u))
        elif hasattr(mod, "_RAILS") and hasattr(mod, "raw"):
            rail_names = [r[0] for r in mod._RAILS]
            if key in rail_names:
                idx = rail_names.index(key)
                cur_u = float(torch.sigmoid(mod.raw.data[idx]).item())
                nxt_u = max(0.05, min(0.95, cur_u + float(delta_frac)))
                mod.raw.data[idx] = math.log(nxt_u / (1.0 - nxt_u))


@torch.no_grad()
def apply_direction_prior_to_graph(
    g: dmg.DiffMixGraph, profile: DirectionProfile
) -> dict[str, Any]:
    """Initialize a DiffMixGraph with audibly distinct musical-balance priors for `profile`."""
    fam_roots = _family_root_indices(g)
    applied_faders: dict[str, float] = {}
    applied_eq: dict[str, dict[str, float]] = {}

    for fam, delta_db in profile.fader_prior_db.items():
        idxs = fam_roots.get(fam, [])
        for i in idxs:
            lo_v = float(g.fader_lo[i].item())
            hi_v = float(g.fader_lim[i].item())
            cur = float(g.fader_db.data[i].item())
            g.fader_db.data[i] = max(lo_v, min(hi_v, cur + float(delta_db)))
        if idxs:
            applied_faders[fam] = float(delta_db)

    band_col = {
        "g_lm": 1,
        "g_mid": (2 if g.n_eq_bands == 5 else 1),
        "g_pr": g.n_eq_bands - 2,
        "g_air": g.n_eq_bands - 1,
    }
    for fam, bands in profile.eq_prior_db.items():
        idxs = fam_roots.get(fam, [])
        for i in idxs:
            lim = float(g.eq_lim[i].item())
            if lim < 1e-4:
                continue
            for bname, db_val in bands.items():
                if bname not in band_col:
                    continue
                col = band_col[bname]
                denom = (
                    float(g.g_air_hi[i].item())
                    if (bname == "g_air" and float(db_val) > 0.0 and hasattr(g, "g_air_hi"))
                    else lim
                )
                if denom < 1e-4:
                    continue
                cur_norm = float(g.eq_block.data[i, col].item())
                g.eq_block.data[i, col] = max(-0.95, min(0.95, cur_norm + float(db_val) / denom))
        if idxs and bands:
            applied_eq[fam] = {k: float(v) for k, v in bands.items()}

    if abs(profile.guitars_width_delta_db) > 1e-4:
        if "gtr_ms_stage" in g.bus_fx:
            ms_mod = g.bus_fx["gtr_ms_stage"]
            if hasattr(ms_mod, "raw") and ms_mod.raw.numel() >= 7:
                ms_mod.raw.data[5] += 0.55 if profile.guitars_width_delta_db > 0 else -0.35
                ms_mod.raw.data[6] += 0.55 if profile.guitars_width_delta_db > 0 else -0.35
        gtr_leaves = [
            i
            for i, sp in enumerate(g.specs)
            if stem_role_family(sp.role) == "guitars" and float(g.pan_mask[i].item()) > 0.5
        ]
        if len(gtr_leaves) >= 2 and profile.guitars_width_delta_db > 0:
            for k_i, idx in enumerate(gtr_leaves):
                sign = 1.0 if (k_i % 2 == 0) else -1.0
                g.pan_db.data[idx] = max(
                    -1.8, min(1.8, float(g.pan_db.data[idx].item()) + sign * 0.9)
                )

    if abs(profile.drums_punch_delta_db) > 1e-4:
        for mod_k in ("drum_punch", "kick_punch"):
            if mod_k in g.bus_fx:
                _set_bounded_param_nudge(g.bus_fx[mod_k], "low_punch_db", 0.25)
                _set_bounded_param_nudge(g.bus_fx[mod_k], "snap_db", 0.28)

    if profile.room_send_boost > 0.0 and float(g.room_mask.sum().item()) > 0.0:
        drum_room = [
            i
            for i, sp in enumerate(g.specs)
            if stem_role_family(sp.role) == "drums" and float(g.room_mask[i].item()) > 0.5
        ]
        targets = drum_room or [i for i in range(g.K) if float(g.room_mask[i].item()) > 0.5]
        for i in targets:
            cap_i = float(g.room_send_cap[i].item()) if hasattr(g, "room_send_cap") else 0.12
            g.room_send.data[i] = min(
                cap_i, float(g.room_send.data[i].item()) + float(profile.room_send_boost)
            )
        if abs(profile.fdn_decay_bias) > 1e-4:
            g.fdn_raw.data[1] += float(profile.fdn_decay_bias)
            if float(profile.fdn_decay_bias) < 0.0:
                g.fdn_raw.data[3] += 0.35
                g.fdn_raw.data[6] += 0.35
            else:
                g.fdn_raw.data[4] += 0.35 * float(profile.fdn_decay_bias)
                g.fdn_raw.data[6] += 0.45 * float(profile.fdn_decay_bias)

    return {
        "faders": applied_faders,
        "eq": applied_eq,
        "room_send_boost": float(profile.room_send_boost),
    }


@torch.no_grad()
def measure_graph_bus_metrics(
    g: dmg.DiffMixGraph,
    stems_4d: torch.Tensor,
    *,
    pre_gain: float = 1.0,
    loud_mask: torch.Tensor | None = None,
    residual_mix: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Measure per-bus levels (dB), bass-mid band ratios, width, punch, FDN depth, and 8-d stem features."""
    dev = next(g.parameters()).device
    x = stems_4d.to(dev)
    res_t = residual_mix.to(dev) if torch.is_tensor(residual_mix) else residual_mix
    lm = loud_mask.to(dev) if loud_mask is not None else None
    y_mix, aux = g.forward(
        x, pre_gain=pre_gain, skip_master=False, loud_mask=lm, residual_mix=res_t
    )
    pm = aux["premaster"]
    pm_rms_db = float(_rms_db_torch(pm).mean().item())
    mix_lufs = float(dmg.differentiable_k_lufs(y_mix[0], sr=g.sr).mean().item())

    bus_abs_db: dict[str, float] = {}
    bus_rel_db: dict[str, float] = {}
    stem_np_map: dict[str, np.ndarray] = {}
    for fam, key in (
        ("drums", "y_drums"),
        ("bass", "y_bass"),
        ("guitars", "y_gtr"),
        ("vocals", "y_vocals"),
        ("other", "y_other"),
    ):
        bt = aux.get(key)
        if bt is None or float((bt * bt).mean().item()) < 1e-11:
            continue
        rms_v = float(_rms_db_torch(bt).mean().item())
        bus_abs_db[fam] = round(rms_v, 3)
        bus_rel_db[fam] = round(rms_v - pm_rms_db, 3)
        stem_np_map[fam] = bt[0].detach().cpu().numpy()

    bass_t = aux.get("y_bass")
    gtr_t = aux.get("y_gtr")
    dr_t = aux.get("y_drums")
    bass_mid_400_1500_db = (
        float(_band_rel_db_torch(bass_t, g.sr, 400.0, 1500.0).mean().item())
        if (bass_t is not None and float((bass_t * bass_t).mean().item()) > 1e-11)
        else None
    )
    bass_mid_300_1200_db = (
        float(_band_rel_db_torch(bass_t, g.sr, 300.0, 1200.0).mean().item())
        if (bass_t is not None and float((bass_t * bass_t).mean().item()) > 1e-11)
        else None
    )
    gtr_width_db = (
        float(_width_db_torch(gtr_t).mean().item())
        if (gtr_t is not None and float((gtr_t * gtr_t).mean().item()) > 1e-11)
        else None
    )
    drums_punch_db = (
        float(_punch_db_torch(dr_t, g.sr).mean().item())
        if (dr_t is not None and float((dr_t * dr_t).mean().item()) > 1e-11)
        else None
    )
    room_mask_sum = float(g.room_mask.sum().item())
    room_send_mean = (
        float((aux["p"]["room_s"].sum() / max(room_mask_sum, 1.0)).item())
        if room_mask_sum > 0.0
        else 0.0
    )

    stem_feat_8d = spf.extract_stem_features_np(stem_audio=stem_np_map, sr=g.sr).tolist()
    return {
        "premaster_rms_db": round(pm_rms_db, 3),
        "mix_lufs": round(mix_lufs, 3),
        "bus_abs_db": bus_abs_db,
        "bus_rel_db": bus_rel_db,
        "bass_mid_400_1500_db": round(bass_mid_400_1500_db, 3)
        if bass_mid_400_1500_db is not None
        else None,
        "bass_mid_300_1200_db": round(bass_mid_300_1200_db, 3)
        if bass_mid_300_1200_db is not None
        else None,
        "guitars_width_db": round(gtr_width_db, 3) if gtr_width_db is not None else None,
        "drums_punch_db": round(drums_punch_db, 3) if drums_punch_db is not None else None,
        "fdn_room_send_mean": round(room_send_mean, 4),
        "stem_features_8d": [round(float(v), 5) for v in stem_feat_8d],
        "mix_stereo_win0": y_mix[0, 0].detach().cpu().numpy(),
    }


def make_directional_judge(
    base_judge: dj.DiffJudge,
    profile: DirectionProfile,
    baseline_metrics: Mapping[str, Any],
    *,
    graph: dmg.DiffMixGraph | None = None,
    fader_target_weight: float = 26.0,
    band_target_weight: float = 16.0,
    width_target_weight: float = 6.0,
    room_target_weight: float = 40.0,
) -> Callable[..., tuple[torch.Tensor, dict[str, Any]]]:
    """Wrap `DiffJudge` with smooth Huber stem-balance & bass-mid targets preserving audible separation."""
    base_rel = dict(baseline_metrics.get("bus_rel_db") or {})
    base_bm_400 = baseline_metrics.get("bass_mid_400_1500_db")
    base_bm_300 = baseline_metrics.get("bass_mid_300_1200_db")
    base_gtr_w = baseline_metrics.get("guitars_width_db")
    base_dr_p = baseline_metrics.get("drums_punch_db")
    sr = int(base_judge.sr)

    def _wrapped(y_mix: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        loss, info = base_judge(y_mix, **kwargs)
        info_out = dict(info)
        dev, dt = y_mix.device, y_mix.dtype
        dir_loss = torch.zeros((), dtype=dt, device=dev)

        pm = kwargs.get("premaster")
        pm_rms = (
            _rms_db_torch(pm).mean().detach()
            if pm is not None
            else _rms_db_torch(y_mix).mean().detach()
        )
        bus_map = {
            "drums": kwargs.get("drums_bus"),
            "bass": kwargs.get("bass_bus"),
            "guitars": kwargs.get("gtr_bus"),
            "vocals": kwargs.get("vocals_bus"),
            "other": kwargs.get("other_bus"),
        }

        for fam, tgt_delta in profile.fader_prior_db.items():
            bt = bus_map.get(fam)
            if (
                bt is None
                or fam not in base_rel
                or float((bt.detach() * bt.detach()).mean().item()) < 1e-11
            ):
                continue
            cur_rel = _rms_db_torch(bt).mean() - pm_rms
            cur_delta = cur_rel - float(base_rel[fam])
            tgt_t = torch.tensor(float(tgt_delta), dtype=dt, device=dev)
            dir_loss = dir_loss + float(fader_target_weight) * F.huber_loss(
                cur_delta, tgt_t, delta=0.5
            )

        if abs(profile.bass_mid_delta_db) > 1e-4 and bus_map["bass"] is not None:
            bt = bus_map["bass"]
            if float((bt.detach() * bt.detach()).mean().item()) > 1e-11:
                f_lo, f_hi = profile.bass_mid_band_hz
                base_bm = base_bm_400 if f_lo >= 350.0 else base_bm_300
                if base_bm is not None:
                    cur_bm = _band_rel_db_torch(bt, sr, f_lo, f_hi).mean()
                    tgt_bm = torch.tensor(
                        float(base_bm) + float(profile.bass_mid_delta_db), dtype=dt, device=dev
                    )
                    dir_loss = dir_loss + float(band_target_weight) * F.huber_loss(
                        cur_bm, tgt_bm, delta=0.5
                    )

        if (
            abs(profile.guitars_width_delta_db) > 1e-4
            and bus_map["guitars"] is not None
            and base_gtr_w is not None
        ):
            gt = bus_map["guitars"]
            if float((gt.detach() * gt.detach()).mean().item()) > 1e-11:
                cur_w = _width_db_torch(gt).mean()
                tgt_w = torch.tensor(
                    float(base_gtr_w) + float(profile.guitars_width_delta_db), dtype=dt, device=dev
                )
                dir_loss = dir_loss + float(width_target_weight) * F.huber_loss(
                    cur_w, tgt_w, delta=0.5
                )

        if (
            abs(profile.drums_punch_delta_db) > 1e-4
            and bus_map["drums"] is not None
            and base_dr_p is not None
        ):
            dr_t = bus_map["drums"]
            if float((dr_t.detach() * dr_t.detach()).mean().item()) > 1e-11:
                cur_p = _punch_db_torch(dr_t, sr).mean()
                tgt_p = torch.tensor(
                    float(base_dr_p) + float(profile.drums_punch_delta_db), dtype=dt, device=dev
                )
                dir_loss = dir_loss + float(width_target_weight) * F.huber_loss(
                    cur_p, tgt_p, delta=0.5
                )

        if (
            profile.room_send_boost > 0.0
            and graph is not None
            and float(graph.room_mask.sum().item()) > 0.0
        ):
            rm_cap = (
                graph.room_send_cap
                if hasattr(graph, "room_send_cap")
                else torch.full_like(graph.room_send, 0.12)
            )
            rm_mean = (
                torch.minimum(graph.room_send.clamp(min=0.0), rm_cap) * graph.room_mask
            ).sum() / graph.room_mask.sum().clamp(min=1.0)
            min_room = min(0.10, 0.90 * float(profile.room_send_boost))
            dir_loss = dir_loss + float(room_target_weight) * (F.relu(min_room - rm_mean) ** 2)

        info_out["loss_direction_prior"] = dir_loss.detach()
        return loss + dir_loss, info_out

    _wrapped.base_judge = base_judge
    _wrapped.dgtr_anchor_relaxed = bool(
        base_judge.dgtr_anchor_relaxed or "guitars" in profile.fader_prior_db
    )
    return _wrapped


def serialize_graph_init(g: dmg.DiffMixGraph) -> dict[str, Any]:
    """Serialize structural DiffMixGraph constructor metadata for exact checkpoint reconstruction."""
    return {
        "specs": [asdict(sp) for sp in g.specs],
        "edges": [asdict(e) for e in g.edges],
        "sr": int(g.sr),
        "safe_ceiling_dbtp": float(g.safe_ceiling_dbtp),
        "target_full_lufs": float(g.target_full_lufs),
        "eq_lim_db": float(g.eq_lim_db),
        "use_fdn": bool(g.fdn_aux is not None),
        "use_unmask": bool(len(g.edges) > 0),
        "use_bus_fx": bool(g.use_bus_fx),
        "extended_bus_fx": bool(g.extended_bus_fx),
        "use_lfo_stabilizer": bool(g.lfo_stabilizer is not None),
        "use_bleed_expander": bool(g.bleed_expander is not None),
        "use_master_glue": bool(g.master_glue is not None),
        "use_master_mb": bool(g.master_mb is not None),
        "deharsh_tracks": [int(t) for t in g.deharsh_tracks],
        "has_native_room": bool(g.has_native_room),
        "pol_allowed": [bool(float(v) > 0.5) for v in g.pol_mask.detach().cpu().tolist()],
        "lfo_active_tracks": sorted(int(t) for t in g.lfo_active_tracks),
        "bleed_active_tracks": sorted(int(t) for t in g.bleed_active_tracks),
        "pol_hard_locked": bool(g.pol_hard_locked),
        "bus_slots": {k: (None if v is None else int(v)) for k, v in g.bus_slots.items()},
    }


def save_graph_state(
    g: dmg.DiffMixGraph,
    path: str | Path,
    *,
    direction: str,
    song_name: str,
    bus_metrics: Mapping[str, Any] | None = None,
    mix_metrics: Mapping[str, float] | None = None,
    compile_meta: Mapping[str, Any] | None = None,
    profile: DirectionProfile | None = None,
) -> Path:
    """Persist a full DiffMixGraph snapshot (`graph_state.pt`) for exact grafting & inspection."""
    out_p = Path(path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    clean_bm = {k: v for k, v in (bus_metrics or {}).items() if k != "mix_stereo_win0"}
    payload = {
        "version": GRAPH_STATE_VERSION,
        "direction": str(direction),
        "song_name": str(song_name),
        "state_dict": {k: v.detach().cpu().clone() for k, v in g.state_dict().items()},
        "graph_init": serialize_graph_init(g),
        "bus_metrics": clean_bm,
        "mix_metrics": {
            k: float(v) for k, v in (mix_metrics or {}).items() if isinstance(v, (int, float))
        },
        "compile_meta": dict(compile_meta or {}),
        "profile": profile.to_dict() if profile is not None else None,
    }
    torch.save(payload, str(out_p))
    return out_p


def load_graph_state(path: str | Path) -> dict[str, Any]:
    """Load a saved `graph_state.pt` snapshot dictionary from disk."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Graph state snapshot not found: {p}")
    data = torch.load(str(p), map_location="cpu", weights_only=False)
    if not isinstance(data, dict) or "state_dict" not in data or "graph_init" not in data:
        raise ValueError(f"Invalid graph_state.pt format in {p}")
    return data


def reconstruct_graph_from_state(
    snapshot: Mapping[str, Any],
    *,
    device: str | torch.device = "cpu",
) -> dmg.DiffMixGraph:
    """Reconstruct an exact DiffMixGraph instance from a loaded `graph_state.pt` snapshot."""
    gi = snapshot["graph_init"]
    specs = [dmg.StemSpec(**{**sp, "init_freqs": tuple(sp["init_freqs"])}) for sp in gi["specs"]]
    g = dmg.DiffMixGraph(
        specs,
        sr=int(gi["sr"]),
        safe_ceiling_dbtp=float(gi["safe_ceiling_dbtp"]),
        target_full_lufs=float(gi["target_full_lufs"]),
        eq_lim_db=float(gi.get("eq_lim_db", dmg.DEFAULT_EQ_LIM_DB)),
        deharsh_tracks=list(gi.get("deharsh_tracks") or ()),
        use_fdn=bool(gi.get("use_fdn", True)),
        use_unmask=bool(gi.get("use_unmask", True)),
        use_bus_fx=bool(gi.get("use_bus_fx", False)),
        extended_bus_fx=bool(gi.get("extended_bus_fx", False)),
        use_lfo_stabilizer=bool(gi.get("use_lfo_stabilizer", True)),
        use_bleed_expander=bool(gi.get("use_bleed_expander", True)),
        use_master_glue=bool(gi.get("use_master_glue", False)),
        use_master_mb=bool(gi.get("use_master_mb", False)),
        pol_allowed=list(gi.get("pol_allowed")) if gi.get("pol_allowed") is not None else None,
        has_native_room=gi.get("has_native_room"),
        device=device,
    )
    if gi.get("edges"):
        g.edges = tuple(dmg.UnmaskEdge(**e) for e in gi["edges"])
    g.lfo_active_tracks = {int(t) for t in (gi.get("lfo_active_tracks") or ())}
    g.bleed_active_tracks = {int(t) for t in (gi.get("bleed_active_tracks") or ())}
    g._lfo_scanned = True
    g._bleed_scanned = True
    g.pol_hard_locked = bool(gi.get("pol_hard_locked", False))
    g.load_state_dict(snapshot["state_dict"], strict=True)
    return g


def build_separation_report(
    per_dir_metrics: Mapping[str, Mapping[str, Any]],
    *,
    min_audible_db: float = 1.5,
) -> dict[str, Any]:
    """Compute cross-direction per-bus dB and bass-mid band separation diagnostics."""
    names = list(per_dir_metrics.keys())
    ref_name = "ref_balanced" if "ref_balanced" in per_dir_metrics else (names[-1] if names else "")
    ref_m = per_dir_metrics.get(ref_name, {})
    ref_bus = ref_m.get("bus_rel_db") or {}

    deltas_vs_ref: dict[str, dict[str, float | None]] = {}
    for nm, dm in per_dir_metrics.items():
        b_rel = dm.get("bus_rel_db") or {}
        row: dict[str, float | None] = {}
        for fam in ("drums", "bass", "guitars", "vocals", "other"):
            if fam in b_rel and fam in ref_bus:
                row[f"{fam}_rel_delta_db"] = round(float(b_rel[fam]) - float(ref_bus[fam]), 3)
        if (
            dm.get("bass_mid_400_1500_db") is not None
            and ref_m.get("bass_mid_400_1500_db") is not None
        ):
            row["bass_mid_400_1500_delta_db"] = round(
                float(dm["bass_mid_400_1500_db"]) - float(ref_m["bass_mid_400_1500_db"]), 3
            )
        if (
            dm.get("bass_mid_300_1200_db") is not None
            and ref_m.get("bass_mid_300_1200_db") is not None
        ):
            row["bass_mid_300_1200_delta_db"] = round(
                float(dm["bass_mid_300_1200_db"]) - float(ref_m["bass_mid_300_1200_db"]), 3
            )
        if dm.get("guitars_width_db") is not None and ref_m.get("guitars_width_db") is not None:
            row["guitars_width_delta_db"] = round(
                float(dm["guitars_width_db"]) - float(ref_m["guitars_width_db"]), 3
            )
        if dm.get("drums_punch_db") is not None and ref_m.get("drums_punch_db") is not None:
            row["drums_punch_delta_db"] = round(
                float(dm["drums_punch_db"]) - float(ref_m["drums_punch_db"]), 3
            )
        row["fdn_room_send_delta"] = round(
            float(dm.get("fdn_room_send_mean", 0.0)) - float(ref_m.get("fdn_room_send_mean", 0.0)),
            4,
        )
        deltas_vs_ref[nm] = row

    bus_spread_db: dict[str, float] = {}
    for fam in ("drums", "bass", "guitars", "vocals", "other"):
        vals = [
            float(dm["bus_rel_db"][fam])
            for dm in per_dir_metrics.values()
            if fam in (dm.get("bus_rel_db") or {})
        ]
        if len(vals) >= 2:
            bus_spread_db[fam] = round(max(vals) - min(vals), 3)

    bm400_vals = [
        float(dm["bass_mid_400_1500_db"])
        for dm in per_dir_metrics.values()
        if dm.get("bass_mid_400_1500_db") is not None
    ]
    bm300_vals = [
        float(dm["bass_mid_300_1200_db"])
        for dm in per_dir_metrics.values()
        if dm.get("bass_mid_300_1200_db") is not None
    ]
    bass_mid_spread_db = (
        round(max(max(bm400_vals) - min(bm400_vals), max(bm300_vals) - min(bm300_vals)), 3)
        if (len(bm400_vals) >= 2 and len(bm300_vals) >= 2)
        else 0.0
    )
    max_bus_sep = round(max(bus_spread_db.values()), 3) if bus_spread_db else 0.0

    bf_m = per_dir_metrics.get("bass_forward") or {}
    gw_m = per_dir_metrics.get("guitar_wall") or {}
    dp_m = per_dir_metrics.get("drum_punch") or {}
    key_contrasts: dict[str, float] = {}
    if "bass" in (bf_m.get("bus_rel_db") or {}) and "bass" in (gw_m.get("bus_rel_db") or {}):
        key_contrasts["bass_forward_vs_guitar_wall_bass_db"] = round(
            float(bf_m["bus_rel_db"]["bass"]) - float(gw_m["bus_rel_db"]["bass"]), 3
        )
    if "guitars" in (gw_m.get("bus_rel_db") or {}) and "guitars" in (bf_m.get("bus_rel_db") or {}):
        key_contrasts["guitar_wall_vs_bass_forward_guitars_db"] = round(
            float(gw_m["bus_rel_db"]["guitars"]) - float(bf_m["bus_rel_db"]["guitars"]), 3
        )
    if (
        bf_m.get("bass_mid_400_1500_db") is not None
        and gw_m.get("bass_mid_400_1500_db") is not None
    ):
        key_contrasts["bass_forward_vs_guitar_wall_bass_mid_db"] = round(
            float(bf_m["bass_mid_400_1500_db"]) - float(gw_m["bass_mid_400_1500_db"]), 3
        )
    if "drums" in (dp_m.get("bus_rel_db") or {}) and "drums" in ref_bus:
        key_contrasts["drum_punch_vs_ref_balanced_drums_db"] = round(
            float(dp_m["bus_rel_db"]["drums"]) - float(ref_bus["drums"]), 3
        )

    passes = (max_bus_sep >= float(min_audible_db)) and (
        bass_mid_spread_db >= float(min_audible_db) if len(bm400_vals) >= 2 else True
    )
    return {
        "anchor_direction": ref_name,
        "directions": {
            nm: {k: v for k, v in dm.items() if k != "mix_stereo_win0"}
            for nm, dm in per_dir_metrics.items()
        },
        "deltas_vs_anchor": deltas_vs_ref,
        "bus_spread_db": bus_spread_db,
        "bass_mid_spread_db": bass_mid_spread_db,
        "max_bus_separation_db": max_bus_sep,
        "key_contrasts_db": key_contrasts,
        "min_audible_threshold_db": float(min_audible_db),
        "passes_audible_separation": bool(passes),
    }


def _compile_dir_ref_meta(
    base_ref_meta: RefMetaContract,
    dir_refs: Sequence[Path],
    *,
    sr: int,
    dry_run: bool,
    mode: str,
    target_lufs: float | None,
) -> RefMetaContract:
    if not dir_refs:
        return base_ref_meta
    prof = a2._lazy("reference_profiler").compile_reference_profile(
        [str(p) for p in dir_refs],
        use_neural=not dry_run,
        sr=sr,
        fast_mode=(mode == "fast"),
    )
    tol = dict(getattr(prof, "adaptive_tolerances", None) or {})
    drb = prof.to_diff_ref_bundle() if hasattr(prof, "to_diff_ref_bundle") else None
    raw = {
        "ref_lufs_target": float(target_lufs)
        if target_lufs is not None
        else float(getattr(prof, "ref_lufs", -11.5)),
        "ref_ms_floor_db": float(getattr(prof, "ref_ms_floor_db", -5.5)),
        "ref_ms_ceil_db": float(getattr(prof, "ref_ms_ceil_db", -3.5)),
        "ref_plr_min_db": float(getattr(prof, "ref_plr_min_db", 9.5)),
        "ref_plr_max_db": float(getattr(prof, "ref_plr_max_db", 14.0)),
        "sub_mono_min": float(tol.get("sub_mono_min", 0.85)),
        "adaptive_tolerances": tol,
        "ref_profile": prof,
        "diff_ref_bundle": drb,
        "master_rails": dict(getattr(prof, "master_rails", None) or {}),
        "ref_paths": tuple(Path(p) for p in dir_refs),
    }
    return RefMetaContract.from_mapping(raw)


def _optimize_one_direction(
    cfg: ExploreConfig,
    s1: Stage1Context,
    s2: Mapping[str, Any],
    profile: DirectionProfile,
    dir_ref_meta: RefMetaContract,
    *,
    dir_out: Path,
    stems_opt: torch.Tensor,
    res_opt: torch.Tensor | None,
    opt_sr: int,
    dev: torch.device,
    strata: list[str],
    loud_mask: torch.Tensor,
    era_mask: torch.Tensor,
    gtr_mask: torch.Tensor,
    orig_ms_ref: torch.Tensor,
    baseline_bus_metrics: Mapping[str, Any],
    lufs_off: float,
) -> tuple[DirectionRunSummary, dict[str, Any]]:
    t0 = time.perf_counter()
    dir_out.mkdir(parents=True, exist_ok=True)
    sess, items = s1.session, s1.items
    names = [str(it["name"]) for it in items]
    target_lufs = float(dir_ref_meta.ref_lufs_target)
    max_crop = min(-5.5, target_lufs + 1.50 + max(0.0, lufs_off))
    tgt_crop = dmg.calibrate_crop_lufs_targets(
        s1.crop_lufs_0_lufs,
        s1.section_lufs_0_lufs,
        target_full_lufs=target_lufs + max(0.0, lufs_off),
        max_crop_lufs=max_crop,
        device=dev,
    )
    user_vec = a2._load_user_pref_vec(cfg.user_pref_path)
    parsed_cr = mc.parse_critiques(profile.critiques) if profile.critiques else []

    fl_ov: dict[str, Any] = {
        "lufs_target": float(tgt_crop.mean().item()),
        "lufs_peak_cap": min(-5.5, float(tgt_crop.max().item()) + 0.35),
    }
    if profile.dgtr_max_override_db is not None:
        fl_ov["dgtr_max_db"] = float(profile.dgtr_max_override_db)
    floor_cfg = dj.FloorConfig.from_ref_profile(
        dir_ref_meta.ref_profile or dir_ref_meta.adaptive_tolerances,
        **fl_ov,
    )
    if abs(profile.plr_min_offset_db) > 1e-4:
        floor_cfg.plr_min_db = float(floor_cfg.plr_min_db) + float(profile.plr_min_offset_db)

    judge_kw: dict[str, Any] = {
        "sr": opt_sr,
        "device": dev,
        "use_audiobox": not cfg.dry_run,
        "use_bt7": not cfg.dry_run,
        "use_dac": False,
        "floor_cfg": floor_cfg,
        "weights": dj.JudgeWeights(
            w_pq=12.0, w_ce=1.5, w_bt=0.45, w_ood=6.0, w_critique=float(profile.critique_weight)
        ),
        "user_pref_vec": user_vec,
        "critiques": parsed_cr,
        "song_has_vocals": s1.song_has_vocals,
        "is_raw_multitrack": bool(s1.is_raw_multitrack),
        "is_neutral_stems": bool(s1.is_raw_multitrack or s1.is_neutral_stems),
        "stem_anchor_shifts_db": dict(profile.fader_prior_db),
    }
    if dir_ref_meta.diff_ref_bundle is not None:
        judge_kw["ref_bundle"] = dir_ref_meta.diff_ref_bundle
    judge = dj.DiffJudge(**judge_kw)

    specs = dmg.stem_specs_from_names(
        names,
        roles=[it["role"] for it in items],
        track_idxs=[it["orig"] for it in items],
        parent_map=s1.parent_map,
        pol_allowed=s1.pol_allowed,
    )
    fdn_m = a2._lazy("diff_fdn", required=False)
    use_fdn_eff = bool(cfg.use_fdn)
    fdn_aux = (
        fdn_m.DiffFDNDepth(sr=opt_sr, device=dev)
        if (use_fdn_eff and fdn_m and hasattr(fdn_m, "DiffFDNDepth"))
        else None
    )
    g = dmg.DiffMixGraph(
        specs,
        compiled_plan=s1.director_plan,
        sr=opt_sr,
        safe_ceiling_dbtp=(-1.18 if cfg.mode == "fast" else -1.04),
        eq_lim_db=(4.8 if cfg.mode == "fast" else dmg.DEFAULT_EQ_LIM_DB),
        use_bleed_expander=(not cfg.dry_run and cfg.mode != "fast"),
        target_full_lufs=target_lufs,
        fdn_aux=fdn_aux,
        deharsh_tracks=(s1.deharsh_tracks if cfg.use_deharsh else None),
        use_fdn=use_fdn_eff,
        use_unmask=cfg.use_unmask,
        use_bus_fx=not cfg.dry_run,
        extended_bus_fx=cfg.extended_bus_fx,
        pol_allowed=s1.pol_allowed,
        has_native_room=s1.has_native_room,
        master_rails=dir_ref_meta.master_rails,
        device=dev,
    )
    try:
        if s2.get("enabled"):
            warm_idx = a2._select_stratified_window_indices(strata, max_windows=4)
            a2._lazy("hypernet_bridge").apply_warmstart_to_graph(
                g,
                s2,
                stems_4d=stems_opt[:, warm_idx].to(dev),
                is_raw_multitrack=bool(s1.is_raw_multitrack),
                pre_gain=float(s1.pre_gain_linear),
                residual_mix=(res_opt[warm_idx].to(dev) if res_opt is not None else None),
            )
        apply_direction_prior_to_graph(g, profile)

        j_kw: dict[str, Any] = {
            "orig_ms_ref": orig_ms_ref,
            "loud_mask": loud_mask,
            "gtr_bearing_mask": gtr_mask,
            "era_win_mask": era_mask,
            "target_crop_lufs": tgt_crop,
        }
        if s1.kick_peaks is not None:
            j_kw["kick_peaks"] = s1.kick_peaks
        for val, k_j in (
            (s1.orig_gtr_rel_db, "orig_gtr_rel"),
            (s1.orig_other_vs_gtr_db, "orig_other_vs_gtr"),
            (s1.orig_drums_rel_db, "orig_drums_rel"),
            (s1.orig_bass_rel_db, "orig_bass_rel"),
        ):
            if val is not None:
                j_kw[k_j] = torch.tensor(val, dtype=torch.float32, device=dev)

        n_steps = max(4, int(cfg.steps or 10))
        sa = max(2, (n_steps * 2) // 3)
        sb = max(1, n_steps - sa)
        mb_fn = (
            None
            if cfg.dry_run
            else a2._make_stratified_minibatch_sampler(
                strata, batch_size=(2 if cfg.mode == "fast" else 4), seed=int(cfg.seed)
            )
        )
        wrapped_judge = (
            make_directional_judge(judge, profile, baseline_bus_metrics, graph=g)
            if (
                profile.fader_prior_db
                or abs(profile.bass_mid_delta_db) > 1e-4
                or profile.room_send_boost > 0.0
            )
            else judge
        )

        eff_max_ops = dmg.default_max_ops_for_nodes(g.K)
        res = g.optimize(
            stems_opt,
            wrapped_judge,
            steps_a=sa,
            steps_b=sb,
            lr=float(cfg.lr),
            lam_eq=float(cfg.lasso_lam),
            max_eq=dmg.default_max_eq_for_nodes(g.K),
            crop_lufs_0=s1.crop_lufs_0_lufs,
            section_lufs_0=s1.section_lufs_0_lufs,
            target_full_lufs=target_lufs,
            max_crop_lufs=max_crop,
            loud_mask=loud_mask,
            residual_mix=res_opt,
            pre_gain=float(s1.pre_gain_linear),
            base_ops=s1.director_ops,
            base_vols=s1.base_vols_db,
            aux_track=(s1.aux_track if (use_fdn_eff and g.fdn_aux is not None) else None),
            judge_kwargs=j_kw,
            max_ops=eff_max_ops,
            window_batch_fn=mb_fn,
        )

        # Measure audio-domain bus levels and band ratios on the optimized direction graph
        bm = measure_graph_bus_metrics(
            g,
            stems_opt[:, : min(4, stems_opt.shape[1])],
            pre_gain=float(s1.pre_gain_linear),
            loud_mask=loud_mask[: min(4, stems_opt.shape[1])],
            residual_mix=(res_opt[: min(4, stems_opt.shape[1])] if res_opt is not None else None),
        )
        opt_mix_np = bm["mix_stereo_win0"]
        mix_m = a2._measure_metrics_cpu(opt_mix_np, opt_sr, dir_ref_meta)
        mix_m["lufs"] = float(bm["mix_lufs"])

        recipe_path = dir_out / "recipe.json"
        recipe_doc = {
            "iteration": f"alchemist_2_explore_{profile.name}",
            "direction": profile.name,
            "direction_label": profile.label,
            "song": sess.song_name,
            "mode": cfg.mode,
            "ops": list(res.recipe_ops),
            "parmenv_ops": [],
            "vol_envelopes": [],
        }
        recipe_path.write_text(json.dumps(recipe_doc, indent=2), encoding="utf-8")
        audit = a2.assert_artist_fx_safe(
            list(res.recipe_ops), s1.protected_fx, src_rpp=sess.src_rpp, recipe_path=recipe_path
        )

        state_path = save_graph_state(
            g,
            dir_out / "graph_state.pt",
            direction=profile.name,
            song_name=sess.song_name,
            bus_metrics=bm,
            mix_metrics=mix_m,
            compile_meta={
                "base_ops": list(s1.director_ops),
                "base_vols": {int(k): float(v) for k, v in s1.base_vols_db.items()},
                "aux_track": s1.aux_track,
                "max_ops": eff_max_ops,
            },
            profile=profile,
        )
        trace = res.diagnostics.get("trace") or []
        final_loss = round(float(trace[-1]["loss"]) if trace else 0.0, 4)
        wall_s = round(time.perf_counter() - t0, 3)

        summary_path = dir_out / "direction_summary.json"
        clean_bm = {k: v for k, v in bm.items() if k != "mix_stereo_win0"}
        summary = DirectionRunSummary(
            direction=profile.name,
            label=profile.label,
            out_dir=str(dir_out),
            graph_state_path=str(state_path),
            recipe_path=str(recipe_path),
            summary_path=str(summary_path),
            diff_judge_loss=final_loss,
            wall_s=wall_s,
            artist_fx_safe=bool(audit["passed"]),
            ref_paths=[str(p) for p in dir_ref_meta.ref_paths],
            critiques=list(profile.critiques),
            bus_metrics=clean_bm,
            mix_metrics=mix_m,
        )
        summary_path.write_text(
            json.dumps(asdict(summary), indent=2, default=str), encoding="utf-8"
        )
        return summary, clean_bm
    finally:
        judge.release_memory()
        dj.release_mps()


def run_explore(cfg: ExploreConfig) -> ExploreResult:
    """Share Stage-1 ingest + Stage-2 HyperNet ONCE, then optimize all contrasting mix directions."""
    np.random.seed(int(cfg.seed))
    torch.manual_seed(int(cfg.seed))
    out_dir = Path(cfg.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    base_a2_cfg = a2.Alchemist2Config(
        input_path=cfg.input_path,
        out_dir=out_dir,
        ref_paths=tuple(cfg.ref_paths),
        mode=cfg.mode,
        device=cfg.device,
        director_plan_path=cfg.director_plan_path,
        no_director=cfg.no_director,
        user_pref_path=cfg.user_pref_path,
        hypernet_ckpt=cfg.hypernet_ckpt,
        use_hypernet=cfg.use_hypernet,
        use_auto_curves=cfg.use_auto_curves,
        use_neural_control_field=cfg.use_neural_control_field,
        use_fdn=cfg.use_fdn,
        use_deharsh=cfg.use_deharsh,
        use_unmask=cfg.use_unmask,
        graph_mode=cfg.graph_mode,
        extended_bus_fx=cfg.extended_bus_fx,
        target_lufs=cfg.target_lufs,
        dry_run=cfg.dry_run,
        raw_strip=cfg.raw_strip,
        seed=cfg.seed,
        steps=cfg.steps,
        lr=cfg.lr,
        lasso_lam=cfg.lasso_lam,
        song_name=cfg.song_name,
    )

    t0 = time.perf_counter()
    s1: Stage1Context = a2._stage1_ingest_and_director(base_a2_cfg)
    timings["stage1_ingest_shared"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    s2 = a2._stage2_hypernet_warmstart(
        base_a2_cfg, s1.items, s1.stems_4d_stereo, s1.session.sr, ref_paths=cfg.ref_paths
    )
    timings["stage2_hypernet_shared"] = round(time.perf_counter() - t0, 3)

    sess, items = s1.session, s1.items
    dev = (
        torch.device("cpu")
        if (cfg.dry_run or cfg.device == "cpu")
        else torch.device(
            "mps"
            if (cfg.device in ("auto", "mps") and torch.backends.mps.is_available())
            else "cpu"
        )
    )
    opt_sr = (
        24000 if (cfg.mode == "fast" and not cfg.dry_run and int(sess.sr) > 24000) else int(sess.sr)
    )
    stems_opt = a2._resample_opt_tensor(
        torch.from_numpy(np.ascontiguousarray(s1.stems_4d_stereo)), int(sess.sr), opt_sr
    )
    res_opt = (
        a2._resample_opt_tensor(
            torch.from_numpy(np.ascontiguousarray(s1.res_other_stereo)), int(sess.sr), opt_sr
        )
        if s1.res_other_stereo is not None
        else None
    )
    base_mix_4d = (stems_opt.sum(dim=0) + (res_opt if res_opt is not None else 0.0)).unsqueeze(0)
    strata = (
        a2._lazy("song_session").calibrate_premaster_strata(s1.section_lufs_0_lufs)
        if len(s1.section_lufs_0_lufs) >= 2
        else list(s1.strata or ["peak"] * int(stems_opt.shape[1]))
    )
    loud_mask = torch.tensor(
        [0.0 if st == "quiet" else 1.0 for st in strata], dtype=torch.float32, device=dev
    )
    era_mask = torch.tensor(
        [1.0 if st in ("peak", "climax") else (0.35 if st != "quiet" else 0.0) for st in strata],
        dtype=torch.float32,
        device=dev,
    )
    gtr_mask = (
        loud_mask.clone() if float(loud_mask.sum().item()) > 0.0 else torch.ones_like(loud_mask)
    )
    lufs_off = (
        0.0
        if cfg.dry_run
        else a2._lazy("stage3b_polish")._estimate_lufs_offset(
            sess,
            s1.stripped_graph or sess.base_graph,
            sess.all_sections() or sess.sections_opt,
            float(getattr(sess, "duration_s", 0.0) or 0.0),
        )
    )

    with torch.no_grad():
        if s1.orig_ms_db is not None:
            orig_ms_ref = torch.tensor(s1.orig_ms_db, dtype=torch.float32, device=dev)
        else:
            probe_spec = dj.DiffSpectralL1Module(sr=opt_sr, device=dev)
            orig_ms_ref = probe_spec(base_mix_4d.to(dev), fast_physical_only=True)["ms_ratio_db"][0]

    # Baseline neutral bus metrics computed ONCE on neutral DiffMixGraph
    specs0 = dmg.stem_specs_from_names(
        [str(it["name"]) for it in items],
        roles=[it["role"] for it in items],
        track_idxs=[it["orig"] for it in items],
        parent_map=s1.parent_map,
        pol_allowed=s1.pol_allowed,
    )
    g0 = dmg.DiffMixGraph(
        specs0,
        sr=opt_sr,
        use_fdn=False,
        use_unmask=False,
        use_bus_fx=False,
        pol_allowed=s1.pol_allowed,
        has_native_room=s1.has_native_room,
        device=dev,
    )
    base_bm = measure_graph_bus_metrics(
        g0,
        stems_opt[:, : min(4, stems_opt.shape[1])],
        pre_gain=float(s1.pre_gain_linear),
        loud_mask=loud_mask[: min(4, stems_opt.shape[1])],
        residual_mix=(res_opt[: min(4, stems_opt.shape[1])] if res_opt is not None else None),
    )
    del g0

    dir_summaries: dict[str, DirectionRunSummary] = {}
    per_dir_metrics: dict[str, dict[str, Any]] = {}
    for d_idx, dir_name in enumerate(cfg.directions):
        if dir_name not in DEFAULT_DIRECTION_PROFILES:
            raise ValueError(
                f"Unknown explore direction {dir_name!r}; expected one of {tuple(DEFAULT_DIRECTION_PROFILES)}"
            )
        profile = DEFAULT_DIRECTION_PROFILES[dir_name]
        torch.manual_seed(int(cfg.seed) + 17 * d_idx)
        np.random.seed(int(cfg.seed) + 17 * d_idx)
        dir_refs = cfg.direction_refs.get(dir_name, ())
        dir_ref_meta = _compile_dir_ref_meta(
            s1.ref_meta,
            dir_refs,
            sr=int(sess.sr),
            dry_run=cfg.dry_run,
            mode=cfg.mode,
            target_lufs=cfg.target_lufs,
        )
        summary, clean_bm = _optimize_one_direction(
            cfg,
            s1,
            s2,
            profile,
            dir_ref_meta,
            dir_out=out_dir / dir_name,
            stems_opt=stems_opt,
            res_opt=res_opt,
            opt_sr=opt_sr,
            dev=dev,
            strata=strata,
            loud_mask=loud_mask,
            era_mask=era_mask,
            gtr_mask=gtr_mask,
            orig_ms_ref=orig_ms_ref,
            baseline_bus_metrics=base_bm,
            lufs_off=lufs_off,
        )
        dir_summaries[dir_name] = summary
        per_dir_metrics[dir_name] = clean_bm

    sep_report = build_separation_report(per_dir_metrics, min_audible_db=1.5)
    sep_path = out_dir / "separation_report.json"
    sep_path.write_text(json.dumps(sep_report, indent=2, default=str), encoding="utf-8")

    exp_summary_path = out_dir / "explore_summary.json"
    exp_res = ExploreResult(
        song_name=sess.song_name,
        out_dir=str(out_dir),
        separation_report_path=str(sep_path),
        explore_summary_path=str(exp_summary_path),
        directions=dir_summaries,
        separation_report=sep_report,
        shared_stage_timings_s=timings,
    )
    exp_summary_path.write_text(
        json.dumps(
            {
                "song_name": exp_res.song_name,
                "out_dir": exp_res.out_dir,
                "separation_report_path": exp_res.separation_report_path,
                "shared_stage_timings_s": exp_res.shared_stage_timings_s,
                "directions": {k: asdict(v) for k, v in dir_summaries.items()},
                "separation_headline": {
                    "max_bus_separation_db": sep_report["max_bus_separation_db"],
                    "bass_mid_spread_db": sep_report["bass_mid_spread_db"],
                    "passes_audible_separation": sep_report["passes_audible_separation"],
                    "key_contrasts_db": sep_report["key_contrasts_db"],
                },
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    return exp_res


def _parse_dir_ref_specs(specs: Sequence[str]) -> dict[str, tuple[Path, ...]]:
    out: dict[str, list[Path]] = {}
    for raw in specs:
        if "=" not in raw:
            raise ValueError(f"Invalid --dir-ref {raw!r}; expected 'direction=/path/to/ref.wav'")
        dname, rpath = raw.split("=", 1)
        dkey = dname.strip()
        if dkey not in DEFAULT_DIRECTION_PROFILES:
            raise ValueError(
                f"Unknown direction {dkey!r} in --dir-ref; expected one of {tuple(DEFAULT_DIRECTION_PROFILES)}"
            )
        out.setdefault(dkey, []).append(Path(rpath.strip()))
    return {k: tuple(v) for k, v in out.items()}


def add_explore_subparser(subparsers: Any) -> argparse.ArgumentParser:
    """Register the `alchemist_2 explore` CLI subcommand."""
    ep = subparsers.add_parser(
        "explore", help="Explore 4 contrasting musical-balance mix directions sharing Stage 1+2."
    )
    ig = ep.add_mutually_exclusive_group(required=True)
    for flag, htxt in (
        ("--input", "Input frozen .rpp or stem WAV dir."),
        ("--rpp", "Input frozen .rpp session."),
        ("--wav-dir", "Input multi-stem WAV dir."),
    ):
        ig.add_argument(flag, type=Path, help=htxt)
    ep.add_argument("--out-dir", required=True, type=Path)
    ep.add_argument(
        "--ref", action="append", default=[], type=Path, help="Shared multi-reference track(s)."
    )
    ep.add_argument(
        "--dir-ref",
        action="append",
        default=[],
        type=str,
        help="Optional per-direction ref override 'direction=/path/to/ref.wav'.",
    )
    ep.add_argument(
        "--directions",
        type=str,
        default=",".join(DEFAULT_DIRECTION_ORDER),
        help="Comma-separated directions to explore.",
    )
    ep.add_argument("--mode", choices=("fast", "standard", "release"), default="fast")
    ep.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    ep.add_argument("--director-plan", type=Path, default=None)
    ep.add_argument("--no-director", action="store_true")
    ep.add_argument("--user-pref", type=Path, default=None)
    ep.add_argument("--hypernet-ckpt", type=Path, default=None)
    ep.add_argument("--no-hypernet", action="store_true")
    ep.add_argument("--graph-mode", choices=("auto", "full26", "4bus"), default="auto")
    ep.add_argument("--extended-bus-fx", action="store_true")
    ep.add_argument("--target-lufs", type=float, default=None)
    ep.add_argument("--raw-strip", action="store_true")
    ep.add_argument("--seed", type=int, default=42)
    ep.add_argument("--steps", type=int, default=None)
    ep.add_argument("--song-name", type=str, default=None)
    ep.add_argument("--dry-run", action="store_true")
    return ep


def run_explore_cli(ns: argparse.Namespace) -> int:
    """Execute `alchemist_2 explore` from parsed CLI arguments."""
    dirs = tuple(d.strip() for d in str(ns.directions).split(",") if d.strip())
    dir_refs = _parse_dir_ref_specs(ns.dir_ref or ())
    cfg = ExploreConfig(
        input_path=(ns.input or ns.rpp or ns.wav_dir),
        out_dir=ns.out_dir,
        ref_paths=tuple(ns.ref or ()),
        direction_refs=dir_refs,
        directions=dirs,
        mode=ns.mode,
        device=ns.device,
        director_plan_path=ns.director_plan,
        no_director=bool(ns.no_director),
        user_pref_path=ns.user_pref,
        hypernet_ckpt=ns.hypernet_ckpt,
        use_hypernet=not bool(ns.no_hypernet),
        graph_mode=ns.graph_mode,
        extended_bus_fx=bool(ns.extended_bus_fx),
        target_lufs=ns.target_lufs,
        dry_run=bool(ns.dry_run),
        raw_strip=bool(ns.raw_strip),
        seed=int(ns.seed),
        steps=(int(ns.steps) if ns.steps is not None else None),
        song_name=ns.song_name,
    )
    res = run_explore(cfg)
    sr = res.separation_report
    print(
        f"Alchemist 2.0 explore [{res.song_name}]: {len(res.directions)} directions | max_bus_sep={sr['max_bus_separation_db']:.2f} dB | bass_mid_sep={sr['bass_mid_spread_db']:.2f} dB | pass={sr['passes_audible_separation']}"
    )
    print(f"  report: {res.separation_report_path}")
    return 0
