"""Iterative Human-in-the-Loop Steering Runner (`mix-alchemist iterate`)."""

from __future__ import annotations

import datetime
import importlib
import inspect
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mix_alchemist.engine import alchemist_2 as a2
from mix_alchemist.engine import diff_judge as dj
from mix_alchemist.engine import human_steering as hs
from mix_alchemist.engine import mix_explorer as me
from mix_alchemist.engine import mix_grafter as mg
from mix_alchemist.engine import stem_pref_features as spf
from mix_alchemist.engine import user_pref_bt as upb

_LOG = logging.getLogger(__name__)


@dataclass
class IterateResult:
    """Typed result contract returned by `run_iterate`."""

    song_name: str
    source_run_dir: str
    out_dir: str
    graph_state_path: str
    recipe_path: str
    run_context_path: str
    report_path: str
    user_pref_bt_path: str | None
    studio_manifest_path: str | None
    donor_map: dict[str, str]
    n_critiques: int
    n_votes: int
    harmonize_stats: mg.HarmonizeStats | None
    artist_fx_safe: bool
    neural_profile: str
    warnings: list[str] = field(default_factory=list)


def _strip_control_field(snap: Mapping[str, Any]) -> dict[str, Any]:
    sd = snap.get("state_dict") or {}
    if not any(str(k).startswith("control_field.") for k in sd):
        return dict(snap)
    return {
        **snap,
        "state_dict": {k: v for k, v in sd.items() if not str(k).startswith("control_field.")},
    }


def _discover_direction_snapshots(run_dir: Path) -> dict[str, dict[str, Any]]:
    snaps: dict[str, dict[str, Any]] = {}
    root_gs = run_dir / "graph_state.pt"
    if root_gs.is_file():
        snap = _strip_control_field(me.load_graph_state(root_gs))
        snaps[str(snap.get("direction") or "current")] = snap
    for parent in (run_dir, run_dir / "directions"):
        if not parent.is_dir():
            continue
        for child in sorted(parent.iterdir()):
            gs_p = child / "graph_state.pt"
            if child.is_dir() and gs_p.is_file():
                snap = _strip_control_field(me.load_graph_state(gs_p))
                snaps.setdefault(str(snap.get("direction") or child.name), snap)
                snaps.setdefault(child.name, snap)
    return snaps


def _resolve_snapshot(
    spec: str | Path, run_dir: Path, pool: Mapping[str, dict[str, Any]]
) -> tuple[str, dict[str, Any]]:
    key = str(spec)
    if key in pool:
        return str(pool[key].get("direction") or key), pool[key]
    p = mg.resolve_donor_snapshot_path(spec, run_dir)
    snap = me.load_graph_state(p)
    return str(snap.get("direction") or p.parent.name), snap


def _record_votes_to_bt(
    out_dir: Path,
    *,
    source_run_dir: Path,
    graft_donors: Mapping[str, str],
    pairwise_votes: Sequence[Mapping[str, str]],
    pool_snapshots: Mapping[str, dict[str, Any]],
) -> tuple[str | None, np.ndarray | None]:
    if not graft_donors and not pairwise_votes:
        return None, None
    bt_path = out_dir / "user_pref_bt.json"
    prior_bt = source_run_dir / "user_pref_bt.json"
    if not bt_path.exists() and prior_bt.is_file():
        bt_path.write_text(prior_bt.read_text(encoding="utf-8"), encoding="utf-8")

    by_dir: dict[str, Mapping[str, Any]] = {}
    for snap in pool_snapshots.values():
        by_dir.setdefault(str(snap.get("direction") or "current"), snap)
    feat_names = list(spf.COMBINED_FEATURE_NAMES)
    name_to_idx = {nm: i for i, nm in enumerate(feat_names)}
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
    if len(by_dir) >= 2 and graft_donors:
        payload = mg.log_graft_preferences(graft_donors, by_dir, bt_path)
    elif bt_path.is_file():
        payload = json.loads(bt_path.read_text(encoding="utf-8"))
    else:
        payload = {
            "version": "alchemist2_iterate_prefs_v1",
            "feature_names": feat_names,
            "comparisons": [],
        }

    comps = list(payload.get("comparisons") or [])
    feat_by_dir = {lbl: mg._snapshot_to_21d_features(snap) for lbl, snap in by_dir.items()}
    new_votes = 0
    for vt in pairwise_votes:
        w, loser = str(vt.get("winner", "")), str(vt.get("loser", ""))
        role = str(vt.get("role", "master")).strip().lower()
        row: dict[str, Any] = {
            "role": role,
            "winner": w,
            "loser": loser,
            "y": 1.0,
            "timestamp": ts,
            "source": "studio_vote",
        }
        if vt.get("section"):
            row["section"] = str(vt["section"])
        if w in feat_by_dir and loser in feat_by_dir:
            mask = np.zeros(len(feat_names), dtype=np.float64)
            for fn in mg._ROLE_BT_FEATURE_SUBSETS.get(role, tuple(feat_names)):
                if fn in name_to_idx:
                    mask[name_to_idx[fn]] = 1.0
            if float(mask.sum()) <= 0.0:
                mask[:] = 1.0
            delta = mask * (feat_by_dir[w] - feat_by_dir[loser])
            row["delta_21d"] = [round(float(v), 6) for v in delta.tolist()]
            row["delta_l2"] = round(float(np.linalg.norm(delta)), 6)
        comps.append(row)
        new_votes += 1

    valid = [
        c
        for c in comps
        if isinstance(c.get("delta_21d"), list) and len(c["delta_21d"]) == len(feat_names)
    ]
    bt_vec: np.ndarray | None = None
    if valid:
        deltas = [np.asarray(c["delta_21d"], dtype=np.float64) for c in valid]
        ys = [float(c.get("y", 1.0)) for c in valid]
        w_map, _cov = upb.fit_bt_preference(
            deltas, ys, lam=0.15, w_prior=np.zeros(len(feat_names), dtype=np.float64)
        )
        bt_vec = np.asarray(w_map, dtype=np.float32)
        w_list = [round(float(v), 6) for v in w_map.tolist()]
        by_name = dict(zip(feat_names, w_list, strict=False))
    else:
        w_list = [0.0] * len(feat_names)
        by_name = dict.fromkeys(feat_names, 0.0)

    payload.update(
        {
            "updated_at": ts,
            "feature_names": feat_names,
            "w_phys_resid": w_list,
            "w_phys_by_name": by_name,
            "w_stem_8d": [by_name[nm] for nm in spf.STEM_FEATURE_NAMES],
            "w_stem_by_name": {nm: by_name[nm] for nm in spf.STEM_FEATURE_NAMES},
            "phys_l2_norm": round(float(np.linalg.norm(np.asarray(w_list, dtype=np.float64))), 6),
            "n_comparisons": len(comps),
            "n_votes": new_votes,
            "donor_choices": {str(k): str(v) for k, v in graft_donors.items()},
            "pairwise_votes": [dict(v) for v in pairwise_votes],
            "comparisons": comps,
        }
    )
    bt_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return str(bt_path), bt_vec


def _try_export_studio_pack(out_dir: Path, warnings: list[str]) -> str | None:
    try:
        mod = importlib.import_module("mix_alchemist.studio.stem_export")
    except ImportError:
        warnings.append("studio.stem_export not available; skipped studio_pack export")
        return None
    fn = getattr(mod, "export_studio_pack", None)
    if fn is None:
        warnings.append("studio.stem_export.export_studio_pack not found; skipped")
        return None
    try:
        mp = fn(out_dir)
        return str(mp) if mp is not None else str(out_dir / "studio_pack" / "manifest.json")
    except Exception as exc:  # pragma: no cover - defensive lazy seam
        warnings.append(f"studio_pack export skipped: {exc}")
        return None


def run_iterate(
    run_dir: str | Path,
    steering_path: str | Path,
    out_dir: str | Path,
    *,
    harmonize_steps: int = 24,
    lam_anchor: float = 3.0,
    use_stage3b: bool = False,
    neural_profile: str = "auto",
    export_studio_stems: bool = True,
    device: str = "auto",
    dry_run: bool = False,
    seed: int = 42,
) -> IterateResult:
    """Apply `human_steering.json` to a previous run and execute focused Harmonize Polish."""
    if neural_profile not in ("auto", "full", "dsp-only"):
        raise ValueError(
            f"Invalid neural_profile {neural_profile!r}; expected 'auto', 'full', or 'dsp-only'"
        )
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    src_dir, dst_dir = Path(run_dir).expanduser().resolve(), Path(out_dir).expanduser().resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)
    ctx_p = src_dir / "run_context.json"
    if not ctx_p.is_file():
        raise FileNotFoundError(f"Missing run_context.json in {src_dir}")
    run_ctx = dict(json.loads(ctx_p.read_text(encoding="utf-8")))
    compiled = hs.compile_steering(hs.load_steering(steering_path, allow_studio_fader_range=True))
    pool = _discover_direction_snapshots(src_dir)
    if not pool:
        raise FileNotFoundError(f"No graph_state.pt snapshot found under {src_dir}")

    dev = (
        torch.device("cpu")
        if (dry_run or device == "cpu")
        else torch.device(
            "mps" if (device in ("auto", "mps") and torch.backends.mps.is_available()) else "cpu"
        )
    )
    if compiled.graft_base:
        base_label, base_snap = _resolve_snapshot(compiled.graft_base, src_dir, pool)
    elif "ref_balanced" in pool or "current" in pool:
        base_label = "ref_balanced" if "ref_balanced" in pool else "current"
        base_snap = pool[base_label]
    else:
        first_k = next(iter(pool))
        base_label, base_snap = str(pool[first_k].get("direction") or first_k), pool[first_k]

    donor_snaps, donor_map = {}, {"base": base_label}
    for role, spec in compiled.graft_donors.items():
        lbl, snap = _resolve_snapshot(spec, src_dir, pool)
        donor_snaps[role], donor_map[role] = snap, lbl
    if donor_snaps:
        g, transplant_summary = mg.transplant_role_parameters(base_snap, donor_snaps, device=dev)
    else:
        g = me.reconstruct_graph_from_state(base_snap, device=dev)
        transplant_summary = {
            "base_donor": base_label,
            "roles": {},
            "grafted_stem_indices": [],
            "grafted_param_keys": [],
        }

    bt_path, bt_vec = _record_votes_to_bt(
        dst_dir,
        source_run_dir=src_dir,
        graft_donors=compiled.graft_donors,
        pairwise_votes=compiled.pairwise_votes,
        pool_snapshots=pool,
    )
    warm_info = hs.apply_steering_warmstart(g, compiled)
    song_name = str(run_ctx.get("song_name") or base_snap.get("song_name") or "iterated_song")
    cmeta = dict(base_snap.get("compile_meta") or {})
    input_path = Path(str(run_ctx["input_path"])).expanduser().resolve()
    eff_refs = tuple(
        Path(p) for p in (compiled.ref_paths or run_ctx.get("ref_paths") or ()) if Path(p).exists()
    )
    eff_lufs = (
        compiled.target_lufs if compiled.target_lufs is not None else run_ctx.get("target_lufs")
    )
    mode = str(run_ctx.get("mode") or "fast")

    s1 = a2._stage1_ingest_and_director(
        a2.Alchemist2Config(
            input_path=input_path,
            out_dir=dst_dir,
            ref_paths=eff_refs,
            mode=mode,
            device=device,
            target_lufs=(float(eff_lufs) if eff_lufs is not None else None),
            dry_run=dry_run,
            seed=int(seed),
            song_name=song_name,
            neural_profile=neural_profile,
        )
    )
    opt_sr = int(g.sr)
    stems_opt = a2._resample_opt_tensor(
        torch.from_numpy(np.ascontiguousarray(s1.stems_4d_stereo)), int(s1.session.sr), opt_sr
    )
    res_opt = (
        a2._resample_opt_tensor(
            torch.from_numpy(np.ascontiguousarray(s1.res_other_stereo)), int(s1.session.sr), opt_sr
        )
        if s1.res_other_stereo is not None
        else None
    )
    n_win = min(4, int(stems_opt.shape[1]))
    loud_mask = torch.tensor(
        [0.0 if st == "quiet" else 1.0 for st in list(s1.strata or ["peak"] * n_win)[:n_win]],
        dtype=torch.float32,
        device=dev,
    )
    tgt_lu = float(eff_lufs if eff_lufs is not None else s1.ref_meta.ref_lufs_target)
    fl_cfg = dj.FloorConfig.from_ref_profile(
        s1.ref_meta.ref_profile or s1.ref_meta.adaptive_tolerances, lufs_target=tgt_lu
    )
    fl_cfg, j_weights = hs.apply_steering_to_floor_and_weights(
        compiled, fl_cfg, dj.JudgeWeights(w_pq=12.0, w_ce=1.5, w_bt=0.45, w_ood=6.0)
    )
    use_neural = (not dry_run) and (neural_profile != "dsp-only")
    judge = (
        dj.DiffJudge(
            ref_bundle=s1.ref_meta.diff_ref_bundle,
            sr=opt_sr,
            device=dev,
            use_audiobox=use_neural,
            use_bt7=use_neural,
            use_dac=False,
            floor_cfg=fl_cfg,
            weights=j_weights,
            user_pref_vec=bt_vec,
            critiques=compiled.critiques,
            stem_anchor_shifts_db=compiled.stem_anchor_shifts_db,
            song_has_vocals=s1.song_has_vocals,
            is_raw_multitrack=bool(s1.is_raw_multitrack),
        )
        if (eff_refs and s1.ref_meta.diff_ref_bundle is not None)
        else None
    )
    warnings: list[str] = []
    try:
        harm_stats = mg.harmonize_grafted_graph(
            g,
            stems_opt[:, :n_win],
            grafted_stem_indices=transplant_summary["grafted_stem_indices"],
            grafted_roles=list(donor_snaps.keys()),
            judge=judge,
            steps=max(1, int(harmonize_steps)),
            lam_anchor=float(lam_anchor),
            max_fader_delta_db=float(
                compiled.max_fader_move_db if compiled.max_fader_move_db is not None else 1.5
            ),
            pre_gain=float(s1.pre_gain_linear),
            loud_mask=loud_mask,
            residual_mix=(res_opt[:n_win] if res_opt is not None else None),
            target_full_lufs=tgt_lu,
            critiques=compiled.critiques,
            floor_cfg=fl_cfg,
            judge_weights=j_weights,
            stem_anchor_shifts_db=compiled.stem_anchor_shifts_db,
            locked_fader_indices=list(warm_info.get("locked_fader_indices") or ()),
        )
        bm = me.measure_graph_bus_metrics(
            g,
            stems_opt[:, :n_win],
            pre_gain=float(s1.pre_gain_linear),
            loud_mask=loud_mask,
            residual_mix=(res_opt[:n_win] if res_opt is not None else None),
        )
        mix_metrics = a2._measure_metrics_cpu(bm["mix_stereo_win0"], opt_sr, s1.ref_meta)
        mix_metrics["lufs"] = float(bm["mix_lufs"])
        bus_metrics = {k: v for k, v in bm.items() if k != "mix_stereo_win0"}
    finally:
        if judge is not None:
            judge.release_memory()
        dj.release_mps()

    ops, op_summary = g.compile_to_recipe_ops(
        g.lock_and_prune(),
        base_ops=cmeta.get("base_ops") or list(s1.director_ops),
        base_vols={int(k): float(v) for k, v in (cmeta.get("base_vols") or s1.base_vols_db).items()}
        or None,
        aux_track=cmeta.get("aux_track"),
        include_master=True,
        max_ops=(int(cmeta["max_ops"]) if cmeta.get("max_ops") is not None else None),
    )
    if (
        use_stage3b
        and not dry_run
        and (s3b := a2._lazy("stage3b_polish", required=False)) is not None
    ):
        s3b_kw = (
            {"neural_profile": neural_profile}
            if "neural_profile" in inspect.signature(s3b.run_stage3b_polish).parameters
            else {}
        )
        ops, _ = s3b.run_stage3b_polish(
            ops,
            [],
            s1.session,
            eff_refs,
            ref_orig_graph=s1.stripped_graph,
            target_lufs=tgt_lu,
            seed=int(seed),
            fast_mode=(mode == "fast"),
            topology=s1.topology,
            **s3b_kw,
        )

    recipe_path = dst_dir / "recipe.json"
    recipe_path.write_text(
        json.dumps(
            {
                "iteration": "alchemist_2_iterate",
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
    audit = a2.assert_artist_fx_safe(
        ops, list(s1.protected_fx), src_rpp=s1.session.src_rpp, recipe_path=recipe_path
    )
    state_path = me.save_graph_state(
        g,
        dst_dir / "graph_state.pt",
        direction="iterated",
        song_name=song_name,
        bus_metrics=bus_metrics,
        mix_metrics=mix_metrics,
        compile_meta=cmeta,
    )
    ctx_path = hs.write_run_context(
        dst_dir,
        kind="iterate",
        song_name=song_name,
        input_path=input_path,
        ref_paths=eff_refs,
        ref_stems_dir=compiled.ref_stems_dir or run_ctx.get("ref_stems_dir"),
        mode=mode,
        target_lufs=tgt_lu,
        sr=int(s1.session.sr),
        duration_s=getattr(s1.session, "duration_s", None),
        sections=list(run_ctx.get("sections") or ()),
        brief_path=run_ctx.get("brief_path"),
        steering_path=Path(steering_path).expanduser().resolve(),
        neural_profile=neural_profile,
        extra={"source_run_dir": str(src_dir)},
    )
    manifest_p = _try_export_studio_pack(dst_dir, warnings) if export_studio_stems else None
    report_path = dst_dir / "iterate_report.json"
    res = IterateResult(
        song_name=song_name,
        source_run_dir=str(src_dir),
        out_dir=str(dst_dir),
        graph_state_path=str(state_path),
        recipe_path=str(recipe_path),
        run_context_path=str(ctx_path),
        report_path=str(report_path),
        user_pref_bt_path=bt_path,
        studio_manifest_path=manifest_p,
        donor_map=donor_map,
        n_critiques=len(compiled.critiques),
        n_votes=len(compiled.pairwise_votes),
        harmonize_stats=harm_stats,
        artist_fx_safe=bool(audit["passed"]),
        neural_profile=neural_profile,
        warnings=warnings,
    )
    report_path.write_text(
        json.dumps(
            {
                **asdict(res),
                "compiled_steering": compiled.to_dict(),
                "steering_warmstart": warm_info,
                "transplant_summary": transplant_summary,
                "op_summary": op_summary,
                "bus_metrics": bus_metrics,
                "mix_metrics": mix_metrics,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    return res


__all__ = ["IterateResult", "run_iterate"]
