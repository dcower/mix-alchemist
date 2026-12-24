"""Stage 1: session ingest, topology discovery, director planning, and reference profiling."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from mix_alchemist.engine.contracts import (
    RefMetaContract,
    Stage1Context,
)
from mix_alchemist.engine.pipeline.types import Alchemist2Config
from mix_alchemist.engine.pipeline.windowing import (
    _DEHARSH_ROLES,
    _lazy,
    _load_stereo_stem,
    _resolve_orig,
    _safe_apply_ops,
    _select_train_sections,
    assert_artist_fx_safe,
)


def _stage1_ingest_and_director(cfg: Alchemist2Config) -> Stage1Context:
    ss, inp = _lazy("song_session"), Path(cfg.input_path).expanduser().resolve()
    sess = (ss.SongSession.from_wav_dir if inp.is_dir() else ss.SongSession.from_frozen_rpp)(
        inp, song_name=cfg.song_name, run_hygiene=not cfg.dry_run, auto_segment=not cfg.dry_run
    )
    bg = sess.base_graph
    tid2orig = {int(v): int(k) for k, v in (getattr(bg, "orig_to_tid", {}) or {}).items()}
    has_omap = bool(tid2orig)
    leaves_by_orig: dict[int, dict[str, Any]] = {}
    for tid, tr in sorted(bg.tracks.items()):
        ti, sp, nm = int(tid), tr.get("stem"), str(tr.get("name") or f"stem_{tid}")
        if not sp:
            continue
        if not Path(sp).exists() or tr.get("muted"):
            continue
        if ti in tid2orig:
            orig, was_m = tid2orig[ti], True
        else:
            orig, was_m = ((10000 + ti) if has_omap else ti), False
            if isinstance(getattr(bg, "orig_to_tid", None), dict):
                bg.orig_to_tid[orig] = ti
            tid2orig[ti] = orig
        if orig in leaves_by_orig:
            leaves_by_orig[orig]["stem_paths"].append(str(sp))
            continue
        t_eff = int(bg.orig_to_tid.get(orig, ti)) if getattr(bg, "orig_to_tid", None) else ti
        tr_eff = bg.tracks.get(t_eff, tr)
        if orig in sess.role_map:
            fine, coarse = (
                str(sess.role_map[orig]),
                str(sess.coarse_role_map.get(orig, sess.role_map[orig])),
            )
        elif was_m:
            fine, coarse = (
                str(sess.role_map.get(t_eff, "other")),
                str(sess.coarse_role_map.get(t_eff, sess.role_map.get(t_eff, "other"))),
            )
        else:
            fine, coarse, _, _ = ss.classify_stem_role(
                str(tr_eff.get("name") or Path(str(sp)).stem)
            )
            if coarse == "other":
                coarse = str(
                    sess.coarse_role_map.get(
                        _resolve_orig(bg, tid2orig, int(tr_eff.get("parent") or 0)), coarse
                    )
                )
            sess.role_map[orig], sess.coarse_role_map[orig] = str(fine), str(coarse)
        leaves_by_orig[orig] = {
            "tid": t_eff,
            "orig": orig,
            "name": str(tr_eff.get("name") or nm),
            "stem": str(sp),
            "stem_paths": [str(sp)],
            "is_frozen": False,
            "is_bus": False,
            "role": fine,
            "coarse": coarse,
            "vol_db": round(20.0 * math.log10(max(float(tr_eff.get("vol", 1.0)), 1e-6)), 4),
        }
    leaves = list(leaves_by_orig.values())
    if not leaves:
        raise ValueError(f"No readable stem WAV files found for {inp}")

    steering_doc: dict[str, Any] | None = None
    steering_compiled: Any = None
    eff_ref_paths: list[Path] = [Path(p) for p in (cfg.ref_paths or ())]
    eff_target_lufs: float | None = cfg.target_lufs
    st_path = cfg.steering_path or cfg.brief_path
    if st_path is not None:
        hs = _lazy("human_steering")
        st_p = Path(st_path).expanduser().resolve()
        steering_doc = hs.load_steering(st_p, allow_studio_fader_range=True)
        steering_compiled = hs.compile_steering(steering_doc)
        if not eff_ref_paths and steering_compiled.ref_paths:
            for rp_s in steering_compiled.ref_paths:
                rp_p = Path(rp_s).expanduser()
                if not rp_p.is_absolute():
                    rp_p = (st_p.parent / rp_p).resolve()
                if rp_p.exists():
                    eff_ref_paths.append(rp_p)
        if eff_target_lufs is None and steering_compiled.target_lufs is not None:
            eff_target_lufs = float(steering_compiled.target_lufs)

    ref_meta_raw: dict[str, Any] = {
        "ref_lufs_target": -11.5,
        "ref_ms_floor_db": -5.5,
        "ref_ms_ceil_db": -3.5,
        "ref_plr_min_db": 9.5,
        "ref_plr_max_db": 14.0,
        "sub_mono_min": 0.85,
        "adaptive_tolerances": {},
        "ref_profile": None,
        "diff_ref_bundle": None,
        "master_rails": {},
        "ref_paths": tuple(eff_ref_paths),
    }
    if eff_ref_paths:
        prof = _lazy("reference_profiler").compile_reference_profile(
            [str(p) for p in eff_ref_paths],
            use_neural=not cfg.dry_run,
            sr=sess.sr,
            fast_mode=(cfg.mode == "fast"),
        )
        tol = dict(getattr(prof, "adaptive_tolerances", None) or {})
        drb = prof.to_diff_ref_bundle() if hasattr(prof, "to_diff_ref_bundle") else None
        ref_meta_raw.update(
            {
                "ref_lufs_target": float(getattr(prof, "ref_lufs", -11.5)),
                "ref_ms_floor_db": float(getattr(prof, "ref_ms_floor_db", -5.5)),
                "ref_ms_ceil_db": float(getattr(prof, "ref_ms_ceil_db", -3.5)),
                "ref_plr_min_db": float(getattr(prof, "ref_plr_min_db", 9.5)),
                "ref_plr_max_db": float(getattr(prof, "ref_plr_max_db", 14.0)),
                "sub_mono_min": float(tol.get("sub_mono_min", 0.85)),
                "adaptive_tolerances": tol,
                "ref_profile": prof,
                "diff_ref_bundle": drb,
                "master_rails": dict(getattr(prof, "master_rails", None) or {}),
            }
        )
    if eff_target_lufs is not None:
        ref_meta_raw["ref_lufs_target"] = float(eff_target_lufs)
    ref_meta = RefMetaContract.from_mapping(ref_meta_raw)

    vst_summary: dict[str, Any] = {"enabled": False}
    if cfg.vst_nodes:
        vst_summary = {
            "enabled": True,
            "mode": "live_tr_ara",
            "unlock_vst": str(cfg.unlock_vst or "prebuilt"),
            "mounted": sorted(int(k) for k in cfg.vst_nodes),
        }
    elif cfg.unlock_vst and not cfg.dry_run and not inp.is_dir():
        vst_summary = _lazy("vst_live_node").prepare_live_vst_plan(
            cfg, sess, leaves, list(sess.protected_fx) + [dict(p) for p in cfg.protected_fx]
        )

    protected, director_ops, director_plan, director_report = (
        list(sess.protected_fx) + [dict(p) for p in cfg.protected_fx],
        [],
        None,
        {"enabled": False},
    )
    if cfg.director_plan_path is not None and not cfg.no_director:
        md = _lazy("mix_director")
        director_plan = json.loads(Path(cfg.director_plan_path).read_text(encoding="utf-8"))
        if sess.src_rpp and Path(sess.src_rpp).exists():
            manifest = md.build_blind_manifest(sess.src_rpp, song_name=sess.song_name)
        else:
            rpp_tr = [
                {
                    "idx": tid2orig.get(int(tid), int(tid)),
                    "name": tr.get("name", f"T{tid}"),
                    "bus": bool(tr.get("isbus")),
                    "parent": tid2orig.get(int(tr["parent"]), int(tr["parent"]))
                    if tr.get("parent")
                    else None,
                    "fx": [
                        {
                            "slot": i + 1,
                            "name": fx.get("name", ""),
                            "bypassed": bool(fx.get("bypassed")),
                            "has_automation": bool(
                                fx.get("param_envs")
                                or fx.get("wet_env")
                                or fx.get("byp_env")
                                or any(
                                    int(p.get("track", -1)) == tid2orig.get(int(tid), int(tid))
                                    and int(p.get("fx", p.get("fx_idx", -1))) == i
                                    for p in protected
                                )
                            ),
                        }
                        for i, fx in enumerate(tr.get("fx", ()))
                    ],
                }
                for tid, tr in sorted(bg.tracks.items())
            ]
            manifest = {
                "song_name": sess.song_name,
                "rpp_tracks": [{"idx": 0, "name": "Master", "bus": True, "fx": []}, *rpp_tr],
            }
        core = (
            set(sess.core_bus_track_ids())
            if hasattr(sess, "core_bus_track_ids")
            else set(sess.bus_tracks.values())
        )
        rec, director_report = md.compile_director_plan_to_ops(
            director_plan,
            manifest,
            enforce_core_bus_scope=True,
            core_bus_tracks=core or None,
            rpp_path=sess.src_rpp,
            discrete_only=True,
        )
        director_ops, director_report["enabled"] = list(rec.get("ops", ())), True
        assert_artist_fx_safe(director_ops, protected, src_rpp=sess.src_rpp)
        rm = {
            int(t): rk
            for rk, ts in (director_plan.get("semantic_roles") or {}).items()
            for t in (ts or ())
        }
        for it in leaves:
            if it["orig"] in rm:
                it["role"] = str(rm[it["orig"]])

    if cfg.raw_strip and not inp.is_dir():
        strip_ops = [
            o
            for o in _lazy("gates").build_raw_strip_ops_impl(sess)
            if not str(o.get("fx", "")).lower().startswith(("vst:", "vst3:", "au:"))
        ]
    else:
        p0_sl = {
            int(p.get("slot", p.get("fx", -1))) - 1
            for p in protected
            if int(p.get("track", -1)) == 0 and (p.get("slot") or p.get("fx")) is not None
        }
        strip_ops = [
            {
                "op": "set_fx_bypass",
                "track": 0,
                "fx": str(fx.get("name")),
                "bypassed": True,
                "optional": True,
                "note": "raw_strip: bypass prior T0",
            }
            for i, fx in enumerate(bg.master.get("fx") or ())
            if i not in p0_sl
            and not fx.get("bypassed")
            and not fx.get("param_envs")
            and not fx.get("wet_env")
            and not fx.get("byp_env")
            and fx.get("name")
        ]
    seen_b = {
        (int(o["track"]), str(o.get("fx", "")).lower())
        for o in strip_ops
        if o.get("op") == "set_fx_bypass"
    }
    director_ops = strip_ops + [
        o
        for o in director_ops
        if not (
            o.get("op") == "set_fx_bypass"
            and (
                (int(o["track"]), str(o.get("fx", "")).lower()) in seen_b
                or (cfg.raw_strip and str(o.get("fx", "")).startswith("#"))
            )
        )
    ]
    g_stripped = bg.clone()
    if strip_ops:
        _safe_apply_ops(g_stripped, strip_ops)
    g_work = bg.clone()
    if director_ops:
        _safe_apply_ops(g_work, director_ops)

    if cfg.dry_run:
        du = _lazy("dsp_utils")
        arrs = [
            _load_stereo_stem(Path(it["stem"]), int(sess.sr), max_samples=int(sess.sr * 2.0))
            for it in leaves
        ]
        min_n = min(a.shape[1] for a in arrs)
        nodes: dict[int, dict[str, Any]] = {int(it["orig"]): dict(it) for it in leaves}
        arr_by_orig = {int(it["orig"]): a[:, :min_n] for it, a in zip(leaves, arrs, strict=False)}
        for leaf in leaves:
            cur, seen = (
                (
                    int(g_work.tracks[leaf["tid"]].get("parent") or 0)
                    if leaf["tid"] in g_work.tracks
                    else 0
                ),
                set(),
            )
            while cur and cur not in seen and cur in g_work.tracks:
                seen.add(cur)
                tr_p = g_work.tracks[cur]
                if tr_p.get("muted"):
                    break
                if (po := tid2orig.get(cur)) is not None:
                    if po in nodes:
                        nodes[po]["is_bus"], nodes[po]["is_frozen"] = True, False
                    else:
                        fine = str(sess.role_map.get(po, sess.role_map.get(cur, "other")))
                        nodes[po] = {
                            "tid": cur,
                            "orig": po,
                            "name": str(tr_p.get("name") or f"Bus_{po}"),
                            "stem": None,
                            "stem_paths": [],
                            "is_frozen": False,
                            "is_bus": True,
                            "role": fine,
                            "coarse": str(
                                sess.coarse_role_map.get(po, sess.coarse_role_map.get(cur, fine))
                            ),
                            "vol_db": round(
                                20.0 * math.log10(max(float(tr_p.get("vol", 1.0)), 1e-6)), 4
                            ),
                        }
                cur = int(tr_p.get("parent") or 0)
        dry_items = (
            [n for n in nodes.values() if n["is_bus"]]
            + [n for n in nodes.values() if not n["is_bus"]]
        )[:128]
        sel_origs, dry_pmap, dry_children = (
            {int(it["orig"]) for it in dry_items},
            {},
            {int(it["orig"]): [] for it in dry_items},
        )
        for it in dry_items:
            cur, p_found, seen = (
                (
                    int(g_work.tracks[it["tid"]].get("parent") or 0)
                    if it["tid"] in g_work.tracks
                    else 0
                ),
                None,
                {it["tid"]},
            )
            while cur and cur not in seen and cur in g_work.tracks:
                seen.add(cur)
                po = tid2orig.get(cur)
                if po is not None and po in sel_origs and po != it["orig"]:
                    p_found = po
                    break
                cur = int(g_work.tracks[cur].get("parent") or 0)
            dry_pmap[it["orig"]] = it["parent_idx"] = p_found
            if p_found is not None:
                dry_children[p_found].append(it["orig"])
        for it in dry_items:
            if dry_children[it["orig"]]:
                it["is_bus"] = True
        zero_st = np.zeros((2, min_n), dtype=np.float32)
        stems_4d = np.stack(
            [arr_by_orig.get(int(it["orig"]), zero_st) for it in dry_items], axis=0
        )[:, None, :, :]
        lu0, by_role = (
            float(du.measure_lufs(sum(arr_by_orig.values(), zero_st.copy()).T, sr=int(sess.sr))),
            {},
        )
        for it, a in zip(leaves, arrs, strict=False):
            r = it["coarse"]
            by_role[r] = (by_role[r] + a[:, :min_n]) if r in by_role else a[:, :min_n].copy()
        wd = {
            "stems_4d": stems_4d,
            "res_other": None,
            "items": dry_items,
            "parent_map": dry_pmap,
            "pol_allowed": None,
            "has_native_room": False,
            "crop_lufs_0": [lu0],
            "section_lufs_0": [lu0],
            "train_sec_ids": ["dry_00"],
            "strata": ["peak"],
            "orig_ms": None,
            "orig_gtr_rel": None,
            "orig_other_vs_gtr": None,
            "orig_drums_rel": None,
            "orig_bass_rel": None,
            "kick_peaks": None,
            "pre_gain": 1.0,
            "zero_point_parity_db": {},
            "curves_input": by_role,
        }
    else:
        s3b = _lazy("stage3b_polish")
        wd = s3b.extract_hierarchical_bus_windows(
            sess,
            g_work,
            _select_train_sections(sess, n_win=(3 if cfg.mode == "fast" else 14)),
            crop_s=(4.0 if cfg.mode == "fast" else 6.0),
            max_tracks=128,
        )
        if cfg.graph_mode == "4bus" and len(wd["items"]) > 4:
            grp: dict[str, list[int]] = {}
            for i, it in enumerate(wd["items"]):
                if wd["parent_map"].get(it["orig"]) is None:
                    grp.setdefault(
                        it["coarse"] if it["coarse"] in ("drums", "bass", "guitars") else "other",
                        [],
                    ).append(i)
            if len(grp) >= 2:
                ni, nc_arr = [], []
                for rk, idxs in grp.items():
                    bt = sess.bus_tracks.get(rk)
                    orig = int(bt) if bt is not None else int(wd["items"][idxs[0]]["orig"])
                    ni.append(
                        {
                            "name": f"Bus_{rk}",
                            "orig": orig,
                            "role": rk,
                            "coarse": rk,
                            "is_bus": True,
                            "vol_db": float(wd["items"][idxs[0]]["vol_db"]) if bt is None else 0.0,
                            "stem": wd["items"][idxs[0]].get("stem"),
                        }
                    )
                    nc_arr.append(wd["stems_4d"][idxs].sum(axis=0))
                wd.update(
                    {
                        "stems_4d": np.stack(nc_arr, axis=0),
                        "items": ni,
                        "parent_map": {},
                        "pol_allowed": None,
                    }
                )
    items = wd["items"]
    bvols = {
        it["orig"]: round(
            20.0 * math.log10(max(float(g_work.tracks[it["tid"]].get("vol", 1.0)), 1e-6)), 4
        )
        if "tid" in it and it["tid"] in g_work.tracks
        else float(it["vol_db"])
        for it in items
    }
    topo = _lazy("track_topology").TrackTopology.from_stage1(
        g_work,
        sess,
        items,
        wd["stems_4d"],
        sr=int(sess.sr),
        parent_map=wd["parent_map"],
        pol_allowed=wd["pol_allowed"],
        has_native_room=bool(wd["has_native_room"]),
        protected_fx=protected,
    )
    aux_track = next(iter(topo.top_level_aux_candidates()), None)
    _gtr_s = topo.stereo_bus_for("guitar")
    deharsh_tids = (
        [_gtr_s]
        if _gtr_s is not None
        else [
            t.tid
            for t in sorted(
                topo.graph_tracks,
                key=lambda x: (
                    0 if x.is_bus else 1,
                    0 if x.coarse_role in ("guitars", "vocals") else 1,
                ),
            )
            if t.role in _DEHARSH_ROLES or t.coarse_role in ("guitars", "vocals")
        ][:1]
    )
    s0_mod = _lazy("stage0_neutralize_audit")
    neutralize_rep = s0_mod.audit_input_neutralize(inp, src_rpp=sess.src_rpp)
    neutralize_dict = neutralize_rep.to_dict()
    is_neutral_stems = bool(
        inp.is_dir()
        or cfg.raw_strip
        or neutralize_rep.already_neutral
        or "_t3_" in inp.name.lower()
        or "neutral" in inp.name.lower()
    )
    if steering_compiled is not None:
        director_report = {**director_report, "steering": steering_compiled.to_dict()}
    if cfg.out_dir is not None:
        sec_list = [
            {
                "id": str(getattr(sc, "id", f"sec_{i}")),
                "start_s": round(float(getattr(sc, "start_s", 0.0)), 3),
                "dur_s": round(float(getattr(sc, "dur_s", 0.0)), 3),
                "stratum": str(getattr(sc, "stratum", "mid")),
            }
            for i, sc in enumerate(list(sess.all_sections() or ())[:16])
        ]
        _lazy("human_steering").write_run_context(
            cfg.out_dir,
            kind="mix",
            song_name=str(sess.song_name),
            input_path=inp,
            ref_paths=eff_ref_paths,
            ref_stems_dir=(
                steering_compiled.ref_stems_dir if steering_compiled is not None else None
            ),
            mode=cfg.mode,
            target_lufs=ref_meta.ref_lufs_target,
            sr=int(sess.sr),
            duration_s=getattr(sess, "duration_s", None),
            sections=sec_list,
            brief_path=cfg.brief_path,
            steering_path=cfg.steering_path,
            neural_profile=cfg.neural_profile,
        )
    return Stage1Context(
        session=sess,
        items=items,
        stems_4d_stereo=wd["stems_4d"],
        res_other_stereo=wd["res_other"],
        parent_map=wd["parent_map"],
        pol_allowed=wd["pol_allowed"],
        has_native_room=bool(wd["has_native_room"]),
        crop_lufs_0_lufs=list(wd["crop_lufs_0"]),
        section_lufs_0_lufs=list(wd["section_lufs_0"]),
        train_sec_ids=list(wd["train_sec_ids"]),
        strata=list(wd["strata"]),
        orig_ms_db=wd["orig_ms"],
        orig_gtr_rel_db=wd["orig_gtr_rel"],
        orig_other_vs_gtr_db=wd["orig_other_vs_gtr"],
        orig_drums_rel_db=wd["orig_drums_rel"],
        orig_bass_rel_db=wd["orig_bass_rel"],
        kick_peaks=wd["kick_peaks"],
        pre_gain_linear=float(wd["pre_gain"]),
        zero_point_parity_db=dict(wd["zero_point_parity_db"]),
        curves_input=wd["curves_input"],
        base_vols_db=bvols,
        deharsh_tracks=deharsh_tids,
        aux_track=aux_track,
        ref_meta=ref_meta,
        protected_fx=protected,
        director_ops=director_ops,
        director_plan=director_plan,
        director_report=director_report,
        vst_unlock=vst_summary,
        stripped_graph=g_stripped,
        x0_window_cache={},
        song_has_vocals=any(t.family == "vocal" for t in topo.graph_tracks),
        is_raw_multitrack=bool(inp.is_dir()),
        is_neutral_stems=is_neutral_stems,
        neutralize_audit=neutralize_dict,
        topology=topo,
    )
