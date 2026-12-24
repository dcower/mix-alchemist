"""Alchemist 2.0 unified end-to-end mix orchestrator and CLI (5-stage linear DAG)."""

from __future__ import annotations

import argparse
import inspect
import json
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from mix_alchemist.engine.contracts import (
    Stage1Context,
    Stage3BOutput,
    Stage3Output,
)
from mix_alchemist.engine.pipeline import (
    _DEHARSH_ROLES,
    _FORBIDDEN_JSFX,
    _FX_MUTATION_OPS,
    Alchemist2Config,
    Alchemist2Result,
    _build_compiled_graph,
    _lazy,
    _load_stereo_stem,
    _load_user_pref_vec,
    _make_stratified_minibatch_sampler,
    _measure_metrics_cpu,
    _resample_opt_tensor,
    _resolve_orig,
    _safe_apply_ops,
    _select_checkpoint_steps,
    _select_stratified_window_indices,
    _select_train_sections,
    _stage1_ingest_and_director,
    _stage2_hypernet_warmstart,
    _stage3_asha_soup_optimize,
    _stage3_unified_optimize,
    _stage4_auto_curves,
    _stage5_verify_and_report,
    _stem_win_rms_db,
    _verify_sections_parallel,
    assert_artist_fx_safe,
)


def run_alchemist_2(cfg: Alchemist2Config) -> Alchemist2Result:
    """Execute the complete Alchemist 2.0 5-stage unified DAG."""
    if cfg.neutralize_audit_only:
        s0_mod = _lazy("stage0_neutralize_audit")
        out_dir = Path(cfg.out_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        inp = Path(cfg.input_path).expanduser().resolve()
        rep = s0_mod.audit_input_neutralize(inp, src_rpp=cfg.source_rpp)
        report_path = out_dir / "neutralize_audit.json"
        report_path.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
        return Alchemist2Result(
            song_name=str(cfg.song_name or inp.stem),
            mode=cfg.mode,
            dry_run=True,
            recipe_path="",
            report_path=str(report_path),
            pref_ui_path=None,
            mix_score_v2={"mix_score_v2": 0.0},
            artist_fx_audit={
                "passed": True,
                "op_count": 0,
                "protected_slots": rep.protected_automated_fx_count,
                "violations": [],
            },
            stages=["stage0_neutralize_audit"],
            diagnostics={
                "neutralize_audit": rep.to_dict(),
                "preview_summary": s0_mod.format_neutralize_preview(rep),
            },
        )
    np.random.seed(int(cfg.seed))
    torch.manual_seed(int(cfg.seed))
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    s1: Stage1Context = _stage1_ingest_and_director(cfg)
    timings["stage1_ingest"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter()
    s2 = _stage2_hypernet_warmstart(
        cfg,
        s1.items,
        s1.stems_4d_stereo,
        s1.session.sr,
        ref_paths=(s1.ref_meta.ref_paths or cfg.ref_paths),
    )
    timings["stage2_hypernet"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter()
    s3: Stage3Output = (
        _stage3_asha_soup_optimize if cfg.use_asha_soup else _stage3_unified_optimize
    )(cfg, s1, s2)
    timings["stage3_optimize"] = round(time.perf_counter() - t0, 3)
    t0 = time.perf_counter()
    s4 = _stage4_auto_curves(cfg, s1, s3.recipe_ops, control_field_state=s3.control_field_state)
    timings["stage4_auto_curves"] = round(time.perf_counter() - t0, 3)
    do_s3b = (not cfg.dry_run) and (
        True if cfg.use_stage3b_polish is None else bool(cfg.use_stage3b_polish)
    )
    s3b_out: Stage3BOutput = Stage3BOutput.disabled(s4["ops"])
    if do_s3b and (s3b := _lazy("stage3b_polish", required=False)) is not None:
        t0 = time.perf_counter()
        pe_fn = (
            (
                lambda o: _stage4_auto_curves(
                    cfg, s1, o, traj=s4.get("traj"), control_field_state=s3.control_field_state
                )["parmenv_ops"]
            )
            if (cfg.use_auto_curves and s4.get("traj") is not None)
            else None
        )
        mw = (
            (1 if cfg.mode == "fast" else (3 if cfg.mode == "release" else 2))
            if str(cfg.polish_solver).lower() == "scbo"
            else (4 if cfg.mode == "release" else (1 if cfg.mode == "fast" else 3))
        )
        orig_ms_loud = (
            (
                [v for v, st in zip(s1.orig_ms_db, s1.strata, strict=False) if st != "quiet"]
                or list(s1.orig_ms_db)
            )
            if s1.orig_ms_db is not None
            else None
        )
        eff_s3b_max_ops = _lazy("diff_recipe_compiler").default_max_ops_for_nodes(len(s1.items))
        s3b_kw: dict[str, object] = {}
        if "neural_profile" in inspect.signature(s3b.run_stage3b_polish).parameters:
            s3b_kw["neural_profile"] = str(cfg.neural_profile)
        pol_ops, polish_info = s3b.run_stage3b_polish(
            s4["ops"],
            s4["parmenv_ops"],
            s1.session,
            (s1.ref_meta.ref_paths or cfg.ref_paths),
            ref_orig_graph=s1.stripped_graph,
            target_lufs=s1.ref_meta.ref_lufs_target,
            orig_ms=orig_ms_loud,
            ms_ceil=s1.ref_meta.ref_ms_ceil_db,
            insert_bus_clarity=False,
            master_waves=mw,
            finalist_k=(3 if cfg.mode == "fast" else 5),
            stage_a_windows=(3 if cfg.mode == "fast" else 5),
            seed=int(cfg.seed),
            parmenv_builder=pe_fn,
            max_ops=eff_s3b_max_ops,
            genre_tolerances=s1.ref_meta.adaptive_tolerances,
            ref_profile=s1.ref_meta.ref_profile,
            x0_cache=s1.x0_window_cache,
            polish_solver=cfg.polish_solver,
            subspace_basis=s3.subspace_basis,
            fast_mode=(cfg.mode == "fast"),
            use_fast_shm_neural=True,
            verify_winner_all_sections=(cfg.mode in ("standard", "release")),
            vol_envelopes=s4.get("vol_envelopes", []),
            topology=s1.topology,
            **s3b_kw,
        )
        s3b_out = Stage3BOutput.from_polish_result(pol_ops, polish_info)
        s4 = (
            _stage4_auto_curves(
                cfg,
                s1,
                s3b_out.winner_ops,
                traj=s4.get("traj"),
                control_field_state=s3.control_field_state,
            )
            if cfg.use_auto_curves
            else {**s4, "ops": s3b_out.winner_ops}
        )
        timings["stage3b_polish"] = round(time.perf_counter() - t0, 3)
    return _stage5_verify_and_report(cfg, s1, s2, s3, s4, s3b_out, timings)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="alchemist_2", description="Alchemist 2.0 unified differentiable mix orchestrator."
    )
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="Run the 5-stage Alchemist 2.0 DAG.")
    ig = r.add_mutually_exclusive_group(required=True)
    for f, h in (
        ("--input", "Input frozen .rpp or stem WAV dir."),
        ("--rpp", "Input frozen .rpp session."),
        ("--wav-dir", "Input multi-stem WAV dir."),
    ):
        ig.add_argument(f, type=Path, help=h)
    for flag, kw in (
        ("--out-dir", {"required": True, "type": Path}),
        ("--ref", {"action": "append", "default": [], "type": Path}),
        (
            "--brief",
            {
                "type": Path,
                "default": None,
                "help": "Optional mix_brief.json (alchemist_steering_v1).",
            },
        ),
        (
            "--ref-stems",
            {
                "action": "append",
                "default": [],
                "type": Path,
                "help": "Optional reference stem WAV paths.",
            },
        ),
        (
            "--profile",
            {"dest": "neural_profile", "choices": ("auto", "full", "dsp-only"), "default": "auto"},
        ),
        ("--mode", {"choices": ("fast", "standard", "release"), "default": "standard"}),
        ("--device", {"choices": ("auto", "cpu", "mps"), "default": "auto"}),
        ("--director-plan", {"type": Path, "default": None}),
        ("--no-director", {"action": "store_true"}),
        ("--user-pref", {"type": Path, "default": None}),
        ("--hypernet-ckpt", {"type": Path, "default": None}),
        ("--no-hypernet", {"action": "store_true"}),
        ("--graph-mode", {"choices": ("auto", "full26", "4bus"), "default": "auto"}),
        ("--polish-solver", {"choices": ("scbo", "legacy"), "default": "scbo"}),
        ("--target-lufs", {"type": float, "default": None}),
        ("--export-pref-ui", {"action": "store_true"}),
        ("--refresh-meta-metrics", {"action": "store_true"}),
        ("--raw-strip", {"action": "store_true"}),
        ("--extended-bus-fx", {"action": "store_true"}),
        ("--seed", {"type": int, "default": 42}),
        ("--steps", {"type": int, "default": None}),
        (
            "--polish-steps",
            {
                "type": int,
                "default": None,
                "help": "Override Phase B+C full-batch polish + primal-dual step count directly.",
            },
        ),
        (
            "--lr",
            {
                "type": float,
                "default": 0.065,
                "help": "Base AdamW learning rate for Stage-3 mix optimization.",
            },
        ),
        ("--song-name", {"type": str, "default": None}),
        ("--unlock-vst", {"type": str, "default": None}),
        ("--source-rpp", {"type": Path, "default": None}),
        ("--vst-tracks", {"type": str, "default": None}),
        ("--cab-ir-bank", {"type": Path, "default": None}),
        ("--parent-dir", {"type": Path, "default": None}),
        (
            "--critique",
            {
                "action": "append",
                "default": [],
                "type": str,
                "help": "Repeatable structured mix critique (e.g. 'bass:mids:-1.0').",
            },
        ),
        (
            "--critique-file",
            {
                "type": Path,
                "default": None,
                "help": "Optional JSON file of structured mix critiques.",
            },
        ),
        (
            "--critique-memory",
            {
                "type": Path,
                "default": None,
                "help": "Optional critique_memory.json of bounded recurring human critique priors.",
            },
        ),
        (
            "--neutralize-audit-only",
            {
                "action": "store_true",
                "help": "Run Stage-0 read-only .rpp neutralization audit & exit.",
            },
        ),
        (
            "--skip-stage5-audit",
            {
                "action": "store_true",
                "help": "Skip redundant Stage-5 Int-6/Audiobox/rating_v2 audits when rendering final WAV.",
            },
        ),
        (
            "--multi-start-asha",
            {
                "dest": "use_asha_soup",
                "action": "store_true",
                "default": False,
                "help": "Enable T2-5 4-start 2-rung ASHA + safe physical-space greedy model souping.",
            },
        ),
        ("--dry-run", {"action": "store_true"}),
    ):
        r.add_argument(flag, **kw)
    for nm, dest in (
        ("auto-curves", "use_auto_curves"),
        ("control-field", "use_neural_control_field"),
        ("fdn", "use_fdn"),
        ("deharsh", "use_deharsh"),
        ("unmask", "use_unmask"),
    ):
        r.add_argument(f"--no-{nm}", dest=dest, action="store_false", default=True)
        r.add_argument(f"--use-{nm}", dest=dest, action="store_true")
    for fl, dest in (("stage3b-polish", "use_stage3b_polish"), ("render-final", "render_final")):
        r.add_argument(f"--{fl}", dest=dest, action="store_true", default=None)
        r.add_argument(f"--no-{fl}", dest=dest, action="store_false")
    _lazy("mix_explorer").add_explore_subparser(sub)
    _lazy("mix_grafter").add_graft_subparser(sub)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    ns = build_parser().parse_args(argv)
    if ns.command == "explore":
        return int(_lazy("mix_explorer").run_explore_cli(ns))
    if ns.command == "graft":
        return int(_lazy("mix_grafter").run_graft_cli(ns))
    if ns.command != "run":
        return 2
    vts = (
        tuple(int(t.strip()) for t in str(ns.vst_tracks).split(",") if t.strip())
        if ns.vst_tracks
        else ()
    )
    res = run_alchemist_2(
        Alchemist2Config(
            input_path=(ns.input or ns.rpp or ns.wav_dir),
            out_dir=ns.out_dir,
            ref_paths=tuple(ns.ref),
            mode=ns.mode,
            device=ns.device,
            director_plan_path=ns.director_plan,
            no_director=bool(ns.no_director),
            user_pref_path=ns.user_pref,
            hypernet_ckpt=ns.hypernet_ckpt,
            use_hypernet=not ns.no_hypernet,
            use_auto_curves=bool(ns.use_auto_curves),
            use_neural_control_field=bool(ns.use_neural_control_field),
            use_fdn=bool(ns.use_fdn),
            use_deharsh=bool(ns.use_deharsh),
            use_unmask=bool(ns.use_unmask),
            graph_mode=ns.graph_mode,
            use_stage3b_polish=ns.use_stage3b_polish,
            polish_solver=ns.polish_solver,
            extended_bus_fx=bool(ns.extended_bus_fx),
            target_lufs=ns.target_lufs,
            render_final=ns.render_final,
            export_pref_ui=bool(ns.export_pref_ui),
            refresh_meta_metrics=bool(ns.refresh_meta_metrics),
            dry_run=bool(ns.dry_run),
            raw_strip=bool(ns.raw_strip),
            seed=int(ns.seed),
            steps=(int(ns.steps) if ns.steps is not None else None),
            polish_steps=(int(ns.polish_steps) if ns.polish_steps is not None else None),
            lr=float(ns.lr),
            song_name=ns.song_name,
            unlock_vst=ns.unlock_vst,
            source_rpp=ns.source_rpp,
            vst_tracks=vts,
            parent_dir=ns.parent_dir,
            cab_ir_bank=ns.cab_ir_bank,
            critiques=tuple(ns.critique or ()),
            critique_file=ns.critique_file,
            critique_memory_path=ns.critique_memory,
            brief_path=ns.brief,
            ref_stem_paths=tuple(ns.ref_stems or ()),
            neural_profile=str(ns.neural_profile),
            neutralize_audit_only=bool(ns.neutralize_audit_only),
            skip_stage5_audit=bool(ns.skip_stage5_audit),
            use_asha_soup=bool(ns.use_asha_soup),
        )
    )
    if ns.neutralize_audit_only:
        print(res.diagnostics.get("preview_summary", f"Stage-0 audit written to {res.report_path}"))
        return 0
    print(
        f"Alchemist 2.0 [{res.mode}{' dry-run' if res.dry_run else ''}] {res.song_name}: MixScore_v2={float(res.mix_score_v2.get('mix_score_v2', 0.0)):.2f}"
    )
    print(
        f"  recipe: {res.recipe_path} | report: {res.report_path} | artist_fx_safe: {res.artist_fx_audit['passed']} | stages: {len(res.stages)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = [
    "_DEHARSH_ROLES",
    "_FORBIDDEN_JSFX",
    "_FX_MUTATION_OPS",
    "Alchemist2Config",
    "Alchemist2Result",
    "_build_compiled_graph",
    "_lazy",
    "_load_stereo_stem",
    "_load_user_pref_vec",
    "_make_stratified_minibatch_sampler",
    "_measure_metrics_cpu",
    "_resample_opt_tensor",
    "_resolve_orig",
    "_safe_apply_ops",
    "_select_checkpoint_steps",
    "_select_stratified_window_indices",
    "_select_train_sections",
    "_stage1_ingest_and_director",
    "_stage2_hypernet_warmstart",
    "_stage3_asha_soup_optimize",
    "_stage3_unified_optimize",
    "_stage4_auto_curves",
    "_stage5_verify_and_report",
    "_stem_win_rms_db",
    "_verify_sections_parallel",
    "assert_artist_fx_safe",
    "build_parser",
    "main",
    "run_alchemist_2",
]
