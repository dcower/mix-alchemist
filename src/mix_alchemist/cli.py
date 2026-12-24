"""Flagship command-line entrypoint for ``mix-alchemist``.

All heavy subcommands use lazy imports so ``--help`` stays instant (< 100 ms).
Exit codes: ``0`` success, ``2`` usage/validation error, ``3`` missing neural runtime.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mix_alchemist import __version__

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_NEURAL_UNAVAILABLE = 3


def _resolve_jsfx_dir() -> Path:
    here = Path(__file__).resolve()
    for candidate in (
        here.parents[2] / "jsfx" / "alchemist",
        here.parents[1] / "jsfx" / "alchemist",
        here.parent / "jsfx" / "alchemist",
        Path.cwd() / "jsfx" / "alchemist",
    ):
        if candidate.is_dir():
            return candidate
    return here.parents[2] / "jsfx" / "alchemist"


def _err(msg: str, code: int = EXIT_USAGE) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return code


def _is_neural_unavailable(exc: BaseException) -> bool:
    return type(exc).__name__ == "NeuralWorkerUnavailableError"


def _cmd_version(_args: argparse.Namespace) -> int:
    print(f"mix-alchemist {__version__}")
    return EXIT_OK


def _cmd_info(_args: argparse.Namespace) -> int:
    jsfx_dir = _resolve_jsfx_dir()
    jsfx_count = len([p for p in jsfx_dir.iterdir() if p.is_file()]) if jsfx_dir.is_dir() else 0
    payload = {
        "name": "mix-alchemist",
        "version": __version__,
        "subpackages": [
            "mix_alchemist.engine",
            "mix_alchemist.audit",
            "mix_alchemist.reporting",
            "mix_alchemist.reaper",
            "mix_alchemist.studio",
            "reaper_kit",
        ],
        "jsfx_plugins": jsfx_count,
        "neural_extras_installed": importlib.util.find_spec("audiobox_aesthetics") is not None,
    }
    print(json.dumps(payload, indent=2))
    return EXIT_OK


def _cmd_brief(args: argparse.Namespace) -> int:
    try:
        from mix_alchemist.engine import human_steering as hs
    except ImportError as exc:
        return _err(f"Steering module unavailable: {exc}", EXIT_USAGE)

    if args.init:
        out_path = Path(args.out or "mix_brief.json")
        doc = hs.default_steering_preset(preset=args.preset, kind="brief")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"ok": True, "path": str(out_path), "preset": args.preset}))
        return EXIT_OK

    target = args.validate or args.explain
    if not target:
        return _err("Provide one of --init, --validate <path>, or --explain <path>.", EXIT_USAGE)
    path = Path(target)
    if not path.is_file():
        return _err(f"Brief file not found: {path}", EXIT_USAGE)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        validated = hs.validate_steering(doc)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return _err(str(exc), EXIT_USAGE)

    if args.validate:
        print(json.dumps({"ok": True, "path": str(path), "kind": validated.get("kind", "brief")}))
        return EXIT_OK

    compiled = hs.compile_steering(validated)
    if args.json:
        print(
            json.dumps(compiled.to_dict() if hasattr(compiled, "to_dict") else compiled, indent=2)
        )
    elif hasattr(hs, "format_steering_explanation"):
        print(hs.format_steering_explanation(compiled))
    else:
        print(
            json.dumps(compiled.to_dict() if hasattr(compiled, "to_dict") else compiled, indent=2)
        )
    return EXIT_OK


def _append_flag_if_supported(
    argv: list[str], flag: str, value: Any, *, is_bool: bool = False
) -> None:
    if value is None or (is_bool and not value):
        return
    if is_bool:
        argv.append(flag)
    else:
        argv.extend([flag, str(value)])


def _run_studio_export(out_dir: Path, *, enabled: bool) -> int:
    if not enabled:
        return EXIT_OK
    try:
        from mix_alchemist.studio.stem_export import ensure_studio_pack
    except ImportError as exc:
        return _err(f"Studio exporter unavailable: {exc}", EXIT_USAGE)
    ensure_studio_pack(out_dir, refresh=False)
    return EXIT_OK


def _cmd_mix(args: argparse.Namespace) -> int:
    from mix_alchemist.engine.alchemist_2 import main as engine_main

    mode = "release" if args.mode == "full" else str(args.mode)
    argv = [
        "run",
        "--input",
        str(args.input),
        "--mode",
        mode,
        "--device",
        str(args.device),
        "--out-dir",
        str(args.out_dir),
    ]
    _append_flag_if_supported(argv, "--no-hypernet", args.no_hypernet, is_bool=True)
    _append_flag_if_supported(argv, "--dry-run", args.dry_run, is_bool=True)
    _append_flag_if_supported(argv, "--steps", args.steps)
    _append_flag_if_supported(argv, "--song-name", args.song_name)
    _append_flag_if_supported(argv, "--target-lufs", args.target_lufs)
    _append_flag_if_supported(argv, "--seed", args.seed)
    for ref_p in args.ref or ():
        argv.extend(["--ref", str(ref_p)])
    _append_flag_if_supported(argv, "--brief", args.brief)
    _append_flag_if_supported(argv, "--ref-stems", args.ref_stems)
    _append_flag_if_supported(argv, "--profile", args.profile)

    try:
        rc = int(engine_main(argv) or 0)
    except Exception as exc:
        if _is_neural_unavailable(exc):
            return _err(str(exc), EXIT_NEURAL_UNAVAILABLE)
        raise
    if rc == 0 and args.studio_stems:
        return _run_studio_export(Path(args.out_dir), enabled=True)
    return rc


def _cmd_explore(args: argparse.Namespace) -> int:
    from mix_alchemist.engine.alchemist_2 import main as engine_main

    argv = [
        "explore",
        "--input",
        str(args.input),
        "--out-dir",
        str(args.out_dir),
        "--mode",
        str(args.mode),
        "--device",
        str(args.device),
    ]
    for ref_p in args.ref or ():
        argv.extend(["--ref", str(ref_p)])
    _append_flag_if_supported(argv, "--directions", args.directions)
    _append_flag_if_supported(argv, "--brief", args.brief)
    _append_flag_if_supported(argv, "--ref-stems", args.ref_stems)
    _append_flag_if_supported(argv, "--profile", args.profile)
    _append_flag_if_supported(argv, "--no-hypernet", args.no_hypernet, is_bool=True)
    _append_flag_if_supported(argv, "--dry-run", args.dry_run, is_bool=True)
    _append_flag_if_supported(argv, "--steps", args.steps)
    _append_flag_if_supported(argv, "--song-name", args.song_name)
    _append_flag_if_supported(argv, "--target-lufs", args.target_lufs)
    _append_flag_if_supported(argv, "--seed", args.seed)

    try:
        rc = int(engine_main(argv) or 0)
    except Exception as exc:
        if _is_neural_unavailable(exc):
            return _err(str(exc), EXIT_NEURAL_UNAVAILABLE)
        raise
    if rc == 0 and args.studio_stems:
        return _run_studio_export(Path(args.out_dir), enabled=True)
    return rc


def _cmd_studio(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).expanduser()
    if not run_dir.is_dir():
        return _err(f"Run directory not found: {run_dir}", EXIT_USAGE)
    try:
        from mix_alchemist.studio.server import run_studio_server
    except ImportError as exc:
        return _err(f"Studio module unavailable: {exc}", EXIT_USAGE)

    return int(
        run_studio_server(
            run_dir,
            host=str(args.host),
            port=int(args.port),
            open_browser=not bool(args.no_browser),
            refresh_stems=bool(args.refresh_stems),
        )
        or EXIT_OK
    )


def _cmd_iterate(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).expanduser()
    steering_path = Path(args.steering).expanduser()
    if not run_dir.is_dir():
        return _err(f"Run directory not found: {run_dir}", EXIT_USAGE)
    if not steering_path.is_file():
        return _err(f"Steering file not found: {steering_path}", EXIT_USAGE)
    try:
        from mix_alchemist.engine.mix_iterator import run_iterate
    except ImportError as exc:
        return _err(f"Iterator module unavailable: {exc}", EXIT_USAGE)

    try:
        res = run_iterate(
            run_dir,
            steering_path,
            Path(args.out).expanduser(),
            harmonize_steps=int(args.harmonize_steps),
            lam_anchor=float(args.lam_anchor),
            use_stage3b=bool(args.stage3b),
            neural_profile=str(args.profile),
            export_studio_stems=bool(args.studio_stems),
            device=str(args.device),
        )
    except Exception as exc:
        if _is_neural_unavailable(exc):
            return _err(str(exc), EXIT_NEURAL_UNAVAILABLE)
        raise

    out_dir = Path(args.out).expanduser()
    if args.json:
        print(json.dumps(res.to_dict() if hasattr(res, "to_dict") else res, indent=2, default=str))
    else:
        print(f"mix-alchemist iterate complete -> {out_dir}")
    return EXIT_OK


def _cmd_inspect_run(args: argparse.Namespace) -> int:
    from mix_alchemist.reporting.inspect_run import (
        format_digest_human,
        format_digest_json,
        inspect_run_dir,
    )

    run_dir = Path(args.run_dir).expanduser()
    if not run_dir.exists():
        return _err(f"Run directory not found: {run_dir}", EXIT_USAGE)
    digest = inspect_run_dir(run_dir, max_bytes=int(args.max_bytes))
    if args.json:
        print(format_digest_json(digest, max_bytes=int(args.max_bytes)))
    else:
        print(format_digest_human(digest))
    return EXIT_OK


def _cmd_neural(args: argparse.Namespace) -> int:
    from mix_alchemist.audit import neural_client as nc

    action = str(args.neural_action)
    if action == "status":
        health = nc.health_check(timeout=1.5)
        payload: dict[str, Any] = {
            "running": health is not None,
            "socket": nc.DEFAULT_SOCKET,
            "neural_extras_installed": nc.has_neural_extras(),
            "health": health,
        }
        if args.json:
            print(json.dumps(payload))
        elif health is not None:
            print(
                f"neural worker: RUNNING pid={health.get('pid')} device={health.get('device')} "
                f"mock={health.get('mock')} socket={nc.DEFAULT_SOCKET}"
            )
        else:
            extras = "installed" if payload["neural_extras_installed"] else "not installed"
            print(f"neural worker: STOPPED (extras {extras}) socket={nc.DEFAULT_SOCKET}")
        return EXIT_OK

    if action == "start":
        ok = nc.ensure_daemon_running(
            idle_timeout_s=float(args.idle_timeout_s),
            device=str(args.device),
            mock=bool(args.mock),
        )
        if not ok:
            return _err(
                "Failed to start neural worker. Check logs next to "
                f"{nc.DEFAULT_SOCKET} or install 'mix-alchemist[neural]'.",
                EXIT_NEURAL_UNAVAILABLE,
            )
        print(json.dumps({"ok": True, "socket": nc.DEFAULT_SOCKET, "health": nc.health_check()}))
        return EXIT_OK

    if action == "stop":
        stopped = nc.shutdown_daemon()
        if args.json:
            print(json.dumps({"stopped": stopped, "socket": nc.DEFAULT_SOCKET}))
        else:
            print("neural worker: STOPPED" if stopped else "neural worker: not running")
        return EXIT_OK

    return _err(f"Unknown neural action: {action}", EXIT_USAGE)


def _add_common_mix_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--input", required=True, help="Input stem folder or project path")
    p.add_argument("--out-dir", required=True, help="Output directory for renders and reports")
    p.add_argument("--brief", default=None, help="Optional upfront mix_brief.json")
    p.add_argument("--ref", action="append", default=[], help="Optional reference WAV (repeatable)")
    p.add_argument("--ref-stems", default=None, help="Optional directory of reference stems")
    p.add_argument(
        "--profile",
        default="auto",
        choices=("auto", "full", "dsp-only"),
        help="Neural scoring profile",
    )
    p.add_argument("--device", default="auto", help="Compute device: auto, cpu, mps, or cuda")
    p.add_argument(
        "--no-hypernet", action="store_true", help="Disable optional pretrained hypernet warm-start"
    )
    p.add_argument(
        "--dry-run", action="store_true", help="Inspect topology without writing renders"
    )
    p.add_argument("--steps", type=int, default=None, help="Override optimization step count")
    p.add_argument("--song-name", default=None, help="Optional display label for reports")
    p.add_argument(
        "--target-lufs", type=float, default=None, help="Optional target loudness (LUFS)"
    )
    p.add_argument("--seed", type=int, default=None, help="Optional RNG seed")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="mix-alchemist",
        description="Differentiable multitrack mixing and mastering engine for REAPER projects.",
    )
    ap.add_argument("--version", action="version", version=f"mix-alchemist {__version__}")
    sub = ap.add_subparsers(dest="command")

    sub.add_parser("version", help="Print package version").set_defaults(func=_cmd_version)
    sub.add_parser("info", help="Print package and bundled JSFX summary").set_defaults(
        func=_cmd_info
    )

    brief_p = sub.add_parser("brief", help="Initialize, validate, or explain a mix brief")
    brief_p.add_argument("--init", action="store_true", help="Write a starter mix_brief.json")
    brief_p.add_argument("--out", default=None, help="Output path for --init")
    brief_p.add_argument(
        "--preset",
        default="neutral",
        choices=("neutral", "rock", "metal", "electronic", "acoustic"),
        help="Starter preset for --init",
    )
    brief_p.add_argument("--validate", default=None, help="Validate a steering/brief JSON file")
    brief_p.add_argument("--explain", default=None, help="Explain compiled deterministic priors")
    brief_p.add_argument("--json", action="store_true", help="Emit JSON output")
    brief_p.set_defaults(func=_cmd_brief)

    mix_p = sub.add_parser(
        "mix",
        aliases=["run"],
        help="Run the Alchemist 2.0 mixing pipeline on a stem directory or session",
    )
    _add_common_mix_args(mix_p)
    mix_p.add_argument(
        "--mode",
        default="fast",
        choices=("fast", "standard", "release", "full"),
        help="Optimization preset",
    )
    mix_p.add_argument(
        "--studio-stems",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Export 5-bus studio_pack stems after mixing",
    )
    mix_p.set_defaults(func=_cmd_mix)

    exp_p = sub.add_parser("explore", help="Explore contrasting mix directions sharing Stage 1+2")
    _add_common_mix_args(exp_p)
    exp_p.add_argument(
        "--mode", default="fast", choices=("fast", "standard", "release"), help="Preset"
    )
    exp_p.add_argument("--directions", default=None, help="Comma-separated direction names")
    exp_p.add_argument(
        "--studio-stems",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export 5-bus studio_pack stems (default on)",
    )
    exp_p.set_defaults(func=_cmd_explore)

    st_p = sub.add_parser("studio", help="Launch local interactive 5-bus Mixing Studio UI")
    st_p.add_argument("run_dir", help="Path to a mix/explore/iterate run directory")
    st_p.add_argument("--port", type=int, default=8770, help="Local HTTP port")
    st_p.add_argument("--host", default="127.0.0.1", help="Bind address")
    st_p.add_argument("--no-browser", action="store_true", help="Do not open a browser window")
    st_p.add_argument("--refresh-stems", action="store_true", help="Force rebuild of studio_pack/")
    st_p.set_defaults(func=_cmd_studio)

    it_p = sub.add_parser("iterate", help="Apply human_steering.json and harmonize a new run")
    it_p.add_argument("run_dir", help="Source run directory containing run_context.json")
    it_p.add_argument("--steering", required=True, help="Path to human_steering.json")
    it_p.add_argument("--out", required=True, help="Output directory for next iteration")
    it_p.add_argument("--harmonize-steps", type=int, default=24, help="Harmonize step count")
    it_p.add_argument("--lam-anchor", type=float, default=3.0, help="Anchor regularization")
    it_p.add_argument(
        "--stage3b",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Stage-3B polish pass",
    )
    it_p.add_argument(
        "--profile",
        default="auto",
        choices=("auto", "full", "dsp-only"),
        help="Neural scoring profile",
    )
    it_p.add_argument("--device", default="auto", help="Compute device: auto, cpu, mps, or cuda")
    it_p.add_argument(
        "--studio-stems",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Refresh studio_pack stems for the new run",
    )
    it_p.add_argument("--json", action="store_true", help="Emit JSON result summary")
    it_p.set_defaults(func=_cmd_iterate)

    ir_p = sub.add_parser("inspect-run", help="Emit a compact <= 2 KB digest for a run directory")
    ir_p.add_argument("run_dir", help="Run directory to inspect")
    ir_p.add_argument("--json", action="store_true", help="Emit compact JSON digest")
    ir_p.add_argument("--max-bytes", type=int, default=2048, help="Maximum UTF-8 JSON bytes")
    ir_p.set_defaults(func=_cmd_inspect_run)

    n_p = sub.add_parser("neural", help="Inspect or control the bundled neural worker")
    n_sub = n_p.add_subparsers(dest="neural_action", required=True)
    ns_p = n_sub.add_parser("status", help="Show neural worker status")
    ns_p.add_argument("--json", action="store_true", help="Emit JSON output")
    nst_p = n_sub.add_parser("start", help="Start the bundled neural worker")
    nst_p.add_argument("--device", default="auto", help="Compute device")
    nst_p.add_argument("--idle-timeout-s", type=float, default=900.0, help="Idle auto-exit seconds")
    nst_p.add_argument("--mock", action="store_true", help="Start in deterministic mock mode")
    nsp_p = n_sub.add_parser("stop", help="Stop a running neural worker")
    nsp_p.add_argument("--json", action="store_true", help="Emit JSON output")
    n_p.set_defaults(func=_cmd_neural)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    if not hasattr(args, "func"):
        ap.print_help()
        return EXIT_OK
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
