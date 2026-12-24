"""Command-line entrypoint for ``mix-alchemist``."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from mix_alchemist import __version__


def _cmd_version(_args: argparse.Namespace) -> int:
    print(f"mix-alchemist {__version__}")
    return 0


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


def _cmd_info(_args: argparse.Namespace) -> int:
    jsfx_dir = _resolve_jsfx_dir()
    jsfx_count = len([p for p in jsfx_dir.iterdir() if p.is_file()]) if jsfx_dir.is_dir() else 0
    payload = {
        "name": "mix-alchemist",
        "version": __version__,
        "subpackages": [
            "mix_alchemist.engine",
            "mix_alchemist.audit",
            "mix_alchemist.reaper",
            "reaper_kit",
        ],
        "jsfx_plugins": jsfx_count,
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from mix_alchemist.engine.alchemist_2 import main as engine_main

    argv = [
        "--input",
        str(args.input),
        "--mode",
        str(args.mode),
        "--device",
        str(args.device),
        "--out-dir",
        str(args.out_dir),
    ]
    if args.no_hypernet:
        argv.append("--no-hypernet")
    if args.dry_run:
        argv.append("--dry-run")
    if args.steps is not None:
        argv.extend(["--steps", str(args.steps)])
    if args.song_name:
        argv.extend(["--song-name", str(args.song_name)])
    return int(engine_main(argv) or 0)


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

    run_p = sub.add_parser(
        "run", help="Run the Alchemist 2.0 mixing pipeline on a stem directory or session"
    )
    run_p.add_argument("--input", required=True, help="Input stem folder or project path")
    run_p.add_argument(
        "--mode", default="fast", choices=["fast", "standard", "full"], help="Optimization preset"
    )
    run_p.add_argument("--device", default="auto", help="Compute device: auto, cpu, mps, or cuda")
    run_p.add_argument("--out-dir", required=True, help="Output directory for renders and reports")
    run_p.add_argument(
        "--no-hypernet", action="store_true", help="Disable optional pretrained hypernet warm-start"
    )
    run_p.add_argument(
        "--dry-run", action="store_true", help="Inspect topology without writing renders"
    )
    run_p.add_argument("--steps", type=int, default=None, help="Override optimization step count")
    run_p.add_argument("--song-name", default=None, help="Optional display label for reports")
    run_p.set_defaults(func=_cmd_run)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    if not hasattr(args, "func"):
        ap.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
