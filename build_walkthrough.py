#!/usr/bin/env python3
"""
Data-driven builder for the public GitHub Pages Mix & Master Walkthrough.

Usage:
    uv run build_walkthrough.py
    uv run build_walkthrough.py --sync-from /Users/dcower/musicmix/iterations

Workflow to add a new iteration (e.g., v9):
    1. Export metrics_v9.json and clips/v9_*.mp3 (NEVER reference audio or .wav/.flac!).
    2. Append a new entry to "iterations" in walkthrough_data.json.
    3. Run `uv run build_walkthrough.py` (or `--sync-from <iterations_dir>`).
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_DIR = Path(__file__).resolve().parent
DATA_PATH = REPO_DIR / "walkthrough_data.json"
TEMPLATE_PATH = REPO_DIR / "walkthrough_template.html"
ALL_METRICS_PATH = REPO_DIR / "all_metrics.json"
INDEX_OUT = REPO_DIR / "index.html"
CLIPS_DIR = REPO_DIR / "clips"

DATA_PLACEHOLDER = "/*__DATA__*/{}"
THEME_PLACEHOLDER = "<!--__STANDALONE_THEME__-->"
SAFE_CLIP_RE = re.compile(r"^(orig|v\d+)_\d{4}\.mp3$")

STANDALONE_THEME_CSS = """  <style>
    :root {
      --background: #0d0f14;
      --content: #13161f;
      --card: #181c27;
      --border: #282e3f;
      --foreground: #e8ecf4;
      --muted-foreground: #94a0b8;
      --primary: #3b82f6;
      --primary-foreground: #ffffff;
      --secondary: #1f2636;
      --secondary-foreground: #e8ecf4;
      --success: #22c55e;
      --warning: #f59e0b;
      --error: #ef4444;
      --chart-1: #3b82f6;
      --chart-2: #22c55e;
      --chart-3: #f59e0b;
      --chart-4: #a855f7;
      --chart-5: #06b6d4;
      --chart-6: #ec4899;
    }
    body { font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif; }
  </style>"""


def verify_repo_safety() -> None:
    """Guard against accidentally committing copyrighted reference audio or huge WAV/FLAC masters."""
    forbidden: list[Path] = []
    for p in REPO_DIR.rglob("*"):
        if ".git" in p.parts or not p.is_file():
            continue
        low = p.name.lower()
        if "pneuma" in low or low.endswith((".wav", ".flac", ".aiff", ".aif")):
            forbidden.append(p)
    if forbidden:
        listed = ", ".join(str(p.relative_to(REPO_DIR)) for p in forbidden)
        raise RuntimeError(f"Blocked forbidden audio file(s) in repo: {listed}")


def sync_from_iterations(src_dir: Path) -> None:
    """Copy ONLY safe metrics JSONs and own-song MP3 clips from a local iterations directory."""
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source iterations directory not found: {src_dir}")

    copied_metrics = 0
    for m_path in sorted(src_dir.glob("metrics_*.json")):
        shutil.copy2(m_path, REPO_DIR / m_path.name)
        copied_metrics += 1

    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    src_clips = src_dir / "clips"
    copied_clips = 0
    if src_clips.is_dir():
        for clip_path in sorted(src_clips.glob("*.mp3")):
            if SAFE_CLIP_RE.match(clip_path.name):
                shutil.copy2(clip_path, CLIPS_DIR / clip_path.name)
                copied_clips += 1

    print(f"Synced {copied_metrics} metrics JSONs and {copied_clips} safe MP3 clips from {src_dir}")


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def discover_available_clips(iter_id: str, clip_tags: list[str]) -> list[str]:
    if not CLIPS_DIR.is_dir():
        return []
    return [tag for tag in clip_tags if (CLIPS_DIR / f"{iter_id}_{tag}.mp3").is_file()]


def extract_kpis(m: dict[str, Any]) -> dict[str, Any]:
    return {
        "lufs": m.get("integrated_lufs"),
        "maxSt": m.get("max_st_lufs"),
        "p90St": m.get("p90_st_lufs"),
        "lra": m.get("lra_lu"),
        "tp": m.get("true_peak_dbtp"),
        "crest": m.get("median_1s_crest_db"),
        "corr": m.get("correlation"),
        "specRmse": m.get("spec_rmse_40_12k_db"),
        "sterRmse": m.get("stereo_rmse_400_6k_db"),
    }


def resolve_section_lufs(
    section_map: dict[str, float] | None,
    metrics_key: str | None,
    fallback_idx: int,
) -> float | None:
    if not section_map:
        return None
    if metrics_key and metrics_key in section_map:
        return section_map[metrics_key]
    values = list(section_map.values())
    if 0 <= fallback_idx < len(values):
        return values[fallback_idx]
    return None


def build() -> None:
    verify_repo_safety()

    raw_data = load_json(DATA_PATH)
    meta = dict(raw_data.get("meta", {}))
    raw_iterations = raw_data.get("iterations", [])
    if not raw_iterations:
        raise ValueError("walkthrough_data.json must define at least one iteration.")

    # Sanitize clips so no copyrighted reference audio filenames can ever be emitted
    clips = [{k: v for k, v in c.items() if "pneuma" not in k.lower()} for c in raw_data.get("clips", [])]
    clip_tags = [c["tag"] for c in clips]

    all_metrics: dict[str, Any] = {}
    merged_iterations: list[dict[str, Any]] = []
    spectra: dict[str, Any] = {}

    freqs: list[float] | None = None
    ref_tot: list[float] | None = None
    ref_sm: list[float] | None = None

    for it in raw_iterations:
        iter_id = it["id"]
        metrics_file = it.get("metrics_file") or f"metrics_{iter_id}.json"
        m = load_json(REPO_DIR / metrics_file)
        all_metrics[iter_id] = m

        if freqs is None:
            freqs = m["freqs"]
            ref_tot = m["ref_tot"]
            ref_sm = m["ref_sm"]
        else:
            if len(m["freqs"]) != len(freqs):
                raise ValueError(
                    f"Frequency bin count mismatch in {metrics_file}: "
                    f"{len(m['freqs'])} vs {len(freqs)}"
                )

        merged_it = dict(it)
        merged_it["kpis"] = extract_kpis(m)
        merged_it["available_clips"] = discover_available_clips(iter_id, clip_tags)
        if "translation_audit" in m:
            merged_it["translation_audit"] = m["translation_audit"]
        if "section_lufs" in m:
            merged_it["section_lufs"] = m["section_lufs"]
        if "neural_scores" in m or "neural_scores" in it:
            merged_ns = dict(m.get("neural_scores", {}))
            merged_ns.update(it.get("neural_scores", {}))
            merged_it["neural_scores"] = merged_ns
        merged_iterations.append(merged_it)

    # Compute Track ReplayGain (matched to min integrated LUFS - 0.5 dB so gain <= 1.0 everywhere)
    lufs_vals = [
        it["kpis"]["lufs"]
        for it in merged_iterations
        if it.get("kpis", {}).get("lufs") is not None
    ]
    rg_ref_lufs = round(min(lufs_vals) - 0.5, 2) if lufs_vals else -10.5
    meta["replaygain"] = {
        "enabled_default": True,
        "mode": "track",
        "ref_lufs": rg_ref_lufs,
    }
    for it in merged_iterations:
        lufs = it.get("kpis", {}).get("lufs")
        gain_db = round(rg_ref_lufs - lufs, 2) if lufs is not None else 0.0
        linear_gain = round(min(1.0, max(0.05, 10.0 ** (gain_db / 20.0))), 4)
        it["replaygain"] = {
            "track_gain_db": gain_db,
            "linear_gain": linear_gain,
            "ref_lufs": rg_ref_lufs,
        }

    # Assemble spectra dictionary (Reference metrics curve first, then every iteration in order)
    ref_id = meta.get("reference_id", "ref_target")
    spectra[ref_id] = {
        "label": meta.get("reference_label", "Reference Target (metrics only)"),
        "shortLabel": meta.get("reference_short", "Ref Target"),
        "colorVar": "--foreground",
        "dashed": True,
        "defaultVisible": True,
        "tot": ref_tot or [],
        "sm": ref_sm or [],
    }
    for merged_it in merged_iterations:
        iter_id = merged_it["id"]
        m = all_metrics[iter_id]
        spectra[iter_id] = {
            "label": merged_it.get("spectrum_label") or merged_it["title"],
            "shortLabel": merged_it["short"],
            "colorVar": merged_it.get("colorVar", "--chart-1"),
            "dashed": False,
            "defaultVisible": bool(merged_it.get("defaultVisible", False)),
            "tot": m["cur_tot"],
            "sm": m["cur_sm"],
        }

    # Resolve default/final iteration
    default_iter_id = meta.get("default_iteration")
    if not default_iter_id or default_iter_id == "auto" or default_iter_id not in all_metrics:
        default_iter_id = merged_iterations[-1]["id"]
    meta["default_iteration"] = default_iter_id

    baseline_id = merged_iterations[0]["id"]
    orig_sec_lufs = all_metrics.get(baseline_id, {}).get("section_lufs")

    final_sec_lufs = all_metrics.get(default_iter_id, {}).get("section_lufs")
    if not final_sec_lufs:
        for merged_it in reversed(merged_iterations):
            if merged_it.get("section_lufs"):
                final_sec_lufs = merged_it["section_lufs"]
                break

    merged_sections: list[dict[str, Any]] = []
    for idx, sec in enumerate(raw_data.get("sections", [])):
        s = dict(sec)
        mkey = s.get("metrics_key")
        s["origLufs"] = resolve_section_lufs(orig_sec_lufs, mkey, idx)
        s["finalLufs"] = resolve_section_lufs(final_sec_lufs, mkey, idx)
        merged_sections.append(s)

    payload = {
        "meta": meta,
        "freqs": freqs or [],
        "spectra": spectra,
        "iterations": merged_iterations,
        "spectral_notes": raw_data.get("spectral_notes", []),
        "sections": merged_sections,
        "auto_lanes": raw_data.get("auto_lanes", []),
        "clips": clips,
        "architecture_cards": raw_data.get("architecture_cards", []),
    }

    with ALL_METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
        f.write("\n")

    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    if DATA_PLACEHOLDER not in template:
        raise ValueError(f"Template missing data placeholder: {DATA_PLACEHOLDER}")
    if THEME_PLACEHOLDER not in template:
        raise ValueError(f"Template missing theme placeholder: {THEME_PLACEHOLDER}")

    page_title = html.escape(meta.get("page_title", "Mix & Master Walkthrough"))
    template_titled = template.replace(
        "<title>Mix &amp; Master Walkthrough</title>",
        f"<title>{page_title}</title>",
        1,
    )
    json_blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    base_html = template_titled.replace(DATA_PLACEHOLDER, json_blob, 1)

    index_html = base_html.replace(THEME_PLACEHOLDER, STANDALONE_THEME_CSS, 1)
    INDEX_OUT.write_text(index_html, encoding="utf-8")

    final_m = all_metrics[default_iter_id]
    audit = final_m.get("translation_audit", {})
    print("Built public GitHub Pages walkthrough successfully!")
    print(f"  Iterations merged ({len(merged_iterations)}): {', '.join(it['id'] for it in merged_iterations)}")
    print(
        f"  Active / Default:  {default_iter_id} | SpecRMSE={final_m['spec_rmse_40_12k_db']:.2f} dB | "
        f"IntLUFS={final_m['integrated_lufs']:.2f} | Crest={final_m['median_1s_crest_db']:.2f} dB | "
        f"Corr={final_m['correlation']:.3f}"
    )
    if audit:
        print(
            f"  Translation Audit: Mono Sum Drop={audit.get('mono_sum_drop_db')} dB | "
            f"Small-Spkr 300-3k Drop={audit.get('small_speaker_300_3k_mono_drop_db')} dB"
        )
    print(f"  Updated: {ALL_METRICS_PATH} ({ALL_METRICS_PATH.stat().st_size:,} bytes)")
    print(f"  Wrote:   {INDEX_OUT} ({INDEX_OUT.stat().st_size:,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build public GitHub Pages Mix & Master Walkthrough")
    parser.add_argument(
        "--sync-from",
        type=Path,
        default=None,
        help="Optional path to local iterations/ directory to sync safe metrics & MP3 clips from.",
    )
    args = parser.parse_args()
    if args.sync_from is not None:
        sync_from_iterations(args.sync_from)
    build()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
