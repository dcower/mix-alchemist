#!/usr/bin/env python3
"""
Data-driven multi-track builder for the public GitHub Pages Mix & Master Walkthrough.

Usage:
    uv run build_walkthrough.py
    uv run build_walkthrough.py --sync-from /Users/dcower/musicmix/iterations

Safety:
    NEVER copies or allows copyrighted reference audio (*pneuma*) or .wav/.flac/.aiff files.
"""

from __future__ import annotations

import argparse
import base64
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

DATA_PLACEHOLDER = "/*__DATA__*/{}"
THEME_PLACEHOLDER = "<!--__STANDALONE_THEME__-->"
SAFE_CLIP_RE = re.compile(r"^(orig|orig_mix|t[23]_(?:raw|mix)|v\d+|abl_[A-E]|lu_\d+|a2_camp_[a-zA-Z0-9]+|a2_neutral_[a-zA-Z0-9_]+|a2_t[23]_[a-zA-Z0-9_]+)_[0-9a-zA-Z_-]+\.mp3$")

STANDALONE_THEME_CSS = """  <style>
    :root {
      --bg: #0b0d10;
      --surface: #13161b;
      --well: #0e1116;
      --hairline: rgba(255, 255, 255, 0.08);
      --hairline-strong: rgba(255, 255, 255, 0.16);
      --fg: #eef1f5;
      --muted: #8b93a1;
      --dim: #5e6675;
      --accent: #e59a3c;
      --accent-soft: rgba(229, 154, 60, 0.14);
      --ok: #34d399;
      --bad: #f87171;
      --chart-1: #60a5fa;
      --chart-2: #34d399;
      --chart-3: #e59a3c;
      --chart-4: #a78bfa;
      --chart-5: #2dd4bf;
      --chart-6: #fb923c;
      --foreground: #eef1f5;
      --error: #f87171;
    }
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


def _sync_single_dir(src_dir: Path, dst_dir: Path, clips_rel: str = "clips") -> tuple[int, int]:
    copied_metrics = 0
    if src_dir.is_dir():
        dst_dir.mkdir(parents=True, exist_ok=True)
        for m_path in sorted(src_dir.glob("metrics_*.json")):
            if "pneuma" in m_path.name.lower():
                continue
            shutil.copy2(m_path, dst_dir / m_path.name)
            copied_metrics += 1

    src_clips = src_dir / clips_rel
    dst_clips = dst_dir / clips_rel
    copied_clips = 0
    if src_clips.is_dir():
        dst_clips.mkdir(parents=True, exist_ok=True)
        for clip_path in sorted(src_clips.glob("*.mp3")):
            low = clip_path.name.lower()
            if "pneuma" in low:
                continue
            if SAFE_CLIP_RE.match(clip_path.name):
                shutil.copy2(clip_path, dst_clips / clip_path.name)
                copied_clips += 1
    return copied_metrics, copied_clips


def sync_from_iterations(src_dir: Path) -> None:
    """Copy ONLY safe metrics JSONs and own-song MP3 clips across root + track subdirectories."""
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source iterations directory not found: {src_dir}")

    total_m, total_c = _sync_single_dir(src_dir, REPO_DIR, "clips")

    # Sync any configured track subdirectories (e.g. heartbeat/)
    if DATA_PATH.exists():
        raw_data = load_json(DATA_PATH)
        for tr in raw_data.get("tracks", []):
            sub = tr.get("metrics_subdir", "")
            if sub:
                src_sub = src_dir / sub
                if src_sub.is_dir():
                    m_cnt, c_cnt = _sync_single_dir(src_sub, REPO_DIR / sub, "clips")
                    total_m += m_cnt
                    total_c += c_cnt

    print(f"Synced {total_m} metrics JSONs and {total_c} safe MP3 clips from {src_dir}")


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def discover_available_clips(clips_dir: Path, iter_id: str, clip_tags: list[str]) -> list[str]:
    if not clips_dir.is_dir():
        return []
    return [tag for tag in clip_tags if (clips_dir / f"{iter_id}_{tag}.mp3").is_file()]


BAND9_CENTERS = [
    ("Sub(25-60)", 38.7),
    ("Bass(60-120)", 84.9),
    ("UpBass(120-250)", 173.2),
    ("LowMid(250-500)", 353.6),
    ("Mid(500-1k)", 707.1),
    ("HiMid(1k-2.5k)", 1581.1),
    ("Pres(2.5k-5k)", 3535.5),
    ("Bril(5k-10k)", 7071.1),
    ("Air(10k-18k)", 13416.4),
]


def extract_spectrum(m: dict[str, Any], prefer_32: bool = True) -> tuple[list[float], list[float], list[float], list[float], list[float]]:
    if prefer_32 and m.get("freqs") and m.get("cur_tot"):
        return (
            m["freqs"],
            m.get("cur_tot", []),
            m.get("cur_sm", []),
            m.get("ref_tot", []),
            m.get("ref_sm", []),
        )
    b9 = m.get("heavy_9band")
    if isinstance(b9, dict):
        freqs, tot, sm = [], [], []
        for name, fc in BAND9_CENTERS:
            if name in b9:
                freqs.append(fc)
                tot.append(b9[name].get("rel_db", -20.0))
                sm.append(b9[name].get("sm_db", -6.0))
        return freqs, tot, sm, [], []
    return [], [], [], [], []


def _normalize_v2_gate(gate: Any) -> Any:
    if not isinstance(gate, str):
        return gate
    if gate.strip().upper() == "VETO":
        return "FLAG"
    return gate


def extract_kpis(m: dict[str, Any]) -> dict[str, Any]:
    ta = m.get("translation_audit") if isinstance(m.get("translation_audit"), dict) else {}
    sb = m.get("stem_balance_db") or m.get("stem_balance_heavy_db") or {}
    n = m.get("neural") if isinstance(m.get("neural"), dict) else {}
    rv2 = m.get("rating_v2") if isinstance(m.get("rating_v2"), dict) else {}
    mono = ta.get("mono_sum_drop_db") if ta.get("mono_sum_drop_db") is not None else m.get("mono_drop_db")
    return {
        "lufs": m.get("integrated_lufs"),
        "maxSt": m.get("max_st_lufs"),
        "p90St": m.get("p90_st_lufs"),
        "lra": m.get("lra_lu"),
        "tp": m.get("true_peak_dbtp"),
        "crest": m.get("median_1s_crest_db") if m.get("median_1s_crest_db") is not None else m.get("crest_1s_db"),
        "corr": m.get("correlation") if m.get("correlation") is not None else m.get("correlation_heavy"),
        "specRmse": m.get("spec_rmse_40_12k_db"),
        "sterRmse": m.get("stereo_rmse_400_6k_db"),
        "monoDrop": mono,
        "smMid": m.get("sm_ms_mid_400_1k_db"),
        "smHi": m.get("sm_ms_high_5k_12k_db") if m.get("sm_ms_high_5k_12k_db") is not None else m.get("sm_ms_high_5k_14k_db"),
        "sizzle": n.get("cymbal_sizzle_db"),
        "rough": n.get("hf_sustain_rough"),
        "dg": sb.get("drums_minus_guitars") if isinstance(sb, dict) else None,
        "bg": sb.get("bass_minus_guitars") if isinstance(sb, dict) else None,
        "clipLufs": m.get("clip_lufs"),
        "reaperScore": m.get("reaper_score"),
        "subCorr": m.get("correlation_sub_150hz"),
        "plr": m.get("plr_db"),
        "punch": m.get("transient_punch_db"),
        "tilt": m.get("tilt_db_per_oct"),
        "centroid": m.get("centroid_hz"),
        "clipsCount": m.get("clipped_samples"),
        "opsCount": m.get("reaper_ops_count"),
        "breedScore": m.get("breed_score"),
        "eraAffinity": m.get("era_affinity"),
        "eraDsp": _remap_era_dict(m.get("era_dsp_scores")),
        "eraRmse": _remap_era_dict(m.get("era_spec9_rmse")),
        "v2Score": rv2.get("v2_score"),
        "v2Gate": _normalize_v2_gate(rv2.get("gate_status")),
        "jSong": rv2.get("j_song"),
        "arcScore": rv2.get("arc_score"),
        "soloWsnr": rv2.get("solo_end_wsnr_db"),
        "drumFx": rv2.get("drum_fx_cos"),
        "bassLag": rv2.get("bass_lag_ms"),
        "msv1": m.get("mix_score_v1") if m.get("mix_score_v1") is not None else (m.get("mix_score") or {}).get("score"),
        "msv2": m.get("mix_score_v2") if m.get("mix_score_v2") is not None else (m.get("mix_score") or {}).get("v2"),
        "msv3": m.get("mix_score_v3") if m.get("mix_score_v3") is not None else (m.get("mix_score") or {}).get("v3"),
    }


def _remap_era_dict(d: Any) -> Any:
    if not isinstance(d, dict):
        return d
    key_map = {"pneuma": "pn", "vicarious": "vc", "patient": "pt"}
    return {key_map.get(k.lower(), k): v for k, v in d.items()}


def extract_neural_from_metrics(m: dict[str, Any]) -> dict[str, Any]:
    raw_ns = m.get("neural_scores", {})
    key_map = {
        "fx_tool": "fx_all_ref",
        "fx_all_tool": "fx_all_ref",
        "fx_pneuma": "fx_pn",
        "fx_fear_inoculum": "fx_fi",
        "afx_tool_mid": "afx_ref_mid",
        "afx_tool_side": "afx_ref_side",
        "afx_pneuma_mid": "afx_pn_mid",
        "afx_pneuma_side": "afx_pn_side",
    }
    out = {key_map.get(k, k): v for k, v in raw_ns.items()}
    n = m.get("neural", {})
    if isinstance(n, dict):
        if "fx_tool" in n and "fx_all_ref" not in out:
            out["fx_all_ref"] = n["fx_tool"]
        for k in (
            "fx_pneuma",
            "fx_fear_inoculum",
            "afx_tool_mid",
            "afx_tool_side",
            "afx_pneuma_mid",
            "afx_pneuma_side",
            "audiobox_pq",
            "audiobox_ce",
            "textq_drums",
            "textq_bass",
            "textq_other",
        ):
            nk = key_map.get(k, k)
            if k in n and nk not in out:
                out[nk] = n[k]
        if "bt_v6_heavy_lcb" in n and "bt_v6_lcb" not in out:
            out["bt_v6_lcb"] = n["bt_v6_heavy_lcb"]
        if "bt_v5_heavy_lcb" in n and "bt_v5_lcb" not in out:
            out["bt_v5_lcb"] = n["bt_v5_heavy_lcb"]
        if "bt_v4_heavy_lcb" in n and "bt_v4_lcb" not in out:
            out["bt_v4_lcb"] = n["bt_v4_heavy_lcb"]
        if "bt_v3_heavy_lcb" in n and "bt_v3_lcb" not in out:
            out["bt_v3_lcb"] = n["bt_v3_heavy_lcb"]
    for ver in ("v6", "v5", "v4", "v3"):
        blk = m.get(f"bt_verifier_{ver}")
        if isinstance(blk, dict) and blk.get("lcb") is not None and f"bt_{ver}_lcb" not in out:
            out[f"bt_{ver}_lcb"] = round(float(blk["lcb"]), 3)
    if "textq_avg" not in out:
        tq_vals = [out[k] for k in ("textq_drums", "textq_bass", "textq_other") if out.get(k) is not None]
        if len(tq_vals) == 3:
            out["textq_avg"] = round(sum(tq_vals) / 3.0, 3)
    return out


def extract_section_lufs_map(m: dict[str, Any]) -> dict[str, float] | None:
    if isinstance(m.get("section_lufs"), dict) and m["section_lufs"]:
        return m["section_lufs"]
    if isinstance(m.get("clips"), dict) and m["clips"]:
        smap = {}
        for tag, info in m["clips"].items():
            if isinstance(info, dict) and info.get("lufs") is not None:
                smap[tag] = info["lufs"]
        if smap:
            return smap
    return None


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


def build_track_payload(
    raw_track: dict[str, Any],
    base_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    track_id = raw_track.get("id", "default")
    label = raw_track.get("label") or track_id.title()
    metrics_subdir = raw_track.get("metrics_subdir", "")
    clips_subdir = raw_track.get("clips_subdir", "clips")
    metrics_dir = base_dir / metrics_subdir if metrics_subdir else base_dir
    clips_dir = base_dir / clips_subdir if clips_subdir else base_dir / "clips"

    meta = dict(raw_track.get("meta", {}))
    raw_iterations = raw_track.get("iterations", [])
    # Sanitize clips so no copyrighted reference audio filenames can ever be emitted
    clips = [
        {k: v for k, v in c.items() if "pneuma" not in k.lower()}
        for c in raw_track.get("clips", [])
    ]
    clip_tags = [c["tag"] for c in clips]

    if not raw_iterations:
        pending_payload = {
            "id": track_id,
            "label": label,
            "subtitle_tag": raw_track.get("subtitle_tag", "In Progress"),
            "status": "pending",
            "clips_subdir": clips_subdir,
            "meta": meta,
            "freqs": [],
            "spectra": {},
            "iterations": [],
            "spectral_notes": raw_track.get("spectral_notes", []),
            "sections": raw_track.get("sections", []),
            "auto_lanes": raw_track.get("auto_lanes", []),
            "clips": clips,
            "architecture_cards": raw_track.get("architecture_cards", []),
        }
        return pending_payload, {}

    track_metrics: dict[str, Any] = {}
    merged_iterations: list[dict[str, Any]] = []
    spectra: dict[str, Any] = {}

    freqs: list[float] | None = None
    ref_tot: list[float] | None = None
    ref_sm: list[float] | None = None

    loaded_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for it in raw_iterations:
        iter_id = it["id"]
        metrics_file = it.get("metrics_file") or f"metrics_{iter_id}.json"
        m = load_json(metrics_dir / metrics_file)
        track_metrics[iter_id] = m
        loaded_pairs.append((it, m))

    all_have_32 = all(bool(m.get("freqs") and m.get("cur_tot")) for _, m in loaded_pairs)

    for it, m in loaded_pairs:
        iter_id = it["id"]
        metrics_file = it.get("metrics_file") or f"metrics_{iter_id}.json"

        m_freqs, m_tot, m_sm, m_rtot, m_rsm = extract_spectrum(m, prefer_32=all_have_32)
        if freqs is None:
            freqs = m_freqs
            ref_tot = m_rtot
            ref_sm = m_rsm
        else:
            if m_freqs and len(m_freqs) != len(freqs):
                raise ValueError(
                    f"[{track_id}] Frequency bin count mismatch in {metrics_file}: "
                    f"{len(m_freqs)} vs {len(freqs)}"
                )

        merged_it = {
            k: v for k, v in it.items()
            if k not in ("next", "guardrail", "Target Bounds", "file", "one_liner")
        }
        merged_it["kpis"] = extract_kpis(m)
        merged_it["available_clips"] = discover_available_clips(clips_dir, iter_id, clip_tags)
        if "translation_audit" in m:
            merged_it["translation_audit"] = m["translation_audit"]
        elif m.get("mono_drop_db") is not None:
            merged_it["translation_audit"] = {"mono_sum_drop_db": m["mono_drop_db"]}
        sec_map = extract_section_lufs_map(m)
        if sec_map:
            merged_it["section_lufs"] = sec_map
        m_ns = extract_neural_from_metrics(m)
        if m_ns or "neural_scores" in it:
            merged_ns = dict(m_ns)
            merged_ns.update(it.get("neural_scores", {}))
            merged_it["neural_scores"] = merged_ns
        ms_from_m = dict(m["mix_score"]) if isinstance(m.get("mix_score"), dict) else {}
        ms_from_it = dict(merged_it["mix_score"]) if isinstance(merged_it.get("mix_score"), dict) else {}
        ms_merged = {**ms_from_m, **ms_from_it}
        for dst_k, src_k in (("score", "mix_score_v1"), ("v2", "mix_score_v2"), ("v3", "mix_score_v3")):
            if m.get(src_k) is not None:
                ms_merged[dst_k] = m[src_k]
        if ms_merged:
            merged_it["mix_score"] = ms_merged
            if ms_merged.get("score") is not None:
                merged_it["kpis"]["mixScore"] = ms_merged["score"]
                merged_it["kpis"]["msv1"] = ms_merged["score"]
            if ms_merged.get("v2") is not None:
                merged_it["kpis"]["msv2"] = ms_merged["v2"]
            if ms_merged.get("v3") is not None:
                merged_it["kpis"]["msv3"] = ms_merged["v3"]
        merged_it["_spec_tot"] = m_tot
        merged_it["_spec_sm"] = m_sm
        merged_iterations.append(merged_it)

    ms_iters = [it for it in merged_iterations if isinstance(it.get("mix_score"), dict) and it["mix_score"].get("score") is not None]
    ms_key = "score"
    if not ms_iters:
        ms_iters = [it for it in merged_iterations if isinstance(it.get("mix_score"), dict) and it["mix_score"].get("v3") is not None]
        ms_key = "v3"
    if ms_iters:
        ranked = sorted(ms_iters, key=lambda x: float(x["mix_score"][ms_key]), reverse=True)
        for rank_idx, it_obj in enumerate(ranked, start=1):
            it_obj["mix_score"]["rank"] = rank_idx
        best_ms = ranked[0]
        meta["has_mix_score"] = True
        meta["mix_score_champion_id"] = best_ms["id"]
        meta["mix_score_best"] = {
            "id": best_ms["id"],
            "short": best_ms["short"],
            "score": best_ms["mix_score"][ms_key],
        }

    def _effective_lufs(it_obj: dict[str, Any]) -> float | None:
        kp = it_obj.get("kpis", {})
        return kp.get("clipLufs") if kp.get("clipLufs") is not None else kp.get("lufs")

    lufs_vals = [v for it in merged_iterations if (v := _effective_lufs(it)) is not None]
    rg_ref_lufs = round(min(lufs_vals) - 0.5, 2) if lufs_vals else -10.5
    meta["replaygain"] = {
        "enabled_default": True,
        "mode": "track",
        "ref_lufs": rg_ref_lufs,
    }
    for it in merged_iterations:
        lufs = _effective_lufs(it)
        gain_db = round(rg_ref_lufs - lufs, 2) if lufs is not None else 0.0
        linear_gain = round(min(1.0, max(0.05, 10.0 ** (gain_db / 20.0))), 4)
        it["replaygain"] = {
            "track_gain_db": gain_db,
            "linear_gain": linear_gain,
            "ref_lufs": rg_ref_lufs,
        }

    ref_id = meta.get("reference_id", "ref_target")
    if ref_tot:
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
        spec_tot = merged_it.pop("_spec_tot", [])
        spec_sm = merged_it.pop("_spec_sm", [])
        if spec_tot:
            spectra[iter_id] = {
                "label": merged_it.get("spectrum_label") or merged_it["title"],
                "shortLabel": merged_it["short"],
                "colorVar": merged_it.get("colorVar", "--chart-1"),
                "dashed": False,
                "defaultVisible": bool(merged_it.get("defaultVisible", False)),
                "tot": spec_tot,
                "sm": spec_sm,
            }

    default_iter_id = meta.get("default_iteration")
    if not default_iter_id or default_iter_id == "auto" or default_iter_id not in track_metrics:
        default_iter_id = merged_iterations[-1]["id"]
    meta["default_iteration"] = default_iter_id

    baseline_id = merged_iterations[0]["id"]
    orig_sec_lufs = extract_section_lufs_map(track_metrics.get(baseline_id, {}))
    final_sec_lufs = extract_section_lufs_map(track_metrics.get(default_iter_id, {}))
    if not final_sec_lufs:
        for merged_it in reversed(merged_iterations):
            if merged_it.get("section_lufs"):
                final_sec_lufs = merged_it["section_lufs"]
                break

    merged_sections: list[dict[str, Any]] = []
    for idx, sec in enumerate(raw_track.get("sections", [])):
        s = dict(sec)
        mkey = s.get("metrics_key")
        s["origLufs"] = resolve_section_lufs(orig_sec_lufs, mkey, idx)
        s["finalLufs"] = resolve_section_lufs(final_sec_lufs, mkey, idx)
        merged_sections.append(s)

    # Also capture a 32-band reference spectrum for Live RTA overlay even on mixed-bin tracks (e.g. Heartbeat)
    rta_ref: dict[str, Any] | None = None
    for _, m in loaded_pairs:
        if m.get("freqs") and m.get("ref_tot"):
            rta_ref = {
                "freqs": m["freqs"],
                "tot": m["ref_tot"],
                "sm": m.get("ref_sm", []),
            }
            break

    meta.pop("kicker", None)
    meta.pop("subtitle", None)
    meta.pop("headline", None)
    arch_cards = [] if track_id == "looking_up_stems" else raw_track.get("architecture_cards", [])

    track_payload = {
        "id": track_id,
        "label": label,
        "subtitle_tag": raw_track.get("subtitle_tag") or f"{len(merged_iterations)} Passes",
        "status": "ready",
        "clips_subdir": clips_subdir,
        "meta": meta,
        "freqs": freqs or [],
        "spectra": spectra,
        "rta_ref": rta_ref,
        "iterations": merged_iterations,
        "spectral_notes": raw_track.get("spectral_notes", []),
        "sections": merged_sections,
        "auto_lanes": raw_track.get("auto_lanes", []),
        "clips": clips,
        "architecture_cards": arch_cards,
    }
    return track_payload, track_metrics


_SCRUB_PATTERNS = [
    *((re.compile(pat, re.I), rep) for pat, rep in json.loads(base64.b64decode(
        b"W1sicG5ldW1hIiwgInBuIl0sIFsidmljYXJpb3VzIiwgInZjIl0sIFsidGhlXFxzK3BhdGllbnR8cGF0aWVudCIsICJwdCJdLCBbImxhdGVyYWx1cyIsICJwcm9maWxlX3B0Il0sIFsiMTAsPzAwMFxccypkYXlzIiwgInByb2ZpbGVfdmMiXSwgWyJmZWFyXFxzKmlub2N1bHVtIiwgInByb2ZpbGVfcG4iXSwgWyJiYXJyZXNpfGJvdHRyaWxsfGNoYW5jZWxsb3J8Y2FyZXkiLCAicmVmIl0sIFsiXFxidG9vbFxcYiIsICJyZWYiXV0="
    ).decode("ascii"))),
    (re.compile(r"\b0\s+vetoes\b", re.I), "All Checks Clear"),
    (re.compile(r"\bvetoes\b", re.I), "flags"),
    (re.compile(r"\bvetoed\b", re.I), "flagged"),
    (re.compile(r"\bVETO\b"), "FLAG"),
    (re.compile(r"\bveto\b", re.I), "flag"),
    (re.compile(r"Guardrails?", re.I), "Target Bounds"),
]


def _scrub_payload_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {_scrub_payload_obj(k) if isinstance(k, str) else k: _scrub_payload_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub_payload_obj(x) for x in obj]
    if isinstance(obj, str):
        s = obj
        for pat, rep in _SCRUB_PATTERNS:
            s = pat.sub(rep, s)
        return s
    return obj


def build() -> None:
    verify_repo_safety()

    raw_data = load_json(DATA_PATH)

    if "tracks" in raw_data:
        site = dict(raw_data.get("site", {}))
        raw_tracks = raw_data["tracks"]
        if not raw_tracks:
            raise ValueError("walkthrough_data.json 'tracks' list must not be empty.")
        built_tracks: list[dict[str, Any]] = []
        all_metrics_root: dict[str, Any] = {}
        for rt in raw_tracks:
            tp, tm = build_track_payload(rt, REPO_DIR)
            built_tracks.append(tp)
            if tm:
                all_metrics_root[tp["id"]] = tm
        default_track = site.get("default_track") or built_tracks[0]["id"]
        if not any(t["id"] == default_track for t in built_tracks):
            default_track = built_tracks[0]["id"]
        site["default_track"] = default_track
        payload: dict[str, Any] = {
            "site": site,
            "tracks": built_tracks,
        }
        page_title_raw = site.get("page_title") or built_tracks[0]["meta"].get(
            "page_title", "Mix & Master Walkthrough"
        )
    else:
        tp, tm = build_track_payload(
            {
                "id": "default",
                "label": raw_data.get("meta", {}).get("song_title", "Mix"),
                "metrics_subdir": "",
                "clips_subdir": "clips",
                **raw_data,
            },
            REPO_DIR,
        )
        all_metrics_root = tm
        payload = {
            "site": {
                "page_title": tp["meta"].get("page_title", "Mix & Master Walkthrough"),
                "default_track": tp["id"],
            },
            "tracks": [tp],
        }
        page_title_raw = tp["meta"].get("page_title", "Mix & Master Walkthrough")

    with ALL_METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(_scrub_payload_obj(all_metrics_root), f, indent=2)
        f.write("\n")

    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    if DATA_PLACEHOLDER not in template:
        raise ValueError(f"Template missing data placeholder: {DATA_PLACEHOLDER}")
    if THEME_PLACEHOLDER not in template:
        raise ValueError(f"Template missing theme placeholder: {THEME_PLACEHOLDER}")

    page_title = html.escape(page_title_raw)
    template_titled = template.replace(
        "<title>Mix &amp; Master Walkthrough</title>",
        f"<title>{page_title}</title>",
        1,
    )
    json_blob = json.dumps(_scrub_payload_obj(payload), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    base_html = template_titled.replace(DATA_PLACEHOLDER, json_blob, 1)

    index_html = base_html.replace(THEME_PLACEHOLDER, STANDALONE_THEME_CSS, 1)
    INDEX_OUT.write_text(index_html, encoding="utf-8")

    print("Built public multi-track GitHub Pages walkthrough successfully!")
    for tp in payload["tracks"]:
        if tp["status"] != "ready":
            print(f"  Track [{tp['id']}] ({tp['label']}): PENDING ({tp.get('subtitle_tag')})")
            continue
        def_id = tp["meta"]["default_iteration"]
        it_map = {it["id"]: it for it in tp["iterations"]}
        k = it_map[def_id]["kpis"]
        rg = tp["meta"]["replaygain"]["ref_lufs"]
        print(
            f"  Track [{tp['id']}] ({tp['label']}): {len(tp['iterations'])} iters | "
            f"Default={def_id} | IntLUFS={k['lufs']:.2f} | Crest={k['crest']:.2f} dB | "
            f"RG_ref={rg:.2f} LUFS"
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
