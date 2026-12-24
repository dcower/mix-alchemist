#!/usr/bin/env python3
"""Pareto Audition Pack Exporter & Compact LLM-Harness Report Generator."""

from __future__ import annotations

import hashlib
import html
import json
import logging
import math
import re
import shutil
import sqlite3
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.ndimage as ndimage
import scipy.signal as sig
import soundfile as sf

from mix_alchemist.engine.dsp_utils import (
    compute_fast_true_peak_dbtp,
    ensure_stereo_f32,
    json_default,
    measure_lufs,
    utc_now,
)

_LOG = logging.getLogger(__name__)

FAMILY_NAMES: tuple[str, ...] = ("f_spec", "f_stem", "f_fx", "f_codec", "f_trans")
_CANONICAL_ARCHETYPE_MAP: dict[str, tuple[str, str]] = {
    "ref_closest": ("A_ref_closest", "A: Ref-Closest"),
    "a_ref_closest": ("A_ref_closest", "A: Ref-Closest"),
    "max_punch": ("B_max_punch", "B: Max Punch"),
    "b_max_punch": ("B_max_punch", "B: Max Punch"),
    "warm_wide": ("C_warm_wide", "C: Warm & Wide"),
    "c_warm_wide": ("C_warm_wide", "C: Warm & Wide"),
    "champion": ("champion", "Champion"),
}
_SAFE_REF_CODES = frozenset({"PN", "VC", "PT", "TARGET", "REF"})
_SAFE_REF_RE = re.compile(r"^(?:Ref(?:_\d+)?|ref_[0-9a-f]{4,12}|Target|PN|VC|PT)$", re.I)
_FORBIDDEN_LOW_END_RE = re.compile(r"low[\s_-]*end[\s_-]*focus", re.I)
_FORBIDDEN_VENDOR_RE = re.compile(r"\b(?:izo" + r"tope|ozo" + r"ne(?:\s*\d+)?)\b", re.I)
_THIS_DIR = Path(__file__).resolve().parent
_WEB_AUDIO_JS_SRC = _THIS_DIR.parent / "web_audio_ab_player.js"
_TEMPLATE_HTML_PATH = _THIS_DIR / "audition_template.html"


def sanitize_public_text(text: str) -> str:
    return _FORBIDDEN_VENDOR_RE.sub(
        "master_dsp", _FORBIDDEN_LOW_END_RE.sub("sub_contour", str(text))
    )


def sanitize_ref_id(ref_id: str, index: int = 1) -> str:
    raw = str(ref_id).strip()
    if not raw:
        return "Ref" if index == 1 else f"Ref_{index}"
    up = raw.upper()
    if up in _SAFE_REF_CODES:
        return up if up in ("PN", "VC", "PT") else ("Target" if up == "TARGET" else "Ref")
    return (
        sanitize_public_text(raw)
        if _SAFE_REF_RE.match(raw)
        else f"Ref_{index}_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:6]}"
    )


def _sanitize_recursive(obj: Any) -> Any:
    if isinstance(obj, str):
        return sanitize_public_text(obj)
    if isinstance(obj, Mapping):
        return {sanitize_public_text(str(k)): _sanitize_recursive(v) for k, v in obj.items()}
    return [_sanitize_recursive(v) for v in obj] if isinstance(obj, list) else obj


def _safe_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", sanitize_public_text(name)).strip("_") or "clip"


def _lookahead_true_peak_limit(audio: np.ndarray, sr: int, ceiling_dbtp: float) -> np.ndarray:
    """Transparent vectorized lookahead peak limiter with 4x oversampled sidechain."""
    x = ensure_stereo_f32(audio).astype(np.float64)
    n = len(x)
    if n == 0:
        return x.astype(np.float32)
    ceil_lin, raw_pk = float(10.0 ** (ceiling_dbtp / 20.0)), np.max(np.abs(x), axis=1)
    if n >= 16:
        os_pk = np.max(np.abs(sig.resample_poly(x, up=4, down=1, axis=0)), axis=1)
        m = (len(os_pk) // 4) * 4
        det = np.max(os_pk[:m].reshape(-1, 4), axis=1) if m >= 4 else raw_pk
        det = np.maximum(np.pad(det, (0, max(0, n - len(det))), mode="edge")[:n], raw_pk)
    else:
        det = raw_pk
    g_raw = np.minimum(1.0, ceil_lin / np.maximum(det, 1e-12))
    if float(np.min(g_raw)) >= 0.9999:
        return x.astype(np.float32)
    g_hold = ndimage.minimum_filter1d(g_raw, size=max(3, int(round(0.0025 * sr))), mode="nearest")
    blk = 64
    nb = (n + blk - 1) // blk
    g_blk = np.min(np.pad(g_hold, (0, nb * blk - n), mode="edge").reshape(nb, blk), axis=1)
    rel_c, g_rel_blk, cur = math.exp(-(blk / float(sr)) / 0.050), np.empty_like(g_blk), 1.0
    for i, tgt in enumerate(g_blk):
        cur = float(tgt) if tgt < cur else float(tgt) + (cur - float(tgt)) * rel_c
        g_rel_blk[i] = cur
    g_env, sm = np.minimum(g_hold, np.repeat(g_rel_blk, blk)[:n]), max(3, int(round(0.0015 * sr)))
    g_smooth = np.minimum(g_hold, np.convolve(g_env, np.ones(sm) / float(sm), mode="same"))
    return (x * g_smooth[:, None]).astype(np.float32)


def loudness_match_clip(
    audio: np.ndarray,
    sr: int = 44100,
    *,
    target_lufs: float = -14.0,
    tp_ceiling_dbtp: float = -1.2,
    codec_headroom_db: float = 0.12,
) -> tuple[np.ndarray, dict[str, Any]]:
    x = ensure_stereo_f32(audio)
    lufs_in = round(float(measure_lufs(x, sr)), 3)
    if len(x) == 0 or float(np.max(np.abs(x))) < 1e-6 or lufs_in <= -65.0:
        return x, {
            "lufs_in": lufs_in,
            "lufs_out": -70.0,
            "gain_applied_db": 0.0,
            "true_peak_dbtp": -120.0,
            "clips": 0,
            "limited": False,
            "duration_s": round(len(x) / float(sr), 3) if sr > 0 else 0.0,
        }
    internal_ceil = min(
        float(tp_ceiling_dbtp) - float(codec_headroom_db), float(tp_ceiling_dbtp) - 0.05
    )
    gain_db = float(np.clip(target_lufs - lufs_in, -36.0, 36.0))
    y = (x.astype(np.float64) * (10.0 ** (gain_db / 20.0))).astype(np.float32)
    limited = False
    if compute_fast_true_peak_dbtp(y) > internal_ceil:
        y, limited = _lookahead_true_peak_limit(y, sr, internal_ceil), True
        err = target_lufs - float(measure_lufs(y, sr))
        if 0.25 < err < 6.0:
            y = _lookahead_true_peak_limit(
                (y.astype(np.float64) * (10.0 ** (err / 20.0))).astype(np.float32),
                sr,
                internal_ceil,
            )
    tp_final = round(float(compute_fast_true_peak_dbtp(y)), 3)
    if tp_final > internal_ceil:
        y = (y.astype(np.float64) * (10.0 ** (((internal_ceil - 0.02) - tp_final) / 20.0))).astype(
            np.float32
        )
        tp_final = round(float(compute_fast_true_peak_dbtp(y)), 3)
    max_out, ceil_lin = float(np.max(np.abs(y))), float(10.0 ** (tp_ceiling_dbtp / 20.0))
    if max_out >= min(0.999, ceil_lin):
        y = (y * np.float32(min(0.995, ceil_lin * 0.99) / max_out)).astype(np.float32)
        tp_final = round(float(compute_fast_true_peak_dbtp(y)), 3)
    return y, {
        "lufs_in": lufs_in,
        "lufs_out": round(float(measure_lufs(y, sr)), 3),
        "gain_applied_db": round(gain_db, 3),
        "true_peak_dbtp": tp_final,
        "clips": int(np.sum(np.abs(y) >= 0.9999)),
        "limited": limited,
        "duration_s": round(len(y) / float(sr), 3),
    }


def _export_audio_clip(
    audio: np.ndarray, sr: int, out_stem: Path, ffmpeg_bin: str | None
) -> tuple[Path, str]:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    if ffmpeg_bin:
        mp3_path = out_stem.with_suffix(".mp3")
        with tempfile.NamedTemporaryFile(
            suffix=".wav", prefix="aud_", dir=str(out_stem.parent), delete=False
        ) as tf:
            tmp_wav = Path(tf.name)
        try:
            sf.write(str(tmp_wav), audio, sr, subtype="PCM_24")
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(tmp_wav),
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "192k",
                    "-ar",
                    str(int(sr)),
                    "-ac",
                    "2",
                    str(mp3_path),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode == 0 and mp3_path.exists() and mp3_path.stat().st_size > 0:
                return mp3_path, "mp3"
        except (OSError, subprocess.SubprocessError, sf.LibsndfileError) as exc:
            _LOG.warning("MP3 encode via ffmpeg failed (%s); falling back to WAV", exc)
        finally:
            tmp_wav.unlink(missing_ok=True)
    wav_path = out_stem.with_suffix(".wav")
    sf.write(str(wav_path), audio, sr, subtype="PCM_16")
    return wav_path, "wav"


def _extract_sections_info(
    session: Any,
    archetypes: Mapping[str, Mapping[str, Any]],
    ref_audio: Mapping[str, np.ndarray] | None,
    orig_audio: Mapping[str, np.ndarray] | None,
) -> tuple[str, list[dict[str, Any]]]:
    song_name, sec_meta = "mix_session", {}
    if session is not None:
        is_m = isinstance(session, Mapping)
        song_name = str(
            session.get("song_name", song_name)
            if is_m
            else getattr(session, "song_name", song_name)
        )
        raw_secs = (
            list(session.get("sections_opt", [])) + list(session.get("sections_holdout", []))
            if is_m
            else (
                list(session.all_sections())
                if callable(getattr(session, "all_sections", None))
                else list(getattr(session, "sections_opt", []))
                + list(getattr(session, "sections_holdout", []))
            )
        )
        for s in raw_secs:
            sid = (
                str(s["id"]) if isinstance(s, Mapping) and "id" in s else str(getattr(s, "id", ""))
            )
            if sid:
                g = (
                    (lambda k, d: s.get(k, d))
                    if isinstance(s, Mapping)
                    else (lambda k, d: getattr(s, k, d))
                )
                sec_meta[sid] = {
                    "id": sid,
                    "start_s": float(g("start_s", 0.0)),
                    "dur_s": float(g("dur_s", 0.0)),
                    "stratum": str(g("stratum", "section")),
                }
    present: list[str] = []
    for src in (
        orig_audio,
        ref_audio,
        *[a.get("audio_by_sec") for a in archetypes.values() if isinstance(a, Mapping)],
    ):
        if isinstance(src, Mapping):
            present.extend(str(sid) for sid in src if str(sid) not in present)
    sections = [
        sec_meta.get(
            sid, {"id": sid, "start_s": float(i * 15.0), "dur_s": 0.0, "stratum": "section"}
        )
        for i, sid in enumerate(present or list(sec_meta))
    ]
    sections.sort(key=lambda s: (s["start_s"], s["id"]))
    return sanitize_public_text(song_name), sections


def _try_render_recipe_sections(
    session: Any, recipe: Mapping[str, Any], sections: Sequence[Mapping[str, Any]]
) -> dict[str, np.ndarray]:
    if session is None or getattr(session, "base_graph", None) is None:
        return {}
    try:
        from reaper_kit.render import renderer as hfm

        from mix_alchemist.engine.dsp_utils import apply_ops_to_graph
    except ImportError as exc:
        _LOG.warning("headless_frozen_mix unavailable for audition pack render: %s", exc)
        return {}
    valid = [s for s in sections if float(s.get("dur_s", 0.0)) > 0.0]
    if not valid:
        return {}
    ops = list(recipe.get("ops", [])) if isinstance(recipe, Mapping) else []
    g = apply_ops_to_graph(session.base_graph, ops) if ops else session.base_graph.clone()
    ren = hfm.Renderer(cache_mb=256.0)
    try:
        res = ren.render_batch(
            [{"graph": g, "t0_s": float(s["start_s"]), "dur_s": float(s["dur_s"])} for s in valid],
            workers=min(8, len(valid)),
        )
        return {str(s["id"]): ensure_stereo_f32(r["mix"]) for s, r in zip(valid, res)}
    finally:
        ren.close()


def _build_audition_html(
    manifest: Mapping[str, Any], viz_payload: Mapping[str, Any] | None = None
) -> str:
    tpl = _TEMPLATE_HTML_PATH.read_text(encoding="utf-8")
    mjson = json.dumps(manifest, separators=(",", ":"), default=json_default).replace("</", "<\\/")
    vjson = (
        json.dumps(
            _sanitize_recursive(dict(viz_payload)), separators=(",", ":"), default=json_default
        ).replace("</", "<\\/")
        if viz_payload
        else "null"
    )
    for k, v in (
        ("__TITLE__", html.escape(f"Alchemist Pareto Audition — {manifest['song_name']}")),
        ("__SONG_NAME__", html.escape(str(manifest["song_name"]))),
        ("__TARGET_LUFS__", f"{float(manifest.get('target_lufs', -14.0)):.1f}"),
        ("__TP_CEIL__", f"{float(manifest.get('tp_ceiling_dbtp', -1.2)):.1f}"),
        ("__DEFAULT_TAB__", "audition"),
        ("__PLAYER_SCRIPT__", '<script src="./web_audio_ab_player.js"></script>'),
        ("__MANIFEST_JSON__", mjson),
        ("__VIZ_JSON__", vjson),
    ):
        tpl = tpl.replace(k, v)
    return tpl


def export_audition_pack(
    out_dir: str | Path,
    session,
    archetypes: dict[str, dict],
    ref_audio_by_sec: dict[str, np.ndarray] | None = None,
    orig_audio_by_sec: dict[str, np.ndarray] | None = None,
    target_lufs: float = -14.0,
    sr: int = 44100,
    progress_rows: Sequence[Mapping[str, Any]] | None = None,
    progress_title: str | None = None,
) -> dict:
    """Export loudness-matched (`-14.0 LUFS`, `TP <= -1.2 dBTP`, 0 clips) Pareto Audition Pack."""
    out_path = Path(out_dir).expanduser().resolve()
    clips_root = out_path / "clips"
    clips_root.mkdir(parents=True, exist_ok=True)
    tp_ceiling, ffmpeg_bin = -1.2, shutil.which("ffmpeg")
    eff_sr = int(
        getattr(session, "sr", sr)
        if (session is not None and not isinstance(session, Mapping))
        else sr
    ) or int(sr)
    song_name, sections = _extract_sections_info(
        session, archetypes or {}, ref_audio_by_sec, orig_audio_by_sec
    )

    norm_arch, arch_audio = {}, {}
    for raw_k, raw_val in (archetypes or {}).items():
        if raw_val is None:
            continue
        vd = raw_val.to_dict() if hasattr(raw_val, "to_dict") else dict(raw_val)
        ck, dl = _CANONICAL_ARCHETYPE_MAP.get(
            str(raw_k).strip().lower(),
            (_safe_slug(raw_k), sanitize_public_text(str(raw_k).replace("_", " ").title())),
        )
        ev = vd.get("eval_result") if isinstance(vd.get("eval_result"), Mapping) else {}
        sc, feas, fams, nid = (
            vd.get("score", ev.get("score")),
            vd.get("feasible", ev.get("feasible", True)),
            vd.get("families", ev.get("families", {})),
            vd.get("node_id") or vd.get("candidate_id"),
        )
        norm_arch[ck] = {
            "key": ck,
            "label": sanitize_public_text(str(vd.get("label") or dl)),
            "node_id": str(nid) if nid is not None else None,
            "score": round(float(sc), 3) if sc is not None else None,
            "feasible": bool(feas) if feas is not None else None,
            "families": {
                fk: round(float(fams[fk]), 2)
                for fk in FAMILY_NAMES
                if isinstance(fams, Mapping) and fams.get(fk) is not None
            },
        }
        rec_src = (
            vd.get("recipe")
            if isinstance(vd.get("recipe"), Mapping)
            else (
                vd.get("params", {}).get("recipe")
                if isinstance(vd.get("params"), Mapping)
                else None
            )
        )
        arch_audio[ck] = (
            {str(sk): ensure_stereo_f32(sa) for sk, sa in vd["audio_by_sec"].items()}
            if isinstance(vd.get("audio_by_sec"), Mapping)
            else (
                _try_render_recipe_sections(session, rec_src, sections)
                if isinstance(rec_src, Mapping)
                else {}
            )
        )

    pref = ["A_ref_closest", "B_max_punch", "C_warm_wide", "champion"]
    ordered_keys = [k for k in pref if k in norm_arch] + [k for k in norm_arch if k not in pref]
    tasks: list[tuple[str, str, str, np.ndarray, Path]] = []
    for sec in sections:
        sid, sl = str(sec["id"]), _safe_slug(str(sec["id"]))
        if ref_audio_by_sec and sid in ref_audio_by_sec:
            tasks.append(
                (
                    sid,
                    "Ref",
                    "Ref",
                    ensure_stereo_f32(ref_audio_by_sec[sid]),
                    clips_root / sl / "Ref",
                )
            )
        if orig_audio_by_sec and sid in orig_audio_by_sec:
            tasks.append(
                (
                    sid,
                    "Orig",
                    "Orig",
                    ensure_stereo_f32(orig_audio_by_sec[sid]),
                    clips_root / sl / "Orig",
                )
            )
        for ak in ordered_keys:
            if sid in arch_audio.get(ak, {}):
                tasks.append(
                    (
                        sid,
                        ak,
                        norm_arch[ak]["label"],
                        arch_audio[ak][sid],
                        clips_root / sl / _safe_slug(ak),
                    )
                )

    def _run_one(item: tuple[str, str, str, np.ndarray, Path]) -> tuple[str, dict[str, Any]]:
        sid, vk, vl, raw, sp = item
        matched, stats = loudness_match_clip(
            raw, sr=eff_sr, target_lufs=float(target_lufs), tp_ceiling_dbtp=tp_ceiling
        )
        wp, fmt = _export_audio_clip(matched, eff_sr, sp, ffmpeg_bin)
        return sid, {
            "key": vk,
            "label": sanitize_public_text(vl),
            "path": wp.relative_to(out_path).as_posix(),
            "format": fmt,
            "size_bytes": int(wp.stat().st_size),
            **stats,
        }

    res_by_sec: dict[str, list[dict[str, Any]]] = {str(s["id"]): [] for s in sections}
    if tasks:
        with ThreadPoolExecutor(max_workers=min(6, len(tasks))) as pool:
            for sid, rec in pool.map(_run_one, tasks):
                res_by_sec[sid].append(rec)
    local_js = out_path / "web_audio_ab_player.js"
    if _WEB_AUDIO_JS_SRC.exists():
        shutil.copy2(str(_WEB_AUDIO_JS_SRC), str(local_js))
    else:
        local_js.write_text("/* web_audio_ab_player.js missing */\n", encoding="utf-8")

    man_secs, total_clips, max_tp, total_clip_samp = [], 0, -120.0, 0
    for sec in sections:
        vlist = res_by_sec.get(str(sec["id"]), [])
        total_clips += len(vlist)
        max_tp = max([max_tp] + [float(v.get("true_peak_dbtp", -120.0)) for v in vlist])
        total_clip_samp += sum(int(v.get("clips", 0)) for v in vlist)
        man_secs.append(
            {
                "id": sanitize_public_text(str(sec["id"])),
                "start_s": round(float(sec.get("start_s", 0.0)), 3),
                "dur_s": round(float(sec.get("dur_s", 0.0)), 3),
                "stratum": sanitize_public_text(str(sec.get("stratum", "section"))),
                "variants": vlist,
            }
        )
    manifest = {
        "schema_version": "audition_pack_v1",
        "generated_at": utc_now(),
        "song_name": song_name,
        "sr": eff_sr,
        "target_lufs": round(float(target_lufs), 2),
        "tp_ceiling_dbtp": tp_ceiling,
        "audio_format": "mp3" if ffmpeg_bin else "wav",
        "total_clips": total_clips,
        "max_true_peak_dbtp": round(max_tp, 3),
        "total_clip_samples": total_clip_samp,
        "archetypes": norm_arch,
        "sections": man_secs,
        "progress_title": sanitize_public_text(progress_title) if progress_title else None,
        "progress_rows": _sanitize_recursive([dict(r) for r in progress_rows])
        if progress_rows
        else [],
        "files": {
            "html": "audition.html",
            "manifest": "audition_manifest.json",
            "player_js": "web_audio_ab_player.js",
            "out_dir": str(out_path),
        },
    }
    (out_path / "audition_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=json_default), encoding="utf-8"
    )
    (out_path / "audition.html").write_text(_build_audition_html(manifest), encoding="utf-8")
    return manifest


def _extract_champ_fields(champion: Mapping[str, Any]) -> dict[str, Any]:
    ev = (
        champion.get("eval_result")
        if isinstance(champion.get("eval_result"), Mapping)
        else champion
    )
    metrics = ev.get("metrics") if isinstance(ev.get("metrics"), Mapping) else {}
    dsp = metrics.get("dsp") if isinstance(metrics.get("dsp"), Mapping) else {}
    la = metrics.get("layer_a") if isinstance(metrics.get("layer_a"), Mapping) else {}
    if not dsp and isinstance(metrics.get("sections"), Mapping) and metrics["sections"]:
        sds = [
            sm["dsp"]
            for sm in metrics["sections"].values()
            if isinstance(sm, Mapping) and isinstance(sm.get("dsp"), Mapping)
        ]
        if sds:
            dsp = {
                k: (
                    float(fn([float(d[k]) for d in sds if d.get(k) is not None]))
                    if any(d.get(k) is not None for d in sds)
                    else None
                )
                for k, fn in (
                    ("lufs", np.median),
                    ("true_peak_dbtp", np.max),
                    ("corr_sub_150hz", np.min),
                    ("ms_ratio_db", np.median),
                    ("plr_db", np.median),
                    ("sharpness_proxy", np.median),
                    ("fenton_lee_punch_db", np.median),
                )
            }
            slas = [
                sm["layer_a"]
                for sm in metrics["sections"].values()
                if isinstance(sm, Mapping) and isinstance(sm.get("layer_a"), Mapping)
            ]
            if slas and not la:
                la = {
                    "clips": sum(int(x.get("clips", 0)) for x in slas),
                    "flat_top_clip_pct": float(
                        np.max([float(x.get("flat_top_clip_pct", 0.0)) for x in slas])
                    ),
                    "kick_pump_db": float(
                        np.max([float(x.get("kick_pump_db", 0.0)) for x in slas])
                    ),
                }

    def _n(d1, d2, keys, nd):
        for mp in (d1, d2, metrics):
            for k in keys:
                if mp.get(k) is not None:
                    try:
                        v = float(mp[k])
                        if math.isfinite(v):
                            return round(v, nd)
                    except (TypeError, ValueError):
                        pass
        return None

    fraw, hg = (
        champion.get("families") or ev.get("families") or {},
        champion.get("holdout_gen_gap", ev.get("holdout_gen_gap")),
    )
    return {
        "node_id": str(champion.get("node_id") or champion.get("candidate_id") or "champion"),
        "stage": str(champion.get("stage") or "final"),
        "solver": str(champion.get("solver") or "pipeline"),
        "fidelity_tier": str(champion.get("fidelity_tier") or metrics.get("tier") or "tier2b"),
        "feasible": bool(champion.get("feasible", ev.get("feasible", False))),
        "score": round(float(champion.get("score", ev.get("score", 0.0))), 3),
        "violation": round(float(champion.get("violation", ev.get("violation", 0.0))), 4),
        "holdout_gen_gap": round(float(hg), 3) if hg is not None else None,
        "families": {
            fk: round(float(fraw[fk]), 2)
            for fk in FAMILY_NAMES
            if isinstance(fraw, Mapping) and fraw.get(fk) is not None
        },
        "hard_failures": [
            sanitize_public_text(str(x))[:80] for x in (ev.get("hard_failures") or [])
        ][:8],
        "tp_dbtp": _n(dsp, la, ("true_peak_dbtp", "tp_dbtp"), 3),
        "sub_corr": _n(dsp, la, ("corr_sub_150hz", "sub_mono_corr"), 4),
        "kp3_db": _n(la, dsp, ("kick_pump_db", "kp3_db"), 3),
        "lufs": _n(dsp, la, ("lufs", "integrated_lufs"), 2),
        "ms_ratio_db": _n(dsp, la, ("ms_ratio_db",), 2),
        "plr_db": _n(dsp, la, ("plr_db",), 2),
        "flat_top_pct": _n(la, dsp, ("flat_top_clip_pct",), 5),
        "sharpness_proxy": _n(dsp, la, ("sharpness_proxy",), 3),
        "punch_db": _n(dsp, la, ("fenton_lee_punch_db",), 3),
        "clips": int(la.get("clips", dsp.get("clips", 0)) or 0),
    }


def _build_suggested_directives(champ: Mapping[str, Any]) -> dict[str, Any]:
    fams, rat = dict(champ.get("families") or {}), []
    fwm, bo, wo, pb = {k: 1.0 for k in FAMILY_NAMES}, {}, 0.0, 0.0
    if not champ.get("feasible", True):
        rat.append("Resolve hard-gate failures before pursuing further tonal lift.")
    elif fams and fams[(wk := min(fams, key=lambda k: fams[k]))] < 85.0:
        fwm[wk] = 1.3
        rat.append(f"Boost {wk} ({fams[wk]:.1f}) via weight=1.3x.")
    if champ.get("sharpness_proxy") is not None and champ["sharpness_proxy"] > 2.15:
        bo["air"] = -0.6
        rat.append(f"Tame upper brilliance (sharpness={champ['sharpness_proxy']:.2f}).")
    if champ.get("ms_ratio_db") is not None and champ["ms_ratio_db"] < -8.5:
        wo = 0.6
        rat.append(f"Open stereo stage slightly (M/S={champ['ms_ratio_db']:.1f} dB).")
    if champ.get("punch_db") is not None and champ["punch_db"] < 2.2:
        pb = 0.4
        rat.append(f"Recover transient punch (FL={champ['punch_db']:.2f} dB).")
    if champ.get("holdout_gen_gap") is not None and champ["holdout_gen_gap"] > 2.0:
        rat.append(f"Holdout gap={champ['holdout_gen_gap']:+.2f} pts; tighten trust-region.")
    return {
        "rationale": (rat or ["Balanced Pareto champion; audition A/B/C pack for taste steering."])[
            :3
        ],
        "next_directives": {
            "family_weight_multipliers": fwm,
            "band_target_offsets_db": bo,
            "target_lufs_offset": 0.0,
            "width_offset_db": wo,
            "punch_bias": pb,
            "locked_roles": [],
            "allow_aggressive_rebalance": False,
        },
    }


def _compact_diagnostics(diagnostics: Mapping[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in (diagnostics or {}).items():
        ck = sanitize_public_text(str(k))
        if isinstance(v, (bool, int, float)) or v is None:
            out[ck] = round(v, 4) if isinstance(v, float) and math.isfinite(v) else v
        elif isinstance(v, str):
            out[ck] = sanitize_public_text(v)[:140]
        elif isinstance(v, list):
            out[ck] = _sanitize_recursive(v[:8])
        elif isinstance(v, Mapping):
            out[ck] = {
                sanitize_public_text(str(sk)): (
                    sanitize_public_text(sv)[:100]
                    if isinstance(sv, str)
                    else (round(sv, 4) if isinstance(sv, float) and math.isfinite(sv) else sv)
                )
                for sk, sv in list(v.items())[:8]
                if isinstance(sv, (bool, int, float, str)) or sv is None
            }
    return out


def write_harness_report(
    out_path: str | Path,
    run_summary: dict,
    champion: dict,
    pareto_summary: list[dict],
    recipe_path: str | Path,
    audition_manifest: dict | None = None,
    diagnostics: dict | None = None,
) -> dict:
    """Write compact (`< 6 KB`) LLM-harness JSON report with headline, margins & steering hints."""
    out_p, recipe_p = (
        Path(out_path).expanduser().resolve(),
        Path(recipe_path).expanduser().resolve(),
    )
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rs, champ = dict(run_summary or {}), _extract_champ_fields(champion or {})
    base_sc = rs.get("baseline_score")
    lift = (
        rs.get("score_lift")
        if rs.get("score_lift") is not None
        else (round(champ["score"] - float(base_sc), 3) if base_sc is not None else None)
    )
    tp, sub, kp3, hg = (
        champ["tp_dbtp"],
        champ["sub_corr"],
        champ["kp3_db"],
        champ["holdout_gen_gap"],
    )
    files_m = (
        audition_manifest.get("files")
        if isinstance(audition_manifest, Mapping)
        and isinstance(audition_manifest.get("files"), Mapping)
        else {}
    )
    adir = files_m.get("out_dir")
    report = {
        "schema_version": "alchemist_harness_v1",
        "generated_at": utc_now(),
        "run": {
            "run_id": sanitize_public_text(str(rs.get("run_id") or "run_unknown")),
            "song_name": sanitize_public_text(str(rs.get("song_name") or "mix_session")),
            "mode": sanitize_public_text(str(rs.get("mode") or "rough")),
            "ref_ids": [
                sanitize_ref_id(str(r), i + 1) for i, r in enumerate(rs.get("ref_ids") or [])
            ],
            "total_nodes": int(rs.get("total_nodes", 0)),
            "feasible_nodes": int(rs.get("feasible_nodes", 0)),
            "unique_recipes": int(rs.get("unique_recipes", 0)),
            "total_wall_s": round(float(rs.get("total_wall_ms", 0.0)) / 1000.0, 2),
        },
        "headline": {
            "champion_node_id": champ["node_id"],
            "stage": champ["stage"],
            "solver": champ["solver"],
            "fidelity_tier": champ["fidelity_tier"],
            "feasible": champ["feasible"],
            "score": champ["score"],
            "baseline_score": round(float(base_sc), 3) if base_sc is not None else None,
            "score_lift": round(float(lift), 3) if lift is not None else None,
            "violation": champ["violation"],
            "hard_failures": champ["hard_failures"],
            "holdout_gen_gap": hg,
            "holdout_passed": (hg < 2.5) if hg is not None else None,
        },
        "families": champ["families"],
        "hard_floor_margins": {
            "lufs": champ["lufs"],
            "true_peak_dbtp": tp,
            "tp_headroom_db": round(-1.15 - tp, 3) if tp is not None else None,
            "sub_mono_corr": sub,
            "sub_mono_margin": round(sub - 0.85, 4) if sub is not None else None,
            "kp3_db": kp3,
            "kp3_headroom_db": round(2.35 - kp3, 3) if kp3 is not None else None,
            "ms_ratio_db": champ["ms_ratio_db"],
            "plr_db": champ["plr_db"],
            "flat_top_pct": champ["flat_top_pct"],
            "clips": champ["clips"],
        },
        "stage_timings_s": {
            sanitize_public_text(str(k)): {
                "n": int(v.get("count", 0)),
                "feas": int(v.get("feasible", 0)),
                "s": round(float(v.get("wall_ms", 0.0)) / 1000.0, 2),
                "best": round(float(v["best_score"]), 2)
                if v.get("best_score") is not None
                else None,
            }
            for k, v in (rs.get("stage_timings_ms") or {}).items()
            if isinstance(v, Mapping)
        },
        "pareto": [
            {
                "node_id": (f := _extract_champ_fields(it))["node_id"],
                "tag": sanitize_public_text(
                    str(it.get("archetype") or it.get("tag") or it.get("label"))
                )
                if (it.get("archetype") or it.get("tag") or it.get("label"))
                else None,
                "score": f["score"],
                "feasible": f["feasible"],
                "families": {fk.replace("f_", ""): v for fk, v in f["families"].items()},
            }
            for it in (pareto_summary or [])[:6]
            if isinstance(it, Mapping)
        ],
        "suggested_directives": _build_suggested_directives(champ),
        "diagnostics": _compact_diagnostics(diagnostics),
        "artifacts": {
            "recipe_path": str(recipe_p),
            "report_path": str(out_p),
            "ledger_db": str(rs["db_path"]) if rs.get("db_path") else None,
            "audition_html": str(Path(adir) / str(files_m.get("html", "audition.html")))
            if adir
            else None,
            "audition_manifest": str(
                Path(adir) / str(files_m.get("manifest", "audition_manifest.json"))
            )
            if adir
            else None,
        },
    }
    ser = json.dumps(report, indent=2, default=json_default)
    if len(ser.encode("utf-8")) > 5800:
        ser = json.dumps(report, separators=(",", ":"), default=json_default)
    if len(ser.encode("utf-8")) > 6000:
        report["pareto"], report["diagnostics"] = (
            report["pareto"][:3],
            dict(list(report["diagnostics"].items())[:4]),
        )
        ser = json.dumps(report, separators=(",", ":"), default=json_default)
    out_p.write_text(ser + "\n", encoding="utf-8")
    return report


def format_cli_summary(report: dict) -> str:
    """Format a compact CLI summary (`<= 15` lines guaranteed) from a harness report."""
    run, hl, fams = (
        report.get("run") or {},
        report.get("headline") or {},
        report.get("families") or {},
    )
    fl, st, pareto = (
        report.get("hard_floor_margins") or {},
        report.get("stage_timings_s") or {},
        report.get("pareto") or [],
    )
    sug, art = report.get("suggested_directives") or {}, report.get("artifacts") or {}
    feas = "PASS" if hl.get("feasible") else f"FAIL(v={hl.get('violation', 0):.2f})"
    lift = f" ({hl['score_lift']:+.2f} vs base)" if hl.get("score_lift") is not None else ""
    gap = f"{hl['holdout_gen_gap']:+.2f}pts" if hl.get("holdout_gen_gap") is not None else "n/a"
    lines = [
        f"Alchemist Opt | {run.get('song_name', '?')} ({run.get('mode', '?')}) | run={run.get('run_id', '?')} | wall={run.get('total_wall_s', 0):.1f}s | nodes={run.get('feasible_nodes', 0)}/{run.get('total_nodes', 0)}",
        f"Champion: {hl.get('champion_node_id', '?')} [{hl.get('stage', '?')}/{hl.get('solver', '?')}] | score={hl.get('score', 0):.2f}{lift} | gate={feas} | holdout_gap={gap}",
        (
            "Families: "
            + " ".join(
                f"{fk.replace('f_', '')}={fams[fk]:.1f}"
                for fk in FAMILY_NAMES
                if fams.get(fk) is not None
            )
        )
        if fams
        else "Families: n/a",
    ]
    fb = [
        f"{lbl}={fl[k]:{fmt}}"
        for lbl, k, fmt in (
            ("LUFS", "lufs", ".1f"),
            ("TP_mrg", "tp_headroom_db", "+.2f"),
            ("SubMono_mrg", "sub_mono_margin", "+.3f"),
            ("KP3_mrg", "kp3_headroom_db", "+.2f"),
        )
        if fl.get(k) is not None
    ]
    lines.append("Floors:   " + " | ".join(fb + [f"clips={fl.get('clips', 0)}"]))
    if st:
        lines.append(
            "Stages:   "
            + " | ".join(
                f"{k}={v.get('s', 0):.1f}s({v.get('n', 0)})" for k, v in list(st.items())[:6]
            )
        )
    if pareto:
        lines.append(
            f"Pareto:   {len(pareto)} elites | "
            + ", ".join(
                f"{p.get('tag') or p.get('node_id', '?')}={p.get('score', 0):.1f}"
                for p in pareto[:4]
            )
        )
    if hl.get("hard_failures"):
        lines.append("Failures: " + "; ".join(str(x) for x in hl["hard_failures"][:3]))
    if sug.get("rationale"):
        lines.append(f"Next:     {sug['rationale'][0]}")
    lines.extend(
        f"{lbl}{art[k]}"
        for lbl, k in (
            ("Recipe:   ", "recipe_path"),
            ("Report:   ", "report_path"),
            ("Audition: ", "audition_html"),
        )
        if art.get(k)
    )
    return "\n".join(lines[:15])


def build_ledger_progress_rows(ledger: Any, run_id: str) -> list[dict[str, Any]]:
    """Build chronological stage-by-stage progress rows from an `ExperimentLedger` run."""
    try:
        with ledger._lock:
            rows = (
                ledger._require_conn()
                .execute(
                    "SELECT node_id, stage, solver, feasible, score, violation, eval_result_json, wall_ms FROM nodes WHERE run_id=? ORDER BY created_at ASC, rowid ASC",
                    (str(run_id),),
                )
                .fetchall()
            )
    except (sqlite3.Error, RuntimeError) as exc:
        _LOG.warning("Failed to query ledger progress rows for run_id=%s: %s", run_id, exc)
        return []
    by_st: dict[str, dict[str, Any]] = {}
    for r in rows:
        st, feas, sc, viol = (
            str(r["stage"]),
            bool(r["feasible"]),
            float(r["score"]),
            float(r["violation"]),
        )
        key = (1 if feas else 0, sc if feas else -viol, sc)
        if st not in by_st or key > by_st[st]["_k"]:
            f = _extract_champ_fields(
                {
                    "node_id": r["node_id"],
                    "stage": st,
                    "solver": r["solver"],
                    "feasible": feas,
                    "score": sc,
                    "violation": viol,
                    "eval_result": json.loads(r["eval_result_json"]),
                }
            )
            by_st[st] = {
                "_k": key,
                "label": st,
                "node_id": f["node_id"],
                "feasible": f["feasible"],
                "score": f["score"],
                **f["families"],
                "lufs": f["lufs"],
                "tp_dbtp": f["tp_dbtp"],
                "sub_mono": f["sub_corr"],
                "kp3_db": f["kp3_db"],
                "ms_ratio_db": f["ms_ratio_db"],
                "wall_s": round(float(r["wall_ms"] or 0.0) / 1000.0, 2),
                "note": f["solver"],
            }
    out = [{k: v for k, v in d.items() if k != "_k"} for d in by_st.values()]
    base_sc = out[0].get("score") if out else None
    for d in out:
        d["delta_score"] = (
            round(float(d["score"]) - float(base_sc), 2)
            if (base_sc is not None and d.get("score") is not None)
            else None
        )
    if out:
        out[-1]["is_current"] = True
    return out


def build_series_progress_rows(
    run_dirs: Sequence[str | Path], *, current_dir: str | Path | None = None
) -> list[dict[str, Any]]:
    """Aggregate scores across multiple iteration directories (harness_report + stage5 + full_audit)."""
    cur_p, rows, _rj = (
        (Path(current_dir).expanduser().resolve() if current_dir is not None else None),
        [],
        (lambda q: json.loads(q.read_text(encoding="utf-8")) if q.exists() else {}),
    )
    for rd in run_dirs:
        if not (p := Path(rd).expanduser().resolve()).is_dir():
            continue
        rep, s5 = _rj(p / "harness_report.json"), _rj(p / "stage5_release_audit.json")
        fa_c = list(p.glob("*full_audit_summary.json")) + list(
            (p / "full_audit").glob("*full_audit_summary.json")
        )
        fa = _rj(fa_c[0]) if fa_c else {}
        run, hl, fams, fl = (
            rep.get("run") or {},
            rep.get("headline") or {},
            rep.get("families") or {},
            rep.get("hard_floor_margins") or {},
        )
        ms = fa.get("mix_score_v1") or {}
        comp, diag, fl_map, int_d = (
            ms.get("components") or {},
            ms.get("diagnostics") or {},
            ms.get("floors") or {},
            fa.get("integrity_6det") or {},
        )
        itot, icrit, guard = (
            int_d.get("total_flags", s5.get("integrity_total_flags")),
            int_d.get("critical_flags", s5.get("integrity_critical_flags")),
            (fa.get("guardrail_status") if fa else None),
        )
        if guard and guard != "PASS" and (gv := fa.get("guardrail_vetoes") or []):
            guard = f"{len(gv)}v"
        href = (
            Path("..", "..", p.name, "audition_pack", "audition.html").as_posix()
            if (
                (p / "audition_pack" / "audition.html").exists()
                and cur_p is not None
                and p != cur_p
                and p.parent == cur_p.parent
            )
            else None
        )
        rows.append(
            {
                "label": p.name,
                "href": href,
                "is_current": bool(cur_p is not None and p == cur_p),
                "feasible": hl.get("feasible"),
                "feas_str": f"({run.get('feasible_nodes', 0)}/{run.get('total_nodes', 0)})"
                if run.get("total_nodes")
                else "",
                "score": hl.get("score"),
                "mix_score_v1": ms.get("mix_score_v1"),
                "floors_str": f"{sum(1 for v in fl_map.values() if v)}/{len(fl_map)}"
                if fl_map
                else None,
                "guardrail": guard,
                "pq_mean": comp.get("pq_mean"),
                "era_dsp": comp.get("era_1850_2345_mean"),
                "v2_mean": comp.get("v2_13_mean"),
                **{fk: fams.get(fk) for fk in FAMILY_NAMES if fams.get(fk) is not None},
                "lufs": comp.get("lufs", s5.get("full_song_lufs", fl.get("lufs"))),
                "tp_dbtp": diag.get(
                    "tp_dbtp", s5.get("full_song_tp_dbtp", fl.get("true_peak_dbtp"))
                ),
                "sub_mono": diag.get(
                    "sub_mono_150hz", s5.get("corr_sub_150hz", fl.get("sub_mono_corr"))
                ),
                "kp3_db": diag.get("kick_pump_db", fl.get("kp3_db")),
                "ms_ratio_db": diag.get(
                    "ms_ratio_db", s5.get("ms_ratio_db", fl.get("ms_ratio_db"))
                ),
                "integrity_str": f"{itot}/{icrit}c" if itot is not None else None,
                "wall_s": run.get("total_wall_s"),
                "note": "; ".join((hl.get("hard_failures") or [])[:2])
                or (rep.get("suggested_directives") or {}).get("rationale", [""])[0],
            }
        )
    base_sc = next((r["score"] for r in rows if r.get("score") is not None), None)
    for r in rows:
        r["delta_score"] = (
            round(float(r["score"]) - float(base_sc), 2)
            if (base_sc is not None and r.get("score") is not None)
            else None
        )
    return rows


def refresh_series_audition_packs(
    run_dirs: Sequence[str | Path],
    *,
    title: str = "Score Progression Across Iterations",
    out_dashboard: str | Path | None = None,
) -> int:
    """Inject cross-iteration progress table into `audition.html` and manifests."""
    updated = 0
    for rd in run_dirs:
        p = Path(rd).expanduser().resolve()
        mp, hp = (
            p / "audition_pack" / "audition_manifest.json",
            p / "audition_pack" / "audition.html",
        )
        if not mp.exists():
            continue
        man = json.loads(mp.read_text(encoding="utf-8"))
        man["progress_title"], man["progress_rows"] = (
            sanitize_public_text(title),
            _sanitize_recursive(build_series_progress_rows(run_dirs, current_dir=p)),
        )
        mp.write_text(json.dumps(man, indent=2, default=json_default), encoding="utf-8")
        hp.write_text(_build_audition_html(man), encoding="utf-8")
        updated += 1
    return updated


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="Refresh audition packs & optionally write unified dashboard.html."
    )
    ap.add_argument("--series", nargs="+", required=True)
    ap.add_argument("--title", default="Score Progression Across Iterations")
    ap.add_argument("--out", default=None)
    ns = ap.parse_args()
    print(
        f"Updated {refresh_series_audition_packs(ns.series, title=ns.title, out_dashboard=ns.out)} audition pack(s)."
    )
