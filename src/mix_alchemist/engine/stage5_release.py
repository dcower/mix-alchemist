#!/usr/bin/env python3
"""Stage-5 Real Local Full-Song Release Render, 100%-Coverage Integrity Audit & S2R Update.

Supports BOTH `.rpp` (`frozen_rpp`) and `.wav` folder (`wav_dir`) sessions:
  1. Forces 4x-OS on all JSFX modules and renders full song in exact overlap-free parallel chunks -> 24-bit WAV.
  2. Runs 100%-coverage 6-detector `full_song_integrity_audit.py` vs `ref_orig_wav` or raw `X_0` baseline.
  3. Computes full-song LUFS, 4x true peak, clips, M/S ratio, `<150 Hz` mono corr, punch, and 4-system + ISO-226 translation.
  4. Optionally records `(sim_metrics, full_song_metrics)` via `ledger.record_s2r_pair(...)`.
  5. Writes `out_dir/stage5_release_audit.json` and returns a clean summary dict.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as sig
import soundfile as sf
from reaper_kit.render import renderer as hfm
from reaper_kit.rpp import patcher

from mix_alchemist.audit import full_song_integrity_audit as fsia
from mix_alchemist.engine import dsp_utils
from mix_alchemist.engine import gates as ks
from mix_alchemist.engine.diff_recipe_compiler import default_max_ops_for_nodes
from mix_alchemist.engine.dsp_utils import inspect_jsfx_header
from mix_alchemist.engine.ledger import ExperimentLedger
from mix_alchemist.engine.reference_profiler import ReferenceProfile
from mix_alchemist.engine.song_session import SongSession

_LOG = logging.getLogger(__name__)

DEFAULT_X0_CACHE_DIR = Path.home() / ".cache" / "mix_alchemist" / "stripped_cache"
_X0_MEM_LOCK = threading.Lock()
_X0_MEM_CACHE: OrderedDict[tuple[str, int, int], tuple[np.ndarray, Path | None]] = OrderedDict()


def clear_x0_mem_cache() -> None:
    """Clear the bounded in-process `x0_stripped` baseline audio cache."""
    with _X0_MEM_LOCK:
        _X0_MEM_CACHE.clear()


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (name or "song").lower()).strip("_") or "song"


def _compute_x0_cache_key(session: SongSession, orig_g: hfm.Graph, dur_s: float) -> str:
    """Deterministic `(rpp_hash, raw_strip_hash)` key for caching full-song `x0_stripped` WAV."""
    if session.src_rpp is not None and Path(session.src_rpp).exists():
        rpp_hash = hashlib.sha256(Path(session.src_rpp).read_bytes()).hexdigest()[:24]
    else:
        rpp_hash = hashlib.sha256(
            f"{session.mode}:{session.song_name}".encode("utf-8")
        ).hexdigest()[:24]

    def _fx_sig(fxl):
        return [
            (
                str(f.get("name", "")),
                str(f.get("path") or f.get("js_path") or ""),
                bool(f.get("bypassed")),
                list(f.get("sliders") or ()),
            )
            for f in (fxl or ())
        ]

    tr_sig = [
        (
            int(tid),
            str(tr.get("stem") or ""),
            round(float(tr.get("vol", 1.0)), 6),
            bool(tr.get("muted")),
            _fx_sig(tr.get("fx")),
        )
        for tid, tr in sorted((orig_g.tracks or {}).items())
    ]
    raw_strip_hash = hashlib.sha256(
        json.dumps(
            {
                "sr": int(orig_g.sr),
                "dur_s": round(float(dur_s), 3),
                "master_fx": _fx_sig((orig_g.master or {}).get("fx")),
                "tracks": tr_sig,
            },
            sort_keys=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()[:24]
    return hashlib.sha256(f"v2|{rpp_hash}|{raw_strip_hash}".encode("utf-8")).hexdigest()[:16]


def _load_or_render_x0_baseline(
    orig_g: hfm.Graph,
    session: SongSession,
    dur_s: float,
    *,
    chunk_s: float,
    preroll_s: float,
    workers: int,
    cache_dir: str | Path | None = None,
    reuse_cached_x0: bool = True,
) -> tuple[np.ndarray, bool, Path | None]:
    """Load cached `x0_stripped` full-song WAV (RAM LRU or disk) or render & atomically persist."""
    cdir = (
        Path(cache_dir).expanduser().resolve()
        if cache_dir is not None
        else (
            DEFAULT_X0_CACHE_DIR
            if (dur_s >= 30.0 and DEFAULT_X0_CACHE_DIR.parent.exists())
            else None
        )
    )
    exp_n, sr = max(1, int(round(float(dur_s) * int(orig_g.sr)))), int(orig_g.sr)
    ckey = _compute_x0_cache_key(session, orig_g, dur_s)
    mkey = (ckey, exp_n, sr)
    if reuse_cached_x0:
        with _X0_MEM_LOCK:
            if mkey in _X0_MEM_CACHE:
                _X0_MEM_CACHE.move_to_end(mkey)
                arr_m, path_m = _X0_MEM_CACHE[mkey]
                return arr_m, True, path_m
    wav_c: Path | None = None
    if cdir is not None:
        cdir.mkdir(parents=True, exist_ok=True)
        wav_c = cdir / f"x0_{_slugify(session.song_name)}_{ckey}.wav"
        if reuse_cached_x0 and wav_c.exists():
            try:
                info = sf.info(str(wav_c))
                if int(info.samplerate) == sr and abs(int(info.frames) - exp_n) <= sr:
                    arr, _ = sf.read(str(wav_c), dtype="float32", always_2d=True)
                    arr = dsp_utils.ensure_stereo_f32(arr)
                    arr = np.ascontiguousarray(
                        arr[:exp_n]
                        if len(arr) >= exp_n
                        else np.pad(arr, ((0, exp_n - len(arr)), (0, 0))),
                        dtype=np.float32,
                    )
                    with _X0_MEM_LOCK:
                        _X0_MEM_CACHE[mkey] = (arr, wav_c)
                        if len(_X0_MEM_CACHE) > 2:
                            _X0_MEM_CACHE.popitem(last=False)
                    return arr, True, wav_c
            except (OSError, RuntimeError, sf.LibsndfileError) as exc:
                _LOG.warning("Failed reading cached x0 baseline %s (%s); re-rendering", wav_c, exc)
    x0, _ = render_full_song_parallel(
        _enforce_4x_os(orig_g), dur_s, chunk_s=chunk_s, preroll_s=preroll_s, workers=workers
    )
    if (pk := float(np.max(np.abs(x0)))) > 0.92:
        x0 = (x0 * (0.89 / pk)).astype(np.float32, copy=False)
    if wav_c is not None:
        tmp_p = wav_c.with_name(f".{wav_c.name}.{os.getpid()}.tmp.wav")
        try:
            sf.write(str(tmp_p), np.clip(x0, -1.0, 1.0), sr, subtype="PCM_24")
            os.replace(tmp_p, wav_c)
        except (OSError, RuntimeError, sf.LibsndfileError) as exc:
            _LOG.warning("Failed persisting x0 baseline cache %s: %s", wav_c, exc)
            if tmp_p.exists():
                tmp_p.unlink(missing_ok=True)
            wav_c = None
    with _X0_MEM_LOCK:
        _X0_MEM_CACHE[mkey] = (x0, wav_c)
        if len(_X0_MEM_CACHE) > 2:
            _X0_MEM_CACHE.popitem(last=False)
    return x0, False, wav_c


def _enforce_4x_os(graph: hfm.Graph) -> hfm.Graph:
    """Return cloned `Graph` with every discovered JSFX oversampling slider forced to 4x-OS (`0.0`)."""
    g = graph.clone()
    for flist in [g.master.get("fx") or []] + [tr.get("fx") or [] for tr in g.tracks.values()]:
        for fx in flist:
            if fx.get("kind") != "js" or not fx.get("path"):
                continue
            os_num = inspect_jsfx_header(str(fx["path"])).get("os_slider_num")
            if os_num is None:
                continue
            si = int(os_num) - 1
            sl = list(fx.get("sliders") or [])
            sl.extend([None] * max(0, si + 1 - len(sl)))
            sl[si] = 0.0
            fx["sliders"] = sl
    return g


def render_full_song_parallel(
    graph: hfm.Graph,
    dur_s: float,
    *,
    chunk_s: float = 45.0,
    preroll_s: float = 3.0,
    workers: int = 10,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Render full `[0, dur_s)` in exact overlap-free parallel chunks via `headless_frozen_mix`."""
    t0, sr = time.perf_counter(), int(graph.sr)
    total_frames = max(1, int(round(float(dur_s) * sr)))
    chunk_frames = max(1, int(round(max(1.0, float(chunk_s)) * sr)))
    eff_preroll_s = max(0, int(round(max(0.0, float(preroll_s)) * sr))) / float(sr)
    specs = [(c, min(chunk_frames, total_frames - c)) for c in range(0, total_frames, chunk_frames)]
    eff_w = min(max(1, int(workers)), len(specs), max(1, os.cpu_count() or 4))

    postroll_n = max(0, int(round(0.25 * sr)))

    def _one(spec: tuple[int, int]) -> tuple[int, int, np.ndarray]:
        c_pos, take = spec
        post_n = min(postroll_n, max(0, total_frames - (c_pos + take)))
        ren = hfm.Renderer(
            preroll_s=eff_preroll_s, cache_mb=0.0, volatile=(), disk_cache_dir=None, threads=1
        )
        try:
            buf = ren.render(
                graph, c_pos / float(sr), (take + post_n) / float(sr), return_premaster=False
            )["mix"]
        finally:
            ren.close()
        arr = dsp_utils.ensure_stereo_f32(buf)
        arr = arr[:take] if len(arr) >= take else np.pad(arr, ((0, take - len(arr)), (0, 0)))
        return c_pos, take, np.ascontiguousarray(arr, dtype=np.float32)

    out = np.empty((total_frames, 2), dtype=np.float32)
    if eff_w <= 1 or len(specs) <= 1:
        for sp in specs:
            c_pos, take, blk = _one(sp)
            out[c_pos : c_pos + take] = blk
    else:
        with ThreadPoolExecutor(max_workers=eff_w) as ex:
            for c_pos, take, blk in ex.map(_one, specs):
                out[c_pos : c_pos + take] = blk

    stats = {
        "sr": sr,
        "duration_s": round(total_frames / float(sr), 4),
        "total_frames": total_frames,
        "chunk_s": round(chunk_frames / float(sr), 3),
        "preroll_s": round(eff_preroll_s, 4),
        "n_chunks": len(specs),
        "workers": eff_w,
        "render_wall_s": round(time.perf_counter() - t0, 3),
    }
    return out, stats


def _extract_full_song_metrics(audio: np.ndarray, sr: int) -> dict[str, Any]:
    """Compute full-song LUFS, TP, clips, M/S, <150 Hz corr, punch, and 4-system/ISO-226 translation."""
    x32 = dsp_utils.ensure_stereo_f32(audio)
    n, clips = len(x32), int(np.sum(np.abs(x32) >= 0.99999))
    if n <= 120 * sr:
        d = dsp_utils.extract_window_dsp(x32, sr=sr)
        return {
            "full_song_lufs": float(d["lufs"]),
            "full_song_tp_dbtp": float(d["true_peak_dbtp"]),
            "clips": clips,
            "flat_top_clip_pct": float(d["flat_top_clip_pct"]),
            "plr_db": float(d["plr_db"]),
            "ms_ratio_db": float(d["ms_ratio_db"]),
            "corr_full": float(d["corr_full"]),
            "corr_sub_150hz": float(d["corr_sub_150hz"]),
            "fenton_lee_punch_db": float(d["fenton_lee_punch_db"]),
            "kick_pump_db": float(d["kick_pump_db"]),
            "sharpness_proxy": float(d["sharpness_proxy"]),
            "translation_targets": d["translation_targets"],
        }

    # Memory-safe streaming path for long songs (>2 min) reusing exact dsp_utils math
    lufs, tp = dsp_utils.measure_lufs(x32, sr=sr), dsp_utils.compute_fast_true_peak_dbtp(x32)
    blk_n, nfft = 60 * sr, 4096
    sum_ll = sum_rr = sum_lr = sum_mm = sum_ss = w_tot = 0.0
    pm_acc = ps_acc = freqs_ref = None
    punch_v, kp_v, sharp_v = [], [], []

    for s0 in range(0, n, blk_n):
        seg = x32[s0 : min(n, s0 + blk_n)]
        if len(seg) < nfft:
            continue
        l_ch, r_ch = seg[:, 0], seg[:, 1]
        mid, side = 0.5 * (l_ch + r_ch), 0.5 * (l_ch - r_ch)
        sum_ll += float(np.dot(l_ch, l_ch))
        sum_rr += float(np.dot(r_ch, r_ch))
        sum_lr += float(np.dot(l_ch, r_ch))
        sum_mm += float(np.dot(mid, mid))
        sum_ss += float(np.dot(side, side))
        freqs, pm_c = sig.welch(mid, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
        _, ps_c = sig.welch(side, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
        w = float(len(seg))
        if pm_acc is None:
            freqs_ref, pm_acc, ps_acc = (
                freqs,
                pm_c.astype(np.float64) * w,
                ps_c.astype(np.float64) * w,
            )
        else:
            pm_acc += pm_c.astype(np.float64) * w
            ps_acc += ps_c.astype(np.float64) * w
        w_tot += w
        sub = seg[: min(len(seg), 15 * sr)]
        if float(np.mean(sub * sub)) > 1e-6:
            sd = dsp_utils.extract_window_dsp(sub, sr=sr)
            punch_v.append(float(sd["fenton_lee_punch_db"]))
            kp_v.append(float(sd["kick_pump_db"]))
            sharp_v.append(float(sd["sharpness_proxy"]))

    assert freqs_ref is not None and pm_acc is not None and ps_acc is not None
    pm, ps = (
        np.maximum(pm_acc / max(w_tot, 1.0), 1e-24),
        np.maximum(ps_acc / max(w_tot, 1.0), 1e-24),
    )
    corr_full = float(np.clip(sum_lr / math.sqrt(max(sum_ll * sum_rr, 1e-24)), -1.0, 1.0))
    ms_ratio_db = 10.0 * math.log10(max(sum_ss, 1e-18) / max(sum_mm, 1e-18))
    p_st, p_mo = 0.5 * (sum_ll + sum_rr) / max(n, 1), sum_mm / max(n, 1)
    m_sub = (freqs_ref >= 15.0) & (freqs_ref <= 150.0)
    pm_s, ps_s = float(np.sum(pm[m_sub])), float(np.sum(ps[m_sub]))
    corr_sub = (
        float(np.clip((pm_s - ps_s) / max(pm_s + ps_s, 1e-24), -1.0, 1.0))
        if np.any(m_sub)
        else corr_full
    )
    return {
        "full_song_lufs": round(float(lufs), 3),
        "full_song_tp_dbtp": round(float(tp), 3),
        "clips": clips,
        "flat_top_clip_pct": round(float(dsp_utils._flat_top_clip_pct(x32)), 5),
        "plr_db": round(tp - lufs, 3) if lufs > -69.0 else 12.0,
        "ms_ratio_db": round(float(ms_ratio_db), 3),
        "corr_full": round(corr_full, 4),
        "corr_sub_150hz": round(corr_sub, 4),
        "fenton_lee_punch_db": round(float(np.mean(punch_v)) if punch_v else 0.0, 3),
        "kick_pump_db": round(float(np.mean(kp_v)) if kp_v else 0.0, 3),
        "sharpness_proxy": round(float(np.mean(sharp_v)) if sharp_v else 1.5, 4),
        "translation_targets": dsp_utils.compute_translation_targets_from_psd(
            freqs_ref, pm, p_st, p_mo, sr=sr
        ),
    }


def _extract_ref_translation(profile: ReferenceProfile | None) -> dict[str, Any] | None:
    if profile is None:
        return None
    st = getattr(profile, "strata", None) or getattr(profile, "strata_targets", None) or {}
    for key in ("peak", "mid", "body", "quiet"):
        if isinstance(st.get(key), dict) and "translation_targets" in st[key]:
            return st[key]["translation_targets"]
    return getattr(profile, "translation_targets", None)


def _extract_sim_metrics_from_node(node: dict[str, Any] | None) -> dict[str, Any]:
    """Aggregate sim metrics across evaluated sections from a ledger node for S2R calibration."""
    if not node:
        return {}
    m = (node.get("eval_result") or {}).get("metrics") or {}
    secs = m.get("sections") or {}
    if secs:
        dsps = [v.get("dsp") or {} for v in secs.values() if isinstance(v, dict) and v.get("dsp")]
        if dsps:

            def _vs(k: str) -> list[float]:
                return [
                    float(d[k])
                    for d in dsps
                    if k in d and d[k] is not None and math.isfinite(float(d[k]))
                ]

            agg = (
                ("lufs", np.mean, 3),
                ("true_peak_dbtp", np.max, 3),
                ("plr_db", np.mean, 3),
                ("ms_ratio_db", np.mean, 3),
                ("corr_sub_150hz", np.min, 4),
                ("fenton_lee_punch_db", np.mean, 3),
                ("kick_pump_db", np.max, 3),
            )
            return {k: round(float(fn(v)), nd) for k, fn, nd in agg if (v := _vs(k))}
    dsp = m.get("dsp") or {}
    return {
        k: dsp[k]
        for k in (
            "lufs",
            "true_peak_dbtp",
            "plr_db",
            "ms_ratio_db",
            "corr_sub_150hz",
            "fenton_lee_punch_db",
            "kick_pump_db",
        )
        if k in dsp
    }


def _load_kick_stem_for_release(
    graph: hfm.Graph,
    session: SongSession,
    total_frames: int,
    sr: int,
    kick_wav: str | Path | None = None,
) -> np.ndarray | None:
    """Fast-path load of full-song kick stem WAV (from explicit path or frozen track stem) aligned to song frames."""
    cand_path: Path | None = Path(kick_wav).expanduser().resolve() if kick_wav is not None else None
    stem_pos_s = 0.0
    if cand_path is None or not cand_path.exists():
        cand_path = None
        sub = getattr(session, "sub_bus_tracks", None) or {}
        ktid = sub.get("kick")
        if ktid is None:
            kt = session.track_for_role("kick")
            if (
                kt is not None
                and int(kt) != 0
                and int(kt) != int((session.bus_tracks or {}).get("drums", -1))
            ):
                ktid = int(kt)
        if ktid is not None:
            tid_int = int((graph.orig_to_tid or {}).get(int(ktid), int(ktid)))
            tr = (graph.tracks or {}).get(tid_int) or (graph.tracks or {}).get(int(ktid)) or {}
            sp = tr.get("stem")
            if sp and Path(str(sp)).expanduser().exists():
                cand_path = Path(str(sp)).expanduser().resolve()
                stem_pos_s = float(tr.get("stem_pos", 0.0) or 0.0) - float(
                    getattr(graph, "song_t0", 0.0) or 0.0
                )
    if cand_path is None or not cand_path.exists():
        return None
    try:
        arr, k_sr = sf.read(str(cand_path), dtype="float32", always_2d=True)
        arr = dsp_utils.ensure_stereo_f32(arr)
        if int(k_sr) != int(sr) and len(arr) > 0:
            arr = sig.resample_poly(arr, int(sr), int(k_sr), axis=0).astype(np.float32)
        out = np.zeros((total_frames, 2), dtype=np.float32)
        off = int(round(stem_pos_s * sr))
        src_s, dst_s = max(0, -off), max(0, off)
        take = min(len(arr) - src_s, total_frames - dst_s)
        if take > 0:
            out[dst_s : dst_s + take] = arr[src_s : src_s + take]
        return out if float(np.max(np.abs(out))) > 1e-4 else None
    except (OSError, RuntimeError, sf.LibsndfileError, ValueError) as exc:
        _LOG.warning("Failed loading kick stem for release KP3 telemetry: %s", exc)
        return None


def _compute_fullsong_steady_groove_kp3(
    mix_f32: np.ndarray,
    sr: int,
    *,
    kick_f32: np.ndarray | None = None,
    orig_f32: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute stem-aware full-song steady-groove `kp3_5ms` telemetry (v5 `full_cln_5ms`, rho=+0.857)."""
    ref_x = orig_f32 if orig_f32 is not None else mix_f32
    probes = ks.discover_steady_groove_probes(ref_x, kick_f32, sr, n_probes=0)
    if not probes:
        det = ks.compute_kick_pump_detail(mix_f32, sr=sr, kick=kick_f32)
        return {
            "kp3_steady_5ms": float(det["kp3_5ms"]),
            "kp3_25ms_delta": 0.0,
            "kp3_hp160_delta": 0.0,
            "kp3_hp160_max": float(det["kp3_hp160"]),
            "n_windows": 1,
            "source": "stem_full" if kick_f32 is not None else "mono_full",
        }
    k5_l, d25_l, dhp_l, khp_l = [], [], [], []
    n = len(mix_f32)
    for pr in probes:
        i0, i1 = (
            max(0, int(round(pr["start_s"] * sr))),
            min(n, int(round((pr["start_s"] + pr["dur_s"]) * sr))),
        )
        if i1 - i0 < sr:
            continue
        k_seg = kick_f32[i0:i1] if (kick_f32 is not None and i1 <= len(kick_f32)) else None
        det = ks.compute_kick_pump_detail(mix_f32[i0:i1], sr=sr, kick=k_seg)
        if int(det["n_peaks"]) < 3:
            continue
        k5_l.append(float(det["kp3_5ms"]))
        khp_l.append(float(det["kp3_hp160"]))
        if orig_f32 is not None:
            d25_l.append(float(det["kp3_25ms"]) - float(pr["orig_kp3_25ms"]))
            dhp_l.append(float(det["kp3_hp160"]) - float(pr["orig_kp3_hp160"]))
    return {
        "kp3_steady_5ms": round(float(np.mean(k5_l)), 3) if k5_l else 0.0,
        "kp3_25ms_delta": round(float(np.mean(d25_l)), 4) if d25_l else 0.0,
        "kp3_hp160_delta": round(float(np.mean(dhp_l)), 4) if dhp_l else 0.0,
        "kp3_hp160_max": round(float(max(khp_l)), 3) if khp_l else 0.0,
        "n_windows": len(k5_l),
        "source": "stem_steady_groove" if kick_f32 is not None else "mono_steady_groove",
    }


def _score_f_trans(
    trans_cand: dict[str, Any],
    trans_ref: dict[str, Any],
    true_peak_dbtp: float,
    *,
    sharpness_hf_crest: float = 0.0,
    corr_sub_150hz: float = 0.90,
) -> tuple[float, dict[str, Any]]:
    pm_c, pm_r = trans_cand["phone_mono"], trans_ref["phone_mono"]
    mid6_rmse = math.sqrt(
        float(
            np.mean(
                (
                    np.asarray(pm_c["mid6_profile_db"], dtype=np.float64)
                    - np.asarray(pm_r["mid6_profile_db"], dtype=np.float64)
                )
                ** 2
            )
        )
    )
    sc_phone = float(
        np.clip(
            100.0
            - 12.0
            * max(0.0, max(0.0, float(pm_r["mono_drop_db"]) - float(pm_c["mono_drop_db"])) - 0.4)
            - 8.0 * max(0.0, mid6_rmse - 1.2)
            - 18.0 * max(0.0, 0.85 - float(corr_sub_150hz)),
            0.0,
            100.0,
        )
    )
    car_diff = float(trans_cand["car_cabin"]["boom_50_120_vs_mid_db"]) - float(
        trans_ref["car_cabin"]["boom_50_120_vs_mid_db"]
    )
    car_under = max(0.0, -3.0 - car_diff)
    sc_car, w_car = (
        float(np.clip(100.0 - 9.0 * max(0.0, abs(car_diff) - 1.5) - 6.0 * car_under, 0.0, 100.0)),
        0.18 + min(0.10, 0.04 * car_under),
    )
    ec, er, ic, ir = (
        trans_cand["earbuds_harman"],
        trans_ref["earbuds_harman"],
        trans_cand["iso226_60spl"],
        trans_ref["iso226_60spl"],
    )
    sc_ear = float(
        np.clip(
            100.0
            - 10.0
            * max(
                0.0, float(ec["harsh_3k_6k_vs_mid_db"]) - float(er["harsh_3k_6k_vs_mid_db"]) - 1.0
            )
            - 45.0 * max(0.0, float(ec["sharpness_proxy"]) - float(er["sharpness_proxy"]) - 0.15),
            0.0,
            100.0,
        )
    )
    sc_iso = float(
        np.clip(
            100.0
            - 9.0
            * max(0.0, float(ir["low_to_mid_60spl_db"]) - float(ic["low_to_mid_60spl_db"]) - 1.5)
            - 11.0
            * max(
                0.0,
                float(ir["harmonic_2f_to_mid_60spl_db"])
                - float(ic["harmonic_2f_to_mid_60spl_db"])
                - 1.5,
            )
            - 14.0
            * max(0.0, float(ir["low_survival_drop_db"]) - float(ic["low_survival_drop_db"]) - 0.8),
            0.0,
            100.0,
        )
    )
    sc_tp = float(
        np.clip(
            100.0
            - 25.0 * max(0.0, (true_peak_dbtp + 0.55 + 0.15 * max(0.0, sharpness_hf_crest)) + 0.4),
            0.0,
            100.0,
        )
    )
    sc_a, ws = (
        np.asarray([sc_phone, sc_car, sc_ear, sc_iso, sc_tp], dtype=np.float64),
        np.asarray([0.24, w_car, 0.22, 0.22, 0.14], dtype=np.float64),
    )
    ws /= max(float(np.sum(ws)), 1e-12)
    m_lin = float(np.sum(ws * sc_a))
    def_v = 100.0 - sc_a
    m_cheb = 100.0 - float(
        np.max(def_v)
        + math.log(
            max(
                float(
                    np.sum(
                        ws
                        * np.exp(np.clip(3.0 * (def_v - float(np.max(def_v))) / 25.0, -40.0, 0.0))
                    )
                ),
                1e-12,
            )
        )
        * 25.0
        / 3.0
    )
    return round(float(np.clip(0.55 * m_lin + 0.45 * m_cheb, 0.0, 100.0)), 3), {
        "phone_mono": round(sc_phone, 2),
        "car_cabin": round(sc_car, 2),
        "earbuds_harman": round(sc_ear, 2),
        "iso226_60spl": round(sc_iso, 2),
        "lossy_tp_margin": round(sc_tp, 2),
        "iso226_metrics": ic,
        "car_low_cut_weight": round(w_car, 3),
    }


def _resolve_stage5_obj_v4_neutral(
    ac: dict[str, Any],
    profile: ReferenceProfile | None,
    sr: int,
    *,
    explicit_val: float | None = None,
    node: dict[str, Any] | None = None,
) -> tuple[float | None, str]:
    if explicit_val is not None and math.isfinite(float(explicit_val)):
        return round(float(explicit_val), 4), "explicit"
    m = ((node or {}).get("eval_result") or {}).get("metrics") or {}
    if m.get("obj_v4_neutral") is not None and math.isfinite(float(m["obj_v4_neutral"])):
        return round(float(m["obj_v4_neutral"]), 4), "ledger_node"
    return None, "unavailable"


def run_stage5_local_release(
    graph: hfm.Graph,
    session: SongSession,
    profile: ReferenceProfile | None,
    out_dir: str | Path,
    ledger: ExperimentLedger | None = None,
    run_id: str | None = None,
    node_id: str | None = None,
    workers: int = 10,
    ref_orig_wav: str | Path | None = None,
    ref_orig_graph: hfm.Graph | None = None,
    chunk_s: float = 45.0,
    preroll_s: float = 3.0,
    kick_wav: str | Path | None = None,
    obj_v4_neutral: float | None = None,
    x0_cache_dir: str | Path | None = None,
    skip_audit: bool = False,
) -> dict[str, Any]:
    """Run full-song local 4x-OS parallel render, 100%-coverage 6-detector audit, translation & S2R update."""
    t_all = time.perf_counter()
    out_p = Path(out_dir).expanduser().resolve()
    (out_p / "renders").mkdir(parents=True, exist_ok=True)
    slug = _slugify(session.song_name)
    wav_path, audit_path = (
        out_p / "renders" / f"{slug}_master.wav",
        out_p / "stage5_release_audit.json",
    )
    dur_s = float(session.duration_s if session.duration_s > 0.0 else graph.song_len)
    if dur_s <= 0.0:
        raise ValueError(f"Invalid song duration for Stage-5 release render: {dur_s}")

    # 1. Parallel 4x-OS overlap-free full-song render -> 24-bit WAV
    g_rel = _enforce_4x_os(graph)
    mix_f32, render_stats = render_full_song_parallel(
        g_rel, dur_s, chunk_s=chunk_s, preroll_s=preroll_s, workers=workers
    )
    sr = int(g_rel.sr)
    sf.write(str(wav_path), np.clip(mix_f32, -1.0, 1.0), sr, subtype="PCM_24")

    # 2. Full-song acoustic + 4-system / ISO-226 60 dB SPL translation metrics
    ac = _extract_full_song_metrics(mix_f32, sr=sr)
    trans: dict[str, Any] = dict(ac["translation_targets"])
    if (ref_t := _extract_ref_translation(profile)) is not None:
        ft_sc, ft_det = _score_f_trans(
            ac["translation_targets"],
            ref_t,
            true_peak_dbtp=ac["full_song_tp_dbtp"],
            sharpness_hf_crest=max(0.0, ac["sharpness_proxy"] - 1.8),
            corr_sub_150hz=ac["corr_sub_150hz"],
        )
        trans["f_trans_score"], trans["scores"] = ft_sc, ft_det

    # 3. 100%-coverage 6-detector integrity audit vs `ref_orig_wav` or cached `x0_stripped` baseline
    t_aud, orig_f32_for_kp3, x0_cache_hit, x0_cache_p = time.perf_counter(), None, False, None
    if skip_audit:
        ref_src = "skipped"
        integrity = {
            "total_flags": 0,
            "critical_flags": 0,
            "high_flags": 0,
            "counts_by_detector": {},
            "coverage_pct": 0.0,
            "flags": [],
        }
        audit_wall_s = 0.0
        kp3_legacy_stft = float(ac["kick_pump_db"])
        kp3_steady_5ms = kp3_legacy_stft
        kp3_steady_detail = {
            "kp3_steady_5ms": kp3_steady_5ms,
            "kp3_25ms_delta": 0.0,
            "kp3_hp160_delta": 0.0,
            "kp3_hp160_max": 0.0,
            "n_windows": 0,
            "source": "skipped",
        }
    else:
        if ref_orig_wav is not None and Path(ref_orig_wav).expanduser().exists():
            ref_p = Path(ref_orig_wav).expanduser().resolve()
            ref_src = str(ref_p)
            integrity = fsia.audit_audio_integrity(
                mix_f32,
                None,
                sr=sr,
                orig_ctx=fsia.load_or_build_reference_context(ref_p, sr=sr),
                label=slug,
                orig_wav_path=ref_p,
                mix_wav_path=wav_path,
            )
        else:
            orig_g = ref_orig_graph if ref_orig_graph is not None else session.base_graph
            ref_src = "x0_stripped_graph" if ref_orig_graph is not None else "x0_base_graph"
            if graph is orig_g:
                orig_f32_for_kp3 = mix_f32
            else:
                orig_f32_for_kp3, x0_cache_hit, x0_cache_p = _load_or_render_x0_baseline(
                    orig_g,
                    session,
                    dur_s,
                    chunk_s=chunk_s,
                    preroll_s=preroll_s,
                    workers=workers,
                    cache_dir=x0_cache_dir,
                )
            if x0_cache_p is not None and x0_cache_p.exists():
                integrity = fsia.audit_audio_integrity(
                    mix_f32,
                    None,
                    sr=sr,
                    orig_ctx=fsia.load_or_build_reference_context(x0_cache_p, sr=sr),
                    label=slug,
                    orig_wav_path=x0_cache_p,
                    mix_wav_path=wav_path,
                )
            else:
                integrity = fsia.audit_audio_integrity(
                    mix_f32, orig_f32_for_kp3, sr=sr, label=slug, mix_wav_path=wav_path
                )
        audit_wall_s = round(time.perf_counter() - t_aud, 3)

        # 3b. v5 Stem-aware full-song steady-groove KP3 telemetry (replaces legacy STFT when kick stem is available)
        kick_f32 = _load_kick_stem_for_release(g_rel, session, len(mix_f32), sr, kick_wav=kick_wav)
        kp3_legacy_stft = float(ac["kick_pump_db"])
        kp3_steady_detail = _compute_fullsong_steady_groove_kp3(
            mix_f32, sr, kick_f32=kick_f32, orig_f32=orig_f32_for_kp3
        )
        kp3_steady_5ms = float(kp3_steady_detail["kp3_steady_5ms"])
        if kick_f32 is not None:
            ac["kick_pump_db"] = kp3_steady_5ms

    int_tot, int_crit, int_high = (
        int(integrity["total_flags"]),
        int(integrity["critical_flags"]),
        int(integrity["high_flags"]),
    )

    # 4. Online Sim-to-Real ledger update & ObjectiveV4 stationary neutral telemetry
    s2r_id: int | None = None
    node_doc = (
        ledger.get_node(str(node_id)) if (ledger is not None and node_id is not None) else None
    )
    v4_neutral, v4_neutral_src = _resolve_stage5_obj_v4_neutral(
        ac, profile, sr, explicit_val=obj_v4_neutral, node=node_doc
    )
    if ledger is not None and node_id is not None:
        sim_m = _extract_sim_metrics_from_node(node_doc)
        live_m = {
            "lufs": ac["full_song_lufs"],
            "true_peak_dbtp": ac["full_song_tp_dbtp"],
            "plr_db": ac["plr_db"],
            "ms_ratio_db": ac["ms_ratio_db"],
            "corr_sub_150hz": ac["corr_sub_150hz"],
            "fenton_lee_punch_db": ac["fenton_lee_punch_db"],
            "kick_pump_db": ac["kick_pump_db"],
            "kp3_steady_5ms": kp3_steady_5ms,
            "clips": ac["clips"],
            "integrity_total_flags": int_tot,
            "integrity_critical_flags": int_crit,
        }
        s2r_id = int(ledger.record_s2r_pair(session.song_name, str(node_id), sim_m, live_m))

    # 4b. Automatic recipe lint certification (when out_dir/recipe.json is present)
    recipe_lint: dict[str, Any] = {"checked": False, "errors": 0, "warnings": 0}
    rec_p = out_p / "recipe.json"
    if rec_p.exists():
        try:
            rec_obj = json.loads(rec_p.read_text(encoding="utf-8"))
            rpp_ref = (
                session.src_rpp
                if (session.src_rpp is not None and session.src_rpp.exists())
                else None
            )
            n_tracks = (
                len(g_rel.tracks) if hasattr(g_rel, "tracks") and g_rel.tracks is not None else 0
            )
            eff_max_ops = default_max_ops_for_nodes(n_tracks)
            lres = patcher.lint_recipe(
                rec_obj, str(rpp_ref) if rpp_ref is not None else None, max_ops=eff_max_ops
            )
            errs, warns = list(lres.get("errors") or []), list(lres.get("warnings") or [])
            recipe_lint = {
                "checked": True,
                "errors": len(errs),
                "warnings": len(warns),
                "error_msgs": errs[:5],
                "warning_msgs": warns[:5],
            }
        except (OSError, json.JSONDecodeError, ValueError, KeyError) as exc:
            _LOG.warning("Stage-5 recipe lint failed for %s: %s", rec_p, exc)
            recipe_lint = {"checked": False, "errors": 0, "warnings": 1, "note": str(exc)[:160]}

    summary: dict[str, Any] = {
        "song_name": session.song_name,
        "session_mode": session.mode,
        "run_id": run_id,
        "node_id": node_id,
        "wav_path": str(wav_path),
        "audit_json_path": str(audit_path),
        "wall_s": round(time.perf_counter() - t_all, 3),
        "full_song_lufs": ac["full_song_lufs"],
        "full_song_tp_dbtp": ac["full_song_tp_dbtp"],
        "clips": ac["clips"],
        "flat_top_clip_pct": ac["flat_top_clip_pct"],
        "plr_db": ac["plr_db"],
        "ms_ratio_db": ac["ms_ratio_db"],
        "corr_full": ac["corr_full"],
        "corr_sub_150hz": ac["corr_sub_150hz"],
        "fenton_lee_punch_db": ac["fenton_lee_punch_db"],
        "kick_pump_db": ac["kick_pump_db"],
        "kp3_steady_5ms": kp3_steady_5ms,
        "kp3_steady_detail": kp3_steady_detail,
        "kick_pump_legacy_stft_db": round(kp3_legacy_stft, 3),
        "obj_v4_neutral": v4_neutral,
        "obj_v4_neutral_source": v4_neutral_src,
        "integrity_total_flags": int_tot,
        "integrity_critical_flags": int_crit,
        "integrity_high_flags": int_high,
        "integrity_counts": dict(integrity["counts_by_detector"]),
        "translation": trans,
        "s2r_pair_id": s2r_id,
        "render_stats": render_stats,
        "recipe_lint": recipe_lint,
        "x0_cache_hit": bool(x0_cache_hit),
        "x0_cache_path": (str(x0_cache_p) if x0_cache_p is not None else None),
        "audit_skipped": bool(skip_audit),
        "passed": bool(
            ac["clips"] == 0
            and int_crit == 0
            and ac["full_song_tp_dbtp"] <= -0.8
            and int(recipe_lint.get("errors", 0)) == 0
        ),
    }
    audit_doc = {
        **summary,
        "ref_orig_source": ref_src,
        "integrity_wall_s": audit_wall_s,
        "integrity_coverage_pct": float(integrity.get("coverage_pct", 100.0)),
        "integrity_flags": list(integrity.get("flags", [])),
    }
    audit_path.write_text(
        json.dumps(audit_doc, indent=2, default=dsp_utils.json_default) + "\n", encoding="utf-8"
    )
    return summary
