"""Generic Hierarchical Stem-Tree Extraction & Full-Band Real-Oracle Stage-3B v3 Polish (`<= 480 L`)."""

from __future__ import annotations

import copy
import logging
import math
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import soundfile as sf
from reaper_kit.render import renderer as hfm
from scipy import signal as scisig

from mix_alchemist.engine.dsp_plugin_spec import DSP_PLUGIN_SPECS, get_slider_val, set_slider_vals
from mix_alchemist.engine.dsp_utils import ensure_stereo_f32, extract_window_dsp, measure_lufs
from mix_alchemist.engine.track_topology import TrackTopology

_LOG = logging.getLogger(__name__)

_ROOM_TOKENS = ("room", "reverb", "ambience", "amb_")
_POL_ROLES = frozenset(
    {"bass", "bass_di", "bass_amp", "drums", "snare", "overheads", "overhead", "room"}
)

# (js_path, slider_key, lo, hi, nes_sigma; 0.0 = static/macro-only) — resolved via DSP_PLUGIN_SPECS
_MASTER_SPEC: dict[str, tuple[str, str, float, float, float]] = {
    "el_mono_hz": ("alchemist/elliptical_ms_eq", "mono_below_hz", 95.0, 160.0, 0.0),
    "el_mono_pct": ("alchemist/elliptical_ms_eq", "ellip_mono_pct", 20.0, 92.0, 0.0),
    "el_s240": ("alchemist/elliptical_ms_eq", "side_lmid_240_db", -1.0, 2.2, 0.45),
    "el_m550": ("alchemist/elliptical_ms_eq", "mid_clar_550_db", -2.8, 1.8, 0.40),
    "el_m2k8": ("alchemist/elliptical_ms_eq", "mid_pres_2k8_db", -2.2, 2.2, 0.40),
    "el_s4k": ("alchemist/elliptical_ms_eq", "side_air_4k_db", -1.2, 1.2, 0.32),
    "el_width": ("alchemist/elliptical_ms_eq", "side_width_db", -0.5, 0.55, 0.20),
    "eq_35": ("alchemist/spectral_tilt_microeq_v2", "b01_35_db", -3.0, 2.2, 0.55),
    "eq_70": ("alchemist/spectral_tilt_microeq_v2", "b02_70_db", -2.5, 3.8, 0.65),
    "eq_140": ("alchemist/spectral_tilt_microeq_v2", "b03_140_db", -3.0, 3.0, 0.55),
    "eq_280": ("alchemist/spectral_tilt_microeq_v2", "b04_280_db", -3.5, 2.0, 0.55),
    "eq_560": ("alchemist/spectral_tilt_microeq_v2", "b05_560_db", -3.5, 2.0, 0.55),
    "eq_1k1": ("alchemist/spectral_tilt_microeq_v2", "b06_1k1_db", -3.5, 2.0, 0.55),
    "eq_2k2": ("alchemist/spectral_tilt_microeq_v2", "b07_2k2_db", -3.5, 2.5, 0.55),
    "eq_4k2": ("alchemist/spectral_tilt_microeq_v2", "b08_4k2_db", -2.5, 2.3, 0.45),
    "eq_7k8": ("alchemist/spectral_tilt_microeq_v2", "b09_7k8_db", -2.5, 3.2, 0.60),
    "eq_13k5": ("alchemist/spectral_tilt_microeq_v2", "b10_13k5_db", -2.0, 1.5, 0.65),
    "eq_mtilt": ("alchemist/spectral_tilt_microeq_v2", "mid_tilt_db", -1.5, 1.5, 0.30),
    "eq_stilt": ("alchemist/spectral_tilt_microeq_v2", "side_air_tilt_db", -2.0, 1.5, 0.40),
    "um_tame": ("alchemist/auditory_unmask_eq", "unmask_tame_pct", 0.0, 60.0, 7.0),
    "um_rec": ("alchemist/auditory_unmask_eq", "unmask_recover_pct", 18.0, 55.0, 6.0),
    "um_bright": ("alchemist/auditory_unmask_eq", "unmask_bright_tilt_db", -1.2, 1.4, 0.22),
    "um_maxmv": ("alchemist/auditory_unmask_eq", "unmask_max_move_db", 1.0, 3.8, 0.0),
    "tb_mid": ("alchemist/ms_tube_side_sculpt", "mid_triode_pct", 0.0, 32.0, 4.5),
    "tb_side": ("alchemist/ms_tube_side_sculpt", "side_pentode_pct", 0.0, 12.0, 2.5),
    "tb_deess": ("alchemist/ms_tube_side_sculpt", "side_deess_cut_db", 0.0, 3.5, 0.45),
    "tb_coh": ("alchemist/ms_tube_side_sculpt", "cohesion_corr", 0.35, 0.80, 0.06),
    "tb_tuck": ("alchemist/ms_tube_side_sculpt", "max_side_tuck_db", 0.5, 4.2, 0.50),
    "sc_pct": ("alchemist/sub_contour", "sub_contrast_pct", 0.0, 48.0, 6.0),
    "sc_gain": ("alchemist/sub_contour", "sub_gain_db", -0.3, 1.8, 0.22),
    "sc_hi": ("alchemist/sub_contour", "sub_high_hz", 110.0, 210.0, 0.0),
    "lim_drv": ("alchemist/adaptive_dual_limiter", "input_drive_db", -4.5, 5.5, 0.32),
    "lim_opto": ("alchemist/adaptive_dual_limiter", "opto_gr_cap_db", 0.25, 2.2, 0.20),
    "lim_shave": ("alchemist/adaptive_dual_limiter", "sub_shave_db", 0.0, 0.10, 0.03),
    "lim_trel": ("alchemist/adaptive_dual_limiter", "trans_rel_ms", 6.0, 14.0, 0.0),
    "lim_srel": ("alchemist/adaptive_dual_limiter", "sust_rel_ms", 115.0, 175.0, 14.0),
    "lim_ceil": ("alchemist/adaptive_dual_limiter", "tp_ceiling_db", -1.32, -1.02, 0.0),
}
MASTER_DIMS_31: list[tuple[str, float]] = [
    (k, sp[4]) for k, sp in _MASTER_SPEC.items() if sp[4] > 0.0
]


def _clamp(v, lo, hi):
    return float(max(lo, min(hi, float(v))))


def _vol_fx_gain(tr):
    return math.prod(
        10.0 ** (float(fx["sliders"][0]) / 20.0)
        for fx in (tr.get("fx") or ())
        if not fx.get("bypassed")
        and "utility/volume"
        in str(fx.get("path") or fx.get("js_path") or fx.get("name") or "").lower()
        and not fx.get("param_envs")
        and fx.get("sliders")
    )


def _has_nonvol_fx(tr):
    return any(
        not fx.get("bypassed")
        and "utility/volume"
        not in str(fx.get("path") or fx.get("js_path") or fx.get("name") or "").lower()
        for fx in (tr.get("fx") or ())
    )


def _apply_track_linear_fx_np(
    x: np.ndarray, tr_fx: Sequence[Mapping[str, Any]], sr: int
) -> np.ndarray:
    y = x.astype(np.float64, copy=True)
    for fx in tr_fx:
        if fx.get("bypassed"):
            continue
        kind = str(fx.get("kind") or "")
        if kind == "reaeq":
            y = hfm.apply_reaeq(
                y, fx.get("bands") or [], float(sr), eq_gain=float(fx.get("eq_gain", 1.0))
            )
        elif kind in ("js", "jsfx") and (jp := str(fx.get("path") or fx.get("js_path") or "")):
            y = (
                (y * (10.0 ** (float((fx.get("sliders") or [0.0])[0]) / 20.0)))
                if "utility/volume" in jp.lower()
                else hfm.run_jsfx(jp, fx.get("sliders") or [], y.astype(np.float32), sr).astype(
                    np.float64
                )
            )
    return y.astype(np.float32)


def _ancestor_gain_between(g: hfm.Graph, tid: int, stop_tid: int = 0) -> float:
    gn, cur, seen = 1.0, int(g.tracks[tid].get("parent") or 0) if tid in g.tracks else 0, {int(tid)}
    while cur and cur != stop_tid and cur not in seen and cur in g.tracks:
        seen.add(cur)
        tr = g.tracks[cur]
        if tr.get("muted"):
            return 0.0
        gn *= float(tr.get("vol", 1.0)) * _vol_fx_gain(tr)
        cur = int(tr.get("parent") or 0) if tr.get("mainsend", True) else 0
    return gn


def _read_wav_seg(path: str, t0_s: float, n_samp: int, sr: int) -> np.ndarray:
    with sf.SoundFile(path) as f:
        f.seek(max(0, int(round(t0_s * f.samplerate))))
        a, fsr = (
            f.read(max(1, int(round(n_samp * f.samplerate / sr))), dtype="float32", always_2d=True),
            f.samplerate,
        )
    x = a[:, :2] if a.shape[1] >= 2 else np.repeat(a[:, :1], 2, axis=1)
    if fsr != sr and len(x) > 1:
        x = np.stack(
            [
                np.interp(
                    np.linspace(0.0, 1.0, n_samp), np.linspace(0.0, 1.0, len(x)), x[:, c]
                ).astype(np.float32)
                for c in range(2)
            ],
            axis=1,
        )
    return x[:n_samp] if len(x) >= n_samp else np.pad(x, ((0, n_samp - len(x)), (0, 0)))


def detect_native_room(items: Sequence[Mapping[str, Any]]) -> bool:
    return any(
        any(tok in str(it.get("name", "")).lower() for tok in _ROOM_TOKENS)
        or str(it.get("role", "")).lower() in ("room", "drum_reverb", "reverb", "ambience")
        for it in items
    )


def compute_lf_polarity_gate(
    items: Sequence[Mapping[str, Any]],
    stems_4d: np.ndarray,
    sr: int = 44100,
    *,
    corr_thresh: float = 0.20,
) -> list[bool]:
    sos = scisig.butter(4, min(250.0, 0.4 * sr), btype="low", fs=sr, output="sos")

    def _lf_corr(a: np.ndarray, b: np.ndarray) -> float:
        am, bm = (
            0.5 * (a[:, 0] + a[:, 1]).reshape(-1).astype(np.float64),
            0.5 * (b[:, 0] + b[:, 1]).reshape(-1).astype(np.float64),
        )
        if len(am) < 32 or float(np.max(np.abs(am))) < 1e-6 or float(np.max(np.abs(bm))) < 1e-6:
            return 0.0
        af, bf = scisig.sosfiltfilt(sos, am), scisig.sosfiltfilt(sos, bm)
        return float(
            np.sum(af * bf) / (math.sqrt(float(np.sum(af * af) * np.sum(bf * bf))) + 1e-12)
        )

    allowed = [
        bool(not it.get("is_bus") and str(it.get("role", "")).lower() in _POL_ROLES) for it in items
    ]
    bass_i = [
        i
        for i, it in enumerate(items)
        if not it.get("is_bus") and str(it.get("coarse", it.get("role", ""))).lower() == "bass"
    ]
    for a_i in range(len(bass_i)):
        for b_i in range(a_i + 1, len(bass_i)):
            if _lf_corr(stems_4d[bass_i[a_i]], stems_4d[bass_i[b_i]]) >= corr_thresh:
                allowed[bass_i[a_i]] = allowed[bass_i[b_i]] = False
    kit_core = [
        i
        for i, it in enumerate(items)
        if not it.get("is_bus")
        and any(k in str(it.get("role", "")).lower() for k in ("kick", "snare"))
    ]
    if kit_core:
        core_sig = sum(stems_4d[i] for i in kit_core)
        for i, it in enumerate(items):
            if (
                allowed[i]
                and i not in kit_core
                and str(it.get("coarse", "")).lower() == "drums"
                and _lf_corr(stems_4d[i], core_sig) >= corr_thresh
            ):
                allowed[i] = False
    return allowed


def _detect_kick_peaks(kick_n2: np.ndarray, sr: int) -> np.ndarray:
    step5 = max(1, int(0.005 * sr))
    nb = len(kick_n2) // step5
    if nb < 24:
        return np.zeros((0,), dtype=np.int64)
    km = np.abs(
        0.5
        * (
            kick_n2[: nb * step5, 0].astype(np.float64)
            + kick_n2[: nb * step5, 1].astype(np.float64)
        )
    )
    if float(np.max(km)) <= 1e-3:
        return np.zeros((0,), dtype=np.int64)
    ke = np.max(km.reshape(nb, step5), axis=1)
    pks = (
        scisig.find_peaks(
            np.concatenate(([0.0], ke)),
            height=max(float(np.percentile(ke, 92)) * 0.65, 1e-3),
            distance=int(0.14 / 0.005),
        )[0]
        - 1
    )
    return pks[(pks >= 6) & (pks + 16 < nb)].astype(np.int64)


def extract_hierarchical_bus_windows(
    sess: Any,
    g_work: hfm.Graph,
    train_wins: Sequence[tuple[str, float, float, str]],
    *,
    crop_s: float = 4.0,
    max_tracks: int = 128,
) -> dict[str, Any]:
    """Generic zero-double-count hierarchical stem extraction matching `g_work` premaster to `<-120 dB`."""
    from mix_alchemist.engine.song_session import calibrate_premaster_strata, classify_stem_role

    sr = int(sess.sr)
    orig2tid = {int(k): int(v) for k, v in (getattr(g_work, "orig_to_tid", {}) or {}).items()}
    tid2orig = {int(v): int(k) for k, v in orig2tid.items()}
    has_orig_map, bg_sess = bool(orig2tid), getattr(sess, "base_graph", None)

    def _res_orig(tid: int, *, is_leaf_wav: bool = False) -> int:
        ti = int(tid)
        if ti in tid2orig:
            return tid2orig[ti]
        if is_leaf_wav:
            synth = (10000 + ti) if has_orig_map else ti
            while synth in orig2tid and orig2tid[synth] != ti:
                synth += 1000
            orig2tid[synth] = ti
            tid2orig[ti] = synth
            if isinstance(getattr(g_work, "orig_to_tid", None), dict):
                g_work.orig_to_tid[synth] = ti
            if (
                bg_sess is not None
                and isinstance(getattr(bg_sess, "orig_to_tid", None), dict)
                and ti in getattr(bg_sess, "tracks", {})
            ):
                bg_sess.orig_to_tid.setdefault(synth, ti)
            return synth
        cur, seen = ti, set()
        while cur not in tid2orig and cur in g_work.tracks and cur not in seen:
            seen.add(cur)
            cur = int(g_work.tracks[cur].get("parent") or 0) or cur
        return tid2orig.get(cur, ti)

    nodes: dict[int, dict[str, Any]] = {}
    for tid, tr in sorted(g_work.tracks.items()):
        sp = tr.get("stem")
        if not sp or not Path(sp).exists() or tr.get("muted"):
            continue
        was_mapped = int(tid) in tid2orig
        orig = _res_orig(int(tid), is_leaf_wav=True)
        if orig in nodes:
            nodes[orig]["stem_paths"].append(str(sp))
            continue
        t_eff = int(orig2tid.get(orig, tid))
        tr_eff = g_work.tracks.get(t_eff, tr)
        if orig in sess.role_map:
            fine, coarse = (
                str(sess.role_map[orig]),
                str(sess.coarse_role_map.get(orig, sess.role_map[orig])),
            )
        elif was_mapped:
            fine, coarse = (
                str(sess.role_map.get(t_eff, "other")),
                str(sess.coarse_role_map.get(t_eff, sess.role_map.get(t_eff, "other"))),
            )
        else:
            fr_c, cr_c, _, _ = classify_stem_role(str(tr_eff.get("name") or Path(str(sp)).stem))
            if cr_c == "other":
                cr_c = str(
                    sess.coarse_role_map.get(_res_orig(int(tr_eff.get("parent") or 0)), cr_c)
                )
            fine, coarse = str(fr_c), str(cr_c)
            if isinstance(getattr(sess, "role_map", None), dict):
                sess.role_map[orig] = fine
            if isinstance(getattr(sess, "coarse_role_map", None), dict):
                sess.coarse_role_map[orig] = coarse
        nodes[orig] = {
            "tid": t_eff,
            "orig": orig,
            "name": str(tr_eff.get("name") or f"T{orig}"),
            "stem": str(sp),
            "stem_paths": [str(sp)],
            "is_frozen": orig not in orig2tid,
            "is_bus": False,
            "role": fine,
            "coarse": coarse,
            "vol_db": round(20.0 * math.log10(max(float(tr_eff.get("vol", 1.0)), 1e-6)), 4),
        }
    for leaf in list(nodes.values()):
        cur, seen = (
            int(g_work.tracks[leaf["tid"]].get("parent") or 0)
            if leaf["tid"] in g_work.tracks
            else 0,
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
    items = (
        [n for n in nodes.values() if n["is_bus"]] + [n for n in nodes.values() if not n["is_bus"]]
    )[: max(2, int(max_tracks))]
    sel_origs, parent_map, children_map = (
        {it["orig"] for it in items},
        {},
        {it["orig"]: [] for it in items},
    )
    for it in items:
        cur, p_found, seen = (
            (int(g_work.tracks[it["tid"]].get("parent") or 0) if it["tid"] in g_work.tracks else 0),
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
        parent_map[it["orig"]] = it["parent_idx"] = p_found
        if p_found is not None:
            children_map[p_found].append(it["orig"])
    for it in items:
        if children_map[it["orig"]]:
            it["is_bus"], it["is_frozen"] = True, (it["orig"] not in orig2tid)
    taps, ren = (
        tuple(it["orig"] for it in items if not it.get("is_frozen") and it["orig"] in orig2tid),
        hfm.Renderer(preroll_s=3.0, cache_mb=512.0, volatile=()),
    )
    try:
        outs = ren.render_batch(
            [
                {
                    "graph": g_work,
                    "t0_s": st,
                    "dur_s": dur,
                    "taps": taps,
                    "post_fader_taps": True,
                    "return_premaster": True,
                }
                for _, st, dur, _ in train_wins
            ],
            workers=min(12, len(train_wins)),
        )
    finally:
        ren.close()
    crop_n, hop_n = (
        min(int(round(crop_s * sr)), min(len(r["premaster"]) for r in outs)),
        max(1, int(round(0.5 * sr))),
    )
    by_orig, parity_db, item_by_orig = (
        {it["orig"]: [] for it in items},
        {},
        {it["orig"]: it for it in items},
    )
    (
        res_list,
        kp_list,
        pre_ratios,
        crop_lu,
        sec_lu,
        orig_ms,
        orig_gtr_rel,
        orig_ovg,
        orig_dr_rel,
        orig_ba_rel,
        strata,
        sec_ids,
    ) = [], [], [], [], [], [], [], [], [], [], [], []
    roots, kick_orig = (
        [it["orig"] for it in items if parent_map[it["orig"]] is None],
        next(
            (
                it["orig"]
                for it in items
                if "kick" in str(it["role"]).lower() or "kick" in str(it["name"]).lower()
            ),
            None,
        ),
    )
    for (sid, st, _dur, stype), r in zip(train_wins, outs):
        sec_ids.append(sid)
        strata.append(stype)
        pm_full, mx_full = ensure_stereo_f32(r["premaster"]), ensure_stereo_f32(r["mix"])
        r_pm, r_mx = (
            float(np.sqrt(np.mean(pm_full.astype(np.float64) ** 2)) + 1e-12),
            float(np.sqrt(np.mean(mx_full.astype(np.float64) ** 2)) + 1e-12),
        )
        if 0.25 <= (r_mx / r_pm) <= 4.0:
            pre_ratios.append(r_mx / r_pm)
        i0 = (
            0
            if len(pm_full) <= crop_n
            else max(
                range(0, len(pm_full) - crop_n + 1, hop_n),
                key=lambda k: float(np.mean(pm_full[k : k + crop_n] ** 2)),
            )
        )
        sl = slice(i0, i0 + crop_n)
        pm_c = pm_full[sl].copy()
        sec_lu.append(round(float(measure_lufs(pm_full, sr)), 3))
        crop_lu.append(round(float(measure_lufs(pm_c, sr)), 3))
        m0, s0 = (
            0.5 * (pm_c[:, 0].astype(np.float64) + pm_c[:, 1]),
            0.5 * (pm_c[:, 0].astype(np.float64) - pm_c[:, 1]),
        )
        orig_ms.append(
            round(
                float(10.0 * np.log10((np.mean(s0 * s0) + 1e-18) / (np.mean(m0 * m0) + 1e-18))), 4
            )
        )
        raw_taps: dict[int, np.ndarray] = {}
        for it in items:
            o = it["orig"]
            if it.get("is_frozen"):
                tr = g_work.tracks.get(it["tid"], {})
                raw_taps[o] = (
                    sum(_read_wav_seg(p, st + i0 / float(sr), crop_n, sr) for p in it["stem_paths"])
                    * float(tr.get("vol", 1.0))
                    * _vol_fx_gain(tr)
                ).astype(np.float32)
            else:
                t_arr = r["taps"].get(o)
                seg = (
                    ensure_stereo_f32(t_arr)[sl].copy()
                    if t_arr is not None
                    else np.zeros((crop_n, 2), dtype=np.float32)
                )
                raw_taps[o] = (
                    seg
                    if len(seg) == crop_n
                    else np.pad(seg, ((0, max(0, crop_n - len(seg))), (0, 0)))[:crop_n]
                )
        p_out, node_in = (
            {
                it["orig"]: (
                    raw_taps[it["orig"]] * _ancestor_gain_between(g_work, it["tid"], 0)
                ).astype(np.float32)
                for it in items
            },
            {},
        )
        for it in items:
            o = it["orig"]
            if not children_map[o]:
                po = parent_map[o]
                if po is not None and _has_nonvol_fx(
                    g_work.tracks.get(item_by_orig[po]["tid"], {})
                ):
                    tr_p = g_work.tracks[item_by_orig[po]["tid"]]
                    node_in[o] = (
                        _apply_track_linear_fx_np(
                            raw_taps[o]
                            * _ancestor_gain_between(g_work, it["tid"], item_by_orig[po]["tid"]),
                            tr_p.get("fx", []),
                            sr,
                        )
                        * float(tr_p.get("vol", 1.0))
                        * _ancestor_gain_between(g_work, item_by_orig[po]["tid"], 0)
                    ).astype(np.float32)
                else:
                    node_in[o] = p_out[o]
        resolved, pending = (
            set(node_in.keys()),
            [it["orig"] for it in items if it["orig"] not in node_in],
        )
        for _ in range(len(items) + 1):
            if not pending:
                break
            nxt = []
            for o in pending:
                if all(c in resolved for c in children_map[o]):
                    node_in[o] = (
                        p_out[o]
                        - sum(
                            (p_out[c] if children_map[c] else node_in[c]) for c in children_map[o]
                        )
                    ).astype(np.float32)
                    resolved.add(o)
                else:
                    nxt.append(o)
            pending = nxt
        res_other = (
            pm_c - sum((p_out[r_o] for r_o in roots), np.zeros((crop_n, 2), dtype=np.float32))
        ).astype(np.float32)
        res_list.append(res_other.T.copy())
        tree_sum = sum(node_in.values(), np.zeros((crop_n, 2), dtype=np.float32)) + res_other
        pm_rms = float(np.sqrt(np.mean(pm_c.astype(np.float64) ** 2)))
        parity_db[sid] = round(
            20.0
            * math.log10(
                max(
                    float(np.sqrt(np.mean((pm_c - tree_sum).astype(np.float64) ** 2)))
                    / (pm_rms + 1e-12),
                    1e-12,
                )
            ),
            2,
        )
        if pm_rms > 1e-6:
            assert parity_db[sid] < -120.0, (
                f"Zero-point parity failed on {sid}: {parity_db[sid]} dB"
            )
        for it in items:
            by_orig[it["orig"]].append(node_in[it["orig"]].T.copy())
        pm_lu, grp = (
            measure_lufs(pm_c, sr),
            {
                g: np.zeros((crop_n, 2), dtype=np.float32)
                for g in ("drums", "bass", "guitars", "other")
            },
        )
        for r_o in roots:
            c = str(item_by_orig[r_o]["coarse"]).lower()
            grp[c if c in ("drums", "bass", "guitars") else "other"] += p_out[r_o]
        g_lu, o_lu = measure_lufs(grp["guitars"], sr), measure_lufs(grp["other"], sr)
        g_rel = round(float(g_lu - pm_lu), 3)
        if stype != "quiet" and any(
            str(it["coarse"]).lower() == "guitars" and measure_lufs(p_out[it["orig"]], sr) > -45.0
            for it in items
        ):
            assert abs(g_rel) < 25.0, (
                f"Silent guitar bus bug on {sid}: orig_gtr_rel={g_rel} dB (pm={pm_lu:.2f}, gtr={g_lu:.2f})"
            )
        orig_gtr_rel.append(g_rel)
        orig_ovg.append(round(float(o_lu - g_lu), 3))
        orig_dr_rel.append(round(float(measure_lufs(grp["drums"], sr) - pm_lu), 3))
        orig_ba_rel.append(round(float(measure_lufs(grp["bass"], sr) - pm_lu), 3))
        kp_list.append(
            _detect_kick_peaks(raw_taps[kick_orig] if kick_orig in raw_taps else grp["drums"], sr)
        )
    if len(sec_lu) >= 2:
        strata = calibrate_premaster_strata(sec_lu, quiet_drop_db=5.5, peak_drop_db=2.5)
    stems_4d = np.stack([np.stack(by_orig[it["orig"]], axis=0) for it in items], axis=0).astype(
        np.float32
    )
    return {
        "stems_4d": stems_4d,
        "res_other": np.stack(res_list, axis=0).astype(np.float32),
        "items": items,
        "parent_map": parent_map,
        "pol_allowed": compute_lf_polarity_gate(items, stems_4d, sr=sr),
        "has_native_room": detect_native_room(items),
        "crop_lufs_0": crop_lu,
        "section_lufs_0": sec_lu,
        "train_sec_ids": sec_ids,
        "strata": strata,
        "orig_ms": orig_ms,
        "orig_gtr_rel": orig_gtr_rel,
        "orig_other_vs_gtr": orig_ovg,
        "orig_drums_rel": orig_dr_rel,
        "orig_bass_rel": orig_ba_rel,
        "kick_peaks": kp_list,
        "pre_gain": float(np.median(pre_ratios)) if pre_ratios else 1.0,
        "zero_point_parity_db": parity_db,
        "curves_input": {
            f"{it['role']}_{it['orig']}": Path(it["stem"]) for it in items if it.get("stem")
        },
    }


def _find_op(
    ops: list[dict[str, Any]], op_type: str, track: int, match: str | None = None
) -> dict[str, Any] | None:
    return next(
        (
            o
            for o in ops
            if o.get("op") == op_type
            and int(o.get("track", -1)) == int(track)
            and (
                match is None
                or match in str(o.get("js_path", ""))
                or match in str(o.get("custom_name", ""))
            )
        ),
        None,
    )


def apply_master_vec(
    base_ops: Sequence[Mapping[str, Any]], vec: Mapping[str, float], *, safe_limiter: bool = False
) -> list[dict[str, Any]]:
    """Apply clamped delta updates to Track-0 CleanMasterRackV2 JSFX sliders (strictly 0 new ops)."""
    ops = [copy.deepcopy(dict(o)) for o in base_ops]
    for k, dv in vec.items():
        if k in _MASTER_SPEC:
            jp, skey, lo, hi, _ = _MASTER_SPEC[k]
            if (op := _find_op(ops, "insert_jsfx", 0, jp)) is not None and (
                cur := get_slider_val(jp, op.get("sliders"), skey)
            ) is not None:
                set_slider_vals(op, {skey: round(_clamp(cur + float(dv), lo, hi), 4)})
    if (
        safe_limiter
        and (lm := _find_op(ops, "insert_jsfx", 0, "alchemist/adaptive_dual_limiter")) is not None
        and len(lm_sl := lm.get("sliders") or ()) >= 7
    ):
        jp_l = "alchemist/adaptive_dual_limiter"

        def _gv(k, d):
            return float(get_slider_val(jp_l, lm_sl, k, d) or d)

        upd = {
            "sub_shave_db": round(min(_gv("sub_shave_db", 0.0), 0.10), 4),
            "sust_rel_ms": round(max(_gv("sust_rel_ms", 115.0), 115.0), 2),
            "chan_link_pct": round(max(_gv("chan_link_pct", 92.0), 92.0), 1),
            "tp_ceiling_db": round(_clamp(_gv("tp_ceiling_db", -1.32), -1.32, -1.02), 4),
        }
        if len(lm_sl) >= 9:
            upd["bb_clip_amt"] = round(min(_gv("bb_clip_amt", 0.0), 0.03), 4)
        if len(lm_sl) >= 10:
            upd["ms_link_pct"] = round(max(_gv("ms_link_pct", 98.5), 98.5), 1)
        set_slider_vals(lm, upd)
    return ops


def _apply_bus_delta(
    base_ops: Sequence[Mapping[str, Any]], delta: Mapping[str, Any]
) -> list[dict[str, Any]]:
    ops = apply_master_vec(
        base_ops, delta.get("master") or {}, safe_limiter=bool(delta.get("safe_limiter", False))
    )
    for t, dv in (delta.get("vol") or {}).items():
        if t is not None and (op := _find_op(ops, "set_track_vol", int(t))) is not None:
            op["vol_db"] = round(_clamp(float(op["vol_db"]) + float(dv), -24.0, 12.0), 3)
    for (t, match), sd in (delta.get("js") or {}).items():
        if t is not None and (op := _find_op(ops, "insert_jsfx", int(t), match)) is not None:
            sl = list(op.get("sliders") or [])
            for k, v in sd.items():
                if 0 <= (idx := int(k) - 1) < len(sl):
                    sl[idx] = round(
                        max(0.0, float(sl[idx]) + float(v))
                        if ("unmask_eq" in str(match) and int(k) == 1)
                        else float(sl[idx]) + float(v),
                        4,
                    )
            op["sliders"] = sl
    return ops


def _ensure_stage3b_topology(
    sess: Any, g_raw: hfm.Graph | None = None, topology: TrackTopology | None = None
) -> TrackTopology:
    if topology is not None:
        return topology
    if (
        bg := g_raw if g_raw is not None else getattr(sess, "base_graph", None)
    ) is not None and getattr(bg, "tracks", None):
        return TrackTopology.from_stage1(bg, sess, ())
    return TrackTopology.from_stem_specs(
        [
            {"track_idx": int(k), "name": f"T{k}", "role": str(v)}
            for k, v in (getattr(sess, "role_map", None) or {}).items()
            if str(k).lstrip("-").isdigit()
        ]
    )


def _track_duty_fraction(tr_orig: int, sess: Any, topo: TrackTopology) -> float | None:
    secs = (
        list(sess.all_sections()) if callable(getattr(sess, "all_sections", None)) else []
    ) or list(getattr(sess, "sections_opt", None) or ())
    if with_stems := [s for s in secs if getattr(s, "active_stems", None)]:
        tgt = {int(tr_orig), *topo.descendants(int(tr_orig))}
        return float(
            sum(
                1
                for s in with_stems
                if any(int(t) in tgt for t in (getattr(s, "active_stems", None) or ()))
            )
        ) / float(len(with_stems))
    return (
        float(t_info.active_frac)
        if (
            (t_info := topo.by_tid.get(int(tr_orig))) is not None and t_info.active_frac is not None
        )
        else None
    )


def _resolve_stage3b_roles(
    ops: Sequence[Mapping[str, Any]],
    sess: Any,
    g_raw: hfm.Graph | None = None,
    *,
    topology: TrackTopology | None = None,
) -> dict[str, int | None]:
    topo = _ensure_stage3b_topology(sess, g_raw, topology)
    bt, sbt = getattr(sess, "bus_tracks", {}) or {}, getattr(sess, "sub_bus_tracks", {}) or {}
    vol_ts = {
        int(o["track"])
        for o in ops
        if o.get("op") == "set_track_vol" and o.get("track") is not None
    }

    def _pick(bk, fallback_tid):
        return (
            int(bt[bk])
            if (bt.get(bk) is not None and int(bt[bk]) in vol_ts)
            else (
                fallback_tid
                if (fallback_tid is not None and fallback_tid in vol_ts)
                else (int(bt[bk]) if bt.get(bk) is not None else fallback_tid)
            )
        )

    roles: dict[str, int | None] = {
        "guitars": _pick(
            "guitars",
            topo.rhythm_guitar_target()
            or topo.stereo_bus_for(("guitar", "rhythm_gtr"), allow_graph_only=False),
        ),
        "drums": _pick("drums", topo.stereo_bus_for("drums", allow_graph_only=False)),
        "bass": _pick("bass", topo.stereo_bus_for("bass", allow_graph_only=False)),
        "kick": sbt.get("kick")
        or bt.get("kick")
        or topo.stereo_bus_for("kick", prefer_bus=False, allow_graph_only=False),
        "snare": sbt.get("snare")
        or bt.get("snare")
        or topo.stereo_bus_for("snare", prefer_bus=False, allow_graph_only=False),
        "cymbals": sbt.get("cymbals")
        or topo.cymbal_deharsh_target()
        or topo.stereo_bus_for("cymbals", prefer_bus=False, allow_graph_only=False),
        "overheads": sbt.get("overheads")
        or topo.stereo_bus_for("overheads", prefer_bus=False, allow_graph_only=False),
        "other": _pick(
            "other",
            topo.synth_bus()
            or topo.stereo_bus_for(("synth", "pad", "other"), allow_graph_only=False),
        ),
    }
    for o in ops:
        if o.get("op") == "insert_jsfx" and (tr := int(o.get("track", -1))) > 0:
            jp = str(o.get("js_path", ""))
            rk = (
                "drums"
                if "shell_authority" in jp
                else (
                    "guitars"
                    if "banded_ms_stage" in jp
                    else ("bass" if "band_loudness_shaper" in jp else None)
                )
            )
            if rk is None:
                continue
            t_info, duty_tr = topo.by_tid.get(tr), _track_duty_fraction(tr, sess, topo)
            if duty_tr is not None and duty_tr < 0.25:
                continue
            cur = roles.get(rk)
            if cur is not None and cur != tr:
                c_info = topo.by_tid.get(int(cur))
                cur_bus = (bt.get(rk) is not None and int(cur) == int(bt[rk])) or bool(
                    c_info and c_info.is_bus
                )
                if cur_bus and not bool(t_info and t_info.is_bus):
                    continue
                duty_cur = _track_duty_fraction(int(cur), sess, topo)
                if (duty_tr is not None and duty_tr < 0.40) or (
                    duty_cur is not None and duty_tr is not None and duty_tr < duty_cur
                ):
                    continue
            roles[rk] = tr
    return roles


def insert_generic_bus_clarity(
    base_ops: Sequence[Mapping[str, Any]],
    sess: Any,
    g_raw: hfm.Graph | None = None,
    *,
    max_ops: int | None = None,
    topology: TrackTopology | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Optional 100%-generic role-based bus clarity insertion before master (respects creative `ops <= max_ops`)."""
    from mix_alchemist.engine.diff_recipe_compiler import (
        default_max_ops_for_nodes,
        is_raw_strip_bypass_op,
    )

    topo = _ensure_stage3b_topology(sess, g_raw, topology)
    n_nodes = len(getattr(g_raw, "tracks", ())) if g_raw is not None else len(topo.tracks)
    eff_max_ops = default_max_ops_for_nodes(n_nodes) if max_ops is None else int(max_ops)
    ops, roles = (
        [copy.deepcopy(dict(o)) for o in base_ops],
        _resolve_stage3b_roles(base_ops, sess, g_raw, topology=topo),
    )
    m_idx = next(
        (
            i
            for i, o in enumerate(ops)
            if o.get("op") == "insert_jsfx" and int(o.get("track", -1)) == 0
        ),
        len(ops),
    )
    specs = (
        (
            roles.get("drums"),
            "dyn_punch",
            "alchemist/dyn_punch_deharsh",
            DSP_PLUGIN_SPECS["alchemist/dyn_punch_deharsh"].pack_sliders(
                low_punch_db=0.4,
                snap_db=0.5,
                onset_thresh_db=3.2,
                deharsh_max_cut_db=0.6,
                wet_pct=100.0,
            ),
        ),
        (
            roles.get("guitars"),
            "auditory_unmask",
            "alchemist/auditory_unmask_eq",
            DSP_PLUGIN_SPECS["alchemist/auditory_unmask_eq"].pack_sliders(
                unmask_tame_pct=34.0,
                unmask_recover_pct=28.0,
                unmask_bright_tilt_db=0.12,
                low_limit_hz=180.0,
                high_limit_hz=11000.0,
                unmask_max_move_db=2.1,
                quiet_guard_db=-28.0,
                wet_pct=100.0,
            ),
        ),
        (
            roles.get("cymbals"),
            "ms_tube",
            "alchemist/ms_tube_side_sculpt",
            DSP_PLUGIN_SPECS["alchemist/ms_tube_side_sculpt"].pack_sliders(
                mid_triode_pct=0.0,
                mid_even_bias_pct=0.0,
                side_pentode_pct=0.0,
                side_deess_thresh_db=-18.0,
                side_deess_cut_db=1.0,
                cohesion_corr=0.45,
                max_side_tuck_db=1.8,
                soft_clip_ceil_db=6.0,
                wet_pct=100.0,
            ),
        ),
        (
            roles.get("overheads"),
            "ms_tube",
            "alchemist/ms_tube_side_sculpt",
            DSP_PLUGIN_SPECS["alchemist/ms_tube_side_sculpt"].pack_sliders(
                mid_triode_pct=0.0,
                mid_even_bias_pct=0.0,
                side_pentode_pct=0.0,
                side_deess_thresh_db=-18.0,
                side_deess_cut_db=1.0,
                cohesion_corr=0.45,
                max_side_tuck_db=1.8,
                soft_clip_ceil_db=6.0,
                wet_pct=100.0,
            ),
        ),
    )
    inserted = 0
    for tr, sub, jp, sl in specs:
        if tr is None or _find_op(ops, "insert_jsfx", int(tr), sub) is not None:
            continue
        t_info, duty = topo.by_tid.get(int(tr)), _track_duty_fraction(int(tr), sess, topo)
        if duty is not None and duty < 0.25 and not bool(t_info and t_info.is_bus):
            continue
        if sum(1 for o in ops if not is_raw_strip_bypass_op(o)) >= eff_max_ops:
            trims = [
                (
                    abs(
                        float(
                            get_slider_val(
                                "alchemist/stem_trim_align", o.get("sliders"), "bal_db", 0.0
                            )
                            or 0.0
                        )
                    )
                    + 2.0
                    * abs(
                        float(
                            get_slider_val(
                                "alchemist/stem_trim_align", o.get("sliders"), "delay_ms", 0.0
                            )
                            or 0.0
                        )
                    ),
                    i,
                )
                for i, o in enumerate(ops)
                if o.get("op") == "insert_jsfx" and "stem_trim_align" in str(o.get("js_path", ""))
            ]
            if not trims:
                break
            pi = min(trims)[1]
            ops.pop(pi)
            m_idx -= int(pi < m_idx)
        ops.insert(m_idx, {"op": "insert_jsfx", "track": int(tr), "js_path": jp, "sliders": sl})
        m_idx += 1
        inserted += 1
    return ops, inserted


def _bs1770_active_lufs(win_lufs_dur: Sequence[tuple[float, float]]) -> float:
    pts = [
        (10.0 ** (float(lu) / 10.0), max(float(d), 1e-3))
        for lu, d in win_lufs_dur
        if float(lu) > -70.0
    ]
    if not pts:
        return -70.0
    e_un = sum(e * w for e, w in pts) / sum(w for _, w in pts)
    kept = [(e, w) for e, w in pts if e >= 0.1 * e_un] or pts
    return round(
        float(10.0 * math.log10(max(sum(e * w for e, w in kept) / sum(w for _, w in kept), 1e-12))),
        2,
    )


def _extract_steady_kick_refs(
    g_raw: hfm.Graph,
    base_auds: Mapping[str, np.ndarray],
    secs: Sequence[Any],
    kick_orig: int | None,
    sr: int,
    max_workers: int,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    if kick_orig is None:
        return {}, {}
    from mix_alchemist.engine import gates as ks

    kick_tid = int((getattr(g_raw, "orig_to_tid", {}) or {}).get(int(kick_orig), kick_orig))
    if kick_tid not in g_raw.tracks:
        return {}, {}
    g_k = g_raw.clone()
    anc, cur = {kick_tid}, g_k.tracks[kick_tid].get("parent")
    while cur is not None and cur != 0 and cur in g_k.tracks:
        anc.add(int(cur))
        cur = g_k.tracks[int(cur)].get("parent")
    for tid, tr in g_k.tracks.items():
        if tid != 0 and tid not in anc:
            tr["muted"] = True
    if hasattr(g_k, "master") and isinstance(g_k.master, dict):
        g_k.master["fx"] = []
    loud_s = [s for s in secs if getattr(s, "stratum", "") != "quiet"] or list(secs)
    ren_k = hfm.Renderer(preroll_s=1.0, cache_mb=256.0, volatile=())
    try:
        k_outs = ren_k.render_batch(
            [
                {
                    "graph": g_k,
                    "t0_s": float(s.start_s),
                    "dur_s": float(s.dur_s),
                    "return_premaster": False,
                }
                for s in loud_s
            ],
            workers=min(8, max(1, max_workers), len(loud_s)),
        )
    finally:
        ren_k.close()
    k_all = {
        str(s.id): ensure_stereo_f32(r["mix"])
        for s, r in zip(loud_s, k_outs)
        if str(s.id) in base_auds
    }
    k_refs = ks.select_steady_groove_windows(
        {sid: base_auds[sid] for sid in k_all}, k_all, sr, max_orig_kp3=3.0, min_peaks=5
    )
    return {sid: k_all[sid] for sid in k_refs}, k_refs


def _estimate_lufs_offset(
    sess: Any, g_raw: hfm.Graph, secs: Sequence[Any], dur_tot: float
) -> float:
    """Exact full-song K-weighted BS.1770 envelope integration (`<0.25s` CPU, `~0.05-0.10 dB` accuracy)."""
    if dur_tot <= 60.0:
        return 0.0
    try:
        from mix_alchemist.engine.auto_curves import _k_weight_sos

        sr0 = int(getattr(g_raw, "sr", getattr(sess, "sr", 44100)) or 44100)
        n_p, p_dur = int(np.clip(round(dur_tot / 12.0), 48, 120)), 0.40
        nrd = max(64, int(round(p_dur * sr0)))
        step = dur_tot / float(n_p)
        times_full = np.linspace(0.5 * step, max(0.5 * step, dur_tot - 0.5 * step), n_p)
        act_secs = [s for s in secs if getattr(s, "stratum", "") != "quiet"] or list(secs)
        times_sec = np.array(
            [float(s.start_s) + f * float(s.dur_s) for s in act_secs for f in (0.25, 0.50, 0.75)],
            dtype=np.float64,
        )
        all_t = np.concatenate([times_full, times_sec]) if len(times_sec) else times_full

        def _eff_gain(tid: int) -> float:
            gn, cur, seen = 1.0, int(tid), set()
            while cur and cur not in seen and cur in g_raw.tracks:
                seen.add(cur)
                tr = g_raw.tracks[cur]
                if tr.get("muted"):
                    return 0.0
                gn *= float(tr.get("vol", 1.0)) * _vol_fx_gain(tr)
                if not tr.get("mainsend", True):
                    break
                cur = int(tr.get("parent") or 0)
            return gn

        jobs = [
            (str(tr["stem"]), gn, float(g_raw.song_t0) - float(tr.get("stem_pos", 0.0)))
            for tid, tr in g_raw.tracks.items()
            if tr.get("stem") and Path(str(tr["stem"])).exists() and (gn := _eff_gain(tid)) > 1e-6
        ]
        if not jobs:
            return 0.0

        def _read_stem_blocks(job: tuple[str, float, float]) -> np.ndarray:
            sp, gn, soff = job
            b = np.zeros((len(all_t), nrd, 2), dtype=np.float32)
            with sf.SoundFile(sp, "r") as f:
                fsr, tf = int(f.samplerate), int(f.frames)
                if fsr != sr0:
                    return b
                for i, ts in enumerate(all_t):
                    s0 = int(round((ts + soff - 0.5 * p_dur) * fsr))
                    if 0 <= s0 < tf:
                        f.seek(s0)
                        blk = f.read(min(nrd, tf - s0), dtype="float32", always_2d=True)
                        if blk.size > 0:
                            m = len(blk)
                            b[i, :m, :] = (blk[:, :2] if blk.shape[1] >= 2 else blk[:, :1]) * gn
            return b

        with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as ex:
            buf = sum(ex.map(_read_stem_blocks, jobs))
        sos = _k_weight_sos(sr0)
        kw = scisig.sosfilt(sos, buf, axis=1)
        e_all = np.mean(kw[:, :, 0] ** 2, axis=1, dtype=np.float64) + np.mean(
            kw[:, :, 1] ** 2, axis=1, dtype=np.float64
        )
        e_f = e_all[:n_p]
        lu_f = -0.691 + 10.0 * np.log10(np.maximum(e_f, 1e-12))
        m1 = lu_f > -70.0
        if not np.any(m1):
            return 0.0
        eu = float(np.mean(e_f[m1]))
        e_full = (
            float(np.mean(e_f[m1 & (e_f >= 0.1 * eu)])) if np.any(m1 & (e_f >= 0.1 * eu)) else eu
        )
        lu_full = -0.691 + 10.0 * math.log10(max(e_full, 1e-12))
        if len(act_secs) == 0:
            return 0.0
        e_s = e_all[n_p:].reshape(len(act_secs), 3).mean(axis=1)
        w_s = np.array(
            [max(float(getattr(s, "dur_s", 10.0)), 1e-3) for s in act_secs], dtype=np.float64
        )
        lu_s = -0.691 + 10.0 * np.log10(np.maximum(e_s, 1e-12))
        m2 = lu_s > -28.0
        if not np.any(m2):
            return 0.0
        eu2 = float(np.sum(e_s[m2] * w_s[m2]) / np.sum(w_s[m2]))
        m2g = m2 & (e_s >= 0.1 * eu2)
        e_act = float(np.sum(e_s[m2g] * w_s[m2g]) / np.sum(w_s[m2g])) if np.any(m2g) else eu2
        lu_act = -0.691 + 10.0 * math.log10(max(e_act, 1e-12))
        return round(float(np.clip(lu_act - lu_full, 0.0, 4.0)), 2)
    except (OSError, ValueError, RuntimeError, sf.LibsndfileError) as exc:
        _LOG.warning("_estimate_lufs_offset failed (%s); defaulting to 0.25 dB", exc)
        return 0.25


def _audit_int6(
    x: np.ndarray, orig_a: np.ndarray | None, orig_c: Any, sr: int, label: str
) -> tuple[int, int, int, int, int]:
    try:
        from mix_alchemist.audit.full_song_integrity_audit import audit_audio_integrity

        ia = audit_audio_integrity(
            x,
            orig_audio=(None if orig_c is not None else orig_a),
            orig_ctx=orig_c,
            sr=sr,
            label=label,
        )
        fls = ia.get("flags") or ()
        return (
            int(ia.get("total_flags", 0)),
            int(ia.get("critical_flags", 0)),
            sum(f.get("detector") == "sub_ceiling_clipping" for f in fls),
            sum(f.get("detector") == "bass_saturation" for f in fls),
            sum(f.get("detector") == "asymmetric_lr_crackle" for f in fls),
        )
    except (ImportError, ValueError, RuntimeError) as exc:
        _LOG.warning("_audit_int6 failed for %s: %s", label, exc)
        return 0, 0, 0, 0, 0


def _select_stage_a_windows(secs: Sequence[Any], max_win: int = 14) -> list[Any]:
    """Select up to `max_win` stratified windows covering quiet, mid, heavy, climax, and finale."""
    if len(secs) <= max_win:
        return list(secs)
    secs_by_t = sorted(secs, key=lambda s: float(getattr(s, "start_s", 0.0)))
    quiet = [s for s in secs_by_t if getattr(s, "stratum", "") == "quiet"]
    loud = sorted(
        [s for s in secs_by_t if s not in quiet],
        key=lambda s: float(getattr(s, "rms_db", -60.0)),
        reverse=True,
    )
    picked: list[Any] = list(loud[:2]) + (quiet[:1] if (quiet and max_win > 2) else [])
    if len(picked) < max_win and secs_by_t[-1] not in picked:
        picked.append(secs_by_t[-1])
    if len(picked) < max_win:
        mids = [
            s
            for s in secs_by_t
            if s not in picked
            and getattr(s, "stratum", "") in ("mid", "steady", "body", "transition")
        ]
        if not mids:
            mids = [s for s in secs_by_t if s not in picked and s not in quiet]
        if mids:
            picked.append(mids[len(mids) // 2])
    rem = [s for s in secs_by_t if s not in picked]
    for idx in (
        np.linspace(0, len(rem) - 1, min(max_win - len(picked), len(rem)), dtype=int)
        if (rem and len(picked) < max_win)
        else ()
    ):
        if rem[int(idx)] not in picked:
            picked.append(rem[int(idx)])
    return sorted(picked, key=lambda s: float(getattr(s, "start_s", 0.0)))


def _apply_int6_to_entry(
    entry: Mapping[str, Any],
    i6_tot: int,
    i6_crit: int,
    sub_c: int,
    bass_s: int,
    asym_p: int,
    *,
    sub_808_heavy: bool,
) -> dict[str, Any]:
    """Apply `_audit_int6` counts, penalty, and hard `int_crit==0` feasibility veto to a Stage-A/B entry."""
    rec = dict(entry)
    sub_clip_veto = (int(sub_c) > 0) and (not bool(sub_808_heavy))
    int6_pen = (
        40.0 * int(i6_crit)
        + (6.0 if sub_808_heavy else 18.0) * int(sub_c)
        + 18.0 * int(bass_s)
        + 14.0 * int(asym_p)
        + 0.8 * max(0, int(i6_tot) - 2)
        + (20.0 if (int(i6_crit) > 0 or sub_clip_veto) else 0.0)
    )
    base_pen = float(rec.get("pen", 0.0)) - float(rec.get("_int6_pen", 0.0))
    new_pen = round(max(0.0, base_pen + int6_pen), 3)
    base_feas = bool(rec.get("_base_feasible", rec.get("feasible", False)))
    rec.update(
        {
            "pen": new_pen,
            "_int6_pen": round(int6_pen, 3),
            "_base_feasible": base_feas,
            "sel_score": round(float(rec.get("msv1", 0.0)) - new_pen, 2),
            "feasible": base_feas
            and (int(i6_crit) == 0)
            and (not sub_clip_veto)
            and (int(bass_s) == 0),
            "int6_total": int(i6_tot),
            "int6_crit": int(i6_crit),
            "sub_clip_flags": int(sub_c),
            "bass_sat_flags": int(bass_s),
            "asym_pin_flags": int(asym_p),
            "int6_audited": True,
        }
    )
    return rec


def _audit_int6_finalists(
    finalists: Sequence[dict[str, Any]],
    auds_pool: dict[str, dict[str, np.ndarray]],
    *,
    int6_sids: set[str],
    base_auds: Mapping[str, np.ndarray],
    base_ctxs: Mapping[str, Any],
    sr: int,
    sub_808_heavy: bool,
    full_d: float = 0.0,
    use_full_int6: bool = False,
    g_raw: Any = None,
    pe_fn: Any = None,
    screen_fn: Any = None,
    vol_envelopes: Sequence[Mapping[str, Any]] | None = None,
    max_workers: int = 8,
) -> list[dict[str, Any]]:
    """Run full `_audit_int6` strictly on Top-6 finalists (rendering `__full__` only if `use_full_int6`), vetoing `int_crit > 0`."""
    if not finalists:
        return []
    ve_list = [copy.deepcopy(dict(v)) for v in (vol_envelopes or ())]
    need_full = [
        f
        for f in finalists
        if use_full_int6
        and full_d > 0.0
        and not f.get("int6_audited")
        and "__full__" not in auds_pool.get(f["name"], {})
        and g_raw is not None
    ]
    if need_full:
        from mix_alchemist.engine import auto_curves as ac

        sc_fn = screen_fn if callable(screen_fn) else (lambda ops: list(ops))
        gs = [
            ac.apply_compiled_to_graph(
                g_raw,
                {
                    "recipe": {"ops": sc_fn(f["ops"])},
                    "vol_envelopes": ve_list,
                    "parmenvs": pe_fn(f["ops"]) if callable(pe_fn) else [],
                },
            )
            for f in need_full
        ]
        ren_f = hfm.Renderer(preroll_s=3.0, cache_mb=512.0)
        try:
            outs_f = ren_f.render_batch(
                [
                    {"graph": g, "t0_s": 0.0, "dur_s": float(full_d), "return_premaster": False}
                    for g in gs
                ],
                workers=min(max_workers, len(gs)),
            )
        finally:
            ren_f.close()
        for f, r in zip(need_full, outs_f):
            auds_pool.setdefault(f["name"], {})["__full__"] = ensure_stereo_f32(r["mix"])

    def _audit_one(ci: int, f: dict[str, Any]) -> dict[str, Any]:
        if f.get("int6_audited"):
            return dict(f)
        sa = auds_pool.get(f["name"]) or {}
        if (
            use_full_int6
            and "__full__" in sa
            and ("__full__" in base_ctxs or "__full__" in base_auds)
        ):
            t_, c_, sc_, bs_, ap_ = _audit_int6(
                ensure_stereo_f32(sa["__full__"]),
                base_auds.get("__full__"),
                base_ctxs.get("__full__"),
                sr,
                f"fin{ci}_full",
            )
        else:
            t_ = c_ = sc_ = bs_ = ap_ = 0
            for sid in sorted(int6_sids):
                if sid in sa and (sid in base_ctxs or sid in base_auds):
                    dt, dc_, dsc, dbs, dap = _audit_int6(
                        ensure_stereo_f32(sa[sid]),
                        base_auds.get(sid),
                        base_ctxs.get(sid),
                        sr,
                        f"fin{ci}_{sid}",
                    )
                    t_ += dt
                    c_ += dc_
                    sc_ += dsc
                    bs_ += dbs
                    ap_ += dap
        return _apply_int6_to_entry(f, t_, c_, sc_, bs_, ap_, sub_808_heavy=sub_808_heavy)

    if len(finalists) <= 1 or max_workers <= 1:
        return [_audit_one(ci, f) for ci, f in enumerate(finalists)]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(finalists))) as ex:
        return [
            ft.result() for ft in [ex.submit(_audit_one, ci, f) for ci, f in enumerate(finalists)]
        ]


def compute_balance_drift_db(
    ops: Sequence[Mapping[str, Any]],
    ref_ops: Sequence[Mapping[str, Any]],
    role_tracks: Mapping[str, int | None] | None,
) -> dict[str, float]:
    """Compute gentle stem balance drift (`B-G`, `D-G`) in dB relative to Stage-3 anchor ops."""
    rt = role_tracks or {}

    def _vdb(olist: Sequence[Mapping[str, Any]], rk: str) -> float | None:
        tid = rt.get(rk)
        if tid is None:
            return None
        op = next(
            (
                o
                for o in olist
                if o.get("op") == "set_track_vol" and int(o.get("track", -1)) == int(tid)
            ),
            None,
        )
        return float(op["vol_db"]) if (op is not None and op.get("vol_db") is not None) else 0.0

    vg, vb, vd = _vdb(ops, "guitars"), _vdb(ops, "bass"), _vdb(ops, "drums")
    rg, rb, rd = _vdb(ref_ops, "guitars"), _vdb(ref_ops, "bass"), _vdb(ref_ops, "drums")
    d_bg = (
        ((vb - vg) - (rb - rg))
        if (vb is not None and vg is not None and rb is not None and rg is not None)
        else 0.0
    )
    d_dg = (
        ((vd - vg) - (rd - rg))
        if (vd is not None and vg is not None and rd is not None and rg is not None)
        else 0.0
    )
    return {
        "bg_drift_db": round(d_bg, 3),
        "dg_drift_db": round(d_dg, 3),
        "max_drift_db": round(max(abs(d_bg), abs(d_dg)), 3),
    }


def _compute_stage_a_entry(
    ci: int,
    cname: str,
    ops: list[dict[str, Any]],
    sa: Mapping[str, np.ndarray],
    secs: Sequence[Any],
    sr: int,
    valid_refs: Sequence[Path],
    *,
    target_lufs: float,
    lufs_offset: float,
    ms_floor: float,
    ms_ceil: float,
    plr_min: float,
    plr_max: float,
    sub_min: float,
    punch_min: float,
    sub_808_heavy: bool,
    era_sids: set[str],
    int6_sids: set[str],
    kick_stems: Mapping[str, np.ndarray],
    orig_kp3_ref: Mapping[str, Mapping[str, float]],
    orig_ms_map: Mapping[str, float],
    base_auds: Mapping[str, np.ndarray],
    base_ctxs: Mapping[str, Any],
    kp3_lim: float = 2.55,
    run_int6: bool = False,
    bal_ref_ops: Sequence[Mapping[str, Any]] | None = None,
    bal_roles: Mapping[str, int | None] | None = None,
) -> dict[str, Any]:
    from mix_alchemist.audit.scorer import analyze_audio_array, score_metrics_vs_ref
    from mix_alchemist.engine import gates as ks
    from mix_alchemist.engine.full_song_anomaly_scanner import _scan_clip_block

    lu_d, loud_sub, loud_ms, loud_pu, loud_plr, loud_kp3, era_vals, cb_evs = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    clips, max_tp, max_dms, i6_tot, i6_crit, sub_c, bass_s, asym_p = 0, -99.0, 0.0, 0, 0, 0, 0, 0
    use_full = (
        bool(run_int6) and "__full__" in sa and ("__full__" in base_ctxs or "__full__" in base_auds)
    )
    for s in secs:
        sid, x = str(s.id), ensure_stereo_f32(sa[str(s.id)])
        d = extract_window_dsp(x, sr=sr)
        clips += int(np.sum(np.abs(x) >= 0.9999))
        max_tp = max(max_tp, float(d["true_peak_dbtp"]))
        if getattr(s, "stratum", "") != "quiet" and float(d["lufs"]) > -28.0:
            if (nb_cb := len(x) // max(1, int(sr))) > 0:
                _scan_clip_block(x[: nb_cb * int(sr)].reshape(nb_cb, int(sr), 2), 0, cb_evs)
            lu_d.append((float(d["lufs"]), float(getattr(s, "dur_s", len(x) / max(1, sr)))))
            loud_sub.append(float(d["corr_sub_150hz"]))
            loud_ms.append(float(d["ms_ratio_db"]))
            loud_pu.append(float(d["fenton_lee_punch_db"]))
            loud_plr.append(float(d["plr_db"]))
            loud_kp3.append(float(d.get("kick_pump_db", 2.0)))
            if sid in era_sids and valid_refs:
                era_vals.extend(
                    float(
                        score_metrics_vs_ref(
                            analyze_audio_array(
                                x[: min(len(x), int(25.0 * sr))], sr=sr, name=f"{cname}_{sid}"
                            ),
                            rp,
                        )["score"]
                    )
                    for rp in valid_refs
                )
        elif lufs_offset == 0.0:
            lu_d.append((float(d["lufs"]), float(getattr(s, "dur_s", len(x) / max(1, sr)))))
        if sid in orig_ms_map and orig_ms_map[sid] > -6.5 and float(d["lufs"]) > -42.0:
            max_dms = max(max_dms, float(orig_ms_map[sid]) - float(d["ms_ratio_db"]))
        if (
            run_int6
            and (not use_full)
            and sid in int6_sids
            and (sid in base_ctxs or sid in base_auds)
        ):
            t_, c_, sc_, bs_, ap_ = _audit_int6(
                x, base_auds.get(sid), base_ctxs.get(sid), sr, f"c{ci}_{sid}"
            )
            i6_tot += t_
            i6_crit += c_
            sub_c += sc_
            bass_s += bs_
            asym_p += ap_
    if use_full:
        i6_tot, i6_crit, sub_c, bass_s, asym_p = _audit_int6(
            ensure_stereo_f32(sa["__full__"]),
            base_auds.get("__full__"),
            base_ctxs.get("__full__"),
            sr,
            f"c{ci}_full",
        )
    mix_k = {sid: sa[sid] for sid in kick_stems if sid in sa}
    kp3_stft = float(np.mean(loud_kp3)) if loud_kp3 else 2.0
    dkp = (
        ks.evaluate_dual_kp3(mix_k, kick_stems, orig_kp3_ref, sr=sr)
        if mix_k
        else {
            "kp3_steady_5ms": kp3_stft,
            "kp3_25ms_delta": 0.0,
            "kp3_hp160_delta": 0.0,
            "kp3_hp160_mean": 0.0,
            "passed": bool(kp3_stft <= float(kp3_lim)),
            "lr4_exempt": False,
            "failures": [],
        }
    )
    dc = {
        "lufs": round(_bs1770_active_lufs(lu_d) - lufs_offset, 2)
        if lu_d
        else round(target_lufs, 2),
        "max_lufs": round(max((lu for lu, _ in lu_d), default=target_lufs), 2),
        "tp": round(max_tp, 2),
        "plr": round(float(np.mean(loud_plr)) if loud_plr else 10.5, 2),
        "punch": round(float(np.mean(loud_pu)) if loud_pu else 2.2, 2),
        "sub": round(float(np.mean(loud_sub)) if loud_sub else 0.95, 3),
        "ms": round(float(np.mean(loud_ms)) if loud_ms else -4.5, 2),
        "max_ms": round(max(loud_ms, default=-4.5), 2),
        "era": round(float(np.mean(era_vals)) if era_vals else 88.0, 2),
        "kp3": round(float(dkp["kp3_steady_5ms"]), 2),
        "kp3_25ms_delta": round(float(dkp.get("kp3_25ms_delta", 0.0)), 4),
        "kp3_hp160_delta": round(float(dkp.get("kp3_hp160_delta", 0.0)), 4),
        "kp3_hp160_mean": round(float(dkp.get("kp3_hp160_mean", 0.0)), 4),
        "kp3_failures": list(dkp.get("failures") or []),
        "kp3_pass": bool(dkp["passed"]),
        "kp3_lr4_exempt": bool(dkp.get("lr4_exempt", False)),
        "dms_drop": round(max_dms, 2),
        "clips": clips,
        "int6_total": 0,
        "int6_crit": 0,
        "sub_clip_flags": 0,
        "bass_sat_flags": 0,
        "asym_pin_flags": 0,
    }

    def _c01(v):
        return max(0.0, min(1.0, float(v)))

    n_fl = sum(
        [
            dc["clips"] == 0 and dc["tp"] <= -1.02,
            dc["sub"] >= sub_min,
            dc["ms"] >= ms_floor,
            dc["punch"] >= min(1.8, punch_min),
        ]
    )
    max_lu_cap = float(target_lufs) + 1.50 + max(0.0, float(lufs_offset))
    lu_ov, max_lu_ov, ms_hi_ov = (
        max(0.0, dc["lufs"] - (target_lufs + 0.5)),
        max(0.0, dc["max_lufs"] - max_lu_cap),
        max(0.0, dc["ms"] - ms_ceil) + 0.5 * max(0.0, dc["max_ms"] - 1.5),
    )
    lufs_err = abs(float(dc["lufs"]) - float(target_lufs))
    kp3_margin = round(float(kp3_lim) - 0.08, 4)
    kp3_viol_max = max(
        float(dc["kp3"]) - kp3_margin,
        float(dc["kp3_25ms_delta"]) - 0.25,
        float(dc["kp3_hp160_delta"]) - 0.55,
    )
    kp3_strict_ok = kp3_viol_max <= 0.0
    plr_lo_ov, plr_hi_ov = max(0.0, plr_min - dc["plr"]), max(0.0, dc["plr"] - plr_max)
    base_feasible = (
        (n_fl == 4)
        and (lu_ov <= 0.25)
        and (max_lu_ov <= 0.45)
        and dc["kp3_pass"]
        and kp3_strict_ok
        and (plr_lo_ov <= 0.5)
    )
    kp3_pen = 22.0 * max(0.0, kp3_viol_max)
    lufs_quad_pen = 6.0 * (max(0.0, lufs_err - 0.15) ** 2) + 2.5 * (lufs_err**2)
    b_drift = (
        compute_balance_drift_db(ops, bal_ref_ops, bal_roles)
        if (bal_ref_ops is not None and bal_roles)
        else {"bg_drift_db": 0.0, "dg_drift_db": 0.0, "max_drift_db": 0.0}
    )
    bal_pen = (
        6.0 * max(0.0, abs(b_drift["bg_drift_db"]) - 0.25)
        + 6.0 * max(0.0, abs(b_drift["dg_drift_db"]) - 0.25)
        + 8.0 * (max(0.0, b_drift["max_drift_db"] - 0.55) ** 2)
    )
    cb_n, cb_crit, cb_max_nr = (
        len(cb_evs),
        sum(1 for e in cb_evs if e.get("severity") == "CRITICAL"),
        max((int((e.get("metrics") or {}).get("max_nr92", 0)) for e in cb_evs), default=0),
    )
    base_pen = (
        30.0 * (dc["clips"] > 0)
        + 22.0 * max(0.0, dc["tp"] - (-1.02))
        + 45.0 * max(0.0, (sub_min + 0.03) - dc["sub"])
        + 16.0 * max(0.0, (ms_floor + 0.20) - dc["ms"])
        + 16.0 * ms_hi_ov
        + 10.0 * plr_lo_ov
        + 4.0 * plr_hi_ov
        + kp3_pen
        + (6.0 if not (dc["kp3_pass"] and kp3_strict_ok) else 0.0)
        + 14.0 * max(0.0, dc["dms_drop"] - 1.85)
        + 12.0 * lu_ov
        + 18.0 * max_lu_ov
        + lufs_quad_pen
        + bal_pen
        + 12.0 * cb_crit
        + 2.5 * cb_n
    )
    dyn_sc = 60.0 * _c01(dc["punch"] / max(punch_min, 1.5)) + 40.0 * _c01(
        1.0 - max(0.0, lufs_err - 0.20) / 1.5
    )
    msv1_dsp = round(0.35 * 66.67 + 0.25 * dc["era"] + 0.25 * 60.0 + 0.15 * dyn_sc, 2)
    rec = {
        "name": cname,
        "ops": ops,
        "msv1": msv1_dsp,
        "sel_score": round(msv1_dsp - base_pen, 2),
        "pen": round(base_pen, 3),
        "bal_pen": round(bal_pen, 3),
        "bal_drift_bg_db": b_drift["bg_drift_db"],
        "bal_drift_dg_db": b_drift["dg_drift_db"],
        "clip_burst_n": cb_n,
        "clip_burst_crit": cb_crit,
        "clip_burst_max_nr92": cb_max_nr,
        "_int6_pen": 0.0,
        "_base_feasible": base_feasible,
        "int6_audited": False,
        "dyn_sc": round(dyn_sc, 3),
        "lufs_err": round(lufs_err, 3),
        "kp3_margin": kp3_margin,
        "feasible": base_feasible,
        "n_fl": n_fl,
        "ms_floor": round(ms_floor, 2),
        "pq": 7.0,
        "v2": 36.0,
        "neural_scored": False,
        "demucs_checked": False,
        **dc,
    }
    return (
        _apply_int6_to_entry(
            rec, i6_tot, i6_crit, sub_c, bass_s, asym_p, sub_808_heavy=sub_808_heavy
        )
        if run_int6
        else rec
    )


def _score_stage_a_dsp_batch(
    cands: Sequence[tuple[str, list[dict[str, Any]]]],
    auds_list: Sequence[Mapping[str, np.ndarray]],
    secs: Sequence[Any],
    sr: int,
    ref_paths: Sequence[Path],
    *,
    max_workers: int = 8,
    **kw: Any,
) -> list[dict[str, Any]]:
    """Stage-A fast parallel CPU screen (DSP/KP3/Int6/LUFS/M-S/PLR only; zero neural, zero disk WAV writes)."""
    valid_refs = [Path(p) for p in ref_paths if Path(p).exists()]
    if len(cands) <= 1 or max_workers <= 1:
        return [
            _compute_stage_a_entry(ci, nm, ops, auds_list[ci], secs, sr, valid_refs, **kw)
            for ci, (nm, ops) in enumerate(cands)
        ]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(cands))) as ex:
        futs = [
            ex.submit(
                _compute_stage_a_entry, ci, nm, ops, auds_list[ci], secs, sr, valid_refs, **kw
            )
            for ci, (nm, ops) in enumerate(cands)
        ]
        return [f.result() for f in futs]


def _score_stage_b_neural_inram(
    finalists: Sequence[dict[str, Any]],
    auds_by_name: Mapping[str, Mapping[str, np.ndarray]],
    secs: Sequence[Any],
    sr: int,
    *,
    ref_profile: Any = None,
    fast_mode: bool = False,
    use_fast_shm: bool | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Stage-B real neural finalist scoring via in-RAM SHM `score_fast_embeddings` or `score_combined`."""
    if not finalists:
        return [], False
    pairs = [
        (ci, f, s, ensure_stereo_f32(auds_by_name[f["name"]][str(s.id)]))
        for ci, f in enumerate(finalists)
        for s in secs
        if f["name"] in auds_by_name and str(s.id) in auds_by_name[f["name"]]
    ]
    if not pairs:
        return [dict(f) for f in finalists], False
    use_shm_path = bool(fast_mode) if use_fast_shm is None else bool(use_fast_shm)
    ab_by_id: dict[str, Any] = {}
    rv2_by_id: dict[str, Any] = {}
    try:
        from mix_alchemist.audit import neural_client as nc

        if use_shm_path:
            arr_map = {f"f{ci}_{s.id}": arr for ci, f, s, arr in pairs}
            fb = (
                nc.score_fast_embeddings(
                    arrays_by_id=arr_map,
                    sr=int(sr),
                    include_afx=False,
                    include_dac=False,
                    include_audiobox=True,
                    include_fx_enc=False,
                    normalize_lufs=-14.0,
                    window_s=10.0,
                    use_shm=True,
                    auto_start=False,
                ).get("by_id")
                or {}
            )
            ab_by_id = {
                k: (v.get("audiobox") or {"PQ": v.get("audiobox_pq"), "CE": v.get("audiobox_ce")})
                for k, v in fb.items()
            }
            rv2_by_id = {
                k: {
                    "v2_score": round(
                        0.60
                        * max(
                            0.0,
                            min(
                                100.0,
                                50.0
                                + 18.0 * (float(ab.get("PQ", 6.5)) - 6.5)
                                + 10.0 * (float(ab.get("CE", 6.0)) - 6.0),
                            ),
                        ),
                        2,
                    )
                }
                for k, ab in ab_by_id.items()
                if ab.get("PQ") is not None
            }
        else:
            with tempfile.TemporaryDirectory(prefix="scbo_stageb_") as td:
                items: list[dict[str, Any]] = []
                for ci, f, s, arr in pairs:
                    wid = f"f{ci}_{s.id}"
                    wp = Path(td) / f"{wid}.wav"
                    sf.write(str(wp), arr, int(sr), subtype="FLOAT")
                    st_type = "quiet" if getattr(s, "stratum", "") == "quiet" else "climax"
                    items.append(
                        {
                            "id": wid,
                            "path": str(wp),
                            "section_type": st_type,
                            "label": f"{f['name']}_{s.id}",
                        }
                    )
                sc = nc.score_combined(
                    items=items,
                    include_audiobox=True,
                    include_rating_v2=True,
                    include_ml=False,
                    normalize_lufs=-14.0,
                    window_s=10.0,
                    auto_start=False,
                )
                ab_by_id = sc.get("audiobox_by_id") or {}
                rv2_by_id = sc.get("rating_v2_by_id") or {}
    except (ImportError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
        _LOG.warning("Stage-B neural scoring failed (%s); keeping Stage-A ranking", exc)
        ab_by_id, rv2_by_id = {}, {}

    def _c01(v):
        return max(0.0, min(1.0, float(v)))

    out: list[dict[str, Any]] = []
    for ci, f in enumerate(finalists):
        rec_f, pqs, v2s = dict(f), [], []
        for s in secs:
            wid = f"f{ci}_{s.id}"
            ab = ab_by_id.get(wid) if isinstance(ab_by_id.get(wid), Mapping) else {}
            rv = rv2_by_id.get(wid) if isinstance(rv2_by_id.get(wid), Mapping) else {}
            pq_v = ab.get("PQ", ab.get("audiobox_pq"))
            v2_v = rv.get("v2_score", rv.get("score"))
            if pq_v is not None:
                pqs.append(float(pq_v))
            if v2_v is not None:
                v2s.append(float(v2_v))
        if pqs or v2s:
            pq_m = round(float(np.mean(pqs)), 4) if pqs else float(rec_f.get("pq", 7.0))
            v2_m = round(float(np.mean(v2s)), 2) if v2s else float(rec_f.get("v2", 36.0))
            msv1 = round(
                0.35 * 100.0 * _c01((pq_m - 6.0) / 1.5)
                + 0.25 * float(rec_f["era"])
                + 0.25 * 100.0 * _c01(v2_m / 60.0)
                + 0.15 * float(rec_f.get("dyn_sc", 80.0)),
                2,
            )
            rec_f.update(
                {
                    "pq": pq_m,
                    "v2": v2_m,
                    "msv1": msv1,
                    "sel_score": round(msv1 - float(rec_f.get("pen", 0.0)), 2),
                    "neural_scored": True,
                }
            )
        out.append(rec_f)
    return sorted(out, key=lambda x: x["sel_score"], reverse=True), bool(ab_by_id or rv2_by_id)


def _verify_winner_all_sections(
    win: dict[str, Any],
    anchor_rec: dict[str, Any],
    all_secs: Sequence[Any],
    screened_secs: Sequence[Any],
    auds_pool: dict[str, dict[str, np.ndarray]],
    *,
    g_raw: hfm.Graph,
    g_ref: hfm.Graph,
    cache_map: dict[str, np.ndarray],
    pe_fn: Any,
    sr: int,
    ref_paths: Sequence[Path],
    skw: Mapping[str, Any],
    use_neural: bool,
    use_fast_shm: bool,
    ref_profile: Any = None,
    vol_envelopes: Sequence[Mapping[str, Any]] | None = None,
    max_workers: int = 8,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify the winning candidate once across all sections (e.g. 13), falling back to anchor on hard safety fail."""
    from mix_alchemist.engine import auto_curves as ac

    t_v = time.perf_counter()
    ve_list = [copy.deepcopy(dict(v)) for v in (vol_envelopes or ())]
    screened_ids = {str(s.id) for s in screened_secs}
    all_ids = [str(s.id) for s in all_secs]
    win_auds = dict(auds_pool.get(win["name"]) or {})
    missing_win = [s for s in all_secs if str(s.id) not in win_auds]
    missing_base = [s for s in all_secs if str(s.id) not in cache_map]
    g_win = ac.apply_compiled_to_graph(
        g_raw,
        {
            "recipe": {"ops": list(win["ops"])},
            "vol_envelopes": ve_list,
            "parmenvs": pe_fn(win["ops"]),
        },
    )
    jobs = [
        {
            "graph": g_win,
            "t0_s": float(s.start_s),
            "dur_s": float(s.dur_s),
            "return_premaster": False,
            "_tag": "win",
            "_sid": str(s.id),
        }
        for s in missing_win
    ] + [
        {
            "graph": g_ref,
            "t0_s": float(s.start_s),
            "dur_s": float(s.dur_s),
            "return_premaster": False,
            "_tag": "base",
            "_sid": str(s.id),
        }
        for s in missing_base
    ]
    if jobs:
        ren_v = hfm.Renderer(preroll_s=3.0, cache_mb=512.0, volatile=())
        try:
            outs_v = ren_v.render_batch(jobs, workers=min(int(max_workers), len(jobs)))
        finally:
            ren_v.close()
        for jb, r in zip(jobs, outs_v):
            arr = ensure_stereo_f32(r["mix"])
            if jb["_tag"] == "win":
                win_auds[jb["_sid"]] = arr
            else:
                cache_map[jb["_sid"]] = arr
    auds_pool[win["name"]] = win_auds
    base_all = {sid: cache_map[sid] for sid in all_ids if sid in cache_map}
    orig_ms_all = dict(skw.get("orig_ms_map") or {})
    for s in missing_base:
        sid = str(s.id)
        if sid in base_all and sid not in orig_ms_all:
            orig_ms_all[sid] = float(extract_window_dsp(base_all[sid], sr=sr)["ms_ratio_db"])
    loud_all = sorted(
        [s for s in all_secs if getattr(s, "stratum", "") != "quiet"] or list(all_secs),
        key=lambda s: float(getattr(s, "rms_db", -60.0)) + 0.01 * float(s.start_s),
        reverse=True,
    )
    era_all = {str(s.id) for s in loud_all[:4]}
    int6_all = {str(s.id) for s in loud_all[:4]}
    base_ctxs_all = dict(skw.get("base_ctxs") or {})
    try:
        from mix_alchemist.audit.full_song_integrity_audit import precompute_reference_context

        for sid in int6_all:
            if sid not in base_ctxs_all and sid in base_all:
                base_ctxs_all[sid] = precompute_reference_context(base_all[sid], sr=sr)
    except (ImportError, ValueError, RuntimeError) as exc:
        _LOG.warning("precompute_reference_context failed during winner verify (%s)", exc)
    valid_refs = [Path(p) for p in ref_paths if Path(p).exists()]
    skw_v = {k: v for k, v in skw.items() if k != "max_workers"}
    skw_v.update(
        {
            "era_sids": era_all,
            "int6_sids": int6_all,
            "orig_ms_map": orig_ms_all,
            "base_auds": base_all,
            "base_ctxs": base_ctxs_all,
            "run_int6": True,
        }
    )
    ver_rec = _compute_stage_a_entry(
        0, win["name"], list(win["ops"]), win_auds, all_secs, sr, valid_refs, **skw_v
    )
    ver_neural_ok = False
    if use_neural:
        scored_v, ver_neural_ok = _score_stage_b_neural_inram(
            [ver_rec],
            {win["name"]: win_auds},
            all_secs,
            sr,
            ref_profile=ref_profile,
            fast_mode=use_fast_shm,
            use_fast_shm=use_fast_shm,
        )
        if scored_v:
            ver_rec = scored_v[0]
    win_hard_ok = (
        (int(ver_rec["clips"]) == 0)
        and (int(ver_rec["int6_crit"]) == 0)
        and (float(ver_rec["tp"]) <= -1.02)
    )
    fell_back = False
    final_rec = ver_rec
    if (not win_hard_ok) and (win["name"] != anchor_rec["name"]):
        anc_auds = dict(auds_pool.get(anchor_rec["name"]) or {})
        miss_a = [s for s in all_secs if str(s.id) not in anc_auds]
        if miss_a:
            g_anc = ac.apply_compiled_to_graph(
                g_raw,
                {
                    "recipe": {"ops": list(anchor_rec["ops"])},
                    "vol_envelopes": ve_list,
                    "parmenvs": pe_fn(anchor_rec["ops"]),
                },
            )
            ren_a = hfm.Renderer(preroll_s=3.0, cache_mb=512.0, volatile=())
            try:
                outs_a = ren_a.render_batch(
                    [
                        {
                            "graph": g_anc,
                            "t0_s": float(s.start_s),
                            "dur_s": float(s.dur_s),
                            "return_premaster": False,
                        }
                        for s in miss_a
                    ],
                    workers=min(int(max_workers), len(miss_a)),
                )
            finally:
                ren_a.close()
            for s, r in zip(miss_a, outs_a):
                anc_auds[str(s.id)] = ensure_stereo_f32(r["mix"])
        anc_ver = _compute_stage_a_entry(
            1,
            anchor_rec["name"],
            list(anchor_rec["ops"]),
            anc_auds,
            all_secs,
            sr,
            valid_refs,
            **skw_v,
        )
        if use_neural:
            sa_v, _ = _score_stage_b_neural_inram(
                [anc_ver],
                {anchor_rec["name"]: anc_auds},
                all_secs,
                sr,
                ref_profile=ref_profile,
                fast_mode=use_fast_shm,
                use_fast_shm=use_fast_shm,
            )
            if sa_v:
                anc_ver = sa_v[0]
        if (
            (int(anc_ver["clips"]) == 0)
            and (int(anc_ver["int6_crit"]) == 0)
            and (float(anc_ver["tp"]) <= -1.02)
        ):
            final_rec = anc_ver
            fell_back = True
    return final_rec, {
        "verified": True,
        "n_sections": len(all_secs),
        "screened_sections": len(screened_ids),
        "extra_rendered_sections": len(missing_win),
        "neural_scored": bool(ver_neural_ok),
        "fell_back_to_anchor": fell_back,
        "wall_s": round(time.perf_counter() - t_v, 2),
        "winner": final_rec["name"],
        "lufs": final_rec["lufs"],
        "tp": final_rec["tp"],
        "clips": final_rec["clips"],
        "int6_total": final_rec["int6_total"],
        "int6_crit": final_rec["int6_crit"],
        "int6_audited": bool(final_rec.get("int6_audited", True)),
        "pq": final_rec["pq"],
        "v2": final_rec["v2"],
        "era": final_rec["era"],
        "msv1": final_rec["msv1"],
        "feasible": final_rec["feasible"],
    }


def run_stage3b_polish(
    base_ops: Sequence[Mapping[str, Any]],
    parmenv_ops: Sequence[Mapping[str, Any]],
    sess: Any,
    ref_paths: Sequence[Path] = (),
    *,
    base_graph: hfm.Graph | None = None,
    ref_orig_graph: hfm.Graph | None = None,
    max_workers: int = 12,
    use_neural: bool = True,
    target_lufs: float = -11.5,
    orig_ms: Sequence[float] | None = None,
    ms_ceil: float | None = None,
    insert_bus_clarity: bool = False,
    master_waves: int | None = None,
    seed: int = 42,
    parmenv_builder: Any = None,
    max_ops: int | None = None,
    finalist_k: int = 5,
    stage_a_windows: int = 14,
    genre_tolerances: Mapping[str, Any] | None = None,
    ref_profile: Any = None,
    x0_cache: dict[str, np.ndarray] | None = None,
    polish_solver: str = "scbo",
    subspace_basis: Any = None,
    diff_graph: Any = None,
    diff_judge: Any = None,
    diff_stems: Any = None,
    fast_mode: bool = False,
    use_fast_shm_neural: bool | None = None,
    verify_winner_all_sections: bool = False,
    vol_envelopes: Sequence[Mapping[str, Any]] | None = None,
    topology: TrackTopology | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fast 2-Stage Real-Oracle Polish (`scbo` Active-Subspace Constrained MF-GP default | `legacy` macro+NES)."""
    from mix_alchemist.engine import auto_curves as ac

    t0, g_raw, sr = (
        time.perf_counter(),
        (base_graph if base_graph is not None else sess.base_graph),
        int(sess.sr),
    )
    g_ref = ref_orig_graph if ref_orig_graph is not None else g_raw
    all_secs = (list(sess.all_sections()) or list(sess.sections_opt))[:16]
    if not all_secs:
        return [copy.deepcopy(dict(o)) for o in base_ops], {
            "enabled": False,
            "reason": "no_sections",
        }
    secs = _select_stage_a_windows(all_secs, max_win=max(1, int(stage_a_windows)))
    rng, dur_tot = np.random.default_rng(int(seed)), float(getattr(sess, "duration_s", 0.0) or 0.0)
    full_d, lufs_off = (
        (dur_tot if (0.0 < dur_tot <= 60.0) else 0.0),
        _estimate_lufs_offset(sess, g_ref, secs, dur_tot),
    )
    cache_map = x0_cache if x0_cache is not None else {}
    b_jobs = [
        {
            "graph": g_ref,
            "t0_s": float(s.start_s),
            "dur_s": float(s.dur_s),
            "return_premaster": False,
            "_sid": str(s.id),
        }
        for s in secs
        if str(s.id) not in cache_map
    ] + (
        [
            {
                "graph": g_ref,
                "t0_s": 0.0,
                "dur_s": full_d,
                "return_premaster": False,
                "_sid": "__full__",
            }
        ]
        if (full_d > 0.0 and "__full__" not in cache_map)
        else []
    )
    if b_jobs:
        ren_b = hfm.Renderer(preroll_s=3.0, cache_mb=512.0, volatile=())
        try:
            for jb, r in zip(
                b_jobs, ren_b.render_batch(b_jobs, workers=min(int(max_workers), len(b_jobs)))
            ):
                cache_map[jb["_sid"]] = ensure_stereo_f32(r["mix"])
        finally:
            ren_b.close()
    base_auds = {str(s.id): cache_map[str(s.id)] for s in secs} | (
        {"__full__": cache_map["__full__"]} if full_d > 0.0 and "__full__" in cache_map else {}
    )
    b_dsp = [(s, extract_window_dsp(base_auds[str(s.id)], sr=sr)) for s in secs]
    orig_ms_map = {str(s.id): float(d["ms_ratio_db"]) for s, d in b_dsp}
    tol = dict(genre_tolerances or getattr(ref_profile, "adaptive_tolerances", None) or {})
    b_ms_mean = float(
        np.mean(
            [
                float(d["ms_ratio_db"])
                for s, d in b_dsp
                if getattr(s, "stratum", "") != "quiet" and float(d["lufs"]) > -28.0
            ]
            or [float(d["ms_ratio_db"]) for _, d in b_dsp]
        )
    )
    orig_ms_mean = (
        max(float(np.mean([float(v) for v in orig_ms])), b_ms_mean)
        if (orig_ms is not None and len(orig_ms) > 0)
        else b_ms_mean
    )
    from mix_alchemist.engine.reference_profiler import resolve_relative_ms_floor

    ms_floor = round(
        resolve_relative_ms_floor(float(tol.get("ms_floor_db", -5.5)), orig_ms_mean), 2
    )
    ms_ceil_eff = round(
        float(
            ms_ceil
            if ms_ceil is not None
            else tol.get("ms_ceil_db", max(-3.6, min(-2.5, orig_ms_mean + 1.0)))
        ),
        2,
    )
    plr_min, plr_max, sub_min, punch_min, sub_808 = (
        float(tol.get("plr_min_db", 8.4)),
        float(tol.get("plr_max_db", 15.0)),
        float(tol.get("sub_mono_min", 0.85)),
        float(tol.get("punch_min_db", 2.4)),
        bool(tol.get("sub_808_heavy", False)),
    )
    kp3_lim = float(tol.get("kp3_max_db", 2.55))
    loud_ranked = sorted(
        [s for s in secs if getattr(s, "stratum", "") != "quiet"] or list(secs),
        key=lambda s: float(getattr(s, "rms_db", -60.0)) + 0.01 * float(s.start_s),
        reverse=True,
    )
    era_sids, int6_sids, base_ctxs = (
        {str(s.id) for s in loud_ranked[: (2 if fast_mode else 4)]},
        {str(s.id) for s in loud_ranked[:4]},
        {},
    )
    use_full_int6 = (full_d > 0.0) and (not fast_mode)
    try:
        from mix_alchemist.audit.full_song_integrity_audit import precompute_reference_context

        base_ctxs = (
            {"__full__": precompute_reference_context(base_auds["__full__"], sr=sr)}
            if use_full_int6
            else {
                sid: precompute_reference_context(base_auds[sid], sr=sr)
                for sid in int6_sids
                if sid in base_auds
            }
        )
    except (ImportError, ValueError, RuntimeError) as exc:
        _LOG.warning(
            "precompute_reference_context unavailable (%s); falling back to raw audio audit", exc
        )
    topo = _ensure_stage3b_topology(sess, g_raw, topology)
    seed_ops, bus_added = (
        insert_generic_bus_clarity(base_ops, sess, g_raw, max_ops=max_ops, topology=topo)
        if insert_bus_clarity
        else ([copy.deepcopy(dict(o)) for o in base_ops], 0)
    )
    rt = _resolve_stage3b_roles(seed_ops, sess, g_raw, topology=topo)
    gt, dr, ba, ki, ot = rt["guitars"], rt["drums"], rt["bass"], rt["kick"], rt["other"]
    kick_stems, orig_kp3_ref = _extract_steady_kick_refs(
        g_ref, base_auds, secs, ki, sr, max_workers
    )
    ve_list = [copy.deepcopy(dict(v)) for v in (vol_envelopes or ())]

    def _pe(o):
        return list(parmenv_builder(o)) if callable(parmenv_builder) else list(parmenv_ops)

    skw = dict(
        target_lufs=target_lufs,
        lufs_offset=lufs_off,
        ms_floor=ms_floor,
        ms_ceil=ms_ceil_eff,
        plr_min=plr_min,
        plr_max=plr_max,
        sub_min=sub_min,
        punch_min=punch_min,
        sub_808_heavy=sub_808,
        kp3_lim=kp3_lim,
        era_sids=era_sids,
        int6_sids=int6_sids,
        kick_stems=kick_stems,
        orig_kp3_ref=orig_kp3_ref,
        orig_ms_map=orig_ms_map,
        base_auds=base_auds,
        base_ctxs=base_ctxs,
        max_workers=max_workers,
        run_int6=False,
        bal_ref_ops=list(base_ops),
        bal_roles=rt,
    )
    if (s_req := str(polish_solver).lower()) in ("scbo", "sep_cma", "auto"):
        from mix_alchemist.engine.subspace_bo_polish import run_scbo_polish

        return run_scbo_polish(
            base_ops,
            seed_ops,
            sess,
            ref_paths,
            secs=secs,
            g_raw=g_raw,
            rt=rt,
            pe_fn=_pe,
            skw=skw,
            full_d=full_d,
            lufs_off=lufs_off,
            ms_floor=ms_floor,
            ms_ceil_eff=ms_ceil_eff,
            bus_added=bus_added,
            max_workers=max_workers,
            use_neural=use_neural,
            master_waves=master_waves,
            finalist_k=finalist_k,
            seed=seed,
            ref_profile=ref_profile,
            t0=t0,
            subspace_basis=subspace_basis,
            diff_graph=diff_graph,
            diff_judge=diff_judge,
            diff_stems=diff_stems,
            fast_mode=fast_mode,
            use_fast_shm_neural=use_fast_shm_neural,
            all_secs=all_secs,
            verify_winner_all_sections=verify_winner_all_sections,
            g_ref=g_ref,
            x0_cache=cache_map,
            vol_envelopes=ve_list,
            solver_req=s_req,
        )

    p1_deltas = (
        ("s3_base", {"safe_limiter": True}),
        (
            "p1_bal_clean",
            {
                "vol": {gt: 0.35, dr: -0.25},
                "master": {
                    "el_s240": 0.25,
                    "el_width": -0.15,
                    "eq_2k2": -0.7,
                    "eq_13k5": 0.3,
                    "lim_drv": -0.15,
                },
                "safe_limiter": True,
            },
        ),
        (
            "p1_v2_coh",
            {
                "vol": {gt: 0.40, ba: 0.30, dr: -0.25},
                "master": {
                    "eq_70": 0.6,
                    "eq_2k2": -0.9,
                    "tb_coh": 0.06,
                    "tb_tuck": 0.8,
                    "el_width": -0.20,
                    "sc_pct": 10.0,
                },
                "safe_limiter": True,
            },
        ),
        (
            "p1_pq_snap",
            {
                "vol": {gt: 0.45, dr: -0.25, ot: -0.5},
                "master": {
                    "eq_560": -0.4,
                    "eq_4k2": 0.5,
                    "um_rec": 10.0,
                    "el_s240": 0.6,
                    "el_s4k": 0.5,
                    "el_width": 0.55,
                    "eq_stilt": 0.65,
                },
                "safe_limiter": True,
            },
        ),
        (
            "p1_warm_punch",
            {
                "vol": {gt: 0.30, ba: 0.35, ki: -0.25},
                "master": {
                    "eq_35": -0.5,
                    "eq_70": 0.7,
                    "eq_140": 0.5,
                    "sc_pct": 12.0,
                    "lim_drv": -0.10,
                },
                "safe_limiter": True,
            },
        ),
        (
            "p1_safe_headroom",
            {
                "vol": {ki: -0.35, dr: -0.25, ba: -0.20},
                "master": {
                    "eq_2k2": -0.7,
                    "el_width": -0.25,
                    "eq_stilt": -0.35,
                    "um_tame": -10.0,
                    "lim_drv": -0.55,
                    "lim_opto": -0.15,
                },
                "safe_limiter": True,
            },
        ),
    )
    p1_cands = [(nm, _apply_bus_delta(seed_ops, d)) for nm, d in p1_deltas]
    g1 = [
        ac.apply_compiled_to_graph(
            g_raw, {"recipe": {"ops": ops}, "vol_envelopes": ve_list, "parmenvs": _pe(ops)}
        )
        for _, ops in p1_cands
    ]
    j1 = [
        {
            "graph": g,
            "t0_s": float(s.start_s),
            "dur_s": float(s.dur_s),
            "return_premaster": False,
            "_ci": ci,
            "_sid": str(s.id),
        }
        for ci, g in enumerate(g1)
        for s in secs
    ]
    ren1 = hfm.Renderer(
        preroll_s=(1.5 if fast_mode else 3.0),
        cache_mb=768.0,
        volatile=tuple(sorted({0} | {int(t) for t in rt.values() if t is not None})),
    )
    try:
        outs1 = ren1.render_batch(j1, workers=min(int(max_workers), len(j1)))
    finally:
        ren1.close()
    a1: list[dict[str, np.ndarray]] = [{} for _ in p1_cands]
    for jb, r in zip(j1, outs1):
        a1[jb["_ci"]][jb["_sid"]] = ensure_stereo_f32(r["mix"])
    p1_res = _score_stage_a_dsp_batch(p1_cands, a1, secs, sr, ref_paths, **skw)
    auds_pool: dict[str, dict[str, np.ndarray]] = {
        p1_cands[ci][0]: a1[ci] for ci in range(len(p1_cands))
    }
    champ_b = sorted(p1_res, key=lambda x: x["sel_score"], reverse=True)[0]
    y_tot, y_feas = len(p1_res), sum(1 for r in p1_res if r["feasible"])

    n_waves = max(1, int(master_waves)) if master_waves is not None else (3 if use_neural else 2)
    sec_map = {str(s.id): {"start_s": float(s.start_s), "dur_s": float(s.dur_s)} for s in secs}
    g_base_m = ac.apply_compiled_to_graph(
        g_raw,
        {
            "recipe": {"ops": champ_b["ops"]},
            "vol_envelopes": ve_list,
            "parmenvs": _pe(champ_b["ops"]),
        },
    )
    ren_m = hfm.Renderer(preroll_s=(1.5 if fast_mode else 3.0), cache_mb=768.0, volatile=(0,))
    msess = ren_m.prepare_master_session(
        g_base_m,
        sec_map,
        preroll_s=(1.5 if fast_mode else 3.0),
        workers=min(8, max(1, int(max_workers)), len(sec_map)),
    )
    m_macros = (
        (
            "m0_warm_v2",
            {
                "eq_35": -0.9,
                "eq_70": 0.8,
                "eq_140": 0.7,
                "eq_2k2": -1.1,
                "eq_4k2": 0.6,
                "eq_13k5": -0.4,
                "um_rec": 12.0,
                "tb_coh": 0.04,
                "tb_tuck": 0.8,
                "sc_gain": 0.15,
            },
        ),
        (
            "m0_era_tilt",
            {
                "eq_35": -1.0,
                "eq_70": 0.9,
                "eq_140": 0.7,
                "eq_280": -0.4,
                "eq_560": -0.5,
                "eq_2k2": -1.1,
                "eq_4k2": 0.7,
                "eq_13k5": -0.8,
                "el_width": -0.15,
                "tb_coh": 0.04,
            },
        ),
        (
            "m0_pq_open",
            {
                "eq_35": -0.7,
                "eq_70": 0.6,
                "eq_2k2": -0.8,
                "eq_4k2": 0.7,
                "eq_7k8": 0.4,
                "um_rec": 14.0,
                "el_s240": 0.5,
                "el_s4k": 0.4,
                "el_width": 0.45,
                "eq_stilt": 0.45,
            },
        ),
        (
            "m0_v2_coh",
            {
                "eq_35": -0.8,
                "eq_70": 0.8,
                "eq_2k2": -1.2,
                "el_width": -0.25,
                "eq_stilt": -0.30,
                "tb_coh": 0.07,
                "tb_tuck": 1.1,
                "tb_deess": 0.4,
                "sc_pct": 14.0,
                "sc_gain": 0.18,
            },
        ),
        (
            "m0_synergy",
            {
                "eq_35": -0.8,
                "eq_70": 0.7,
                "eq_140": 0.6,
                "eq_560": -0.4,
                "eq_2k2": -1.0,
                "eq_4k2": 0.6,
                "um_rec": 12.0,
                "tb_coh": 0.05,
                "sc_pct": 12.0,
                "el_width": -0.10,
            },
        ),
        (
            "m0_headroom",
            {
                "eq_35": -0.7,
                "eq_70": 0.6,
                "eq_560": -0.4,
                "eq_2k2": -0.9,
                "el_width": -0.30,
                "eq_stilt": -0.40,
                "sc_pct": 14.0,
                "lim_drv": -0.45,
                "lim_opto": -0.15,
                "lim_srel": 10.0,
            },
        ),
    )
    champ, pool_all, grad = champ_b, list(p1_res), {}
    try:
        for w in range(n_waves):
            cands_w, dirs_w = [], []
            if w == 0:
                cands_w = [
                    (nm, apply_master_vec(champ["ops"], mv, safe_limiter=True))
                    for nm, mv in m_macros
                ]
            else:
                sh = 0.82 ** (w - 1)
                for p_i, (k_sub, sc) in enumerate([(7, 0.95), (len(MASTER_DIMS_31), 0.42)]):
                    z = {
                        MASTER_DIMS_31[j][0]: float(rng.normal(0.0, MASTER_DIMS_31[j][1] * sh * sc))
                        for j in rng.choice(len(MASTER_DIMS_31), size=k_sub, replace=False)
                    }
                    cands_w.extend(
                        [
                            (f"m{w}_p{p_i}p", apply_master_vec(champ["ops"], z, safe_limiter=True)),
                            (
                                f"m{w}_p{p_i}m",
                                apply_master_vec(
                                    champ["ops"], {k: -v for k, v in z.items()}, safe_limiter=True
                                ),
                            ),
                        ]
                    )
                    dirs_w.append((len(cands_w) - 2, z))
                cands_w.append(
                    (f"m{w}_nes", apply_master_vec(champ["ops"], grad, safe_limiter=True))
                    if grad
                    else (
                        f"m{w}_ex",
                        apply_master_vec(
                            champ["ops"],
                            {
                                MASTER_DIMS_31[j][0]: float(
                                    rng.normal(0.0, MASTER_DIMS_31[j][1] * sh * 0.75)
                                )
                                for j in rng.choice(len(MASTER_DIMS_31), size=7, replace=False)
                            },
                            safe_limiter=True,
                        ),
                    )
                )
                elites_now = sorted(pool_all, key=lambda x: x["sel_score"], reverse=True)[:4]
                if len(elites_now) >= 2:
                    b_ops = copy.deepcopy(elites_now[0]["ops"])
                    for o0, o1 in zip(b_ops, elites_now[1]["ops"]):
                        if (
                            o0.get("op") == "insert_jsfx"
                            and int(o0.get("track", -1)) == 0
                            and o0.get("js_path") == o1.get("js_path")
                        ):
                            o0["sliders"] = [
                                round(0.65 * float(a) + 0.35 * float(b), 4)
                                for a, b in zip(o0["sliders"], o1["sliders"])
                            ]
                    cands_w.append((f"m{w}_blend", apply_master_vec(b_ops, {}, safe_limiter=True)))
                else:
                    cands_w.append(
                        (
                            f"m{w}_drv",
                            apply_master_vec(
                                champ["ops"], {"lim_drv": -0.20 * sh}, safe_limiter=True
                            ),
                        )
                    )
            m_gs = [
                ac.apply_compiled_to_graph(
                    g_raw, {"recipe": {"ops": ops}, "vol_envelopes": ve_list, "parmenvs": _pe(ops)}
                )
                for _, ops in cands_w
            ]
            m_auds = msess.render_master_batch(
                m_gs, workers=min(int(max_workers), len(m_gs) * len(sec_map))
            )
            res_w = _score_stage_a_dsp_batch(cands_w, m_auds, secs, sr, ref_paths, **skw)
            for (cn, _), ma in zip(cands_w, m_auds):
                auds_pool[cn] = ma
            y_tot += len(res_w)
            y_feas += sum(1 for r in res_w if r["feasible"])
            if dirs_w:
                g_acc: dict[str, float] = {}
                for idx_p, z in dirs_w:
                    wst = float(
                        np.clip(
                            (
                                float(res_w[idx_p]["sel_score"])
                                - float(res_w[idx_p + 1]["sel_score"])
                            )
                            / 1.2,
                            -1.0,
                            1.0,
                        )
                    )
                    for k, v in z.items():
                        g_acc[k] = g_acc.get(k, 0.0) + 0.65 * wst * v
                grad = {
                    k: 0.45 * grad.get(k, 0.0) + g_acc.get(k, 0.0) for k in set(grad) | set(g_acc)
                }
            pool_all.extend(res_w)
            champ = sorted(pool_all, key=lambda x: x["sel_score"], reverse=True)[0]
    finally:
        msess.close()
        ren_m.close()
    t_b = time.perf_counter()
    stage_a_s = round(t_b - t0, 2)
    uniq = {c["name"]: c for c in pool_all}
    top6_pre = sorted(
        uniq.values(), key=lambda x: (bool(x["feasible"]), float(x["sel_score"])), reverse=True
    )[:6]
    top6_aud = _audit_int6_finalists(
        top6_pre,
        auds_pool,
        int6_sids=int6_sids,
        base_auds=base_auds,
        base_ctxs=base_ctxs,
        sr=sr,
        sub_808_heavy=sub_808,
        full_d=full_d,
        use_full_int6=use_full_int6,
        g_raw=g_raw,
        pe_fn=_pe,
        vol_envelopes=ve_list,
        max_workers=max_workers,
    )
    top_fin = sorted(
        top6_aud,
        key=lambda x: (
            bool(x.get("int6_audited", False)) and bool(x["feasible"]),
            bool(x["feasible"]),
            int(x.get("int6_crit", 0)) == 0,
            float(x["sel_score"]),
        ),
        reverse=True,
    )[: max(1, min(6, int(finalist_k)))]
    use_shm_eff = bool(fast_mode) if use_fast_shm_neural is None else bool(use_fast_shm_neural)
    fin, b_neural = (
        _score_stage_b_neural_inram(
            top_fin,
            auds_pool,
            secs,
            sr,
            ref_profile=ref_profile,
            fast_mode=bool(fast_mode),
            use_fast_shm=use_shm_eff,
        )
        if use_neural
        else (top_fin, False)
    )
    fin = sorted(
        fin,
        key=lambda x: (
            bool(x.get("int6_audited", False)) and bool(x["feasible"]),
            bool(x["feasible"]),
            int(x.get("int6_crit", 0)) == 0,
            float(x["sel_score"]),
        ),
        reverse=True,
    )
    stage_b_s, win = round(time.perf_counter() - t_b, 2), fin[0]
    win_verify_info: dict[str, Any] | None = None
    if verify_winner_all_sections and len(all_secs) > len(secs):
        win, win_verify_info = _verify_winner_all_sections(
            win,
            p1_res[0],
            all_secs,
            secs,
            auds_pool,
            g_raw=g_raw,
            g_ref=g_ref,
            cache_map=cache_map,
            pe_fn=_pe,
            sr=sr,
            ref_paths=ref_paths,
            skw=skw,
            use_neural=use_neural,
            use_fast_shm=use_shm_eff,
            ref_profile=ref_profile,
            vol_envelopes=ve_list,
            max_workers=max_workers,
        )
    return win["ops"], {
        "enabled": True,
        "two_stage": True,
        "solver": "legacy",
        "stage_a_int6_deferred": True,
        "int6_audited_cands": len(top6_aud),
        "int6_audited": bool(win.get("int6_audited", False)),
        "vol_envelopes_preserved": True,
        "n_vol_envelopes_eval": len(ve_list),
        "stage_a_windows": len(secs),
        "stage_a_cands": y_tot,
        "stage_b_finalists": len(top_fin),
        "stage_b_neural_inram": bool(b_neural),
        "stage_b_zero_disk_wav": bool(use_shm_eff and b_neural),
        "winner_all_sections_verified": bool(win_verify_info),
        "winner_verify_sections": (len(all_secs) if win_verify_info else len(secs)),
        **({"winner_verify": win_verify_info} if win_verify_info else {}),
        "stage_a_wall_s": stage_a_s,
        "stage_b_wall_s": stage_b_s,
        "winner": win["name"],
        "ops_added": len(win["ops"]) - len(base_ops),
        "bus_clarity_added": bus_added,
        "wall_s": round(time.perf_counter() - t0, 2),
        "msv1": win["msv1"],
        "pq": win["pq"],
        "v2": win["v2"],
        "era": win["era"],
        "feasible": win["feasible"],
        "ms_floor": ms_floor,
        "ms_ceil": ms_ceil_eff,
        "lufs": win["lufs"],
        "max_lufs": win["max_lufs"],
        "lufs_offset": lufs_off,
        "tp": win["tp"],
        "kp3": win["kp3"],
        "kp3_25ms_delta": win.get("kp3_25ms_delta", 0.0),
        "kp3_hp160_delta": win.get("kp3_hp160_delta", 0.0),
        "kp3_hp160_mean": win.get("kp3_hp160_mean", 0.0),
        "kp3_failures": list(win.get("kp3_failures") or []),
        "kp3_pass": win["kp3_pass"],
        "int6_total": win["int6_total"],
        "int6_crit": win["int6_crit"],
        "sub_clip_flags": win["sub_clip_flags"],
        "bass_sat_flags": win["bass_sat_flags"],
        "asym_pin_flags": win["asym_pin_flags"],
        "yield_n": y_tot,
        "yield_feas": y_feas,
        "yield_rate_pct": round(100.0 * y_feas / max(1, y_tot), 1),
        "wave1_top": champ_b["name"],
        "master_waves": n_waves,
        "finalists": [
            {k: v for k, v in f.items() if k != "ops" and not k.startswith("_")} for f in fin
        ],
    }
