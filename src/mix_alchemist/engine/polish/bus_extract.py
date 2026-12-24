"""Hierarchical stem-tree window extraction & LF polarity gating for Stage-3B polish."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from reaper_kit.render import renderer as hfm
from scipy import signal as scisig

from mix_alchemist.engine.dsp_utils import ensure_stereo_f32, measure_lufs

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
            from reaper_kit.render.dsp_nodes import apply_reaeq

            y = apply_reaeq(
                y, fx.get("bands") or [], float(sr), eq_gain=float(fx.get("eq_gain", 1.0))
            )
        elif kind in ("js", "jsfx") and (jp := str(fx.get("path") or fx.get("js_path") or "")):
            from reaper_kit.render.jsfx_host import run_jsfx

            y = (
                (y * (10.0 ** (float((fx.get("sliders") or [0.0])[0]) / 20.0)))
                if "utility/volume" in jp.lower()
                else run_jsfx(jp, fx.get("sliders") or [], y.astype(np.float32), sr).astype(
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
    for (sid, st, _dur, stype), r in zip(train_wins, outs, strict=False):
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
