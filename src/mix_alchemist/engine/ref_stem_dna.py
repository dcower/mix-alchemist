"""Tier-1 Cached HTDemucs Stem DNA, Macro-Arc, Ceiling-Knee, Micro-Dynamics & Multi-Ref Corridors."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as sig

from mix_alchemist.engine.dsp_utils import (
    SR_DEFAULT,
    compute_fast_true_peak_dbtp,
    ensure_stereo_f32,
    measure_lufs,
)

_LOG = logging.getLogger(__name__)

STEM_DNA_SCHEMA_VER = "ref_stems_v1.0"
REF_STEMS_CACHE_DIR = Path.home() / ".cache" / "mix_alchemist" / "ref_stems_v1"
ERB16_N = 16
MICRO_BANDS_4: tuple[tuple[str, float, float], ...] = (
    ("b1_kick_sub", 40.0, 140.0),
    ("b2_snare_body", 140.0, 600.0),
    ("b3_snap", 1200.0, 5000.0),
    ("b4_cym_crisp", 5000.0, 14000.0),
)
STEM_ERB_PASSBANDS: dict[str, tuple[float, float]] = {
    "drums": (40.0, 10000.0),
    "bass": (35.0, 2500.0),
    "harmonic": (100.0, 8000.0),
    "guitar": (100.0, 8000.0),
    "vocals": (150.0, 9000.0),
}
STEM_MS_PASSBANDS: dict[str, tuple[float, float]] = {
    "drums": (300.0, 10000.0),
    "harmonic": (150.0, 8000.0),
    "guitar": (150.0, 8000.0),
    "vocals": (250.0, 8000.0),
}


def erb16_edges_and_centers(sr: int = SR_DEFAULT) -> tuple[np.ndarray, np.ndarray]:
    """Return 16-band ERB-spaced frequency edges (17,) and geometric centers (16,) in [35, 16000] Hz."""
    hi = min(16000.0, 0.45 * float(sr))
    e_lo = 21.4 * math.log10(1.0 + 0.00437 * 35.0)
    e_hi = 21.4 * math.log10(1.0 + 0.00437 * hi)
    edges = (10.0 ** (np.linspace(e_lo, e_hi, ERB16_N + 1) / 21.4) - 1.0) / 0.00437
    return edges.astype(np.float64), np.sqrt(edges[:-1] * edges[1:]).astype(np.float64)


def stem_erb16_mask(stem_name: str, sr: int = SR_DEFAULT) -> np.ndarray:
    """Boolean mask over ERB-16 bands strictly inside a stem's high-SDR passband."""
    lo, hi = STEM_ERB_PASSBANDS.get(stem_name, (40.0, 12000.0))
    edges, _ = erb16_edges_and_centers(sr)
    return ((edges[:-1] >= lo * 0.999) & (edges[1:] <= hi * 1.001)).astype(np.float32)


def _band_power_db(freqs: np.ndarray, pwr: np.ndarray, lo: float, hi: float) -> float:
    m = (freqs >= lo) & (freqs < hi)
    return 10.0 * math.log10(max(float(np.sum(pwr[m])) if np.any(m) else 1e-18, 1e-18))


def _masked_erb16_shape(
    freqs: np.ndarray, p_mid: np.ndarray, stem_name: str, sr: int
) -> tuple[list[float], list[float]]:
    edges, _ = erb16_edges_and_centers(sr)
    mask = stem_erb16_mask(stem_name, sr)
    raw = np.zeros(ERB16_N, dtype=np.float64)
    for i in range(ERB16_N):
        m = (freqs >= edges[i]) & (freqs < edges[i + 1])
        raw[i] = 10.0 * math.log10(max(float(np.sum(p_mid[m])) if np.any(m) else 1e-18, 1e-18))
    idx = mask > 0.5
    if np.any(idx):
        raw[idx] -= float(np.mean(raw[idx]))
    raw[~idx] = 0.0
    return [round(float(v), 3) for v in raw], [float(v) for v in mask]


def extract_ceiling_knee_stats(
    seg: np.ndarray,
    sr: int = SR_DEFAULT,
    *,
    lufs: float | None = None,
    med_1s_crest_db: float | None = None,
) -> dict[str, float]:
    """Extract 3 instrumentation-invariant peak-ceiling statistics (<5 ms CPU)."""
    x = ensure_stereo_f32(seg)
    xa = np.abs(x).reshape(-1)
    p99 = max(float(np.percentile(xa, 99.0)), 1e-6)
    p9999 = max(float(np.percentile(xa, 99.99)), p99)
    tail_ratio_db = 20.0 * math.log10(p9999 / p99)
    sp_db = 20.0 * math.log10(max(float(np.max(xa)), 1e-6))
    tp_db = float(compute_fast_true_peak_dbtp(x))
    tp_overshoot_db = tp_db - sp_db
    lu = float(lufs) if lufs is not None else float(measure_lufs(x, sr=sr))
    plr_db = max(4.0, tp_db - lu) if lu > -69.0 else 12.0
    if med_1s_crest_db is None:
        h1 = max(1, int(sr))
        n1 = len(x) // h1
        if n1 >= 1:
            blk = x[: n1 * h1].reshape(n1, h1, 2)
            rms1 = np.sqrt(np.mean(blk * blk, axis=(1, 2), dtype=np.float64) + 1e-18)
            pk1 = np.maximum(np.max(np.abs(blk), axis=(1, 2)).astype(np.float64), 1e-12)
            cf = (
                20.0 * np.log10(pk1[rms1 > 1e-4] / rms1[rms1 > 1e-4])
                if np.any(rms1 > 1e-4)
                else np.array([10.0])
            )
            cr = float(np.median(cf))
        else:
            cr = 10.0
    else:
        cr = float(med_1s_crest_db)
    return {
        "tail_ratio_db": round(float(tail_ratio_db), 3),
        "tp_overshoot_db": round(float(tp_overshoot_db), 3),
        "plr_minus_crest1s_db": round(float(plr_db - cr), 3),
    }


def infer_master_rails(
    adaptive_tolerances: Mapping[str, Any] | None, ceiling_knee: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Deterministically map ref regime + peak-ceiling knee to CleanMasterRackV2 upper safety rails."""
    tol = dict(adaptive_tolerances or {})
    ck = dict(ceiling_knee or {})
    regime = str(tol.get("regime", "balanced_modern"))
    ref_plr = float(tol.get("ref_plr_db", 10.5))
    tail_ratio = float(ck.get("tail_ratio_db", 1.8))
    if regime == "high_dr_acoustic" or (ref_plr >= 13.0 and tail_ratio >= 2.4):
        return {
            "regime": "high_dr_acoustic",
            "mid_triode_pct": 8.0,
            "side_pentode_pct": 3.0,
            "sub_shave_db": 0.0,
            "opto_gr_cap_db": 0.45,
        }
    if regime in ("loud_dense", "sub_808_heavy"):
        return {
            "regime": regime,
            "mid_triode_pct": 22.0,
            "side_pentode_pct": 8.0,
            "sub_shave_db": 0.08,
            "opto_gr_cap_db": 1.20,
        }
    return {
        "regime": regime,
        "mid_triode_pct": 18.0,
        "side_pentode_pct": 7.0,
        "sub_shave_db": 0.04,
        "opto_gr_cap_db": 0.95,
    }


def extract_micro_dynamics_np(seg: np.ndarray, sr: int = SR_DEFAULT) -> dict[str, Any]:
    """Extract 4-band 10ms vs 300ms RMS crest (p90 active) + 2-zone MPS (2-8 Hz, 8-32 Hz)."""
    x = ensure_stereo_f32(seg)
    xm = 0.5 * (x[:, 0].astype(np.float64) + x[:, 1].astype(np.float64))
    n = len(xm)
    hop10 = max(1, int(round(0.010 * sr)))
    n_h = max(4, n // hop10)
    xm_c = xm[: n_h * hop10]
    spec = np.fft.rfft(xm_c)
    freqs = np.fft.rfftfreq(len(xm_c), d=1.0 / float(sr))
    crest4: list[float] = []
    kern30 = np.ones(30, dtype=np.float64) / 30.0
    for _nm, lo, hi in MICRO_BANDS_4:
        mask = (freqs >= lo) & (freqs < min(hi, 0.49 * sr))
        if not np.any(mask):
            crest4.append(0.0)
            continue
        xb = np.fft.irfft(spec * mask.astype(np.float64), n=len(xm_c))
        p10 = np.mean(xb.reshape(n_h, hop10) ** 2, axis=1)
        p300 = np.convolve(np.pad(p10, (15, 14), mode="edge"), kern30, mode="valid")
        r_db = 10.0 * np.log10(np.maximum(p10, 1e-12) / np.maximum(p300, 1e-12))
        thr = max(float(np.percentile(p300, 20)), 1e-9)
        act = p300 >= thr
        val = float(np.percentile(r_db[act] if np.any(act) else r_db, 90))
        crest4.append(round(float(np.clip(val, 0.0, 24.0)), 3))
    env10 = np.sqrt(np.mean(xm_c.reshape(n_h, hop10) ** 2, axis=1) + 1e-12)
    e_mod = np.abs(np.fft.rfft(env10 - float(np.mean(env10)))) ** 2
    f_mod = np.fft.rfftfreq(n_h, d=0.010)
    e_tot = max(float(np.sum(e_mod)), 1e-12)
    mps_gr = math.sqrt(float(np.sum(e_mod[(f_mod >= 2.0) & (f_mod < 8.0)])) / e_tot + 1e-10)
    mps_tr = math.sqrt(float(np.sum(e_mod[(f_mod >= 8.0) & (f_mod <= 32.0)])) / e_tot + 1e-10)
    mps_432 = math.sqrt(float(np.sum(e_mod[(f_mod >= 4.0) & (f_mod <= 32.0)])) / e_tot + 1e-10)
    return {
        "crest4_db": crest4,
        "mps_groove_2_8hz": round(float(mps_gr), 5),
        "mps_transient_8_32hz": round(float(mps_tr), 5),
        "erb_mps_4_32hz": round(float(mps_432), 5),
    }


def extract_stem_dna_from_waveforms(
    mix_seg: np.ndarray, stems_dict: Mapping[str, np.ndarray], sr: int = SR_DEFAULT
) -> tuple[dict[str, Any], np.ndarray]:
    """Extract compact (~4 KB JSON) vocal-invariant HTDemucs Stem DNA + exact `r_inst = mix - vocals`."""
    x = ensure_stereo_f32(mix_seg)
    n = len(x)

    def _norm(a):
        return ensure_stereo_f32(a)[:n] if a is not None else np.zeros((n, 2), dtype=np.float32)

    s_drums = _norm(stems_dict.get("drums"))
    s_bass = _norm(stems_dict.get("bass"))
    s_voc = _norm(stems_dict.get("vocals"))
    s_gtr = _norm(stems_dict.get("guitar"))
    s_piano = _norm(stems_dict.get("piano"))
    s_other = _norm(stems_dict.get("other"))
    s_harm = (s_gtr + s_piano + s_other).astype(np.float32)

    r_inst = (x - s_voc).astype(np.float32)
    e_mix = float(np.mean(x.astype(np.float64) ** 2)) + 1e-18
    e_voc = float(np.mean(s_voc.astype(np.float64) ** 2))
    e_inst = float(np.mean(r_inst.astype(np.float64) ** 2)) + 1e-18
    if not (0.05 * e_mix <= e_inst <= 1.25 * e_mix):
        r_inst = (0.5 * r_inst + 0.5 * x).astype(np.float32)
        e_inst = float(np.mean(r_inst.astype(np.float64) ** 2)) + 1e-18

    inst_lu = float(measure_lufs(r_inst, sr=sr))
    voc_lu = float(measure_lufs(s_voc, sr=sr))
    voc_share = e_voc / e_mix
    voc_active = bool((voc_lu > inst_lu - 18.0) and (voc_lu > -52.0) and (voc_share >= 0.04))
    voc_vs_inst = round(voc_lu - inst_lu, 3) if voc_active else None

    nfft = min(4096, max(1024, 1 << int(math.floor(math.log2(max(1024, n))))))

    def _psd_ms(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = 0.5 * (arr[:, 0].astype(np.float64) + arr[:, 1].astype(np.float64))
        s = 0.5 * (arr[:, 0].astype(np.float64) - arr[:, 1].astype(np.float64))
        f, pm = sig.welch(m, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
        _, ps = sig.welch(s, fs=sr, nperseg=nfft, noverlap=nfft // 2, scaling="spectrum")
        return f, np.maximum(pm, 1e-24), np.maximum(ps, 1e-24)

    stems_out: dict[str, dict[str, Any]] = {}
    psds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for nm, arr in (
        ("drums", s_drums),
        ("bass", s_bass),
        ("harmonic", s_harm),
        ("guitar", s_gtr),
        ("vocals", s_voc),
    ):
        f, pm, ps = _psd_ms(arr)
        psds[nm] = (f, pm, ps)
        slu = float(measure_lufs(arr, sr=sr))
        rel_inst = round(slu - inst_lu, 3)
        e_s = float(np.mean(arr.astype(np.float64) ** 2))
        share_inst = round(min(2.0, e_s / e_inst), 4)
        active = (
            voc_active
            if nm == "vocals"
            else bool((slu > inst_lu - 22.0) and (slu > -56.0) and (share_inst >= 0.015))
        )
        if nm == "guitar":
            reliable = bool(active and share_inst >= 0.12 and rel_inst > -14.0)
        else:
            reliable = active
        erb16, mask16 = _masked_erb16_shape(f, pm, nm, sr)
        ms_val = None
        if nm in STEM_MS_PASSBANDS and active and rel_inst > -12.0:
            lo_m, hi_m = STEM_MS_PASSBANDS[nm]
            m_b = (f >= lo_m) & (f < min(hi_m, 0.49 * sr))
            if np.any(m_b):
                ms_val = round(
                    10.0
                    * math.log10(
                        max(float(np.sum(ps[m_b])), 1e-18) / max(float(np.sum(pm[m_b])), 1e-18)
                    ),
                    3,
                )
        stems_out[nm] = {
            "active": bool(active),
            "reliable": bool(reliable),
            "rel_lufs_inst_db": rel_inst,
            "energy_share_inst": share_inst,
            "erb16_shape_db": erb16,
            "erb16_mask": mask16,
            "ms_width_db": ms_val,
        }

    f_d, pm_d, _ = psds["drums"]
    f_b, pm_b, _ = psds["bass"]
    sub_arch = {
        "kick_vs_bass_sub_db": round(
            _band_power_db(f_d, pm_d, 35.0, 100.0) - _band_power_db(f_b, pm_b, 35.0, 100.0), 3
        ),
        "bass_sub_vs_growl_db": round(
            _band_power_db(f_b, pm_b, 35.0, 95.0) - _band_power_db(f_b, pm_b, 150.0, 600.0), 3
        ),
        "drum_low_vs_snap_db": round(
            _band_power_db(f_d, pm_d, 45.0, 120.0) - _band_power_db(f_d, pm_d, 1500.0, 5000.0), 3
        ),
    }
    drums_md = extract_micro_dynamics_np(s_drums, sr=sr) if stems_out["drums"]["active"] else None
    dna = {
        "schema": STEM_DNA_SCHEMA_VER,
        "stem_dna_available": True,
        "source": "htdemucs_6s",
        "inst_lufs": round(inst_lu, 3),
        "ref_has_vocals": bool(voc_active),
        "vocal_energy_share": round(float(voc_share), 4),
        "vocal_vs_inst_db": voc_vs_inst,
        "stems": stems_out,
        "sub_arch": sub_arch,
        "drums_micro_dynamics": drums_md,
    }
    return dna, r_inst


def extract_macro_arc_fields(
    strata: Mapping[str, Mapping[str, Any]],
    strat_meta: Mapping[str, Any],
    dur_s: float,
    win_plrs: Sequence[float],
) -> dict[str, Any]:
    """Compute macro-dynamic arc fields driving Stage-4 RefCurves & Stage-3 gain-delta corridor."""
    pk, q = strata.get("peak") or {}, strata.get("quiet") or {}
    lp, lq = (
        float(strat_meta.get("lufs_p95", pk.get("lufs", -11.5))),
        float(strat_meta.get("lufs_p10", q.get("lufs", -15.0))),
    )
    l50 = float(strat_meta.get("lufs_p50", (strata.get("mid") or pk).get("lufs", 0.5 * (lp + lq))))
    ms_swing = float(
        np.clip(
            float(pk.get("ms_ratio_db", -4.5))
            - float(q.get("ms_ratio_db", pk.get("ms_ratio_db", -4.5))),
            -1.0,
            3.0,
        )
    )
    pk_hi = float((pk.get("ms5_db") or {}).get("high", pk.get("ms_ratio_db", -4.5)))
    q_hi = float((q.get("ms5_db") or {}).get("high", pk_hi))
    ms_hi_swing = float(np.clip(pk_hi - q_hi, -2.5, 3.0))
    plrs = np.asarray(list(win_plrs) or [float(pk.get("plr_db", 10.5))], dtype=np.float64)
    arc_conf = bool((not bool(q.get("is_fallback", True))) and (float(dur_s) >= 60.0))
    return {
        "delta_l_p95_p10": round(max(0.0, lp - lq), 3),
        "delta_l_p95_p50": round(max(0.0, lp - l50), 3),
        "ms_swing_db": round(ms_swing, 3),
        "ms_high_swing_db": round(ms_hi_swing, 3),
        "plr_p10_db": round(float(np.percentile(plrs, 10)), 3),
        "plr_p50_db": round(float(np.percentile(plrs, 50)), 3),
        "plr_p90_db": round(float(np.percentile(plrs, 90)), 3),
        "ref_dur_s": round(float(dur_s), 2),
        "arc_confident": arc_conf,
    }


def _tier1_cache_key(ref_id: str | Path, sr: int, fast_mode: bool) -> str:
    p = Path(ref_id).expanduser()
    if p.exists():
        st = p.stat()
        raw = f"{STEM_DNA_SCHEMA_VER}|{p.resolve()}|{st.st_size}|{int(st.st_mtime)}|{int(sr)}|{int(fast_mode)}"
    else:
        raw = f"{STEM_DNA_SCHEMA_VER}|{ref_id}|{int(sr)}|{int(fast_mode)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError as exc:
            _LOG.debug("Failed removing temp cache file %s: %s", tmp, exc)


def fetch_or_cache_ref_stem_dna(
    ref_id: str | Path,
    peak_windows: Sequence[np.ndarray],
    sr: int = SR_DEFAULT,
    *,
    cache_dir: str | Path | None = REF_STEMS_CACHE_DIR,
    use_neural: bool = True,
    auto_start_daemon: bool = False,
    provided_stems: Mapping[str, np.ndarray] | None = None,
    fast_mode: bool = False,
    force_recompute: bool = False,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Load or extract compact (~4 KB JSON, 0 WAVs) per-ref HTDemucs Stem DNA from Tier-1 cache."""
    cpath = (
        (Path(cache_dir) / f"ref_{_tier1_cache_key(ref_id, sr, fast_mode)}.json")
        if cache_dir is not None
        else None
    )
    if cpath is not None and not force_recompute and provided_stems is None and cpath.exists():
        try:
            doc = json.loads(cpath.read_text(encoding="utf-8"))
            if doc.get("schema") == STEM_DNA_SCHEMA_VER and bool(doc.get("stem_dna_available")):
                return doc, None
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            _LOG.warning("Failed reading Tier-1 stem DNA cache %s (%s); recomputing", cpath, exc)
    if provided_stems is not None and peak_windows:
        dna, r_inst = extract_stem_dna_from_waveforms(peak_windows[0], provided_stems, sr=sr)
        dna["source"] = "provided_stems"
        if cpath is not None:
            _atomic_write_json(cpath, dna)
        return dna, r_inst
    if not use_neural or not peak_windows:
        return {
            "schema": STEM_DNA_SCHEMA_VER,
            "stem_dna_available": False,
            "source": "unavailable",
            "stems": {},
            "sub_arch": {},
        }, None
    try:
        from mix_alchemist.audit import neural_client as nc

        wins = list(peak_windows[: (1 if fast_mode else 2)])
        res = nc.score_demucs_profiles(
            arrays_by_id={f"w{i}": ensure_stereo_f32(w) for i, w in enumerate(wins)},
            sr=int(sr),
            auto_start=auto_start_daemon,
        )
        if res and res.get("available") and res.get("profiles"):
            profs = list(res["profiles"].values())
            dna = _merge_window_stem_dnas(profs)
            if cpath is not None and dna.get("stem_dna_available"):
                _atomic_write_json(cpath, dna)
            return dna, None
    except (ImportError, OSError, TimeoutError, RuntimeError) as exc:
        _LOG.warning("Remote HTDemucs Stem DNA fetch failed for %s: %s", ref_id, exc)
    return {
        "schema": STEM_DNA_SCHEMA_VER,
        "stem_dna_available": False,
        "source": "unavailable",
        "stems": {},
        "sub_arch": {},
    }, None


def _merge_window_stem_dnas(profs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if len(profs) == 1:
        return dict(profs[0])
    out = dict(profs[0])
    stems: dict[str, dict[str, Any]] = {}
    for nm in ("drums", "bass", "harmonic", "guitar", "vocals"):
        rows = [p["stems"][nm] for p in profs if nm in (p.get("stems") or {})]
        if not rows:
            continue
        act = any(bool(r.get("active")) for r in rows)
        rel = any(bool(r.get("reliable")) for r in rows)
        ms_vals = [float(r["ms_width_db"]) for r in rows if r.get("ms_width_db") is not None]
        stems[nm] = {
            "active": act,
            "reliable": rel,
            "rel_lufs_inst_db": round(
                float(np.median([float(r["rel_lufs_inst_db"]) for r in rows])), 3
            ),
            "energy_share_inst": round(
                float(np.median([float(r["energy_share_inst"]) for r in rows])), 4
            ),
            "erb16_shape_db": [
                round(float(v), 3)
                for v in np.median(
                    np.asarray([r["erb16_shape_db"] for r in rows], dtype=np.float64), axis=0
                )
            ],
            "erb16_mask": list(rows[0]["erb16_mask"]),
            "ms_width_db": round(float(np.median(ms_vals)), 3) if ms_vals else None,
        }
    out["stems"] = stems
    out["sub_arch"] = {
        k: round(
            float(
                np.median(
                    [float(p["sub_arch"][k]) for p in profs if k in (p.get("sub_arch") or {})]
                )
            ),
            3,
        )
        for k in ("kick_vs_bass_sub_db", "bass_sub_vs_growl_db", "drum_low_vs_snap_db")
    }
    out["ref_has_vocals"] = any(bool(p.get("ref_has_vocals")) for p in profs)
    vvs = [float(p["vocal_vs_inst_db"]) for p in profs if p.get("vocal_vs_inst_db") is not None]
    out["vocal_vs_inst_db"] = round(float(np.median(vvs)), 3) if vvs else None
    dm = [
        p["drums_micro_dynamics"]
        for p in profs
        if isinstance(p.get("drums_micro_dynamics"), Mapping)
    ]
    if dm:
        out["drums_micro_dynamics"] = {
            "crest4_db": [
                round(float(v), 3)
                for v in np.median(
                    np.asarray([d["crest4_db"] for d in dm], dtype=np.float64), axis=0
                )
            ],
            "mps_groove_2_8hz": round(
                float(np.median([float(d["mps_groove_2_8hz"]) for d in dm])), 5
            ),
            "mps_transient_8_32hz": round(
                float(np.median([float(d["mps_transient_8_32hz"]) for d in dm])), 5
            ),
        }
    return out


def compute_corridor_bounds(
    arr: np.ndarray, *, margin_scale: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Compute multi-ref feasible box [lo, hi] with m(K)=1.0/0.75/0.50 & Tukey IQR clamp for K>=5."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    k = int(a.shape[0])
    m = (1.0 if k <= 1 else (0.75 if k == 2 else 0.50)) * float(margin_scale)
    if k >= 5:
        q1, q3 = np.percentile(a, 25, axis=0), np.percentile(a, 75, axis=0)
        iqr = np.maximum(q3 - q1, 1e-6)
        a_cl = np.clip(a, q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        return (np.min(a_cl, axis=0) - m).astype(np.float32), (np.max(a_cl, axis=0) + m).astype(
            np.float32
        )
    return (np.min(a, axis=0) - m).astype(np.float32), (np.max(a, axis=0) + m).astype(np.float32)


def infer_adaptive_kp3_max_db(ref_kp3_db: float, regime: str) -> float:
    """Ref-adaptive KP3 limit: 2.55 dB default; up to 4.50 dB only for pumping EDM/Pop refs."""
    if float(ref_kp3_db) > 2.30 and str(regime) in ("sub_808_heavy", "loud_dense"):
        return round(float(np.clip(max(2.55, float(ref_kp3_db) + 0.55), 2.55, 4.50)), 3)
    return 2.55


def aggregate_multi_ref_corridors(
    per_ref_records: Sequence[Mapping[str, Any]], adaptive_tolerances: Mapping[str, Any]
) -> dict[str, Any]:
    """Aggregate K>=1 per-ref profiles into Dual-Geometry corridors, micro-dynamics, stem DNA & rails."""
    if not per_ref_records:
        return {"master_rails": infer_master_rails(adaptive_tolerances), "kp3_max_db": 2.55}
    b7 = np.asarray([r["b7_db"] for r in per_ref_records], dtype=np.float32)
    b9 = np.asarray([r["b9_db"] for r in per_ref_records], dtype=np.float32)
    ms5 = np.asarray([r["ms5_db"] for r in per_ref_records], dtype=np.float32)
    c4 = np.asarray([r["micro_dynamics"]["crest4_db"] for r in per_ref_records], dtype=np.float32)
    mps2 = np.asarray(
        [
            [r["micro_dynamics"]["mps_groove_2_8hz"], r["micro_dynamics"]["mps_transient_8_32hz"]]
            for r in per_ref_records
        ],
        dtype=np.float32,
    )
    kp3_ref = float(np.median([float(r.get("kick_pump_db", 0.0)) for r in per_ref_records]))
    kp3_max = infer_adaptive_kp3_max_db(
        kp3_ref, str(adaptive_tolerances.get("regime", "balanced_modern"))
    )
    sh_ratios = [
        float(r["sharp_acum"]) / max(float(r["sharp_raw_bark"]), 1e-4)
        for r in per_ref_records
        if r.get("sharp_raw_bark") and r.get("sharp_acum")
    ]
    sharp_cal = round(float(np.clip(np.median(sh_ratios), 0.40, 2.50)), 4) if sh_ratios else 0.95
    ck_med = {
        k: round(float(np.median([float(r["ceiling_knee"][k]) for r in per_ref_records])), 3)
        for k in ("tail_ratio_db", "tp_overshoot_db", "plr_minus_crest1s_db")
    }
    c4_lo, c4_hi = compute_corridor_bounds(c4, margin_scale=1.2)
    m2_lo, m2_hi = compute_corridor_bounds(mps2, margin_scale=0.05)
    b9_lo, b9_hi = compute_corridor_bounds(b9, margin_scale=1.0)
    ms5_lo, ms5_hi = compute_corridor_bounds(ms5, margin_scale=1.0)
    b7_lo, b7_hi = compute_corridor_bounds(b7, margin_scale=1.0)

    dnas = [
        r["stem_dna"]
        for r in per_ref_records
        if isinstance(r.get("stem_dna"), Mapping) and r["stem_dna"].get("stem_dna_available")
    ]
    stem_agg: dict[str, Any] = {
        "stem_dna_available": bool(dnas),
        "n_refs": len(dnas),
        "stems": {},
        "sub_arch": {},
    }
    if dnas:
        for nm in ("drums", "bass", "harmonic", "guitar", "vocals"):
            act_rows = [
                d["stems"][nm]
                for d in dnas
                if nm in (d.get("stems") or {}) and d["stems"][nm].get("reliable")
            ]
            if not act_rows:
                stem_agg["stems"][nm] = {"active": False, "reliable": False}
                continue
            rels = np.asarray([float(x["rel_lufs_inst_db"]) for x in act_rows], dtype=np.float32)
            erbs = np.asarray([x["erb16_shape_db"] for x in act_rows], dtype=np.float32)
            r_lo, r_hi = compute_corridor_bounds(rels[:, None], margin_scale=1.5)
            e_lo, e_hi = compute_corridor_bounds(erbs, margin_scale=1.2)
            ms_vals = [
                float(x["ms_width_db"]) for x in act_rows if x.get("ms_width_db") is not None
            ]
            ms_box = (
                compute_corridor_bounds(
                    np.asarray(ms_vals, dtype=np.float32)[:, None], margin_scale=1.5
                )
                if ms_vals
                else None
            )
            stem_agg["stems"][nm] = {
                "active": True,
                "reliable": True,
                "rel_lufs_inst_lo": round(float(r_lo[0]), 3),
                "rel_lufs_inst_hi": round(float(r_hi[0]), 3),
                "erb16_refs": [[round(float(v), 3) for v in row] for row in erbs],
                "erb16_lo": [round(float(v), 3) for v in e_lo],
                "erb16_hi": [round(float(v), 3) for v in e_hi],
                "erb16_mask": list(act_rows[0]["erb16_mask"]),
                "ms_lo": round(float(ms_box[0][0]), 3) if ms_box is not None else None,
                "ms_hi": round(float(ms_box[1][0]), 3) if ms_box is not None else None,
            }
        for k in ("kick_vs_bass_sub_db", "bass_sub_vs_growl_db", "drum_low_vs_snap_db"):
            vals = np.asarray(
                [float(d["sub_arch"][k]) for d in dnas if k in (d.get("sub_arch") or {})],
                dtype=np.float32,
            )
            if len(vals):
                lo_v, hi_v = compute_corridor_bounds(vals[:, None], margin_scale=1.5)
                stem_agg["sub_arch"][k] = {
                    "lo": round(float(lo_v[0]), 3),
                    "hi": round(float(hi_v[0]), 3),
                    "med": round(float(np.median(vals)), 3),
                }
        vvs = [float(d["vocal_vs_inst_db"]) for d in dnas if d.get("vocal_vs_inst_db") is not None]
        if vvs:
            v_lo, v_hi = compute_corridor_bounds(
                np.asarray(vvs, dtype=np.float32)[:, None], margin_scale=1.5
            )
            stem_agg["vocal_vs_inst_lo"], stem_agg["vocal_vs_inst_hi"] = (
                round(float(v_lo[0]), 3),
                round(float(v_hi[0]), 3),
            )
        dms = [
            d["drums_micro_dynamics"]["crest4_db"]
            for d in dnas
            if isinstance(d.get("drums_micro_dynamics"), Mapping)
        ]
        if dms:
            dc_lo, dc_hi = compute_corridor_bounds(
                np.asarray(dms, dtype=np.float32), margin_scale=1.5
            )
            stem_agg["drums_crest4_lo"] = [round(float(v), 3) for v in dc_lo]
            stem_agg["drums_crest4_hi"] = [round(float(v), 3) for v in dc_hi]

    return {
        "b7_lo": b7_lo.tolist(),
        "b7_hi": b7_hi.tolist(),
        "b9_lo": b9_lo.tolist(),
        "b9_hi": b9_hi.tolist(),
        "ms5_lo": ms5_lo.tolist(),
        "ms5_hi": ms5_hi.tolist(),
        "crest4_lo": [round(float(v), 3) for v in c4_lo],
        "crest4_hi": [round(float(v), 3) for v in c4_hi],
        "mps2_lo": [round(float(v), 5) for v in np.maximum(0.0, m2_lo)],
        "mps2_hi": [round(float(v), 5) for v in m2_hi],
        "ref_kp3_db": round(kp3_ref, 3),
        "kp3_max_db": kp3_max,
        "sharp_cal": sharp_cal,
        "ceiling_knee": ck_med,
        "master_rails": infer_master_rails(adaptive_tolerances, ck_med),
        "stem_dna": stem_agg,
    }
