"""Anonymized Commercial Pro-Master Manifold Builder & Cache for MixScore v3.

Scans an arbitrary local audio catalog directory, assigns strictly anonymized IDs
(R01..RN — NEVER persisting filenames, folder names, artist, album, or track titles!),
computes robust multi-album DSP corridors + 32-band ERB envelopes + 3/3 held-out neural
centroids & embedding banks, and caches the result under `.rpp_cache/msv3_ref_manifold/`.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from mix_alchemist.engine.eval_firewall_backends import HeldOutPerceptualHub

_LOG = logging.getLogger(__name__)

AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".flac", ".mp3", ".m4a", ".aiff", ".aif", ".ogg"}
)
_CACHE_ROOT = (
    Path(os.environ["ALCHEMIST_CACHE_DIR"]).expanduser()
    if os.environ.get("ALCHEMIST_CACHE_DIR")
    else Path(__file__).resolve().parents[1] / ".rpp_cache"
)
DEFAULT_MANIFOLD_CACHE_DIR = _CACHE_ROOT / "msv3_ref_manifold"
DEFAULT_ROCK_METAL_MANIFOLD_PATH = DEFAULT_MANIFOLD_CACHE_DIR / "rock_metal_manifold_v31.json"
LEGACY_ROCK_METAL_MANIFOLD_PATH = DEFAULT_MANIFOLD_CACHE_DIR / "rock_metal_manifold.json"

_MANIFOLD_MEM_CACHE: dict[str, tuple[float, CommercialManifold]] = {}


@dataclass(frozen=True)
class CommercialManifold:
    """Strictly anonymized commercial pro-master corridor + held-out neural manifold."""

    schema_version: str
    genre: str
    generated_at_utc: str
    n_tracks: int
    n_active_tracks: int
    n_quiet_tracks: int
    track_ids: list[str]
    active_track_ids: list[str]
    corridor_overrides: dict[str, float]
    erb32_lo_db: list[float]
    erb32_hi_db: list[float]
    erb32_median_db: list[float]
    erb32_q25_db: list[float] = field(default_factory=list)
    erb32_q75_db: list[float] = field(default_factory=list)
    neural_centroids: dict[str, list[float]] = field(default_factory=dict)
    neural_banks: dict[str, list[list[float]]] = field(default_factory=dict)
    encodec_std: list[float] = field(default_factory=list)
    per_track_stats: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def neural_refs_dict(self) -> dict[str, Any]:
        """Return numpy-ready reference embedding banks for HeldOutPerceptualHub."""
        out: dict[str, Any] = {}
        for key in ("mert_v1_95m", "clap_48k_pam", "encodec_48k_stereo"):
            bank = self.neural_banks.get(key)
            if bank:
                out[key] = [np.asarray(v, dtype=np.float32) for v in bank]
            elif self.neural_centroids.get(key):
                out[key] = [np.asarray(self.neural_centroids[key], dtype=np.float32)]
        if self.encodec_std:
            out["encodec_std"] = np.asarray(self.encodec_std, dtype=np.float64)
        return out

    def erb32_corridor_tuple(self) -> tuple[np.ndarray, np.ndarray] | None:
        if len(self.erb32_lo_db) == 32 and len(self.erb32_hi_db) == 32:
            return (
                np.asarray(self.erb32_lo_db, dtype=np.float64),
                np.asarray(self.erb32_hi_db, dtype=np.float64),
            )
        return None

    def erb32_core_tuple(self) -> tuple[np.ndarray, np.ndarray] | None:
        if len(self.erb32_q25_db) == 32 and len(self.erb32_q75_db) == 32:
            return (
                np.asarray(self.erb32_q25_db, dtype=np.float64),
                np.asarray(self.erb32_q75_db, dtype=np.float64),
            )
        return None

    def stem_balance_corridor_dict(self) -> dict[str, float] | None:
        """Return pro-manifold calibrated stem-balance corridor overrides if present."""
        keys = (
            "drums_minus_guitars_lo_db",
            "drums_minus_guitars_hi_db",
            "drums_minus_guitars_core_hi_db",
            "bass_minus_guitars_lo_db",
            "bass_minus_guitars_hi_db",
        )
        if all(k in self.corridor_overrides for k in keys):
            return {k: float(self.corridor_overrides[k]) for k in keys}
        return None


def _read_representative_window(
    audio_path: Path, win_s: float = 8.0
) -> tuple[np.ndarray, int, float]:
    """Read highest-RMS stereo float32 window across 25%/50%/72% of a track (zero full-file load)."""
    from mix_alchemist.engine.mix_score_v3_dsp import ensure_stereo_f32

    info = sf.info(str(audio_path))
    sr = int(info.samplerate)
    total_frames = int(info.frames)
    dur_s = float(total_frames) / float(max(sr, 1))
    n_win = min(total_frames, int(round(win_s * sr)))
    best_x: np.ndarray | None = None
    best_rms = -1.0
    for frac in (0.25, 0.50, 0.72):
        start = max(0, min(total_frames - n_win, int(total_frames * frac) - n_win // 2))
        x, _ = sf.read(str(audio_path), start=start, frames=n_win, dtype="float32", always_2d=True)
        rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
        if rms > best_rms:
            best_rms = rms
            best_x = ensure_stereo_f32(x)
    assert best_x is not None
    return best_x, sr, dur_s


def _tukey_bounds(
    values: list[float], pad_lo: float = 0.0, pad_hi: float = 0.0
) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    q25, q75 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
    iqr = max(q75 - q25, 1e-6)
    lo = max(float(np.min(arr)), q25 - 1.5 * iqr) - pad_lo
    hi = min(float(np.max(arr)), q75 + 1.5 * iqr) + pad_hi
    return float(lo), float(hi)


def build_commercial_manifold(
    catalog_dir: Path | str,
    *,
    genre: str = "rock_metal",
    cache_path: Path | str | None = None,
    use_neural: bool = True,
    use_demucs: bool | None = None,
    win_s: float = 8.0,
) -> CommercialManifold:
    """Scan all audio under `catalog_dir`, anonymize as R01..RN, and cache corridor + 3/3 neural manifold."""
    from mix_alchemist.engine.eval_firewall import probe_heldout_backends
    from mix_alchemist.engine.mix_score_v3_dsp import (
        GENRE_CORRIDORS,
        _compute_4band_micro_crest_and_pumping,
        _compute_iacc_and_stereo,
        _local_resonance_spike_db,
        compute_active_stem_balance_db,
        compute_erb32_profile,
        compute_lowmid_decay_cleanliness,
        compute_mud_to_presence_db,
        compute_translation_pillar,
        measure_lufs_bs1770,
        measure_mosqito_ecma,
        measure_true_peak_dbtp,
    )

    root = Path(catalog_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Catalog directory not found: {root}")
    audio_files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )
    if not audio_files:
        raise ValueError("No readable audio files found under catalog directory")

    hub = HeldOutPerceptualHub(enable_neural=use_neural)
    base_corr = GENRE_CORRIDORS.get(genre, GENRE_CORRIDORS["universal"])
    eff_demucs = bool(use_neural if use_demucs is None else use_demucs)
    demucs_ready = eff_demucs and bool(probe_heldout_backends()["htdemucs_6s"].available)
    if demucs_ready:
        from mix_alchemist.engine.mix_score_v3 import separate_stems_htdemucs6s
    else:
        separate_stems_htdemucs6s = None  # type: ignore[assignment]

    track_ids: list[str] = []
    active_ids: list[str] = []
    quiet_ids: list[str] = []
    per_track_stats: dict[str, dict[str, float]] = {}

    active_lufs: list[float] = []
    active_plr: list[float] = []
    active_sharp: list[float] = []
    active_rough: list[float] = []
    active_sm: list[float] = []
    active_sub_c: list[float] = []
    active_car_boom: list[float] = []
    active_ear_sharp: list[float] = []
    active_ear_3k6k: list[float] = []
    active_pump: list[float] = []
    active_slopes: list[float] = []
    active_harsh: list[float] = []
    active_spike: list[float] = []
    active_mc: list[float] = []
    active_mud_pres: list[float] = []
    active_lm_mtf: list[float] = []
    active_lm_mod: list[float] = []
    active_erbs: list[np.ndarray] = []
    active_dg_db: list[float] = []
    active_bg_db: list[float] = []

    neural_banks_raw: dict[str, list[np.ndarray]] = {
        "mert_v1_95m": [],
        "clap_48k_pam": [],
        "encodec_48k_stereo": [],
    }

    for idx, fpath in enumerate(audio_files, 1):
        rid = f"R{idx:02d}"
        try:
            seg, sr, dur_s = _read_representative_window(fpath, win_s=win_s)
        except (RuntimeError, OSError, ValueError) as exc:
            _LOG.warning("Skipping unreadable catalog item %s: %s", rid, type(exc).__name__)
            continue

        lufs = measure_lufs_bs1770(seg, sr)
        tp = measure_true_peak_dbtp(seg)
        plr = tp - lufs
        erb_db, freqs, psd, centers = compute_erb32_profile(seg, sr)
        spike_w_db, _, harsh_prom_db = _local_resonance_spike_db(freqs, psd, sr)
        m_fit = (centers >= 80.0) & (centers <= 10000.0)
        slope = float(np.polyfit(np.log2(centers[m_fit] / 1000.0), erb_db[m_fit], 1)[0])
        mq = measure_mosqito_ecma(seg, sr)
        mdyn = _compute_4band_micro_crest_and_pumping(seg, sr)
        st = _compute_iacc_and_stereo(seg, sr)
        mud_pres_db = compute_mud_to_presence_db(freqs, psd)
        lm_dec = compute_lowmid_decay_cleanliness(seg, sr)
        _, trans_d = compute_translation_pillar(seg, sr=sr, genre=genre, stems=None)

        is_quiet = (lufs < -19.5) or (dur_s < 95.0 and lufs < -17.5)
        track_ids.append(rid)
        per_track_stats[rid] = {
            "dur_s": round(dur_s, 1),
            "lufs": round(lufs, 3),
            "true_peak_dbtp": round(tp, 3),
            "plr_db": round(plr, 3),
            "sharpness_acum": mq["sharpness_acum"],
            "roughness_ecma_asper": mq["roughness_ecma_asper"],
            "side_to_mid_db": st["side_to_mid_db"],
            "sub_corr_120hz": st["sub_corr_120hz"],
            "pumping_2hz_db": mdyn["pumping_2hz_db"],
            "car_boom_db": trans_d["car_boom_db"],
            "earbuds_sharp_acum": trans_d["earbuds_sharp_acum"],
            "earbuds_3k6k_db": trans_d["earbuds_3k6k_db"],
            "erb_slope_db_per_oct": round(slope, 3),
            "mud_to_presence_db": round(mud_pres_db, 3),
            "lowmid_decay_mtf_db": lm_dec["lowmid_decay_mtf_db"],
            "lowmid_mod_depth_db": lm_dec["lowmid_mod_depth_db"],
            "is_quiet_interlude": 1.0 if is_quiet else 0.0,
        }

        if is_quiet:
            quiet_ids.append(rid)
            continue

        active_ids.append(rid)
        active_lufs.append(lufs)
        active_plr.append(plr)
        active_sharp.append(mq["sharpness_acum"])
        active_rough.append(mq["roughness_ecma_asper"])
        active_sm.append(st["side_to_mid_db"])
        active_sub_c.append(st["sub_corr_120hz"])
        active_car_boom.append(trans_d["car_boom_db"])
        active_ear_sharp.append(trans_d["earbuds_sharp_acum"])
        active_ear_3k6k.append(trans_d["earbuds_3k6k_db"])
        active_pump.append(mdyn["pumping_2hz_db"])
        active_slopes.append(slope)
        active_harsh.append(harsh_prom_db)
        active_spike.append(spike_w_db)
        active_mc.append(mdyn["micro_crest_db"])
        active_mud_pres.append(mud_pres_db)
        active_lm_mtf.append(lm_dec["lowmid_decay_mtf_db"])
        active_lm_mod.append(lm_dec["lowmid_mod_depth_db"])
        active_erbs.append(erb_db)

        if use_neural:
            if hub.mert is not None:
                neural_banks_raw["mert_v1_95m"].append(hub.mert.extract_embedding(seg, sr=sr))
            if hub.clap is not None:
                neural_banks_raw["clap_48k_pam"].append(hub.clap.extract_embedding(seg, sr=sr))
            if hub.encodec is not None:
                neural_banks_raw["encodec_48k_stereo"].append(
                    hub.encodec.extract_embedding(seg, sr=sr)
                )

        if demucs_ready and separate_stems_htdemucs6s is not None:
            stems_d = separate_stems_htdemucs6s(seg, sr=sr, max_duration_s=min(win_s, 6.0))
            sb_d = compute_active_stem_balance_db(stems_d, sr=sr)
            if sb_d["guitar_active"] and sb_d["drums_minus_guitars_db"] is not None:
                dg_v = float(sb_d["drums_minus_guitars_db"])
                per_track_stats[rid]["drums_minus_guitars_db"] = round(dg_v, 3)
                active_dg_db.append(dg_v)
            if sb_d["guitar_active"] and sb_d["bass_minus_guitars_db"] is not None:
                bg_v = float(sb_d["bass_minus_guitars_db"])
                per_track_stats[rid]["bass_minus_guitars_db"] = round(bg_v, 3)
                active_bg_db.append(bg_v)

    if not active_ids:
        raise ValueError("Catalog scan yielded 0 active non-interlude tracks")

    # Compute robust commercial corridor widened safely around active catalog distribution
    # Keep lufs_lo & plr_hi anchored to commercial active mastering range so unmastered -18..-26 LUFS mixes never pass!
    lu_lo_p15 = float(np.percentile(active_lufs, 15))
    _, lu_hi = _tukey_bounds(active_lufs, pad_lo=0.4, pad_hi=0.6)
    plr_lo, _ = _tukey_bounds(active_plr, pad_lo=0.4, pad_hi=0.5)
    sm_lo, sm_hi = _tukey_bounds(active_sm, pad_lo=1.0, pad_hi=0.5)
    sl_lo, sl_hi = _tukey_bounds(active_slopes, pad_lo=0.4, pad_hi=0.4)

    corridor_overrides: dict[str, float] = {
        "lufs_lo": round(min(base_corr.lufs_lo, max(-14.2, lu_lo_p15 - 0.8)), 3),
        "lufs_hi": round(max(base_corr.lufs_hi, min(-5.2, lu_hi)), 3),
        "plr_lo_db": round(min(base_corr.plr_lo_db, max(5.6, plr_lo)), 3),
        "plr_hi_db": round(
            min(base_corr.plr_hi_db, max(12.8, float(np.percentile(active_plr, 90)) + 0.6)), 3
        ),
        "sharpness_max_acum": round(
            max(base_corr.sharpness_max_acum, float(np.percentile(active_sharp, 98)) + 0.08), 3
        ),
        "roughness_max_asper": round(
            max(base_corr.roughness_max_asper, float(np.percentile(active_rough, 98)) + 0.08), 3
        ),
        "side_to_mid_lo_db": round(min(base_corr.side_to_mid_lo_db, max(-17.5, sm_lo)), 3),
        "side_to_mid_hi_db": round(max(base_corr.side_to_mid_hi_db, min(-1.5, sm_hi)), 3),
        "car_boom_max_db": round(
            max(base_corr.car_boom_max_db, float(np.percentile(active_car_boom, 98)) + 0.8), 3
        ),
        "earbuds_sharp_max_acum": round(
            max(
                base_corr.earbuds_sharp_max_acum, float(np.percentile(active_ear_sharp, 98)) + 0.12
            ),
            3,
        ),
        "earbuds_3k6k_max_db": round(
            max(base_corr.earbuds_3k6k_max_db, float(np.percentile(active_ear_3k6k, 98)) + 0.5), 3
        ),
        "pumping_max_db": round(
            max(base_corr.pumping_max_db, min(5.0, float(np.percentile(active_pump, 95)) + 0.3)), 3
        ),
        "sub_mono_min_corr": round(
            min(base_corr.sub_mono_min_corr, max(0.76, float(np.percentile(active_sub_c, 15)))), 3
        ),
        "erb_slope_lo_db_per_oct": round(min(base_corr.erb_slope_lo_db_per_oct, sl_lo), 3),
        "erb_slope_hi_db_per_oct": round(max(base_corr.erb_slope_hi_db_per_oct, sl_hi), 3),
        "harsh_prom_max_db": round(
            max(
                base_corr.harsh_prom_max_db, min(7.2, float(np.percentile(active_harsh, 95)) + 0.4)
            ),
            3,
        ),
        "spike_max_db": round(
            max(base_corr.spike_max_db, min(9.2, float(np.percentile(active_spike, 95)) + 0.5)), 3
        ),
        "micro_crest_min_db": round(
            min(base_corr.micro_crest_min_db, max(1.25, float(np.percentile(active_mc, 5)) - 0.05)),
            3,
        ),
        "sharpness_core_hi_acum": round(float(np.percentile(active_sharp, 75)) + 0.05, 3),
        "roughness_core_hi_asper": round(float(np.percentile(active_rough, 75)) + 0.06, 3),
        "side_to_mid_core_lo_db": round(float(np.percentile(active_sm, 25)) - 0.6, 3),
        "side_to_mid_core_hi_db": round(float(np.percentile(active_sm, 75)) + 0.6, 3),
        "mud_to_pres_lo_db": round(float(np.percentile(active_mud_pres, 5)) - 0.8, 3),
        "mud_to_pres_hi_db": round(min(18.2, float(np.percentile(active_mud_pres, 95)) + 1.8), 3),
        "mud_to_pres_core_lo_db": round(float(np.percentile(active_mud_pres, 25)), 3),
        "mud_to_pres_core_hi_db": round(float(np.percentile(active_mud_pres, 75)), 3),
        "lm_decay_mtf_lo_db": round(float(np.percentile(active_lm_mtf, 5)) - 1.2, 3),
        "lm_decay_mtf_hi_db": round(float(np.percentile(active_lm_mtf, 95)) + 1.0, 3),
        "lm_decay_mtf_core_lo_db": round(float(np.percentile(active_lm_mtf, 25)), 3),
        "lm_decay_mtf_core_hi_db": round(float(np.percentile(active_lm_mtf, 75)), 3),
        "lm_mod_depth_lo_db": round(max(2.2, float(np.percentile(active_lm_mod, 5)) - 0.6), 3),
        "lm_mod_depth_hi_db": round(float(np.percentile(active_lm_mod, 95)) + 1.2, 3),
    }
    if len(active_dg_db) >= 3:
        dg_lo, dg_hi = _tukey_bounds(active_dg_db, pad_lo=0.6, pad_hi=0.6)
        corridor_overrides["drums_minus_guitars_lo_db"] = round(dg_lo, 3)
        corridor_overrides["drums_minus_guitars_hi_db"] = round(dg_hi, 3)
        corridor_overrides["drums_minus_guitars_core_hi_db"] = round(
            float(np.percentile(active_dg_db, 75)) + 0.35, 3
        )
    if len(active_bg_db) >= 3:
        bg_lo, bg_hi = _tukey_bounds(active_bg_db, pad_lo=0.6, pad_hi=0.6)
        corridor_overrides["bass_minus_guitars_lo_db"] = round(bg_lo, 3)
        corridor_overrides["bass_minus_guitars_hi_db"] = round(bg_hi, 3)

    erb_mat = np.stack(active_erbs, axis=0)
    erb_med = np.median(erb_mat, axis=0)
    erb_q25 = np.percentile(erb_mat, 25, axis=0)
    erb_q75 = np.percentile(erb_mat, 75, axis=0)
    erb_p05 = np.percentile(erb_mat, 5, axis=0)
    erb_p95 = np.percentile(erb_mat, 95, axis=0)
    erb_margin = np.maximum(3.5, 0.48 * (erb_p95 - erb_p05))
    erb_lo = (erb_p05 - erb_margin).tolist()
    erb_hi = (erb_p95 + erb_margin).tolist()

    neural_centroids: dict[str, list[float]] = {}
    neural_banks: dict[str, list[list[float]]] = {}
    encodec_std_list: list[float] = []

    for key, vecs in neural_banks_raw.items():
        if not vecs:
            continue
        mat = np.stack(vecs, axis=0).astype(np.float64)
        mu = np.mean(mat, axis=0)
        if key in ("mert_v1_95m", "clap_48k_pam"):
            mu = mu / max(float(np.linalg.norm(mu)), 1e-12)
        else:
            encodec_std_list = [round(float(v), 5) for v in np.maximum(np.std(mat, axis=0), 0.15)]
        neural_centroids[key] = [round(float(v), 6) for v in mu]
        neural_banks[key] = [[round(float(v), 5) for v in row] for row in mat]

    manifold = CommercialManifold(
        schema_version="msv31_manifold_v1",
        genre=genre,
        generated_at_utc=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        n_tracks=len(track_ids),
        n_active_tracks=len(active_ids),
        n_quiet_tracks=len(quiet_ids),
        track_ids=track_ids,
        active_track_ids=active_ids,
        corridor_overrides=corridor_overrides,
        erb32_lo_db=[round(float(v), 3) for v in erb_lo],
        erb32_hi_db=[round(float(v), 3) for v in erb_hi],
        erb32_median_db=[round(float(v), 3) for v in erb_med.tolist()],
        erb32_q25_db=[round(float(v), 3) for v in erb_q25.tolist()],
        erb32_q75_db=[round(float(v), 3) for v in erb_q75.tolist()],
        neural_centroids=neural_centroids,
        neural_banks=neural_banks,
        encodec_std=encodec_std_list,
        per_track_stats=per_track_stats,
    )

    out_path = (
        Path(cache_path)
        if cache_path is not None
        else (DEFAULT_MANIFOLD_CACHE_DIR / f"{genre}_manifold_v31.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifold.to_dict(), indent=2), encoding="utf-8")
    _MANIFOLD_MEM_CACHE[str(out_path)] = (out_path.stat().st_mtime, manifold)
    return manifold


def load_commercial_manifold(
    genre: str = "rock_metal",
    cache_path: Path | str | None = None,
) -> CommercialManifold | None:
    """Load cached anonymized commercial manifold from disk if available (mtime-cached in RAM)."""
    if cache_path is not None:
        p = Path(cache_path)
    else:
        p_v31 = DEFAULT_MANIFOLD_CACHE_DIR / f"{genre}_manifold_v31.json"
        p = p_v31 if p_v31.is_file() else (DEFAULT_MANIFOLD_CACHE_DIR / f"{genre}_manifold.json")
    if not p.is_file():
        return None
    mtime = p.stat().st_mtime
    key = str(p)
    cached = _MANIFOLD_MEM_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    raw = json.loads(p.read_text(encoding="utf-8"))
    manifold = CommercialManifold(
        schema_version=str(raw.get("schema_version", "msv3_manifold_v1")),
        genre=str(raw.get("genre", genre)),
        generated_at_utc=str(raw.get("generated_at_utc", "")),
        n_tracks=int(raw.get("n_tracks", 0)),
        n_active_tracks=int(raw.get("n_active_tracks", 0)),
        n_quiet_tracks=int(raw.get("n_quiet_tracks", 0)),
        track_ids=list(raw.get("track_ids", [])),
        active_track_ids=list(raw.get("active_track_ids", [])),
        corridor_overrides={
            str(k): float(v) for k, v in (raw.get("corridor_overrides") or {}).items()
        },
        erb32_lo_db=[float(v) for v in (raw.get("erb32_lo_db") or [])],
        erb32_hi_db=[float(v) for v in (raw.get("erb32_hi_db") or [])],
        erb32_median_db=[float(v) for v in (raw.get("erb32_median_db") or [])],
        erb32_q25_db=[float(v) for v in (raw.get("erb32_q25_db") or [])],
        erb32_q75_db=[float(v) for v in (raw.get("erb32_q75_db") or [])],
        neural_centroids={
            str(k): [float(x) for x in v] for k, v in (raw.get("neural_centroids") or {}).items()
        },
        neural_banks={
            str(k): [[float(x) for x in row] for row in rows]
            for k, rows in (raw.get("neural_banks") or {}).items()
        },
        encodec_std=[float(v) for v in (raw.get("encodec_std") or [])],
        per_track_stats={
            str(k): {str(sk): float(sv) for sk, sv in v.items()}
            for k, v in (raw.get("per_track_stats") or {}).items()
        },
    )
    _MANIFOLD_MEM_CACHE[key] = (mtime, manifold)
    return manifold
