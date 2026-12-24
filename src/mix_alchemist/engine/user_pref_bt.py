"""Bayesian Active Bradley-Terry User Preference (`DiffUserPref`) & Universal `MixScore_v2`.

Pure CPU (`numpy` only at import time). Provides song-agnostic Universal `MixScore_v2`,
unit-whitened low-rank PCA + Expected Volume Removal active Bradley-Terry, and 21-d
Stem-Aware RLHF (13-d global + 8-d stem via `stem_pref_features`, 13-d backwards-compatible).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from mix_alchemist.engine.stem_pref_features import (
    COMBINED_FEATURE_NAMES,
    PERCEPTUAL_FEATURE_NAMES,
    STEM_FEATURE_NAMES,
    maybe_append_stem_features,
    resolve_feature_names,
)

DEFAULT_INT6_WEIGHT = 0.55

DEFAULT_MIXSCORE_V2_PRIOR_PHYS = np.array(
    [0.30, 0.15, 0.15, 0.05, 0.07, 0.05, 0.04, 0.03, 0.02, 0.02, 0.01, 0.06, 0.15],
    dtype=np.float64,
)
DEFAULT_STEM_PRIOR_PHYS = np.zeros(len(STEM_FEATURE_NAMES), dtype=np.float64)
DEFAULT_COMBINED_PRIOR_PHYS = np.concatenate(
    [DEFAULT_MIXSCORE_V2_PRIOR_PHYS, DEFAULT_STEM_PRIOR_PHYS]
)


def _clip(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return float(max(lo, min(hi, float(x))))


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))


def score_lufs(lufs: float, target_lufs: float = -11.5) -> float:
    """Universal loudness-target proximity score in [0, 100]."""
    err = max(0.0, abs(float(lufs) - float(target_lufs)) - 0.8)
    val = (100.0 - 16.0 * err) if err <= 2.5 else (60.0 / (1.0 + ((err - 2.5) / 3.0) ** 1.6))
    return _clip(val, 0.0, 100.0)


def score_plr(plr_db: float, *, plr_lo: float = 9.5, plr_hi: float = 14.0) -> float:
    """Universal peak-to-loudness ratio health score in [0, 100] (adaptive sweet spot `[plr_lo, plr_hi]` dB)."""
    plr, lo, hi = float(plr_db), float(plr_lo), max(float(plr_lo) + 1.5, float(plr_hi))
    if lo <= plr <= hi:
        return 100.0
    return _clip(100.0 - 25.0 * (lo - plr)) if plr < lo else _clip(100.0 - 14.0 * (plr - hi))


def compute_mix_score_v2(
    *,
    pq_mean: float,
    ref_spec_score: float,
    neural_ref_score: float,
    trans4_score: float,
    lufs: float,
    plr_db: float,
    punch_db: float,
    tp_dbtp: float,
    clips: int,
    sub_mono: float,
    ms_ratio_db: float,
    kp3_db: float,
    dgtr_db: float | None = None,
    int6_total: float = 0.0,
    int6_crit: float = 0.0,
    dur_min: float = 4.0,
    ref_lufs: float = -11.5,
    ref_ms_floor_db: float = -5.5,
    ref_plr_min_db: float = 9.5,
    ref_plr_max_db: float = 14.0,
    int6_weight: float = DEFAULT_INT6_WEIGHT,
) -> dict[str, float]:
    """Song-agnostic Universal `MixScore_v2` (0-100) with zero hardcoded reference profiles."""
    s_pq_raw = _clip(100.0 * (float(pq_mean) - 6.0) / 1.5)
    dl_under = max(0.0, (float(ref_lufs) - 2.5) - float(lufs))
    g_loud = 0.20 + 0.80 * math.exp(-((dl_under / 5.0) ** 2))
    clip_excess_tp = max(0.0, float(tp_dbtp) - (-0.5))
    g_clip = 1.0 / (1.0 + (max(0, int(clips)) / 15.0) + 1.5 * (clip_excess_tp**2))
    s_pq_cond = s_pq_raw * g_loud * g_clip

    s_ref = 0.50 * _clip(ref_spec_score) + 0.50 * _clip(neural_ref_score)
    s_trans = _clip(trans4_score) * g_clip
    s_dyn = (
        0.45 * score_lufs(lufs, ref_lufs)
        + 0.30 * score_plr(plr_db, plr_lo=ref_plr_min_db, plr_hi=ref_plr_max_db)
        + 0.25 * _clip(100.0 * (float(punch_db) / 2.4))
    )

    tp_pen = 1.0 if tp_dbtp <= -0.8 else _clip(1.0 - (float(tp_dbtp) + 0.8) / 1.5, 0.0, 1.0)
    f_clip = 100.0 * g_clip * tp_pen
    f_sub = _clip(100.0 * (float(sub_mono) - 0.60) / 0.25)
    f_ms = _clip(100.0 * (1.0 - max(0.0, float(ref_ms_floor_db) - float(ms_ratio_db)) / 3.0))
    f_kp3 = _clip(100.0 * (1.0 - max(0.0, float(kp3_db) - 2.5) / 1.5))
    f_dgtr = (
        _clip(100.0 * (1.0 - max(0.0, float(dgtr_db) - 1.5) / 1.5))
        if dgtr_db is not None
        else 100.0
    )
    s_floor = 0.25 * f_clip + 0.25 * f_sub + 0.20 * f_ms + 0.20 * f_kp3 + 0.10 * f_dgtr

    base_score = 0.30 * s_pq_cond + 0.30 * s_ref + 0.15 * s_trans + 0.15 * s_dyn + 0.10 * s_floor
    sev = (max(0.0, float(int6_total)) + 3.0 * max(0.0, float(int6_crit))) / math.sqrt(
        max(1.0, float(dur_min))
    )
    p_int6 = float(int6_weight) * (0.20 * sev + 0.50 * max(0.0, sev - 8.0))
    p_clip_hard = 15.0 * (1.0 - g_clip)
    final_score = _clip(base_score - p_int6 - p_clip_hard, 0.0, 100.0)
    return {
        "mix_score_v2": round(final_score, 2),
        "base_score": round(base_score, 2),
        "s_pq_raw": round(s_pq_raw, 2),
        "g_loud": round(g_loud, 3),
        "g_clip": round(g_clip, 3),
        "s_pq_cond": round(s_pq_cond, 2),
        "s_ref": round(s_ref, 2),
        "s_trans": round(s_trans, 2),
        "s_dyn": round(s_dyn, 2),
        "s_floor": round(s_floor, 2),
        "sev": round(sev, 2),
        "p_int6": round(p_int6, 2),
        "p_clip_hard": round(p_clip_hard, 2),
    }


def extract_perceptual_features(
    rec: Mapping[str, Any],
    *,
    ref_lufs: float = -11.5,
    ref_ms_floor_db: float = -5.5,
    dur_min: float = 24.5,
    stem_audio: Mapping[str, np.ndarray] | None = None,
    stem_metrics: Mapping[str, float] | None = None,
    sr: int = 44100,
    include_stems: bool | None = None,
) -> np.ndarray:
    """Extract 13-d global or 21-d stem-aware bounded `[0, 1]` perceptual features."""
    lufs = float(rec.get("lufs", ref_lufs))
    ref_spec = float(rec.get("ref_spec_score", rec.get("era_mean", 50.0)))
    v2_raw = float(rec.get("v2_13", rec.get("neural_ref_raw", 30.0)))
    neural_ref = float(rec.get("neural_ref_score", _clip(100.0 * v2_raw / 60.0)))
    plr = float(rec.get("plr_db", 11.0))
    punch = float(rec.get("punch_db", 2.4))
    sub = float(rec.get("sub_mono", 0.90))
    ms_r = float(rec.get("ms_ratio_db", rec.get("ms_ratio", -5.0)))
    kp3 = float(rec.get("kp3_db", rec.get("kp3", 2.0)))
    dgtr = rec.get("dgtr_db", rec.get("max_abs_dgtr", None))
    bt6 = rec.get("bt_v6")
    if bt6 is None:
        b1, b2 = rec.get("bt_v6_1850"), rec.get("bt_v6_2345")
        bt6 = 0.5 * (float(b1 if b1 is not None else -8.5) + float(b2 if b2 is not None else -8.5))

    ms2 = compute_mix_score_v2(
        pq_mean=float(rec.get("pq_mean", 6.8)),
        ref_spec_score=ref_spec,
        neural_ref_score=neural_ref,
        trans4_score=float(rec.get("trans4_score", rec.get("s_trans", 55.0))),
        lufs=lufs,
        plr_db=plr,
        punch_db=punch,
        tp_dbtp=float(rec.get("tp_dbtp", -1.0)),
        clips=int(rec.get("clips", 0)),
        sub_mono=sub,
        ms_ratio_db=ms_r,
        kp3_db=kp3,
        dgtr_db=float(dgtr) if dgtr is not None else None,
        int6_total=float(rec.get("int6_total", 0.0) or 0.0),
        int6_crit=float(rec.get("int6_crit", 0.0) or 0.0),
        dur_min=dur_min,
        ref_lufs=ref_lufs,
        ref_ms_floor_db=ref_ms_floor_db,
    )
    feat_13 = np.array(
        [
            ms2["s_pq_cond"] / 100.0,
            _clip(ref_spec) / 100.0,
            _clip(neural_ref) / 100.0,
            _clip(100.0 * (float(bt6) - (-9.0)) / 3.0) / 100.0,
            score_lufs(lufs, ref_lufs) / 100.0,
            score_plr(plr) / 100.0,
            _clip(100.0 * (punch - 1.5) / 1.5) / 100.0,
            _clip(100.0 * (sub - 0.60) / 0.35) / 100.0,
            _clip(100.0 * (ms_r - (ref_ms_floor_db - 2.0)) / 3.5) / 100.0,
            _clip(100.0 * (3.5 - kp3) / 1.8) / 100.0,
            _clip(100.0 * (2.5 - float(dgtr)) / 2.5) / 100.0 if dgtr is not None else 1.0,
            _clip(100.0 * (1.0 - ms2["sev"] / 16.0)) / 100.0,
            ms2["s_trans"] / 100.0,
        ],
        dtype=np.float64,
    )

    return maybe_append_stem_features(
        feat_13,
        rec,
        stem_audio=stem_audio,
        stem_metrics=stem_metrics,
        sr=sr,
        include_stems=include_stems,
    )


@dataclass
class WhitenedPCABasis:
    """Unit-whitened low-rank PCA basis fitted on bounded perceptual features (13-d or 21-d)."""

    mu: np.ndarray
    sd: np.ndarray
    Vt_k: np.ndarray
    pc_sd_k: np.ndarray
    explained_var_ratio: np.ndarray
    feature_names: tuple[str, ...] = PERCEPTUAL_FEATURE_NAMES
    z_clip: float = 4.0

    @classmethod
    def fit(
        cls,
        X_phys: np.ndarray,
        *,
        n_components: int = 4,
        fit_mask: np.ndarray | None = None,
        feature_names: Sequence[str] | None = None,
        z_clip: float = 4.0,
    ) -> WhitenedPCABasis:
        X = np.asarray(X_phys, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] < 2:
            raise ValueError(f"X_phys must be 2D with >=2 rows, got {X.shape}")
        f_names = resolve_feature_names(X.shape[1], feature_names)
        mask = (
            np.ones(X.shape[0], dtype=bool)
            if fit_mask is None
            else np.asarray(fit_mask, dtype=bool)
        )
        X_fit = X[mask] if int(mask.sum()) >= 2 else X
        mu, sd = X_fit.mean(axis=0), X_fit.std(axis=0) + 1e-8
        Z_fit = np.clip((X_fit - mu) / sd, -z_clip, z_clip)
        _, S, Vt = np.linalg.svd(Z_fit, full_matrices=False)
        k = max(1, min(int(n_components), Vt.shape[0], X.shape[1]))
        var = (S**2) / max(float(np.sum(S**2)), 1e-12)
        Vt_k = Vt[:k]
        pc_sd_k = (Z_fit @ Vt_k.T).std(axis=0) + 1e-8
        return cls(
            mu=mu,
            sd=sd,
            Vt_k=Vt_k,
            pc_sd_k=pc_sd_k,
            explained_var_ratio=var[:k],
            feature_names=f_names,
            z_clip=float(z_clip),
        )

    @property
    def n_components(self) -> int:
        return int(self.Vt_k.shape[0])

    def transform(self, X_phys: np.ndarray) -> np.ndarray:
        Z = np.clip(
            (np.asarray(X_phys, dtype=np.float64) - self.mu) / self.sd, -self.z_clip, self.z_clip
        )
        return (Z @ self.Vt_k.T) / self.pc_sd_k

    def project_phys_weights(self, w_phys: np.ndarray, *, target_norm: float = 1.0) -> np.ndarray:
        """Project linear physical-space weights into unit-whitened PC space."""
        w_pc = self.pc_sd_k * (self.Vt_k @ (np.asarray(w_phys, dtype=np.float64) * self.sd))
        nrm = float(np.linalg.norm(w_pc))
        return (w_pc / nrm) * float(target_norm) if (target_norm > 0.0 and nrm > 1e-12) else w_pc

    def backproject_pc_weights(self, w_pc: np.ndarray) -> np.ndarray:
        """Exact chain-rule map of whitened PC weights back into physical feature weights."""
        return (self.Vt_k.T @ (np.asarray(w_pc, dtype=np.float64) / self.pc_sd_k)) / self.sd

    def to_dict(self) -> dict[str, Any]:
        return {
            "mu": self.mu.tolist(),
            "sd": self.sd.tolist(),
            "Vt_k": self.Vt_k.tolist(),
            "pc_sd_k": self.pc_sd_k.tolist(),
            "explained_var_ratio": self.explained_var_ratio.tolist(),
            "feature_names": list(self.feature_names),
            "z_clip": self.z_clip,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> WhitenedPCABasis:
        return cls(
            mu=np.asarray(d["mu"], dtype=np.float64),
            sd=np.asarray(d["sd"], dtype=np.float64),
            Vt_k=np.asarray(d["Vt_k"], dtype=np.float64),
            pc_sd_k=np.asarray(d["pc_sd_k"], dtype=np.float64),
            explained_var_ratio=np.asarray(d["explained_var_ratio"], dtype=np.float64),
            feature_names=tuple(d.get("feature_names", PERCEPTUAL_FEATURE_NAMES)),
            z_clip=float(d.get("z_clip", 4.0)),
        )


def fit_bt_preference(
    deltas: Sequence[np.ndarray] | np.ndarray,
    ys: Sequence[float] | np.ndarray,
    *,
    lam: float = 0.10,
    w_prior: np.ndarray | None = None,
    beta: float = 1.0,
    max_iter: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Bayesian Ridge Bradley-Terry MAP `(w_map, Sigma)` via Newton-Raphson Laplace."""
    if len(deltas) == 0:
        if w_prior is None:
            raise ValueError("Either non-empty deltas or w_prior must be provided.")
        w0 = np.asarray(w_prior, dtype=np.float64)
        return w0.copy(), np.eye(len(w0), dtype=np.float64) / max(float(lam), 1e-8)

    D_mat = np.asarray(deltas, dtype=np.float64) * float(beta)
    if D_mat.ndim == 1:
        D_mat = D_mat[None, :]
    d = D_mat.shape[1]
    w0 = np.zeros(d, dtype=np.float64) if w_prior is None else np.asarray(w_prior, dtype=np.float64)
    y_vec = np.asarray(ys, dtype=np.float64)
    P0 = np.eye(d, dtype=np.float64) * float(lam)

    w = w0.copy()
    for _ in range(int(max_iter)):
        p = _sigmoid(D_mat @ w)
        g = D_mat.T @ (p - y_vec) + float(lam) * (w - w0)
        W = np.maximum(p * (1.0 - p), 1e-5)
        step = np.linalg.solve((D_mat.T * W) @ D_mat + P0, g)
        w = w - step
        if float(np.linalg.norm(step)) < 1e-8:
            break
    p = _sigmoid(D_mat @ w)
    H = (D_mat.T * np.maximum(p * (1.0 - p), 1e-5)) @ D_mat + P0
    return w, np.linalg.inv(H)


def select_next_pair(
    Z_pool: np.ndarray,
    w: np.ndarray,
    Sigma: np.ndarray,
    asked_pairs: Iterable[tuple[int, int]] = (),
    *,
    method: str = "vol_rem",
    beta: float = 1.0,
    rng: np.random.Generator | None = None,
) -> tuple[int, int]:
    """Select the next maximally informative A/B pair `(idx_a, idx_b)` from `Z_pool`."""
    Z = np.asarray(Z_pool, dtype=np.float64)
    n = Z.shape[0]
    if n < 2:
        raise ValueError(f"Need at least 2 candidates to select a pair, got {n}")
    asked = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in asked_pairs}
    ii, jj = np.triu_indices(n, k=1)
    valid = np.array(
        [k for k in range(len(ii)) if (int(ii[k]), int(jj[k])) not in asked], dtype=int
    )
    if len(valid) == 0:
        raise ValueError("All candidate pairs have already been queried.")

    if method == "random":
        k = int((rng if rng is not None else np.random.default_rng(0)).choice(valid))
        return int(ii[k]), int(jj[k])

    Dv = (Z[ii[valid]] - Z[jj[valid]]) * float(beta)
    mu_z = Dv @ np.asarray(w, dtype=np.float64)
    var_z = np.maximum(np.einsum("ij,jk,ik->i", Dv, np.asarray(Sigma, dtype=np.float64), Dv), 1e-10)
    p_bar = _sigmoid(mu_z / np.sqrt(1.0 + (math.pi / 8.0) * var_z))

    if method == "vol_rem":
        scores = np.minimum(p_bar, 1.0 - p_bar) * np.sqrt(var_z)
    elif method == "d_opt":
        scores = np.log1p(p_bar * (1.0 - p_bar) * var_z)
    elif method == "d_opt_top":
        scores = np.log1p(p_bar * (1.0 - p_bar) * var_z)
        if len(asked) >= 4:
            u_hat = Z @ np.asarray(w, dtype=np.float64)
            u_norm = (u_hat - float(u_hat.min())) / (float(np.ptp(u_hat)) + 1e-8)
            scores = scores * (0.35 + 0.65 * np.maximum(u_norm[ii[valid]], u_norm[jj[valid]]))
    else:
        raise ValueError(f"Unknown active pair selection method: {method!r}")

    best = int(valid[int(np.argmax(scores))])
    return int(ii[best]), int(jj[best])


def export_diff_judge_residual(
    w_pc: np.ndarray,
    basis: WhitenedPCABasis | None = None,
    *,
    w_prior_pc: np.ndarray | None = None,
    scale: float = 1.0,
) -> dict[str, Any]:
    """Export BT preference weights as a differentiable linear residual vector for `DiffJudge`."""
    w = np.asarray(w_pc, dtype=np.float64)
    w0 = np.zeros_like(w) if w_prior_pc is None else np.asarray(w_prior_pc, dtype=np.float64)
    delta_pc = float(scale) * (w - w0)
    out: dict[str, Any] = {
        "w_pc": [round(float(v), 6) for v in w],
        "w_prior_pc": [round(float(v), 6) for v in w0],
        "delta_w_pc": [round(float(v), 6) for v in delta_pc],
        "pc_l2_norm": round(float(np.linalg.norm(delta_pc)), 6),
        "scale": float(scale),
    }
    if basis is not None:
        w_phys = basis.backproject_pc_weights(delta_pc)
        by_name = {k: round(float(v), 6) for k, v in zip(basis.feature_names, w_phys, strict=False)}
        out.update(
            {
                "feature_names": list(basis.feature_names),
                "w_phys_resid": [round(float(v), 6) for v in w_phys],
                "w_phys_by_name": by_name,
                "intercept": round(float(-np.dot(basis.mu, w_phys)), 6),
                "phys_l2_norm": round(float(np.linalg.norm(w_phys)), 6),
            }
        )
        if all(nm in by_name for nm in STEM_FEATURE_NAMES):
            out["w_stem_8d"] = [by_name[nm] for nm in STEM_FEATURE_NAMES]
            out["w_stem_by_name"] = {nm: by_name[nm] for nm in STEM_FEATURE_NAMES}
            if len(w_phys) == len(COMBINED_FEATURE_NAMES):
                out["w_global_13d"] = [
                    round(float(v), 6) for v in w_phys[: len(PERCEPTUAL_FEATURE_NAMES)]
                ]
    return out


class ActiveBTPreferenceSession:
    """Stateful 5-8 click Bayesian Active Bradley-Terry preference session (13-d or 21-d)."""

    def __init__(
        self,
        basis: WhitenedPCABasis,
        *,
        lam: float = 0.10,
        beta: float = 1.0,
        use_v2_prior: bool = True,
        prior_norm: float = 1.0,
        method: str = "vol_rem",
        w_prior_phys: np.ndarray | None = None,
    ) -> None:
        self.basis, self.lam, self.beta, self.method = basis, float(lam), float(beta), str(method)
        n_dim = int(basis.mu.shape[0])
        if w_prior_phys is not None:
            wp = np.asarray(w_prior_phys, dtype=np.float64).reshape(-1)
            if wp.shape[0] != n_dim:
                raise ValueError(f"w_prior_phys length {wp.shape[0]} != basis dim {n_dim}")
            self.w_prior = basis.project_phys_weights(wp, target_norm=prior_norm)
        elif use_v2_prior and n_dim == len(DEFAULT_MIXSCORE_V2_PRIOR_PHYS):
            self.w_prior = basis.project_phys_weights(
                DEFAULT_MIXSCORE_V2_PRIOR_PHYS, target_norm=prior_norm
            )
        elif use_v2_prior and n_dim == len(DEFAULT_COMBINED_PRIOR_PHYS):
            self.w_prior = basis.project_phys_weights(
                DEFAULT_COMBINED_PRIOR_PHYS, target_norm=prior_norm
            )
        else:
            self.w_prior = np.zeros(basis.n_components, dtype=np.float64)
        self.deltas: list[np.ndarray] = []
        self.ys: list[float] = []
        self.asked_pairs: list[tuple[int, int]] = []
        self.w, self.Sigma = fit_bt_preference(
            [], [], lam=self.lam, w_prior=self.w_prior, beta=self.beta
        )

    def next_pair(
        self, Z_or_X: np.ndarray, *, is_pc: bool = True, rng: np.random.Generator | None = None
    ) -> tuple[int, int]:
        Z = np.asarray(Z_or_X, dtype=np.float64) if is_pc else self.basis.transform(Z_or_X)
        return select_next_pair(
            Z, self.w, self.Sigma, self.asked_pairs, method=self.method, beta=self.beta, rng=rng
        )

    def record_comparison(
        self, idx_a: int, idx_b: int, z_a: np.ndarray, z_b: np.ndarray, winner: str | float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Record one A/B judgment (`winner` in {'a', 'b', 'tie'} or float in [0, 1])."""
        if isinstance(winner, str):
            wl = winner.strip().lower()
            y = 1.0 if wl in ("a", "left", "1") else (0.0 if wl in ("b", "right", "0") else 0.5)
        else:
            y = float(winner)
        self.asked_pairs.append((min(int(idx_a), int(idx_b)), max(int(idx_a), int(idx_b))))
        self.deltas.append(np.asarray(z_a, dtype=np.float64) - np.asarray(z_b, dtype=np.float64))
        self.ys.append(y)
        self.w, self.Sigma = fit_bt_preference(
            self.deltas, self.ys, lam=self.lam, w_prior=self.w_prior, beta=self.beta
        )
        return self.w, self.Sigma

    def score_candidates(self, Z_or_X: np.ndarray, *, is_pc: bool = True) -> np.ndarray:
        Z = np.asarray(Z_or_X, dtype=np.float64) if is_pc else self.basis.transform(Z_or_X)
        return Z @ self.w

    def export_diff_judge_residual(self, *, scale: float = 1.0) -> dict[str, Any]:
        return export_diff_judge_residual(self.w, self.basis, w_prior_pc=self.w_prior, scale=scale)
