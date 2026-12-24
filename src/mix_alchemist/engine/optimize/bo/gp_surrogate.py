"""Matérn-5/2 ARD GP surrogate, multi-fidelity residual GP, SepCMA-ES, and SCBO batch proposal."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy import linalg, optimize
from scipy.stats import qmc

_LOG = logging.getLogger(__name__)


class Matern52ARDGP:
    """Fast pure-NumPy/SciPy Matérn-5/2 GP with LogNormal MAP hyperpriors (isotropic for small `n`, ARD once `n >= max(12, 2d+2)`)."""

    def __init__(self, jitter: float = 1e-6) -> None:
        self.jitter, self.X, self.y_mean, self.y_std = float(jitter), None, 0.0, 1.0
        self.ls, self.sf2, self.sn2, self.L, self.alpha, self.is_const, self.is_isotropic = (
            np.ones(1),
            1.0,
            1e-3,
            None,
            None,
            True,
            True,
        )

    @staticmethod
    def _kmat(
        X1: np.ndarray, X2: np.ndarray, ls: np.ndarray, sf2: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        diff = (X1[:, None, :] - X2[None, :, :]) / np.maximum(ls, 1e-4)[None, None, :]
        r2 = np.sum(diff * diff, axis=-1)
        s = math.sqrt(5.0) * np.sqrt(np.maximum(r2, 0.0) + 1e-18)
        es = np.exp(-s)
        return sf2 * (1.0 + s + (5.0 / 3.0) * r2) * es, (1.0 + s) * es, diff

    def _cholesky(self, K: np.ndarray) -> np.ndarray:
        n = K.shape[0]
        for j in (self.jitter, 1e-5, 1e-4, 1e-3, 1e-2):
            try:
                return linalg.cholesky(K + j * np.eye(n), lower=True, check_finite=False)
            except linalg.LinAlgError:  # noqa: PERF203
                continue
        return linalg.cholesky(K + 0.1 * np.eye(n), lower=True, check_finite=False)

    def fit(self, X: np.ndarray, y: np.ndarray, *, maxiter: int = 25) -> Matern52ARDGP:
        Xa, ya = (
            np.atleast_2d(np.asarray(X, dtype=np.float64)),
            np.asarray(y, dtype=np.float64).reshape(-1),
        )
        n, d = Xa.shape
        self.X = Xa.copy()
        self.y_mean = float(np.mean(ya)) if n else 0.0
        self.y_std = float(np.std(ya)) if n > 1 else 0.0
        if n < 2 or self.y_std < 1e-8:
            self.is_const, self.is_isotropic, self.ls, self.sf2, self.sn2, self.L, self.alpha = (
                True,
                True,
                np.ones(d),
                1.0,
                1e-2,
                None,
                None,
            )
            return self
        self.is_const, iso = False, bool(n < max(12, 2 * d + 2))
        self.is_isotropic = iso
        yn = (ya - self.y_mean) / self.y_std
        k_ls, ls_sig2, sn_mu, sn_sig2 = (1 if iso else d), 0.75**2, -3.5, 1.0**2
        x0 = np.concatenate([np.zeros(k_ls), [0.0, math.log(0.03)]])
        bnds = [(-2.2, 2.2)] * k_ls + [(-2.5, 2.5), (-7.0, -0.5)]

        def _nlml_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
            th_ls, th_sf, th_sn = th[:k_ls], float(th[k_ls]), float(th[k_ls + 1])
            ls, sf2, sn2 = (
                (np.full(d, math.exp(float(th_ls[0]))) if iso else np.exp(th_ls)),
                math.exp(th_sf),
                math.exp(th_sn),
            )
            Ks, e1, diff = self._kmat(Xa, Xa, ls, sf2)
            L = self._cholesky(Ks + (sn2 + self.jitter) * np.eye(n))
            alp = linalg.cho_solve((L, True), yn, check_finite=False)
            W = np.outer(alp, alp) - linalg.cho_solve((L, True), np.eye(n), check_finite=False)
            p_ls = 0.5 * float(np.sum((th_ls**2) / ls_sig2))
            p_sn = 0.5 * ((th_sn - sn_mu) ** 2) / sn_sig2
            nlml = (
                0.5 * float(np.dot(yn, alp))
                + float(np.sum(np.log(np.diag(L))))
                + 0.5 * n * math.log(2.0 * math.pi)
                + p_ls
                + p_sn
            )
            g = np.empty(k_ls + 2, dtype=np.float64)
            c = (5.0 / 3.0) * sf2 * e1 * W
            if iso:
                g[0] = (
                    -0.5 * float(np.sum(c * np.sum(diff * diff, axis=-1)))
                    + float(th_ls[0]) / ls_sig2
                )
            else:
                for j in range(d):
                    g[j] = (
                        -0.5 * float(np.sum(c * (diff[:, :, j] ** 2))) + float(th_ls[j]) / ls_sig2
                    )
            g[k_ls], g[k_ls + 1] = (
                -0.5 * float(np.sum(W * Ks)),
                -0.5 * sn2 * float(np.trace(W)) + (th_sn - sn_mu) / sn_sig2,
            )
            return nlml, g

        res = optimize.minimize(
            _nlml_grad,
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=bnds,
            options={"maxiter": int(maxiter)},
        )
        th = res.x if np.all(np.isfinite(res.x)) else x0
        self.ls = np.full(d, math.exp(float(th[0]))) if iso else np.exp(th[:d])
        self.sf2, self.sn2 = math.exp(float(th[k_ls])), math.exp(float(th[k_ls + 1]))
        Ks, _, _ = self._kmat(Xa, Xa, self.ls, self.sf2)
        self.L = self._cholesky(Ks + (self.sn2 + self.jitter) * np.eye(n))
        self.alpha = linalg.cho_solve((self.L, True), yn, check_finite=False)
        return self

    def predict(
        self, X_test: np.ndarray, *, return_cov: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        Xt = np.atleast_2d(np.asarray(X_test, dtype=np.float64))
        m = Xt.shape[0]
        if self.is_const or self.X is None or self.L is None or self.alpha is None:
            mu = np.full(m, self.y_mean, dtype=np.float64)
            return (
                (mu, np.eye(m) * 1e-4) if return_cov else (mu, np.full(m, 1e-2, dtype=np.float64))
            )
        Ks, _, _ = self._kmat(Xt, self.X, self.ls, self.sf2)
        mu = self.y_mean + self.y_std * (Ks @ self.alpha)
        V = linalg.solve_triangular(self.L, Ks.T, lower=True, check_finite=False)
        if not return_cov:
            return mu, self.y_std * np.sqrt(np.maximum(self.sf2 - np.sum(V * V, axis=0), 1e-10))
        Ktt, _, _ = self._kmat(Xt, Xt, self.ls, self.sf2)
        cov = (self.y_std**2) * (Ktt - V.T @ V)
        return mu, 0.5 * (cov + cov.T)

    def sample_posterior(
        self, X_cand: np.ndarray, n_samples: int, rng: np.random.Generator
    ) -> np.ndarray:
        mu, cov = self.predict(X_cand, return_cov=True)
        m = mu.shape[0]
        return mu[None, :] + (
            rng.standard_normal((int(n_samples), m)) @ self._cholesky(cov + 1e-6 * np.eye(m)).T
        )


class MultiFidelityResidualGP:
    """2-Fidelity residual GP: `f(z) = f_DSP(z) + GP(f_neural(z) - f_DSP(z))`."""

    def __init__(self) -> None:
        self.gp_dsp, self.gp_resid, self.resid_active = Matern52ARDGP(), Matern52ARDGP(), False

    def fit(
        self,
        Z_dsp: np.ndarray,
        y_dsp: np.ndarray,
        Z_neural: np.ndarray | None = None,
        y_neural: np.ndarray | None = None,
        y_dsp_at_neural: np.ndarray | None = None,
    ) -> MultiFidelityResidualGP:
        self.gp_dsp.fit(Z_dsp, y_dsp)
        self.resid_active = False
        if (
            Z_neural is not None
            and y_neural is not None
            and y_dsp_at_neural is not None
            and len(Z_neural) >= 3
        ):
            self.gp_resid.fit(
                Z_neural,
                np.asarray(y_neural, dtype=np.float64)
                - np.asarray(y_dsp_at_neural, dtype=np.float64),
            )
            self.resid_active = True
        return self

    def predict(self, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu, sd = self.gp_dsp.predict(Z)
        if not self.resid_active:
            return mu, sd
        mr, sr = self.gp_resid.predict(Z)
        return mu + mr, np.sqrt(sd * sd + sr * sr)

    def sample_posterior(
        self, Z: np.ndarray, n_samples: int, rng: np.random.Generator
    ) -> np.ndarray:
        s = self.gp_dsp.sample_posterior(Z, n_samples, rng)
        return s + self.gp_resid.sample_posterior(Z, n_samples, rng) if self.resid_active else s


def extract_constraint_margins(
    entry: Mapping[str, Any],
    *,
    target_lufs: float,
    ms_floor: float,
    ms_ceil: float,
    plr_min: float,
    sub_min: float,
    sub_808_heavy: bool = False,
    kp3_lim: float = 2.55,
    lufs_offset: float = 0.0,
) -> np.ndarray:
    """Return 6 smooth constraint margins `c <= 0` (strict `kp3 <= kp3_lim - 0.08`, LUFS target accuracy, pre-cliff + `Int6` hurdle)."""
    clips, tp, sub = (
        float(entry.get("clips", 0)),
        float(entry.get("tp", -1.5)),
        float(entry.get("sub", 0.95)),
    )
    ms, max_ms, lufs, max_lufs, plr = (
        float(entry.get("ms", -4.5)),
        float(entry.get("max_ms", -4.5)),
        float(entry.get("lufs", target_lufs)),
        float(entry.get("max_lufs", target_lufs)),
        float(entry.get("plr", 10.5)),
    )
    kp3, kp3_margin = float(entry.get("kp3", 1.5)), float(kp3_lim) - 0.08
    c_kp3 = max(
        kp3 - kp3_margin,
        float(entry.get("kp3_25ms_delta", 0.0)) - 0.25,
        float(entry.get("kp3_hp160_delta", 0.0)) - 0.55,
    )
    if entry.get("kp3_pass") is False and c_kp3 <= 0.0:
        c_kp3 = 0.05
    i6_tot, i6_crit = float(entry.get("int6_total", 0)), float(entry.get("int6_crit", 0))
    sc_v, bs, ap = (
        float(entry.get("sub_clip_flags", 0)) * (0.0 if sub_808_heavy else 1.0),
        float(entry.get("bass_sat_flags", 0)),
        float(entry.get("asym_pin_flags", 0)),
    )
    pre_cliff = 1.2 * max(0.0, tp - (-1.20)) + 0.35 * max(0.0, (plr_min + 0.3) - plr)
    c_hurdle = (
        math.log1p(max(0.0, i6_tot + 0.5 * ap + 0.5 * bs))
        + 2.0 * i6_crit
        + 1.5 * sc_v
        + 3.0 * (1.0 if clips > 0 else 0.0)
        + pre_cliff
        - 0.55
    )
    max_lu_cap = float(target_lufs) + 1.50 + max(0.0, float(lufs_offset))
    c_lufs_plr = max(
        lufs - (target_lufs + 0.35),
        (target_lufs - 0.45) - lufs,
        max_lufs - max_lu_cap,
        plr_min - plr,
    )
    return np.asarray(
        [
            (tp + 1.02) + 3.0 * (clips > 0),
            (sub_min + 0.01) - sub,
            max(ms_floor - ms, ms - ms_ceil, max_ms - 1.5),
            c_lufs_plr,
            c_kp3,
            c_hurdle,
        ],
        dtype=np.float64,
    )


class SepCMAES:
    """Lightweight Constrained Separable CMA-ES (Ros & Hansen 2008) with Deb's feasibility-first ranking."""

    def __init__(
        self,
        d: int,
        *,
        x0: np.ndarray | None = None,
        sigma0: float = 0.55,
        lam: int = 8,
        mu: int = 4,
        z_bound: float = 2.2,
        seed: int = 42,
    ) -> None:
        self.d, self.lam, self.mu, self.z_bound = (
            int(d),
            max(4, int(lam)),
            max(2, min(int(mu), max(4, int(lam)) - 1)),
            float(z_bound),
        )
        self.mean = (
            np.zeros(self.d, dtype=np.float64)
            if x0 is None
            else np.clip(
                np.asarray(x0, dtype=np.float64).reshape(self.d), -self.z_bound, self.z_bound
            )
        )
        self.sigma, self.C, self.p_s, self.p_c = (
            float(sigma0),
            np.ones(self.d, dtype=np.float64),
            np.zeros(self.d, dtype=np.float64),
            np.zeros(self.d, dtype=np.float64),
        )
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=np.float64))
        self.w = w / float(np.sum(w))
        self.mu_eff = 1.0 / float(np.sum(self.w**2))
        self.chi_d = math.sqrt(self.d) * (
            1.0 - 1.0 / (4.0 * self.d) + 1.0 / (21.0 * self.d * self.d)
        )
        self.c_s = (self.mu_eff + 2.0) / (self.d + self.mu_eff + 3.0)
        self.d_s = (
            1.0 + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (self.d + 1.0)) - 1.0) + self.c_s
        )
        self.c_c = (4.0 + self.mu_eff / self.d) / (self.d + 4.0 + 2.0 * self.mu_eff / self.d)
        self.c_1 = 2.0 / ((self.d + 1.3) ** 2 + self.mu_eff)
        self.c_mu = min(
            1.0 - self.c_1,
            (self.d + 2.0)
            / 3.0
            * (2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff))
            / ((self.d + 2.0) ** 2 + self.mu_eff),
        )
        self.rng, self.gen = np.random.default_rng(int(seed)), 0
        self.best_z, self.best_f, self.best_viol, self.best_feas = (
            self.mean.copy(),
            -1e18,
            1e18,
            False,
        )

    def ask(self) -> np.ndarray:
        self._last_y = (
            self.rng.standard_normal((self.lam, self.d))
            * np.sqrt(np.maximum(self.C, 1e-8))[None, :]
        )
        return np.clip(self.mean[None, :] + self.sigma * self._last_y, -self.z_bound, self.z_bound)

    def tell(
        self, Z: np.ndarray, f: np.ndarray, C_marg: np.ndarray | None = None
    ) -> dict[str, Any]:
        Za, fa = (
            np.atleast_2d(np.asarray(Z, dtype=np.float64)),
            np.asarray(f, dtype=np.float64).reshape(-1),
        )
        if C_marg is not None and np.size(C_marg) > 0:
            Cm = np.atleast_2d(np.asarray(C_marg, dtype=np.float64))
            viols = np.sum(np.maximum(0.0, Cm), axis=1)
            feas = np.all(Cm <= 0.0, axis=1)
        else:
            viols, feas = np.zeros(len(fa), dtype=np.float64), np.ones(len(fa), dtype=bool)
        order = sorted(
            range(len(fa)),
            key=lambda i: (bool(feas[i]), -float(viols[i]), float(fa[i])),
            reverse=True,
        )
        old_m = self.mean.copy()
        sel = order[: self.mu]
        self.mean = np.clip(np.sum(self.w[:, None] * Za[sel], axis=0), -self.z_bound, self.z_bound)
        y_w = (self.mean - old_m) / max(self.sigma, 1e-8)
        inv_sq = 1.0 / np.sqrt(np.maximum(self.C, 1e-8))
        self.p_s = (1.0 - self.c_s) * self.p_s + math.sqrt(
            self.c_s * (2.0 - self.c_s) * self.mu_eff
        ) * (y_w * inv_sq)
        ps_n = float(np.linalg.norm(self.p_s))
        self.gen += 1
        h_s = float(
            ps_n / math.sqrt(1.0 - (1.0 - self.c_s) ** (2 * self.gen))
            < (1.4 + 2.0 / (self.d + 1.0)) * self.chi_d
        )
        self.p_c = (1.0 - self.c_c) * self.p_c + h_s * math.sqrt(
            self.c_c * (2.0 - self.c_c) * self.mu_eff
        ) * y_w
        y_sel = (Za[sel] - old_m[None, :]) / max(self.sigma, 1e-8)
        self.C = np.clip(
            (1.0 - self.c_1 - self.c_mu) * self.C
            + self.c_1 * (self.p_c**2)
            + self.c_mu * np.sum(self.w[:, None] * (y_sel**2), axis=0),
            1e-4,
            25.0,
        )
        self.sigma = float(
            np.clip(
                self.sigma * math.exp((self.c_s / self.d_s) * (ps_n / self.chi_d - 1.0)), 0.05, 1.8
            )
        )
        top_i = order[0]
        if (bool(feas[top_i]), -float(viols[top_i]), float(fa[top_i])) > (
            self.best_feas,
            -self.best_viol,
            self.best_f,
        ):
            self.best_z, self.best_f, self.best_viol, self.best_feas = (
                Za[top_i].copy(),
                float(fa[top_i]),
                float(viols[top_i]),
                bool(feas[top_i]),
            )
        return {
            "gen": self.gen,
            "sigma": round(self.sigma, 4),
            "best_f": round(self.best_f, 4),
            "best_viol": round(self.best_viol, 4),
            "best_feas": self.best_feas,
        }


def propose_scbo_batch(
    Z_obs: np.ndarray,
    obj_gp: MultiFidelityResidualGP | Matern52ARDGP,
    C_obs: np.ndarray,
    *,
    q: int = 6,
    tr_radius: float = 1.0,
    tr_radii: tuple[float, float] | None = None,
    two_tr: bool = True,
    z_bound: float = 2.2,
    n_cand: int = 384,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Batch `q`-point Constrained Thompson Sampling (2-TR TuRBO-M when anchor starts infeasible)."""
    gen = rng if rng is not None else np.random.default_rng(42)
    Z, C = (
        np.atleast_2d(np.asarray(Z_obs, dtype=np.float64)),
        np.atleast_2d(np.asarray(C_obs, dtype=np.float64)),
    )
    _, d = Z.shape
    viols, feas = np.sum(np.maximum(0.0, C), axis=1), np.all(C <= 0.0, axis=1)
    min_slacks = -np.max(C, axis=1)
    y_mu, _ = obj_gp.predict(Z)
    i_minv = int(max(range(len(Z)), key=lambda i: (float(min_slacks[i]), -float(viols[i]))))
    i_best_f = int(np.where(feas)[0][np.argmax(y_mu[feas])]) if np.any(feas) else i_minv
    c_gps = [Matern52ARDGP().fit(Z, C[:, k]) for k in range(C.shape[1])]
    use_2tr = (
        bool(two_tr)
        and len(Z) >= 2
        and (not bool(feas[0]) or not bool(np.any(feas)))
        and float(np.linalg.norm(Z[i_minv] - Z[i_best_f])) > 1e-4
    )
    r0, r1 = tr_radii if tr_radii is not None else (float(tr_radius), float(tr_radius) * 0.90)
    plan = (
        [(Z[i_best_f], r0, q // 2), (Z[i_minv], r1, q - (q // 2))]
        if use_2tr
        else [(Z[i_best_f if np.any(feas) else i_minv], r0, int(q))]
    )
    picked: list[np.ndarray] = []
    for z_inc, rad, q_sub in plan:
        if q_sub <= 0:
            continue
        lo, hi = np.clip(z_inc - rad, -z_bound, z_bound), np.clip(z_inc + rad, -z_bound, z_bound)
        nc_sub = max(96, n_cand // len(plan))
        m_pow = 1 << max(6, int(math.ceil(math.log2(nc_sub))))
        Z_c = np.vstack(
            [
                lo[None, :]
                + qmc.Sobol(d=d, scramble=True, seed=int(gen.integers(0, 2**31 - 1))).random(m_pow)[
                    :nc_sub
                ]
                * (hi - lo)[None, :],
                np.clip(
                    z_inc[None, :] + gen.normal(0.0, 0.35 * rad, size=(min(48, nc_sub // 3), d)),
                    lo,
                    hi,
                ),
            ]
        )
        f_s, c_s = (
            obj_gp.sample_posterior(Z_c, q_sub, gen),
            np.stack([gp.sample_posterior(Z_c, q_sub, gen) for gp in c_gps], axis=-1),
        )
        for j in range(q_sub):
            vj, fj = np.sum(np.maximum(0.0, c_s[j]), axis=-1), np.all(c_s[j] <= 0.0, axis=-1)
            too_close = (
                (
                    np.min(
                        np.linalg.norm(
                            Z_c[:, None, :] - np.stack(picked, axis=0)[None, :, :], axis=-1
                        ),
                        axis=1,
                    )
                    < 0.12
                )
                if picked
                else np.zeros(len(Z_c), dtype=bool)
            )
            avail_f = fj & (~too_close)
            if np.any(avail_f):
                best_i = int(np.where(avail_f)[0][np.argmax(f_s[j, avail_f])])
            else:
                idx_a = np.where(~too_close)[0] if np.any(~too_close) else np.arange(len(Z_c))
                best_i = int(idx_a[np.argmin(vj[idx_a])])
            picked.append(Z_c[best_i])
    return np.stack(picked, axis=0)
