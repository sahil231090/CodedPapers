#!/usr/bin/env python3
"""PCA vs RP-PCA vs Kozak shrinkage vs Fama-French on French sorted portfolios.

Input: panels fetched from public sources by fetch_data.py (Ken French
library; cached under FACTOR_ZOO_CACHE, default ./factor_zoo_cache).
Main sample = balanced single-sort
deciles (15 sets x 10 = 150 portfolios), Jul 1963-Oct 2026, monthly excess
returns in %. VW main, EW as construction-choice flip. Double-sort 5x5 sets
(100 portfolios) are held-out test assets.

Methods (Lettau-Pelger review notation):
- RP-PCA(gamma): top-K eigenvectors of (1/T) R'R + gamma * mu mu'.
  gamma=-1 is covariance PCA; gamma=0 second-moment PCA; gamma=10 LP style.
- Kozak et al. shrinkage in PC space: PCs oriented so mu_i>=0,
  b_i = (mu_i - nu1)_+ / (sigma_i^2 + nu2); SDF portfolio weights w = V b.
  (nu1, nu2) chosen by expanding-window validation inside each training sample.
- Lasso/ridge SDF in original portfolio space:
  min_w 0.5 w'Sigma w - mu'w + pen(w); ridge closed form, lasso by FISTA.
- FF3/FF5/FF6 observed factors as named-factor benchmarks.

Evaluation: in-sample pricing errors (mean |alpha|, cross-sectional R2 of
mean returns on betas), factor/SDF Sharpe (annualised), expanding-window OOS
(re-estimate each January, initial train through Dec 1999) SDF Sharpe and
pricing errors on single sorts and held-out double sorts.
"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)
rng = np.random.default_rng(7)


# ---------------- synthetic sanity check ----------------
def rppca_loadings(R, gamma, K):
    T = len(R); mu = R.mean(0)
    M = R.T @ R / T + gamma * np.outer(mu, mu)
    evals, evecs = np.linalg.eigh(M)
    idx = np.argsort(evals)[::-1]
    return evals[idx], evecs[:, idx][:, :K]


def synthetic_test():
    """One strong low-Sharpe factor + one weak high-Sharpe factor on a subset.
    PCA top-2 should miss the weak factor; RP-PCA(gamma=10) should recover it;
    Kozak weight on the weak PC should exceed noise-PC weights."""
    T, J = 600, 100
    f_strong = rng.normal(0.5, 5.0, T)          # Sharpe 0.1/mo, huge variance
    f_weak = rng.normal(1.0, 1.0, T)            # Sharpe 1.0/mo, small variance
    load_s = np.ones(J)
    load_w = np.zeros(J); load_w[:20] = 1.0; load_w[20:40] = -1.0
    R = (np.outer(f_strong, load_s) + 0.3 * np.outer(f_weak, load_w)
         + rng.normal(0, 3.0, (T, J)))
    _, Vp = rppca_loadings(R, -1, 2)
    _, Vr = rppca_loadings(R, 10, 2)
    corr = lambda V: max(abs(np.corrcoef(R @ V[:, k], f_weak)[0, 1]) for k in range(2))
    cp, cr = corr(Vp), corr(Vr)
    # Kozak weights on covariance PCs
    evals, V = rppca_loadings(R, -1, J)
    F = R @ V; mu_i = np.abs(F.mean(0)); var_i = evals
    b = np.maximum(mu_i - 0.05, 0) / (var_i + 1.0)
    # PC most correlated with weak factor
    corrs = np.array([abs(np.corrcoef(F[:, k], f_weak)[0, 1]) for k in range(J)])
    kweak = int(np.argmax(corrs))
    out = {"pca_top2_corr_weak": round(float(cp), 3),
           "rppca10_top2_corr_weak": round(float(cr), 3),
           "weak_pc_rank_by_variance": kweak + 1,
           "kozak_b_weak_pc": round(float(b[kweak]), 4),
           "kozak_b_median_noise_pc": round(float(np.median(np.delete(b, kweak))), 4)}
    assert cr > cp + 0.2, out
    assert b[kweak] > 3 * np.median(np.delete(b, kweak)), out
    print("synthetic test:", out)
    return out


# ---------------- estimators ----------------
def factor_model(R_train, gamma, K):
    evals, V = rppca_loadings(R_train, gamma, K)
    return {"V": V, "evals": evals}


def tangency_sharpe(F):
    mu = np.atleast_1d(F.mean(0)); S = np.atleast_2d(np.cov(F.T, ddof=0))
    try:
        w = np.linalg.solve(S, mu)
    except np.linalg.LinAlgError:
        w = np.linalg.pinv(S) @ mu
    return float(np.sqrt(max(mu @ w, 0)) * np.sqrt(12)), w


def pricing_errors(R_test, F_test, betas=None, F_train=None, R_train=None):
    """Mean |alpha| (%/mo) and cross-sectional R2. Alpha uses test-sample
    factor means; betas from train if given else test."""
    if betas is None:
        Fc = F_test - F_test.mean(0); Rc = R_test - R_test.mean(0)
        betas = np.linalg.lstsq(Fc, Rc, rcond=None)[0].T  # J x K
    alpha = R_test.mean(0) - betas @ F_test.mean(0)
    mu = R_test.mean(0)
    ss_res = np.sum(alpha ** 2)
    ss_tot = np.sum(mu ** 2)  # Lettau-Pelger convention: R2 vs zero mean return
    return float(np.mean(np.abs(alpha))), float(1 - ss_res / ss_tot), alpha, betas


def betas_of(R, F):
    Fc = F - F.mean(0); Rc = R - R.mean(0)
    return np.linalg.lstsq(Fc, Rc, rcond=None)[0].T


def kozak_weights(R_train, nu1, nu2):
    T, J = R_train.shape
    evals, V = rppca_loadings(R_train, -1, J)
    mu_i = V.T @ R_train.mean(0)  # PC factor means without forming the panel
    sign = np.sign(mu_i); sign[sign == 0] = 1
    b = np.maximum(np.abs(mu_i) - nu1, 0) / (np.maximum(evals, 1e-10) + nu2) * sign
    return V @ b, b, evals, V


NU1_GRID = [0.0, 0.02, 0.05, 0.1, 0.2]
NU2_GRID = [0.1, 1.0, 10.0, 100.0, 1000.0]


def choose_kozak(R_train):
    """Expanding validation inside train: fit on first 60%, score Sharpe on rest,
    refit expanding by year-blocks; pick (nu1,nu2) with best validation Sharpe."""
    T = len(R_train); start = int(T * 0.6)
    # eigendecomposition per validation block, reused across the (nu1, nu2) grid
    blocks = []
    for t0 in range(start, T, 12):
        evals, V = rppca_loadings(R_train[:t0], -1, R_train.shape[1])
        blocks.append((evals, V, V.T @ R_train[:t0].mean(0), R_train[t0:t0 + 12]))
    best, best_sr = None, -1e9
    for nu1 in NU1_GRID:
        for nu2 in NU2_GRID:
            rets = []
            for evals, V, mu_i, Rte in blocks:
                sign = np.sign(mu_i); sign[sign == 0] = 1
                b = np.maximum(np.abs(mu_i) - nu1, 0) / (np.maximum(evals, 1e-10) + nu2) * sign
                rets.extend(Rte @ (V @ b))
            rets = np.array(rets)
            sr = rets.mean() / rets.std() if rets.std() > 0 else -1e9
            if sr > best_sr:
                best_sr, best = sr, (nu1, nu2)
    return best


def ridge_weights(R_train, lam):
    mu = R_train.mean(0); S = np.cov(R_train.T, ddof=0)
    return np.linalg.solve(S + lam * np.eye(len(mu)), mu)


def lasso_weights(R_train, lam, iters=4000):
    mu = R_train.mean(0); S = np.cov(R_train.T, ddof=0)
    L = np.linalg.eigvalsh(S).max()
    w = np.zeros(len(mu)); y = w.copy(); t = 1.0
    for _ in range(iters):
        grad = S @ y - mu
        x = y - grad / L
        w_new = np.sign(x) * np.maximum(np.abs(x) - lam / L, 0)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y = w_new + ((t - 1) / t_new) * (w_new - w)
        w, t = w_new, t_new
    return w


def sharpe_ann(r):
    r = np.asarray(r, float)
    return float(r.mean() / r.std(ddof=1) * np.sqrt(12)) if r.std(ddof=1) > 0 else np.nan


FF_SETS = {"FF3": ["Mkt-RF", "SMB", "HML"],
           "FF5": ["Mkt-RF", "SMB", "HML", "RMW", "CMA"],
           "FF6": ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]}


_PANELS = None

def load_panel(kind):
    global _PANELS
    if _PANELS is None:
        from fetch_data import build_panels
        _PANELS = build_panels()
    single = _PANELS[f"single_{kind}_excess"]
    double = _PANELS[f"double_{kind}_excess"]
    fac = _PANELS["factors"]
    # balanced main sample: all 150 single-sort portfolios present
    main = single.dropna()
    idx = main.index
    dbl = double.reindex(idx).dropna(axis=1, how="any")
    return main, dbl, fac.reindex(idx)


def in_sample(kind):
    main, dbl, fac = load_panel(kind)
    R, Rd = main.values, dbl.values
    rows = []
    for gamma, name in [(-1, "PCA"), (0, "RP-PCA g=0"), (10, "RP-PCA g=10")]:
        for K in [1, 2, 3, 4, 5, 6, 7, 10]:
            m = factor_model(R, gamma, K)
            F = R @ m["V"]; Fd = Rd  # test assets priced by same factors
            sr, _ = tangency_sharpe(F)
            ma, r2, _, _ = pricing_errors(R, F)
            mad, r2d, _, _ = pricing_errors(Rd, F)
            rows.append({"weighting": kind.upper(), "model": name, "K": K,
                         "sdf_sharpe_ann": sr, "mean_abs_alpha_pct": ma, "xs_R2": r2,
                         "double_mean_abs_alpha_pct": mad, "double_xs_R2": r2d})
    for name, cols in FF_SETS.items():
        F = fac[cols].values
        sr, _ = tangency_sharpe(F)
        ma, r2, _, _ = pricing_errors(R, F)
        mad, r2d, _, _ = pricing_errors(Rd, F)
        rows.append({"weighting": kind.upper(), "model": name, "K": len(cols),
                     "sdf_sharpe_ann": sr, "mean_abs_alpha_pct": ma, "xs_R2": r2,
                     "double_mean_abs_alpha_pct": mad, "double_xs_R2": r2d})
    # Kozak / ridge / lasso SDF weights (in-sample Sharpe is optimistic; OOS below)
    nu1, nu2 = choose_kozak(R)
    w, b, evals, V = kozak_weights(R, nu1, nu2)
    rows.append({"weighting": kind.upper(), "model": f"Kozak nu1={nu1} nu2={nu2}",
                 "K": int(np.sum(np.abs(b) > 1e-8)), "sdf_sharpe_ann": sharpe_ann(R @ w),
                 "mean_abs_alpha_pct": np.nan, "xs_R2": np.nan,
                 "double_mean_abs_alpha_pct": np.nan, "double_xs_R2": np.nan})
    for lam in [1.0, 10.0, 100.0]:
        wr = ridge_weights(R, lam)
        rows.append({"weighting": kind.upper(), "model": f"Ridge lam={lam}", "K": len(wr),
                     "sdf_sharpe_ann": sharpe_ann(R @ wr),
                     "mean_abs_alpha_pct": np.nan, "xs_R2": np.nan,
                     "double_mean_abs_alpha_pct": np.nan, "double_xs_R2": np.nan})
    for lam in [0.01, 0.05, 0.2]:
        wl = lasso_weights(R, lam)
        rows.append({"weighting": kind.upper(), "model": f"Lasso lam={lam}",
                     "K": int(np.sum(np.abs(wl) > 1e-6)),
                     "sdf_sharpe_ann": sharpe_ann(R @ wl),
                     "mean_abs_alpha_pct": np.nan, "xs_R2": np.nan,
                     "double_mean_abs_alpha_pct": np.nan, "double_xs_R2": np.nan})
    return pd.DataFrame(rows), main, dbl, fac


def spectrum_and_loadings(kind="vw"):
    main, dbl, fac = load_panel(kind)
    R = main.values; T, J = R.shape
    evals, V = rppca_loadings(R, -1, J)
    F = R @ V
    pc_sharpe = F.mean(0) / F.std(0, ddof=0) * np.sqrt(12)
    # Marchenko-Pastur edge using median eigenvalue as noise variance proxy
    q = J / T
    sigma2 = np.median(evals)
    mp_edge = sigma2 * (1 + np.sqrt(q)) ** 2
    spec = pd.DataFrame({"pc_rank": np.arange(1, J + 1), "eigenvalue": evals,
                         "var_share": evals / evals.sum(),
                         "cum_var_share": np.cumsum(evals) / evals.sum(),
                         "pc_sharpe_ann": pc_sharpe,
                         "above_mp_edge": evals > mp_edge})
    spec.to_csv(os.path.join(RES, f"spectrum_{kind}.csv"), index=False)
    # RP-PCA gamma=10 loadings interpretation
    _, Vr = rppca_loadings(R, 10, 7)
    Fr = R @ Vr
    rows = []
    decile_rank = np.array([int(c.rsplit("_", 1)[1]) for c in main.columns])
    for k in range(7):
        load = Vr[:, k]
        if Fr[:, k].mean() < 0:
            load = -load
        top = main.columns[np.argsort(load)[-5:]].tolist()
        bot = main.columns[np.argsort(load)[:5]].tolist()
        rows.append({"factor": k + 1, "mean_pct": Fr[:, k].mean() * (1 if Vr[:, k].sum() >= 0 else 1),
                     "sharpe_ann": abs(sharpe_ann(Fr[:, k])),
                     "level_mean_loading": load.mean(),
                     "corr_loading_decile_rank": np.corrcoef(load, decile_rank)[0, 1],
                     "top_loadings": ", ".join(top), "bottom_loadings": ", ".join(bot)})
    load_df = pd.DataFrame(rows)
    load_df.to_csv(os.path.join(RES, f"rppca_loadings_{kind}.csv"), index=False)
    info = {"T": T, "J": J, "mp_edge": float(mp_edge), "sigma2_median_eig": float(sigma2),
            "n_above_mp": int((evals > mp_edge).sum()),
            "cum_var_top1": float(spec.cum_var_share.iloc[0]),
            "cum_var_top5": float(spec.cum_var_share.iloc[4]),
            "cum_var_top7": float(spec.cum_var_share.iloc[6])}
    return spec, load_df, info


def oos(kind, train_end=199912):
    main, dbl, fac = load_panel(kind)
    dates = main.index.values
    R, Rd = main.values, dbl.values
    models = [("PCA K=5", "pca", 5), ("RP-PCA g=0 K=5", "rp0", 5),
              ("RP-PCA g=10 K=5", "rp10", 5), ("RP-PCA g=10 K=3", "rp10", 3),
              ("RP-PCA g=10 K=7", "rp10", 7), ("Kozak", "kozak", None),
              ("Ridge lam=10", "ridge", None), ("Lasso lam=0.05", "lasso", None),
              ("FF3", "FF3", 3), ("FF5", "FF5", 5), ("FF6", "FF6", 6)]
    sdf_rets = {m[0]: [] for m in models}
    oos_idx = []
    # pricing-error accumulators: store OOS R, Rd and per-model OOS factors + train betas by block
    blocks = []
    t = int(np.searchsorted(dates, train_end, side="right"))
    while t < len(dates):
        t_end = min(t + 12, len(dates))
        Rtr, Rte, Rdte = R[:t], R[t:t_end], Rd[t:t_end]
        block = {"R": Rte, "Rd": Rdte, "F": {}, "beta": {}, "beta_d": {}}
        for name, code, K in models:
            if code in ("pca", "rp0", "rp10"):
                gamma = {"pca": -1, "rp0": 0, "rp10": 10}[code]
                m = factor_model(Rtr, gamma, K)
                Ftr, Fte = Rtr @ m["V"], Rte @ m["V"]
                _, w = tangency_sharpe(Ftr)
                sdf_rets[name].extend(Fte @ w)
                block["F"][name] = Fte
                block["beta"][name] = betas_of(Rtr, Ftr)
                block["beta_d"][name] = betas_of(Rd[:t], Ftr)
            elif code in FF_SETS:
                Ftr = fac[FF_SETS[code]].values[:t]; Fte = fac[FF_SETS[code]].values[t:t_end]
                _, w = tangency_sharpe(Ftr)
                sdf_rets[name].extend(Fte @ w)
                block["F"][name] = Fte
                block["beta"][name] = betas_of(Rtr, Ftr)
                block["beta_d"][name] = betas_of(Rd[:t], Ftr)
            elif code == "kozak":
                nu1, nu2 = choose_kozak(Rtr)
                w, *_ = kozak_weights(Rtr, nu1, nu2)
                sdf_rets[name].extend(Rte @ w)
            elif code == "ridge":
                sdf_rets[name].extend(Rte @ ridge_weights(Rtr, 10.0))
            elif code == "lasso":
                sdf_rets[name].extend(Rte @ lasso_weights(Rtr, 0.05))
        blocks.append(block); oos_idx.extend(dates[t:t_end]); t = t_end
    rows = []
    R_oos = np.vstack([b["R"] for b in blocks]); Rd_oos = np.vstack([b["Rd"] for b in blocks])
    for name, code, K in models:
        row = {"weighting": kind.upper(), "model": name,
               "oos_sdf_sharpe_ann": sharpe_ann(sdf_rets[name]),
               "oos_months": len(oos_idx)}
        if name in blocks[0]["F"]:
            # proper OOS alpha: training betas (re-estimated yearly) x realised
            # OOS factor returns, averaged over OOS months
            T_oos = len(R_oos)
            pred = sum(b["beta"][name] @ b["F"][name].sum(0) for b in blocks) / T_oos
            pred_d = sum(b["beta_d"][name] @ b["F"][name].sum(0) for b in blocks) / T_oos
            alpha = R_oos.mean(0) - pred; alpha_d = Rd_oos.mean(0) - pred_d
            ma = float(np.mean(np.abs(alpha)))
            r2 = float(1 - np.sum(alpha ** 2) / np.sum(R_oos.mean(0) ** 2))
            mad = float(np.mean(np.abs(alpha_d)))
            r2d = float(1 - np.sum(alpha_d ** 2) / np.sum(Rd_oos.mean(0) ** 2))
            row.update({"oos_mean_abs_alpha_pct": ma, "oos_xs_R2": r2,
                        "oos_double_mean_abs_alpha_pct": mad, "oos_double_xs_R2": r2d})
        rows.append(row)
    return pd.DataFrame(rows), (int(oos_idx[0]), int(oos_idx[-1]), len(oos_idx))


def main():
    synth = synthetic_test()
    all_in, all_oos, meta = [], [], {"synthetic": synth}
    for kind in ["vw", "ew"]:
        df_in, main, dbl, fac = in_sample(kind)
        df_in.to_csv(os.path.join(RES, f"in_sample_{kind}.csv"), index=False)
        all_in.append(df_in)
        df_oos, oos_span = oos(kind)
        df_oos.to_csv(os.path.join(RES, f"oos_{kind}.csv"), index=False)
        all_oos.append(df_oos)
        spec, loads, info = spectrum_and_loadings(kind)
        meta[kind] = {"main_shape": list(main.shape), "double_shape": list(dbl.shape),
                      "sample": [int(main.index.min()), int(main.index.max())],
                      "oos_span": oos_span, "spectrum": info}
        print(kind, main.shape, dbl.shape, oos_span, info)
    pd.concat(all_in).to_csv(os.path.join(RES, "in_sample_all.csv"), index=False)
    pd.concat(all_oos).to_csv(os.path.join(RES, "oos_all.csv"), index=False)
    with open(os.path.join(RES, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    print(pd.concat(all_in).to_string())
    print(pd.concat(all_oos).to_string())


if __name__ == "__main__":
    main()
