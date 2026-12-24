#!/usr/bin/env python3
"""Exact 370-decile Lettau-Pelger (2020) replication on Kozak's posted data.

Panels are fetched from public sources by fetch_data.py (Kozak monthly VW
decile sorts, NYSE breakpoints, serhiykozak.com; raw returns in decimal,
converted to excess %/month by subtracting French RF; cached under
FACTOR_ZOO_CACHE, default ./factor_zoo_cache):
- LP37: the 37 anomalies Lettau-Pelger keep (list in LP2020_DESIGN.md),
  Nov 1963-Dec 2017, T=650, N=370 (and N=74 extreme deciles).
- Extension of the same 37 to Dec 2019.
- Sensitivity: Jul 1963 start; the 37 anomalies complete Jul 1963-Dec 2017
  in the 2020 vintage (includes dur/divg, excludes ivol/indmomrev/indrrevlv).
- Managed portfolios, Feb-2018 vintage (50 anomalies, complete-case subset).

Estimators reuse analysis.py definitions (returns in %):
- PCA gamma=-1, RP-PCA gamma in {-1,0,1,10,100}, K=1..10.
  Headline gamma=10, K=3/5, both raw and SD-normalised (Q=diag(1/sigma_i)):
  SD-normalised matches JoE Table 1, raw matches RFS supplement SA.III.
- Kozak PC-space shrinkage, (nu1,nu2) by expanding validation inside train.
- Ridge/lasso SDF benchmarks on the 370.
- FF5 observed-factor benchmark.

Evaluation:
- In-sample: monthly tangency Sharpe (LP convention, NOT annualised; annual
  also reported), RMS alpha and mean |alpha| (%/mo), XS R2 = 1-a'a/mu'mu,
  average residual variance.
- OOS LP design: 240-month rolling window, monthly re-estimation, tangency
  weights from window applied to next month's factors; OOS alpha from
  window betas x realised next-month factors, averaged.
- OOS expanding (French-build comparability): train <=Dec 1999, annual
  re-estimation, test Jan 2000-Dec 2017; extension test 2018-2019 with
  train through Dec 2017 (annual re-estimation).
"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analysis import (rppca_loadings, tangency_sharpe, pricing_errors, betas_of,
                      kozak_weights, choose_kozak, ridge_weights, lasso_weights,
                      sharpe_ann)
from fetch_data import LP37, COMPLETE37, build_panels

RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)


# ---------------- estimator helpers ----------------
def loadings(R, gamma, K, sd_norm=False):
    """Eigenvector loadings V (J x K); factors F = R @ V. SD-normalised:
    eigendecompose on R/sigma, loadings scaled back by 1/sigma."""
    if sd_norm:
        s = R.std(0, ddof=0)
        _, V = rppca_loadings(R / s, gamma, K)
        return V / s[:, None]
    _, V = rppca_loadings(R, gamma, K)
    return V


def eval_factors(R, F):
    sr_ann, _ = tangency_sharpe(F)
    ma, r2, alpha, betas = pricing_errors(R, F)
    resid = R - R.mean(0) - (F - F.mean(0)) @ betas.T
    return {"sr_monthly": sr_ann / np.sqrt(12), "sr_ann": sr_ann,
            "rms_alpha_pct": float(np.sqrt(np.mean(alpha ** 2))),
            "mean_abs_alpha_pct": ma, "xs_R2": r2,
            "resid_var_avg": float((resid ** 2).mean())}


def in_sample(R, label):
    rows = []
    for sd in [False, True]:
        for gamma in [-1, 0, 1, 10, 100]:
            for K in range(1, 11):
                V = loadings(R, gamma, K, sd)
                r = eval_factors(R, R @ V)
                rows.append({"panel": label, "sd_norm": sd, "gamma": gamma,
                             "K": K, **r})
    return pd.DataFrame(rows)


def loadings_fast(R, gamma, K, sd_norm=False):
    """Top-K loadings via sparse eigsh on the Gram operator (rolling windows);
    falls back to dense eigh. Verified against dense to 1e-11 subspace error."""
    try:
        from scipy.sparse.linalg import eigsh, LinearOperator
    except ImportError:
        return loadings(R, gamma, K, sd_norm)
    if sd_norm:
        s = R.std(0, ddof=0); X = R / s
    else:
        s = None; X = R
    T = len(X); mu = X.mean(0)
    def mv(v):
        return X.T @ (X @ v) / T + gamma * mu * (mu @ v)
    vals, vecs = eigsh(LinearOperator((X.shape[1], X.shape[1]), matvec=mv),
                       k=K, which="LA", tol=1e-10)
    V = vecs[:, np.argsort(vals)[::-1]]
    return V / s[:, None] if sd_norm else V


def fast_betas(R, F):
    Fc = F - F.mean(0); Rc = R - R.mean(0)
    return (np.linalg.solve(Fc.T @ Fc, Fc.T @ Rc)).T  # J x K


def oos_rolling_multi(R, dates, gamma, Ks, sd_norm=False, window=240):
    """LP OOS: rolling window, monthly re-estimation. One eigendecomposition
    per month reused across K in Ks. Returns {K: metrics}."""
    T = len(R)
    sdf = {K: [] for K in Ks}; errs = {K: [] for K in Ks}
    for t in range(window, T):
        Rtr, x = R[t - window:t], R[t]
        V = loadings_fast(Rtr, gamma, max(Ks), sd_norm)
        Ftr, f = Rtr @ V, x @ V
        for K in Ks:
            _, w = tangency_sharpe(Ftr[:, :K])
            sdf[K].append(f[:K] @ w)
            beta = fast_betas(Rtr, Ftr[:, :K])
            errs[K].append(x - beta @ f[:K])
    out = {}
    mu_oos = R[window:].mean(0)
    for K in Ks:
        s, e = np.array(sdf[K]), np.array(errs[K])
        alpha = e.mean(0)
        out[K] = {"oos_sr_monthly": float(s.mean() / s.std(ddof=1)),
                  "oos_sr_ann": sharpe_ann(s),
                  "oos_rms_alpha_pct": float(np.sqrt(np.mean(alpha ** 2))),
                  "oos_mean_abs_alpha_pct": float(np.mean(np.abs(alpha))),
                  "oos_xs_R2": float(1 - np.sum(alpha ** 2) /
                                     np.sum(mu_oos ** 2)),
                  "oos_resid_var_avg": float((e ** 2).mean()),
                  "oos_months": len(s), "oos_start": int(dates[window]),
                  "oos_end": int(dates[-1])}
    return out


def oos_expanding(R, dates, train_end, test_end=None):
    """French-build design: annual re-estimation, tangency weights from train.
    Models: PCA/RP-PCA K=5 (raw + SD-norm), Kozak, ridge, lasso."""
    models = [("PCA K=5", "pca"), ("RP-PCA g=10 K=5", "rp10"),
              ("PCA K=5 SD-norm", "pca_sd"), ("RP-PCA g=10 K=5 SD-norm", "rp10_sd"),
              ("Kozak", "kozak"), ("Ridge lam=10", "ridge"),
              ("Lasso lam=0.05", "lasso")]
    sdf = {m[0]: [] for m in models}
    errs = {m[0]: [] for m in models if "K=5" in m[0]}
    t = int(np.searchsorted(dates, train_end, side="right"))
    t_stop = len(dates) if test_end is None else int(
        np.searchsorted(dates, test_end, side="right"))
    oos_dates = []
    while t < t_stop:
        t_end = min(t + 12, t_stop)
        Rtr, Rte = R[:t], R[t:t_end]
        for name, code in models:
            if code in ("pca", "rp10", "pca_sd", "rp10_sd"):
                gamma = -1 if code.startswith("pca") else 10
                V = loadings(Rtr, gamma, 5, sd_norm=code.endswith("_sd"))
                Ftr, Fte = Rtr @ V, Rte @ V
                _, w = tangency_sharpe(Ftr)
                sdf[name].extend(Fte @ w)
                beta = fast_betas(Rtr, Ftr)
                errs[name].extend(Rte - Fte @ beta.T)
            elif code == "kozak":
                nu1, nu2 = choose_kozak(Rtr)
                w, *_ = kozak_weights(Rtr, nu1, nu2)
                sdf[name].extend(Rte @ w)
            elif code == "ridge":
                sdf[name].extend(Rte @ ridge_weights(Rtr, 10.0))
            elif code == "lasso":
                sdf[name].extend(Rte @ lasso_weights(Rtr, 0.05))
        oos_dates.extend(dates[t:t_end]); t = t_end
    rows = []
    R_oos = R[len(R) - len(oos_dates):] if test_end is None else None
    mu_oos = R[np.isin(dates, oos_dates)].mean(0)
    for name, code in models:
        r = np.array(sdf[name])
        row = {"model": name, "oos_sr_monthly": float(r.mean() / r.std(ddof=1)),
               "oos_sr_ann": sharpe_ann(r), "oos_months": len(r),
               "oos_start": int(oos_dates[0]), "oos_end": int(oos_dates[-1])}
        if name in errs:
            alpha = np.array(errs[name]).mean(0)
            row.update({"oos_rms_alpha_pct": float(np.sqrt(np.mean(alpha ** 2))),
                        "oos_mean_abs_alpha_pct": float(np.mean(np.abs(alpha))),
                        "oos_xs_R2": float(1 - np.sum(alpha ** 2) /
                                           np.sum(mu_oos ** 2))})
        rows.append(row)
    return pd.DataFrame(rows)


def kozak_row(R, label):
    nu1, nu2 = choose_kozak(R)
    w, b, evals, V = kozak_weights(R, nu1, nu2)
    return {"panel": label, "nu1": nu1, "nu2": nu2,
            "n_nonzero_pc": int(np.sum(np.abs(b) > 1e-8)),
            "in_sr_monthly": sharpe_ann(R @ w) / np.sqrt(12),
            "in_sr_ann": sharpe_ann(R @ w)}


def spectrum(R, cols):
    evals, V = rppca_loadings(R, -1, R.shape[1])
    F = R @ V
    pc_sr_m = F.mean(0) / F.std(0, ddof=0)
    return pd.DataFrame({"pc_rank": np.arange(1, len(evals) + 1),
                         "eigenvalue": evals, "var_share": evals / evals.sum(),
                         "cum_var_share": np.cumsum(evals) / evals.sum(),
                         "pc_sr_monthly": pc_sr_m,
                         "pc_sr_ann": pc_sr_m * np.sqrt(12)})


def mean_loadings_by_anomaly(R, cols, gamma, sd_norm, K=5):
    V = loadings(R, gamma, K, sd_norm)
    F = R @ V
    anoms = [c.rsplit("_", 1)[0] for c in cols]
    rows = []
    for k in range(K):
        load = V[:, k] * (1 if F[:, k].mean() >= 0 else -1)
        s = pd.Series(load).groupby(anoms).mean()
        for a, v in s.items():
            rows.append({"anomaly": a, "factor": k + 1, "mean_loading": v,
                         "factor_sr_monthly": abs(F[:, k].mean() /
                                                  F[:, k].std(ddof=0))})
    return pd.DataFrame(rows)


def main():
    fetched = build_panels()
    fac = fetched["factors"]
    panels = {k: fetched[k] for k in
              ["lp370", "lp74", "lp370_ext2019", "complete37_370",
               "managed_complete"]}
    man_full, man_complete = fetched["managed50_full"], panels["managed_complete"]
    for k, P in panels.items():
        print(k, P.shape, int(P.index.min()), int(P.index.max()))
    assert panels["lp370"].shape == (650, 370)
    assert panels["lp74"].shape == (650, 74)

    # in-sample sweeps
    ins = pd.concat([in_sample(panels[k].values, k)
                     for k in ["lp370", "lp74", "complete37_370"]],
                    ignore_index=True)
    ins.to_csv(os.path.join(RES, "in_sample_370.csv"), index=False)
    print(ins[(ins.panel == "lp370") & (ins.K.isin([3, 5])) &
              (ins.gamma.isin([-1, 10]))].round(3).to_string(index=False))
    print(ins[(ins.panel == "lp74") & (ins.K.isin([3, 5])) &
              (ins.gamma.isin([-1, 10]))].round(3).to_string(index=False))

    # LP rolling OOS, headline configs + FF5
    rows = []
    for label in ["lp370", "lp74"]:
        P = panels[label]; R, dates = P.values, P.index.values
        for sd in [False, True]:
            for gamma in [-1, 0, 10]:
                res = oos_rolling_multi(R, dates, gamma, [3, 5, 7], sd)
                for K, r in res.items():
                    rows.append({"panel": label, "model":
                                 f"{'PCA' if gamma == -1 else f'RP-PCA g={gamma}'}"
                                 f" K={K}" + (" SD-norm" if sd else ""),
                                 "gamma": gamma, "K": K, "sd_norm": sd, **r})
        # FF5 benchmark, same rolling design
        F_all = fac.loc[P.index, ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]].values
        sdf, errs = [], []
        for t in range(240, len(R)):
            Ftr, f, Rtr, x = F_all[t-240:t], F_all[t], R[t-240:t], R[t]
            _, w = tangency_sharpe(Ftr)
            sdf.append(f @ w)
            errs.append(x - fast_betas(Rtr, Ftr) @ f)
        sdf, alpha = np.array(sdf), np.array(errs).mean(0)
        rows.append({"panel": label, "model": "FF5", "gamma": np.nan, "K": 5,
                     "sd_norm": False,
                     "oos_sr_monthly": float(sdf.mean() / sdf.std(ddof=1)),
                     "oos_sr_ann": sharpe_ann(sdf),
                     "oos_rms_alpha_pct": float(np.sqrt(np.mean(alpha ** 2))),
                     "oos_mean_abs_alpha_pct": float(np.mean(np.abs(alpha))),
                     "oos_xs_R2": float(1 - np.sum(alpha ** 2) /
                                        np.sum(R[240:].mean(0) ** 2)),
                     "oos_resid_var_avg": float((np.array(errs) ** 2).mean()),
                     "oos_months": len(sdf), "oos_start": int(dates[240]),
                     "oos_end": int(dates[-1])})
    roll = pd.DataFrame(rows)
    roll.to_csv(os.path.join(RES, "oos_rolling240_370.csv"), index=False)
    print(roll[roll.K.isin([3, 5])].round(3).to_string(index=False))

    # expanding OOS (French comparability) on 370 + extension
    P = panels["lp370"]
    exp1 = oos_expanding(P.values, P.index.values, 199912)
    exp1.insert(0, "panel", "lp370"); exp1.insert(1, "design", "expanding_2000_2017")
    Pext = panels["lp370_ext2019"]
    exp2 = oos_expanding(Pext.values, Pext.index.values, 201712)
    exp2.insert(0, "panel", "lp370_ext2019"); exp2.insert(1, "design", "expanding_2018_2019")
    exp = pd.concat([exp1, exp2], ignore_index=True)
    exp.to_csv(os.path.join(RES, "oos_expanding_370.csv"), index=False)
    print(exp.round(3).to_string(index=False))

    # Kozak in-sample on 370 / 74 / managed-complete; expanding OOS for managed
    krows = [kozak_row(panels[k].values, k)
             for k in ["lp370", "lp74", "managed_complete"]]
    # managed expanding OOS 2000-2017 (Kozak + PCA/RP for scale)
    Pm = panels["managed_complete"]
    expm = oos_expanding(Pm.values, Pm.index.values, 199912)
    expm.insert(0, "panel", "managed_complete")
    expm.insert(1, "design", "expanding_2000_2017")
    expm.to_csv(os.path.join(RES, "oos_expanding_managed.csv"), index=False)
    print(expm.round(3).to_string(index=False))
    kdf = pd.DataFrame(krows)
    kdf.to_csv(os.path.join(RES, "kozak_370.csv"), index=False)
    print(kdf.round(3).to_string(index=False))

    # spectrum + loadings interpretation
    spec = spectrum(P.values, P.columns)
    spec.to_csv(os.path.join(RES, "spectrum_370.csv"), index=False)
    print(spec.head(12).round(4).to_string(index=False))
    for gamma, name in [(-1, "pca"), (10, "rppca")]:
        for sd, sfx in [(False, ""), (True, "_sd")]:
            ml = mean_loadings_by_anomaly(P.values, P.columns, gamma, sd)
            ml.to_csv(os.path.join(RES, f"mean_loadings_370_{name}{sfx}.csv"),
                      index=False)
    meta = {"lp37": LP37, "complete37": COMPLETE37,
            "panels": {k: [list(v.shape), int(v.index.min()), int(v.index.max())]
                       for k, v in panels.items()},
            "managed_complete_cols": list(man_complete.columns),
            "managed_full_nan_cols": {c: int(man_full[c].isna().sum())
                                      for c in man_full.columns
                                      if man_full[c].isna().any()}}
    with open(os.path.join(RES, "meta_370.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("done")


if __name__ == "__main__":
    main()
