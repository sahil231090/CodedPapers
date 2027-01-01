"""Replication + extension of Wangsanata, "The Collapse of Financial
Diversity" (SSRN 7821560).

Identification (see RESULTS.md): the paper's 4,471 windows are
60-trading-day rolling correlation matrices of the 49 Fama-French
industry portfolios, average value-weighted, raw percent returns,
return sample 2007-01-01..2024-12-31 (warm-up inside the sample).
That specification is also what the author's public repo
(github.com/wangsanataclayton-debug/Metric-decay, cited in the paper's
acknowledgments) implements; this code is an independent implementation
of the same definitions, run on freshly downloaded public data
(fetch_data.py). Small level differences vs the paper (<=0.008 on
effective rank) are consistent with French-library data revisions
between vintages.

Outputs: results/*.csv. Progress is timestamped; rolling variants are
cached in data/ so re-runs resume.
"""
import io
import json
import os
import re
import time
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(DATA, exist_ok=True)

PAPER = {  # Table 3 / abstract of the paper
    "n": 4471, "mac_mean": 0.570389, "mac_sd": 0.131066,
    "mac_min": 0.23304, "mac_max": 0.869163, "medcorr_mean": 0.594865,
    "disp_mean": 0.185149, "pc1_mean": 0.599978, "pc1_sd": 0.123056,
    "eff_mean": 7.160057, "eff_sd": 3.1171, "eff_min": 2.059045,
    "eff_max": 19.795963, "pr_mean": 3.003392, "pr_sd": 1.334177,
}
EVENTS = {  # author's primary dates (repo event table)
    "quant_crisis_2007": "2007-08-06", "flash_crash_2010": "2010-05-06",
    "aug_2015_flash": "2015-08-24", "volmageddon_2018": "2018-02-05",
    "repo_stress_2019": "2019-09-17", "covid_crash_2020": "2020-03-16",
    "meme_squeeze_2021": "2021-01-27",
}
# paper Table 5 before/after (before = offset -30 in every case; the
# "after" offset varies by event - see RESULTS.md)
PAPER_EVENTS = {
    "covid_crash_2020": (12.40, 2.14), "volmageddon_2018": (17.10, 8.06),
    "flash_crash_2010": (5.35, 2.75), "quant_crisis_2007": (7.69, 4.16),
    "meme_squeeze_2021": (7.55, 10.00),
}


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- data
def load_industries(marker):
    """Parse one block (VW or EW) of the French 49-industry daily file."""
    zpath = os.path.join(DATA, "49_Industry_Portfolios_Daily_CSV.zip")
    with zipfile.ZipFile(zpath) as z:
        txt = z.read(z.namelist()[0]).decode("latin1")
    lines = txt.splitlines()
    start = next(i for i, l in enumerate(lines) if marker in l)
    header, rows = lines[start + 1], []
    for line in lines[start + 2:]:
        if not re.match(r"^\d{8},", line):
            break
        rows.append(line)
    df = pd.read_csv(io.StringIO(header + "\n" + "\n".join(rows)))
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    return df.set_index("date").replace([-99.99, -999], np.nan)


def load_vix():
    df = pd.read_csv(os.path.join(DATA, "VIXCLS.csv"))
    df.columns = ["date", "vix"]
    df["date"] = pd.to_datetime(df["date"])
    df["vix"] = pd.to_numeric(df["vix"], errors="coerce")
    return df.dropna().set_index("date")["vix"]


# ---------------------------------------------------------------- metrics
def window_metrics(block):
    """Dependence summaries of one T x N return block.

    avg_abs_corr / median_corr / corr_dispersion over the N(N-1)/2
    pairwise correlations (dispersion = population sd of the pairs);
    pc1_share, entropy effective rank exp(-sum p log p) and
    participation ratio (sum lam)^2/sum lam^2 from the eigenvalues of
    the correlation matrix.
    """
    C = np.corrcoef(block, rowvar=False)
    pair = C[np.triu_indices(C.shape[0], 1)]
    ev = np.clip(np.linalg.eigvalsh(C)[::-1], 0, None)
    p = ev / ev.sum()
    pp = p[p > 0]
    return {
        "avg_abs_corr": float(np.mean(np.abs(pair))),
        "median_corr": float(np.median(pair)),
        "mean_corr": float(np.mean(pair)),
        "corr_dispersion": float(np.std(pair)),
        "pc1_share": float(p[0]),
        "eff_rank": float(np.exp(-np.sum(pp * np.log(pp)))),
        "participation_ratio": float(ev.sum() ** 2 / np.sum(ev ** 2)),
    }


def rolling_metrics(returns, window=60):
    X = returns.values.astype(float)
    rows = []
    for i in range(window - 1, len(X)):
        block = X[i - window + 1:i + 1]
        if np.isnan(block).any():  # drop incomplete industries
            block = block[:, ~np.isnan(block).any(axis=0)]
        rows.append(window_metrics(block))
    return pd.DataFrame(rows, index=returns.index[window - 1:])


def cached_rolling(name, returns, window=60):
    path = os.path.join(DATA, f"cache_roll_{name}.csv")
    if os.path.exists(path):
        log("cache hit", name)
        return pd.read_csv(path, index_col=0, parse_dates=True)
    log("computing rolling", name, returns.shape)
    out = rolling_metrics(returns, window)
    out.to_csv(path)
    return out


def summarise(r):
    return {
        "n": len(r), "mac_mean": r.avg_abs_corr.mean(),
        "mac_sd": r.avg_abs_corr.std(), "mac_min": r.avg_abs_corr.min(),
        "mac_max": r.avg_abs_corr.max(), "medcorr_mean": r.median_corr.mean(),
        "disp_mean": r.corr_dispersion.mean(), "pc1_mean": r.pc1_share.mean(),
        "pc1_sd": r.pc1_share.std(), "eff_mean": r.eff_rank.mean(),
        "eff_sd": r.eff_rank.std(), "eff_min": r.eff_rank.min(),
        "eff_max": r.eff_rank.max(), "pr_mean": r.participation_ratio.mean(),
        "pr_sd": r.participation_ratio.std(),
    }


SCALES = {"n": 10, "mac_mean": .01, "mac_sd": .01, "mac_min": .02,
          "mac_max": .02, "medcorr_mean": .01, "disp_mean": .01,
          "pc1_mean": .01, "pc1_sd": .01, "eff_mean": .3, "eff_sd": .2,
          "eff_min": .2, "eff_max": 1., "pr_mean": .15, "pr_sd": .1}


def identification_grid(vw, ew):
    """Score candidate samples against every reported moment."""
    base = vw.loc["2000":]
    wins = base.copy()
    lo, hi = wins.quantile(.005), wins.quantile(.995)
    variants = {
        "VW raw w60": (cached_rolling("vw_raw", base), 60),
        "EW raw w60": (cached_rolling("ew_raw", ew.loc["2000":]), 60),
        "VW log w60": (cached_rolling("vw_log", np.log1p(base / 100) * 100), 60),
        "VW winsorised w60": (cached_rolling("vw_wins", wins.clip(lo, hi, axis=1)), 60),
        "VW raw w59": (cached_rolling("vw_w59", base, 59), 59),
        "VW raw w61": (cached_rolling("vw_w61", base, 61), 61),
    }
    rows = []
    dates = base.index
    for name, (r, win) in variants.items():
        for sy in range(2004, 2013):
            for ey in range(2020, 2027):
                pos = dates.searchsorted(pd.Timestamp(f"{sy}-01-01"))
                sub = r.loc[dates[pos + win - 1]:f"{ey}-12-31"]
                if len(sub) < 3000:
                    continue
                s = summarise(sub)
                score = sum(abs(s[k] - PAPER[k]) / SCALES[k] for k in PAPER)
                rows.append({"variant": name, "start_year": sy, "end_year": ey,
                             "score": score, **s})
    grid = pd.DataFrame(rows).sort_values("score")
    grid.to_csv(os.path.join(RESULTS, "identification_grid.csv"), index=False)
    log("identification grid best:\n", grid.head(8).round(4).to_string())
    return variants["VW raw w60"][0]


# ---------------------------------------------------------------- pieces
def lead_lag(eff, vix, taus=range(-60, 61)):
    """Both sign conventions.

    Paper definition: Corr(eff_rank(t+tau), VIX(t)).
    Author code: tau<0 pairs eff_rank(t+|tau|) with VIX(t), i.e. the
    mirror image. We report both so the headline can be located.
    """
    j = pd.concat([eff.rename("eff"), vix.rename("vix")], axis=1,
                  join="inner").dropna()
    x, y = j.eff.values, j.vix.values
    rows = []
    for tau in taus:
        # paper: eff(t+tau) vs vix(t)
        if tau >= 0:
            a, b = x[tau:], y[:len(y) - tau] if tau else y
        else:
            a, b = x[:tau], y[-tau:]
        rows.append({"tau": tau, "corr_paper_def": np.corrcoef(a, b)[0, 1],
                     "n_paper_def": len(a)})
    out = pd.DataFrame(rows).set_index("tau")
    # author-code convention is the mirror: corr_code(tau)=corr_paper(-tau)
    out["corr_author_code"] = [out.corr_paper_def.loc[-t] for t in out.index]
    out["n_author_code"] = [out.n_paper_def.loc[-t] for t in out.index]
    return out


def expanding_oos(y, X, min_train=100):
    """Expanding-window OLS, one-step refit via cumulative normal
    equations; R2 against the OOS-sample mean (sklearn convention)."""
    yv, Xv = np.asarray(y, float), np.asarray(X, float)
    Xv = np.column_stack([np.ones(len(yv)), Xv])
    preds = np.full(len(yv), np.nan)
    XtX = Xv[:min_train].T @ Xv[:min_train]
    Xty = Xv[:min_train].T @ yv[:min_train]
    for t in range(min_train, len(yv)):
        beta = np.linalg.solve(XtX + 1e-10 * np.eye(XtX.shape[0]), Xty)
        preds[t] = Xv[t] @ beta
        XtX += np.outer(Xv[t], Xv[t])
        Xty += Xv[t] * yv[t]
    m = ~np.isnan(preds)
    ss_res = np.sum((yv[m] - preds[m]) ** 2)
    ss_tot = np.sum((yv[m] - yv[m].mean()) ** 2)
    return {"r2_oos": 1 - ss_res / ss_tot, "n": int(m.sum()),
            "rmse": float(np.sqrt(np.mean((yv[m] - preds[m]) ** 2)))}


def oos_specs(dep, vix, returns):
    d = dep.join(vix.rename("vix"), how="inner").dropna()
    rows = []
    # --- author-repo specification (labels in the paper differ) ---
    author = [
        ("author A 'vol only' = pc1_share -> VIX(t+5)",
         d.vix.shift(-5), d[["pc1_share"]], 0.2693),
        ("author B 'vol+corr' = pc1+avg_abs_corr -> VIX(t+5)",
         d.vix.shift(-5), d[["pc1_share", "avg_abs_corr"]], 0.2669),
        ("author C 'vol+dim' = pc1+avg_abs_corr+eff_rank -> VIX(t+5)",
         d.vix.shift(-5), d[["pc1_share", "avg_abs_corr", "eff_rank"]], 0.2669),
        ("author D 'vol+dVIX' = eff_rank+avg_abs_corr -> dVIX(t+1)",
         d.vix.diff().shift(-1), d[["eff_rank", "avg_abs_corr"]], -0.0041),
    ]
    for name, y, X, paper_r2 in author:
        dd = pd.concat([y.rename("y"), X], axis=1).dropna()
        r = expanding_oos(dd.y, dd.drop(columns="y"), min_train=100)
        rows.append({"spec": name, "paper_r2": paper_r2, **r})
    # --- labelled sensible specification (ours) ---
    ew_port = returns.mean(axis=1)
    d["realised_vol20"] = ew_port.rolling(20).std().reindex(d.index) * np.sqrt(252)
    sensible = [
        ("ours: VIX(t) -> VIX(t+5)", d.vix.shift(-5), d[["vix"]]),
        ("ours: VIX+realised_vol20 -> VIX(t+5)",
         d.vix.shift(-5), d[["vix", "realised_vol20"]]),
        ("ours: VIX+realised_vol20+avg_abs_corr -> VIX(t+5)",
         d.vix.shift(-5), d[["vix", "realised_vol20", "avg_abs_corr"]]),
        ("ours: VIX+realised_vol20+eff_rank -> VIX(t+5)",
         d.vix.shift(-5), d[["vix", "realised_vol20", "eff_rank"]]),
        ("ours: VIX(t) -> VIX(t+1)", d.vix.shift(-1), d[["vix"]]),
        ("ours: VIX+avg_abs_corr+eff_rank -> VIX(t+1)",
         d.vix.shift(-1), d[["vix", "avg_abs_corr", "eff_rank"]]),
        ("ours: avg_abs_corr+eff_rank -> dVIX(t+1)",
         d.vix.diff().shift(-1), d[["avg_abs_corr", "eff_rank"]]),
    ]
    for name, y, X in sensible:
        dd = pd.concat([y.rename("y"), X], axis=1).dropna()
        r = expanding_oos(dd.y, dd.drop(columns="y"), min_train=1000)
        rows.append({"spec": name, "paper_r2": np.nan, **r})
    return pd.DataFrame(rows)


def null_models(returns, n_draw=500, seed=42):
    """Author design: one fixed window 2019-01-02..2019-03-29, statistic
    = mean |pairwise corr| of that single block. Empirical vs
    volatility-only (independent Gaussian, column vols preserved) and
    time-shift (independent circular shifts 1..20d per column) nulls.
    Paper used 20 draws; we use 500 for stable means (labelled)."""
    block = returns.loc["2019-01-02":"2019-03-29"].dropna(axis=1)
    X = block.values.astype(float)
    rng = np.random.default_rng(seed)
    emp = window_metrics(X)["avg_abs_corr"]
    vol = X.std(axis=0, ddof=1)
    out = {"empirical": [emp]}
    for name in ("volatility_only", "time_shift", "correlation_only"):
        vals = []
        for _ in range(n_draw):
            if name == "volatility_only":
                Y = rng.normal(size=X.shape) * vol
            elif name == "time_shift":
                Y = np.column_stack([
                    np.roll(X[:, j], int(rng.integers(1, 21)))
                    for j in range(X.shape[1])])
            else:  # Gaussian with the empirical correlation matrix
                C = np.corrcoef(X, rowvar=False)
                ev, vec = np.linalg.eigh(C)
                Cpsd = vec @ np.diag(np.clip(ev, 1e-8, None)) @ vec.T
                Y = rng.multivariate_normal(np.zeros(X.shape[1]), Cpsd,
                                            size=X.shape[0])
            vals.append(window_metrics(Y)["avg_abs_corr"])
        out[name] = vals
    rows = [{"model": k, "mean_abs_corr": np.mean(v),
             "sd_across_draws": np.std(v), "n_draws": len(v),
             "window": "2019-01-02..2019-03-29", "n_days": len(block),
             "n_industries": X.shape[1]} for k, v in out.items()]
    # analytic benchmark: E|sample corr| under independence, T=60
    rows.append({"model": "analytic_independence_sqrt(2/(pi*(T-1)))",
                 "mean_abs_corr": np.sqrt(2 / (np.pi * (len(block) - 1))),
                 "sd_across_draws": np.nan, "n_draws": 0,
                 "window": "2019-01-02..2019-03-29", "n_days": len(block),
                 "n_industries": X.shape[1]})
    return pd.DataFrame(rows)


def ach_grid(n_assets=49, n_obs=60, n_rep=200, seed=7):
    """ACH one-factor model s_i = sqrt(rho) F + sqrt(1-rho) eps_i.
    Analytic population values for the equicorrelation matrix plus
    Monte Carlo of 60-day sample windows (the paper's design)."""
    rng = np.random.default_rng(seed)
    rows = []
    for rho in np.arange(0, 1.0001, 0.05):
        lam = np.concatenate([[1 + (n_assets - 1) * rho],
                              np.full(n_assets - 1, 1 - rho)])
        p = lam / lam.sum()
        pp = p[p > 0]
        analytic = {
            "rho": rho, "pc1_pop": p[0],
            "eff_rank_pop": np.exp(-np.sum(pp * np.log(pp))),
            "participation_pop": lam.sum() ** 2 / np.sum(lam ** 2),
            "mean_abs_corr_pop": rho,
        }
        sims = []
        for _ in range(n_rep):
            F = rng.normal(size=(n_obs, 1))
            eps = rng.normal(size=(n_obs, n_assets))
            S = np.sqrt(rho) * F + np.sqrt(1 - rho) * eps
            sims.append(window_metrics(S))
        sim = pd.DataFrame(sims).mean()
        rows.append({**analytic,
                     "avg_abs_corr_sim60": sim.avg_abs_corr,
                     "pc1_sim60": sim.pc1_share,
                     "eff_rank_sim60": sim.eff_rank,
                     "participation_sim60": sim.participation_ratio})
    return pd.DataFrame(rows)


def tradability(returns, dep, vix=None):
    """Causal de-risking rules on the equal-weight 49-industry portfolio
    (labelled ours; industry portfolios are not directly tradable, so
    costs are illustrative). Signal at close t, position for t+1.
    Thresholds are expanding quantiles known at t (min 504 days)."""
    port = returns.mean(axis=1) / 100.0
    d = dep.join(port.rename("port"), how="inner").dropna()
    d["realised_vol20"] = d.port.rolling(20).std() * np.sqrt(252)
    d = d.dropna()
    nxt = d.port.shift(-1)
    rules = {"buy_hold_EW49": pd.Series(1.0, index=d.index)}
    # vol target 15% using realised vol only
    rules["vol_target_15_realised"] = (0.15 / d.realised_vol20).clip(0, 1.5)
    # halve exposure when avg_abs_corr above its expanding 80th pctile
    thr = d.avg_abs_corr.expanding(504).quantile(0.8)
    rules["halve_when_corr_top_quintile"] = np.where(
        d.avg_abs_corr > thr, 0.5, 1.0)
    thr_e = d.eff_rank.expanding(504).quantile(0.2)
    rules["halve_when_effrank_bottom_quintile"] = np.where(
        d.eff_rank < thr_e, 0.5, 1.0)
    # non-topology state controls: halve on realised-vol / VIX quintile
    thr_v = d.realised_vol20.expanding(504).quantile(0.8)
    rules["halve_when_realised_vol_top_quintile"] = np.where(
        d.realised_vol20 > thr_v, 0.5, 1.0)
    if vix is not None:
        d["vix"] = vix.reindex(d.index)
        thr_x = d.vix.expanding(504).quantile(0.8)
        rules["halve_when_vix_top_quintile"] = np.where(
            d.vix > thr_x, 0.5, 1.0)
    # vol target scaled further by correlation state
    rules["vol_target_x_corr_state"] = rules["vol_target_15_realised"] * \
        np.where(d.avg_abs_corr > thr, 0.7, 1.0)
    rows, curves = [], {}
    for name, pos in rules.items():
        pos = pd.Series(pos, index=d.index).astype(float)
        valid = pos.notna() & nxt.notna() & thr.notna()
        p, r = pos[valid], nxt[valid]
        turn = p.diff().abs().fillna(p.iloc[0])
        for cost_bp in (0, 5, 10):
            net = p * r - turn * cost_bp / 1e4
            ann_ret = net.mean() * 252
            ann_vol = net.std() * np.sqrt(252)
            curve = (1 + net).cumprod()
            dd = (curve / curve.cummax() - 1).min()
            rows.append({"rule": name, "cost_bp_per_unit_turnover": cost_bp,
                         "ann_return": ann_ret, "ann_vol": ann_vol,
                         "sharpe": ann_ret / ann_vol, "max_drawdown": dd,
                         "avg_position": p.mean(),
                         "turnover_per_year": turn.mean() * 252,
                         "start": str(p.index.min().date()),
                         "end": str(p.index.max().date())})
            if cost_bp == 5:
                curves[name] = curve
    pd.DataFrame(curves).to_csv(os.path.join(RESULTS, "tradability_curves.csv"))
    return pd.DataFrame(rows)


def main():
    vw = load_industries("Average Value Weighted")
    ew = load_industries("Average Equal Weighted")
    vix = load_vix()
    log("industries VW", vw.shape, vw.index.min().date(), vw.index.max().date(),
        "| VIX", vix.index.min().date(), vix.index.max().date())

    roll_all = identification_grid(vw, ew)  # windows ending 2000-03..latest
    # paper sample: returns 2007..2024, warm-up inside the sample
    paper_dep = rolling_metrics(vw.loc["2007":"2024"], 60)
    ext_dep = rolling_metrics(vw.loc["2007":], 60)  # extension to latest
    log("paper windows", len(paper_dep), paper_dep.index.min().date(),
        paper_dep.index.max().date(), "| extension windows", len(ext_dep),
        ext_dep.index.max().date())

    s = summarise(paper_dep)
    comp = pd.DataFrame([{"quantity": k, "paper": PAPER[k], "ours": s[k],
                          "diff": s[k] - PAPER[k]} for k in PAPER])
    comp.to_csv(os.path.join(RESULTS, "summary_vs_paper.csv"), index=False)
    log("summary vs paper:\n", comp.round(6).to_string())

    ext_dep.join(vix.rename("vix"), how="left").to_csv(
        os.path.join(RESULTS, "rolling_dependence_2007_latest.csv"))

    # events: full offset path + paper before/after location
    ev_rows = []
    for name, date in EVENTS.items():
        loc = paper_dep.index.searchsorted(pd.Timestamp(date))
        for off in range(-30, 31):
            j = loc + off
            if 0 <= j < len(paper_dep):
                ev_rows.append({"event": name, "event_date": date,
                                "offset": off,
                                "date": paper_dep.index[j].date(),
                                "eff_rank": paper_dep.eff_rank.iloc[j],
                                "avg_abs_corr": paper_dep.avg_abs_corr.iloc[j]})
    ev = pd.DataFrame(ev_rows)
    ev.to_csv(os.path.join(RESULTS, "events.csv"), index=False)
    for name, (before, after) in PAPER_EVENTS.items():
        sub = ev[ev.event == name]
        b = sub[sub.offset == -30].eff_rank.iloc[0]
        match = sub.iloc[(sub.eff_rank - after).abs().argsort()[:1]]
        log(f"event {name}: paper {before}->{after}; ours -30d {b:.2f}, "
            f"closest to paper-after at offset {int(match.offset.iloc[0])} "
            f"({match.eff_rank.iloc[0]:.2f})")

    ll_paper = lead_lag(paper_dep.eff_rank, vix)
    ll_paper.to_csv(os.path.join(RESULTS, "leadlag_paper_sample.csv"))
    ll_ext = lead_lag(ext_dep.eff_rank, vix)
    ll_ext.to_csv(os.path.join(RESULTS, "leadlag_extension.csv"))
    for lab, ll in (("paper sample", ll_paper), ("extension", ll_ext)):
        for col in ("corr_paper_def", "corr_author_code"):
            t = ll[col].idxmin()
            log(f"lead-lag {lab} {col}: min {ll[col].min():.4f} at tau={t} "
                f"(n={int(ll['n_' + col.split('_',1)[1]].loc[t])}); "
                f"tau=0 {ll[col].loc[0]:.4f}")

    nulls = null_models(vw.loc["2007":"2024"])
    nulls.to_csv(os.path.join(RESULTS, "null_models.csv"), index=False)
    log("nulls:\n", nulls.round(4).to_string())

    oos = oos_specs(paper_dep, vix, vw.loc["2007":"2024"])
    oos.to_csv(os.path.join(RESULTS, "oos_vix.csv"), index=False)
    log("oos:\n", oos.round(4).to_string())

    ach = ach_grid()
    ach.to_csv(os.path.join(RESULTS, "ach_grid.csv"), index=False)
    log("ach grid done")

    # extension: yearly means (windows by end date)
    yearly = ext_dep.groupby(ext_dep.index.year).agg(
        n_windows=("eff_rank", "size"), avg_abs_corr=("avg_abs_corr", "mean"),
        pc1_share=("pc1_share", "mean"), eff_rank=("eff_rank", "mean"),
        participation_ratio=("participation_ratio", "mean"))
    yearly.to_csv(os.path.join(RESULTS, "yearly_extension.csv"))
    log("yearly:\n", yearly.round(3).to_string())

    # diversification arithmetic + crisis-conditional forward vol
    d = ext_dep.join(vix.rename("vix"), how="inner").dropna()
    port = vw.loc["2007":].mean(axis=1) / 100
    d["fwd_vol20"] = port.rolling(20).std().shift(-20).reindex(d.index) * np.sqrt(252)
    d["fwd_ret20"] = port.rolling(20).sum().shift(-20).reindex(d.index)
    d = d.dropna()
    d["eff_tercile"] = pd.qcut(d.eff_rank, 3, labels=["low", "mid", "high"])
    div = d.groupby("eff_tercile", observed=True).agg(
        n=("eff_rank", "size"), eff_rank=("eff_rank", "mean"),
        avg_abs_corr=("avg_abs_corr", "mean"), mean_corr=("mean_corr", "mean"),
        vix=("vix", "mean"), fwd_vol20=("fwd_vol20", "mean"),
        fwd_ret20=("fwd_ret20", "mean"))
    # variance ratio of EW portfolio to average industry variance implied
    # by mean correlation: (1+(N-1)*mean_corr)/N ; effective bets = 1/ratio
    div["implied_var_ratio"] = (1 + 48 * div.mean_corr) / 49
    div["implied_effective_bets"] = 1 / div.implied_var_ratio
    div.to_csv(os.path.join(RESULTS, "diversification_by_effrank_tercile.csv"))
    log("diversification:\n", div.round(4).to_string())

    trad = tradability(vw.loc["2007":], ext_dep, vix)
    trad.to_csv(os.path.join(RESULTS, "tradability.csv"), index=False)
    log("tradability:\n", trad.round(4).to_string())

    meta = {"french_last_date": str(vw.index.max().date()),
            "vix_last_date": str(vix.index.max().date()),
            "paper_windows": len(paper_dep),
            "paper_first_window_end": str(paper_dep.index.min().date()),
            "paper_last_window_end": str(paper_dep.index.max().date()),
            "extension_windows": len(ext_dep),
            "extension_last_window_end": str(ext_dep.index.max().date())}
    json.dump(meta, open(os.path.join(RESULTS, "meta.json"), "w"), indent=2)
    log("meta", meta)


if __name__ == "__main__":
    main()
