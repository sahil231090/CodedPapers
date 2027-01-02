"""Paper 19 empirical arm, LABELLED ANALOGUE (not the paper's empirical study).

Paper (Ding, Giesecke, Pan & Pelger, SSRN 7831418): GPT-4o (cutoff Oct 2023)
agent registers M=50 machine-generated predictors at boundary 31 Oct 2023;
confirmation 1 Nov 2023-30 Dec 2025, 542 trading days; score = daily rank
correlation; closed e-BH discovery list 46/50, e-Holm strict list 18/50,
union of daily strict lists 33/50 at alpha=0.10 (five-sigma scale); in-sample
all 50 pass hurdles/BH/BY/Holm, min t=4.9; fresh-data classical ablation
BH 47, BY 41, Holm 36-38, Romano-Wolf 44; deliberate leakage raises the
strict share from 48% (size-matched random subfamilies of the main run) to 71%.

Analogue here (free public data only): the 153 JKP (Jensen-Kelly-Pedersen,
jkpfactors.com, CC BY-NC, attribution; raw data not redistributed, data/ is
gitignored) US equal-weighted long-short factor daily returns, signs as
published (direction-adjusted in the source file). "Search" = rank all 153 by
in-sample t of the daily return over 2010-01-01..2023-10-31 and register the
top 50 with their published sign (no sign flipping: selection is on the signed
t, so every registered factor had a positive search-period mean). Confirmation
= 2023-11-01..2025-12-31 (543 trading days in JKP; the paper ends 30 Dec 2025
at 542 days, and the 30-Dec reading is also reported). Score = the daily
factor return itself. Five-sigma scale x = clip(ret/(5*sd_pre), -1, 1) with
sd_pre from the search period; natural scale x = clip(ret, -1, 1).
Evidence accounts use the paper's registered betting rule, eq. (10):
  h_t = M/(alpha*(k_t+1)), alpha=0.10, k_t = # accounts that have reached
        their target so far; b = [log h_t - log E]+; n_t = origins remaining;
  lambda = 1{mu_hat>0} * min(0.9, sqrt(2b/(n_t*(q_hat+1e-4))));
mu_hat, q_hat combine confirmation scores observed so far with a prior of
weight 4 observations set from the search-period scores (mean / second moment
of the scaled score). Once an account reaches its target it continues with
the growth stake min(0.9, [mu_hat/q_hat]+) ("continuing accounts").
Lists: closed e-BH (discovery, FDR) and e-Holm eq. (9) (strict, FWER) at
alpha = 0.10 (1% and 5% readings also tabulated), read at the end of the
window, plus the union of the daily strict lists.
Also: in-sample hurdles t>3 / t>3.79 and BH/BY/Holm on search data; fresh-data
classical ablation (one-sided t, BH/BY/Holm at 10%) on confirmation data;
leakage analogue (register the top 50 by CONFIRMATION-period t -- a deliberate
boundary violation -- keeping scale/prior pre-boundary, so only selection
leaks); all-153 family sensitivity (M=153 in the target and the lists).

Caveats (why this is an analogue, not a replication): JKP factors are known,
published anomalies, not agent-generated candidates; the score is a portfolio
return, not a rank correlation (so the natural scale is tiny -- daily sd of a
few bp -- and its accounts can barely move, unlike the paper's); the boundary
is a calendar date, not an LLM training cutoff for these factors (the factors
were published/known before and after it; only the selection rule here is
kept pre-boundary); EW long-short returns are gross, trading costs ignored;
selection on 2010-2023 t is a single deterministic "search", nothing like the
paper's adaptive agent search over thousands of formulas.

Downloads the JKP zip itself on a clean machine; caches the pivoted panel in
data/. Progress is logged with timestamps.
"""
import io
import json
import os
import time
import urllib.parse
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")
for d in (DATA, RESULTS, FIGURES):
    os.makedirs(d, exist_ok=True)

JKP_FILE = "[usa]_[all_factors]_[daily]_[ew].zip"
SEARCH = ("2010-01-01", "2023-10-31")
CONFIRM = ("2023-11-01", "2025-12-31")
ALPHA = 0.10
CAP, PRIOR_W, EPS = 0.9, 4.0, 1e-4
LEVELS = (0.01, 0.05, 0.10)


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def load_panel():
    """Download (cached) and pivot the JKP daily EW factor zip to date x name."""
    cache = os.path.join(DATA, "jkp_panel_factors_daily.pkl")
    if os.path.exists(cache):
        log("cache hit panel")
        return pd.read_pickle(cache)
    path = os.path.join(DATA, f"jkp_{JKP_FILE}")
    if not os.path.exists(path):
        url = "https://data.jkpfactors.com/public/" + urllib.parse.quote(JKP_FILE)
        log("downloading", url)
        urllib.request.urlretrieve(url, path)
    with zipfile.ZipFile(path) as z:
        with z.open(z.namelist()[0]) as f:
            df = pd.read_csv(f, usecols=["name", "date", "ret"],
                             parse_dates=["date"])
    panel = df.pivot(index="date", columns="name", values="ret").sort_index()
    panel.to_pickle(cache)
    log("panel", panel.shape, panel.index.min(), panel.index.max())
    return panel


# ---------------------------------------------------------------- statistics
def tstats(block):
    """Per-column n, mean, sd (ddof=1), t of mean, one-sided p (mean > 0)."""
    n = block.count()
    mean, sd = block.mean(), block.std(ddof=1)
    t = mean / (sd / np.sqrt(n))
    p = pd.Series(stats.t.sf(t, df=n - 1), index=block.columns)
    return pd.DataFrame({"n": n, "mean": mean, "sd": sd, "t": t, "p": p})


def bh_reject(p, alpha, by=False):
    """BH (or BY with harmonic factor) rejection set at level alpha."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    crit = alpha * np.arange(1, m + 1) / m
    if by:
        crit = crit / np.sum(1.0 / np.arange(1, m + 1))
    ok = p[order] <= crit
    k = int(np.max(np.nonzero(ok)[0]) + 1) if ok.any() else 0
    return set(order[:k].tolist())


def holm_reject(p, alpha):
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    k = 0
    for i, idx in enumerate(order):
        if p[idx] <= alpha / (m - i):
            k = i + 1
        else:
            break
    return set(order[:k].tolist())


def e_holm(E, alpha):
    """Paper eq. (9): bar = 1/alpha + sum of shortfalls below 1/alpha."""
    E = np.asarray(E, dtype=float)
    bar = 1.0 / alpha + np.sum(np.maximum(1.0 / alpha - E, 0.0))
    return set(np.nonzero(E >= bar)[0].tolist()), float(bar)


def closed_ebh(E, alpha):
    """Largest k such that the top-k list passes every closure check (8):
    for every nonempty J, mean_J(E) >= |L cap J| / (alpha*|L|).
    For |L cap J|=a, |J\\L|=b the worst J takes the a smallest accounts in L
    and the b smallest outside L, so checking the (a,b) grid of prefix sums
    of the smallest accounts is exact."""
    E = np.asarray(E, dtype=float)
    m = len(E)
    order = np.argsort(-E)
    e = E[order]
    best = 0
    for k in range(1, m + 1):
        pref_l = np.concatenate([[0.0], np.cumsum(e[k - 1::-1])])       # a=0..k
        pref_o = np.concatenate([[0.0], np.cumsum(e[:k - 1:-1])]) if k < m \
            else np.array([0.0])                                        # b=0..m-k
        a = np.arange(1, k + 1)[:, None]
        b = np.arange(0, m - k + 1)[None, :]
        mean_j = (pref_l[1:, None] + pref_o[None, :]) / (a + b)
        if np.all(mean_j >= a / (alpha * k)):
            best = k
    return set(order[:best].tolist()), best


# ------------------------------------------------------------------ accounts
def run_accounts(X, mu0, q0):
    """Continuing evidence accounts, eq. (10). X: (T, M) scores in [-1, 1];
    mu0, q0: pre-boundary prior mean / second moment per candidate."""
    T, M = X.shape
    E = np.ones(M)
    path = np.empty((T + 1, M))
    path[0] = E
    reached = np.zeros(M, dtype=bool)
    sum_x = np.zeros(M)
    sum_x2 = np.zeros(M)
    lam_sum = np.zeros(M)
    for t in range(T):
        # cascade: accounts at/above the (falling) target count as reached
        while True:
            h = M / (ALPHA * (reached.sum() + 1))
            newly = (~reached) & (E >= h)
            if not newly.any():
                break
            reached |= newly
        h = M / (ALPHA * (reached.sum() + 1))
        mu_hat = (PRIOR_W * mu0 + sum_x) / (PRIOR_W + t)
        q_hat = (PRIOR_W * q0 + sum_x2) / (PRIOR_W + t)
        b = np.maximum(np.log(h) - np.log(E), 0.0)
        lam_target = np.where(mu_hat > 0,
                              np.minimum(CAP, np.sqrt(2 * b / ((T - t) * (q_hat + EPS)))),
                              0.0)
        lam_growth = np.minimum(CAP, np.maximum(mu_hat, 0.0) / np.maximum(q_hat, 1e-12))
        lam = np.where(reached, lam_growth, lam_target)
        lam_sum += lam
        x = X[t]
        E = E * (1.0 + lam * x)
        sum_x += x
        sum_x2 += x * x
        reached |= E >= h
        path[t + 1] = E
    return path, lam_sum / T, reached


def daily_lists(path, dates, with_discovery=True):
    """Discovery/strict counts per day at ALPHA; union of daily strict lists."""
    rows, union_strict, first_strict = [], set(), {}
    for i, date in enumerate(dates):
        E = path[i + 1]
        strict, bar = e_holm(E, ALPHA)
        for j in strict:
            if j not in first_strict:
                first_strict[j] = date
        union_strict |= strict
        disc_k = closed_ebh(E, ALPHA)[1] if with_discovery else np.nan
        rows.append({"date": date, "discovery_n": disc_k,
                     "strict_n": len(strict), "strict_union_n": len(union_strict),
                     "e_holm_bar": bar, "median_account": float(np.median(E)),
                     "max_account": float(np.max(E))})
    return pd.DataFrame(rows), union_strict, first_strict


def end_lists(E):
    out = {}
    for lev in LEVELS:
        disc, k = closed_ebh(E, lev)
        strict, bar = e_holm(E, lev)
        out[lev] = {"discovery": disc, "discovery_n": k,
                    "strict": strict, "strict_n": len(strict), "bar": bar}
    return out


# ---------------------------------------------------------------------- main
def main():
    panel = load_panel()
    search = panel.loc[SEARCH[0]:SEARCH[1]]
    confirm = panel.loc[CONFIRM[0]:CONFIRM[1]]
    log("search", search.shape, search.index.min().date(), search.index.max().date(),
        "| confirm", confirm.shape, confirm.index.min().date(),
        confirm.index.max().date(), "| factors", panel.shape[1],
        "| missing search/confirm", int(search.isna().sum().sum()),
        int(confirm.isna().sum().sum()))
    assert search.notna().all().all() and confirm.notna().all().all()

    s_search, s_confirm = tstats(search), tstats(confirm)
    honest = s_search["t"].sort_values(ascending=False).head(50).index.tolist()
    leaked = s_confirm["t"].sort_values(ascending=False).head(50).index.tolist()
    allf = panel.columns.tolist()
    families = {"honest50": honest, "leaked50": leaked, "all153": allf}
    log("honest50 search t range %.2f..%.2f | overlap leaked/honest %d"
        % (s_search.loc[honest, "t"].min(), s_search.loc[honest, "t"].max(),
           len(set(honest) & set(leaked))))

    # scores per scale, all 153 columns; prior moments from search scores
    sd_pre = s_search["sd"]
    scores = {}
    for scale in ("five_sigma", "natural"):
        if scale == "five_sigma":
            raw_c = confirm / (5 * sd_pre)
            raw_s = search / (5 * sd_pre)
        else:
            raw_c, raw_s = confirm, search
        scores[scale] = {
            "confirm": raw_c.clip(-1, 1),
            "clip_frac_confirm": float((raw_c.abs() > 1).mean().mean()),
            "mu0": raw_s.clip(-1, 1).mean(),
            "q0": (raw_s.clip(-1, 1) ** 2).mean(),
        }
        log(scale, "clip frac confirm %.2e" % scores[scale]["clip_frac_confirm"])

    summary, classical, daily_all = [], [], []
    cand_frames, paths = {}, {}
    for fam, names in families.items():
        # classical: in-sample (search) and ablation (confirm), alpha=0.10
        for period, st in (("search", s_search), ("confirm", s_confirm)):
            p = st.loc[names, "p"].values
            t = st.loc[names, "t"].values
            procs = {"hurdle_t_gt_3": set(np.nonzero(t > 3)[0]),
                     "hurdle_t_gt_3.79": set(np.nonzero(t > 3.79)[0]),
                     "BH": bh_reject(p, ALPHA), "BY": bh_reject(p, ALPHA, by=True),
                     "Holm": holm_reject(p, ALPHA)}
            for proc, rej in procs.items():
                classical.append({"family": fam, "period": period, "procedure": proc,
                                  "level": ALPHA, "count": len(rej),
                                  "share": len(rej) / len(names),
                                  "members": ";".join(names[i] for i in sorted(rej))})
        for scale in ("five_sigma", "natural"):
            X = scores[scale]["confirm"][names].values
            mu0 = scores[scale]["mu0"][names].values
            q0 = scores[scale]["q0"][names].values
            path, lam_mean, reached = run_accounts(X, mu0, q0)
            paths[(fam, scale)] = path
            log(fam, scale, "accounts done; end median %.3g max %.3g reached %d"
                % (np.median(path[-1]), path[-1].max(), reached.sum()))
            ends = end_lists(path[-1])
            # daily lists: discovery exact for M=50; for M=153 strict daily +
            # discovery at end only (closed check is O(M^3) per day)
            daily, union_strict, first_strict = daily_lists(
                path, confirm.index, with_discovery=(len(names) <= 50))
            daily.insert(0, "scale", scale)
            daily.insert(0, "family", fam)
            daily_all.append(daily)
            # reading one day earlier (30 Dec 2025, paper's 542nd day)
            ends_542 = end_lists(path[-2]) if len(confirm) > 542 else None
            for lev in LEVELS:
                e = ends[lev]
                summary.append({"family": fam, "scale": scale, "level": lev,
                                "discovery_n": e["discovery_n"],
                                "strict_n": e["strict_n"],
                                "strict_union_n": len(union_strict) if lev == ALPHA else np.nan,
                                "e_holm_bar": e["bar"],
                                "discovery_members": ";".join(names[i] for i in sorted(e["discovery"])),
                                "strict_members": ";".join(names[i] for i in sorted(e["strict"]))})
            if ends_542 is not None:
                summary.append({"family": fam, "scale": scale, "level": ALPHA,
                                "discovery_n": ends_542[ALPHA]["discovery_n"],
                                "strict_n": ends_542[ALPHA]["strict_n"],
                                "strict_union_n": np.nan,
                                "e_holm_bar": ends_542[ALPHA]["bar"],
                                "discovery_members": "READ_AT_2025-12-30_542d",
                                "strict_members": ""})
            if scale == "five_sigma":
                e10 = ends[ALPHA]
                cand_frames[fam] = pd.DataFrame({
                    "factor": names,
                    "search_t": s_search.loc[names, "t"].values,
                    "search_mean_bp": 1e4 * s_search.loc[names, "mean"].values,
                    "search_sd_bp": 1e4 * s_search.loc[names, "sd"].values,
                    "search_ann_sharpe": (s_search.loc[names, "mean"]
                                          / s_search.loc[names, "sd"] * np.sqrt(252)).values,
                    "confirm_t": s_confirm.loc[names, "t"].values,
                    "confirm_mean_bp": 1e4 * s_confirm.loc[names, "mean"].values,
                    "confirm_ann_sharpe": (s_confirm.loc[names, "mean"]
                                           / s_confirm.loc[names, "sd"] * np.sqrt(252)).values,
                    "account_end_five_sigma": path[-1],
                    "account_end_natural": np.nan,  # filled below
                    "mean_stake_five_sigma": lam_mean,
                    "reached_target": reached,
                    "in_discovery_10pct": [i in e10["discovery"] for i in range(len(names))],
                    "in_strict_10pct": [i in e10["strict"] for i in range(len(names))],
                    "in_strict_union": [i in union_strict for i in range(len(names))],
                    "first_strict_date": [str(first_strict[i].date()) if i in first_strict else ""
                                          for i in range(len(names))],
                })
    # fill natural-scale end accounts into candidate frames
    for fam, names in families.items():
        cand_frames[fam]["account_end_natural"] = paths[(fam, "natural")][-1]

    summary_df = pd.DataFrame(summary)
    classical_df = pd.DataFrame(classical)
    daily_df = pd.concat(daily_all, ignore_index=True)
    summary_df.to_csv(os.path.join(RESULTS, "empirical_summary.csv"), index=False)
    classical_df.to_csv(os.path.join(RESULTS, "empirical_classical.csv"), index=False)
    daily_df.to_csv(os.path.join(RESULTS, "empirical_daily_lists.csv"), index=False)
    cand_frames["honest50"].to_csv(os.path.join(RESULTS, "empirical_candidates.csv"), index=False)
    cand_frames["leaked50"].to_csv(os.path.join(RESULTS, "empirical_leaked50.csv"), index=False)
    cand_frames["all153"].to_csv(os.path.join(RESULTS, "empirical_all153.csv"), index=False)
    acct = pd.DataFrame(paths[("honest50", "five_sigma")][1:],
                        index=confirm.index, columns=honest)
    acct.index.name = "date"
    acct.to_csv(os.path.join(RESULTS, "empirical_accounts_path.csv"))
    log("wrote csvs")

    # diagnostics
    corr = confirm[honest].corr().values
    mean_pair_corr = float(corr[np.triu_indices(50, 1)].mean())
    meta = {
        "search_days": int(len(search)), "confirm_days": int(len(confirm)),
        "confirm_start": str(confirm.index.min().date()),
        "confirm_end": str(confirm.index.max().date()),
        "honest50_search_t_min": float(s_search.loc[honest, "t"].min()),
        "honest50_search_t_max": float(s_search.loc[honest, "t"].max()),
        "honest50_confirm_t_median": float(s_confirm.loc[honest, "t"].median()),
        "honest50_confirm_t_max": float(s_confirm.loc[honest, "t"].max()),
        "honest50_confirm_positive_mean": int((s_confirm.loc[honest, "mean"] > 0).sum()),
        "honest50_mean_pairwise_corr_confirm": mean_pair_corr,
        "clip_frac_five_sigma_confirm": scores["five_sigma"]["clip_frac_confirm"],
        "overlap_honest_leaked": len(set(honest) & set(leaked)),
        "leaked50_confirm_t_min": float(s_confirm.loc[leaked, "t"].min()),
        "leaked50_confirm_t_max": float(s_confirm.loc[leaked, "t"].max()),
    }
    with open(os.path.join(RESULTS, "empirical_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    log("meta", meta)

    make_figure(paths, honest, confirm.index, daily_df, cand_frames["honest50"])
    write_results_md(summary_df, classical_df, cand_frames, meta, daily_df)
    log("done")


def make_figure(paths, honest, dates, daily_df, cand):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path = paths[("honest50", "five_sigma")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2),
                             gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    for i, name in enumerate(honest):
        if cand["in_strict_10pct"].iloc[i]:
            c, lw, z = "#145a32", 1.6, 3
        elif cand["in_discovery_10pct"].iloc[i]:
            c, lw, z = "#2471a3", 1.2, 2
        else:
            c, lw, z = "#b0b0b0", 0.7, 1
        ax.plot(dates, np.maximum(path[1:, i], 1e-6), color=c, lw=lw, zorder=z)
    ax.set_yscale("log")
    ax.axhline(500, color="#c0392b", ls="--", lw=1)
    ax.axhline(10, color="#7d3c98", ls=":", lw=1)
    ax.text(dates[5], 620, "sufficient target M/alpha = 500", fontsize=8, color="#c0392b")
    ax.text(dates[5], 12, "1/alpha = 10", fontsize=8, color="#7d3c98")
    ax.set_ylabel("evidence account (log scale)")
    ax.set_title("Honest top-50 JKP factors, five-sigma accounts\n"
                 "green = strict list, blue = discovery only, grey = not certified")
    ax2 = axes[1]
    d = daily_df[(daily_df.family == "honest50") & (daily_df.scale == "five_sigma")]
    ax2.plot(d.date, d.discovery_n, label="discovery (closed e-BH)", color="#2471a3")
    ax2.plot(d.date, d.strict_n, label="strict (e-Holm)", color="#145a32")
    ax2.plot(d.date, d.strict_union_n, label="strict, union so far", color="#145a32", ls="--")
    dl = daily_df[(daily_df.family == "leaked50") & (daily_df.scale == "five_sigma")]
    ax2.plot(dl.date, dl.strict_n, label="strict, leaked selection", color="#c0392b")
    ax2.set_ylabel("candidates certified")
    ax2.set_ylim(-1, 52)
    ax2.legend(fontsize=8)
    ax2.set_title("Daily lists at alpha = 0.10\n(all zero on every day)")
    ax2.tick_params(axis="x", labelrotation=30)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "empirical_accounts.png"), dpi=180)
    log("figure written")


def _get(df, **kw):
    sel = df
    for k, v in kw.items():
        sel = sel[sel[k] == v]
    return sel.iloc[0]


def write_results_md(summary, classical, cand, meta, daily):
    def S(fam, scale, lev=0.10):
        r = summary[(summary.family == fam) & (summary.scale == scale)
                    & (summary.level == lev)
                    & (summary.discovery_members != "READ_AT_2025-12-30_542d")].iloc[0]
        return r

    def C(fam, period, proc):
        return int(_get(classical, family=fam, period=period, procedure=proc)["count"])

    h5, hn = S("honest50", "five_sigma"), S("honest50", "natural")
    l5 = S("leaked50", "five_sigma")
    a5, an = S("all153", "five_sigma"), S("all153", "natural")
    h5_542 = summary[(summary.family == "honest50") & (summary.scale == "five_sigma")
                     & (summary.discovery_members == "READ_AT_2025-12-30_542d")].iloc[0]
    hc = cand["honest50"]
    med_acct = float(hc.account_end_five_sigma.median())
    n_gt10 = int((hc.account_end_five_sigma > 10).sum())
    strict_names = hc.loc[hc.in_strict_10pct, "factor"].tolist()
    disc_names = hc.loc[hc.in_discovery_10pct, "factor"].tolist()
    top_acct = hc.sort_values("account_end_five_sigma", ascending=False).head(5)

    lines = []
    A = lines.append
    A("# Empirical arm — labelled JKP analogue (fragment)")
    A("")
    A("**Not the paper's empirical study.** Paper: GPT-4o agent registers 50 "
      "machine-generated predictors at the 31 Oct 2023 boundary, scored by daily "
      "rank correlation over 542 days to 30 Dec 2025. Analogue: top 50 of the "
      "153 JKP US EW long-short factors by signed in-sample t over "
      f"2010-01-01..2023-10-31 ({meta['search_days']} trading days; published "
      "sign kept, no flipping), scored by the daily factor return itself over "
      f"{meta['confirm_start']}..{meta['confirm_end']} "
      f"({meta['confirm_days']} trading days; paper ends one day earlier). "
      "Same eq. (10) betting rule (cap 0.9, prior weight 4, eps 1e-4, target "
      "M/(0.1(k+1)), continuing accounts), closed e-BH / e-Holm lists at "
      "alpha=0.10, five-sigma scale primary, natural scale second. "
      "Script: `empirical.py` (downloads JKP itself); tables in `results/empirical_*.csv`; "
      "figure `figures/empirical_accounts.png`.")
    A("")
    A("## Headline vs paper (alpha = 0.10, five-sigma scale unless stated)")
    A("")
    A("| quantity | paper (of 50) | analogue honest50 |")
    A("|---|---:|---:|")
    A(f"| discovery list, end (closed e-BH) | 46 | {int(h5.discovery_n)} |")
    A(f"| strict list, end (e-Holm) | 18 | {int(h5.strict_n)} |")
    A(f"| strict list, union over days | 33 | {int(h5.strict_union_n)} |")
    A(f"| discovery / strict, natural scale | 49 / 16 | {int(hn.discovery_n)} / {int(hn.strict_n)} |")
    A(f"| strict union, natural scale | 21 | {int(hn.strict_union_n)} |")
    A(f"| discovery / strict at 5% | 43 / 11 | {int(S('honest50','five_sigma',0.05).discovery_n)} / {int(S('honest50','five_sigma',0.05).strict_n)} |")
    A(f"| discovery / strict at 1% | 18 / 4 | {int(S('honest50','five_sigma',0.01).discovery_n)} / {int(S('honest50','five_sigma',0.01).strict_n)} |")
    A(f"| read at 30 Dec 2025 (542d, as paper) discovery / strict | 46 / 18 | {int(h5_542.discovery_n)} / {int(h5_542.strict_n)} |")
    A(f"| in-sample min t of registered 50 | 4.9 | {meta['honest50_search_t_min']:.2f} (max {meta['honest50_search_t_max']:.2f}) |")
    A(f"| in-sample hurdle t>3 / t>3.79 | 50 / 50 | {C('honest50','search','hurdle_t_gt_3')} / {C('honest50','search','hurdle_t_gt_3.79')} |")
    A(f"| in-sample BH / BY / Holm | 50 / 50 / 50 | {C('honest50','search','BH')} / {C('honest50','search','BY')} / {C('honest50','search','Holm')} |")
    A(f"| ablation fresh t BH / BY / Holm | 47 / 41 / 36-38 (RW 44, not run) | {C('honest50','confirm','BH')} / {C('honest50','confirm','BY')} / {C('honest50','confirm','Holm')} |")
    A(f"| median end account; accounts > 10 | 47; 35 | {med_acct:.3g}; {n_gt10} |")
    A(f"| positive confirmation mean | — | {meta['honest50_confirm_positive_mean']}/50 |")
    A(f"| confirmation t median / max | — | {meta['honest50_confirm_t_median']:.2f} / {meta['honest50_confirm_t_max']:.2f} |")
    A(f"| mean pairwise score corr. (confirm) | 0.50 | {meta['honest50_mean_pairwise_corr_confirm']:.2f} (returns) |")
    A("")
    A(f"Strict list (honest50, five-sigma): {strict_names if strict_names else 'empty'}. "
      f"Discovery list: {disc_names if disc_names else 'empty'}. "
      f"e-Holm bar at end: {h5.e_holm_bar:.3g} (paper eq. 9; 1/alpha=10 plus shortfalls). "
      "Largest end accounts: " + ", ".join(
          f"{r.factor} {r.account_end_five_sigma:.3g} (confirm t {r.confirm_t:.2f})"
          for r in top_acct.itertuples()) + ".")
    A("")
    A("## Leakage analogue (deliberate boundary violation)")
    A("")
    A(f"Register instead the top 50 by confirmation-period t (t range "
      f"{meta['leaked50_confirm_t_min']:.2f}..{meta['leaked50_confirm_t_max']:.2f}; "
      f"{meta['overlap_honest_leaked']}/50 overlap with the honest list), keeping "
      "scale and prior pre-boundary so only selection leaks. Five-sigma lists: "
      f"discovery {int(l5.discovery_n)}/50, strict {int(l5.strict_n)}/50 "
      f"({l5.strict_n/50:.0%} vs honest {h5.strict_n/50:.0%}), strict union "
      f"{int(l5.strict_union_n)}/50. Paper: leaked prompts raise the strict share "
      "from 48% (size-matched random subfamilies of its main run; its headline "
      "strict share is 18/50=36%) to 71%. Classical ablation on the leaked list "
      f"(for scale): BH {C('leaked50','confirm','BH')}, BY {C('leaked50','confirm','BY')}, "
      f"Holm {C('leaked50','confirm','Holm')} of 50.")
    A("")
    A("## All-153 family sensitivity (M=153)")
    A("")
    A(f"Registering all 153 JKP factors (no selection): five-sigma discovery "
      f"{int(a5.discovery_n)}/153, strict {int(a5.strict_n)}/153, strict union "
      f"{int(a5.strict_union_n)}/153; natural discovery {int(an.discovery_n)}/153, "
      f"strict {int(an.strict_n)}/153. Classical fresh-t on all 153: BH "
      f"{C('all153','confirm','BH')}, BY {C('all153','confirm','BY')}, Holm "
      f"{C('all153','confirm','Holm')}; in-sample (search) BH {C('all153','search','BH')}, "
      f"BY {C('all153','search','BY')}, hurdle t>3 {C('all153','search','hurdle_t_gt_3')} of 153. "
      "(Daily closed-e-BH counts are not tabulated for M=153; end-of-window "
      "discovery and daily strict/union are.)")
    A("")
    A("## Reading / caveats")
    A("")
    A("- The analogue certifies far less than the paper, and the gap is in the "
      "signals, not the procedure: the honest top-50's confirmation t has median "
      f"{meta['honest50_confirm_t_median']:.2f} and max {meta['honest50_confirm_t_max']:.2f} "
      f"over {meta['confirm_days']} days, only {meta['honest50_confirm_positive_mean']}/50 "
      "keep a positive mean, and their search t (max "
      f"{meta['honest50_search_t_max']:.2f}, min {meta['honest50_search_t_min']:.2f}) is "
      "already far below the paper's registered family (min 4.9). Known published "
      "factors selected on 2010-2023 largely did not repeat in 2023-2025; the "
      "paper's candidates, by contrast, kept an annualised IR around 2.")
    A(f"- Eq. (10) stakes are large relative to these signals: median mean stake "
      f"{hc.mean_stake_five_sigma.median():.2f} (aiming at the 500 target), versus a "
      f"Kelly stake of roughly {hc.search_ann_sharpe.median()/np.sqrt(252)/0.2:.2f} at the "
      f"median search Sharpe ({hc.search_ann_sharpe.median():.2f} annualised; scaled "
      "sd 0.2). Variance drag therefore drives the median account to "
      f"{med_acct:.3g} even though {meta['honest50_confirm_positive_mean']}/50 means stay "
      "positive, and the sign gate freezes losers once their estimated mean turns "
      "negative. The rule is built for IR~2 scores; on Sharpe~0.5-0.8 factors it "
      "overbets by design. Even the leaked family certifies nothing: its best "
      "confirmation t is only "
      f"{meta['leaked50_confirm_t_max']:.2f} and the e-Holm bar sits near "
      f"{l5.e_holm_bar:.0f} because almost every account is far below 10.")
    A("- Natural scale is not comparable: the paper's natural score is a rank "
      "correlation (daily sd ~6%), ours is a return (daily sd a few bp), so even "
      "at the 0.9 stake cap the natural accounts move by ~0.9 x return per day "
      "and can certify almost nothing by construction. Five-sigma is the "
      "comparable scale.")
    A("- JKP factors are known/published, not agent-generated; returns are not "
      "rank-correlation scores; EW long-short returns are gross (costs ignored, "
      "and a certificate is not a trading claim); the boundary is a calendar "
      "date, not an LLM cutoff for these factors -- the only thing kept "
      "pre-boundary is this selection rule, its scale and its prior. The leaked "
      "run shows what selection on the confirmation window alone does to the "
      "same machinery.")
    A(f"- Five-sigma clipping binds on {meta['clip_frac_five_sigma_confirm']:.1%} of "
      "confirmation factor-days (paper: <0.01% for its scores).")
    A("")
    with open(os.path.join(HERE, "RESULTS_empirical.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    log("RESULTS_empirical.md written")


if __name__ == "__main__":
    main()
