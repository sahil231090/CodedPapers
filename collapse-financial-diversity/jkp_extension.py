"""Extension (ours): Collapse geometry on JKP factor portfolios.

JKP = Jensen, Kelly & Pedersen global factor data (jkpfactors.com,
CC BY-NC, attribution; raw data not redistributed -- data/ is
gitignored). US equal-weighted long-short factor returns, daily
(153 factors) and monthly, plus daily theme portfolios. Signs are
as published (direction-adjusted in the source file).

Same metrics as analysis.py: rolling-window mean |corr|, PC1 share,
entropy effective rank, participation ratio. Headline: daily,
60-trading-day windows, return sample 2007-2024 (paper sample) and
extension to latest. Caveat: N=153 factors > T=60 observations, so
the sample correlation matrix is singular (rank <= 59) and geometry
levels are not directly comparable to FF49 (N=49 < 60); 252-day
windows, theme portfolios (N=13) and monthly 60-month windows are
reported as robustness. Progress logged; panels/rolling cached.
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

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
os.makedirs(DATA, exist_ok=True)
os.makedirs(RESULTS, exist_ok=True)

FILES = {
    "factors_daily": "[usa]_[all_factors]_[daily]_[ew].zip",
    "factors_monthly": "[usa]_[all_factors]_[monthly]_[ew].zip",
    "themes_daily": "[usa]_[all_themes]_[daily]_[ew].zip",
}
EVENTS = {
    "quant_crisis_2007": "2007-08-06", "flash_crash_2010": "2010-05-06",
    "volmageddon_2018": "2018-02-05", "covid_crash_2020": "2020-03-16",
    "meme_squeeze_2021": "2021-01-27",
}


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def load_panel(key):
    """Download (cached) and pivot long-format JKP zip to date x name."""
    cache = os.path.join(DATA, f"jkp_panel_{key}.pkl")
    if os.path.exists(cache):
        log("cache hit", key)
        return pd.read_pickle(cache)
    fname = FILES[key]
    path = os.path.join(DATA, f"jkp_{fname}")
    if not os.path.exists(path):
        url = ("https://data.jkpfactors.com/public/"
               + urllib.parse.quote(fname))
        log("downloading", url)
        urllib.request.urlretrieve(url, path)
    with zipfile.ZipFile(path) as z:
        with z.open(z.namelist()[0]) as f:
            df = pd.read_csv(f, usecols=["name", "date", "ret"],
                             parse_dates=["date"])
    panel = df.pivot(index="date", columns="name", values="ret").sort_index()
    panel.to_pickle(cache)
    log(key, panel.shape, panel.index.min(), panel.index.max())
    return panel


def window_metrics(block):
    C = np.corrcoef(block, rowvar=False)
    pair = C[np.triu_indices(C.shape[0], 1)]
    ev = np.clip(np.linalg.eigvalsh(C)[::-1], 0, None)
    p = ev / ev.sum()
    pp = p[p > 0]
    return {
        "avg_abs_corr": float(np.mean(np.abs(pair))),
        "mean_corr": float(np.mean(pair)),
        "median_corr": float(np.median(pair)),
        "corr_dispersion": float(np.std(pair)),
        "pc1_share": float(p[0]),
        "eff_rank": float(np.exp(-np.sum(pp * np.log(pp)))),
        "participation_ratio": float(ev.sum() ** 2 / np.sum(ev ** 2)),
        "n_assets": int(block.shape[1]),
    }


def rolling(panel, window, label):
    cache = os.path.join(DATA, f"jkp_roll_{label}_{window}.csv")
    if os.path.exists(cache):
        log("cache hit rolling", label, window)
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    X = panel.values.astype(float)
    rows = []
    for i in range(window - 1, len(X)):
        block = X[i - window + 1:i + 1]
        block = block[:, ~np.isnan(block).any(axis=0)]
        rows.append(window_metrics(block))
        if i % 1000 == 0:
            log("rolling", label, window, i, "/", len(X))
    out = pd.DataFrame(rows, index=panel.index[window - 1:])
    out.to_csv(cache)
    log("rolling done", label, window, out.shape)
    return out


def summarise(r, label):
    return {
        "panel": label, "n_windows": len(r),
        "start": str(r.index.min().date()), "end": str(r.index.max().date()),
        "avg_abs_corr_mean": r.avg_abs_corr.mean(),
        "avg_abs_corr_sd": r.avg_abs_corr.std(),
        "mean_corr_mean": r.mean_corr.mean(),
        "pc1_mean": r.pc1_share.mean(),
        "eff_rank_mean": r.eff_rank.mean(), "eff_rank_sd": r.eff_rank.std(),
        "eff_rank_min": r.eff_rank.min(), "eff_rank_max": r.eff_rank.max(),
        "eff_rank_min_date": str(r.eff_rank.idxmin().date()),
        "eff_rank_max_date": str(r.eff_rank.idxmax().date()),
        "pr_mean": r.participation_ratio.mean(),
        "n_assets_mean": r.n_assets.mean(),
    }


def rule_stats(ret, pos, cost_bp=5.0):
    pos = pos.reindex(ret.index).fillna(0.0)
    turn = pos.diff().abs().fillna(pos.abs())
    net = pos * ret - turn * cost_bp / 1e4
    net = net[pos.index[0]:]
    ann = 252
    sharpe = net.mean() / net.std() * np.sqrt(ann) if net.std() else np.nan
    curve = (1 + net).cumprod()
    maxdd = (curve / curve.cummax() - 1).min()
    return net.mean() * ann, net.std() * np.sqrt(ann), sharpe, maxdd


def main():
    daily = load_panel("factors_daily")
    monthly = load_panel("factors_monthly")
    themes = load_panel("themes_daily")
    log("daily", daily.shape, daily.index.min(), daily.index.max())
    log("monthly", monthly.shape, monthly.index.min(), monthly.index.max())
    log("themes", themes.shape, list(themes.columns))

    # coverage: factors complete over paper sample 2007-2024
    sub = daily.loc["2007-01-01":"2024-12-31"]
    complete = sub.columns[sub.notna().all()]
    log("factors complete 2007-2024:", len(complete), "of", daily.shape[1],
        "incomplete:", [c for c in daily.columns if c not in complete])
    cov = pd.DataFrame({
        "first": daily.apply(lambda s: s.first_valid_index()),
        "last": daily.apply(lambda s: s.last_valid_index()),
        "n_obs": daily.notna().sum(),
        "complete_2007_2024": [c in complete for c in daily.columns],
    })
    cov.to_csv(os.path.join(RESULTS, "jkp_coverage.csv"))

    # headline panel: complete-case factors, 2007-latest daily
    panel = daily.loc["2007-01-01":, complete]
    log("headline panel", panel.shape, panel.index.max(),
        "missing cells", int(panel.isna().sum().sum()))
    roll60 = rolling(panel, 60, "factors_daily_complete")
    roll252 = rolling(panel, 252, "factors_daily_complete")
    themes_panel = themes.loc["2007-01-01":]
    themes_panel = themes_panel.loc[:, themes_panel.notna().all()]
    roll_themes = rolling(themes_panel, 60, "themes_daily")
    msub = monthly.loc["2007-01-01":, complete.intersection(monthly.columns)]
    roll_m60 = rolling(msub, 60, "factors_monthly_complete")

    paper = roll60.loc[:"2024-12-31"]
    summaries = [
        summarise(paper, "JKP 153F daily 60d 2007-2024 (paper sample)"),
        summarise(roll60, "JKP 153F daily 60d 2007-latest"),
        summarise(roll60.loc["2025-01-01":], "JKP 153F daily 60d 2025-latest"),
        summarise(roll252.loc[:"2024-12-31"], "JKP 153F daily 252d 2007-2024"),
        summarise(roll252, "JKP 153F daily 252d 2007-latest"),
        summarise(roll_themes.loc[:"2024-12-31"],
                  f"JKP {themes_panel.shape[1]} themes daily 60d 2007-2024"),
        summarise(roll_themes, "JKP themes daily 60d 2007-latest"),
        summarise(roll_m60.loc[:"2024-12-31"],
                  "JKP factors monthly 60m to 2024"),
        summarise(roll_m60, "JKP factors monthly 60m to latest"),
    ]
    # FF49 comparison from existing results
    ff = pd.read_csv(os.path.join(RESULTS, "rolling_dependence_2007_latest.csv"),
                     index_col=0, parse_dates=True)
    summaries.append(summarise(ff.loc[:"2024-12-31"].assign(n_assets=49),
                               "FF49 industries daily 60d 2007-2024"))
    summaries.append(summarise(ff.loc["2026-01-01":].assign(n_assets=49),
                               "FF49 industries daily 60d 2026"))
    summ = pd.DataFrame(summaries)
    summ.to_csv(os.path.join(RESULTS, "jkp_summary.csv"), index=False)
    log("\n" + summ.to_string())

    roll60.to_csv(os.path.join(RESULTS, "jkp_rolling_60d.csv"))
    roll252.to_csv(os.path.join(RESULTS, "jkp_rolling_252d.csv"))
    yearly = roll60.groupby(roll60.index.year).agg(
        n_windows=("eff_rank", "size"), avg_abs_corr=("avg_abs_corr", "mean"),
        pc1_share=("pc1_share", "mean"), eff_rank=("eff_rank", "mean"),
        participation_ratio=("participation_ratio", "mean"))
    yearly.to_csv(os.path.join(RESULTS, "jkp_yearly.csv"))
    log("\nyearly\n" + yearly.to_string())

    # events: eff rank at offsets -30/0/+30 trading days
    ev_rows = []
    idx = roll60.index
    for name, date in EVENTS.items():
        pos = idx.searchsorted(pd.Timestamp(date))
        row = {"event": name, "date": date}
        for off in (-30, 0, 30):
            j = min(max(pos + off, 0), len(idx) - 1)
            row[f"eff_rank_{off:+d}"] = roll60.eff_rank.iloc[j]
            row[f"avg_abs_corr_{off:+d}"] = roll60.avg_abs_corr.iloc[j]
        ev_rows.append(row)
    events = pd.DataFrame(ev_rows)
    events.to_csv(os.path.join(RESULTS, "jkp_events.csv"), index=False)
    log("\nevents\n" + events.to_string())

    # VIX relation
    vix = pd.read_csv(os.path.join(DATA, "VIXCLS.csv"), index_col=0,
                      parse_dates=True).iloc[:, 0]
    j = pd.concat([roll60.eff_rank.rename("eff"),
                   roll60.avg_abs_corr.rename("mac"),
                   vix.rename("vix")], axis=1, join="inner").dropna()
    ll = []
    for tau in range(-60, 61, 5):
        # paper definition: Corr(eff(t+tau), VIX(t))
        ll.append({"tau": tau,
                   "corr_eff_vix": np.corrcoef(j.eff.shift(-tau).dropna()
                                               .align(j.vix, join="inner")[0],
                                               j.eff.shift(-tau).dropna()
                                               .align(j.vix, join="inner")[1])[0, 1]})
    leadlag = pd.DataFrame(ll)
    leadlag.to_csv(os.path.join(RESULTS, "jkp_leadlag_vix.csv"), index=False)
    log("VIX corr tau=0 eff %.3f mac %.3f; min eff %.3f at tau %d"
        % (j.eff.corr(j.vix), j.mac.corr(j.vix),
           leadlag.corr_eff_vix.min(),
           leadlag.loc[leadlag.corr_eff_vix.idxmin(), "tau"]))

    # independence null bias for N=153, T=60 / 252 (simulation)
    rng = np.random.default_rng(7)
    null_rows = []
    for n, t in [(49, 60), (153, 60), (153, 252), (13, 60)]:
        ms = [window_metrics(rng.standard_normal((t, n))) for _ in range(60)]
        m = pd.DataFrame(ms).mean()
        null_rows.append({"n_assets": n, "window": t,
                          "null_avg_abs_corr": m.avg_abs_corr,
                          "null_pc1": m.pc1_share,
                          "null_eff_rank": m.eff_rank,
                          "null_pr": m.participation_ratio})
    nulls = pd.DataFrame(null_rows)
    nulls.to_csv(os.path.join(RESULTS, "jkp_null_bias.csv"), index=False)
    log("\nnull bias\n" + nulls.to_string())

    # diversification content: EW factor portfolio, terciles + causal rule
    ew = panel.mean(axis=1)
    fwd_vol = ew.shift(-20).rolling(20).std() * np.sqrt(252)
    terc = pd.qcut(roll60.eff_rank, 3, labels=["low", "mid", "high"])
    div = pd.DataFrame({"tercile": terc, "fwd_vol": fwd_vol.reindex(roll60.index),
                        "eff_rank": roll60.eff_rank,
                        "avg_abs_corr": roll60.avg_abs_corr}).groupby(
        "tercile", observed=True).mean(numeric_only=True)
    div.to_csv(os.path.join(RESULTS, "jkp_diversification_tercile.csv"))
    log("\nterciles\n" + div.to_string())

    sig_corr = roll60.avg_abs_corr
    thr_c = sig_corr.expanding(min_periods=252).quantile(0.8)
    pos_corr = np.where(sig_corr > thr_c, 0.5, 1.0)
    pos_corr = pd.Series(pos_corr, index=roll60.index).shift(1)
    rvol = ew.rolling(60).std()
    thr_v = rvol.expanding(min_periods=252).quantile(0.8)
    pos_vol = pd.Series(np.where(rvol > thr_v, 0.5, 1.0),
                        index=rvol.index).shift(1)
    start = roll60.index[252]
    rules = []
    for name, pos in [("buy_hold_EW_factors", pd.Series(1.0, index=ew.index)),
                      ("halve_top_quintile_corr", pos_corr),
                      ("halve_top_quintile_rvol", pos_vol)]:
        a, v, s, dd = rule_stats(ew.loc[start:], pos.loc[start:])
        rules.append({"rule": name, "ann_ret": a, "ann_vol": v,
                      "sharpe": s, "max_dd": dd})
        log(name, rules[-1])
    pd.DataFrame(rules).to_csv(os.path.join(RESULTS, "jkp_tradability.csv"),
                               index=False)

    meta = {"daily_latest": str(daily.index.max().date()),
            "monthly_latest": str(monthly.index.max().date()),
            "n_factors": int(daily.shape[1]),
            "n_complete_2007_2024": int(len(complete)),
            "themes": list(themes_panel.columns)}
    json.dump(meta, open(os.path.join(RESULTS, "jkp_meta.json"), "w"), indent=1)
    log("meta", meta)




def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    jkp = pd.read_csv(os.path.join(RESULTS, "jkp_rolling_60d.csv"),
                      index_col=0, parse_dates=True)
    ff = pd.read_csv(os.path.join(RESULTS,
                                  "rolling_dependence_2007_latest.csv"),
                     index_col=0, parse_dates=True)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(ff.index, ff.avg_abs_corr, lw=1, label="FF49 industries")
    axes[0].plot(jkp.index, jkp.avg_abs_corr, lw=1,
                 label="JKP 153 factors (daily, 60d)")
    axes[0].set_ylabel("mean |corr|"); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[0].set_title("Collapse geometry: industries vs JKP factors")
    axes[1].plot(ff.index, ff.eff_rank, lw=1, label="FF49 (of 49)")
    axes[1].plot(jkp.index, jkp.eff_rank, lw=1,
                 label="JKP factors (of 153; window rank <=59)")
    axes[1].set_ylabel("effective rank"); axes[1].legend(); axes[1].grid(alpha=.3)
    fig.tight_layout()
    out = os.path.join(HERE, "figures", "jkp_geometry.png")
    fig.savefig(out, dpi=160); log("figure", out)

if __name__ == "__main__":
    main()
    figure()
