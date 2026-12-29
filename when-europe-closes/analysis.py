"""Two-clock regression replication of Tan (SSRN 7807782), 2020-2025 analogue.

Paper: Polygon 1-min bars, 280 securities, Jan 2020-Nov 2026, 99 mismatch +
496 control days. Here: free HF minute bars (see DATA.md) end 2026-03, so the
main sample is 2020-2025 (12 spells); compare ADR headline with the paper's
excluding-2026 estimate (2.93pp), not only the full-sample 3.137pp.
Writes results/*.csv. Progress timestamped; derived-panel cache reused.
"""
import os, time, datetime as dt
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
from fetch_data import GROUPS, ADR, MONTHS, CACHE

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

# Dropped days per paper Appendix Table A13 (FOMC/ECB/witching/half/Easter), 2020-2025
DROPPED = set(pd.to_datetime("""
2020-03-03 2020-03-12 2020-03-20 2020-03-23 2020-03-31 2020-04-13 2020-10-29 2020-11-05
2021-03-11 2021-03-17 2021-03-19 2021-04-05 2021-04-22 2021-10-28 2021-11-03 2021-11-26
2022-03-10 2022-03-16 2022-03-18 2022-04-14 2022-04-18 2022-10-27 2022-11-02 2022-11-25
2023-03-16 2023-03-17 2023-03-22 2023-04-10 2023-10-26 2023-11-01 2023-11-24
2024-03-07 2024-03-15 2024-03-20 2024-04-01 2024-04-11 2024-10-17 2024-11-07
2025-03-06 2025-03-19 2025-03-21 2025-04-17 2025-04-21 2025-10-29 2025-10-30""".split()).date)

def _slim(df):
    for c in ["vol", "dvol", "rv", "absret", "ret"]:
        df[c] = df[c].astype("float32")
    df["ticker"] = df["ticker"].astype("category")
    df["bin"] = df["bin"].astype("int16")
    return df

def load_bins():
    cache = os.path.join(CACHE, "bins_all.parquet")
    if os.path.exists(cache):
        log("bins cache hit"); return _slim(pd.read_parquet(cache))
    frames = []
    for m in MONTHS:
        f = os.path.join(CACHE, f"derived_{m}.parquet")
        frames.append(pd.read_parquet(f)); log("loaded", m, len(frames[-1]))
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(cache, index=False)
    return _slim(df)

def mismatch(d):
    noon_ny = dt.datetime(d.year, d.month, d.day, 12, tzinfo=ZoneInfo("America/New_York"))
    off = noon_ny.astimezone(ZoneInfo("Europe/London")).utcoffset() - noon_ny.utcoffset()
    return off == dt.timedelta(hours=4)

def sample_days(bins):
    trading = sorted(bins.loc[bins.ticker == "SPY", "date"].unique())
    mm = [d for d in trading if mismatch(d)]
    days = []
    for d in trading:
        is_mm = d in set(mm)
        near = min(abs((d - x).days) for x in mm)
        if (is_mm or near <= 28) and d not in DROPPED:
            days.append({"date": d, "mismatch": is_mm,
                         "spell": f"{d.year} {'spring' if d.month < 7 else 'autumn'}"})
    s = pd.DataFrame(days)
    # assign control days to nearest spell window by mismatch proximity
    log("sample days", len(s), "mismatch", int(s.mismatch.sum()), "control", int((~s.mismatch).sum()))
    return s

def build_panel(bins, sample):
    df = bins[bins.date.isin(set(sample.date))].copy()
    # security-day screen: >=60 of 78 bins with trades
    nb = df.groupby(["ticker", "date"]).bin.nunique().rename("nbins").reset_index()
    df = df.merge(nb[nb.nbins >= 60][["ticker", "date"]], on=["ticker", "date"])
    # security screen: data on >= half of sample days
    cov = df.groupby("ticker").date.nunique()
    keep = cov[cov >= len(sample) / 2].index
    df = df[df.ticker.isin(keep)]
    log("securities kept", df.ticker.nunique(), "of", bins.ticker.nunique())
    tot = df.groupby(["ticker", "date"]).agg(tvol=("vol", "sum"), trv=("rv", "sum")).reset_index()
    df = df.merge(tot, on=["ticker", "date"])
    df["volshare"] = df.vol / df.tvol * 100
    df["rvshare"] = df.rv / df.trv * 100
    df["amihud"] = np.where((df.absret > 0) & (df.dvol > 0), np.log(df.absret / df.dvol), np.nan)
    df["amihud"] = df.amihud - df.groupby(["ticker", "date"]).amihud.transform("mean")
    grp = {t: g for g, ts in GROUPS.items() for t in ts}
    df["group"] = df.ticker.map(grp)
    return df

def group_panel(df, sample, outcome):
    """Paper's equal-weight group average: demean by security-bin control mean,
    average across securities each day, add back group control profile."""
    ctrl = set(sample.loc[~sample.mismatch, "date"])
    d = df.dropna(subset=[outcome])
    sec_mean = d[d.date.isin(ctrl)].groupby(["ticker", "bin"], observed=True)[outcome].mean()
    idx = pd.MultiIndex.from_frame(d[["ticker", "bin"]])
    d = d.assign(dev=d[outcome].values - sec_mean.reindex(idx).values)
    day = d.groupby(["group", "date", "bin"], as_index=False, observed=True).agg(dev=("dev", "mean"), n=("ticker", "nunique"))
    prof = (d[d.date.isin(ctrl)].groupby(["group", "bin"])[outcome].mean()
            .rename("ctrl_prof").reset_index())
    # control profile of deviations is ~0 by construction; add back average control level
    day = day.merge(prof, on=["group", "bin"])
    day["y"] = day.dev + day.ctrl_prof
    return day.merge(sample, on="date")

def eq1(panel, close_bin_normal=24, extra=None):
    """Equation (1): bin FE + pre/close/post + Europe-open, bins 10:00-14:00,
    SE clustered by calendar week. close_bin_normal: NY bin of European close
    on normal days (32 = 11:30); mismatch close is 12 bins later."""
    d = panel[(panel.bin >= 6) & (panel.bin < 54)].dropna(subset=["y"]).copy()
    cd = np.where(d.mismatch, close_bin_normal + 12, close_bin_normal)
    d["pre"] = (d.bin.values == cd - 1).astype(float)
    d["close"] = (d.bin.values == cd).astype(float)
    d["post"] = (d.bin.values == cd + 1).astype(float)
    d["open"] = (d.bin.values < cd - 1).astype(float)
    cols = ["pre", "close", "post", "open"]
    if extra is not None:
        X_extra, names = extra(d)
        for i, n in enumerate(names):
            d[n] = X_extra[:, i]; cols.append(n)
    bins_u = sorted(d.bin.unique())
    X = np.column_stack([ (d.bin.values == b).astype(float) for b in bins_u ] +
                        [d[c].values for c in cols])
    y = d.y.values
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    weeks = pd.to_datetime(d.date).dt.strftime("%G-%V").values
    meat = np.zeros((X.shape[1], X.shape[1]))
    for w in np.unique(weeks):
        Xw = X[weeks == w]; s = Xw.T @ resid[weeks == w]
        meat += np.outer(s, s)
    V = XtX_inv @ meat @ XtX_inv
    k = len(bins_u)
    out = {}
    for i, c in enumerate(cols):
        out[c] = beta[k + i]; out[c + "_se"] = np.sqrt(max(V[k + i, k + i], 0))
    cw = beta[k:k+3].sum()
    cw_se = np.sqrt(max(np.ones(3) @ V[k:k+3, k:k+3] @ np.ones(3), 0))
    out.update(close_window=cw, close_window_se=cw_se, n_days=d.date.nunique())
    return out

def main():
    bins = load_bins()
    sample = sample_days(bins)
    sample.to_csv(os.path.join(OUT, "sample_days.csv"), index=False)
    df = build_panel(bins, sample)
    cov = (df.groupby(["group", "ticker"], observed=True).date.nunique().rename("days").reset_index())
    cov.to_csv(os.path.join(OUT, "coverage.csv"), index=False)
    log("coverage by group:\n", cov.groupby("group", observed=True).agg(n=("ticker", "nunique"), med_days=("days", "median")))

    rows, profiles = [], []
    for outcome in ["volshare", "rvshare", "amihud"]:
        gp = group_panel(df, sample, outcome)
        if outcome == "volshare":
            gp.to_parquet(os.path.join(CACHE, "group_panel_volshare.parquet"), index=False)
            prof = (gp.groupby(["group", "mismatch", "bin"]).y.mean().rename("share").reset_index())
            profiles.append(prof)
        for gname, g in gp.groupby("group"):
            r = eq1(g); r.update(group=gname, outcome=outcome,
                                  n_sec=int(cov[cov['group'] == gname].ticker.nunique()))
            base = g[(~g.mismatch) & (g.bin == 24)].y.mean()
            r["base_share_1130"] = base
            rows.append(r); log(outcome, gname, "close_window", round(r["close_window"], 3),
                               "se", round(r["close_window_se"], 3))
    est = pd.DataFrame(rows); est.to_csv(os.path.join(OUT, "estimates.csv"), index=False)
    pd.concat(profiles).to_csv(os.path.join(OUT, "group_profiles.csv"), index=False)

    # Per-ADR: peak minute + close window at main and home close (Table 5 analogue)
    mins = pd.concat([pd.read_parquet(os.path.join(CACHE, f"minutes_{m}.parquet")) for m in MONTHS],
                     ignore_index=True)
    day_tot = df.groupby(["ticker", "date"]).tvol.first().rename("tvol").reset_index()
    mins = mins.merge(day_tot, on=["ticker", "date"]).merge(sample, on="date")
    mins["share"] = mins.vol / mins.tvol * 100
    mins.to_parquet(os.path.join(CACHE, "minutes_panel.parquet"), index=False)
    mprof = mins.groupby(["ticker", "mismatch", "minute"]).share.mean().rename("share").reset_index()
    mprof.to_csv(os.path.join(OUT, "minute_profiles.csv"), index=False)
    home_bin = {"NVO": 17, "EQNR": 10, "NVS": 23}  # NY bin starting 5m before home auction end, normal days
    adr_rows = []
    gp_adr = df[df.ticker.isin(ADR)]
    for t in ADR:
        sub = gp_adr[gp_adr.ticker == t].rename(columns={"volshare": "y"}).merge(sample, on="date")
        r_main = eq1(sub); r_home = eq1(sub, close_bin_normal=home_bin.get(t, 24))
        peaks = {}
        for mm_flag in [False, True]:
            p = mprof[(mprof.ticker == t) & (mprof.mismatch == mm_flag)]
            peaks[mm_flag] = int(p.loc[p.share.idxmax(), "minute"]) if len(p) else np.nan
        adr_rows.append({"ticker": t, "peak_min_normal_ny": peaks[False],
                         "peak_min_mismatch_ny": peaks[True],
                         "close_window_main": r_main["close_window"], "se_main": r_main["close_window_se"],
                         "close_window_home": r_home["close_window"], "se_home": r_home["close_window_se"]})
        log("ADR", t, adr_rows[-1])
    pd.DataFrame(adr_rows).to_csv(os.path.join(OUT, "adr_table.csv"), index=False)

    # Spell-by-spell + season + excl-2020 (ADR, U.S. stocks)
    gp = pd.read_parquet(os.path.join(CACHE, "group_panel_volshare.parquet"))
    spell_rows = []
    for gname in ["European ADRs", "U.S. stocks"]:
        g = gp[gp.group == gname]
        for spell, gs in g.groupby("spell"):
            # control days of this spell window: same year-season label by construction
            r = eq1(gs); spell_rows.append({"group": gname, "spell": spell, **{k: r[k] for k in
                ["close_window", "close_window_se", "open", "n_days"]}})
        for label, gs in [("spring", g[g.spell.str.contains("spring")]),
                          ("autumn", g[g.spell.str.contains("autumn")]),
                          ("excl_2020", g[pd.to_datetime(g.date).dt.year > 2020])]:
            r = eq1(gs); spell_rows.append({"group": gname, "spell": label, **{k: r[k] for k in
                ["close_window", "close_window_se", "open", "n_days"]}})
    pd.DataFrame(spell_rows).to_csv(os.path.join(OUT, "spell_estimates.csv"), index=False)
    log("spells done")

    # Placebos: shift mismatch dates +/-35 calendar days (paper App. C)
    trading = sorted(bins.loc[bins.ticker == "SPY", "date"].unique())
    real_mm = set(sample.loc[sample.mismatch, "date"])
    placebo_rows = []
    for shift in (-35, 35):
        shifted = {d + dt.timedelta(days=shift) for d in real_mm}
        p_days = []
        for d in trading:
            if d in real_mm or d in DROPPED: continue
            is_p = d in shifted
            if is_p or min(abs((d - x).days) for x in shifted) <= 28:
                p_days.append({"date": d, "mismatch": is_p, "spell": "placebo"})
        ps = pd.DataFrame(p_days)
        pdf = build_panel(bins, ps)
        pgp = group_panel(pdf, ps, "volshare")
        for gname in ["European ADRs", "U.S. stocks"]:
            r = eq1(pgp[pgp.group == gname])
            placebo_rows.append({"shift_days": shift, "group": gname,
                                 "close_window": r["close_window"], "se": r["close_window_se"],
                                 "n_placebo_days": int(ps.mismatch.sum())})
            log("placebo", shift, gname, round(r["close_window"], 3))
    pd.DataFrame(placebo_rows).to_csv(os.path.join(OUT, "placebo.csv"), index=False)

    # VWAP curves (Table 11 analogue; aware profile from earlier spells in-sample)
    vwap_rows = []
    sec_bins = df.copy()
    sec_bins["bin_vwap"] = sec_bins.dvol / sec_bins.vol
    sample_sorted = sample.sort_values("date").reset_index(drop=True)
    for gname in ["European ADRs", "Europe ETF (VGK)", "U.S. stocks", "U.S. equity ETFs"]:
        tickers = [t for t in GROUPS[gname] if t in set(cov.ticker)]
        gdf = sec_bins[sec_bins.ticker.isin(tickers)]
        shares = gdf.pivot_table(index=["ticker", "date"], columns="bin", values="volshare", aggfunc="first")
        vwaps = gdf.pivot_table(index=["ticker", "date"], columns="bin", values="bin_vwap", aggfunc="first")
        vols = gdf.pivot_table(index=["ticker", "date"], columns="bin", values="vol", aggfunc="first")
        prof_g = profiles[0][profiles[0].group == gname]
        diff_full = (prof_g[prof_g.mismatch].set_index("bin").share -
                     prof_g[~prof_g.mismatch].set_index("bin").share)
        recs = []
        mm_days = [d for d in sample_sorted.loc[sample_sorted.mismatch, "date"]
                   if d >= dt.date(2020, 10, 1)]
        for d in mm_days:
            prev = sample_sorted[sample_sorted.date < d].tail(60)
            prev_normal = prev[~prev.mismatch].date
            # aware profile from earlier years' spells (expanding, in-sample)
            earlier = sample[(sample.mismatch) & (pd.to_datetime(sample.date).dt.year < d.year)]
            if len(earlier) == 0:
                earlier = sample[(sample.mismatch) & (sample.date < d)]
            gp_e = gp[(gp.group == gname)]
            e_mm = gp_e[gp_e.date.isin(set(earlier.date))].groupby("bin").y.mean()
            e_ct = gp_e[(~gp_e.mismatch) & (pd.to_datetime(gp_e.date).dt.year < d.year)].groupby("bin").y.mean()
            diff = (e_mm - e_ct).reindex(range(78)).fillna(0)
            diff[(diff.index < 12) | (diff.index > 47)] = 0  # 10:30-13:30 bins
            for t in tickers:
                try:
                    shares_t = shares.xs(t, level=0); hist = shares_t[shares_t.index.isin(prev_normal)]
                    actual = shares.loc[(t, d)].reindex(range(78)).fillna(0).values / 100
                    prices = vwaps.loc[(t, d)].reindex(range(78)).ffill().bfill().values  # last traded bin price where a bin has no trades
                    v = vols.loc[(t, d)].reindex(range(78)).fillna(0).values
                except KeyError:
                    continue
                if len(hist) < 20 or v.sum() == 0: continue
                static = hist.mean().reindex(range(78)).fillna(0).values / 100
                static = static / static.sum()
                aware = np.clip(static + diff.values / 100, 0, None); aware = aware / aware.sum()
                day_vwap = np.nansum(prices * v) / v.sum()
                def te(f): return abs(np.nansum(f * np.nan_to_num(prices)) / day_vwap - 1) * 1e4
                recs.append({"date": d, "ticker": t,
                             "mis_static": 0.5 * np.abs(static - actual).sum() * 100,
                             "mis_aware": 0.5 * np.abs(aware - actual).sum() * 100,
                             "te_static": te(static), "te_aware": te(aware)})
        rec = pd.DataFrame(recs)
        if len(rec):
            vwap_rows.append({"group": gname, "security_days": len(rec),
                "mis_static": rec.mis_static.mean(), "mis_aware": rec.mis_aware.mean(),
                "mis_diff": (rec.mis_aware - rec.mis_static).mean(),
                "te_static": rec.te_static.mean(), "te_aware": rec.te_aware.mean(),
                "te_diff": (rec.te_aware - rec.te_static).mean()})
            log("vwap", gname, vwap_rows[-1])
    pd.DataFrame(vwap_rows).to_csv(os.path.join(OUT, "vwap.csv"), index=False)
    log("done")

if __name__ == "__main__":
    main()
