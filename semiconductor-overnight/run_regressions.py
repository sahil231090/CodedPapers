"""Eq (1) regressions for Liao SSRN 7812919 on free-data panels.

Main spec: prev actual price >= $5, mcap >= $300m (SEC shares lagged by
filed date, split-aligned), known foreign-incorporated excluded (blank
incorporation kept; sensitivities below), returns winsorised 1/99 in each
day's cross-section of screened stocks, EW portfolios, common TW/JP/KR/US
trading days, NW(5) SEs. Returns in percent (log x100).
"""
import gzip, json, os
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data"); OUT = os.path.join(BASE, "results")
os.makedirs(OUT, exist_ok=True)
US_STATES = set("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA PR RI SC SD TN TX UT VT VA WA WV WI WY".split())

# ---------- splits from Yahoo raw cache (regenerable via download_prices.py)
def load_splits():
    splits = {}
    raw = os.path.join(DATA, "raw_yahoo")
    for fn in os.listdir(raw):
        if not fn.endswith(".json.gz"): continue
        try:
            d = json.load(gzip.open(os.path.join(raw, fn)))
            ev = d["chart"]["result"][0].get("events", {}).get("splits", {})
        except Exception:
            continue
        if ev:
            splits[fn[:-8]] = sorted(
                (pd.Timestamp(v["date"], unit="s").normalize(), v["numerator"]/v["denominator"])
                for v in ev.values())
    return splits
SPLITS = load_splits()

def split_factor_after(ticker, dates):
    """Product of split ratios strictly after each date (to un-adjust Yahoo prices)."""
    sp = SPLITS.get(ticker, [])
    if not sp: return np.ones(len(dates))
    sd = np.array([s[0].value for s in sp]); sr = np.array([s[1] for s in sp])
    # suffix products
    suf = np.ones(len(sp)+1)
    for i in range(len(sp)-1, -1, -1): suf[i] = suf[i+1]*sr[i]
    idx = np.searchsorted(sd, np.asarray(dates).astype("datetime64[ns]").astype(np.int64), side="right")
    return suf[idx]

def split_factor_between(ticker, start_dates, end_dates):
    """Product of split ratios with start < split_date <= end (per row)."""
    sp = SPLITS.get(ticker, [])
    if not sp: return np.ones(len(start_dates))
    sd = np.array([s[0].value for s in sp]); logr = np.log([s[1] for s in sp])
    cum = np.concatenate([[0], np.cumsum(logr)])
    a = np.searchsorted(sd, np.asarray(start_dates).astype("datetime64[ns]").astype(np.int64), side="right")
    b = np.searchsorted(sd, np.asarray(end_dates).astype("datetime64[ns]").astype(np.int64), side="right")
    return np.exp(cum[b]-cum[a])

# ---------- US stock-level returns + screens
def us_stock_returns():
    px = pd.read_parquet(os.path.join(DATA, "prices_us.parquet"), columns=["ticker","date","open","close","volume","adjclose"])
    px["date"] = pd.to_datetime(px["date"]).dt.normalize().astype("datetime64[ns]")
    px = px[(px.date >= "2009-01-01") & (px.date <= "2025-12-31")].sort_values(["ticker","date"])
    px = px.drop_duplicates(["ticker","date"], keep="last")
    # US calendar: dates with many tickers
    cnt = px.groupby("date").size()
    cal = cnt[cnt >= 500].index.sort_values()
    prev_cal = pd.Series(cal[:-1], index=cal[1:])
    px["prev_cal_date"] = px["date"].map(prev_cal)
    g = px.groupby("ticker", sort=False)
    for c in ["date","close","adjclose","volume"]:
        px["prev_"+c] = g[c].shift(1)
    px = px[(px.prev_date == px.prev_cal_date) & (px.volume > 0) & (px.prev_volume > 0)
            & (px.open > 0) & (px.close > 0) & (px.adjclose > 0) & (px.prev_adjclose > 0)].copy()
    px["cc"] = 100*np.log(px.adjclose/px.prev_adjclose)
    px["intra"] = 100*np.log(px.close/px.open)
    px["overnight"] = px["cc"] - px["intra"]
    px = px.drop(columns=["open","close","adjclose","prev_adjclose","prev_volume","prev_cal_date"])
    # actual (unadjusted) previous price
    px["prev_price_actual"] = np.nan
    for t, idx in px.groupby("ticker").groups.items():
        sub = px.loc[idx]
        px.loc[idx, "prev_price_actual"] = sub.prev_close.values * split_factor_after(t, sub.prev_date.values)
    # shares lagged by filed date
    sh = pd.read_parquet(os.path.join(DATA, "us_shares_outstanding.parquet"))
    sh["filed_date"] = pd.to_datetime(sh.filed_date).dt.normalize().astype("datetime64[ns]")
    sh["end_date"] = pd.to_datetime(sh.end_date).dt.normalize().astype("datetime64[ns]")
    sh = sh[(sh.shares > 0)].sort_values(["ticker","filed_date","end_date"])
    sh = sh.drop_duplicates(["ticker","filed_date"], keep="last")
    px = pd.merge_asof(px.sort_values("date"), sh.sort_values("filed_date")[["ticker","filed_date","end_date","shares"]],
                       left_on="date", right_on="filed_date", by="ticker",
                       direction="backward", allow_exact_matches=False)
    # XBRL dei cover shares phase in 2009-11; backfill each ticker's first
    # filed observation so the $300m screen does not drop most of 2010.
    px = px.sort_values(["ticker","date"])
    px[["shares","end_date"]] = px.groupby("ticker")[["shares","end_date"]].bfill()
    px["shares_adj"] = np.nan
    ok = px.shares.notna()
    for t, idx in px[ok].groupby("ticker").groups.items():
        sub = px.loc[idx]
        px.loc[idx, "shares_adj"] = sub.shares.values * split_factor_between(
            t, sub.end_date.values, sub.prev_date.values)
    px["mcap"] = px.prev_price_actual * px.shares_adj
    cls = pd.read_csv(os.path.join(DATA, "us_classification.csv"))
    cls = cls.drop_duplicates("ticker").set_index("ticker")
    px["group"] = px.ticker.map(cls.group)
    px["subindustry"] = px.ticker.map(cls.gics_subindustry)
    px["source"] = px.ticker.map(cls.source)
    px["incorp"] = px.ticker.map(cls.state_of_incorporation)
    px["foreign"] = px.incorp.notna() & ~px.incorp.isin(US_STATES)
    px["blank_incorp"] = px.incorp.isna()
    px = px[px.group.notna()].copy()
    # equipment split: labelled sub-industry, or SIC 3559 for FD/curated
    sic = px.ticker.map(cls.sic)
    px["equip"] = (px.subindustry == "Semiconductor Materials & Equipment") | \
                  ((px.group == "semi") & (sic == 3559))
    px = px[["ticker","date","cc","overnight","intra","prev_price_actual","mcap","group","subindustry","source","foreign","blank_incorp","equip"]]
    return px, cal

def winsorise(df, cols=("cc","overnight","intra")):
    df = df.copy()
    q = df.groupby("date")[list(cols)].quantile([0.01,0.99])
    lo_q, hi_q = q.xs(0.01, level=1), q.xs(0.99, level=1)
    for c in cols:
        lo = df.date.map(lo_q[c]); hi = df.date.map(hi_q[c])
        df[c+"_w"] = df[c].clip(lo, hi)
    return df

def us_portfolios(px, screen="main"):
    m = pd.Series(True, index=px.index)
    if screen in ("main","no_mcap","exclude_blank","sp1500_only"):
        m &= ~px.foreign
    if screen == "exclude_blank":
        m &= ~px.blank_incorp
    if screen == "sp1500_only":
        m &= px.source != "financedatabase"
    if screen != "no_screens":
        m &= px.prev_price_actual >= 5
    if screen not in ("no_screens","no_mcap"):
        m &= px.mcap >= 3e8
    d = px.loc[m, ["ticker","date","cc","overnight","intra","group","equip"]].copy()
    d = winsorise(d)
    groups = {
        "semi": d.group == "semi",
        "semi_sub": (d.group == "semi") & ~d.equip,
        "equip": (d.group == "semi") & d.equip,
        "hardware": d.group == "hardware",
        "software": d.group == "software",
        "nontech": d.group == "nontech",
    }
    out, counts = {}, {}
    for name, gm in groups.items():
        sub = d[gm]
        out[name+"_on"] = sub.groupby("date").overnight_w.mean()
        out[name+"_cc"] = sub.groupby("date").cc_w.mean()
        counts[name] = sub.groupby("date").ticker.nunique()
    panel = pd.DataFrame(out); panel.index.name = "date"
    return panel, pd.DataFrame(counts), d

# ---------- Asia / Europe portfolios
FIXED43 = {"TW": ["2330.TW","2303.TW","2454.TW","2379.TW","3034.TW"],
           "JP": ["8035.T","6857.T","6146.T","7735.T","6920.T","3436.T"],
           "KR": ["005930.KS","000660.KS"]}

def asia_europe():
    px = pd.read_parquet(os.path.join(DATA, "prices_asia_europe.parquet"), columns=["ticker","date","open","close","volume","adjclose"])
    tw = pd.read_parquet(os.path.join(DATA, "prices_tw_delisted_finmind.parquet"), columns=["ticker","date","open","close","volume","adjclose"])
    px = pd.concat([px, tw[px.columns]], ignore_index=True)
    px["date"] = pd.to_datetime(px.date).dt.normalize().astype("datetime64[ns]")
    px = px[(px.date >= "2009-01-01") & (px.date <= "2025-12-31")].sort_values(["ticker","date"])
    px = px.drop_duplicates(["ticker","date"], keep="last")
    g = px.groupby("ticker", sort=False)
    px["prev_adjclose"] = g.adjclose.shift(1); px["prev_date"] = g.date.shift(1)
    px = px[(px.volume > 0) & (px.open > 0) & (px.close > 0) & (px.adjclose > 0)
            & (px.prev_adjclose > 0)].copy()
    px["cc"] = 100*np.log(px.adjclose/px.prev_adjclose)
    px["intra"] = 100*np.log(px.close/px.open)
    px["gap"] = px.cc - px.intra
    cons = pd.read_csv(os.path.join(DATA, "asia_europe_constituents.csv"))
    px["year"] = px.date.dt.year
    res = {}
    trading = {}
    for country in ["TW","JP","KR"]:
        semi = cons[(cons.region=="asia")&(cons.country==country)&(cons.group=="semi")]
        nt = cons[(cons.region=="asia")&(cons.country==country)&(cons.group=="nontech_fixed")]
        # trading day: >= half of 20 constituents with volume>0 that date
        members = pd.concat([semi[["ticker","year"]], nt[["ticker","year"]].drop_duplicates()])
        vol = px[px.volume > 0][["ticker","date","year"]]
        m = vol.merge(members, on=["ticker","year"], how="inner")
        cnt = m.groupby("date").ticker.nunique()
        trading[country] = set(cnt[cnt >= 10].index)
        for label, cdf in [("semi", semi), ("nt", nt)]:
            mm = px.merge(cdf[["ticker","year"]].drop_duplicates(), on=["ticker","year"], how="inner")
            for ret in ["cc","intra","gap"]:
                res[f"{country}_{label}_{ret}"] = mm.groupby("date")[ret].mean()
            res[f"{country}_{label}_n"] = mm.groupby("date").ticker.nunique()
        # fixed43 semi
        mm = px[px.ticker.isin(FIXED43[country])]
        res[f"{country}_semi43_cc"] = mm.groupby("date").cc.mean()
    panel = pd.DataFrame(res); panel.index.name = "date"
    for ret in ["cc","intra","gap"]:
        panel[f"AsiaSemi_{ret}"] = panel[[f"{c}_semi_{ret}" for c in ["TW","JP","KR"]]].mean(axis=1)
        panel[f"AsiaNT_{ret}"] = panel[[f"{c}_nt_{ret}" for c in ["TW","JP","KR"]]].mean(axis=1)
    panel["AsiaSemi43_cc"] = panel[[f"{c}_semi43_cc" for c in ["TW","JP","KR"]]].mean(axis=1)
    # Europe fixed (drop Milan STM duplicate)
    for label, grp in [("EuroSemi","semi_fixed"), ("EuroNT","nontech_fixed")]:
        tickers = cons[(cons.region=="europe")&(cons.group==grp)].ticker.unique()
        tickers = [t for t in tickers if t != "STMMI.MI"]
        mm = px[px.ticker.isin(tickers)]
        panel[label+"_cc"] = mm.groupby("date").cc.mean()
        panel[label+"_n"] = mm.groupby("date").ticker.nunique()
    return panel, trading

# ---------- OLS + Newey-West(5)
def ols_nw(y, X, lags=5):
    y = np.asarray(y, float); X = np.asarray(X, float)
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    n, k = X.shape
    S = (X * resid[:,None]).T @ (X * resid[:,None])
    for l in range(1, lags+1):
        w = 1 - l/(lags+1)
        G = (X[l:] * resid[l:,None]).T @ (X[:-l] * resid[:-l,None])
        S += w*(G + G.T)
    cov = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(cov))
    r2 = 1 - resid.var(ddof=0)/y.var(ddof=0)
    return beta, se, beta/se, r2, resid

def regress(df, ycol, xcols):
    d = df[[ycol]+xcols].dropna()
    X = np.column_stack([np.ones(len(d))] + [d[c].values for c in xcols])
    beta, se, t, r2, resid = ols_nw(d[ycol].values, X)
    return {"n": len(d), "r2": r2, "names": ["const"]+xcols,
            "beta": beta, "se": se, "t": t, "resid": resid, "index": d.index}

CONTROLS = ["semi_cc_l1","semi_cc_l2","nontech_cc_l1","nontech_cc_l2","nontech_on"]
def build_panel(us, asia, trading):
    p = us.join(asia, how="left")
    for c in ["semi_cc","nontech_cc"]:
        p[c+"_l1"] = p[c].shift(1); p[c+"_l2"] = p[c].shift(2)
    p = p[(p.index >= "2010-01-01") & (p.index <= "2025-12-30")]
    common = [d for d in p.index if all(d in trading[c] for c in ["TW","JP","KR"])]
    return p.loc[common].copy()

def period_split(df, ycol, xcols, focus):
    """2010-16, 2017-25, and pooled fully-interacted difference."""
    out = {}
    for label, m in [("2010-2016", df.index.year <= 2016), ("2017-2025", df.index.year >= 2017)]:
        out[label] = regress(df[m], ycol, xcols)
    d = df[[ycol]+xcols].dropna().copy()
    d["post"] = (d.index.year >= 2017).astype(float)
    inter = []
    for c in xcols:
        d[c+"_x_post"] = d[c]*d.post; inter.append(c+"_x_post")
    pooled = regress(d, ycol, xcols+["post"]+inter)
    i = pooled["names"].index(focus+"_x_post")
    out["diff"] = {"beta": pooled["beta"][i], "se": pooled["se"][i], "t": pooled["t"][i],
                   "n": pooled["n"], "r2": pooled["r2"]}
    out["pooled"] = pooled
    return out

def focus_row(res, focus):
    i = res["names"].index(focus)
    return res["beta"][i], res["se"][i], res["t"][i], res["n"], res["r2"]

def residual_share(df, ycol, xcols, control_cols):
    full = regress(df, ycol, xcols); ctrl = regress(df, ycol, control_cols)
    # same sample: restrict ctrl to full sample
    d = df.loc[full["index"]]
    ctrl = regress(d, ycol, control_cols)
    return (full["r2"]-ctrl["r2"])/(1-ctrl["r2"]), full["r2"], ctrl["r2"]

def partial_corr(df, ycol, focus, others):
    d = df[[ycol, focus]+others].dropna()
    def resid(col):
        X = np.column_stack([np.ones(len(d))]+[d[c].values for c in others])
        return d[col].values - X @ np.linalg.lstsq(X, d[col].values, rcond=None)[0]
    return np.corrcoef(resid(ycol), resid(focus))[0,1]

PAPER = {  # beta 2010-16, 2017-25, diff (t diff where known)
 "headline": (0.021, 0.171, 0.150, 8.65),
 "fixed43": (0.023, 0.162, 0.139, 8.49),
 "close_close": (0.065, 0.324, 0.259, 6.36),
 "no_asia_nt": (0.018, 0.136, 0.118, 6.98),
 "no_us_nt_on": (0.134, 0.325, 0.191, 5.18),
 "TW": (0.016, 0.108, 0.091, 6.12), "JP": (0.007, 0.095, 0.088, 8.09),
 "KR": (0.008, 0.081, 0.072, 6.32),
 "semi_sub": (0.021, 0.168, 0.147, 8.47), "equip": (0.020, 0.176, 0.156, 8.16),
 "hardware": (0.005, 0.065, 0.060, 7.33), "software": (0.005, 0.071, 0.067, 6.23),
 "semi_minus_hw": (0.015, 0.103, 0.087, 7.11), "semi_minus_sw": (0.016, 0.096, 0.081, 6.16),
}

def main():
    px, cal = us_stock_returns()
    asia, trading = asia_europe()
    panels, counts_all = {}, {}
    for screen in ["main","no_screens","no_mcap","include_foreign","exclude_blank","sp1500_only"]:
        us, counts, d = us_portfolios(px, screen if screen != "include_foreign" else "main_include_foreign")
        panels[screen] = build_panel(us, asia, trading)
        counts_all[screen] = counts; del d, us
    p = panels["main"]
    rows = []
    def add_variant(name, df, ycol, xcols, focus):
        res = period_split(df, ycol, xcols, focus)
        b1 = focus_row(res["2010-2016"], focus); b2 = focus_row(res["2017-2025"], focus)
        paper = PAPER.get(name, (np.nan,)*4)
        rows.append(dict(variant=name, beta_10_16=b1[0], t_10_16=b1[2], n_10_16=b1[3], r2_10_16=b1[4],
                         beta_17_25=b2[0], t_17_25=b2[2], n_17_25=b2[3], r2_17_25=b2[4],
                         diff=res["diff"]["beta"], t_diff=res["diff"]["t"],
                         paper_10_16=paper[0], paper_17_25=paper[1], paper_diff=paper[2], paper_t_diff=paper[3]))
        return res
    X = ["AsiaSemi_cc","AsiaNT_cc"]+CONTROLS
    headline = add_variant("headline", p, "semi_on", X, "AsiaSemi_cc")
    add_variant("fixed43", p, "semi_on", ["AsiaSemi43_cc","AsiaNT_cc"]+CONTROLS, "AsiaSemi43_cc")
    add_variant("close_close", p, "semi_cc",
                ["AsiaSemi_cc","AsiaNT_cc","semi_cc_l1","semi_cc_l2","nontech_cc_l1","nontech_cc_l2","nontech_cc"],
                "AsiaSemi_cc")
    add_variant("no_asia_nt", p, "semi_on", ["AsiaSemi_cc"]+CONTROLS, "AsiaSemi_cc")
    add_variant("no_us_nt_on", p, "semi_on",
                ["AsiaSemi_cc","AsiaNT_cc","semi_cc_l1","semi_cc_l2","nontech_cc_l1","nontech_cc_l2"],
                "AsiaSemi_cc")
    for c in ["TW","JP","KR"]:
        add_variant(c, p, "semi_on", [f"{c}_semi_cc", f"{c}_nt_cc"]+CONTROLS, f"{c}_semi_cc")
    # industries
    p["semi_minus_hw_on"] = p.semi_on - p.hardware_on
    p["semi_minus_sw_on"] = p.semi_on - p.software_on
    for name, y in [("semi_sub","semi_sub_on"),("equip","equip_on"),("hardware","hardware_on"),
                    ("software","software_on"),("semi_minus_hw","semi_minus_hw_on"),
                    ("semi_minus_sw","semi_minus_sw_on")]:
        add_variant(name, p, y, X, "AsiaSemi_cc")
    # Europe control
    add_variant("europe_control", p, "semi_on", X+["EuroSemi_cc","EuroNT_cc"], "AsiaSemi_cc")
    # sensitivities (headline spec, different US universe/screens)
    for s in ["no_screens","no_mcap","include_foreign","exclude_blank","sp1500_only"]:
        add_variant("sens_"+s, panels[s], "semi_on", X, "AsiaSemi_cc")
    variants = pd.DataFrame(rows)
    variants.to_csv(os.path.join(OUT,"variants_vs_paper.csv"), index=False)

    # headline full coefficients
    coef_rows = []
    for label in ["2010-2016","2017-2025"]:
        r = headline[label]
        for n,b,se,t in zip(r["names"], r["beta"], r["se"], r["t"]):
            coef_rows.append(dict(period=label, variable=n, beta=b, se=se, t=t, n=r["n"], r2=r["r2"]))
    pd.DataFrame(coef_rows).to_csv(os.path.join(OUT,"headline_coefficients.csv"), index=False)

    # yearly
    yr = []
    for y in range(2010, 2026):
        d = p[p.index.year == y]
        try:
            r = regress(d, "semi_on", X); b = focus_row(r, "AsiaSemi_cc")
            yr.append(dict(year=y, beta=b[0], se=b[1], t=b[2], n=b[3], r2=b[4]))
        except Exception as e:
            yr.append(dict(year=y, beta=np.nan, se=np.nan, t=np.nan, n=len(d), r2=np.nan))
    yearly = pd.DataFrame(yr); yearly.to_csv(os.path.join(OUT,"yearly_beta.csv"), index=False)

    # Asia intraday 2018-09-06+
    d18 = p[p.index >= "2018-09-06"]
    intra_rows = []
    for name, xs in [("intraday", ["AsiaSemi_intra","AsiaNT_intra"]+CONTROLS),
                     ("close_close_same_days", X),
                     ("gap_plus_intra", ["AsiaSemi_intra","AsiaSemi_gap","AsiaNT_intra","AsiaNT_gap"]+CONTROLS)]:
        r = regress(d18, "semi_on", xs)
        for f in xs[:2] if name != "gap_plus_intra" else xs[:4]:
            b = focus_row(r, f)
            intra_rows.append(dict(spec=name, variable=f, beta=b[0], t=b[2], n=b[3], r2=b[4]))
    pd.DataFrame(intra_rows).to_csv(os.path.join(OUT,"asia_intraday_2018.csv"), index=False)

    # partial corr + residual share
    diag = []
    for label, m in [("2010-2016", p.index.year<=2016), ("2017-2025", p.index.year>=2017)]:
        share, r2f, r2c = residual_share(p[m], "semi_on", X, CONTROLS)
        pc = partial_corr(p[m], "semi_on", "AsiaSemi_cc", ["AsiaNT_cc"]+CONTROLS)
        diag.append(dict(period=label, partial_corr=pc, residual_share=share, r2_full=r2f, r2_controls=r2c))
    pd.DataFrame(diag).to_csv(os.path.join(OUT,"partial_corr_residual_share.csv"), index=False)

    # counts by year (main screens)
    cnt = counts_all["main"].copy(); cnt["year"] = cnt.index.year
    cnt_year = cnt.groupby("year").mean(numeric_only=True).round(1)
    cnt_year.to_csv(os.path.join(OUT,"us_portfolio_counts_by_year.csv"))
    asia_n = p[[c for c in p.columns if c.endswith("_n")]].copy(); asia_n["year"] = asia_n.index.year
    asia_n.groupby("year").mean(numeric_only=True).round(2).to_csv(
        os.path.join(OUT,"asia_constituent_counts_by_year.csv"))

    p.to_parquet(os.path.join(OUT,"daily_portfolio_panel.parquet"))
    p.reset_index().to_csv(os.path.join(OUT,"daily_portfolio_panel.csv"), index=False)
    print(variants.to_string(float_format=lambda v: f"{v:.3f}"))
    print(yearly.to_string(float_format=lambda v: f"{v:.3f}"))
    print(pd.DataFrame(diag).to_string())
    print(pd.DataFrame(intra_rows).to_string())
    print("common days", len(p), p.index.min(), p.index.max(),
          "pre/post", (p.index.year<=2016).sum(), (p.index.year>=2017).sum())
    print(cnt_year.to_string())

if __name__ == "__main__":
    main()
