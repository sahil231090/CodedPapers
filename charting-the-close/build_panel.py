"""Build daily panel from AlphaPilot daily files, year by year (memory-safe)."""
import os, time, gc
import numpy as np, pandas as pd

SRC = os.environ.get("ALPHAPILOT_CACHE",
                     os.path.join(os.environ.get("CTC_CACHE", "./cache"), "alphapilot"))
CACHE = os.environ.get("CTC_CACHE", "./cache")
os.makedirs(CACHE, exist_ok=True)

def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

# shares_out lookup: ticker -> (dates int64, values)
fund = []
for y in range(2016, 2026):
    f = pd.read_parquet(f"{SRC}/fund_{y}.parquet", columns=["datetime", "coin", "shares_out"])
    fund.append(f.rename(columns={"datetime": "date", "coin": "ticker"}))
fund = pd.concat(fund, ignore_index=True).dropna(subset=["shares_out"])
fund["date"] = pd.to_datetime(fund["date"]).dt.normalize()
fund = fund.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"], keep="last")
shares = {t: (g.date.values.astype("datetime64[ns]").astype(np.int64), g.shares_out.values)
          for t, g in fund.groupby("ticker")}
del fund; gc.collect()
log("shares tickers", len(shares))

for y in range(2016, 2026):
    out = f"{CACHE}/panel_{y}.parquet"
    if os.path.exists(out):
        log(y, "cache hit"); continue
    p = pd.read_parquet(f"{SRC}/us_{y}.parquet").rename(
        columns={"datetime": "date", "coin": "ticker"})
    p["date"] = pd.to_datetime(p["date"]).dt.normalize()
    p = p[(p.open > 0) & (p.high > 0) & (p.low > 0) & (p.close > 0) & (p.volume > 0)]
    p = p[~p.ticker.str.contains(r"[-./]", regex=True)]
    p = p.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"], keep="last")
    p["shares_out"] = np.nan
    for t, idx in p.groupby("ticker", sort=False).groups.items():
        if t in shares:
            dts, vals = shares[t]
            pos = np.searchsorted(dts, p.loc[idx, "date"].values.astype("datetime64[ns]").astype(np.int64),
                                  side="right") - 1
            p.loc[idx, "shares_out"] = np.where(pos >= 0, vals[np.maximum(pos, 0)], np.nan)
    p["dvol"] = p.volume * p.close
    p["mcap"] = p.close * p.shares_out
    g = p.groupby("ticker", sort=False)
    p["dvol20"] = g.dvol.transform(lambda s: s.rolling(20, min_periods=5).mean())
    p["next_date"] = g.date.shift(-1)
    for src, dst in [("open", "next_open"), ("close", "next_close"), ("vwap", "next_vwap")]:
        p[dst] = g[src].shift(-1)
    ok = (p.next_date - p.date).dt.days.between(1, 5)
    p["r_trd"] = np.where(ok, p.next_open / p.close - 1, np.nan) * 1e4
    p["r_cc"] = np.where(ok, p.next_close / p.close - 1, np.nan) * 1e4
    p["r_oc"] = np.where(ok, p.next_close / p.next_open - 1, np.nan) * 1e4
    for c in ["r_trd", "r_cc", "r_oc"]:
        p.loc[p[c].abs() > 4000, c] = np.nan
    p["close_loc"] = ((p.close - p.low) / (p.high - p.low).replace(0, np.nan)).clip(0, 1)
    p["range_bp"] = (p.high - p.low) / p.close * 1e4
    p["intra_bp"] = np.log(p.close / p.open) * 1e4
    p["c_vwap_bp"] = (p.close / p.vwap - 1) * 1e4
    p = p.drop(columns=["next_date"])
    for c in p.select_dtypes("float64").columns:
        p[c] = p[c].astype("float32")
    p.to_parquet(out, index=False)
    u = p[(p.close >= 1) & (p.dvol20 >= 5e4) & p.r_trd.notna() & p.close_loc.notna()]
    log(y, "rows", len(p), "universe/day", round(len(u) / max(u.date.nunique(), 1)),
        "saved MB", os.path.getsize(out) // 1_000_000)
    del p, u; gc.collect()
log("done")
