"""Pseudo-midquote decomposition on minute-derived daily panel (33 months).
Pseudo-mid = last-30-min VWAP. Scores from proxy model (AlphaPilot panel)."""
import os, glob, gc
import numpy as np, pandas as pd
from analysis import nw, deciles, daily_ls, CACHE, RES, log

frames = []
for f in sorted(glob.glob(f"{CACHE}/daily_*.parquet")):
    d = pd.read_parquet(f)
    d["date"] = pd.to_datetime(d["date"])
    frames.append(d)
M = pd.concat(frames, ignore_index=True); del frames; gc.collect()
M = M[(M.close >= 1) & (M.nbars >= 60) & (M.dvol >= 5e4) & M.vwap30.notna()
      & ~M.ticker.str.contains(r"[-./]", regex=True)]
M = M.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"], keep="last")
g = M.groupby("ticker", sort=False)
M["next_date"] = g.date.shift(-1)
for c in ["open", "close", "vwap30", "vwap_open30"]:
    M["next_" + c] = g[c].shift(-1)
ok = (M.next_date - M.date).dt.days.between(1, 5)
M = M[ok].copy()
M["r_trd"] = (M.next_open / M.close - 1) * 1e4
M["r_mid_open"] = (M.next_open / M.vwap30 - 1) * 1e4
M["r_mid_mid"] = (M.next_vwap30 / M.vwap30 - 1) * 1e4
M["r_open_mid"] = (M.next_vwap30 / M.next_open - 1) * 1e4
M["cm_proxy"] = (M.close / M.vwap30 - 1) * 1e4
for c in ["r_trd", "r_mid_open", "r_mid_mid", "r_open_mid", "cm_proxy"]:
    M.loc[M[c].abs() > 4000, c] = np.nan
# merge proxy scores 2021-2025 (test period; 2020 is validation)
S = pd.concat([pd.read_parquet(f"{CACHE}/scores_proxy_{y}.parquet")
               for y in range(2021, 2026)], ignore_index=True)
U = M.merge(S, on=["date", "ticker"], how="inner")
log("minute universe", len(U), "days", U.date.nunique(),
    U.date.min(), U.date.max(), "per day", round(len(U) / U.date.nunique()))
U = deciles(U, "score_proxy")
tab = U.groupby("dec")[["r_trd", "r_mid_open", "r_mid_mid", "r_open_mid",
                        "cm_proxy"]].mean()
tab.to_csv(f"{RES}/minute_deciles_proxy.csv")
print(tab.round(1).to_string())
rows = []
for name, s in [("all", U), ("px5", U[U.close >= 5]),
                ("illiq", U[U.dvol < 2.5e5]), ("liq", U[U.dvol >= 1e6])]:
    s = deciles(s, "score_proxy") if name != "all" else s
    d = daily_ls(s, ["r_trd", "r_mid_open", "r_mid_mid", "r_open_mid", "cm_proxy"])
    for c, t in d.items():
        mu, tt, n = nw(t.LS)
        rows.append(dict(sample=name, ret=c, LS_bp=mu, t=tt, n_days=n,
                         D10=t.D10.mean(), D1=t.D1.mean()))
    log(name, {c: round(nw(t.LS)[0], 1) for c, t in d.items()})
pd.DataFrame(rows).to_csv(f"{RES}/minute_decomp.csv", index=False)
print(pd.DataFrame(rows).round(2).to_string(index=False))
