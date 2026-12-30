import os, gc
import numpy as np, pandas as pd
from analysis import *

# executable return: entry pays CS half-spread (long) / receives bid (short leg
# return measured as long return of D1 minus half-spread); LS exec = LS - avg half-spreads
rows, daily_all = [], {}
for score_col, tag in [("score_proxy", "proxy"), ("score_closeloc", "closeloc")]:
    frames = []
    for y in range(2021, 2026):
        u = load_year(y)
        u["exec_long"] = u.r_trd - u.cs_spread_bp / 2  # long-leg only; LS fixed below
        frames.append(u[["date", "ticker", "close", "dvol20", "mcap", "r_trd", "r_cc",
                         "r_oc", "exec_long", "cs_spread_bp", "close_loc", "range_bp",
                         "c_vwap_bp", score_col]].copy())
        log(tag, y, len(u)); del u; gc.collect()
    U = pd.concat(frames, ignore_index=True); del frames; gc.collect()
    U = deciles(U, score_col)
    # decile table
    tab = U.groupby("dec")[["r_trd", "r_cc", "r_oc", "close_loc", "range_bp",
                            "c_vwap_bp", "cs_spread_bp"]].mean()
    tab.to_csv(f"{RES}/deciles_{tag}.csv")
    log(tag, "decile LS trade", round(tab.r_trd.iloc[9] - tab.r_trd.iloc[0], 1))
    samples = {
        "all_EW": (U, None),
        "px5_EW": (U[U.close >= 5], None),
        "illiq_EW": (U[U.dvol20 < 2.5e5], None),
        "liq_EW": (U[U.dvol20 >= 1e6], None),
    }
    # size groups by mcap rank within day (need mcap present)
    Um = U[U.mcap.notna() & (U.mcap > 0)].copy()
    Um["mcap_pct"] = Um.groupby("date").mcap.rank(pct=True)
    samples["size_bot30_EW"] = (deciles(Um[Um.mcap_pct <= 0.3], score_col), None)
    samples["size_top30_EW"] = (deciles(Um[Um.mcap_pct > 0.7], score_col), None)
    samples["size_top30_VW"] = (deciles(Um[Um.mcap_pct > 0.7], score_col), "mcap")
    samples["all_VW"] = (Um, "mcap")
    for name, (s, w) in samples.items():
        if "size" not in name and name != "all_VW":
            s = deciles(s, score_col) if name != "all_EW" else s
        d = daily_ls(s, ["r_trd", "r_cc", "r_oc", "exec_long", "cs_spread_bp"], weight=w)
        # Executable LS approx: pay CS half-spread on entry on BOTH legs:
        # LS_exec = LS_trade - h_D10 - h_D1. (Exact paper formula also has the
        # close-vs-mid offset; CS spread is our quoted-spread proxy.)
        d["exec_long"]["LS"] = (d["r_trd"].LS - d["cs_spread_bp"].D10 / 2
                                - d["cs_spread_bp"].D1 / 2)
        del d["cs_spread_bp"]
        for c, t in d.items():
            mu, tt, n = nw(t.LS)
            rows.append(dict(score=tag, sample=name, ret=c, LS_bp=mu, t=tt, n_days=n,
                             D10=t.D10.mean(), D1=t.D1.mean()))
        if name in ("all_EW", "size_top30_VW"):
            for c, t in d.items():
                daily_all[f"{tag}_{name}_{c}"] = t.LS.rename(f"{tag}_{name}_{c}")
        log(tag, name, "LS trade", round(nw(d['r_trd'].LS)[0], 1),
            "exec", round(nw(d['exec_long'].LS)[0], 1))
    # yearly LS (all EW, trade)
    d = daily_ls(U, ["r_trd"])["r_trd"]
    yr = d.groupby(d.index.year).LS.agg(["mean", "count"])
    yr.to_csv(f"{RES}/yearly_{tag}.csv")
    log(tag, "yearly\n", yr.round(1).to_string())
    del U, Um; gc.collect()

R = pd.DataFrame(rows)
R.to_csv(f"{RES}/headline.csv", index=False)
print(R.round(2).to_string(index=False))
daily = pd.concat(daily_all.values(), axis=1)
daily.to_csv(f"{RES}/daily_ls.csv")
# FF6 alphas (factors dated t+1: shift factor date back one trading day approx by
# merging portfolio date+1 calendar via next factor date)
fac = fetch_factors()
log("factors", fac.shape, fac.date.min(), fac.date.max())
fac_next = fac.copy()
fac_next["date"] = fac_next.date.shift(-1)  # portfolio formed t earns factor t+1 row
# above: row dated t carries t+1 factors? shift(-1) moves date earlier: row with
# factors of t+1 gets date t. Correct.
arows = []
for c in daily.columns:
    a, t, n = ff6_alpha(daily[c], fac_next.dropna())
    arows.append(dict(series=c, alpha_bp=a, t=t, n=n))
A = pd.DataFrame(arows); A.to_csv(f"{RES}/ff6_alpha.csv", index=False)
print(A.round(2).to_string(index=False))
