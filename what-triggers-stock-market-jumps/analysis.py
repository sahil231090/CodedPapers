"""Independent analysis of authors' posted US jump codings + French daily market.
Replicates US columns of Table 1, up/down asymmetry, Fed-put Table 4 (US),
clarity trend/regression, post-jump volatility (Table 6 cols 1-3 analogue,
French 1926+ returns vs paper CRSP 1900+), MP-vs-other vol by horizon.
Writes results/*.csv and results/summary.json. Progress-logged, cached inputs.
"""
import json, os, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, RES = os.path.join(HERE, "data"), os.path.join(HERE, "results")
CATS = ["commodities","corporate","elections","ERP/CC","foreign","govspend",
        "Trade Policy","macro","monetary","No Article","Other NP","Other Policy",
        "Regulation","sovmil","taxes","terror","unknown"]
LABELS = {"commodities":"Commodities","corporate":"Corporate Earnings & Outlook",
 "elections":"Elections & Political Transitions","ERP/CC":"Exchange Rate Policy & Capital Controls",
 "foreign":"Foreign Stock Markets","govspend":"Government Spending","Trade Policy":"International Trade Policy",
 "macro":"Macroeconomic News & Outlook","monetary":"Monetary Policy & Central Banking",
 "No Article":"No Article Found","Other NP":"Other Non-Policy","Other Policy":"Other Policy",
 "Regulation":"Regulation","sovmil":"Sovereign Military & Security Actions","taxes":"Taxes",
 "terror":"Terrorist Attacks & Non-State Violence","unknown":"Unknown & No Explanation"}
PAPER_T1 = {  # Table 1 US 1900-2023 / 1980-2023, percent
 "macro":(23.58,34.73),"corporate":(11.21,14.48),"sovmil":(9.28,3.02),
 "monetary":(7.65,11.88),"govspend":(6.53,7.68),"commodities":(5.53,1.82),
 "Regulation":(4.11,0.88),"Other NP":(4.20,6.20),"elections":(2.36,1.53),
 "Other Policy":(2.65,1.99),"taxes":(1.68,1.02),"ERP/CC":(1.05,0.80),
 "Trade Policy":(0.89,1.43),"foreign":(0.98,1.04),"terror":(0.46,0.96),
 "unknown":(17.42,10.54),"No Article":(0.42,0.00)}

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def ols(y, X, names):
    X = np.column_stack([np.ones(len(y))] + X)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    XtXi = np.linalg.pinv(X.T @ X)
    meat = X.T @ (X * resid[:, None] ** 2)
    cov = XtXi @ meat @ XtXi * len(y) / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(cov))
    return {n: (float(b), float(s)) for n, b, s in zip(["const"] + names, beta, se)}, \
           float(1 - resid.var() / y.var()), len(y)

def load():
    j = pd.read_csv(os.path.join(DATA, "wsj_jumps.csv"))
    j["date"] = pd.to_datetime(j["date"], format="%Y_%m_%d")
    j = j.sort_values("date").reset_index(drop=True)
    ff = pd.read_csv(os.path.join(DATA, "F-F_Research_Data_Factors_daily.csv"),
                     skiprows=4, index_col=0)
    ff = ff[pd.to_numeric(ff.index, errors="coerce").notna()]
    ff.index = pd.to_datetime(ff.index.astype(int).astype(str), format="%Y%m%d")
    mkt = (ff["Mkt-RF"] + ff["RF"]) / 100.0
    mkt = mkt[(mkt.index >= "1926-07-01") & (mkt.index <= "2023-12-31")].rename("ret")
    return j, mkt

def main():
    os.makedirs(RES, exist_ok=True)
    j, mkt = load(); log(f"jumps {len(j)} {j.date.min().date()}..{j.date.max().date()}; mkt days {len(mkt)}")
    S = {}

    # Table 1 US columns
    rows = []
    for c in CATS:
        rows.append(dict(category=LABELS[c], ours_1900_2023=100*j[c].mean(),
            paper_1900_2023=PAPER_T1[c][0],
            ours_1980_2023=100*j.loc[j.date.dt.year>=1980, c].mean(),
            paper_1980_2023=PAPER_T1[c][1]))
    t1 = pd.DataFrame(rows).sort_values("ours_1900_2023", ascending=False)
    t1.to_csv(f"{RES}/table1_us.csv", index=False)
    S["n_jumps"] = int(len(j)); S["n_1980plus"] = int((j.date.dt.year>=1980).sum())
    S["table1_max_abs_diff_pp"] = float(max(abs(t1.ours_1900_2023-t1.paper_1900_2023).max(),
                                            abs(t1.ours_1980_2023-t1.paper_1980_2023).max()))
    S["policy_share_pct"] = float(100*j["policy"].mean())
    S["unknown_pct"] = float(100*j["unknown"].mean())
    S["unknown_1980plus_pct"] = float(100*j.loc[j.date.dt.year>=1980,"unknown"].mean())

    # Up/down asymmetry
    asym = []
    for c in CATS:
        up, dn = j.loc[j["return"]>0, c].sum(), j.loc[j["return"]<0, c].sum()
        asym.append(dict(category=LABELS[c], up_weight=up, down_weight=dn,
                         ratio=up/dn if dn>0 else np.nan))
    pd.DataFrame(asym).sort_values("ratio", ascending=False).to_csv(f"{RES}/up_down_asymmetry.csv", index=False)
    mpgs_up = j.loc[j["return"]>0, ["monetary","govspend"]].sum().sum()
    mpgs_dn = j.loc[j["return"]<0, ["monetary","govspend"]].sum().sum()
    S["mpgs_up_down_ratio"] = float(mpgs_up/mpgs_dn)   # paper 2.3
    S["up_share_jumps"] = float((j["return"]>0).mean())

    # Jumps per year, policy/non-policy/unknown (Fig 4 analogue)
    j["yr"] = j.date.dt.year
    yearly = j.groupby("yr").agg(n=("return","size"), policy=("policy","mean"),
        unknown=("unknown","mean"), clarity=("clarity","mean"),
        up=("return", lambda s: (s>0).mean())).reset_index()
    yearly = yearly.set_index("yr").reindex(range(1900,2024)).fillna({"n":0}).reset_index()
    yearly.to_csv(f"{RES}/yearly.csv", index=False)
    S["jumps_2020"] = int((j.yr==2020).sum())
    S["jumps_per_year_2012_2019"] = float(yearly.set_index("yr").loc[2012:2019,"n"].mean())
    dec = j.groupby(j.yr//10*10).agg(n=("return","size"), unknown=("unknown","mean"),
        clarity=("clarity","mean"), policy=("policy","mean"), macro=("macro","mean"),
        monetary=("monetary","mean"), govspend=("govspend","mean")).reset_index(names="decade")
    dec.to_csv(f"{RES}/by_decade.csv", index=False)

    # Clarity regression on categories (paper p.23)
    j["otherpol"] = j[["Regulation","elections","taxes","ERP/CC","Trade Policy","Other Policy"]].sum(axis=1)
    sub = j.dropna(subset=["clarity"])
    coef, r2, n = ols(sub["clarity"].values,
        [sub[c].values for c in ["monetary","govspend","sovmil","otherpol","unknown"]],
        ["MP","GS","SovMil","OtherPolicy","Unknown"])
    S["clarity_reg"] = {k: v[0] for k,v in coef.items()}; S["clarity_reg_r2"] = r2; S["clarity_reg_n"] = n
    # clarity trend
    coef_t, _, _ = ols(sub["clarity"].values, [(sub.yr.values-1900)/100.0], ["per_century"])
    S["clarity_trend_per_century"] = coef_t["per_century"][0]

    # Daily panel from French returns; jump codings merged (1926+)
    d = mkt.to_frame().reset_index(names="date")
    jj = j[["date","monetary","govspend","clarity","unknown"]].copy()
    d = d.merge(jj, on="date", how="left")
    d["is_jump"] = d["monetary"].notna()
    for c in ["monetary","govspend"]: d[c] = d[c].fillna(0)
    d["net_mpgs"] = np.where(d.ret>0, d.monetary+d.govspend, -(d.monetary+d.govspend))
    d["cum66"] = d.ret.shift(1).rolling(66).apply(lambda s: np.prod(1+s)-1, raw=True)
    S["jump_share_days_1926plus"] = float(d.is_jump.mean())
    S["absret_share_jumps"] = float(d.loc[d.is_jump,"ret"].abs().sum()/d.ret.abs().sum())
    S["sqret_share_jumps"] = float((d.loc[d.is_jump,"ret"]**2).sum()/(d.ret**2).sum())

    # Table 4 Panel A analogue (paper: US 1900-2023; ours French 1926-2023)
    out = {}
    for label, frame in [("jump_days", d[d.is_jump]), ("all_days", d)]:
        f = frame.dropna(subset=["cum66"])
        neg = np.minimum(f.cum66.values, 0); pos = np.maximum(f.cum66.values, 0)
        # paper spec: cum66 x 1[neg], cum66 x 1[pos], 1[pos]
        coef, r2, n = ols(f.net_mpgs.values, [neg, pos, (f.cum66.values>0).astype(float)],
                          ["cum66_neg","cum66_pos","pos_ind"])
        out[label] = {k: v[0] for k,v in coef.items()}; out[label]["n"] = n; out[label]["r2"] = r2
    S["table4_us_french1926"] = out
    # bin scatter data
    f = d.dropna(subset=["cum66"]).copy()
    f["bin"] = pd.qcut(f.cum66, 20, duplicates="drop")
    f.groupby("bin", observed=True).agg(cum66=("cum66","mean"),
        net_mpgs_jumpdays=("net_mpgs", lambda s: s[f.loc[s.index,"is_jump"]].mean()),
        net_mpgs_all=("net_mpgs","mean"), n=("ret","size")).reset_index(drop=True) \
        .to_csv(f"{RES}/put_binscatter.csv", index=False)

    # Table 6 cols 1-3 analogue: post-jump 5d vol on clarity (jump days, French)
    d["post5vol"] = (d.ret.shift(-1)**2).rolling(5).sum().shift(-4) * 10000
    d["har1"] = d.ret.shift(1)**2; d["har5"] = (d.ret.shift(1)**2).rolling(5).mean()
    d["har22"] = (d.ret.shift(1)**2).rolling(22).mean()
    jd = d[d.is_jump].dropna(subset=["post5vol","clarity"])
    c1,_,n1 = ols(jd.post5vol.values, [jd.clarity.values], ["clarity"])
    c2,_,_ = ols(jd.post5vol.values, [jd.clarity.values,
        np.maximum(jd.ret.values,0), np.minimum(jd.ret.values,0)], ["clarity","ret_pos","ret_neg"])
    jd3 = jd.dropna(subset=["har1","har5","har22"])
    c3,_,_ = ols(jd3.post5vol.values, [jd3.clarity.values,
        np.maximum(jd3.ret.values,0), np.minimum(jd3.ret.values,0),
        jd3.har1.values*10000, jd3.har5.values*10000, jd3.har22.values*10000],
        ["clarity","ret_pos","ret_neg","har1","har5","har22"])
    S["table6_clarity_vol"] = dict(col1=c1["clarity"], col2=c2["clarity"], col3=c3["clarity"], n=int(n1))

    # Fig 9 analogue: MP vs other jump post vol by horizon (all days, HAR controls)
    d["mp"] = d.monetary; d["other"] = np.where(d.is_jump, 1-d.monetary, 0)
    rows = []
    for h in range(1, 23):
        d["y"] = (d.ret.shift(-1)**2).rolling(h).sum().shift(-(h-1)) / h * 10000
        f = d.dropna(subset=["y","har1","har5","har22"])
        coef,_,_ = ols(f.y.values, [np.maximum(f.ret.values,0), np.minimum(f.ret.values,0),
            f.har1.values*10000, f.har5.values*10000, f.har22.values*10000,
            f.mp.values, f.other.values], ["ret_pos","ret_neg","har1","har5","har22","MP","Other"])
        rows.append(dict(h=h, MP=coef["MP"][0], MP_se=coef["MP"][1],
                         Other=coef["Other"][0], Other_se=coef["Other"][1]))
    hv = pd.DataFrame(rows); hv.to_csv(f"{RES}/postjump_vol_horizon.csv", index=False)
    S["fig9_h10_MP_minus_Other"] = float(hv.loc[hv.h==10,"MP"].iloc[0]-hv.loc[hv.h==10,"Other"].iloc[0])

    # Return-bin MP+GS share (Fig 7 analogue)
    j["mpgs"] = j.monetary + j.govspend
    bins = [-1,-0.07,-0.05,-0.04,-0.03,-0.025,0.025,0.03,0.04,0.05,0.07,1]
    j["rbin"] = pd.cut(j["return"], bins)
    j.groupby("rbin", observed=True).agg(n=("return","size"), mpgs_share=("mpgs","mean"),
        unknown=("unknown","mean")).reset_index().to_csv(f"{RES}/return_bins.csv", index=False)

    with open(f"{RES}/summary.json","w") as fh: json.dump(S, fh, indent=1, default=float)
    log(json.dumps(S, indent=1, default=float))

if __name__ == "__main__":
    main()
