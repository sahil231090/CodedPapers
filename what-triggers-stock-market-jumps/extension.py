"""Extension: US jump codings 2023+ from WSJ archive headlines (labelled).

Authors' posted WSJ codings end in 2022 (no US jumps in 2023). We identify
jump days 2023+ from French daily market returns (|ret| >= 2.5%, same
threshold) and code each from WSJ archive-page headlines for the jump day
and next day (the authors' source; ~120 headlines/day, median). Headlines
were collected locally by the repo owner from WSJ archive pages and are
NOT redistributed here -- only codings and short attributed evidence
notes. Readers with their own WSJ access can fetch the same archive
dates; no fetch script is provided (WSJ robots.txt disallows automated
collection).

Validation: same coding from WSJ headlines on 21 known 2019-2022 jumps
(authors' shares not used in coding) matches the authors' primary
category 57% (12/21), mean share overlap 0.57 -- up from 43%/0.42 for an
earlier CNBC/squawk-headline version (kept as robustness below). Still
single-coder vs the authors' multiple WSJ reads, and our policy share
overshoots (52% vs 37% in validation) while unknown undershoots
(4% vs 13%): levels are indicative, direction is the finding.
"""
import json, os, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, RES = os.path.join(HERE, "data"), os.path.join(HERE, "results")
CATS = ["commodities","corporate","elections","ERP/CC","foreign","govspend",
        "Trade Policy","macro","monetary","No Article","Other NP","Other Policy",
        "Regulation","sovmil","taxes","terror","unknown"]
POLICY = ["monetary","govspend","Regulation","elections","taxes","ERP/CC",
          "Trade Policy","Other Policy","sovmil"]  # incl. sovmil: matches sheet 'policy'

# Earlier CNBC/squawk codings, kept as robustness
CNBC_CODINGS = [
 ("2024-08-05","macro","ERP/CC",2,2,"HF Selma (CNBC)",
  "global sell-off; jobs shock Friday; yen carry unwind (CNBC market wrap)"),
 ("2024-11-06","elections","taxes",3,3,"HF Selma (CNBC)",
  "post-election rally; friendlier regulatory environment and lower taxes expected (CNBC)"),
 ("2024-12-18","monetary","macro",3,3,"HF Selma (CNBC)",
  "Dow fell 2.6% after Fed changed its 2025 rate outlook (CNBC)"),
 ("2025-03-10","Trade Policy","macro",2,2,"HF Selma (CNBC)",
  "investors concerned about Trump tariffs and economic uncertainty; slowdown fears (CNBC)"),
 ("2025-04-03","Trade Policy","macro",3,3,"HF Selma (CNBC)",
  "stocks cratered following Trump's rollout of new tariffs (CNBC)"),
 ("2025-04-04","Trade Policy","macro",3,3,"HF Selma (CNBC)",
  "China hit back with retaliatory tariffs; trade war escalating (CNBC)"),
 ("2025-04-09","Trade Policy","macro",3,3,"HF Selma (CNBC)",
  "Trump issued 90-day pause on most reciprocal tariffs; historic rally (CNBC)"),
 ("2025-04-10","Trade Policy","macro",3,3,"HF Selma (CNBC)",
  "White House clarified 125% tariffs on China plus 20% levy (CNBC)"),
 ("2025-04-22","Trade Policy","monetary",3,2,"web-search (Reuters wrap)",
  "Bessent forecast de-escalation in US-China trade tensions; Trump no intention of firing Powell (Reuters)"),
 ("2025-05-12","Trade Policy","macro",3,3,"web-search (AP wrap)",
  "US-China 90-day tariff truce announced; S&P 500 +3.3% (AP)"),
 ("2025-10-10","Trade Policy","macro",3,3,"HF Pugnola (squawk)",
  "Trump: US will impose 100% tariff on China (Telegram squawk, firstsquaw)"),
 ("2026-03-31","sovmil","commodities",2,2,"HF Pugnola (squawk)",
  "Trump says war against Iran won't last much longer; oil futures settle down (squawk)"),
 ("2026-04-08","sovmil","commodities",3,3,"HF Pugnola (squawk)",
  "US-Iran ceasefire agreement; Hormuz passage expected (squawk)"),
 ("2026-06-05","macro","corporate",2,2,"HF Pugnola (squawk)",
  "May payrolls +172k vs +80k consensus, yields up; AI trade weakening (squawk)"),
]
# Earlier CNBC validation codings (21 jumps, Selma snippets only)
CNBC_VALIDATION = {
 '2019-01-04':('unknown','corporate'),'2019-08-05':('Trade Policy','ERP/CC'),
 '2019-08-14':('macro','corporate'),'2019-08-23':('Trade Policy','monetary'),
 '2020-02-24':('macro','unknown'),'2020-03-04':('unknown','elections'),
 '2020-03-12':('macro','Other NP'),'2020-03-20':('macro','govspend'),
 '2020-03-30':('macro','unknown'),'2020-04-17':('corporate','Other Policy'),
 '2020-06-05':('macro','corporate'),'2020-10-28':('macro','elections'),
 '2021-01-27':('corporate','Other NP'),'2022-03-07':('sovmil','commodities'),
 '2022-04-29':('monetary','corporate'),'2022-05-09':('monetary','macro'),
 '2022-06-13':('monetary','macro'),'2022-07-19':('corporate','unknown'),
 '2022-10-03':('unknown','corporate'),'2022-10-13':('macro','monetary'),
 '2022-11-30':('monetary','corporate')}

# WSJ-archive codings (primary): date, primary, secondary, ease, confidence, source, evidence
CODINGS = [
 ('2024-08-05','macro','ERP/CC',2,2,"WSJ archive headlines",'global rout, Japan carry-trade unwind, Fed rate-cut calculus (WSJ)'),
 ('2024-11-06','elections','taxes',3,3,"WSJ archive headlines",'stocks soar as Trump win reverberates through markets (WSJ)'),
 ('2024-12-18','monetary','macro',3,3,"WSJ archive headlines",'Fed signals slower rate cuts, Dow falls 1100 (WSJ)'),
 ('2025-03-10','Trade Policy','macro',2,2,"WSJ archive headlines",'Nasdaq worst day since 2022, recession weighed, trade war (WSJ)'),
 ('2025-04-03','Trade Policy','macro',3,3,"WSJ archive headlines",'global equities tumble on sweeping US tariffs (WSJ)'),
 ('2025-04-04','Trade Policy','macro',3,3,"WSJ archive headlines",'China hits back with sweeping tariffs, two-day rout (WSJ)'),
 ('2025-04-09','Trade Policy','macro',3,3,"WSJ archive headlines",'tariff pause sparks historic rally (WSJ)'),
 ('2025-04-10','Trade Policy','macro',3,3,"WSJ archive headlines",'stocks tumble as trade-war jitters return, China escalation (WSJ)'),
 ('2025-04-22','Trade Policy','monetary',3,3,"WSJ archive headlines",'stocks rally on tariff-easing hopes; Trump no intention of firing Powell (WSJ)'),
 ('2025-05-12','Trade Policy','macro',3,3,"WSJ archive headlines",'trade thaw sparks stock rally, US-China tariff cuts (WSJ)'),
 ('2025-10-10','Trade Policy','govspend',3,3,"WSJ archive headlines",'Trump 100% China tariff threat wipes out weekly gains; shutdown (WSJ)'),
 ('2026-03-31','sovmil','commodities',3,3,"WSJ archive headlines",'stocks jump on hopes Iran war may soon be over (WSJ)'),
 ('2026-04-08','sovmil','commodities',3,3,"WSJ archive headlines",'stocks jump, oil tumbles on US-Iran cease-fire (WSJ)'),
 ('2026-06-05','corporate','macro',2,2,"WSJ archive headlines",'chip-stock selloff, Nasdaq bloodbath; strong jobs report (WSJ)'),
]
# WSJ validation codings (21 jumps 2019-2022, WSJ headlines only)
VALIDATION = {
 '2019-01-04':('monetary','macro'),
 '2019-08-05':('Trade Policy','ERP/CC'),
 '2019-08-14':('macro','Trade Policy'),
 '2019-08-23':('Trade Policy','monetary'),
 '2020-02-24':('Other NP','macro'),
 '2020-03-04':('elections','Other NP'),
 '2020-03-12':('Other NP','monetary'),
 '2020-03-20':('Other NP','govspend'),
 '2020-03-30':('govspend','monetary'),
 '2020-04-17':('Other Policy','Other NP'),
 '2020-06-05':('macro','corporate'),
 '2020-10-28':('Other NP','elections'),
 '2021-01-27':('Other Policy','corporate'),
 '2022-03-07':('sovmil','commodities'),
 '2022-04-29':('corporate','macro'),
 '2022-05-09':('monetary','macro'),
 '2022-06-13':('monetary','macro'),
 '2022-07-19':('corporate','macro'),
 '2022-10-03':('unknown','taxes'),
 '2022-10-13':('taxes','macro'),
 '2022-11-30':('monetary','macro'),
}

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def share_row(p, s):
    d = {c: 0.0 for c in CATS}; d[p] += 0.75; d[s] += 0.25; return d

def main():
    os.makedirs(RES, exist_ok=True)
    ff = pd.read_csv(os.path.join(DATA, "F-F_Research_Data_Factors_daily.csv"),
                     skiprows=4, index_col=0)
    ff = ff[pd.to_numeric(ff.index, errors="coerce").notna()]
    ff.index = pd.to_datetime(ff.index.astype(int).astype(str), format="%Y%m%d")
    ret = ((ff["Mkt-RF"] + ff["RF"]) / 100).rename("ret")
    log(f"French returns to {ret.index.max().date()}")
    jumps = ret[(ret.index >= "2023-01-01") & (ret.abs() >= 0.025)]
    near = ret[(ret.index >= "2023-01-01") & (ret.abs() >= 0.02) & (ret.abs() < 0.025)]
    log(f"jumps >=2.5% since 2023: {len(jumps)}; near-jumps 2-2.5%: {len(near)}")
    assert [str(d.date()) for d in jumps.index] == [c[0] for c in CODINGS], \
        "coding dates must match identified jump days"
    rows = []
    for (d, p, s, e, c, src, ev) in CODINGS:
        r = dict(date=d, ret_pct=round(100*float(ret[d]), 2), primary=p, secondary=s,
                 ease=e, confidence=c, source=src, evidence=ev)
        r.update(share_row(p, s)); r["policy"] = sum(r[k] for k in POLICY)
        rows.append(r)
    ext = pd.DataFrame(rows)
    ext.to_csv(f"{RES}/extension_codings_2023plus.csv", index=False)
    near.rename("ret_pct").mul(100).round(2).to_csv(f"{RES}/extension_near_jumps.csv",
                                                    index_label="date")

    # Historical comparison from authors' codings
    j = pd.read_csv(os.path.join(DATA, "wsj_jumps.csv"))
    j["date"] = pd.to_datetime(j["date"], format="%Y_%m_%d"); j["yr"] = j.date.dt.year
    periods = {"1980-2022 (authors)": j[j.yr >= 1980],
               "2010s (authors)": j[(j.yr >= 2010) & (j.yr <= 2019)],
               "2019-2022 (authors)": j[j.yr >= 2019]}
    comp = pd.DataFrame({k: 100*v[CATS].mean() for k, v in periods.items()})
    comp["2023+ (ours, n=14)"] = 100*ext[CATS].mean()
    comp = comp.sort_values("2023+ (ours, n=14)", ascending=False)
    comp.round(1).to_csv(f"{RES}/extension_shares_vs_history.csv")

    # Validation scoring
    auth = j.set_index(j.date.dt.strftime("%Y-%m-%d"))
    vrows = []
    for d, (p, s) in VALIDATION.items():
        a = auth.loc[d]; ours = share_row(p, s)
        vrows.append(dict(date=d, our_primary=p, our_secondary=s,
            auth_primary=CATS[int(np.argmax(a[CATS].values.astype(float)))],
            match=p == CATS[int(np.argmax(a[CATS].values.astype(float)))],
            overlap=float(sum(min(ours[c], float(a[c])) for c in CATS)),
            our_policy=sum(ours[k] for k in POLICY), auth_policy=float(a["policy"]),
            our_unknown=ours["unknown"], auth_unknown=float(a["unknown"])))
    v = pd.DataFrame(vrows); v.to_csv(f"{RES}/extension_validation.csv", index=False)

    up = ext[ext.ret_pct > 0]; dn = ext[ext.ret_pct < 0]
    S = dict(
        french_through=str(ret.index.max().date()),
        n_jumps_2023plus=int(len(ext)), n_near=int(len(near)),
        jumps_by_year=ext.assign(yr=pd.to_datetime(ext.date).dt.year)
                         .groupby("yr").size().astype(int).to_dict(),
        trade_policy_share_pct=float(100*ext["Trade Policy"].mean()),
        policy_share_pct=float(100*ext["policy"].mean()),
        unknown_share_pct=float(100*ext["unknown"].mean()),
        mpgs_share_pct=float(100*(ext.monetary+ext.govspend).mean()),
        up_jumps=int(len(up)), down_jumps=int(len(dn)),
        policy_up_weight=float(up.policy.sum()), policy_down_weight=float(dn.policy.sum()),
        ease_mean=float(ext.ease.mean()), confidence_mean=float(ext.confidence.mean()),
        auth_2010s_ease=float(periods["2010s (authors)"].EaseofCoding.mean()),
        auth_2010s_conf=float(periods["2010s (authors)"].JournalistConfidence.mean()),
        auth_2010s_clarity=float(periods["2010s (authors)"].clarity.mean()),
        cnbc_robustness=dict(
            trade_policy_share_pct=float(100*np.mean([share_row(c[1],c[2])["Trade Policy"] for c in CNBC_CODINGS])),
            policy_share_pct=float(100*np.mean([sum(share_row(c[1],c[2])[k] for k in POLICY) for c in CNBC_CODINGS])),
            validation_primary_match=0.4286, validation_mean_overlap=0.4157),
        validation=dict(n=int(len(v)), primary_match=float(v.match.mean()),
                        mean_overlap=float(v.overlap.mean()),
                        our_policy_share=float(v.our_policy.mean()),
                        auth_policy_share=float(v.auth_policy.mean()),
                        our_unknown_share=float(v.our_unknown.mean()),
                        auth_unknown_share=float(v.auth_unknown.mean())))
    with open(f"{RES}/extension_summary.json", "w") as fh:
        json.dump(S, fh, indent=1, default=float)
    log(json.dumps(S, indent=1, default=float))
    print(comp.round(1).to_string())

if __name__ == "__main__":
    main()
