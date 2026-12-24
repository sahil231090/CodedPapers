"""Table 14 subsamples: ABCDx vs M and vs KM within test-row slices.
Point C/IBS per slice (year-stratified C restricted to slice rows);
paired block bootstrap CIs deferred to bootstrap_phase2 arrays if needed."""
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from models import WORK, OUT, ibs_contrib, uno_c
rows=pd.read_parquet(WORK/"rows.parquet"); ti=np.load(WORK/"test_idx.npy")
te=rows.iloc[ti].reset_index(drop=True)
G={int(k):np.array(v) for k,v in json.load(open(WORK/"G_by_year.json")).items()}
preds={n:np.load(WORK/f"pred_{n}.npy") for n in ["ABCDx","M","KM"]}
# UPCoM-only banks: banks never in VN30 and venue UPCOM in panel
panel=pd.read_parquet(WORK/"panel_universe.parquet")
venues=panel.groupby("ticker").venue.unique()
upcom_only=[t for t,v in venues.items() if set(v)=={"UPCOM"}]
slices={
 "2017-2019":te.year.between(2017,2019).values,
 "2020-2021":te.year.between(2020,2021).values,
 "2022":(te.year==2022).values,
 "2023-2026":te.year.between(2023,2026).values,
 "Banks":te.is_bank.values,
 "VN30 non-banks":(te.is_vn30&~te.is_bank).values,
 "Without UPCoM-only banks":~te.ticker.isin(upcom_only).values,
 "Known limits, no close at limit":((te.limit_known_5==1)&(te.close_at_limit==0)).values,
}
out=[]
for name,m in slices.items():
    sub=te[m].reset_index(drop=True)
    row=dict(slice=name,rows=int(m.sum()))
    for mod in preds:
        S=preds[mod][m]
        c,_=uno_c(sub,1-S[:,19],G)
        ibs=np.average([ibs_contrib(sub[sub.year==y],S[sub.year.values==y],G[y]).mean()
                        for y in sorted(sub.year.unique())],
                       weights=[(sub.year==y).sum() for y in sorted(sub.year.unique())])
        row[f"C_{mod}"]=c; row[f"IBS_{mod}"]=ibs
    row["dC_vs_M"]=row["C_ABCDx"]-row["C_M"]; row["dIBS_vs_M"]=row["IBS_ABCDx"]-row["IBS_M"]
    row["dIBS_vs_KM"]=row["IBS_ABCDx"]-row["IBS_KM"]
    out.append(row); print(row,flush=True)
pd.DataFrame(out).to_csv(OUT/"subsamples_phase2.csv",index=False)
