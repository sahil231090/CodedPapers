import sys, json
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from trading import *
from trading import _variant_configs
from pathlib import Path
OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(parents=True, exist_ok=True)
from dataclasses import replace
data=load_data()
ti=np.load(WORK/"test_idx.npy")
def probs_test(name):
    return probs_from_survival(np.load(WORK/f"pred_{name}.npy"),ti,data.rows)
def probs_inner(name):
    S=np.load(WORK/f"inner_pred_{name}.npy"); p=np.full(len(data.rows),np.nan)
    m=~np.isnan(S[:,4]); p[m]=1-S[m,4]; return p
scheds={}
for strat,name in [("model","ABCDx"),("mech","M")]:
    sched,tab=choose_tau_prior_year(data,probs_inner(name),strategy=strat,years=range(2017,2027))
    scheds[strat]=sched; print(strat,"tau",sched,flush=True)
    tab.to_csv(OUT/f"tau_table_{strat}.csv")
bases={"model":TradingConfig(),"mech":TradingConfig(),"dc":TradingConfig(),"bh":TradingConfig(annual_reset="none")}
kw={"model":dict(probs=probs_test("ABCDx"),tau=scheds["model"]),
    "mech":dict(probs=probs_test("M"),tau=scheds["mech"]),"dc":{},"bh":{}}
rows=[]; rets={}
for strat,base in bases.items():
    for vname,cfg in _variant_configs(base).items():
        res=run_strategy(data,strat,config=cfg,**kw[strat])
        m=res.metrics; rows.append(dict(strategy=strat,variant=vname,**{k:m[k] for k in
          ["ann_return","ann_return_geo","sharpe","max_dd","vol","held_fraction","n_trades","turnover_oneway_pa"]}))
        if vname=="main": rets[strat]=res.returns
        print(strat,vname,round(m["ann_return"]*100,2),round(m["sharpe"],3),round(m["max_dd"]*100,1),flush=True)
pd.DataFrame(rows).to_csv(OUT/"trading_phase2.csv",index=False)
pd.DataFrame(rets).to_parquet(WORK/"trading_returns.parquet")
out={"tau":{k:{str(y):v for y,v in s.items()} for k,s in scheds.items()}}
for a,b in [("model","dc"),("model","bh"),("model","mech")]:
    out[f"boot_{a}-{b}"]=paired_block_bootstrap(rets[a],rets[b],n_boot=2000,seed=0)
    print(a,b,out[f"boot_{a}-{b}"],flush=True)
sharpes=[r["sharpe"] for r in rows]
out["psr_model"]=psr(rets["model"])
out["dsr16_model"]=dsr(rets["model"],16,sr_trials_ann=sharpes)
out["dsr_all_model"]=dsr(rets["model"],len(sharpes),sr_trials_ann=sharpes)
out["n_config_sharpes"]=len(sharpes)
print(out["psr_model"],out["dsr16_model"],out["dsr_all_model"])
json.dump(out,open(OUT/"trading_phase2.json","w"),indent=1,default=float)
