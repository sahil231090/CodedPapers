#!/usr/bin/env python3
import os, json
import numpy as np, pandas as pd
import backtest as bt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE=bt.BASE
RESULTS=bt.RESULTS
wf={ (k.split("|")[0],int(k.split("|")[1])):v for k,v in json.load(open(os.path.join(RESULTS,"backtest_wf_thresholds.json"))).items()}

rows=[]
for c in [4,5,6,7,8,10]:
    tr=bt.run_config({s:float(c) for s in bt.ASSETS},latency_s=5,horizon_min=15,fee_bp=5.0)
    rows.append(bt.metrics(tr,f"fixed c={c} H15 taker5"))
for H in [10,30,45]:
    tr=bt.run_config(wf,latency_s=5,horizon_min=H,fee_bp=5.0)
    rows.append(bt.metrics(tr,f"WF H{H}m taker5"))
# gross-only main
tr=bt.run_config(wf,latency_s=5,horizon_min=15,fee_bp=5.0)
g=tr.copy(); g["net_bp"]=g.gross_bp
rows.append(bt.metrics(g,"WF H15 GROSS (zero costs)"))
extra=pd.DataFrame(rows); extra.to_csv(os.path.join(RESULTS,"backtest_summary_extra.csv"),index=False)
print(extra[["label","n","gross_bp","net_bp","net_t","hit","total_net_pct"]].round(2).to_string())

# --- fade on recross: enter when |T| falls back below c after crossing up ---
def simulate_recross(sym,date,c,latency_s=5,horizon_min=15,fee_bp=5.0):
    d=bt.DATA[(sym,date)]; t,T,sig,px=d["t"],d["TT"],d["sig"],d["px"]
    logpx=np.log(px); aT=np.abs(T); trades=[]; busy=-1; i=1
    while i<len(t):
        if aT[i-1]<c<=aT[i] and t[i]>=busy:
            s=np.sign(T[i]); j=i
            # wait until |T| back below c (burst over), max 30 min
            while j<len(t) and aT[j]>=c and t[j]-t[i]<=1800: j+=1
            if j>=len(t) or aT[j]>=c: i=j+1; continue
            e=np.searchsorted(t,t[j]+latency_s); k=np.searchsorted(t,t[e]+horizon_min*60) if e<len(t) else len(t)
            if k>=len(t): break
            gross=-s*(logpx[k]-logpx[e])*1e4
            cost=2*(fee_bp+bt.HALF_SPREAD_BP[sym])
            trades.append(dict(sym=sym,date=date,year=int(date[:4]),sign=int(s),sig=sig[e],
                               gross_bp=gross,cost_bp=cost,net_bp=gross-cost,horizon=horizon_min))
            busy=t[k]; i=k
        else:
            i+=1
    return trades

for H in [5,15,60]:
    trs=[]
    for (sym,date) in sorted(bt.DATA):
        c=wf.get((sym,int(date[:4])))
        if c: trs+=simulate_recross(sym,date,c,horizon_min=H)
    tr=pd.DataFrame(trs)
    m=bt.metrics(tr,f"WF recross-entry H{H}m taker5")
    print({k:(round(v,3) if isinstance(v,float) else v) for k,v in m.items()})
    tr.to_csv(os.path.join(RESULTS,f"backtest_trades_recross_H{H}.csv"),index=False)

# breakeven fees main
tr=bt.run_config(wf,latency_s=5,horizon_min=15,fee_bp=5.0)
spread_rt=(tr.cost_bp-10).mean()
print(f"main gross {tr.gross_bp.mean():.2f}bp spreadRT {spread_rt:.2f}bp breakeven taker fee/side {(tr.gross_bp.mean()-spread_rt)/2:.2f}bp")
print(f"gross t (day-cluster): ", bt.metrics(g,'g')['net_t'])

# ---------- figures ----------
plt.rcParams.update({"font.size":12})
# equity curves: gross vs taker5 vs maker0 delta0, vol-target
def equity(tr):
    w=np.clip(0.0025/(tr.sig*np.sqrt(tr.horizon)),0,3)/6
    daily=(w*tr.net_bp/1e4).groupby(tr.date).sum()
    days=sorted(set(d for _,d in bt.DATA))
    daily=daily.reindex(days).fillna(0)
    return pd.to_datetime(days),(1+daily).cumprod()
fig,ax=plt.subplots(figsize=(10,5.5))
for label,kw,netcol in [("gross (no costs)",dict(fee_bp=5.0),"gross_bp"),
                        ("taker 5bp/side",dict(fee_bp=5.0),"net_bp"),
                        ("taker 2bp/side",dict(fee_bp=2.0),"net_bp"),
                        ("maker 0bp entry, taker exit",dict(fee_bp=5.0,maker_delta_bp=0.0,maker_fee_bp=0.0),"net_bp")]:
    tr=bt.run_config(wf,latency_s=5,horizon_min=15,**kw)
    if netcol=="gross_bp": tr=tr.assign(net_bp=tr.gross_bp)
    x,y=equity(tr); ax.plot(x,y,label=label,lw=2)
ax.axhline(1,color="k",lw=0.8); ax.legend(); ax.grid(alpha=.3)
ax.set_ylabel("equity (sampled days only)"); ax.set_title("Fade drift bursts, WF thresholds, H=15m, vol-targeted\n15th-of-month sampled days 2021-2026, 6 assets")
fig.tight_layout(); fig.savefig(os.path.join(BASE,"fig_equity.png"),dpi=150)

grid=pd.read_csv(os.path.join(RESULTS,"backtest_grid_latency_horizon.csv"))
piv=grid.pivot_table(index="label",values="gross_bp")
lat=[0,5,30,60]; H=[5,15,60]
M=np.array([[grid[grid.label==f"lat{l}s H{h}m"].gross_bp.iloc[0] for h in H] for l in lat])
fig,ax=plt.subplots(figsize=(7,5))
im=ax.imshow(M,cmap="RdYlGn",vmin=-2,vmax=6)
ax.set_xticks(range(3),[f"H={h}m" for h in H]); ax.set_yticks(range(4),[f"lat {l}s" for l in lat])
for i in range(4):
    for j in range(3): ax.text(j,i,f"{M[i,j]:.1f}",ha="center",va="center",fontsize=13)
ax.set_title("Gross bp/trade by latency x horizon\n(costs ~13bp RT taker, for scale)")
fig.colorbar(im); fig.tight_layout(); fig.savefig(os.path.join(BASE,"fig_latency_horizon.png"),dpi=150)

tr=bt.run_config(wf,latency_s=5,horizon_min=15,fee_bp=5.0)
by=tr.groupby("sym").agg(gross=("gross_bp","mean"),n=("gross_bp","size"))
fig,ax=plt.subplots(figsize=(9,5))
ax.bar(by.index,by.gross,color=["tab:green" if v>13 else "tab:red" for v in by.gross])
ax.axhline(13.1,color="k",ls="--",label="avg round-trip cost ~13bp")
for i,(s,r) in enumerate(by.iterrows()): ax.text(i,r.gross+0.4,f"{r.gross:.1f}bp\nn={int(r.n)}",ha="center")
ax.set_ylabel("gross bp/trade"); ax.set_ylim(0,27); ax.legend(); ax.grid(axis="y",alpha=.3)
ax.set_title("Gross edge by asset (main config) vs costs")
fig.tight_layout(); fig.savefig(os.path.join(BASE,"fig_by_asset.png"),dpi=150)
print("figures done")
