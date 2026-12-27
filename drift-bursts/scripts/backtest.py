#!/usr/bin/env python3
"""Causal fade-the-drift-burst backtest on Binance USD-M perps, 5s eval grid.

Signal: |T| crosses UP through threshold c (causal; no daily-max lookahead).
Fade sign(T). Entry after latency, exit after horizon. One position per asset,
re-arm only after |T| falls below 0.7c (hysteresis) and position closed.
Sample: 15th of month 2020-2026, 5s COR eval cache in $COR_CACHE_DIR (default scripts/cache), built by
build_sample.py / backtest_fetch_extend.py from Binance Vision aggTrades.
Costs: taker fee/side scenarios + half-spread/slippage proxy per asset.
Maker variant: limit fade, fills only if price moves against us by >= delta
within 60s (adverse-selection sensitivity), exit taker.
"""
import os, glob, json, itertools
import numpy as np, pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get("COR_CACHE_DIR", os.path.join(BASE, "cache"))
RESULTS = os.path.join(os.path.dirname(BASE), "results")
ASSETS = ["BTCUSDT","ETHUSDT","SOLUSDT","BNBUSDT","XRPUSDT","DOGEUSDT"]
HALF_SPREAD_BP = {"BTCUSDT":1.0,"ETHUSDT":1.0,"SOLUSDT":2.0,"BNBUSDT":2.0,"XRPUSDT":3.0,"DOGEUSDT":3.0}

def load():
    data = {}  # (sym,date) -> dict arrays
    for sym in ASSETS:
        files = sorted(glob.glob(os.path.join(CACHE,f"{sym}-aggTrades-*_eval.csv")))
        for f in files:
            date = os.path.basename(f).split("-aggTrades-")[1].replace("_eval.csv","")
            df = pd.read_csv(f, header=None, names=["t","TT","mu","sig","px","n"])
            df = df[(df.px>0) & np.isfinite(df.TT)]
            if len(df) < 16000: continue
            data[(sym,date)] = {k: df[k].to_numpy(float) for k in ["t","TT","sig","px"]}
    return data

DATA = load()
print("asset-days:", {s: sum(1 for k in DATA if k[0]==s) for s in ASSETS}, flush=True)

def simulate(sym, date, c, latency_s=5, horizon_min=15, fee_bp=5.0,
             maker_delta_bp=None, maker_fee_bp=2.0, cooldown_min=0):
    """Return list of trades (dicts). fee_bp = taker fee per side in bp."""
    d = DATA[(sym,date)]; t,T,sig,px = d["t"],d["TT"],d["sig"],d["px"]
    logpx = np.log(px)
    trades = []
    armed = True
    busy_until = -1.0
    aT = np.abs(T)
    cross = np.where((aT[:-1] < c) & (aT[1:] >= c))[0] + 1
    below_pref = np.concatenate([[0], np.cumsum(aT < 0.7*c)])
    last_signal_i = 0
    for i in cross:
        if not armed and below_pref[i] - below_pref[last_signal_i] > 0:
            armed = True
        if not armed or t[i] < busy_until: continue
        if True:
            s = np.sign(T[i])
            t_entry_target = t[i] + latency_s
            j = np.searchsorted(t, t_entry_target)
            if j >= len(t): break
            entry_px = px[j]; t_entry = t[j]
            filled = True; fill_t = t_entry
            if maker_delta_bp is not None:
                # limit fade at entry_px; fill only if price trades through
                # against the fade by >= delta within 60s (adverse selection)
                k_end = np.searchsorted(t, t_entry + 60)
                path = px[j:k_end]
                if len(path)==0: filled=False
                else:
                    adverse = s*(np.log(path/entry_px))*1e4  # bp moving with burst
                    hits = np.where(adverse >= maker_delta_bp)[0]
                    if len(hits)==0: filled=False
                    else: fill_t = t[j+hits[0]]
            t_exit_target = fill_t + horizon_min*60
            k = np.searchsorted(t, t_exit_target)
            if k >= len(t):
                armed = False; continue  # no full horizon left today
            gross_bp = -s*(logpx[k]-np.log(entry_px))*1e4
            hs = HALF_SPREAD_BP[sym]
            if maker_delta_bp is None:
                cost_bp = 2*(fee_bp+hs)
            else:
                cost_bp = maker_fee_bp + (fee_bp+hs)  # maker entry (no spread), taker exit
            if filled:
                trades.append(dict(sym=sym,date=date,year=int(date[:4]),c=c,
                    t_signal=t[i],sign=int(s),T=T[i],sig=sig[i],
                    gross_bp=gross_bp,cost_bp=cost_bp,net_bp=gross_bp-cost_bp,
                    horizon=horizon_min,latency=latency_s))
            busy_until = t[k] + cooldown_min*60
            armed = False; last_signal_i = i
    return trades

def run_config(thresholds, **kw):
    """thresholds: dict (sym,year)->c or sym->c"""
    all_tr = []
    for (sym,date) in sorted(DATA):
        c = thresholds.get((sym,int(date[:4])), thresholds.get(sym))
        if c is None: continue
        all_tr += simulate(sym,date,c,**kw)
    return pd.DataFrame(all_tr)

def metrics(tr, label, vol_target=True):
    if len(tr)==0: return dict(label=label,n=0)
    tr = tr.copy()
    # sizing: each asset sleeve = 1/6 equity.
    # vol-target: notional = sleeve * clip(0.0025/(sig*sqrt(H)),0,3)  [0.25% sleeve risk @1sd]
    # equal: notional = sleeve
    if vol_target:
        w = np.clip(0.0025/(tr.sig*np.sqrt(tr.horizon)),0,3)/6.0
    else:
        w = np.full(len(tr),1/6.0)
    tr["w"]=w; tr["pnl"]=w*tr.net_bp/1e4; tr["pnl_gross"]=w*tr.gross_bp/1e4
    sampled_days = sorted(set(d for _,d in DATA))
    daily = tr.groupby("date").pnl.sum().reindex(sampled_days).fillna(0.0)
    eq = (1+daily).cumprod()
    dd = (eq/eq.cummax()-1).min()
    sharpe = daily.mean()/daily.std(ddof=1)*np.sqrt(365) if daily.std(ddof=1)>0 else np.nan
    # day-clustered t-stat on net bp/trade
    g = tr.groupby("date").net_bp.agg(["sum","count"])
    # cluster-robust mean SE approx via day sums
    mu = tr.net_bp.mean(); resid = g["sum"]-mu*g["count"]
    se = np.sqrt((resid**2).sum())/len(tr)
    return dict(label=label,n=len(tr),trades_per_day=len(tr)/len(sampled_days),
        gross_bp=tr.gross_bp.mean(),net_bp=mu,net_t=mu/se if se>0 else np.nan,
        hit=(tr.net_bp>0).mean(),total_net_pct=(eq.iloc[-1]-1)*100,
        sharpe_sampled=sharpe,maxdd_pct=dd*100,
        turnover_per_day=2*tr.w.sum()/len(sampled_days),
        avg_notional_x_sleeve=(tr.w*6).mean())

# ---------- walk-forward threshold calibration ----------
def calibrate():
    """For each sym, test year Y: choose c from grid on years<Y minimising
    |crossings/day - 1| subject to <=1.2/day (signal count, 15m horizon)."""
    grid = np.arange(3.0,12.51,0.5)
    counts = {}  # (sym,year,c) -> signals, days
    for (sym,date) in sorted(DATA):
        y=int(date[:4])
        for c in grid:
            n=len(simulate(sym,date,c,latency_s=5,horizon_min=15,fee_bp=0))
            a=counts.setdefault((sym,y,c),[0,0]); a[0]+=n; a[1]+=1
    thr={}
    for sym in ASSETS:
        for Y in range(2021,2027):
            best=None
            for c in grid:
                n=sum(counts.get((sym,y,c),[0,0])[0] for y in range(2020,Y))
                d=sum(counts.get((sym,y,c),[0,0])[1] for y in range(2020,Y))
                if d==0: continue
                rate=n/d
                score=abs(rate-1.0)+(10 if rate>1.2 else 0)
                if best is None or score<best[0]: best=(score,c,rate)
            if best: thr[(sym,Y)]=float(best[1])
    return thr

if __name__=="__main__":
    import sys
    wf = calibrate()
    print("walk-forward thresholds:",json.dumps({f"{k[0]}-{k[1]}":v for k,v in sorted(wf.items())},indent=0))
    json.dump({f"{k[0]}|{k[1]}":v for k,v in wf.items()},open(os.path.join(RESULTS,"backtest_wf_thresholds.json"),"w"),indent=1)

    rows=[]
    # main configs
    main_tr = run_config(wf,latency_s=5,horizon_min=15,fee_bp=5.0)
    main_tr.to_csv(os.path.join(RESULTS,"backtest_trades_main_wf.csv"),index=False)
    rows.append(metrics(main_tr,"WF-calibrated c, lat5s, H15m, taker5bp, vol-target"))
    rows.append(metrics(main_tr,"WF-calibrated c, lat5s, H15m, taker5bp, equal-notional",vol_target=False))
    for c in [4.0,6.0]:
        tr=run_config({s:c for s in ASSETS},latency_s=5,horizon_min=15,fee_bp=5.0)
        rows.append(metrics(tr,f"fixed c={c}, lat5s, H15m, taker5bp"))
    # latency x horizon grid (WF, taker 5bp)
    grid_rows=[]
    for lat,H in itertools.product([0,5,30,60],[5,15,60]):
        tr=run_config(wf,latency_s=lat,horizon_min=H,fee_bp=5.0)
        m=metrics(tr,f"lat{lat}s H{H}m"); grid_rows.append(m)
    pd.DataFrame(grid_rows).to_csv(os.path.join(RESULTS,"backtest_grid_latency_horizon.csv"),index=False)
    # fee scenarios
    for fee in [0.0,2.0,5.0]:
        tr=run_config(wf,latency_s=5,horizon_min=15,fee_bp=fee)
        rows.append(metrics(tr,f"WF lat5 H15 taker fee {fee}bp/side"))
    # maker adverse selection
    for delta in [0.0,2.0,5.0,10.0]:
        tr=run_config(wf,latency_s=5,horizon_min=15,fee_bp=5.0,maker_delta_bp=delta,maker_fee_bp=2.0)
        rows.append(metrics(tr,f"WF maker delta>={delta}bp fill, maker2bp+taker exit"))
        tr0=run_config(wf,latency_s=5,horizon_min=15,fee_bp=5.0,maker_delta_bp=delta,maker_fee_bp=0.0)
        rows.append(metrics(tr0,f"WF maker delta>={delta}bp fill, maker0bp+taker exit"))
    # gross-only (no costs at all: fee 0 and spread removed via gross_bp)
    res=pd.DataFrame(rows); res.to_csv(os.path.join(RESULTS,"backtest_summary_configs.csv"),index=False)
    pd.set_option("display.width",250)
    print(res.round(3).to_string())
    print("\nLatency x horizon:")
    print(pd.DataFrame(grid_rows).round(3).to_string())
    # splits on main
    print("\nBy asset (main):")
    print(main_tr.groupby("sym").agg(n=("net_bp","size"),gross=("gross_bp","mean"),net=("net_bp","mean"),hit=("net_bp",lambda x:(x>0).mean())).round(2))
    print("\nBy sign (main): +1 fade up-burst, -1 fade down-burst")
    print(main_tr.groupby("sign").agg(n=("net_bp","size"),gross=("gross_bp","mean"),net=("net_bp","mean"),hit=("net_bp",lambda x:(x>0).mean())).round(2))
    print("\nBy year (main):")
    print(main_tr.groupby("year").agg(n=("net_bp","size"),gross=("gross_bp","mean"),net=("net_bp","mean"),hit=("net_bp",lambda x:(x>0).mean())).round(2))
    print("\nBy asset x sign gross bp (main):")
    print(main_tr.pivot_table(index="sym",columns="sign",values="gross_bp",aggfunc=["mean","count"]).round(2))
