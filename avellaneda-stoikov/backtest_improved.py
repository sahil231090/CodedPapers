#!/usr/bin/env python3
"""Improved AS backtest (notebook §10): opening-selection filters,
markout-aware widening, latency tail. Reuses §9 C simulator with patched
strategy set: 16 AS m=1 variants, 50ms, mid queue, 4 days
(2023-06-15 added; walk-forward train first 3 days, test 2024-03-14).
Code-fetch only; zips deleted. Cache $AS_BT_CACHE/improved.
"""
import os, re, subprocess, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(os.environ.get("AS_BT_CACHE", os.path.expanduser("~/.cache/as-backtest")), "improved2")
RES = os.path.join(HERE, "results"); os.makedirs(CACHE, exist_ok=True)
SYMBOLS = ["BTCUSDT","ETHUSDT","XRPUSDT","SOLUSDT","BNBUSDT","DOGEUSDT"]
DAYS = ["2023-06-15","2023-11-15","2024-01-15","2024-03-14"]
TRAIN, TEST = DAYS[:3], DAYS[3:]
TICKS = {"BTCUSDT":0.1,"ETHUSDT":0.01,"XRPUSDT":0.0001,"SOLUSDT":0.01,"BNBUSDT":0.01,"DOGEUSDT":0.00001}
BASE = "https://data.binance.vision/data/futures/um/daily"
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
cal = pd.read_csv(os.path.join(RES,"crypto_calibration.csv")).set_index("symbol")

src = open(os.path.join(HERE,"backtest_crypto.py")).read()
C = re.search(r"C_SRC = r'''(.*?)'''", src, re.S).group(1)
def patch(old,new):
    global C; assert old in C, old[:80]; C = C.replace(old,new,1)

patch("#define NSTRAT 6\n#define NLAT 4\n#define NQ 3","#define NSTRAT 16\n#define NLAT 1\n#define NQ 1")
patch("static const long long LAT[NLAT]={10,50,250,1000};","static const long long LAT[NLAT]={50};")
patch("static const double QFRAC[NQ]={0.0,0.5,1.0};","static const double QFRAC[NQ]={0.5};")
# feature state globals
patch("static const long long HORIZ[3]={1000,10000,60000};",
"""static const long long HORIZ[3]={1000,10000,60000};
static double feat_rv60=0,feat_burst=0,feat_imb=0,feat_spread=0;
static double mid_ring[301]; static int ring_n=0,ring_i=0; static long long next_sample=0;
static void update_features(long long t){
  feat_spread=(ask-bid)/mid*1e4;
  double bd=bid*bq,ad=ask*aq; feat_imb=(bd-ad)/fmax(bd+ad,1e-9);
  if(t<next_sample) return; next_sample=t+1000;
  mid_ring[ring_i]=mid; ring_i=(ring_i+1)%301; if(ring_n<301)ring_n++;
  if(ring_n>61){
    double s60=0,s300=0; int n60=0,n300=0;
    for(int j=1;j<ring_n;j++){
      double a=mid_ring[(ring_i-j+301)%301],b=mid_ring[(ring_i-j-1+301)%301];
      double r=log(a/b)*1e4; s300+=r*r; n300++;
      if(j<=60){s60+=r*r;n60++;}
    }
    feat_rv60=sqrt(s60);
    double old=mid_ring[(ring_i-ring_n+301)%301];
    double drift=log(mid/old)*1e4;
    feat_burst = s300>0? drift/sqrt(s300)*sqrt((double)n300/60.0) : 0;
  }
}""")
# widening multipliers in target_deltas: all AS m1
patch("  if(c->strat<=2){\n    double half=as_half(c->gamma,tau);",
"""  if(1){
    double half=as_half(c->gamma,tau);
    double mult=1.0;
    if(c->strat==4)mult=1.5; else if(c->strat==5||c->strat==11||c->strat==12||c->strat==15)mult=2.0;
    else if(c->strat==6)mult=3.0; else if(c->strat==7)mult=5.0;
    half*=mult;""")
# gamma all m1
patch("c->gamma=(s<=2)?gamma_of(ms[s]):gamma_of(1.0);","c->gamma=gamma_of(1.0); (void)ms;")
# filters in decide: after want_on line
patch("  int want_on[2]={inv_usd<INV_LIMIT_USD, inv_usd>-INV_LIMIT_USD};",
"""  int want_on[2]={inv_usd<INV_LIMIT_USD, inv_usd>-INV_LIMIT_USD};
  int st=c->strat;
  double vol_thr = st==1?5.0 : (st==2||st==11||st==15)?10.0 : st==3?20.0 : 1e9;
  if(feat_rv60>vol_thr){ if(inv_usd>=0)want_on[0]=0; if(inv_usd<=0)want_on[1]=0; }
  if((st==9&&fabs(feat_burst)>3)||(st==10&&fabs(feat_burst)>5)){ if(inv_usd>=0)want_on[0]=0; if(inv_usd<=0)want_on[1]=0; }
  if(st==13&&feat_spread<P_spread){ if(inv_usd>=0)want_on[0]=0; if(inv_usd<=0)want_on[1]=0; }
  if(st==8||st==12||st==15){
    if(feat_imb>0.3) want_on[1]=0;   // bid-heavy: ask adversely selected
    if(feat_imb<-0.3) want_on[0]=0;
  }""")
# latency tail for strat 14: lognormal-ish via Box-Muller on rand()
patch("  c->pend_eff[side][tail]=t+LAT[c->lat_i];",
"""  long long lat=LAT[c->lat_i];
  if(c->strat==14){
    double u1=(rand()+1.0)/(RAND_MAX+2.0),u2=(rand()+1.0)/(RAND_MAX+2.0);
    double z=sqrt(-2*log(u1))*cos(6.283185307*u2);
    lat=(long long)fmin(2000.0,fmax(5.0,50.0*exp(0.8*z)));
  }
  c->pend_eff[side][tail]=t+lat;""")
# update features on grid
patch("      if(qt>=next_grid){\n        cur_t=qt;",
      "      if(qt>=next_grid){\n        cur_t=qt; update_features(qt);")
# strategy names
patch('const char*sn[NSTRAT]={"AS_m0.25","AS_m1","AS_m4","SYM_AS","SYM_TOUCH","GLFT_m1"};',
'''const char*sn[NSTRAT]={"BASE","VOL5","VOL10","VOL20","WIDE1.5","WIDE2","WIDE3","WIDE5","IMB","BURST3","BURST5","VOL10+WIDE2","IMB+WIDE2","SPREAD","LATTail","VOL+IMB+WIDE2"};''')
# equity selection indices strat1/4/5 lat0 q0 (unused output, keep valid)
patch("if(cfg[i].lat_i==1&&cfg[i].q_i==1)","if(cfg[i].lat_i==0&&cfg[i].q_i==0)")

open(os.path.join(CACHE,"sim2.c"),"w").write(C)
exe=os.path.join(CACHE,"sim2")
subprocess.run(["gcc","-O2","-o",exe,os.path.join(CACHE,"sim2.c"),"-lm"],check=True)
# glft tables from §9 cache (simulator still parses file)
SRC_CACHE=os.path.dirname(CACHE)

def fetch(args):
    sym,day,kind=args; fn=f"{sym}-{kind}-{day}.zip"; path=os.path.join(CACHE,fn)
    if os.path.exists(os.path.join(CACHE,f"{sym}-{day}.summary.csv")): return fn
    for att in range(4):
        if os.path.exists(path):
            try:
                with zipfile.ZipFile(path) as z:
                    if z.testzip() is None: break
            except Exception: pass
            os.remove(path)
        log("download",fn)
        try: urllib.request.urlretrieve(f"{BASE}/{kind}/{sym}/{fn}",path); break
        except Exception as e:
            log("retry",fn,e)
            if os.path.exists(path): os.remove(path)
            if att==3: raise
    return fn

jobs=[(s,d) for s in SYMBOLS for d in DAYS]
todo=[(s,d,k) for s,d in jobs for k in ["bookTicker","aggTrades"]]
with ThreadPoolExecutor(max_workers=4) as ex: list(ex.map(fetch,todo))

def simulate(job):
    sym,day=job; prefix=os.path.join(CACHE,f"{sym}-{day}")
    if os.path.exists(prefix+".summary.csv"): log("cached",sym,day); return
    row=cal.loc[sym]; glft=os.path.join(SRC_CACHE,f"glft-{sym}.csv")
    assert os.path.exists(glft), glft
    paths={k:os.path.join(CACHE,f"{sym}-{k}-{day}.zip") for k in ["bookTicker","aggTrades"]}
    log("simulate",sym,day); t0=time.time()
    subprocess.run([exe,paths["bookTicker"],paths["aggTrades"],glft,prefix,
        str(TICKS[sym]),str(row.sigma_hour_bps),str(row.k_per_bp),
        str(row.spread_bps_median),str(row.half_spread_bps),str(row.depth_touch_usd)],check=True)
    for p in paths.values(): os.remove(p)
    log("done",sym,day,f"{time.time()-t0:.0f}s")
with ThreadPoolExecutor(max_workers=3) as ex: list(ex.map(simulate,jobs))

rows=[]
for sym,day in jobs:
    s=pd.read_csv(os.path.join(CACHE,f"{sym}-{day}.summary.csv"))
    s["symbol"]=sym; s["day"]=day; rows.append(s)
by=pd.concat(rows); by.to_csv(os.path.join(RES,"backtest_improved_by_day.csv"),index=False)

def agg(g):
    fn=g.fill_notional.sum()
    return pd.Series(dict(days=g.day.nunique(),pnl_gross=g.cash_gross.sum(),
        fills=g.fills.sum(),fill_notional=fn,
        capture_bp=g.capture.sum()/fn*1e4 if fn else np.nan,
        mark60_bp=g.mark60.sum()/fn*1e4 if fn else np.nan,
        pnl_bp=g.cash_gross.sum()/fn*1e4 if fn else np.nan,
        liq_cost=g.liq_cost.sum(),liq_notional=g.liq_notional.sum(),
        tw_absinv=g.tw_absinv.mean(),max_dd=g.max_dd_min.max(),
        pnl_fee2bp=g.cash_gross.sum()-2e-4*fn,
        pnl_rebate1bp=g.cash_gross.sum()+1e-4*fn))
summ=by.groupby(["symbol","strat"]).apply(agg).reset_index()
summ.to_csv(os.path.join(RES,"backtest_improved_summary.csv"),index=False)
# pooled by strategy, train vs test (walk-forward, no cherry-pick: report all)
pool=[]
for split,days in [("train",TRAIN),("test",TEST),("all",DAYS)]:
    g=by[by.day.isin(days)].groupby("strat").apply(agg).reset_index(); g["split"]=split; pool.append(g)
pool=pd.concat(pool); pool.to_csv(os.path.join(RES,"backtest_improved_pooled.csv"),index=False)
# liquidation variants on pooled all (ex post from liq_notional; current cost = half_touch+5bp embedded)
liq=[]
for _,r in pool[pool.split=="all"].iterrows():
    base=by[by.strat==r.strat]
    # recover embedded liq cost; variant delta per bp of liq_notional approx using avg half_touch
    liq.append(dict(strat=r.strat,pnl_gross=r.pnl_gross,liq_cost=r.liq_cost,
        liq_notional=r.liq_notional,
        pnl_liq_mid=r.pnl_gross+r.liq_cost,
        pnl_liq_plus5bp=r.pnl_gross-5e-4*r.liq_notional))
pd.DataFrame(liq).to_csv(os.path.join(RES,"backtest_improved_liq.csv"),index=False)
pd.set_option("display.width",250)
print(pool[pool.split.isin(["train","test"])][["split","strat","pnl_gross","pnl_bp","capture_bp","mark60_bp","fill_notional","fills"]].round(2).to_string(index=False))
print("\nper-asset pnl_bp (all 4 days)")
print(summ.pivot(index="symbol",columns="strat",values="pnl_bp").round(2).to_string())
print("\nconfigs gross positive pooled-all:",int((pool[pool.split=='all'].pnl_gross>0).sum()),"of",16)
print("per asset-strat gross positive:",int((summ.pnl_gross>0).sum()),"of",len(summ))
