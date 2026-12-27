#!/usr/bin/env python3
"""Calibrate Avellaneda-Stoikov on liquid Binance USD-M perpetuals.

Downloads bookTicker (best bid/ask, ms) + aggTrades for BTC/ETH/XRP/SOL/BNB/DOGE
on 2023-06-15, 2023-11-15, 2024-03-14 from Binance Vision (data.binance.vision;
licence CC BY-NC-SA, non-commercial -- code-fetch only, raw zips are deleted
after processing and must not be redistributed), stream-merges trades to the
pre-trade mid with a small embedded C program (needs gcc/cc + unzip), estimates
sigma, observed spread, and fill-intensity lambda(delta)=A exp(-k(delta-d0))
by binned Poisson MLE on trade-through distance, then simulates AS vs symmetric
quoting at calibrated parameters over a gamma grid (gamma is not identified
from fills). Writes results/crypto_*.csv next to this script (or $AS_RESULTS_DIR).
Cache dir: $AS_CACHE_DIR (default ~/.cache/as-crypto). ~2.6GB download total.
"""
import os, subprocess, sys, time, urllib.request, json
import numpy as np, pandas as pd
from scipy.optimize import minimize, brentq

SYMBOLS = ["BTCUSDT", "ETHUSDT", "XRPUSDT", "SOLUSDT", "BNBUSDT", "DOGEUSDT"]
DAYS = ["2023-06-15", "2023-11-15", "2024-03-14"]
BASE = "https://data.binance.vision/data/futures/um/daily"
CACHE = os.environ.get("AS_CACHE_DIR", os.path.expanduser("~/.cache/as-crypto"))
OUT = os.path.join(CACHE, "out"); ZIPDIR = os.path.join(CACHE, "zips")
RES = os.environ.get("AS_RESULTS_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
os.makedirs(OUT, exist_ok=True); os.makedirs(ZIPDIR, exist_ok=True); os.makedirs(RES, exist_ok=True)
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

C_SRC = r'''
// Stream-merge Binance USD-M bookTicker + aggTrades zips.
// Usage: proc book.zip agg.zip out_prefix
// Outputs out_prefix.json (scalars), out_prefix.hist.csv, out_prefix.mid1m.csv
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define NB 4001          // bins of 0.01bp from -5bp to 35bp
#define BIN0 (-5.0)
#define BINW 0.01
static double hist_cnt[2][NB], hist_not[2][NB];
static long long ntr[2]; static double qty[2], notional[2];
static double dist_sum[2], dist_sq[2];
static long long nquote=0;
static double tw_spread=0, tw_mid=0, tw_time=0; // duration-weighted (ms)
static double min_spread=1e30, min_bidstep=1e30, prev_bid=0;
static double depth_bid=0, depth_ask=0; // duration-weighted qty*price notional
// spread histogram in bps, 0.01 width to 20bp
#define NSB 2001
static double spread_hist[NSB];
static FILE *openzip(const char*path){
  char cmd[1024]; snprintf(cmd,sizeof cmd,"unzip -p '%s'",path);
  FILE*f=popen(cmd,"r"); if(!f){perror("popen");exit(1);} return f;
}
// parse fields we need; returns 0 at EOF
static char line[4096];
static int next_quote(FILE*f,double*bid,double*bq,double*ask,double*aq,long long*t){
  if(!fgets(line,sizeof line,f)) return 0;
  char*p=line; strtoll(p,&p,10); p++; // update_id
  *bid=strtod(p,&p); p++; *bq=strtod(p,&p); p++;
  *ask=strtod(p,&p); p++; *aq=strtod(p,&p); p++;
  *t=strtoll(p,&p,10); return 1;
}
static int next_trade(FILE*f,double*price,double*q,long long*t,int*buyer_maker){
  if(!fgets(line,sizeof line,f)) return 0;
  char*p=line; strtoll(p,&p,10); p++;
  *price=strtod(p,&p); p++; *q=strtod(p,&p); p++;
  strtoll(p,&p,10); p++; strtoll(p,&p,10); p++;
  *t=strtoll(p,&p,10); p++;
  *buyer_maker=(p[0]=='t'||p[0]=='T'); return 1;
}
int main(int argc,char**argv){
  FILE*fq=openzip(argv[1]), *ft=openzip(argv[2]);
  fgets(line,sizeof line,fq); fgets(line,sizeof line,ft); // headers
  double bid,bq,ask,aq,nbid,nbq,nask,naq; long long qt,nqt;
  int have=next_quote(fq,&bid,&bq,&ask,&aq,&qt);
  int have_next=have?next_quote(fq,&nbid,&nbq,&nask,&naq,&nqt):0;
  long long day_start=qt/86400000LL*86400000LL;
  double mid1m[1440]; for(int i=0;i<1440;i++)mid1m[i]=NAN;
  long long last_qtime=qt;
  double price,q; long long tt; int bm;
  // we advance quotes with qtime < trade time; quote state = last such
  while(next_trade(ft,&price,&q,&tt,&bm)){
    while(have_next && nqt<tt){
      // duration weight current quote until next quote time
      double dur=(double)(nqt-qt); if(dur<0)dur=0; if(dur>60000)dur=60000;
      double mid=0.5*(bid+ask), spr=(ask-bid)/mid*1e4;
      tw_spread+=spr*dur; tw_mid+=mid*dur; tw_time+=dur;
      depth_bid+=bid*bq*dur; depth_ask+=ask*aq*dur;
      int sb=(int)(spr/0.01); if(sb>=0&&sb<NSB)spread_hist[sb]+=dur;
      if(ask-bid>0&&ask-bid<min_spread)min_spread=ask-bid;
      if(prev_bid>0){double s=fabs(bid-prev_bid); if(s>0&&s<min_bidstep)min_bidstep=s;}
      prev_bid=bid; nquote++;
      // minute mid: record mid at start of each minute bucket passed
      long long m0=(qt-day_start)/60000, m1=(nqt-day_start)/60000;
      for(long long m=m0;m<m1&&m<1440;m++) if(isnan(mid1m[m])) mid1m[m]=mid;
      bid=nbid;bq=nbq;ask=nask;aq=naq;qt=nqt;
      have_next=next_quote(fq,&nbid,&nbq,&nask,&naq,&nqt);
    }
    if(!have) continue;
    last_qtime=qt;
    double mid=0.5*(bid+ask);
    int side=bm?0:1; // 0 = sell aggressor (maker bid fill), 1 = buy aggressor (maker ask fill)
    double dist=(side==1?(price-mid):(mid-price))/mid*1e4; // bps, >=half-spread typically
    ntr[side]++; qty[side]+=q; notional[side]+=price*q;
    dist_sum[side]+=dist; dist_sq[side]+=dist*dist;
    int b=(int)floor((dist-BIN0)/BINW); if(b<0)b=0; if(b>=NB)b=NB-1;
    hist_cnt[side][b]+=1; hist_not[side][b]+=price*q;
  }
  char path[1024];
  snprintf(path,sizeof path,"%s.json",argv[3]); FILE*o=fopen(path,"w");
  fprintf(o,"{\"nquote\":%lld,\"ntr_sell\":%lld,\"ntr_buy\":%lld,\"notional_sell\":%.2f,\"notional_buy\":%.2f,"
    "\"qty_sell\":%.6f,\"qty_buy\":%.6f,\"dist_mean_sell\":%.6f,\"dist_mean_buy\":%.6f,"
    "\"tw_spread_bps\":%.6f,\"tw_mid\":%.8f,\"min_spread_price\":%.10g,\"min_bidstep\":%.10g,"
    "\"tw_depth_bid_notional\":%.2f,\"tw_depth_ask_notional\":%.2f,\"last_qtime\":%lld}\n",
    nquote,ntr[0],ntr[1],notional[0],notional[1],qty[0],qty[1],
    dist_sum[0]/ntr[0],dist_sum[1]/ntr[1],tw_spread/tw_time,tw_mid/tw_time,
    min_spread,min_bidstep,depth_bid/tw_time,depth_ask/tw_time,last_qtime);
  fclose(o);
  snprintf(path,sizeof path,"%s.hist.csv",argv[3]); o=fopen(path,"w");
  fprintf(o,"bin_lo_bps,cnt_sell,cnt_buy,not_sell,not_buy,spread_dur_ms\n");
  for(int i=0;i<NB;i++) if(hist_cnt[0][i]+hist_cnt[1][i]>0||(i>=500&&i-500<NSB&&spread_hist[i-500]>0))
    fprintf(o,"%.2f,%.0f,%.0f,%.2f,%.2f,%.0f\n",BIN0+i*BINW,hist_cnt[0][i],hist_cnt[1][i],hist_not[0][i],hist_not[1][i],(i>=500&&i-500<NSB)?spread_hist[i-500]:0);
  fclose(o);
  snprintf(path,sizeof path,"%s.mid1m.csv",argv[3]); o=fopen(path,"w");
  fprintf(o,"minute,mid\n");
  for(int i=0;i<1440;i++) if(!isnan(mid1m[i])) fprintf(o,"%d,%.10g\n",i,mid1m[i]);
  fclose(o);
  return 0;
}
'''

def build_proc():
    src = os.path.join(CACHE, "proc.c"); exe = os.path.join(CACHE, "proc")
    open(src, "w").write(C_SRC)
    cc = "gcc" if subprocess.run(["which", "gcc"], capture_output=True).returncode == 0 else "cc"
    subprocess.run([cc, "-O2", "-o", exe, src, "-lm"], check=True)
    return exe

PROC = build_proc()
for sym in SYMBOLS:
    for day in DAYS:
        prefix = f"{OUT}/{sym}-{day}"
        if os.path.exists(prefix + ".json"):
            log("cached", sym, day); continue
        paths = {}
        for kind in ["bookTicker", "aggTrades"]:
            fn = f"{sym}-{kind}-{day}.zip"; path = f"{ZIPDIR}/{fn}"
            if not os.path.exists(path):
                log("download", fn)
                urllib.request.urlretrieve(f"{BASE}/{kind}/{sym}/{fn}", path)
            paths[kind] = path
        log("process", sym, day)
        subprocess.run([PROC, paths["bookTicker"], paths["aggTrades"], prefix], check=True)
        for p in paths.values(): os.remove(p)
        log("done", sym, day)


def load(sym):
    js, hists, mids = [], [], []
    for d in DAYS:
        js.append(json.load(open(f"{OUT}/{sym}-{d}.json")))
        h = pd.read_csv(f"{OUT}/{sym}-{d}.hist.csv"); hists.append(h)
        m = pd.read_csv(f"{OUT}/{sym}-{d}.mid1m.csv"); mids.append(m)
    hist = hists[0].copy()
    for h in hists[1:]:
        hist = hist.merge(h, on="bin_lo_bps", how="outer", suffixes=("", "_y")).fillna(0)
        for c in ["cnt_sell", "cnt_buy", "not_sell", "not_buy", "spread_dur_ms"]:
            hist[c] = hist[c] + hist[c + "_y"]; hist = hist.drop(columns=[c + "_y"])
    hist = hist.sort_values("bin_lo_bps").reset_index(drop=True)
    grid = pd.DataFrame({"bin_lo_bps": np.round(np.arange(-5, 35.001, 0.01), 2)})
    hist = grid.merge(hist, on="bin_lo_bps", how="left").fillna(0)
    return js, hist, mids

def survival(hist, col):
    """Lambda(delta) per day: trades/day with distance >= delta, at bin edges."""
    edges = hist.bin_lo_bps.values
    cnt = hist[col].values
    surv = np.cumsum(cnt[::-1])[::-1] / len(DAYS)
    return edges, surv

def fit_poisson_binned(edges, cnt, d0, dmax, binw=0.05):
    """Poisson MLE for Lambda(d)=A exp(-k(d-d0)), d>=d0, binned counts.
    Returns A (per day at d0), k, se_k approx, corr."""
    lo = np.arange(d0, dmax, binw); hi = lo + binw
    # counts in [lo,hi) from 0.01 hist
    idx = np.clip(((lo - edges[0]) / 0.01).round().astype(int), 0, len(cnt))
    idxh = np.clip(((hi - edges[0]) / 0.01).round().astype(int), 0, len(cnt))
    cum = np.concatenate([[0], np.cumsum(cnt)])
    y = cum[idxh] - cum[idx]
    T = len(DAYS)
    def nll(p):
        A, k = np.exp(p[0]), np.exp(p[1])
        mu = T * A * (np.exp(-k * (lo - d0)) - np.exp(-k * (hi - d0))) + 1e-12
        return -np.sum(y * np.log(mu) - mu)
    r = minimize(nll, [np.log(max(y.sum() / T, 1)), np.log(2.0)], method="Nelder-Mead",
                 options=dict(maxiter=4000, xatol=1e-8, fatol=1e-8))
    A, k = np.exp(r.x[0]), np.exp(r.x[1])
    eps = 1e-5; H = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            def at(di, dj):
                p = r.x.copy(); p[i] += di; p[j] += dj; return nll(p)
            H[i, j] = (at(eps, eps) - at(eps, -eps) - at(-eps, eps) + at(-eps, -eps)) / (4 * eps**2)
    cov = np.linalg.inv(H)
    return A, k, k * np.sqrt(cov[1, 1]), cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]), y.sum()

rows, day_rows, curve_rows = [], [], []
for sym in SYMBOLS:
    js, hist, mids = load(sym)
    # sigma from 1-min mid log returns, per day then pooled
    sig_days = []
    for d, m in zip(DAYS, mids):
        r = np.diff(np.log(m.mid.values))
        sig_days.append(np.sqrt(np.sum(r**2)) * 1e4)  # bps per day
    sigma_day = float(np.sqrt(np.mean(np.square(sig_days))))
    sigma_hour = sigma_day / np.sqrt(24)
    # spread: duration-weighted mean + median from hist
    tw_spread = float(np.mean([j["tw_spread_bps"] for j in js]))
    se = hist[hist.bin_lo_bps >= 0]
    cumdur = np.cumsum(se.spread_dur_ms.values); tot = cumdur[-1]
    med_spread = float(se.bin_lo_bps.values[np.searchsorted(cumdur, 0.5 * tot)])
    d0 = med_spread / 2  # touch distance
    tick = float(np.median([j["min_spread_price"] for j in js]))
    mid_px = float(np.mean([j["tw_mid"] for j in js]))
    tick_bps = tick / mid_px * 1e4
    trades_day = float(np.mean([j["ntr_sell"] + j["ntr_buy"] for j in js]))
    notional_day = float(np.mean([j["notional_sell"] + j["notional_buy"] for j in js]))
    avg_trade_usd = notional_day / trades_day
    depth_usd = float(np.mean([j["tw_depth_bid_notional"] + j["tw_depth_ask_notional"] for j in js]) / 2)
    # pooled both sides distance counts
    cnt = hist.cnt_sell.values + hist.cnt_buy.values
    edges = hist.bin_lo_bps.values
    # quantiles of distance
    cum = np.cumsum(cnt); N = cum[-1]
    def quant(q): return float(edges[np.searchsorted(cum, q * N)])
    dist_mean = float(np.mean([ (j["dist_mean_sell"]*j["ntr_sell"]+j["dist_mean_buy"]*j["ntr_buy"])/(j["ntr_sell"]+j["ntr_buy"]) for j in js]))
    # fits: primary binned Poisson d in [d0, d0+max(2, 20*d0)] capped 15bp
    dmax = min(d0 + max(2.0, 40 * d0), 15.0)
    A_day, k, k_se, corr, nfit = fit_poisson_binned(edges, cnt, d0, dmax)
    A_day /= 2  # per side (pooled both sides)
    # sensitivity: narrower / wider ranges, and per-side
    _, k_narrow, *_ = fit_poisson_binned(edges, cnt, d0, min(d0 + max(0.5, 10 * d0), 15.0))
    _, k_wide, *_ = fit_poisson_binned(edges, cnt, d0, 25.0)
    _, k_sell, *_ = fit_poisson_binned(edges, hist.cnt_sell.values, d0, dmax)
    _, k_buy, *_ = fit_poisson_binned(edges, hist.cnt_buy.values, d0, dmax)
    # tail log-linear survival slope where survival frac in [0.001, 0.05]
    ed, surv = survival(hist, "cnt_sell"); ed2, surv2 = survival(hist, "cnt_buy")
    surv_p = (surv + surv2) / 2
    frac = surv_p / (trades_day / 2)
    m = (frac <= 0.05) & (frac >= 0.001) & (ed > d0)
    k_tail = float(-np.polyfit(ed[m], np.log(surv_p[m]), 1)[0]) if m.sum() > 5 else np.nan
    rows.append(dict(symbol=sym, mid_price=mid_px, tick_bps=tick_bps,
        spread_bps_tw=tw_spread, spread_bps_median=med_spread, half_spread_bps=d0,
        spread_ticks=med_spread / tick_bps, sigma_day_bps=sigma_day, sigma_hour_bps=sigma_hour,
        sigma_days="/".join(f"{s:.0f}" for s in sig_days),
        trades_per_day=trades_day, notional_per_day_usd=notional_day, avg_trade_usd=avg_trade_usd,
        depth_touch_usd=depth_usd, dist_mean_bps=dist_mean, dist_median_bps=quant(0.5),
        dist_p90_bps=quant(0.9), dist_p99_bps=quant(0.99),
        A_per_side_day=A_day, A_per_side_hour=A_day / 24, k_per_bp=k, k_se=k_se, corr_logA_logk=corr,
        k_narrow=k_narrow, k_wide=k_wide, k_sell=k_sell, k_buy=k_buy, k_tail=k_tail,
        fit_dmax_bps=dmax, spread_floor_bps=2 / k))
    for d, j, sd in zip(DAYS, js, sig_days):
        day_rows.append(dict(symbol=sym, day=d, trades=j["ntr_sell"] + j["ntr_buy"],
            spread_bps_tw=j["tw_spread_bps"], sigma_day_bps=sd, mid=j["tw_mid"]))
    grid = np.unique(np.round(np.concatenate([[0], np.geomspace(0.01, 20, 60)]), 4))
    lam_emp = np.interp(grid, ed, surv_p)
    for g, le in zip(grid, lam_emp):
        curve_rows.append(dict(symbol=sym, delta_bps=g, lambda_emp_per_side_day=le,
            lambda_fit_per_side_day=A_day * np.exp(-k * max(g - d0, 0))))
    print(sym, rows[-1])

cal = pd.DataFrame(rows); cal.to_csv(f"{RES}/crypto_calibration.csv", index=False)
pd.DataFrame(day_rows).to_csv(f"{RES}/crypto_calibration_by_day.csv", index=False)
pd.DataFrame(curve_rows).to_csv(f"{RES}/crypto_lambda_curve.csv", index=False)
print(cal.to_string())

# --- simulation at calibrated parameters ---
cal = pd.read_csv(f"{RES}/crypto_calibration.csv")
N, STEPS = 4000, 3600
def run(row, gamma, strategy, half_sym=None, seed=42):
    A_h, k, d0 = row.A_per_side_hour, row.k_per_bp, row.half_spread_bps
    sig = row.sigma_hour_bps  # bps per sqrt(hour)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((STEPS, N))
    rng_f = np.random.default_rng(seed + 1)
    mid = np.zeros(N); q = np.zeros(N); cash = np.zeros(N); half_sum = 0.0
    for t in range(STEPS):
        tau = 1 - t / STEPS  # hours remaining
        if strategy == "AS":
            half = 0.5 * (gamma * sig**2 * tau + (2 / gamma) * np.log(1 + gamma / k))
            skew = q * gamma * sig**2 * tau
            d_b = np.clip(half + skew, 0, None); d_a = np.clip(half - skew, 0, None)
            half_sum += half
        else:
            d_b = np.full(N, half_sym); d_a = np.full(N, half_sym)
        lam_b = np.minimum(A_h * np.exp(-k * (d_b - d0)), 2 * A_h) / 3600
        lam_a = np.minimum(A_h * np.exp(-k * (d_a - d0)), 2 * A_h) / 3600
        fb = rng_f.poisson(lam_b); fa = rng_f.poisson(lam_a)
        cash += fa * (mid + d_a) - fb * (mid - d_b)
        q += fb - fa
        mid = mid + sig * np.sqrt(1 / 3600) * z[t]
    W = cash + q * mid
    return dict(mean_W=W.mean(), std_W=W.std(), CE=W.mean() - gamma / 2 * W.var(),
                var_qT=q.var(), mean_abs_qT=np.abs(q).mean(),
                avg_half=half_sum / STEPS if strategy == "AS" else half_sym)

rows = []
for _, row in cal.iterrows():
    # gamma that would match AS total spread (tau=1h) to observed, if exists
    f = lambda g: g * row.sigma_hour_bps**2 + (2 / g) * np.log(1 + g / row.k_per_bp) - row.spread_bps_median
    gs = np.geomspace(1e-7, 1e-1, 400); fv = [f(g) for g in gs]
    gamma_match = np.nan
    for i in range(len(gs) - 1):
        if fv[i] * fv[i + 1] < 0:
            gamma_match = brentq(f, gs[i], gs[i + 1]); break
    for m in [0.25, 1.0, 4.0]:
        gamma = m * row.spread_bps_median / row.sigma_hour_bps**2
        asr = run(row, gamma, "AS")
        sym = run(row, gamma, "SYM", half_sym=asr["avg_half"])
        symo = run(row, gamma, "SYM", half_sym=row.half_spread_bps)
        usd = row.avg_trade_usd / 1e4  # USD per bp-unit
        for name, r in [("AS", asr), ("SYM_ASspread", sym), ("SYM_obsspread", symo)]:
            rows.append(dict(symbol=row.symbol, m=m, gamma=gamma, gamma_match_spread=gamma_match,
                             strategy=name, **r, CE_usd_per_unit=r["CE"] * usd,
                             mean_W_usd=r["mean_W"] * usd))
        print(row.symbol, "m", m, "gamma", f"{gamma:.2e}", "AS half", round(asr["avg_half"], 3),
              "obs half", round(row.half_spread_bps, 3), "CE AS/SYM/SYMo",
              [round(x["CE"], 1) for x in (asr, sym, symo)],
              "varq", [round(x["var_qT"], 1) for x in (asr, sym, symo)], flush=True)
sim = pd.DataFrame(rows); sim.to_csv(f"{RES}/crypto_simulation.csv", index=False)
print(sim.to_string())
