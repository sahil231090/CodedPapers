#!/usr/bin/env python3
"""Causal AS market-making backtest (notebook §9) on Binance USD-M perpetuals.

Downloads bookTicker+aggTrades zips (Binance Vision, CC BY-NC-SA,
code-fetch only; zips deleted after processing), streams each asset-day
through an embedded C simulator running 72 configs simultaneously
(6 strategies x 4 requote latencies x 3 queue positions), hourly episodes
with terminal liquidation, and writes derived tables to results/.
Cache: $AS_BT_CACHE (default ~/.cache/as-backtest); per asset-day summary
CSVs are cached so re-runs resume. Env AS_BT_ONLY=BTCUSDT:2024-03-14,...
restricts the run (prototype).
"""
import os, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get("AS_BT_CACHE", os.path.expanduser("~/.cache/as-backtest"))
RES = os.environ.get("AS_BT_RESULTS", os.path.join(HERE, "results"))
os.makedirs(CACHE, exist_ok=True); os.makedirs(RES, exist_ok=True)
SYMBOLS = ["BTCUSDT", "ETHUSDT", "XRPUSDT", "SOLUSDT", "BNBUSDT", "DOGEUSDT"]
DAYS = ["2023-11-15", "2024-01-15", "2024-03-14"]  # 2 calibration days + 1 holdout
# (2024-02-14 bookTicker archive is anomalous/truncated for BTC/ETH/SOL: rejected)
TICKS = {"BTCUSDT": 0.1, "ETHUSDT": 0.01, "XRPUSDT": 0.0001,
         "SOLUSDT": 0.01, "BNBUSDT": 0.01, "DOGEUSDT": 0.00001}
BASE = "https://data.binance.vision/data/futures/um/daily"
ONLY = os.environ.get("AS_BT_ONLY", "")
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

cal = pd.read_csv(os.path.join(HERE, "results", "crypto_calibration.csv"))
cal = cal.set_index("symbol")

def glft_table(row, path, Q=50):
    gamma = row.spread_bps_median / row.sigma_hour_bps**2
    k, sig, A = row.k_per_bp, row.sigma_hour_bps, row.A_per_side_hour
    a = A * (k / (k + gamma)) ** (1 + k / gamma)
    c = 0.5 * k * gamma * sig**2
    qs = np.arange(-Q, Q + 1)
    def f(tau, u):
        du = -c * qs**2
        d = np.diff(u)
        du[:-1] += a * np.exp(np.clip(d, -50, 50))
        du[1:] += a * np.exp(np.clip(-d, -50, 50))
        return du
    taus = np.linspace(0, 1, 101)
    sol = solve_ivp(f, [0, 1], np.zeros(2 * Q + 1), method="BDF",
                    t_eval=taus, rtol=1e-7, atol=1e-9)
    assert sol.success, sol.message
    u = sol.y.T; edge = np.log1p(gamma / k) / gamma
    db = np.full_like(u, np.nan); da = np.full_like(u, np.nan)
    db[:, :-1] = edge - (u[:, 1:] - u[:, :-1]) / k
    da[:, 1:] = edge - (u[:, :-1] - u[:, 1:]) / k
    db[:, -1] = db[:, -2] + 5; da[:, 0] = da[:, 1] + 5
    with open(path, "w") as fh:
        fh.write("tau," + ",".join(f"db{q},da{q}" for q in qs) + "\n")
        for i, tau in enumerate(taus):
            fh.write(f"{tau:.2f}," + ",".join(f"{db[i,j]:.6f},{da[i,j]:.6f}"
                                              for j in range(2 * Q + 1)) + "\n")

def build_sim():
    src = os.path.join(HERE, "sim.c")
    if not os.path.exists(src):
        src = os.path.join(CACHE, "sim.c"); open(src, "w").write(C_SRC)
    exe = os.path.join(CACHE, "sim")
    cc = "gcc" if subprocess.run(["which", "gcc"], capture_output=True).returncode == 0 else "cc"
    subprocess.run([cc, "-O2", "-o", exe, src, "-lm"], check=True)
    return exe

C_SRC = r'''
// Causal AS market-making backtest: stream bookTicker+aggTrades, run many configs.
// Args: book.zip agg.zip glft.csv out_prefix tick sigma_h k spread_med half_touch depth_usd
// glft.csv: rows tau_bin(0..100), then db,da for q=-50..50 interleaved (bps)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define NSTRAT 6
#define NLAT 4
#define NQ 3
#define NCFG (NSTRAT*NLAT*NQ)
#define QUOTE_USD 5000.0
#define INV_LIMIT_USD 250000.0
#define GRID_MS 10LL
static const long long LAT[NLAT]={10,50,250,1000};
static const double QFRAC[NQ]={0.0,0.5,1.0};
// strat: 0 AS m.25,1 AS m1,2 AS m4,3 SYM_AS,4 SYM_TOUCH,5 GLFT m1
static double P_tick,P_sig,P_k,P_spread,P_half_touch,P_depth;
static double glft_db[101][101], glft_da[101][101];

typedef struct { long long t; double sign,qty,price,mid; int stage; } Fill;
typedef struct {
  int strat,lat_i,q_i; double gamma,half_sym;
  double cash,qty; // qty base signed
  double act_px[2],act_rem[2],queue[2]; int act_on[2];
  double pend_px[2][256]; long long pend_eff[2][256]; int pend_off[2][256];
  int pend_head[2],pend_tail[2];
  double last_sent_px[2]; int last_sent_on[2];
  double last_dec_mid; long long last_dec_t; int dirty;
  long long fills,requotes,placements;
  double fill_notional,capture,liq_cost,liq_notional;
  double mark[3],mark_notional[3];
  Fill *ring; int ring_cap,ring_head,ring_tail; long long ring_over;
  double hour_cash0,hour_fill_notional; int hour;
  double tw_absinv,tw_time,max_absinv; long long limit_hits;
  double peak_eq,max_dd,last_eq;
  double hour_pnl[24],hour_not[24];
  double eq_min[1440]; int eq_filled[1440];
} Cfg;
static Cfg cfg[NCFG];
static double bid,bq,ask,aq,mid; static long long cur_t,day_start;
static const long long HORIZ[3]={1000,10000,60000};

static double gamma_of(double m){ return m*P_spread/(P_sig*P_sig); }
static double as_half(double gamma,double tau){
  return 0.5*(gamma*P_sig*P_sig*tau + (2.0/gamma)*log1p(gamma/P_k));
}
static void target_deltas(Cfg*c,double tau,double*db,double*da){
  double q_units = c->qty*mid/QUOTE_USD;
  if(c->strat<=2){
    double half=as_half(c->gamma,tau);
    double skew=q_units*c->gamma*P_sig*P_sig*tau;
    *db=fmax(half+skew,0.0); *da=fmax(half-skew,0.0);
  } else if(c->strat==3||c->strat==4){ *db=*da=c->half_sym; }
  else {
    int tb=(int)lround(tau*100); if(tb<0)tb=0; if(tb>100)tb=100;
    int qi=(int)lround(q_units); if(qi<-49)qi=-49; if(qi>49)qi=49;
    *db=fmax(glft_db[tb][qi+50],0.0); *da=fmax(glft_da[tb][qi+50],0.0);
  }
}
static double round_bid(double p){ return floor(p/P_tick+1e-9)*P_tick; }
static double round_ask(double p){ return ceil(p/P_tick-1e-9)*P_tick; }

static void apply_pending(Cfg*c,int side,double px,int off){
  if(off){ c->act_on[side]=0; return; }
  if(c->act_on[side]&&fabs(px-c->act_px[side])<P_tick*0.5&&c->act_rem[side]>=0.1*QUOTE_USD)
    return; // no-op amend: keep queue position and remaining
  c->act_px[side]=px; c->act_rem[side]=QUOTE_USD; c->act_on[side]=1; c->placements++;
  double frac=QFRAC[c->q_i];
  if(side==0){
    if(px>bid+P_tick*0.5) c->queue[side]=0;
    else if(px>bid-P_tick*0.5) c->queue[side]=frac*bid*bq;
    else c->queue[side]=frac*P_depth;
  } else {
    if(px<ask-P_tick*0.5) c->queue[side]=0;
    else if(px<ask+P_tick*0.5) c->queue[side]=frac*ask*aq;
    else c->queue[side]=frac*P_depth;
  }
}
static void activate_due(Cfg*c,int side,long long t){
  while(c->pend_head[side]!=c->pend_tail[side]&&c->pend_eff[side][c->pend_head[side]]<=t){
    int h=c->pend_head[side];
    apply_pending(c,side,c->pend_px[side][h],c->pend_off[side][h]);
    c->pend_head[side]=(h+1)%256;
  }
}
static void send_pending(Cfg*c,int side,double px,int off,long long t){
  int tail=c->pend_tail[side];
  if((tail+1)%256==c->pend_head[side]) return; // pipeline full: drop (1s latency, 10ms grid)
  c->pend_px[side][tail]=px; c->pend_off[side][tail]=off;
  c->pend_eff[side][tail]=t+LAT[c->lat_i];
  c->pend_tail[side]=(tail+1)%256;
  c->requotes++;
}
static void decide(Cfg*c,long long t){
  // activate due pendings first
  for(int s=0;s<2;s++) activate_due(c,s,t);
  double frac_hour=((t-day_start)%3600000LL)/3600000.0;
  double tau=fmax(1.0-frac_hour,0.001);
  double db,da; target_deltas(c,tau,&db,&da);
  double inv_usd=c->qty*mid;
  double tgt[2]; tgt[0]=round_bid(mid*(1-db/1e4)); tgt[1]=round_ask(mid*(1+da/1e4));
  // post-only caps
  if(tgt[0]>=ask) tgt[0]=round_bid(ask-P_tick);
  if(tgt[1]<=bid) tgt[1]=round_ask(bid+P_tick);
  if(tgt[0]>=tgt[1]){ tgt[0]=round_bid(mid-P_tick); tgt[1]=round_ask(mid+P_tick); }
  int want_on[2]={inv_usd<INV_LIMIT_USD, inv_usd>-INV_LIMIT_USD};
  for(int s=0;s<2;s++){
    if(!want_on[s]){
      if(c->last_sent_on[s]){ send_pending(c,s,0,1,t); c->last_sent_on[s]=0; c->limit_hits++; }
      continue;
    }
    double dist_bps = s==0?db:da;
    double thr = fmax(2*P_tick, 0.2*dist_bps/1e4*mid);
    int refill = c->act_on[s]&&c->act_rem[s]<0.1*QUOTE_USD
                 &&fabs(c->last_sent_px[s]-c->act_px[s])<P_tick*0.5;
    int need = !c->last_sent_on[s] || fabs(tgt[s]-c->last_sent_px[s])>=thr || refill;
    if(!need) continue;
    send_pending(c,s,tgt[s],0,t);
    c->last_sent_px[s]=tgt[s]; c->last_sent_on[s]=1;
  }
  c->last_dec_mid=mid;c->last_dec_t=t;c->dirty=0;
}
static void push_fill(Cfg*c,long long t,double sign,double qty,double price){
  if((c->ring_tail+1)%c->ring_cap==c->ring_head){ c->ring_over++; return; }
  Fill*f=&c->ring[c->ring_tail];
  f->t=t;f->sign=sign;f->qty=qty;f->price=price;f->mid=mid;f->stage=0;
  c->ring_tail=(c->ring_tail+1)%c->ring_cap;
}
static void process_markouts(Cfg*c,long long t){
  while(c->ring_head!=c->ring_tail){
    Fill*f=&c->ring[c->ring_head];
    int progressed=0;
    while(f->stage<3 && t>=f->t+HORIZ[f->stage]){
      c->mark[f->stage]+=f->sign*f->qty*(mid-f->price);
      c->mark_notional[f->stage]+=fabs(f->qty)*f->price;
      f->stage++; progressed=1;
    }
    if(f->stage>=3){ c->ring_head=(c->ring_head+1)%c->ring_cap; }
    else break;
    (void)progressed;
  }
}
static void do_fill(Cfg*c,int side,double fill_usd,long long t){
  double px=c->act_px[side];
  double qty=fill_usd/px;
  if(side==0){ c->cash-=px*qty; c->qty+=qty; c->capture+=(mid-px)*qty; push_fill(c,t,1,qty,px); }
  else { c->cash+=px*qty; c->qty-=qty; c->capture+=(px-mid)*qty; push_fill(c,t,-1,qty,px); }
  c->act_rem[side]-=fill_usd;
  c->fills++; c->fill_notional+=fill_usd; c->hour_fill_notional+=fill_usd;
  c->dirty=1;
  double ai=fabs(c->qty*mid); if(ai>c->max_absinv)c->max_absinv=ai;
}
static void on_trade(double price,double q,double t_ll,int buyer_maker){
  long long t=(long long)t_ll;
  double trade_usd=price*q;
  int side=buyer_maker?0:1; // sell aggressor hits bid(0), buy hits ask(1)
  for(int i=0;i<NCFG;i++){
    Cfg*c=&cfg[i];
    // activate pendings due by trade time (causal)
    activate_due(c,side,t);
    if(!c->act_on[side]||c->act_rem[side]<=0) continue;
    double px=c->act_px[side];
    int through = (side==0)? (price<px-P_tick*0.5) : (price>px+P_tick*0.5);
    int at = fabs(price-px)<=P_tick*0.5;
    if(!through&&!at) continue;
    // prints at or through our level first consume queue ahead; excess fills us.
    // (a through print implies the level was swept, but the volume that
    //  filled us printed at our level, so queue logic applies to all.)
    double consume=fmin(c->queue[side],trade_usd);
    c->queue[side]-=consume;
    double fill=fmin(c->act_rem[side],trade_usd-consume);
    (void)through;
    if(fill>1.0) do_fill(c,side,fill,t);
  }
}
static void liquidate_hour(Cfg*c,int hour){
  double inv_notional=c->qty*mid;
  double cost=fabs(inv_notional)*(P_half_touch+5.0)/1e4; // half-spread + 5bp taker
  c->liq_cost+=cost; c->liq_notional+=fabs(inv_notional);
  c->cash+=inv_notional-cost; c->qty=0;
  if(hour>=0&&hour<24){ c->hour_pnl[hour]=c->cash-c->hour_cash0; c->hour_not[hour]=c->hour_fill_notional; }
  c->hour_cash0=c->cash; c->hour_fill_notional=0;
  c->act_on[0]=c->act_on[1]=0; c->dirty=1;
  c->pend_head[0]=c->pend_tail[0]=0; c->pend_head[1]=c->pend_tail[1]=0;
  c->last_sent_on[0]=c->last_sent_on[1]=0;
}
static char line[8192];
static FILE*openzip(const char*path){
  char cmd[2048]; snprintf(cmd,sizeof cmd,"unzip -p '%s'",path);
  FILE*f=popen(cmd,"r"); if(!f){perror("popen");exit(1);} return f;
}
static int next_quote(FILE*f,double*b,double*bqq,double*a,double*aqq,long long*t){
  if(!fgets(line,sizeof line,f)) return 0;
  char*p=line; strtoll(p,&p,10); p++;
  *b=strtod(p,&p); p++; *bqq=strtod(p,&p); p++;
  *a=strtod(p,&p); p++; *aqq=strtod(p,&p); p++;
  *t=strtoll(p,&p,10); return 1;
}
static int next_trade(FILE*f,double*price,double*q,long long*t,int*bm){
  if(!fgets(line,sizeof line,f)) return 0;
  char*p=line; strtoll(p,&p,10); p++;
  *price=strtod(p,&p); p++; *q=strtod(p,&p); p++;
  strtoll(p,&p,10); p++; strtoll(p,&p,10); p++;
  *t=strtoll(p,&p,10); p++;
  *bm=(p[0]=='t'||p[0]=='T'); return 1;
}
int main(int argc,char**argv){
  // args: book agg glft out tick sigma_h k spread_med half_touch depth
  P_tick=atof(argv[5]);P_sig=atof(argv[6]);P_k=atof(argv[7]);
  P_spread=atof(argv[8]);P_half_touch=atof(argv[9]);P_depth=atof(argv[10]);
  FILE*g=fopen(argv[3],"r"); if(!g){perror("glft");return 1;}
  char buf[65536];
  if(!fgets(buf,sizeof buf,g)) return 1; // header
  for(int tb=0;tb<101;tb++){
    if(!fgets(buf,sizeof buf,g)){fprintf(stderr,"glft short\n");return 1;}
    char*p=buf; strtod(p,&p); // tau
    for(int qi=0;qi<101;qi++){ p++; glft_db[tb][qi]=strtod(p,&p); p++; glft_da[tb][qi]=strtod(p,&p); }
  }
  fclose(g);
  int idx=0;
  double ms[3]={0.25,1.0,4.0};
  for(int s=0;s<NSTRAT;s++)for(int l=0;l<NLAT;l++)for(int qq=0;qq<NQ;qq++){
    Cfg*c=&cfg[idx++]; memset(c,0,sizeof *c);
    c->strat=s;c->lat_i=l;c->q_i=qq;c->hour=-1;c->dirty=1;
    c->gamma=(s<=2)?gamma_of(ms[s]):gamma_of(1.0);
    c->half_sym=(s==3)?as_half(gamma_of(1.0),0.5):P_half_touch;
    c->ring_cap=16384; c->ring=malloc(sizeof(Fill)*c->ring_cap);
    c->peak_eq=0;c->max_dd=0;
  }
  FILE*fq=openzip(argv[1]),*ft=openzip(argv[2]);
  fgets(line,sizeof line,fq); fgets(line,sizeof line,ft);
  double nb,nbq,na,naq; long long qt,nqt;
  int have=next_quote(fq,&bid,&bq,&ask,&aq,&qt);
  int have_next=have?next_quote(fq,&nb,&nbq,&na,&naq,&nqt):0;
  // guard: some archive days carry a stray end-of-day line as line 2
  // (BTC 2024-02-14); discard initial quotes far in the future.
  while(have_next&&nqt>qt+60000) have_next=next_quote(fq,&nb,&nbq,&na,&naq,&nqt);
  day_start=qt/86400000LL*86400000LL;
  mid=0.5*(bid+ask); cur_t=qt;
  long long next_grid=day_start,last_grid=day_start;
  int cur_hour=0,cur_min=-1;
  double price,q; long long tt; int bm;
  long long ntr=0;
  while(next_trade(ft,&price,&q,&tt,&bm)){
    // advance quotes strictly before trade time; run decision grid as time passes
    while(have_next&&nqt<tt){
      if(nqt<qt){ have_next=next_quote(fq,&nb,&nbq,&na,&naq,&nqt); continue; }
      bid=nb;bq=nbq;ask=na;aq=naq;qt=nqt;mid=0.5*(bid+ask);
      have_next=next_quote(fq,&nb,&nbq,&na,&naq,&nqt);
      if(qt>=next_grid){
        cur_t=qt;
        int hour=(int)((qt-day_start)/3600000LL); if(hour>23)hour=23;
        if(hour!=cur_hour){
          for(int i=0;i<NCFG;i++) liquidate_hour(&cfg[i],cur_hour);
          cur_hour=hour;
        }
        int minute=(int)((qt-day_start)/60000LL); if(minute>1439)minute=1439;
        double dt_s=(qt-last_grid)/1000.0; last_grid=qt;
        for(int i=0;i<NCFG;i++){
          Cfg*c=&cfg[i];
          process_markouts(c,qt);
          c->tw_absinv+=fabs(c->qty*mid)*dt_s; c->tw_time+=dt_s;
          if(c->dirty||fabs(mid-c->last_dec_mid)>=P_tick*0.999||qt-c->last_dec_t>=1000)
            decide(c,qt);
          else for(int s=0;s<2;s++) activate_due(c,s,qt);
          if(minute!=cur_min){
            double eq=c->cash+c->qty*mid;
            c->eq_min[minute]=eq;c->eq_filled[minute]=1;
            if(eq>c->peak_eq)c->peak_eq=eq;
            if(c->peak_eq-eq>c->max_dd)c->max_dd=c->peak_eq-eq;
            c->last_eq=eq;
          }
        }
        if(minute!=cur_min)cur_min=minute;
        next_grid=qt+GRID_MS;
      }
    }
    cur_t=tt;
    on_trade(price,q,(double)tt,bm);
    ntr++;
  }
  // final liquidation at last mid
  for(int i=0;i<NCFG;i++){ process_markouts(&cfg[i],cur_t+120000); liquidate_hour(&cfg[i],cur_hour); }
  char path[2048];
  snprintf(path,sizeof path,"%s.summary.csv",argv[4]);
  FILE*o=fopen(path,"w");
  fprintf(o,"strat,lat_ms,queue_frac,cash_gross,liq_cost,liq_notional,fills,fill_notional,capture,mark1,mark10,mark60,mark_notional60,requotes,placements,max_absinv,tw_absinv,max_dd_min,limit_hits,ring_over\n");
  const char*sn[NSTRAT]={"AS_m0.25","AS_m1","AS_m4","SYM_AS","SYM_TOUCH","GLFT_m1"};
  for(int i=0;i<NCFG;i++){Cfg*c=&cfg[i];
    fprintf(o,"%s,%lld,%.1f,%.2f,%.2f,%.2f,%lld,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%lld,%lld,%.2f,%.2f,%.2f,%lld,%lld\n",
      sn[c->strat],LAT[c->lat_i],QFRAC[c->q_i],c->cash,c->liq_cost,c->liq_notional,c->fills,
      c->fill_notional,c->capture,c->mark[0],c->mark[1],c->mark[2],c->mark_notional[2],
      c->requotes,c->placements,c->max_absinv,c->tw_time>0?c->tw_absinv/c->tw_time:0,
      c->max_dd,c->limit_hits,c->ring_over);
  }
  fclose(o);
  snprintf(path,sizeof path,"%s.hourly.csv",argv[4]); o=fopen(path,"w");
  fprintf(o,"strat,lat_ms,queue_frac,hour,pnl_gross,fill_notional\n");
  for(int i=0;i<NCFG;i++){Cfg*c=&cfg[i];
    for(int h=0;h<24;h++) fprintf(o,"%s,%lld,%.1f,%d,%.2f,%.2f\n",sn[c->strat],LAT[c->lat_i],QFRAC[c->q_i],h,c->hour_pnl[h],c->hour_not[h]);
  }
  fclose(o);
  // equity minute for main configs: AS_m1, SYM_TOUCH, GLFT at lat50 queue mid
  snprintf(path,sizeof path,"%s.equity.csv",argv[4]); o=fopen(path,"w");
  fprintf(o,"minute,AS_m1,SYM_TOUCH,GLFT_m1\n");
  int sel[3]={-1,-1,-1};
  for(int i=0;i<NCFG;i++) if(cfg[i].lat_i==1&&cfg[i].q_i==1){
    if(cfg[i].strat==1)sel[0]=i; if(cfg[i].strat==4)sel[1]=i; if(cfg[i].strat==5)sel[2]=i;
  }
  double lastv[3]={0,0,0};
  for(int m=0;m<1440;m++){
    for(int j=0;j<3;j++) if(cfg[sel[j]].eq_filled[m]) lastv[j]=cfg[sel[j]].eq_min[m];
    fprintf(o,"%d,%.2f,%.2f,%.2f\n",m,lastv[0],lastv[1],lastv[2]);
  }
  fclose(o);
  printf("trades %lld configs %d done\n",ntr,NCFG);
  return 0;
}
'''
SIM = build_sim()

jobs = [(s, d) for s in SYMBOLS for d in DAYS
        if not ONLY or f"{s}:{d}" in ONLY.split(",")]
# parallel prefetch (zips deleted after each simulation)
def fetch(args):
    sym, day, kind = args
    fn = f"{sym}-{kind}-{day}.zip"; path = os.path.join(CACHE, fn)
    for attempt in range(4):
        if os.path.exists(path) and attempt == 0:
            # validate zip integrity; re-download if truncated
            import zipfile
            if zipfile.is_zipfile(path):
                try:
                    with zipfile.ZipFile(path) as z:
                        if z.testzip() is None: break
                except Exception: pass
            log("re-download truncated", fn); os.remove(path)
        if not os.path.exists(path):
            log("download", fn)
            try:
                urllib.request.urlretrieve(f"{BASE}/{kind}/{sym}/{fn}", path)
                break
            except Exception as e:
                log("retry", fn, e)
                if os.path.exists(path): os.remove(path)
                if attempt == 3: raise
    return fn
todo = [(s, d, k) for s, d in jobs for k in ["bookTicker", "aggTrades"]
        if not os.path.exists(os.path.join(CACHE, f"{s}-{d}.summary.csv"))]
if todo:
    with ThreadPoolExecutor(max_workers=4) as ex:
        for fn in ex.map(fetch, todo): log("fetched", fn)
def simulate(job):
    sym, day = job
    prefix = os.path.join(CACHE, f"{sym}-{day}")
    if os.path.exists(prefix + ".summary.csv"):
        log("cached", sym, day); return
    row = cal.loc[sym]
    glft = os.path.join(CACHE, f"glft-{sym}.csv")
    if not os.path.exists(glft): glft_table(row, glft)
    paths = {kind: os.path.join(CACHE, f"{sym}-{kind}-{day}.zip")
             for kind in ["bookTicker", "aggTrades"]}
    log("simulate", sym, day)
    t0 = time.time()
    subprocess.run([SIM, paths["bookTicker"], paths["aggTrades"], glft, prefix,
                    str(TICKS[sym]), str(row.sigma_hour_bps), str(row.k_per_bp),
                    str(row.spread_bps_median), str(row.half_spread_bps),
                    str(row.depth_touch_usd)], check=True)
    for p in paths.values(): os.remove(p)
    log("done", sym, day, f"{time.time()-t0:.0f}s")
with ThreadPoolExecutor(max_workers=3) as ex:
    list(ex.map(simulate, jobs))
# aggregate
summ, hourly, equity = [], [], []
for sym, day in jobs:
    prefix = os.path.join(CACHE, f"{sym}-{day}")
    s = pd.read_csv(prefix + ".summary.csv"); s["symbol"] = sym; s["day"] = day
    summ.append(s)
    h = pd.read_csv(prefix + ".hourly.csv"); h["symbol"] = sym; h["day"] = day
    hourly.append(h)
    e = pd.read_csv(prefix + ".equity.csv"); e["symbol"] = sym; e["day"] = day
    equity.append(e)
summ = pd.concat(summ); hourly = pd.concat(hourly); equity = pd.concat(equity)
summ.to_csv(os.path.join(RES, "backtest_by_day.csv"), index=False)
hourly.to_csv(os.path.join(RES, "backtest_hourly.csv"), index=False)
equity.to_csv(os.path.join(RES, "backtest_equity.csv"), index=False)
log("aggregated", len(summ), "config-days")
print(summ[(summ.lat_ms == 50) & (summ.queue_frac == 0.5)].round(1).to_string())

# ---- aggregation into backtest_summary.csv ----
s = pd.read_csv(os.path.join(RES, "backtest_by_day.csv"))
h = pd.read_csv(os.path.join(RES, "backtest_hourly.csv"))

def agg(g):
    fill_not = g.fill_notional.sum()
    out = dict(days=g.day.nunique(), pnl_gross=g.cash_gross.sum(),
               fills=g.fills.sum(), fill_notional=fill_not,
               capture_bp=g.capture.sum()/fill_not*1e4,
               mark1_bp=g.mark1.sum()/fill_not*1e4,
               mark10_bp=g.mark10.sum()/fill_not*1e4,
               mark60_bp=g.mark60.sum()/fill_not*1e4,
               liq_cost=g.liq_cost.sum(),
               resid_bp=(g.cash_gross.sum()+g.liq_cost.sum()-g.mark60.sum())/fill_not*1e4,
               pnl_bp=g.cash_gross.sum()/fill_not*1e4,
               fill_ratio=g.fill_notional.sum()/(g.placements.sum()*5000.0),
               requotes=g.requotes.sum(), placements=g.placements.sum(),
               tw_absinv=g.tw_absinv.mean(), max_absinv=g.max_absinv.max(),
               max_dd=g.max_dd_min.max(), limit_hits=g.limit_hits.sum())
    for fee in [-1.0, 0.0, 2.0]:
        out[f"pnl_fee{fee:g}bp"] = g.cash_gross.sum() - fee/1e4*fill_not
    return pd.Series(out)

summ = s.groupby(["symbol", "strat", "lat_ms", "queue_frac"]).apply(
    agg).reset_index()
# hourly Sharpe (annualised from 1h episodes, gross and 2bp maker fee)
def sharpe(x):
    x = np.asarray(x, float)
    return x.mean()/x.std(ddof=1)*np.sqrt(24*365) if len(x) > 2 and x.std(ddof=1) > 0 else np.nan
rows = []
for (sym, strat, lat, q), g in h.groupby(["symbol", "strat", "lat_ms", "queue_frac"]):
    rows.append(dict(symbol=sym, strat=strat, lat_ms=lat, queue_frac=q,
                     hours=len(g), hour_pnl_mean=g.pnl_gross.mean(),
                     hour_pnl_std=g.pnl_gross.std(ddof=1),
                     sharpe_gross=sharpe(g.pnl_gross),
                     sharpe_fee2bp=sharpe(g.pnl_gross - 2e-4*g.fill_notional),
                     sharpe_rebate1bp=sharpe(g.pnl_gross + 1e-4*g.fill_notional),
                     worst_hour=g.pnl_gross.min(), best_hour=g.pnl_gross.max(),
                     frac_hours_pos=(g.pnl_gross > 0).mean()))
summ = summ.merge(pd.DataFrame(rows), on=["symbol", "strat", "lat_ms", "queue_frac"])
summ.to_csv(os.path.join(RES, "backtest_summary.csv"), index=False)
eq = pd.read_csv(os.path.join(RES, "backtest_equity.csv"))
eq[eq.minute % 5 == 0].to_csv(os.path.join(RES, "backtest_equity_5m.csv"), index=False)

main = summ[(summ.lat_ms == 50) & (summ.queue_frac == 0.5)]
pd.set_option("display.width", 250)
print("MAIN lat=50ms queue=mid, 3 days, $5k quote")
print(main[["symbol", "strat", "pnl_gross", "pnl_fee2bp", "pnl_fee-1bp",
            "fills", "fill_notional", "capture_bp", "mark60_bp", "pnl_bp",
            "sharpe_gross", "max_dd", "tw_absinv", "fill_ratio"]].round(2).to_string(index=False))
print("\nAS_m1 latency x queue, pnl_gross by asset")
print(summ[summ.strat == "AS_m1"].pivot_table(index=["symbol", "lat_ms"],
      columns="queue_frac", values="pnl_gross").round(0).to_string())
print("\nAS gamma grid main config pnl_bp / pnl_gross")
print(main[main.strat.str.startswith("AS")][["symbol", "strat", "pnl_gross", "pnl_bp",
      "capture_bp", "mark60_bp", "tw_absinv"]].round(2).to_string(index=False))
