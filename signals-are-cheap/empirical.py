"""Empirical analogue: large overnight moves, AlphaPilot daily (delisted incl.), 2016-2025.
Paper uses CRSP 2011-2025 + factor residual vol; here residual = vs cross-sectional median,
vol forecast = 60d rolling std lagged, size rank by close*shares_out (fundamentals).
Progress + cache per AGENTS.md."""
import os, time, glob
import numpy as np, pandas as pd

CACHE=os.environ.get("SIGNALS_CACHE", os.path.expanduser("./cache"))
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),"results")
os.makedirs(OUT,exist_ok=True)
def log(*a): print(time.strftime("%H:%M:%S"),*a,flush=True)

def load():
    cache=os.path.join(CACHE,"panel.parquet")
    if os.path.exists(cache):
        log("cache hit panel"); return pd.read_parquet(cache)
    frames=[]
    for y in range(2016,2026):
        d=pd.read_parquet(os.path.join(CACHE,f"us_{y}.parquet"),
                          columns=["datetime","coin","open","close","volume"])
        frames.append(d); log("loaded",y,len(d))
    df=pd.concat(frames,ignore_index=True)
    df=df.rename(columns={"datetime":"date","coin":"ticker"})
    df["date"]=pd.to_datetime(df["date"]).dt.normalize()
    # common-stock-ish: drop preferred/warrant/unit suffixes
    df=df[~df.ticker.str.contains(r"-(P|W|U|R)|-WS|-WT",regex=True,na=False)]
    df=df[(df.open>0)&(df.close>0)&(df.volume>=0)].drop_duplicates(["ticker","date"])
    df=df.sort_values(["ticker","date"])
    df.to_parquet(cache); log("panel",len(df),df.ticker.nunique())
    return df

def shares():
    frames=[]
    for y in range(2016,2026):
        d=pd.read_parquet(os.path.join(CACHE,f"fund_{y}.parquet"),columns=["datetime","coin","shares_out"])
        frames.append(d)
    s=pd.concat(frames).rename(columns={"datetime":"date","coin":"ticker"})
    s["date"]=pd.to_datetime(s["date"]).dt.normalize()
    return s.dropna().sort_values(["ticker","date"])

def build_events(df):
    cache=os.path.join(CACHE,"events.csv")
    if os.path.exists(cache):
        log("cache hit events"); return pd.read_csv(cache,parse_dates=["date"])
    g=df.groupby("ticker",sort=False)
    df["prev_close"]=g.close.shift(1); df["prev_date"]=g.date.shift(1)
    df["ret_cc"]=df.close/df.prev_close-1
    df["overnight"]=df.open/df.prev_close-1
    df["session"]=df.close/df.open-1
    # split guard: overnight beyond +-40% mostly splits/bad prints
    df.loc[df.overnight.abs()>0.40,["overnight","session"]]=np.nan
    df.loc[df.ret_cc.abs()>0.60,"ret_cc"]=np.nan
    # market proxy: cross-sectional median each day (liquid names only approx via price>=5)
    med=df[df.close>=5].groupby("date")[["ret_cc","overnight","session"]].median()
    df=df.join(med,on="date",rsuffix="_med")
    df["resid_cc"]=df.ret_cc-df.ret_cc_med
    # residual vol forecast: 60d rolling std, lagged 1
    df["resid_vol"]=df.groupby("ticker",sort=False).resid_cc.transform(
        lambda s: s.rolling(60,min_periods=40).std().shift(1))
    df["dollar_vol"]=df.close*df.volume
    df["med_dv21"]=df.groupby("ticker",sort=False).dollar_vol.transform(
        lambda s: s.rolling(21,min_periods=15).median())
    df["hist_n"]=df.groupby("ticker",sort=False).cumcount()
    log("features done",len(df))
    # monthly universe at month-end, membership next month
    sh=shares()
    df["month"]=df.date.dt.to_period("M")
    month_ends=df.groupby("month").date.max().rename("mend").reset_index()
    snap=df.merge(month_ends,left_on=["month","date"],right_on=["month","mend"])
    snap=snap[(snap.close>=5)&(snap.med_dv21>=1e6)&(snap.hist_n>=252)].copy()
    snap=pd.merge_asof(snap.sort_values("date"),sh.sort_values("date"),
                       on="date",by="ticker",direction="backward")
    snap["mktcap"]=snap.close*snap.shares_out
    snap=snap.dropna(subset=["mktcap"])
    snap["rank"]=snap.groupby("month").mktcap.rank(ascending=False,method="first")
    snap["group"]=np.select([snap["rank"]<=500,snap["rank"]<=1500,snap["rank"]<=3000],
                            ["TOP500","MID","SMALL"],default="OUT")
    snap=snap[snap.group!="OUT"]
    snap["eff_month"]=snap.month+1
    log("universe snaps",len(snap),snap.groupby("group").size().to_dict())
    uni=snap[["ticker","eff_month","group","med_dv21"]].rename(
        columns={"eff_month":"month","med_dv21":"adv"})
    d=df.merge(uni,on=["ticker","month"],how="inner")
    # group averages that day
    ga=d.groupby(["date","group"])[["overnight","session"]].transform("mean")
    d["p"]=d.overnight-ga.overnight
    d["sess_resid"]=d.session-ga.session
    del df
    d=d.sort_values(["ticker","date"])
    gg=d.groupby("ticker",sort=False)
    d["next_resid"]=gg.session.shift(-1)-gg.session_med.shift(-1)
    d["logret"]=np.log1p(d.ret_cc.clip(-0.9,5))
    d["cum1_10"]=d.groupby("ticker",sort=False).logret.transform(lambda s: s.shift(-1).rolling(10).sum().shift(-9))
    ev=d[d.p.abs()>3*d.resid_vol].copy()
    ev=ev.dropna(subset=["p","sess_resid","resid_vol"])
    ev["sign"]=np.sign(ev.p)
    ev["rev_bp"]=-ev.sign*ev.sess_resid*1e4
    ev["m0_share"]=-ev.sign*ev.sess_resid/ev.p.abs()*100
    ev["next_share"]=-ev.sign*ev.next_resid/ev.p.abs()*100
    ev["cum_share"]=-ev.sign*ev.cum1_10/ev.p.abs()*100
    ev["sample"]=np.where(ev.date.dt.year<=2022,"estimation","holdout")
    cols=["date","ticker","group","sample","p","sess_resid","rev_bp","m0_share",
          "next_share","cum_share","resid_vol","adv","close"]
    ev=ev[cols].sort_values("date")
    ev.to_csv(cache,index=False); log("events",len(ev),ev.groupby(["sample","group"]).size().to_dict())
    # calibration inputs 2019-2022 medians by group (from universe members)
    cal=d[(d.date.dt.year>=2019)&(d.date.dt.year<=2022)].copy()
    cal["tot_vol"]=cal.resid_vol/0.75
    summ=cal.groupby("group").agg(adv=("adv","median"),sigma_tot=("tot_vol","median"),
                                  sigma_resid=("resid_vol","median")).reset_index()
    summ.to_csv(os.path.join(OUT,"calibration_inputs.csv"),index=False)
    log("calibration\n",summ)
    return ev

def cluster_mean(x,clusters):
    x=np.asarray(x,float); ok=np.isfinite(x); x=x[ok]; c=np.asarray(clusters)[ok]
    mu=x.mean(); s=pd.Series(x-mu).groupby(c).sum()
    var=(s**2).sum()/len(x)**2
    return mu,mu/np.sqrt(var) if var>0 else np.nan

def summarise(ev):
    rows=[]
    for (sample,group),d in ev.groupby(["sample","group"]):
        m0,t0=cluster_mean(d.m0_share,d.date.dt.date)
        bp,tbp=cluster_mean(d.rev_bp,d.date.dt.date)
        cum,_=cluster_mean(d.cum_share,d.date.dt.date)
        # rho = mean next / mean m0, month-block bootstrap
        rng=np.random.default_rng(11); months=d.date.dt.to_period("M").unique()
        bym={m:d[d.date.dt.to_period("M")==m] for m in months}
        rhos=[]
        for _ in range(1000):
            pick=rng.choice(months,size=len(months),replace=True)
            dd=pd.concat([bym[m] for m in pick])
            if dd.m0_share.mean()!=0: rhos.append(dd.next_share.mean()/dd.m0_share.mean())
        rho=d.next_share.mean()/d.m0_share.mean() if d.m0_share.mean()!=0 else np.nan
        lo,hi=np.nanpercentile(rhos,[2.5,97.5]) if rhos else (np.nan,np.nan)
        lam=-np.log(hi) if hi>0 else np.nan
        rows.append(dict(sample=sample,group=group,events=len(d),m0=m0,t=t0,rev_bp=bp,t_bp=tbp,
                         cum1_10=cum,rho=rho,rho_lo=lo,rho_hi=hi,lambda_floor=lam))
        log("summary",rows[-1])
    # pooled
    for sample,d in ev.groupby("sample"):
        m0,t0=cluster_mean(d.m0_share,d.date.dt.date); bp,tbp=cluster_mean(d.rev_bp,d.date.dt.date)
        cum,_=cluster_mean(d.cum_share,d.date.dt.date)
        rows.append(dict(sample=sample,group="Pooled",events=len(d),m0=m0,t=t0,rev_bp=bp,t_bp=tbp,
                         cum1_10=cum,rho=np.nan,rho_lo=np.nan,rho_hi=np.nan,lambda_floor=np.nan))
    out=pd.DataFrame(rows); out.to_csv(os.path.join(OUT,"event_summary.csv"),index=False)
    return out

def omega(sigma_resid,sigma_tot,adv,nav,gamma=80,Y=0.6,q0=0.01):
    c=2*Y*sigma_tot*nav/np.sqrt(q0*adv)  # A.11: c=2Y sigma NAV/sqrt(q0 ADV)? check dims in notebook
    # paper: c = 2Y sigma_tot NAV / sqrt(q0 ADV)  (from equating 2cQ/NAV = Y sigma sqrt(Q/ADV), Q=q0 ADV)
    return np.sqrt(gamma*sigma_resid**2/c),c

def dollars(ev,summ,cal):
    rows=[]; est=ev[ev["sample"]=="estimation"]; years=est.date.dt.year.nunique()
    for nav in [10e6,100e6,1e9,10e9]:
        free=quad=sqrt=0.0
        for _,r in cal.iterrows():
            d=est[est.group==r.group]; s=summ[(summ["sample"]=="estimation")&(summ.group==r.group)].iloc[0]
            lam={'TOP500':2.7,'MID':1.3,'SMALL':1.1}[r.group]  # paper decay floors
            R=d.rev_bp.mean()/1e4; k=80*r.sigma_resid**2
            om={'TOP500':0.326,'MID':0.167,'SMALL':0.088}[r.group]*np.sqrt(100e6/nav)  # paper Table 4, omega~NAV^-1/2
            kappa=(om/(om+lam))**2
            # cost-free per event fraction NAV: R^2 lam/(4k); events/yr
            per_free=R**2*lam/(4*k); n=len(d)/years
            free+=per_free*n*nav; quad+=kappa*per_free*n*nav
            # sqrt-law simple trader: max_Q R Q-2Y sigma Q^1.5/ADV
            Y=0.6; Qopt=(R*np.sqrt(r.adv)/(3*Y*r.sigma_tot))**2 if R>0 else 0
            sqrt+=max(R*Qopt-2*Y*r.sigma_tot*Qopt**1.5/np.sqrt(r.adv),0)*n
        rows.append(dict(nav=nav,cost_free=free,quadratic=quad,sqrt_law=sqrt,
                         quad_pct_nav=quad/nav*100))
    out=pd.DataFrame(rows); out.to_csv(os.path.join(OUT,"dollars.csv"),index=False); return out

if __name__=="__main__":
    df=load(); ev=build_events(df); summ=summarise(ev)
    cal=pd.read_csv(os.path.join(OUT,"calibration_inputs.csv"))
    print(summ.to_string()); print(cal)
    # omega table gamma 20/80/320 NAV100M
    for _,r in cal.iterrows():
        for gamma in [20,80,320]:
            om,c=omega(r.sigma_resid,r.sigma_tot,r.adv,100e6,gamma)
            print(r.group,gamma,"omega",round(om,3))
    print(dollars(ev,summ,cal).to_string())
