"""Replication of Eze & Mirdala (SSRN 7803958) Table 2 (eq.3 reopening)
and Table 3 / eq.(1) Monday-fix endpoint rule.

Endpoint rule: no regressor shares a price with another regressor or target.
Eq3: gap = log FX Fri 17:00 NY close -> Sun reopen+1h (HistData 1m bid,
local per USD); xw = crypto log move Fri close+1h -> Sun reopen;
xf = interbank log move Fri 14:00 Frankfurt -> close-1h.
Quote-age limit applied to ALL FOUR interbank quotes (fix, control-end,
close, target). Variants: target+2h, control ending at close (xf2).
Eq1: dfix = log ECB fix Fri->Mon (local per USD); xa = crypto Fri fix
(14:00 Frankfurt) -> Fri close; xw as above. 18 routes (10 ccys).
"""
import numpy as np, pandas as pd, json
from zoneinfo import ZoneInfo
from scipy import stats

import os
BASE = os.environ.get("CRYPTO_FX_DATA", "data")
OUT = os.environ.get("CRYPTO_FX_OUT", ".")
NY, FRA = ZoneInfo("America/New_York"), ZoneInfo("Europe/Berlin")
rng = np.random.default_rng(20261221)

ROUTES = {  # ccy: (histdata pair or None, invert, [(route,num,den,invert)])
 "EUR": ("EURUSD", True,  [("btc","BTCEUR","BTCUSDT",0),("stable",None,"EURUSDT",1)]),
 "GBP": ("GBPUSD", True,  [("btc","BTCGBP","BTCUSDT",0),("stable",None,"GBPUSDT",1)]),
 "AUD": ("AUDUSD", True,  [("btc","BTCAUD","BTCUSDT",0),("stable",None,"AUDUSDT",1)]),
 "JPY": ("USDJPY", False, [("btc","BTCJPY","BTCUSDT",0)]),
 "BRL": (None, False,     [("btc","BTCBRL","BTCUSDT",0),("stable","USDTBRL",None,0)]),
 "MXN": ("USDMXN", False, [("btc","BTCMXN","BTCUSDT",0)]),
 "ZAR": ("USDZAR", False, [("btc","BTCZAR","BTCUSDT",0),("stable","USDTZAR",None,0)]),
 "PLN": ("USDPLN", False, [("btc","BTCPLN","BTCUSDT",0),("stable","USDTPLN",None,0)]),
 "RON": (None, False,     [("btc","BTCRON","BTCUSDT",0),("stable","USDTRON",None,0)]),
 "TRY": ("USDTRY", False, [("btc","BTCTRY","BTCUSDT",0),("stable","USDTTRY",None,0)]),
}

def binance_close(pair):
    df = pd.read_parquet(f"{BASE}/binance/{pair}_1h.parquet", columns=["open_time","close"])
    s = pd.Series(df.close.values, index=pd.DatetimeIndex(df.open_time)+pd.Timedelta(hours=1))
    return s[~s.index.duplicated()].sort_index()

def histdata(pair, invert):
    df = pd.read_parquet(f"{BASE}/histdata/{pair}_M1.parquet", columns=["datetime_utc","close"])
    vals = 1.0/df.close.values if invert else df.close.values
    s = pd.Series(vals, index=pd.DatetimeIndex(df.datetime_utc))
    return s[~s.index.duplicated()].sort_index()

def quote(s, t, side):
    """side -1: last at/before t; +1: first at/after t. Returns (price, age_min)."""
    idx = s.index
    i = idx.searchsorted(t, side="right")-1 if side<0 else idx.searchsorted(t, side="left")
    if i < 0 or i >= len(s): return np.nan, np.inf
    age = abs((t-idx[i]).total_seconds())/60.0
    return s.iloc[i], age

def build_panel():
    ecb = pd.read_csv(f"{BASE}/fixes/eurofxref-hist.csv")
    ecb = ecb[ecb.Date.str.match(r"\d{4}-\d{2}-\d{2}")].set_index("Date")
    for c in ecb.columns: ecb[c] = pd.to_numeric(ecb[c], errors="coerce")
    fix_dates = set(ecb.index)
    rows = []
    fridays = pd.date_range("2020-01-03", "2026-10-23", freq="W-FRI")
    for ccy,(pair,inv,routes) in ROUTES.items():
        fx = histdata(pair,inv) if pair else None
        crypto = {}
        for route,num,den,cinv in routes:
            if num and den: s = binance_close(num)/binance_close(den)
            elif num: s = binance_close(num)
            else: s = 1.0/binance_close(den)
            crypto[route] = s.dropna()
        # ECB fix local per USD
        if ccy=="EUR": fixs = 1.0/ecb["USD"]
        else: fixs = ecb[ccy]/ecb["USD"]
        for fri in fridays:
            d = fri.date(); mon = d+pd.Timedelta(days=3); sun = d+pd.Timedelta(days=2)
            if str(d) not in fix_dates or str(mon) not in fix_dates: continue
            close = pd.Timestamp(d.year,d.month,d.day,17,tzinfo=NY).tz_convert("UTC")
            reopen = pd.Timestamp(sun.year,sun.month,sun.day,17,tzinfo=NY).tz_convert("UTC")
            fixt = pd.Timestamp(d.year,d.month,d.day,14,tzinfo=FRA).tz_convert("UTC")
            rec = dict(ccy=ccy, friday=str(d), monday=str(mon))
            if fx is not None:
                p_fix,a_fix = quote(fx,fixt,-1)
                p_cm1,a_cm1 = quote(fx,close-pd.Timedelta(hours=1),-1)
                p_close,a_close = quote(fx,close,-1)
                p_t1,a_t1 = quote(fx,reopen+pd.Timedelta(hours=1),+1)
                p_t2,a_t2 = quote(fx,reopen+pd.Timedelta(hours=2),+1)
                rec.update(gap=np.log(p_t1/p_close), gap2=np.log(p_t2/p_close),
                           xf=np.log(p_cm1/p_fix), xf_close=np.log(p_close/p_fix),
                           age_fix=a_fix, age_cm1=a_cm1, age_close=a_close,
                           age_t1=a_t1, age_t2=a_t2,
                           age_max=max(a_fix,a_cm1,a_close,a_t1),
                           age_max2=max(a_fix,a_cm1,a_close,a_t2))
            f_fri, f_mon = fixs.get(str(d),np.nan), fixs.get(str(mon),np.nan)
            rec["dfix"] = np.log(f_mon/f_fri) if np.isfinite(f_fri) and np.isfinite(f_mon) else np.nan
            for route,s in crypto.items():
                def g(t): return s.get(t,np.nan)
                xa0,xa1 = g(fixt), g(close)
                xw0,xw1 = g(close+pd.Timedelta(hours=1)), g(reopen)
                xw0b = g(close+pd.Timedelta(hours=2))
                if not all(np.isfinite([xa0,xa1,xw0,xw1])): continue
                r = dict(rec, route=f"{ccy}-{route}", xa=np.log(xa1/xa0),
                         xw=np.log(xw1/xw0), xw2=np.log(xw1/xw0b) if np.isfinite(xw0b) else np.nan,
                         x_part_w=np.log(xw1/xa1))  # partitioned close->reopen
                # partitioned Monday window reopen->Mon fix time
                mont = pd.Timestamp(mon.year,mon.month,mon.day,14,tzinfo=FRA).tz_convert("UTC")
                xm = g(mont)
                r["x_part_m"] = np.log(xm/xw1) if np.isfinite(xm) else np.nan
                rows.append(r)
    df = pd.DataFrame(rows)
    df["sample"] = np.where(df.friday<"2021-01-01","holdout","main")
    return df

# ---------- estimation ----------
def demean(d, cols, by="route"):
    dd = d.copy()
    for c in cols: dd[c] = dd[c]-dd.groupby(by)[c].transform("mean")
    return dd

def ols_fe(d, y, xs):
    dd = demean(d,[y]+xs); X=dd[xs].values; yy=dd[y].values
    XtXi=np.linalg.pinv(X.T@X); beta=XtXi@(X.T@yy); resid=yy-X@beta
    codes=pd.factorize(dd.friday)[0]; U=np.zeros((codes.max()+1,len(xs)))
    np.add.at(U,codes,X*resid[:,None]); meat=U.T@U
    cov=XtXi@meat@XtXi; se=np.sqrt(np.diag(cov))
    # df approx: clusters-1
    G=dd.friday.nunique(); t=beta/se; p=2*stats.t.sf(np.abs(t),G-1)
    return beta,se,p,resid

def boot_ci(d,y,xs,coef=-1,block=1,B=999,quantile=False):
    fridays=np.array(sorted(d.friday.unique())); G=len(fridays)
    groups={f:d[d.friday==f] for f in fridays}
    vals=[]
    for b in range(B):
        if block==1: pick=rng.choice(fridays,G,replace=True)
        else:
            starts=rng.integers(0,G,int(np.ceil(G/block)))
            pick=np.concatenate([fridays[(s+np.arange(block))%G] for s in starts])[:G]
        bd=pd.concat([groups[f] for f in pick],ignore_index=True)
        # duplicated weekends must be distinct clusters for FE demeaning only (fine as-is)
        try:
            if quantile: v=median_fe(bd,y,xs)[coef]
            else: v=ols_fe(bd,y,xs)[0][coef]
            if np.isfinite(v): vals.append(v)
        except Exception: pass
    vals=np.array(vals)
    return np.percentile(vals,[2.5,97.5]), len(vals)

def median_fe(d,y,xs):
    # LAD with route dummies via HiGHS linprog: min sum(u+v) s.t. Xb+u-v=y
    from scipy.optimize import linprog
    from scipy import sparse
    dd=demean(d,[y]+xs)  # FE via within transform (approx. to dummy LAD)
    X=dd[xs].values; yy=dd[y].values; n,k=X.shape
    c=np.concatenate([np.zeros(k),np.ones(2*n)])
    A=sparse.hstack([sparse.csr_matrix(X),sparse.eye(n),-sparse.eye(n)]).tocsr()
    res=linprog(c,A_eq=A,b_eq=yy,bounds=[(None,None)]*k+[(0,None)]*(2*n),method="highs")
    return res.x[:len(xs)]

def row(label,d,y="gap",xs=("xf","xw"),boot=False,block=1,median=False):
    if median:
        b=median_fe(d,y,list(xs))[-1]; ci,nb=boot_ci(d,y,list(xs),quantile=True,B=999)
        print(f"{label}: N={len(d)}/{d.friday.nunique()}wk median beta={b:.3f} bootCI[{ci[0]:.3f},{ci[1]:.3f}] ({nb})")
        return dict(label=label,n=len(d),wk=d.friday.nunique(),beta=b,lo=ci[0],hi=ci[1])
    beta,se,p,_=ols_fe(d,y,list(xs))
    ci=None
    if boot: ci,nb=boot_ci(d,y,list(xs),block=block)
    else: ci=[beta[-1]-1.96*se[-1],beta[-1]+1.96*se[-1]]
    print(f"{label}: N={len(d)}/{d.friday.nunique()}wk beta={beta[-1]:.3f} (SE {se[-1]:.3f}) CI[{ci[0]:.3f},{ci[1]:.3f}] p={p[-1]:.3f}")
    return dict(label=label,n=len(d),wk=d.friday.nunique(),beta=beta[-1],se=se[-1],lo=ci[0],hi=ci[1],p=p[-1])

def forecast_eval(train,test,y,xs_r,xs_u):
    """Per-route OLS with intercept fitted on train, evaluated on test rows."""
    errs_r,errs_u,ys,fr=[],[],[],[]
    for route,g in test.groupby("route"):
        tr=train[train.route==route]
        if len(tr)<30 or len(g)<1: continue
        def fitpred(xs):
            X=np.column_stack([np.ones(len(tr))]+[tr[c].values for c in xs])
            coef,*_=np.linalg.lstsq(X,tr[y].values,rcond=None)
            Xt=np.column_stack([np.ones(len(g))]+[g[c].values for c in xs])
            return Xt@coef
        pr,pu=fitpred(xs_r),fitpred(xs_u)
        errs_r.extend(g[y].values-pr); errs_u.extend(g[y].values-pu)
        ys.extend(g[y].values); fr.extend(g.friday.values)
    er,eu,fr=np.array(errs_r),np.array(errs_u),np.array(fr)
    loss=1-np.mean(eu**2)/np.mean(er**2)
    f=er**2-(eu**2-( (np.array(ys)-er)-(np.array(ys)-eu) )**2)
    # Clark-West: mean f, cluster by weekend
    fc=pd.Series(f).groupby(fr).sum(); G=len(fc)
    se=np.sqrt(np.sum((fc-fc.mean()*0)**2))/len(f)  # approx cluster se of mean
    # proper: var(mean)= sum_g (sum f - n_g*mean)^2 / N^2
    ng=pd.Series(f).groupby(fr).size(); mean=f.mean()
    var=np.sum((fc-ng*mean)**2)/len(f)**2; se=np.sqrt(var)
    t=mean/se; p=stats.t.sf(t,G-1)
    return loss,p,len(er),len(set(fr)),er,eu,fr

if __name__=="__main__":
    df=build_panel()
    df.to_parquet(f"{OUT}/weekend_panel.parquet")
    df.to_csv(f"{OUT}/weekend_panel.csv",index=False)
    eq3=df[df.gap.notna()].copy()
    print("panel rows",len(df),"eq3 rows(no age limit)",len(eq3))
    print(eq3.groupby(["sample","route"]).size().unstack(fill_value=0).to_string())
    main15=eq3[(eq3["sample"]=="main")&(eq3.age_max<=15)]
    hold15=eq3[(eq3["sample"]=="holdout")&(eq3.age_max<=15)]
    print("\nroute counts main15:\n",main15.groupby("route").size().to_string())
    print("route counts hold15:\n",hold15.groupby("route").size().to_string())
    res=[]
    res.append(row("MAIN LS",main15,boot=True))
    ci,_=boot_ci(main15,"gap",["xf","xw"],block=4); print("MAIN moving-block4 CI",np.round(ci,3))
    res.append(row("MAIN median",main15,median=True))
    m2=eq3[(eq3["sample"]=="main")&(eq3.age_max<=15)&(eq3.age_t2<=15)]
    res.append(row("MAIN target+2h",m2,y="gap2"))
    res.append(row("MAIN control@close",main15,xs=("xf_close","xw")))
    for lim in (30,60):
        d=eq3[(eq3["sample"]=="main")&(eq3.age_max<=lim)]
        res.append(row(f"MAIN age{lim}",d,boot=True))
    for lim in (15,30,60):
        d=eq3[(eq3["sample"]=="main")&(eq3.age_max<=lim)&(eq3.friday!="2021-03-19")]
        res.append(row(f"MAIN age{lim} ex22Mar21",d,boot=True))
    res.append(row("MAIN ex1Feb25 tariff",main15[main15.friday!="2025-01-31"]))
    # leave-one-weekend-out
    lows=[]
    for f in sorted(main15.friday.unique()):
        lows.append(ols_fe(main15[main15.friday!=f],"gap",["xf","xw"])[0][-1])
    print(f"LOWO range [{min(lows):.3f},{max(lows):.3f}]")
    res.append(row("HOLDOUT LS",hold15,boot=True))
    res.append(row("HOLDOUT median",hold15,median=True))
    # forecasts
    loss,p,n,wk,er,eu,fr=forecast_eval(main15,hold15,"gap",["xf"],["xf","xw"])
    print(f"Forecast fit-main eval-2020: loss red={loss:.3f} CW p={p:.3f} N={n}/{wk}wk")
    # bootstrap CI for loss reduction resampling holdout weekends (models fixed via errs)
    fr_u=np.unique(fr); losses=[]
    for b in range(999):
        pick=rng.choice(fr_u,len(fr_u),replace=True)
        idx=np.concatenate([np.where(fr==f)[0] for f in pick])
        losses.append(1-np.mean(eu[idx]**2)/np.mean(er[idx]**2))
    print(" loss 90% boot CI",np.round(np.percentile(losses,[5,95]),3))
    # expanding window main: pooled FE, start half weekends
    fridays=np.array(sorted(main15.friday.unique())); start=len(fridays)//2
    errs_r,errs_u,frl=[],[],[]
    for i in range(start,len(fridays)):
        tr=main15[main15.friday.isin(fridays[:i])]; te=main15[main15.friday==fridays[i]]
        for xs,store in [(["xf"],errs_r),(["xf","xw"],errs_u)]:
            dd=demean(tr,["gap"]+xs); X=dd[xs].values
            coef=np.linalg.pinv(X.T@X)@(X.T@dd.gap.values)
            means=tr.groupby("route")[["gap"]+xs].mean()
            for _,r in te.iterrows():
                if r.route not in means.index: continue
                pred=means.loc[r.route,"gap"]+sum(coef[j]*(r[c]-means.loc[r.route,c]) for j,c in enumerate(xs))
                store.append(r.gap-pred)
                if xs==["xf"]: frl.append(r.friday)
    er,eu=np.array(errs_r),np.array(errs_u)
    print(f"Expanding main: N={len(er)} loss red={1-np.mean(eu**2)/np.mean(er**2):.3f}")
    # sign agreement + permutation
    for lab,d in [("main",main15),("holdout",hold15)]:
        dd=d[(d.xw!=0)&(d.gap!=0)]
        print(lab,"sign agree",round(np.mean(np.sign(dd.xw)==np.sign(dd.gap)),3),len(dd))
    dd=main15[(main15.xw!=0)&(main15.gap!=0)].copy()
    dd["cov"]=dd.groupby("friday").route.transform(lambda s:",".join(sorted(s)))
    strata=dd.groupby("cov").filter(lambda g:g.friday.nunique()>=10)
    obs=np.mean(np.sign(strata.xw)==np.sign(strata.gap))
    mats=[]
    for _,g in strata.groupby("cov"):
        routes=sorted(g.route.unique()); wks=sorted(g.friday.unique())
        X=np.zeros((len(wks),len(routes))); G=np.zeros_like(X)
        for i,w in enumerate(wks):
            gg=g[g.friday==w].set_index("route").loc[routes]
            X[i]=np.sign(gg.xw); G[i]=np.sign(gg.gap)
        mats.append((X,G))
    null=[]
    for b in range(999):
        tot=hit=0
        for X,G in mats:
            hit+=np.sum(X==G[rng.permutation(len(X))]); tot+=X.size
        null.append(hit/tot)
    null=np.array(null)
    print(f"Permutation strata: N={len(strata)} obs={obs:.3f} nullmean={null.mean():.3f} p={(np.sum(null>=obs)+1)/1000:.3f}")
    # by currency
    for ccy in ["EUR","GBP","AUD","JPY","MXN","ZAR","PLN","TRY"]:
        d=main15[main15.ccy==ccy]
        if len(d)>30: row(f"  {ccy} main",d)
        d=hold15[hold15.ccy==ccy]
        if len(d)>20: row(f"  {ccy} holdout",d)
    # Monday fix eq1, main sample only? paper Table3 291 weekends 2021-2026
    mf=df[(df["sample"]=="main")&df.dfix.notna()].copy()
    print("\nMonday-fix panel",len(mf),mf.friday.nunique(),"routes",mf.route.nunique())
    print(mf.groupby("route").size().to_string())
    row("MF partitioned (xa,x_part_w,x_part_m)",mf,y="dfix",xs=("xa","x_part_w","x_part_m"))
    # weekend coef is middle; row() reports last coef -> do manually
    for lab,xs in [("MF partitioned wk coef",("xa","x_part_w","x_part_m")),
                   ("MF Monday dropped",("xa","x_part_w")),
                   ("MF endpoint eq1",("xa","xw")),
                   ("MF endpoint +2h",("xa","xw2")),
                   ("MF endpoint exTRY",("xa","xw"))]:
        d=mf[mf.ccy!="TRY"] if "exTRY" in lab else mf
        beta,se,p,_=ols_fe(d,"dfix",list(xs))
        j=1
        print(f"{lab}: N={len(d)}/{d.friday.nunique()}wk beta_w={beta[j]:.3f} (SE {se[j]:.3f}) p={p[j]:.3f}")
    print("corr weekend/Monday partitioned moves",round(mf[["x_part_w","x_part_m"]].corr().iloc[0,1],3))
    b=median_fe(mf,"dfix",["xa","xw"]); print("MF median beta_w",round(b[1],3))
    for route,g in mf.groupby("route"):
        if len(g)>100:
            beta,se,p,_=ols_fe(g.assign(route="x"),"dfix",["xa","xw"]) if False else (None,None,None,None)
            # per-route OLS with intercept, NW-ish cluster=weekend (single obs) -> plain SE
            X=np.column_stack([np.ones(len(g)),g.xa,g.xw]); coef,*_=np.linalg.lstsq(X,g.dfix,rcond=None)
            resid=g.dfix.values-X@coef; s2=resid@resid/(len(g)-3)
            cov=s2*np.linalg.inv(X.T@X); print(f"  MF {route}: N={len(g)} beta_w={coef[2]:.3f} (SE {np.sqrt(cov[2,2]):.3f})")
    json.dump(res,open(f"{OUT}/table2_results.json","w"),indent=1,default=float)
