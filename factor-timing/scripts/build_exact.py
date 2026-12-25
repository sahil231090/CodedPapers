"""Factor Timing exact redo (Fotopoulos SSRN 7798779, PDF 7 Dec 2026).
Design: FF5+Mom; 7 state vars, 12m raw changes, rolling-120m z clip +-3;
Euclidean distance, exclude last 36m, eligible from 1978-03 (Table 2 N);
dynamic scan grid p=10,15,...,100 (assumed step 5, paper unstated),
alpha=0.20 both stages; scan at X_{t-2} vs R_{t-1} selects p, apply X_{t-1}
predict month t; nonparam=empirical CDF + Wilcoxon, normal=predictive t + t-test;
Average=mean of normal/nonparam signs; gross norm; LO clip; drift-adj costs 20bp.
Free data: French, FRED no-key. Cached downloads, progress log.
"""
import numpy as np, pandas as pd, os, time, urllib.request, json
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT=os.path.dirname(os.path.abspath(__file__))+'/..'
CACHE=os.path.join(ROOT,'.cache')
def log(m): print(time.strftime('%H:%M:%S'),m,flush=True)
os.makedirs(CACHE,exist_ok=True); os.makedirs(f'{ROOT}/results',exist_ok=True); os.makedirs(f'{ROOT}/figures',exist_ok=True)

def fred(sid):
    p=f'{CACHE}/{sid}.csv'
    if not os.path.exists(p):
        urllib.request.urlretrieve(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}',p); log(f'fetched {sid}')
    df=pd.read_csv(p); df.columns=['date','v']; df['date']=pd.to_datetime(df['date'])
    df['v']=pd.to_numeric(df['v'],errors='coerce')
    s=df.dropna().set_index('date')['v']; s.index=s.index.to_period('M')
    return s[~s.index.duplicated(keep='last')].sort_index()

def read_french(path,cols):
    rows=[]
    for line in open(path):
        p=[x.strip() for x in line.split(',')]
        if len(p)==len(cols)+1 and p[0].isdigit() and len(p[0])==6: rows.append([p[0]]+[float(x) for x in p[1:]])
    df=pd.DataFrame(rows,columns=['ym']+cols); df.index=pd.PeriodIndex(df.ym,freq='M')
    return df.drop(columns='ym')/100
def french_csv(name):
    import zipfile, io
    p=f'{CACHE}/{name}.csv'
    if not os.path.exists(p):
        url=f'https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}_CSV.zip'
        data=urllib.request.urlopen(url).read(); z=zipfile.ZipFile(io.BytesIO(data))
        open(p,'wb').write(z.read(z.namelist()[0])); log(f'fetched {name}')
    return p
ff=read_french(french_csv('F-F_Research_Data_5_Factors_2x3'),['Mkt-RF','SMB','HML','RMW','CMA','RF'])
mom=read_french(french_csv('F-F_Momentum_Factor'),['Mom']); fac=ff.join(mom,how='inner')
FACTORS=['Mkt-RF','SMB','HML','RMW','CMA','Mom']; F=fac[FACTORS]
log(f'factors {fac.index.min()}..{fac.index.max()}')

eq=fred('SPASTT01USM661N')          # OECD US share price (paper backfill source)
gs10,tb3=fred('GS10'),fred('TB3MS') # 10y, 3m
wti=fred('WTISPLC'); copper=fred('WPUSI019011')  # paper appendix series
vix=fred('VIXCLS'); cpi=fred('CPIAUCSL')
# pre-1990 vol: rolling 12m sd of monthly equity returns *sqrt(12), in % (paper appendix)
realvol=eq.pct_change().rolling(12).std()*np.sqrt(12)*100
vol=vix.copy(); vol.loc[vol.index<pd.Period('1990-01','M')]=realvol
vol=vol.combine_first(realvol)
# stock-bond corr: 120m rolling corr of overlapping 3m inflation-adj returns (paper appendix)
# bond return approx: carry - duration*dYield; duration 8 base (TLT~17 sensitivity in variants)
def sbcorr(duration):
    s3=eq.pct_change(3)-cpi.pct_change(3)
    b3=(gs10.shift(3)/100)/4-duration*(gs10-gs10.shift(3))/100-cpi.pct_change(3)
    return s3.rolling(120).corr(b3)
state=pd.DataFrame({'equity':eq,'curve':gs10-tb3,'oil':wti,'copper':copper,
                    'tbill':tb3,'vol':vol,'sbcorr':sbcorr(8.0)})
log(f'state complete {state.dropna().index.min()}..{state.dropna().index.max()}')
ann=state.diff(12)
z=((ann-ann.rolling(120).mean())/ann.rolling(120).std()).clip(-3,3).dropna()
log(f'z {z.index.min()}..{z.index.max()} n={len(z)}')
# paper Table 1 check
print('z mean/std\n',pd.DataFrame({'mean':z.mean(),'std':z.std(),'acf1':[z[c].autocorr(1) for c in z]}).round(3).to_string())
z.to_pickle(f'{ROOT}/results/state_z.pkl')

ELIG_START=pd.Period('1978-03','M')  # matches Table 2 N at every date
GRID=list(range(10,101,5)); ALPHA=0.20
months=pd.period_range('1985-01','2025-09',freq='M')
# distance matrix: rows signal month s (state X_s), cols hist month i
Z=z; hist_months=[m for m in Z.index if m>=ELIG_START]
H=Z.loc[hist_months].values
nxt=F.reindex(pd.PeriodIndex(hist_months)+1).values  # next-month returns after hist month

def select(s, p):
    """hist indices selected for state month s at percentile p (exclude last 36m: i<=s-36)"""
    d=((H-Z.loc[s].values)**2).sum(axis=1)
    elig=np.array([m<=s-36 for m in hist_months])
    idx=np.where(elig)[0]; order=idx[np.argsort(d[idx])]
    k=max(1,int(np.ceil(p/100*len(order))))
    return order[:k], len(order)

def scan_and_predict(t, grid=GRID, alpha=ALPHA):
    """position for return month t: scan X_{t-2} vs R_{t-1}; predict with X_{t-1}."""
    out={}
    for j,f in enumerate(FACTORS):
        Rlast=F.loc[t-1,f]
        for method in ['normal','nonparam']:
            pstar=100
            for p in grid:
                sel,_=select(t-2,p); x=nxt[sel,j]; x=x[~np.isnan(x)]
                if method=='nonparam':
                    cdf=(x<=Rlast).mean(); pscan=(1-cdf) if Rlast>=0 else cdf
                else:
                    tt=(Rlast-x.mean())/(x.std(ddof=1)*np.sqrt(1+1/len(x)))
                    pscan=1-stats.t.cdf(tt,len(x)-1) if Rlast>=0 else stats.t.cdf(tt,len(x)-1)
                if pscan>alpha: pstar=p; break
            sel,nelig=select(t-1,pstar); x=nxt[sel,j]; x=x[~np.isnan(x)]
            if method=='nonparam':
                pv=stats.wilcoxon(x).pvalue if np.any(x!=0) else 1.0
            else:
                pv=stats.ttest_1samp(x,0).pvalue
            sign=np.sign(x.mean()) if pv<alpha else 0.0
            out[(f,method)]=(sign,x.mean(),pstar,len(x))
    return out

def static_sign(t,p):
    sel,_=select(t-1,p); x=nxt[sel]
    return np.sign(np.nanmean(x,axis=0)), np.nanmean(x,axis=0)

rows=[]; preds=[]
for i,t in enumerate(months):
    if i%100==0: log(f'month {i}/{len(months)} {t}')
    o=scan_and_predict(t); rec={'month':t}; pr={'month':t}
    for f in FACTORS:
        sn,mn,pn,nn=o[(f,'normal')]; sp,mp,pp,np_=o[(f,'nonparam')]
        rec[f'{f}_normal']=sn; rec[f'{f}_nonparam']=sp; rec[f'{f}_average']=(sn+sp)/2
        rec[f'{f}_p_normal']=pn; rec[f'{f}_p_nonparam']=pp; rec[f'{f}_n']=np_
        pr[f]=mp
    for p in [40]:
        s,_=static_sign(t,p)
        for j,f in enumerate(FACTORS): rec[f'{f}_p40']=s[j]
    s,_=static_sign(t,None) if False else (None,None)
    # factor-specific static p = [60,10,45,50,55,10]
    for j,f in enumerate(FACTORS):
        sel,_=select(t-1,[60,10,45,50,55,10][j]); rec[f'{f}_fspec']=np.sign(np.nanmean(nxt[sel,j]))
    rows.append(rec); preds.append(pr)
sig=pd.DataFrame(rows).set_index('month'); pred=pd.DataFrame(preds).set_index('month')
sig.to_pickle(f'{ROOT}/results/signals.pkl'); pred.to_pickle(f'{ROOT}/results/pred.pkl')
log('chosen p nonparam dist: '+str(sig[[f'{f}_p_nonparam' for f in FACTORS]].stack().value_counts(normalize=True).sort_index().round(3).to_dict()))
log('zero share nonparam: '+str((sig[[f'{f}_nonparam' for f in FACTORS]]==0).mean().round(3).to_dict()))

def weights(suffix,long_only=False):
    S=sig[[f'{f}_{suffix}' for f in FACTORS]].copy(); S.columns=FACTORS
    if long_only: S=S.clip(lower=0)
    g=S.abs().sum(axis=1).replace(0,np.nan)
    return S.div(g,axis=0).fillna(0)
def port_ret(W):
    return (W*F.reindex(W.index)).sum(axis=1)
def net_ret(W,x=0.002):
    r=port_ret(W); out=[]
    Wp=W.shift(1)
    for t in W.index:
        if pd.isna(Wp.loc[t]).all(): out.append(r.loc[t]); continue
        drift=Wp.loc[t]*(1+F.loc[t])/(1+r.shift(1).loc[t]) if t!=W.index[0] else Wp.loc[t]
        # drift of weights held into month t uses return t-1? paper eq25: w_{t-1} drifted by r_t, cost in t
        out.append(r.loc[t])
    # implement paper literally: cost_t = x*0.5*sum|w_t - drift(w_{t-1},r_t)|, net_t=r_t-cost_t
    net=r.copy()
    for i,t in enumerate(W.index):
        if i==0: continue
        wp=W.iloc[i-1]; drift=wp*(1+F.loc[t])/(1+r.loc[t])
        net.loc[t]=r.loc[t]-x*0.5*np.abs(W.loc[t]-drift).sum()
    return net
def stats(r):
    r=r.dropna(); cum=(1+r).prod()-1
    dd=((1+r).cumprod()/(1+r).cumprod().cummax()-1).min()
    return dict(n=len(r),cum_pct=cum*100,sharpe=r.mean()/r.std()*np.sqrt(12),
                sortino=r.mean()/r[r<0].std()*np.sqrt(12),mdd_pct=dd*100)
periods={'1985-2025':('1985-01','2025-09'),'1995-2025':('1995-01','2025-09'),
         '2005-2025':('2005-01','2025-09'),'2015-2025':('2015-01','2025-09')}
strats={}
benchW=pd.DataFrame(1/6,index=months,columns=FACTORS); strats['Benchmark']=(benchW,port_ret(benchW),net_ret(benchW))
for suffix,label in [('p40','Simple p=40'),('fspec','Factor-specific p'),('average','Average'),
                     ('normal','Normal'),('nonparam','Non-parametric')]:
    for lo,tag in [(False,'LS'),(True,'LO')]:
        W=weights(suffix,lo); strats[f'{label} {tag}']=(W,port_ret(W),net_ret(W))
# MVO: predicted (nonparam mean) + expanding residual cov; residuals from pred vs realised
resid=F.reindex(pred.index)-pred
mvo={k:[] for k in ['FT','FI','MT','AT','PAT']}; mvo_idx=[]
for i,t in enumerate(months):
    past=resid.loc[:t-1].dropna()
    if len(past)<60: continue
    Sigma=np.cov(past.values.T); Sinv=np.linalg.pinv(Sigma)
    muC=pred.loc[t].values; muU=F.loc[:t-1].mean().values
    mus={'FT':muC,'FI':muU,'MT':np.r_[muC[0],muU[1:]],'AT':np.r_[muU[0],muC[1:]],
         'PAT':np.r_[0,muC[1:]-muU[1:]]}
    mvo_idx.append(t)
    for k,mu in mus.items():
        w=Sinv@mu; w=w/np.abs(w).sum(); mvo[k].append(w@F.loc[t].values)
for k in mvo: strats[f'MVO {k}']=(None,pd.Series(mvo[k],index=mvo_idx),None)

out=[]
for pname,(a,b) in periods.items():
    bench=strats['Benchmark'][1].loc[a:b]
    for name,(W,gross,net) in strats.items():
        for label,r in [('gross',gross),('net20bp',net)]:
            if r is None: continue
            rr=r.loc[a:b]; s=stats(rr)
            s.update(period=pname,strategy=name,costs=label,corr=rr.corr(bench.loc[rr.index]))
            out.append(s)
res=pd.DataFrame(out); res.to_csv(f'{ROOT}/results/performance.csv',index=False)
pd.set_option('display.width',220)
for costs in ['gross','net20bp']:
    print('\n',costs); print(res[res.costs==costs].pivot(index='strategy',columns='period',values='cum_pct').round(1).to_string())
    print(res[res.costs==costs].pivot(index='strategy',columns='period',values='sharpe').round(2).to_string())
# figures
plt.rcParams.update({'font.size':13})
fig,axes=plt.subplots(2,1,figsize=(11,9),sharex=True)
for ax,tag in [(axes[0],'LS'),(axes[1],'LO')]:
    for name in ['Benchmark',f'Simple p=40 {tag}',f'Normal {tag}',f'Non-parametric {tag}']:
        r=strats[name][1]; ax.plot(r.index.to_timestamp(),(1+r).cumprod(),label=name,lw=2)
    ax.set_yscale('log'); ax.grid(alpha=.3); ax.legend(fontsize=11); ax.set_ylabel('cum. wealth (gross)')
axes[0].set_title('Factor timing exact redo — gross, gross-normalised')
fig.tight_layout(); fig.savefig(f'{ROOT}/figures/cumulative.png',dpi=150)
fig,ax=plt.subplots(figsize=(11,5))
sig[[f'{f}_p_nonparam' for f in FACTORS]].rolling(24).mean().plot(ax=ax,lw=1.5)
ax.set_ylabel('chosen percentile (24m avg)'); ax.grid(alpha=.3); ax.set_title('Dynamic percentile, non-parametric')
fig.tight_layout(); fig.savefig(f'{ROOT}/figures/percentiles.png',dpi=150)
log('done')
