#!/usr/bin/env python3
"""Tan (2026) exact Phase 1 replication. OSAP 2026.10.
Periods (paper p.4): pre y<SampleStart; in SampleStart<=y<=SampleEnd;
post-sample SampleEnd<y<=PubYear; post-pub y>PubYear. Returns %/mo LS.
"""
import os, json, time
from datetime import datetime, timezone
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo folder
CACHE=os.path.join(BASE,"cache"); RES=os.path.join(BASE,"results"); FIG=os.path.join(BASE,"figures"); LOG=os.path.join(BASE,"logs","phase1.log")
for d in (CACHE,RES,FIG,os.path.dirname(LOG)): os.makedirs(d,exist_ok=True)
def log(m):
    line=f"{datetime.now(timezone.utc).isoformat()} {m}"; print(line,flush=True)
    open(LOG,"a").write(line+"\n")

# ---------- data (cached) ----------
def load_port(name):
    p=os.path.join(CACHE,f"{name}.parquet")
    if os.path.exists(p):
        d=pd.read_parquet(p); log(f"cache {name} {d.shape}"); return d
    import openassetpricing as oap
    t0=time.time(); d=oap.OpenAP().dl_port(name,'pandas')
    log(f"downloaded {name} {d.shape} {time.time()-t0:.0f}s cols={list(d.columns)}")
    d.to_parquet(p); return d

_docp=os.path.join(CACHE,"signal_doc.parquet")
if os.path.exists(_docp):
    doc=pd.read_parquet(_docp)
else:
    import openassetpricing as oap
    doc=oap.OpenAP().dl_signal_doc("pandas"); doc.to_parquet(_docp)
pred=doc[doc['Cat.Signal']=='Predictor'].copy()
assert len(pred)==212
META=pred.set_index('Acronym')

def panel(name):
    d=load_port(name)
    d=d[d['port']=='LS'].copy()
    d['date']=pd.to_datetime(d['date']); d['year']=d['date'].dt.year
    d=d[d['signalname'].isin(META.index)].dropna(subset=['ret']).copy()
    for c in ['Year','SampleStartYear','SampleEndYear']:
        d[c]=d['signalname'].map(META[c]).astype(int)
    y,s,e,p=d['year'].values,d['SampleStartYear'].values,d['SampleEndYear'].values,d['Year'].values
    per=np.where(y<s,'pre',np.where(y<=e,'in',np.where(y<=p,'ps','pub')))
    d['period']=per
    for k in ['pre','ps','pub']: d[k]=(per==k).astype(float)
    d['month']=d['date'].dt.to_period('M').astype(str)
    log(f"panel {name}: {len(d)} obs {d.signalname.nunique()} pred {d.date.min().date()}..{d.date.max().date()} "
        f"periods={pd.Series(per).value_counts().to_dict()}")
    return d

# ---------- FE regression with cluster SE ----------
def demean(df, cols, fe_cols, iters=200, tol=1e-12):
    X=df[cols].values.astype(float).copy()
    codes=[pd.factorize(df[c])[0] for c in fe_cols]
    counts=[np.bincount(c).astype(float) for c in codes]
    for it in range(iters):
        mx=0.0
        for c,cnt in zip(codes,counts):
            sums=np.zeros((len(cnt),X.shape[1])); np.add.at(sums,c,X)
            means=sums/cnt[:,None]; X-=means[c]; mx=max(mx,np.abs(means).max())
        if mx<tol: break
    return X

def fe_reg(df, ycol, xcols, fe_cols, cluster_cols=('month',)):
    """OLS after absorbing FEs; cluster sandwich (one or two-way)."""
    d=df.dropna(subset=[ycol]+xcols).copy()
    Z=demean(d,[ycol]+xcols,list(fe_cols))
    y,X=Z[:,0],Z[:,1:]
    XtX=X.T@X; XtXi=np.linalg.pinv(XtX)
    beta=XtXi@(X.T@y); resid=y-X@beta
    def meat(codes):
        S=np.zeros((codes.max()+1,X.shape[1])); np.add.at(S,codes,X*resid[:,None])
        return S.T@S
    if len(cluster_cols)==1:
        V=XtXi@meat(pd.factorize(d[cluster_cols[0]])[0])@XtXi
    else:
        c1=pd.factorize(d[cluster_cols[0]])[0]; c2=pd.factorize(d[cluster_cols[1]])[0]
        c12=pd.factorize(list(zip(c1,c2)))[0]
        V=XtXi@(meat(c1)+meat(c2)-meat(c12))@XtXi
    se=np.sqrt(np.maximum(np.diag(V),0))
    out={x:(float(beta[i]),float(se[i]),float(beta[i]/se[i]) if se[i]>0 else np.nan) for i,x in enumerate(xcols)}
    out['_n']=len(d); out['_beta']=beta; out['_V']=V; out['_xcols']=xcols
    return out

def diff_est(r,a,b):
    i,j=r['_xcols'].index(a),r['_xcols'].index(b)
    est=r['_beta'][i]-r['_beta'][j]
    var=r['_V'][i,i]+r['_V'][j,j]-2*r['_V'][i,j]; se=np.sqrt(max(var,0))
    return float(est),float(se),float(est/se)

def show(label,r,keys=('pre','ps','pub')):
    s=" ".join(f"{k}={r[k][0]:.3f}(t={r[k][2]:.1f})" for k in keys if k in r)
    log(f"{label}: n={r['_n']} {s}")
    return {k:{'est':r[k][0],'se':r[k][1],'t':r[k][2]} for k in keys if k in r}

R={}
panels={n:panel(n) for n in ['op','deciles_vw','ex_nyse_p20_me']}

# Table 1 checks
log(f"Table1: pub {pred.Year.min()}-{pred.Year.max()} median sample len {(pred.SampleEndYear-pred.SampleStartYear+1).median()} "
    f"median gap {(pred.Year-pred.SampleEndYear).median()} IQR {(pred.Year-pred.SampleEndYear).quantile([.25,.75]).tolist()} "
    f"journals top3 {pred.Journal.isin(['JF','JFE','RFS']).sum() if set(pred.Journal.unique())&{'JF','JFE','RFS'} else pred.Journal.value_counts().head(8).to_dict()}")
log(f"journals: {pred.Journal.value_counts().to_dict()}")
log(f"clear {(pred['Predictability in OP']=='1_clear').sum()} likely {(pred['Predictability in OP']=='2_likely').sum()}")

for name,d in panels.items():
    ins=d[d.period=='in']
    inmean_pooled=ins['ret'].mean()
    inmean_pred=ins.groupby('signalname')['ret'].mean()
    R[name]={'n_pred':int(d.signalname.nunique()),'in_mean_pooled':float(inmean_pooled),
             'period_obs':d.period.value_counts().to_dict(),
             'period_pooled_mean':d.groupby('period')['ret'].mean().to_dict()}
    r=fe_reg(d,'ret',['pre','ps','pub'],['signalname'])
    R[name]['main']=show(f"{name} main predFE cluster-month",r)
    r2=fe_reg(d,'ret',['pre','ps','pub'],['signalname'],cluster_cols=('signalname','month'))
    R[name]['main_twoway']=show(f"{name} main two-way cluster",r2)
    dd=diff_est(r,'pub','ps'); R[name]['pub_minus_ps']={'est':dd[0],'se':dd[1],'t':dd[2]}
    log(f"{name} pub-ps={dd[0]:.3f} se={dd[1]:.3f} t={dd[2]:.2f} share_ps_of_fall={r['ps'][0]/r['pub'][0]:.3f}")
    # scaled
    keep=inmean_pred[inmean_pred>=0.1].index
    ds=d[d.signalname.isin(keep)].copy(); ds['rets']=ds['ret']/ds['signalname'].map(inmean_pred)
    rs=fe_reg(ds,'rets',['pre','ps','pub'],['signalname'])
    R[name]['scaled']=show(f"{name} scaled (drop {212-len(keep)} inmean<0.1)",rs)
    dds=diff_est(rs,'pub','ps'); R[name]['scaled_pub_minus_ps']={'est':dds[0],'se':dds[1],'t':dds[2]}
    log(f"{name} scaled pub-ps={dds[0]:.3f} t={dds[2]:.2f} share={rs['ps'][0]/rs['pub'][0]:.3f}")
    # month FE, drop >2016-12
    dm=d[d.date<='2016-12-31'].copy()
    rm=fe_reg(dm,'ret',['pre','ps','pub'],['signalname','month'])
    R[name]['monthFE']=show(f"{name} monthFE <=2016",rm)
    ddm=diff_est(rm,'pub','ps'); R[name]['monthFE_pub_minus_ps']={'est':ddm[0],'se':ddm[1],'t':ddm[2],
        'ci95':[ddm[0]-1.96*ddm[1],ddm[0]+1.96*ddm[1]]}
    log(f"{name} monthFE pub-ps={ddm[0]:.3f} se={ddm[1]:.3f} t={ddm[2]:.2f} CI[{ddm[0]-1.96*ddm[1]:.3f},{ddm[0]+1.96*ddm[1]:.3f}] share={rm['ps'][0]/rm['pub'][0] if rm['pub'][0]!=0 else np.nan:.3f}")
    rm2=fe_reg(dm,'ret',['pre','ps','pub'],['signalname','month'],cluster_cols=('signalname','month'))
    ddm2=diff_est(rm2,'pub','ps'); log(f"{name} monthFE two-way pub-ps se={ddm2[1]:.3f}")
    # predictors lower after pub
    post=d[d.period=='pub'].groupby('signalname')['ret'].mean()
    common=inmean_pred.index.intersection(post.index)
    lower=int((post[common]<inmean_pred[common]).sum())
    R[name]['lower_after_pub']={'lower':lower,'of':int(len(common))}
    log(f"{name} lower after pub {lower}/{len(common)}")
    # vol / Sharpe median
    stats=[]
    for sig,g in d.groupby('signalname'):
        gi,ga=g[g.period=='in']['ret'],g[g.period=='pub']['ret']
        if len(gi)>11 and len(ga)>11:
            stats.append((sig,gi.std(),ga.std(),gi.mean()/gi.std()*np.sqrt(12),ga.mean()/ga.std()*np.sqrt(12)))
    st=pd.DataFrame(stats,columns=['sig','sd_in','sd_pub','sr_in','sr_pub'])
    R[name]['vol_sharpe']={'n':len(st),'median_vol_ratio':float((st.sd_pub/st.sd_in).median()),
        'median_sr_in':float(st.sr_in.median()),'median_sr_pub':float(st.sr_pub.median())}
    log(f"{name} vol/Sharpe n={len(st)} med vol ratio {(st.sd_pub/st.sd_in).median():.3f} SR {st.sr_in.median():.2f}->{st.sr_pub.median():.2f}")

# ---------- stacked designs ----------
def stacked(d, event='pub', allow_sample=True, control_filter=None, event_study=False):
    """Cohorts by event year g; treated event=g, controls event>g+5 (pub) or
    still-in-sample (sample-end: SampleEnd>g+5 and SampleStart<=g). Window g-5..g+5 years.
    Pub: post = year>g. Sample-end: post=year>g, drop year==g, drop post-pub months, reference in-sample years.
    allow_sample adds pre/ps dummies (pub design)."""
    rows=[]; treated=set(); groups=0
    ev_col='Year' if event=='pub' else 'SampleEndYear'
    years=[g for g in sorted(d[ev_col].unique()) if (g<=2009 if event=='pub' else g<=2006)]
    for g in years:
        if event=='pub':
            tr=d[d.Year==g]; ct=d[d.Year>g+5]
            if control_filter is not None:
                ct=control_filter(ct,g)
            if tr.signalname.nunique()==0 or ct.signalname.nunique()==0: continue
            sub=pd.concat([tr.assign(treat=1),ct.assign(treat=0)])
            sub=sub[(sub.year>=g-5)&(sub.year<=g+5)].copy()
            # treated must have obs both sides? keep all; count later
            sub['post']=(sub.year>g).astype(float)
        else:
            tr=d[d.SampleEndYear==g]
            ct=d[(d.SampleEndYear>g+5)&(d.SampleStartYear<=g)]
            if tr.signalname.nunique()==0 or ct.signalname.nunique()==0: continue
            sub=pd.concat([tr.assign(treat=1),ct.assign(treat=0)])
            sub=sub[(sub.year>=g-5)&(sub.year<=g+5)&(sub.year!=g)].copy()
            sub=sub[~sub.period.isin(['pub','pre'])]  # leave out post-pub and pre-sample; reference = earlier in-sample years
            sub['post']=(sub.year>g).astype(float)
            # reference: in-sample years; drop pre for treated? keep with pre dummy via allow
        if sub[sub.treat==1].signalname.nunique()==0: continue
        sub['stack']=g; sub['rel']=sub.year-g
        rows.append(sub); treated.update(sub[sub.treat==1].signalname.unique()); groups+=1
    S=pd.concat(rows,ignore_index=True)
    S['tp']=S.treat*S.post
    S['sp']=S['stack'].astype(str)+":"+S.signalname
    S['sm']=S['stack'].astype(str)+":"+S.month
    xcols=['tp']
    if allow_sample:
        S['inper']=(S.period=='in').astype(float); xcols+=['inper']
    if event_study:
        for k in range(-5,6):
            if k==0: continue
            S[f'rel{k}']=((S.treat==1)&(S.rel==k)).astype(float)
        xcols=[f'rel{k}' for k in range(-5,6) if k!=0]
    r=fe_reg(S,'ret',xcols,['sp','sm'])
    r2=fe_reg(S,'ret',xcols,['sp','sm'],cluster_cols=('signalname','month'))
    info={'treated_pred':len(treated),'groups':groups,'n_stack_obs':len(S),
          'control_pred':int(S[S.treat==0].signalname.nunique())}
    log(f"stacked {event} allow={allow_sample} es={event_study}: {info}")
    return r,r2,info,S

for name in ['op','deciles_vw']:
    d=panels[name]
    for allow in [True,False]:
        r,r2,info,S=stacked(d,'pub',allow_sample=allow)
        key=f'stacked_pub_allow{allow}'
        R[name][key]={**info,'est':r['tp'][0],'se_month':r['tp'][1],'t':r['tp'][2],'se_twoway':r2['tp'][1],
                      'ci95':[r['tp'][0]-1.96*r['tp'][1],r['tp'][0]+1.96*r['tp'][1]]}
        log(f"{name} {key}: {r['tp'][0]:.3f} se={r['tp'][1]:.3f} t={r['tp'][2]:.2f} se2way={r2['tp'][1]:.3f}")
    r,r2,info,S=stacked(d,'sample',allow_sample=False)
    R[name]['stacked_sample']={**info,'est':r['tp'][0],'se_month':r['tp'][1],'t':r['tp'][2],'se_twoway':r2['tp'][1],
        'ci95':[r['tp'][0]-1.96*r['tp'][1],r['tp'][0]+1.96*r['tp'][1]]}
    log(f"{name} stacked_sample: {r['tp'][0]:.3f} se={r['tp'][1]:.3f} t={r['tp'][2]:.2f}")
    # event study fig2 (no allowance)
    r,_,info,S=stacked(d,'pub',allow_sample=False,event_study=True)
    es={k:{'est':r[f'rel{k}'][0],'se':r[f'rel{k}'][1]} for k in range(-5,6) if k!=0}
    R[name]['stacked_pub_eventstudy']=es
    log(f"{name} event study: "+ " ".join(f"{k}:{v['est']:.2f}({v['se']:.2f})" for k,v in es.items()))

# family-restricted controls (op)
d=panels['op'].copy(); d['family']=d.signalname.map(META['Cat.Economic'])
log(f"families: {d.groupby('signalname')['family'].first().value_counts().to_dict()}")
def stacked_family(d, mode):
    rows=[]; treated=set()
    for sig,row in META.iterrows():
        g=int(row['Year'])
        if g>2009: continue
        fam=row['Cat.Economic']
        ct=d[(d.Year>g+5)]
        ct=ct[ct.family!=fam] if mode=='other' else ct[ct.family==fam]
        tr=d[d.signalname==sig]
        if ct.signalname.nunique()==0: continue
        sub=pd.concat([tr.assign(treat=1),ct.assign(treat=0)])
        sub=sub[(sub.year>=g-5)&(sub.year<=g+5)].copy()
        sub['post']=(sub.year>g).astype(float); sub['stack']=sig
        rows.append(sub); treated.add(sig)
    S=pd.concat(rows,ignore_index=True)
    S['tp']=S.treat*S.post; S['inper']=(S.period=='in').astype(float)
    S['sp']=S['stack'].astype(str)+":"+S.signalname; S['sm']=S['stack'].astype(str)+":"+S.month
    r=fe_reg(S,'ret',['tp','inper'],['sp','sm'])
    info={'treated_pred':len(treated),'n_stack_obs':len(S)}
    log(f"stacked family {mode} per-predictor: {info} est={r['tp'][0]:.3f} se={r['tp'][1]:.3f}")
    return r,info
for lab in ['other','same']:
    r,info=stacked_family(d,lab)
    R['op'][f'stacked_pub_{lab}_family']={**info,'est':r['tp'][0],'se':r['tp'][1],'t':r['tp'][2]}

# ---------- variants & checks (op) ----------
d=panels['op']
# monthFE first 3y post pub: drop months >3y after pub year
dm=d[(d.date<='2016-12-31')&(d.year<=d.Year+3)].copy()
rm=fe_reg(dm,'ret',['pre','ps','pub'],['signalname','month']); dd=diff_est(rm,'pub','ps')
R['op']['monthFE_first3y']={'est':dd[0],'se':dd[1],'t':dd[2]}; log(f"monthFE first3y pub-ps {dd[0]:.3f} se {dd[1]:.3f}")
# drop pub year / count as published (monthFE)
for lab,ddf in [('drop_pubyear',d[(d.date<='2016-12-31')&(d.year!=d.Year)]),
                ('pubyear_as_pub',None)]:
    if ddf is None:
        ddf=d[d.date<='2016-12-31'].copy()
        ddf['ps']=np.where((ddf.year>ddf.SampleEndYear)&(ddf.year<ddf.Year),1.,0.)
        ddf['pub']=np.where(ddf.year>=ddf.Year,1.,0.)
    rm=fe_reg(ddf,'ret',['pre','ps','pub'],['signalname','month']); x=diff_est(rm,'pub','ps')
    R['op'][f'monthFE_{lab}']={'est':x[0],'se':x[1]}; log(f"monthFE {lab} {x[0]:.3f} se {x[1]:.3f}")
# clear only
clear=pred.loc[pred['Predictability in OP']=='1_clear','Acronym']
dc=d[d.signalname.isin(clear)]
r=fe_reg(dc,'ret',['pre','ps','pub'],['signalname']); R['op']['clear165']=show("clear165 main",r)
# pre-sample post-1963 subset: 52 predictors pre months nearly all >=1963
pre=d[d.period=='pre']
share=pre.groupby('signalname').apply(lambda g:(g.year>=1963).mean(),include_groups=False)
for thr in [0.9,0.95,1.0]:
    sel=share[share>=thr].index; log(f"pre>=1963 share>={thr}: {len(sel)} pred")
sel=share[share>=0.9].index
r=fe_reg(d[d.signalname.isin(sel)],'ret',['pre','ps','pub'],['signalname'])
R['op']['pre1963_subset']={'n_pred':int(len(sel)),**show("pre1963 subset",r,keys=('pre',))}
# raw event path fig1: years since sample end, predictor-equal bin means
d['rel_end']=d.year-d.SampleEndYear
fig1=d.groupby(['rel_end','signalname'])['ret'].mean().groupby('rel_end').agg(['mean','count'])
fig1.to_csv(os.path.join(RES,'fig1_event_sample_end.csv'))
log("fig1 bins -10..20:\n"+fig1.loc[-10:20].round(3).to_string())
for lab,mask in [('last10y_in',(d.rel_end>=-9)&(d.rel_end<=0)),('first2y_after',(d.rel_end>=1)&(d.rel_end<=2)),
                 ('last_sample_year',d.rel_end==0),('first_year_after',d.rel_end==1)]:
    sub=d[mask]; pe=sub.groupby('signalname')['ret'].mean().mean()
    R['op'][lab]={'pred_equal':float(pe),'pooled':float(sub.ret.mean()),'n_pred':int(sub.signalname.nunique())}
    log(f"{lab}: pred-equal {pe:.3f} pooled {sub.ret.mean():.3f} n={sub.signalname.nunique()}")
# interactions: extra fall heterogeneity. Spec: predFE + period dummies + ps*x + pub*x (x std), diff = pub_x-ps_x
meta=pred.copy()
meta['cites_per_year']=meta['GScholarCites202509']/(2025-meta['Year']+1)
meta['sample_len']=meta.SampleEndYear-meta.SampleStartYear+1
checks={'tstat':meta.set_index('Acronym')['T-Stat'],'cites_py':meta.set_index('Acronym')['cites_per_year'],
        'sample_len':meta.set_index('Acronym')['sample_len'],
        'top3':meta.set_index('Acronym')['Journal'].isin(['JF','JFE','RFS']).astype(float),
        'pub2000':(meta.set_index('Acronym')['Year']>=2000).astype(float),
        'gap':(meta.set_index('Acronym')['Year']-meta.set_index('Acronym')['SampleEndYear']).astype(float)}
inmean=d[d.period=='in'].groupby('signalname')['ret'].mean()
for lab,xs in checks.items():
    for scaled in [False,True]:
        dd=d.copy()
        x=xs.reindex(dd.signalname).values.astype(float)
        if lab not in ('top3','pub2000'): x=(x-np.nanmean(xs.values))/np.nanstd(xs.values)
        dd['x']=x; dd['ps_x']=dd.ps*x; dd['pub_x']=dd.pub*x; dd['pre_x']=dd.pre*x
        y='ret'
        if scaled:
            keep=inmean[inmean>=0.1].index; dd=dd[dd.signalname.isin(keep)].copy()
            dd['rets']=dd.ret/dd.signalname.map(inmean); y='rets'
        r=fe_reg(dd,y,['pre','ps','pub','pre_x','ps_x','pub_x'],['signalname'])
        xdiff=diff_est(r,'pub_x','ps_x')
        R['op'][f'check_{lab}_{"scaled" if scaled else "points"}']={'extra_fall_per_unit':xdiff[0],'se':xdiff[1],'t':xdiff[2],
            'ps_x':r['ps_x'][0],'pub_x':r['pub_x'][0]}
        log(f"check {lab} {'scaled' if scaled else 'points'}: extra(pub_x-ps_x)={xdiff[0]:.3f} se={xdiff[1]:.3f} t={xdiff[2]:.2f} ps_x={r['ps_x'][0]:.3f} pub_x={r['pub_x'][0]:.3f}")
# liq screen scaled vs op scaled extra fall (paper: diff 0.6% t=0.1) - report both
# era: post-sample drop for pub>=2000 (ps_x above, pub2000 points)

json.dump(R,open(os.path.join(RES,'phase1_results.json'),'w'),indent=1,default=str)
log("results json written")

# ---------- figures ----------
plt.rcParams.update({'font.size':13,'axes.titlesize':15,'axes.labelsize':13})
# Fig1
f=fig1.loc[-15:20]
fig,ax=plt.subplots(figsize=(10,5.2))
ax.plot(f.index,f['mean'],'o-',lw=2,ms=5)
ax.axvline(0.5,color='crimson',ls='--',label='sample ends')
ax.axhline(0,color='k',lw=.8); ax.set_xlabel('Years since last year of original sample')
ax.set_ylabel('Mean LS return (%/month)'); ax.set_title('Figure 1 replication: returns around sample end (predictor-equal bins)')
for x in [-9,0,1,2,5,10,18]:
    if x in f.index: ax.annotate(f"{f.loc[x,'mean']:.2f}\n(n={int(f.loc[x,'count'])})",(x,f.loc[x,'mean']),textcoords='offset points',xytext=(0,8),ha='center',fontsize=10)
ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(os.path.join(FIG,'fig1_event_sample_end.png'),dpi=200); plt.close(fig)
# Fig2 event study
es={int(k):v for k,v in R['op']['stacked_pub_eventstudy'].items()}; ks=sorted(es)
fig,ax=plt.subplots(figsize=(10,5.2))
ax.errorbar(ks,[es[k]['est'] for k in ks],yerr=[1.96*es[k]['se'] for k in ks],fmt='o-',capsize=4,lw=2)
ax.axhline(0,color='k',lw=.8); ax.axvline(0.5,color='crimson',ls='--',label='after publication year')
ax.set_xlabel('Years relative to publication year'); ax.set_ylabel('Stacked coefficient (points/month)')
ax.set_title('Figure 2 replication: stacked event study at publication (no sample allowance)')
ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(os.path.join(FIG,'fig2_stacked_event.png'),dpi=200); plt.close(fig)
# Forest: publication effect estimates vs MP
labels=['No calendar control\n(pub − post-sample)','Month FE\n(≤2016)','Stacked at publication','Stacked, other-family\ncontrols','McLean–Pontiff\n(32% of 0.67)']
ests=[R['op']['pub_minus_ps']['est'],R['op']['monthFE_pub_minus_ps']['est'],R['op']['stacked_pub_allowTrue']['est'],
      R['op']['stacked_pub_other_family']['est'],-0.32*0.67]
ses=[R['op']['pub_minus_ps']['se'],R['op']['monthFE_pub_minus_ps']['se'],R['op']['stacked_pub_allowTrue']['se_month'],
     R['op']['stacked_pub_other_family']['se'],0]
fig,ax=plt.subplots(figsize=(10,5.4))
ypos=np.arange(len(labels))[::-1]
ax.errorbar(ests,ypos,xerr=[1.96*s for s in ses],fmt='o',capsize=5,ms=8,lw=2)
for e,y in zip(ests,ypos): ax.annotate(f"{e:.2f}",(e,y),textcoords='offset points',xytext=(0,10),ha='center',fontsize=12)
ax.axvline(0,color='k',lw=.9); ax.set_yticks(ypos,labels)
ax.set_xlabel('Extra fall after publication (points/month, 95% CI)')
ax.set_title('Publication effect by design — Tan replication vs McLean–Pontiff')
ax.grid(axis='x',alpha=.3); fig.tight_layout(); fig.savefig(os.path.join(FIG,'forest_publication_effect.png'),dpi=200); plt.close(fig)
log("figures done")
print(json.dumps({k:R['op'][k] for k in ['main','scaled','monthFE_pub_minus_ps','stacked_pub_allowTrue','stacked_sample']},indent=1,default=str))
