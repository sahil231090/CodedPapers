#!/usr/bin/env python3
"""Extension: Tan decay estimator on JKP EW factors (public fetch).
Mapping: JKP factor_details.xlsx (abr_jkp, cite -> pub year, in-sample
period). Primary: 142/153 factors with a citation. See ../DATA.md."""
import io, json, os, urllib.request, zipfile
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
BASE=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def log(*a): print(*a,flush=True)

# --- estimator (same as phase1.py) ---
def demean(df, cols, fe_cols, iters=200, tol=1e-12):
    X=df[cols].values.astype(float).copy()
    codes=[pd.factorize(df[c])[0] for c in fe_cols]
    counts=[np.bincount(c).astype(float) for c in codes]
    for _ in range(iters):
        mx=0.0
        for c,cnt in zip(codes,counts):
            sums=np.zeros((len(cnt),X.shape[1])); np.add.at(sums,c,X)
            means=sums/cnt[:,None]; X-=means[c]; mx=max(mx,np.abs(means).max())
        if mx<tol: break
    return X
def fe_reg(df,ycol,xcols,fe_cols,cluster_cols=('month',)):
    d=df.dropna(subset=[ycol]+xcols).copy()
    Z=demean(d,[ycol]+xcols,list(fe_cols)); y,X=Z[:,0],Z[:,1:]
    XtXi=np.linalg.pinv(X.T@X); beta=XtXi@(X.T@y); resid=y-X@beta
    def meat(codes):
        S=np.zeros((codes.max()+1,X.shape[1])); np.add.at(S,codes,X*resid[:,None]); return S.T@S
    if len(cluster_cols)==1:
        V=XtXi@meat(pd.factorize(d[cluster_cols[0]])[0])@XtXi
    else:
        c1=pd.factorize(d[cluster_cols[0]])[0]; c2=pd.factorize(d[cluster_cols[1]])[0]
        c12=pd.factorize(list(zip(c1,c2)))[0]
        V=XtXi@(meat(c1)+meat(c2)-meat(c12))@XtXi
    se=np.sqrt(np.maximum(np.diag(V),0))
    out={x:(float(beta[i]),float(se[i]),float(beta[i]/se[i])) for i,x in enumerate(xcols)}
    out.update(_n=len(d),_beta=beta,_V=V,_xcols=xcols); return out
def diff(r,a,b):
    i,j=r['_xcols'].index(a),r['_xcols'].index(b)
    e=r['_beta'][i]-r['_beta'][j]; v=r['_V'][i,i]+r['_V'][j,j]-2*r['_V'][i,j]
    return float(e),float(np.sqrt(max(v,0))),float(e/np.sqrt(max(v,1e-18)))
def clean(r,keys=('pre','ps','pub')):
    return {k:{'est':r[k][0],'se':r[k][1],'t':r[k][2]} for k in keys if k in r}

# --- mapping ---
CACHE=os.path.join(BASE,'cache_jkp'); os.makedirs(CACHE,exist_ok=True)
def fetch(url,name):
    p=os.path.join(CACHE,name)
    if not os.path.exists(p):
        log('downloading',url); urllib.request.urlretrieve(url,p)
    return p
fd=pd.read_excel(fetch('https://github.com/bkelly-lab/jkp-data/raw/main/src/jkp/data/resources/factor_details.xlsx','factor_details.xlsx'))
fd=fd.dropna(subset=['abr_jkp']).copy()
fd['Year']=fd['cite'].astype(str).str.extract(r'\((\d{4})\)')[0].astype(float)
p=fd['in-sample period'].astype(str).str.extract(r'(\d{4})\s*-\s*(\d{4})')
fd['SampleStartYear']=p[0].astype(int); fd['SampleEndYear']=p[1].astype(int)
zpath=fetch('https://data.jkpfactors.com/public/%5Busa%5D_%5Ball_factors%5D_%5Bmonthly%5D_%5Bew%5D.zip','jkp_all_factors_ew.zip')
with zipfile.ZipFile(zpath) as z:
    csv=[n for n in z.namelist() if n.endswith('.csv')][0]
    raw=pd.read_csv(io.BytesIO(z.read(csv)))
log('jkp raw',raw.shape,raw.columns.tolist())
raw['date']=pd.to_datetime(raw['date'])
jk=raw.pivot(index='date',columns='name',values='ret').sort_index()
assert set(jk.columns)==set(fd.abr_jkp), (len(jk.columns),len(fd))
matched=fd.dropna(subset=['Year']).copy(); matched['Year']=matched['Year'].astype(int)
unmatched=fd[fd.Year.isna()]
log(f"JKP factors {len(jk.columns)} matched cite {len(matched)} ({len(matched)/len(jk.columns):.1%}) unmatched {unmatched.abr_jkp.tolist()}")
META=matched.set_index('abr_jkp')
audit=fd[['abr_jkp','name_new','cite','Year','SampleStartYear','SampleEndYear','group','direction']].sort_values('abr_jkp')
os.makedirs(os.path.join(BASE,'results'),exist_ok=True)
audit.to_csv(os.path.join(BASE,'results','jkp_mapping_audit.csv'),index=False)

def make_panel(meta, returns):
    d=returns.stack().rename('ret').reset_index()
    d.columns=['date','signalname','ret']; d=d.dropna(subset=['ret'])
    d['ret']=d['ret']*100.0  # decimal -> %/month
    d=d[d.signalname.isin(meta.index)].copy()
    for c in ['Year','SampleStartYear','SampleEndYear']:
        d[c]=d['signalname'].map(meta[c]).astype(int)
    d['year']=d['date'].dt.year
    y,s,e,pub=d.year.values,d.SampleStartYear.values,d.SampleEndYear.values,d.Year.values
    per=np.where(y<s,'pre',np.where(y<=e,'in',np.where(y<=np.maximum(pub,e),'ps','pub')))
    # note: div12m_me pub<sample end: ps empty, pub starts after sample end (max)
    d['period']=per
    for k in ['pre','ps','pub']: d[k]=(per==k).astype(float)
    d['month']=d['date'].dt.to_period('M').astype(str)
    return d

def stacked(d,event='pub',allow=True,event_study=False):
    rows=[]; treated=set(); groups=0
    ev='Year' if event=='pub' else 'SampleEndYear'
    years=[g for g in sorted(d[ev].unique()) if (g<=2009 if event=='pub' else g<=2006)]
    for g in years:
        if event=='pub':
            tr,ct=d[d.Year==g],d[d.Year>g+5]
            if tr.signalname.nunique()==0 or ct.signalname.nunique()==0: continue
            sub=pd.concat([tr.assign(treat=1),ct.assign(treat=0)])
            sub=sub[(sub.year>=g-5)&(sub.year<=g+5)].copy(); sub['post']=(sub.year>g).astype(float)
        else:
            tr=d[d.SampleEndYear==g]; ct=d[(d.SampleEndYear>g+5)&(d.SampleStartYear<=g)]
            if tr.signalname.nunique()==0 or ct.signalname.nunique()==0: continue
            sub=pd.concat([tr.assign(treat=1),ct.assign(treat=0)])
            sub=sub[(sub.year>=g-5)&(sub.year<=g+5)&(sub.year!=g)].copy()
            sub=sub[~sub.period.isin(['pub','pre'])]; sub['post']=(sub.year>g).astype(float)
        sub['stack']=g; sub['rel']=sub.year-g; rows.append(sub)
        treated.update(sub[sub.treat==1].signalname.unique()); groups+=1
    S=pd.concat(rows,ignore_index=True); S['tp']=S.treat*S.post
    S['sp']=S['stack'].astype(str)+":"+S.signalname; S['sm']=S['stack'].astype(str)+":"+S.month
    if event_study:
        for k in range(-5,6):
            if k: S[f'rel{k}']=((S.treat==1)&(S.rel==k)).astype(float)
        x=[f'rel{k}' for k in range(-5,6) if k]
    else:
        x=['tp']
        if allow: S['inper']=(S.period=='in').astype(float); x+=['inper']
    r=fe_reg(S,'ret',x,['sp','sm'])
    return r,{'treated':len(treated),'groups':groups,'n':len(S)}

def analyse(d,label):
    R={'label':label,'n_pred':int(d.signalname.nunique()),'n_obs':len(d),
       'period_obs':d.period.value_counts().to_dict(),
       'period_pooled_mean':d.groupby('period')['ret'].mean().to_dict()}
    ins=d[d.period=='in']; inmean=ins.groupby('signalname')['ret'].mean()
    R['in_mean_pooled']=float(ins.ret.mean()); R['in_mean_pred_equal']=float(inmean.mean())
    R['neg_inmean']=int((inmean<0).sum())
    r=fe_reg(d,'ret',['pre','ps','pub'],['signalname']); R['main']=clean(r)
    dd=diff(r,'pub','ps'); R['pub_minus_ps']={'est':dd[0],'se':dd[1],'t':dd[2]}
    keep=inmean[inmean>=0.1].index
    ds=d[d.signalname.isin(keep)].copy(); ds['rets']=ds.ret/ds.signalname.map(inmean)
    rs=fe_reg(ds,'rets',['pre','ps','pub'],['signalname']); R['scaled']=clean(rs); R['scaled_n']=len(keep)
    dd=diff(rs,'pub','ps'); R['scaled_pub_minus_ps']={'est':dd[0],'se':dd[1],'t':dd[2]}
    dm=d[d.date<='2016-12-31']
    rm=fe_reg(dm,'ret',['pre','ps','pub'],['signalname','month']); R['monthFE']=clean(rm)
    dd=diff(rm,'pub','ps'); R['monthFE_pub_minus_ps']={'est':dd[0],'se':dd[1],'t':dd[2],'ci95':[dd[0]-1.96*dd[1],dd[0]+1.96*dd[1]]}
    for ev,allow,key in [('pub',True,'stacked_pub'),('pub',False,'stacked_pub_noallow'),('sample',False,'stacked_sample')]:
        rr,info=stacked(d,ev,allow); R[key]={**info,'est':rr['tp'][0],'se':rr['tp'][1],'t':rr['tp'][2],
            'ci95':[rr['tp'][0]-1.96*rr['tp'][1],rr['tp'][0]+1.96*rr['tp'][1]]}
    rr,info=stacked(d,'pub',False,event_study=True)
    R['event_study']={str(k):{'est':rr[f'rel{k}'][0],'se':rr[f'rel{k}'][1]} for k in range(-5,6) if k}
    post=d[d.period=='pub'].groupby('signalname')['ret'].mean()
    common=inmean.index.intersection(post.index)
    R['lower_after_pub']={'lower':int((post[common]<inmean[common]).sum()),'of':int(len(common))}
    stats=[]
    for sig,g in d.groupby('signalname'):
        gi,ga=g[g.period=='in'].ret,g[g.period=='pub'].ret
        if len(gi)>11 and len(ga)>11:
            stats.append((gi.std(),ga.std(),gi.mean()/gi.std()*np.sqrt(12),ga.mean()/ga.std()*np.sqrt(12)))
    st=pd.DataFrame(stats,columns=['sd_in','sd_pub','sr_in','sr_pub'])
    R['vol_sharpe']={'n':len(st),'median_vol_ratio':float((st.sd_pub/st.sd_in).median()),
        'median_sr_in':float(st.sr_in.median()),'median_sr_pub':float(st.sr_pub.median())}
    log(label, json.dumps({k:R[k] for k in ['n_pred','in_mean_pooled','main','scaled','monthFE_pub_minus_ps','stacked_pub','stacked_sample','lower_after_pub']},default=str))
    return R

d=make_panel(META,jk)
log('panel',d.shape,d.date.min(),d.date.max(),d.period.value_counts().to_dict())
out={}
out['primary_142']=analyse(d,'primary142')
# sensitivities
out['pub_le_2016']=analyse(d[d.Year<=2016],'pub<=2016')
pos=d.groupby('signalname').apply(lambda g:g[g.period=='in'].ret.mean(),include_groups=False)
out['pos_inmean_only']=analyse(d[d.signalname.isin(pos[pos>0].index)],'pos inmean')
out['from_1963']=analyse(d[d.date>='1963-01-01'],'from1963')
# event path sample end
d['rel_end']=d.year-d.SampleEndYear
fig1=d.groupby(['rel_end','signalname'])['ret'].mean().groupby('rel_end').agg(['mean','count'])
fig1.to_csv(os.path.join(BASE,'results','jkp_fig1_event_sample_end.csv'))
out['fig1']={str(k):{'mean':float(v['mean']),'n':int(v['count'])} for k,v in fig1.loc[-15:20].iterrows()}
json.dump(out,open(os.path.join(BASE,'results','jkp_extension_results.json'),'w'),indent=1,default=str)

plt.rcParams.update({'font.size':13,'axes.titlesize':15,'axes.labelsize':13})
os.makedirs(os.path.join(BASE,'figures'),exist_ok=True)
f=fig1.loc[-15:20]
fig,ax=plt.subplots(figsize=(10,5.2)); ax.plot(f.index,f['mean'],'o-',lw=2,ms=5)
ax.axvline(0.5,color='crimson',ls='--',label='sample ends'); ax.axhline(0,color='k',lw=.8)
ax.set_xlabel('Years since last year of original sample'); ax.set_ylabel('Mean factor return (%/month)')
ax.set_title('JKP factors: returns around original sample end (142 matched)')
for x in [-9,0,1,2,5,10,18]:
    ax.annotate(f"{f.loc[x,'mean']:.2f}\n(n={int(f.loc[x,'count'])})",(x,f.loc[x,'mean']),textcoords='offset points',xytext=(0,8),ha='center',fontsize=10)
ax.legend(); ax.grid(alpha=.3); fig.tight_layout()
fig.savefig(os.path.join(BASE,'figures','jkp_fig1_event_sample_end.png'),dpi=200); plt.close(fig)
# forest JKP vs OSAP
labels=['JKP no calendar\n(pub-post-sample)','JKP month FE','JKP stacked pub','OSAP month FE','OSAP stacked pub']
P=out['primary_142']
ests=[P['pub_minus_ps']['est'],P['monthFE_pub_minus_ps']['est'],P['stacked_pub']['est'],-0.01,-0.05]
ses=[P['pub_minus_ps']['se'],P['monthFE_pub_minus_ps']['se'],P['stacked_pub']['se'],0.062,0.096]
fig,ax=plt.subplots(figsize=(10,5.4)); y=np.arange(len(labels))[::-1]
ax.errorbar(ests,y,xerr=[1.96*s for s in ses],fmt='o',capsize=5,ms=8,lw=2)
for e,yy in zip(ests,y): ax.annotate(f"{e:.2f}",(e,yy),textcoords='offset points',xytext=(0,10),ha='center',fontsize=12)
ax.axvline(0,color='k',lw=.9); ax.set_yticks(y,labels)
ax.set_xlabel('Extra fall after publication (points/month, 95% CI)')
ax.set_title('Publication effect: JKP extension vs OSAP replication')
ax.grid(axis='x',alpha=.3); fig.tight_layout()
fig.savefig(os.path.join(BASE,'figures','jkp_forest_publication_effect.png'),dpi=200); plt.close(fig)
log('done')
