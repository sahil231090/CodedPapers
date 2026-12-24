"""In-sample global-signs + market-upgrade tests (paper S4.9, Tables 9-10).
Landmark logit, light ridge (inverse penalty 100), clustered SEs
(date; two-way date+stock, larger p decides). Independent implementation."""
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from scipy import stats
from models import A,B,C,MECH,WORK,design,_fit_hazard_exact

def load():
    rows=pd.read_parquet(WORK/"rows_global.parquet")
    glob=pd.read_parquet(WORK/"global_block.parquet")
    D=[c for c in glob.columns if c!="date"]
    rows["bank_ind"]=rows.is_bank.astype(float)
    bank=["bank_ind"]
    for f in ["ust10_chg","dxy_ret","usdvnd_ret"]:
        rows[f+"_bank"]=rows[f]*rows.bank_ind
        rows[f+"_bank_xdir"]=rows[f]*rows.bank_ind*rows.swing_dir
        bank+=[f+"_bank",f+"_bank_xdir"]
    return rows,D,bank

def fit(rows,feats,interact,extra=None):
    """extra: (n,k) raw extra cols appended after standardised design.
    Returns dict with coef vector [20 step, feats..., extra...], intercept,
    design matrix X (standardised feats+interactions+extra), col names."""
    X,med,mu,sd=design(rows,feats,interact)
    names=list(feats)+[f+"_xdir" for f in interact]
    if extra is not None:
        X=np.hstack([X,extra[0]]); names+=extra[1]
    w,b0=_fit_hazard_exact(X,rows["T"].values.astype(float),
                           rows.event.values.astype(int),alpha=0.01,l1_ratio=0.0)
    return dict(w=w,b0=b0,X=X,names=names,med=med,mu=mu,sd=sd,feats=feats,interact=interact)

def cluster_vcov(rows,fitres):
    X=fitres["X"]; w=fitres["w"]; n,p=X.shape
    T=rows["T"].values.astype(float); ev=rows.event.values.astype(int)
    steps=np.minimum(T,20).astype(int)
    mask=np.arange(1,21)[None,:]<=steps[:,None]
    Y=np.zeros((n,20)); idx=np.where((ev==1)&(T<=20)&(T>=1))[0]
    Y[idx,T[idx].astype(int)-1]=1.0
    eta=fitres["b0"]+w[:20][None,:]+(X@w[20:])[:,None]
    pr=1/(1+np.exp(-eta)); r=(pr-Y)*mask; q=pr*(1-pr)*mask
    # per-row scores for [step dummies, X cols, intercept]
    S=np.hstack([r, X*r.sum(1,keepdims=True), r.sum(1,keepdims=True)])
    # Hessian blocks
    H=np.zeros((21+p,21+p))
    H[:20,:20]=np.diag(q.sum(0))
    H[:20,20:20+p]=q.T@X; H[20:20+p,:20]=(q.T@X).T
    H[20:20+p,20:20+p]=(X*q.sum(1,keepdims=True)).T@X
    H[:20,20+p]=q.sum(0); H[20+p,:20]=q.sum(0)
    H[20:20+p,20+p]=X.T@q.sum(1); H[20+p,20:20+p]=X.T@q.sum(1)
    H[20+p,20+p]=q.sum()
    Hinv=np.linalg.pinv(H)
    def meat(groups):
        df=pd.DataFrame(S); df["g"]=groups
        G=df.groupby("g").sum().values
        return G.T@G
    Md=meat(rows.date.values); Ms=meat(rows.ticker.values)
    # two-way: date + stock - date&stock intersection
    Mint=meat((rows.ticker.astype(str)+rows.date.astype(str)).values)
    Vd=Hinv@Md@Hinv; V2=Hinv@(Md+Ms-Mint)@Hinv
    return Vd,V2

def coef_test(fitres,Vd,V2,name):
    j=20+fitres["names"].index(name)
    est=fitres["w"][j]
    se_d=np.sqrt(max(Vd[j,j],0)); se_2=np.sqrt(max(V2[j,j],0))
    return est,se_d,se_2

def main():
    rows,D,bank=load()
    out={}
    # --- signs: full-sample ABCDx_bank
    f=fit(rows,A+B+C+D+bank,B+C+D)
    Vd,V2=cluster_vcov(rows,f)
    signs={}
    for name,pred in [("spx_ret_xdir",-1),("nasdaq_ret_xdir",-1),("vix_chg_xdir",1)]:
        est,se_d,se_2=coef_test(f,Vd,V2,name)
        z_d=pred*est/se_d; z_2=pred*est/se_2
        p=max(stats.norm.sf(z_d),stats.norm.sf(z_2))
        signs[name]=dict(coef=float(est),se_date=float(se_d),se_twoway=float(se_2),
                         z_conservative=float(min(z_d,z_2)),p_one_sided=float(p))
        print(name,signs[name],flush=True)
    # Holm across 3
    ps=sorted(signs.items(),key=lambda kv:kv[1]["p_one_sided"])
    holm={}; run=0
    for i,(k,v) in enumerate(ps):
        run=max(run,(3-i)*v["p_one_sided"]); holm[k]=min(run,1.0)
    for k in signs: signs[k]["holm_p"]=holm[k]
    # bank joint Wald (6 interaction terms, date-clustered)
    names6=[n for n in f["names"] if n.endswith("_bank") or n.endswith("_bank_xdir")]
    idx=[20+f["names"].index(n) for n in names6]
    for label,V in [("date",Vd),("twoway",V2)]:
        b=f["w"][idx]; Vv=V[np.ix_(idx,idx)]
        stat=float(b@np.linalg.pinv(Vv)@b)
        out[f"bank_wald_{label}"]=dict(stat=stat,df=len(idx),p=float(stats.chi2.sf(stat,len(idx))))
    print("bank wald",out,flush=True)
    out["signs"]=signs
    # --- upgrade test
    def eta_D(pre_mask,allrows):
        fp=fit(allrows[pre_mask],A+B+C+D,B+C+D)
        Xall,*_=design(allrows,A+B+C+D,B+C+D,fp["med"],fp["mu"],fp["sd"])
        names=fp["names"]; eta=np.zeros(len(allrows))
        for j,nm in enumerate(names):
            base=nm[:-5] if nm.endswith("_xdir") else nm
            if base in D: eta+=fp["w"][20+j]*Xall[:,j]
        return eta
    def upgrade(ann_date,post_end=None):
        ann=pd.Timestamp(ann_date)
        pre=rows.date<ann
        eta=eta_D(pre.values,rows)
        lo=ann-pd.DateOffset(years=4)
        m=(rows.date>=lo)&(rows.date<ann)
        if post_end is None: m=m|(rows.date>=ann)
        else: m=m|((rows.date>=ann)&(rows.date<=pd.Timestamp(post_end)))
        sub=rows[m].reset_index(drop=True); post=(sub.date>=ann).astype(float).values
        extra=(np.column_stack([post,post*eta[m.values]]),["post","post_etaD"])
        fu=fit(sub,A+B+C+D,B+C+D,extra=extra)
        Vd_u,V2_u=cluster_vcov(sub,fu)
        est,se_d,se_2=coef_test(fu,Vd_u,V2_u,"post_etaD")
        z_d=est/se_d; z_2=est/se_2
        return dict(ann=str(ann.date()),n=int(len(sub)),n_post=int(post.sum()),
                    lam=float(est),se_date=float(se_d),se_twoway=float(se_2),
                    z_date=float(z_d),p_one_sided=float(max(stats.norm.sf(z_d),stats.norm.sf(z_2))))
    real=upgrade("2025-10-07"); print("real",real,flush=True)
    placebos=[]
    for y in range(2016,2024):
        ann=pd.Timestamp(y,10,7)
        end=min(ann+pd.DateOffset(months=13),pd.Timestamp("2025-10-06"))
        pl=upgrade(ann,end); placebos.append(pl); print("placebo",pl,flush=True)
    out["upgrade_real"]=real; out["upgrade_placebos"]=placebos
    zs=[real["z_date"]]+[p["z_date"] for p in placebos]
    out["upgrade_rank_by_z"]=int(1+sum(z>real["z_date"] for z in zs[1:]))
    # joint Wald: post x 10 global return/change features (excl levels+FX)
    ten=["spx_ret","nasdaq_ret","vix_chg","ust10_chg","dxy_ret","gold_ret",
         "brent_ret","hsi_ret","sse_ret","gpr_chg"]
    ann=pd.Timestamp("2025-10-07"); lo=ann-pd.DateOffset(years=4)
    m=(rows.date>=lo); sub=rows[m].reset_index(drop=True)
    post=(sub.date>=ann).astype(float).values
    # standardise ten using pre-period moments via design on sub with med/mu/sd from pre
    _,med,mu,sd=design(rows[(rows.date>=lo)&(rows.date<ann)],ten,[])
    Xt=(sub[ten].fillna(med)-mu)/sd
    extra=(np.column_stack([post]+[post*Xt[t].values for t in ten]),
           ["post"]+[f"post_{t}" for t in ten])
    fj=fit(sub,A+B+C+D,B+C+D,extra=extra)
    Vd_j,V2_j=cluster_vcov(sub,fj)
    idx=[20+fj["names"].index(f"post_{t}") for t in ten]
    for label,V in [("date",Vd_j),("twoway",V2_j)]:
        b=fj["w"][idx]; Vv=V[np.ix_(idx,idx)]
        stat=float(b@np.linalg.pinv(Vv)@b)
        out[f"joint10_wald_{label}"]=dict(stat=stat,df=10,p=float(stats.chi2.sf(stat,10)))
    print("joint10",out["joint10_wald_date"],out["joint10_wald_twoway"],flush=True)
    json.dump(out,open(Path(__file__).resolve().parent.parent / "results" / "upgrade.json","w"),indent=1)
    print("DONE")
if __name__=="__main__": main()
