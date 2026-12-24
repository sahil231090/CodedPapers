"""Paired moving-block bootstrap (20-session date blocks, 1000 resamples)
for Phase-2 comparisons. C via 500-bin risk approximation within year;
IBS exact weighted. Same design as Phase-1 bootstrap.py."""
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from models import WORK, OUT, ibs_contrib, uno_c

NAMES=["KM","RW","M","M_flex","ABC","ABCD","ABCx","ABCDx","MBCx","MBCDx",
       "ABCDx_bank","cox_ABCx","cox_ABCDx","gbm_ABC","gbm_ABCD","rsf_ABC",
       "rsf_ABCD","nn_static_ABCD","nn_seq_ABC","nn_seq_ABCD"]
PAIRS=[("ABCDx","KM"),("ABCDx","ABCx"),("ABCD","ABC"),("MBCDx","MBCx"),
       ("cox_ABCDx","cox_ABCx"),("gbm_ABCD","gbm_ABC"),("rsf_ABCD","rsf_ABC"),
       ("nn_seq_ABCD","nn_seq_ABC"),("ABCDx_bank","ABCDx"),
       ("gbm_ABC","M_flex"),("rsf_ABC","M_flex"),("nn_static_ABCD","M_flex"),
       ("nn_seq_ABC","M_flex"),("nn_seq_ABCD","M_flex"),("gbm_ABCD","M_flex"),
       ("rsf_ABCD","M_flex"),("ABCDx","M"),("ABCDx","M_flex"),("ABCDx","RW")]
def main(nboot=1000):
    rows=pd.read_parquet(WORK/"rows.parquet")
    test_idx=np.load(WORK/"test_idx.npy")
    te=rows.iloc[test_idx].reset_index(drop=True)
    G={int(k):np.array(v) for k,v in json.load(open(WORK/"G_by_year.json")).items()}
    names=[n for n in NAMES if (WORK/f"pred_{n}.npy").exists()]
    print("models",names,flush=True)
    preds={n:np.load(WORK/f"pred_{n}.npy") for n in names}
    scores=[]; per_year={}
    for n in names:
        c,per=uno_c(te,1-preds[n][:,19],G)
        ibs=np.average([ibs_contrib(te[te.year==y],preds[n][te.year.values==y],G[y]).mean()
                        for y in range(2017,2027)],
                       weights=[(te.year==y).sum() for y in range(2017,2027)])
        scores.append(dict(model=n,C=c,IBS=ibs)); per_year[n]=per
        print(n,round(c,4),round(ibs,4),flush=True)
    pd.DataFrame(scores).to_csv(OUT/"scores_phase2.csv",index=False)
    pd.DataFrame(per_year).to_csv(OUT/"per_year_C_phase2.csv")
    contrib={}
    for n in names:
        cvec=np.zeros(len(te))
        for y in range(2017,2027):
            m=te.year.values==y
            cvec[m]=ibs_contrib(te[m],preds[n][m],G[y])
        contrib[n]=cvec
    T=te["T"].values.astype(float); ev=te.event.values; yr=te.year.values
    dates=np.sort(te.date.unique()); date_pos={d:i for i,d in enumerate(dates)}
    row_date=te.date.map(date_pos).values
    rng=np.random.default_rng(20261224)
    bins={}
    for n in names:
        risk=1-preds[n][:,19]; b=np.zeros(len(te),int)
        for y in range(2017,2027):
            m=yr==y; qs=np.quantile(risk[m],np.linspace(0,1,501))
            b[m]=np.clip(np.searchsorted(qs,risk[m])-1,0,499)
        bins[n]=b
    year_idx={y:np.where(yr==y)[0] for y in range(2017,2027)}
    boot={n:[] for n in names}; boot_ibs={n:[] for n in names}
    ndates=len(dates)
    for it in range(nboot):
        starts=rng.integers(0,ndates-19,size=int(np.ceil(ndates/20)))
        sampled=np.concatenate([np.arange(s,s+20) for s in starts])[:ndates]
        w=np.bincount(sampled,minlength=ndates).astype(float)[row_date]
        for n in names:
            boot_ibs[n].append(float((w*contrib[n]).sum()/w.sum()))
            num=den=0.0; b=bins[n]
            for y in range(2017,2027):
                idx=year_idx[y]; Ty,ey,wy,by=T[idx],ev[idx],w[idx],b[idx]
                tc=np.clip(Ty,0,21).astype(int)
                mat=np.zeros((22,500)); np.add.at(mat,(tc,by),wy)
                comp=np.cumsum(mat[::-1],axis=0)[::-1]
                comp_gt=np.vstack([comp[1:],np.zeros((1,500))])
                cdf=np.cumsum(comp_gt,axis=1); total=comp_gt.sum(axis=1)
                for t in range(20):
                    em=(ey==1)&(Ty==t)
                    if not em.any(): continue
                    be=by[em]; we=wy[em]/(G[y][t]**2)
                    conc=cdf[t][be]-0.5*comp_gt[t][be]
                    num+=float((we*conc).sum()); den+=float((we*total[t]).sum())
            boot[n].append(num/den)
        if it%100==0: print("boot",it,flush=True)
    np.savez(WORK/"boot_arrays_phase2.npz",
             **{f"C_{n}":np.array(boot[n]) for n in names},
             **{f"IBS_{n}":np.array(boot_ibs[n]) for n in names})
    res={}
    for a,bb in PAIRS:
        if a not in names or bb not in names: continue
        dc=np.array(boot[a])-np.array(boot[bb])
        di=np.array(boot_ibs[a])-np.array(boot_ibs[bb])
        p=max(float((dc<=0).mean()),float((di>=0).mean()))
        res[f"{a}-{bb}"]=dict(dC=float(np.mean(dc)),
            dC_ci=[float(np.quantile(dc,.025)),float(np.quantile(dc,.975))],
            dIBS=float(np.mean(di)),
            dIBS_ci=[float(np.quantile(di,.025)),float(np.quantile(di,.975))],p=p)
        print(a,"-",bb,res[f"{a}-{bb}"],flush=True)
    # Holm across 7 nonlinear vs M_flex
    seven=[k for k in res if k.endswith("-M_flex") and not k.startswith("ABCDx")]
    ps=sorted(seven,key=lambda k:res[k]["p"]); run=0
    for i,k in enumerate(ps):
        run=max(run,(len(ps)-i)*res[k]["p"]); res[k]["holm_p"]=min(run,1.0)
    json.dump(res,open(OUT/"bootstrap_phase2.json","w"),indent=1)
if __name__=="__main__":
    main(int(sys.argv[1]) if len(sys.argv)>1 else 1000)
