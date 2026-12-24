import sys
import json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from models import *
rows=pd.read_parquet(WORK/"rows.parquet")
glob=pd.read_parquet(WORK/"global_block.parquet")
D=[c for c in glob.columns if c!="date"]
rows=rows.merge(glob,on="date",how="left")
assert rows[D].notna().all().all() or rows.gold_ret.isna().mean()<0.05
print("D",D,"gold nan",rows.gold_ret.isna().mean(),flush=True)
rows["bank_ind"]=rows.is_bank.astype(float)
bank_feats=["bank_ind"]
for f in ["ust10_chg","dxy_ret","usdvnd_ret"]:
    rows[f+"_bank"]=rows[f]*rows.bank_ind
    rows[f+"_bank_xdir"]=rows[f]*rows.bank_ind*rows.swing_dir
    bank_feats+=[f+"_bank",f+"_bank_xdir"]
LOGISTIC_MODELS.update({
 "ABCD":(A+B+C+D,[]),
 "ABCDx":(A+B+C+D,B+C+D),
 "MBCDx":(MECH+B+C+D,B+C+D),
 "ABCDx_bank":(A+B+C+D+bank_feats,B+C+D),
})
FIXED_HP.update({k:(0.01,0.5) for k in ["ABCD","ABCDx","MBCDx","ABCDx_bank"]})
sess=pd.read_parquet(WORK/"local_block.parquet").date.sort_values().reset_index(drop=True)
# union calendar like global
sess=pd.Series(sorted(set(sess)|set(rows.date.unique())))
preds,G,test_idx=run_models_fixed(rows,sess,["ABCD","ABCDx","MBCDx","ABCDx_bank"])
np.save(WORK/"test_idx.npy",test_idx)
# inner-year predictions for trading tau: ABCDx and M, years 2016..2025
masks=fold_masks(rows,sess)
for name,hp in [("ABCDx",(0.01,0.5)),("M",(1.0,0.0))]:
    feats,inter=LOGISTIC_MODELS[name]
    out=np.full((len(rows),20),np.nan)
    for y in range(2017,2027):
        itr=rows[masks[y]["inner_train"]]; iva_mask=masks[y]["inner_valid"]
        m=fit_logistic_exact(itr,feats,inter,hp[0],hp[1])
        out[iva_mask]=surv_logistic_exact(m,rows[iva_mask],feats,inter)
        print("inner",name,y-1,iva_mask.sum(),flush=True)
    np.save(WORK/f"inner_pred_{name}.npy",out)
rows.to_parquet(WORK/"rows_global.parquet")
print("DONE")
