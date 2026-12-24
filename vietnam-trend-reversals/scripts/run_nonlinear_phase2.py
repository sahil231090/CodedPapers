import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from models import WORK
from nonlinear import run_fold, load_sessions, load_or_build_sequences
name=sys.argv[1]
rows=pd.read_parquet(WORK/"rows_global.parquet")
orig=pd.read_parquet(WORK/"rows.parquet")
assert (rows.ticker.values==orig.ticker.values).all() and (rows.date.values==orig.date.values).all()
glob=pd.read_parquet(WORK/"global_block.parquet"); D=[c for c in glob.columns if c!="date"]
sess=load_sessions()
sess=pd.Series(sorted(set(sess)|set(rows.date.unique())))
seq=load_or_build_sequences(orig) if name.startswith("nn_seq") else None
test_idx=np.where(rows.year.values>=2017)[0]
partial=WORK/f"pred_{name}_partial.npy"; donef=WORK/f"pred_{name}_done.json"
S_all=np.load(partial) if partial.exists() else np.zeros((len(test_idx),20))
done=json.load(open(donef)) if donef.exists() else []
for y in range(2017,2027):
    if y in done: print("skip",name,y,flush=True); continue
    S,info=run_fold(name,rows,sess,y,seq=seq,D=D)
    pos=np.where(rows.year.values[test_idx]==y)[0]; S_all[pos]=S
    done.append(y); np.save(partial,S_all); json.dump(done,open(donef,"w"))
    print(json.dumps(info),flush=True)
np.save(WORK/f"pred_{name}.npy",S_all)
print("QUEUE_DONE",name,flush=True)
