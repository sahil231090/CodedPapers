import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from models import *
from build_rows import sessions

rows = pd.read_parquet(WORK / "rows.parquet")
sess = sessions(pd.read_parquet(WORK / "panel_all.parquet"))
names = sys.argv[1:] or ["KM", "AGE", "DIST", "M", "M_flex", "DIST_s", "M_s",
                         "A", "ABx", "ACx", "ABC", "ABCx", "MBCx"]
preds, G_by_year, test_idx = run_models_fixed(rows, sess, names)
np.save(WORK / "test_idx.npy", test_idx)
json.dump({str(k): v.tolist() for k, v in G_by_year.items()},
          open(WORK / "G_by_year.json", "w"))
scores, per_year = score(rows, preds, G_by_year, test_idx)
print(scores.to_string())
scores.to_csv(OUT / "scores_partial.csv", index=False)
json.dump(per_year, open(WORK / "per_year_partial.json", "w"), indent=1)
