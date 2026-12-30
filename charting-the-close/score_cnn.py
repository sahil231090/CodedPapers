import os, time, gc, pickle
import numpy as np, pandas as pd
from features import add_features, universe
from cnn import make_images, auc_score

CACHE = os.environ.get("CTC_CACHE", "./cache")
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

with open(f"{CACHE}/cnn_model.pkl", "rb") as f:
    model = pickle.load(f)
p = pd.read_parquet(f"{CACHE}/panel_2025.parquet")
u = universe(add_features(p)); del p; gc.collect()
u = u[u.close >= 5].copy()
med = u.groupby("date").r_trd.transform("median")
u["label"] = (u.r_trd > med).astype(float)
p = pd.read_parquet(f"{CACHE}/panel_2025.parquet",
                    columns=["date", "ticker", "open", "high", "low", "close"])
p = p.sort_values(["ticker", "date"])
hist = {t: (g.date.values, g[["open", "high", "low", "close"]].values.astype(np.float64))
        for t, g in p.groupby("ticker", sort=False)}
del p; gc.collect()
outs = []
for month in range(1, 13):
    sel = u[u.date.dt.month == month]
    W, keep = [], []
    for i, (t, d) in enumerate(zip(sel.ticker.values, sel.date.values)):
        dates, ohlc = hist[t]
        pos = np.searchsorted(dates, np.datetime64(d))
        if pos < 10 or pos >= len(dates) or dates[pos] != np.datetime64(d):
            continue
        win = ohlc[pos - 10:pos + 1]
        if np.any(win <= 0) or np.any(np.abs(np.diff(np.log(win[:, 3]))) > 0.4):
            continue
        W.append(win); keep.append(i)
    sel = sel.iloc[keep]
    X = make_images(np.array(W)); del W; gc.collect()
    meta = sel[["date", "ticker", "r_trd", "label"]].reset_index(drop=True)
    meta["score_cnn"] = model.predict_logit(X)
    outs.append(meta)
    log("month", month, len(meta), "auc", round(auc_score(meta.label.values,
                                                         meta.score_cnn.values), 4))
    del X, meta; gc.collect()
out = pd.concat(outs, ignore_index=True)
out.to_parquet(f"{CACHE}/scores_cnn_2025.parquet", index=False)
log("done", len(out), "auc", auc_score(out.label.values, out.score_cnn.values))
