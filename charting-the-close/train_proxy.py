import os, time, gc
import numpy as np, pandas as pd
from features import add_features, universe, Logistic, FEATS

CACHE = os.environ.get("CTC_CACHE", "./cache")
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

def load(y):
    p = pd.read_parquet(f"{CACHE}/panel_{y}.parquet")
    return universe(add_features(p))

def label(u):
    med = u.groupby("date").r_trd.transform("median")
    return (u.r_trd > med).astype(float).values

Xs, ys = [], []
for y in range(2016, 2020):
    u = load(y)
    Xs.append(u[FEATS].values.astype(np.float64)); ys.append(label(u))
    log("train", y, len(u)); del u; gc.collect()
X, yv_ = np.vstack(Xs), np.concatenate(ys); del Xs, ys
uv = load(2020); Xv, yval = uv[FEATS].values.astype(np.float64), label(uv)
log("val", len(uv)); del uv; gc.collect()
# subsample train to 2.5M for speed
rng = np.random.default_rng(0)
if len(X) > 2_500_000:
    idx = rng.choice(len(X), 2_500_000, replace=False)
    X, yv_ = X[idx], yv_[idx]
m = Logistic().fit(X, yv_, Xv, yval, epochs=25)
log("weights", dict(zip(FEATS, np.round(m.w, 3))))
np.savez(f"{CACHE}/proxy_model.npz", w=m.w, b=m.b, mu=m.mu, sd=m.sd, feats=FEATS)
for yr in range(2020, 2026):
    u = load(yr)
    out = u[["date", "ticker"]].copy()
    out["score_proxy"] = m.score(u[FEATS].values.astype(np.float64))
    out["score_closeloc"] = -u.close_loc.values
    out.to_parquet(f"{CACHE}/scores_proxy_{yr}.parquet", index=False)
    log("scored", yr, len(out)); del u, out; gc.collect()
log("done")
