"""Scaled CNN: train 2016-19 sample, val 2020, score 2025 (px>=5 universe)."""
import os, time, gc, pickle
import numpy as np, pandas as pd
from features import add_features, universe
from cnn import make_images, SmallCNN, auc_score

CACHE = os.environ.get("CTC_CACHE", "./cache")
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

def windows_for_year(y, sample_n=None, px_min=1.0, seed=0):
    p = pd.read_parquet(f"{CACHE}/panel_{y}.parquet")
    u = universe(add_features(p)); del p; gc.collect()
    if px_min > 1:
        u = u[u.close >= px_min]
    med = u.groupby("date").r_trd.transform("median")
    u["label"] = (u.r_trd > med).astype(float)
    # full OHLC history per ticker from panel (for windows)
    p = pd.read_parquet(f"{CACHE}/panel_{y}.parquet",
                        columns=["date", "ticker", "open", "high", "low", "close"])
    p = p.sort_values(["ticker", "date"])
    hist = {t: (g.date.values, g[["open", "high", "low", "close"]].values.astype(np.float64))
            for t, g in p.groupby("ticker", sort=False)}
    del p; gc.collect()
    rng = np.random.default_rng(seed)
    idx = np.arange(len(u))
    if sample_n and len(u) > sample_n:
        idx = np.sort(rng.choice(idx, sample_n, replace=False))
    sel = u.iloc[idx]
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
    X = make_images(np.array(W))
    log(y, "windows", len(X), "of", len(idx))
    return X, sel.label.values, sel[["date", "ticker", "r_trd"]].reset_index(drop=True)

Xs, ys = [], []
for y in range(2016, 2020):
    X, lab, _ = windows_for_year(y, sample_n=40_000, seed=y)
    Xs.append(X); ys.append(lab)
Xtr, ytr = np.vstack(Xs), np.concatenate(ys); del Xs, ys; gc.collect()
Xv, yv, _ = windows_for_year(2020, sample_n=30_000, seed=2020)
log("train", Xtr.shape, "val", Xv.shape)
model = SmallCNN(filters=(8, 16, 32), seed=0)
log("params", model.count_parameters())
model.fit(Xtr, ytr, Xv, yv, epochs=3, batch=512, lr=3e-4, patience=2)
log("val AUC", auc_score(yv, model.predict_logit(Xv)))
with open(f"{CACHE}/cnn_model.pkl", "wb") as f:
    pickle.dump(model, f)
del Xtr, Xv; gc.collect()
# score 2025, px>=5 universe, in date chunks via full-year windows
X, lab, meta = windows_for_year(2025, sample_n=None, px_min=5.0, seed=1)
log("score 2025", X.shape)
meta["score_cnn"] = model.predict_logit(X)
meta["label"] = lab
meta.to_parquet(f"{CACHE}/scores_cnn_2025.parquet", index=False)
log("2025 AUC", auc_score(lab, meta.score_cnn.values), "done")
