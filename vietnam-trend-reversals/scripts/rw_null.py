"""Random-walk null: 500 paths x 20 sessions per test row, whole-day tuples
(log return, H/C, L/C) resampled from own last 250 sessions, DC rule rolled
from exact state. Vectorised in row batches."""
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd

WORK = Path(os.environ.get("VN_WORK",
                 Path(__file__).resolve().parent.parent / "work"))
WORK.mkdir(parents=True, exist_ok=True)
K = 2.0; NPATH = 500; H = 20

def rw_survival(rows, panel, seed=20261224, batch=1000):
    rng = np.random.default_rng(seed)
    S = np.zeros((len(rows), H))
    panel = panel.sort_values(["ticker", "date"])
    series = {}
    for t, df in panel.groupby("ticker"):
        close = df.close_adj.values.astype(float)
        logret = np.full(len(df), np.nan); logret[1:] = np.log(close[1:] / close[:-1])
        series[t] = dict(close=close, logret=logret,
                         hc=df.high_adj.values / close, lc=df.low_adj.values / close,
                         dates=df.date.values)
    rows = rows.reset_index(drop=True)
    for start in range(0, len(rows), batch):
        t0 = time.time()
        chunk = rows.iloc[start:start + batch]
        n = len(chunk)
        # pool tuples per row: sessions pool_idx-249..pool_idx
        pool = np.zeros((n, 250, 3))
        for i, (_, r) in enumerate(chunk.iterrows()):
            s = series[r.ticker]; j = int(r.pool_idx)
            lo = max(0, j - 249)
            seg = slice(lo, j + 1)
            m = j + 1 - lo
            pool[i, :m, 0] = np.nan_to_num(s["logret"][seg])
            pool[i, :m, 1] = s["hc"][seg]; pool[i, :m, 2] = s["lc"][seg]
            if m < 250:  # pad by repeating earliest (should not happen: >=250 prior)
                pool[i, m:] = pool[i, 0]
        draws = rng.integers(0, 250, size=(n, NPATH, H))
        tup = pool[np.arange(n)[:, None, None], draws]  # n x path x H x 3
        direction = chunk.swing_dir.values.astype(float)[:, None] * np.ones((1, NPATH))
        price = np.ones((n, NPATH))
        extreme = (1.0 / (1.0 + chunk.swing_dir.values * chunk.swing_dist.values * chunk.theta.values))[:, None] * np.ones((1, NPATH))
        # TR window scaled by current close: tr_hist tuple length 20 (oldest..t)
        trw = np.array([np.array(x, dtype=float) for x in chunk.tr_hist]) \
            / chunk.close_adj.values[:, None]
        trw = np.repeat(trw[:, None, :], NPATH, axis=1)  # n x path x 20
        alive = np.ones((n, NPATH), bool)
        surv = np.zeros((n, H))
        for h in range(H):
            theta = K * trw.mean(axis=2) / price
            r = tup[:, :, h, 0]; hc = tup[:, :, h, 1]; lc = tup[:, :, h, 2]
            new_price = price * np.exp(r)
            confirmed = alive & (((direction > 0) & (new_price <= extreme * (1 - theta))) |
                                 ((direction < 0) & (new_price >= extreme * (1 + theta))))
            alive &= ~confirmed
            # update extreme for survivors
            upd_up = alive & (direction > 0) & (new_price > extreme)
            upd_dn = alive & (direction < 0) & (new_price < extreme)
            extreme = np.where(upd_up | upd_dn, new_price, extreme)
            # simulated TR
            hi = new_price * hc; lo_ = new_price * lc
            tr_new = np.maximum(hi, price) - np.minimum(lo_, price)
            trw = np.concatenate([trw[:, :, 1:], tr_new[:, :, None]], axis=2)
            price = new_price
            surv[:, h] = alive.mean(axis=1)
        S[start:start + n] = surv
        print(f"RW rows {start}-{start+n} {time.time()-t0:.1f}s", flush=True)
    return S

if __name__ == "__main__":
    rows = pd.read_parquet(WORK / "rows.parquet")
    panel = pd.read_parquet(WORK / "panel_universe.parquet")
    test = rows[rows.year >= 2017].reset_index(drop=True)
    S = rw_survival(test, panel)
    np.save(WORK / "pred_RW.npy", S)
    print("RW done", S.shape, "mean S20", S[:, 19].mean())
