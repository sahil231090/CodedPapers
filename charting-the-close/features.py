"""Chart-window features + logistic proxy score (numpy only)."""
import numpy as np, pandas as pd

FEATS = ["close_loc", "close_loc_10d", "intra_bp", "range_bp", "c_vwap_bp",
         "ret10_bp", "vol10_bp", "gap_bp", "log_px", "log_dvol20",
         "log_mcap", "range_x_illiq", "closeloc_x_illiq"]

def add_features(p):
    """p: one year panel sorted ticker/date. Adds 10d window features."""
    p = p.sort_values(["ticker", "date"]).copy()
    g = p.groupby("ticker", sort=False)
    p["close_loc_10d"] = g.close_loc.transform(lambda s: s.rolling(10, min_periods=8).mean())
    p["ret10_bp"] = np.log(p.close / g.close.shift(9)) * 1e4
    p["vol10_bp"] = g.intra_bp.transform(lambda s: s.rolling(10, min_periods=8).std())
    p["gap_bp"] = np.log(p.open / g.close.shift(1)) * 1e4
    p["log_px"] = np.log(p.close)
    p["log_dvol20"] = np.log(p.dvol20)
    p["log_mcap"] = np.log(p.mcap.where(p.mcap > 0))
    illiq = -p.groupby("date").log_dvol20.transform(lambda s: (s - s.mean()) / s.std())
    p["range_x_illiq"] = np.log1p(p.range_bp) * illiq
    p["closeloc_x_illiq"] = (0.5 - p.close_loc) * illiq
    return p

def universe(p):
    return p[(p.close >= 1) & (p.dvol20 >= 5e4) & p.r_trd.notna()
             & p.close_loc.notna() & p.close_loc_10d.notna()].copy()

class Logistic:
    def fit(self, X, y, Xv=None, yv=None, epochs=60, lr=0.5, l2=1e-4, seed=0):
        rng = np.random.default_rng(seed)
        self.mu, self.sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-9
        X = np.nan_to_num((X - self.mu) / self.sd).clip(-6, 6)
        if Xv is not None:
            Xv = np.nan_to_num((Xv - self.mu) / self.sd).clip(-6, 6)
        w = rng.normal(0, 0.01, X.shape[1]); b = 0.0
        mw = np.zeros_like(w); vw = np.zeros_like(w); mb = vb = 0.0
        best = (1e18, w.copy(), b)
        n = len(X); bs = 8192
        for ep in range(epochs):
            idx = rng.permutation(n)
            for i in range(0, n, bs):
                j = idx[i:i + bs]
                z = X[j] @ w + b
                pr = 1 / (1 + np.exp(-z))
                e = pr - y[j]
                gw = X[j].T @ e / len(j) + l2 * w; gb = e.mean()
                t = ep * (n // bs + 1) + i // bs + 1
                mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw ** 2
                mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb ** 2
                w -= lr * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8) * 0.05
                b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8) * 0.05
            if Xv is not None:
                zv = Xv @ w + b
                loss = np.mean(np.logaddexp(0, zv) - yv * zv)
                if loss < best[0]:
                    best = (loss, w.copy(), b)
        if Xv is not None:
            _, w, b = best
        self.w, self.b = w, b
        return self

    def score(self, X):
        X = np.nan_to_num((X - self.mu) / self.sd).clip(-6, 6)
        return X @ self.w + self.b
