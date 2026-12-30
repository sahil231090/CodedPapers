"""Decile portfolios, decomposition, executable returns, FF6 alphas."""
import os, time, gc, io, zipfile, urllib.request
import numpy as np, pandas as pd
from features import add_features, universe

CACHE = os.environ.get("CTC_CACHE", "./cache")
RES = os.environ.get("CTC_RESULTS", "./results")
os.makedirs(RES, exist_ok=True)
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

def nw(x, lags=5):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    n = len(x); mu = x.mean(); e = x - mu
    var = (e @ e) / n
    for L in range(1, lags + 1):
        var += 2 * (1 - L / (lags + 1)) * (e[L:] @ e[:-L]) / n
    return mu, mu / np.sqrt(var / n), n

def cs_spread(p):
    """Corwin-Schultz (2012) spread estimate from 2-day high/low, bp, capped."""
    p = p.sort_values(["ticker", "date"]).copy()
    g = p.groupby("ticker", sort=False)
    h2 = np.maximum(p.high, g.high.shift(1)); l2 = np.minimum(p.low, g.low.shift(1))
    beta = np.log(p.high / p.low) ** 2 + np.log(g.high.shift(1) / g.low.shift(1)) ** 2
    gamma = np.log(h2 / l2) ** 2
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / (3 - 2 * np.sqrt(2)) - np.sqrt(gamma / (3 - 2 * np.sqrt(2)))
    s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return (s.clip(0, 0.10) * 1e4).astype("float32")  # full spread bp

def load_year(y, score="proxy"):
    p = pd.read_parquet(f"{CACHE}/panel_{y}.parquet")
    p["cs_spread_bp"] = cs_spread(p)
    u = universe(add_features(p)); del p; gc.collect()
    s = pd.read_parquet(f"{CACHE}/scores_{score}_{y}.parquet")
    u = u.merge(s, on=["date", "ticker"], how="inner")
    return u

def deciles(u, score_col):
    u = u.copy()
    r = u.groupby("date")[score_col].rank(method="first", pct=True)
    u["dec"] = np.minimum((r * 10).astype(int), 9)
    return u

def daily_ls(u, cols, weight=None):
    """Daily D10, D1, LS means for cols. Returns dict col->DataFrame."""
    out = {}
    for c in cols:
        if weight:
            uu = u.dropna(subset=[c, weight])
            gg = uu.groupby(["date", "dec"]).apply(
                lambda x: np.average(x[c], weights=x[weight]), include_groups=False)
        else:
            gg = u.groupby(["date", "dec"])[c].mean()
        t = gg.unstack()
        out[c] = pd.DataFrame({"D10": t[9], "D1": t[0], "LS": t[9] - t[0]})
    return out

def fetch_factors():
    path = f"{CACHE}/ff6_daily.csv"
    if os.path.exists(path):
        return pd.read_csv(path, parse_dates=["date"])
    def grab(url):
        raw = urllib.request.urlopen(url, timeout=60).read()
        z = zipfile.ZipFile(io.BytesIO(raw))
        name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        lines = z.read(name).decode("latin-1").splitlines()
        start = next(i for i, l in enumerate(lines) if l[:4].isdigit() and "," in l)
        hdr = lines[start - 1]
        rows = [l for l in lines[start:] if l[:4].isdigit()]
        return pd.read_csv(io.StringIO(hdr + "\n" + "\n".join(rows)))
    ff = grab("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
              "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip")
    mom = grab("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
               "F-F_Momentum_Factor_daily_CSV.zip")
    ff.columns = [c.strip() for c in ff.columns]
    mom.columns = [c.strip() for c in mom.columns]
    dcol = ff.columns[0]
    ff = ff.rename(columns={dcol: "date"})
    mom = mom.rename(columns={mom.columns[0]: "date", mom.columns[1]: "Mom"})
    df = ff.merge(mom[["date", "Mom"]], on="date")
    df["date"] = pd.to_datetime(df.date.astype(str), format="%Y%m%d")
    df.to_csv(path, index=False)
    return df

def ff6_alpha(ret_bp, factors):
    df = pd.concat([ret_bp.rename("r"), factors.set_index("date")], axis=1,
                   join="inner").dropna()
    y = df.r.values / 100.0
    cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
    X = np.column_stack([np.ones(len(df)), df[cols].values.astype(float)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    XtXi = np.linalg.inv(X.T @ X)
    S = (X * resid[:, None]).T @ (X * resid[:, None])
    for L in range(1, 6):
        w = 1 - L / 6
        G = (X[L:] * resid[L:, None]).T @ (X[:-L] * resid[:-L, None])
        S += w * (G + G.T)
    cov = XtXi @ S @ XtXi
    return beta[0] * 100, beta[0] / np.sqrt(cov[0, 0]), len(df)
