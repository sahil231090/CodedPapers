"""Paired moving-block bootstrap over test dates (20-session blocks).
C via 500-bin risk approximation within year/T groups; IBS exact weighted."""
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from models import WORK, OUT, ibs_contrib, uno_c

def main(nboot=1000):
    rows = pd.read_parquet(WORK / "rows.parquet")
    test_idx = np.load(WORK / "test_idx.npy")
    te = rows.iloc[test_idx].reset_index(drop=True)
    G = {int(k): np.array(v) for k, v in json.load(open(WORK / "G_by_year.json")).items()}
    names = ["KM", "AGE", "DIST", "M", "M_flex", "DIST_s", "M_s", "ABC", "ABCx", "MBCx", "RW"]
    preds = {n: np.load(WORK / f"pred_{n}.npy") for n in names}
    # exact scores
    scores = []
    for n in names:
        c, per = uno_c(te, 1 - preds[n][:, 19], G)
        ibs = np.average([ibs_contrib(te[te.year == y], preds[n][te.year.values == y], G[y]).mean()
                          for y in range(2017, 2027)],
                         weights=[(te.year == y).sum() for y in range(2017, 2027)])
        scores.append(dict(model=n, C=c, IBS=ibs))
        print(n, round(c, 4), round(ibs, 4), flush=True)
    pd.DataFrame(scores).to_csv(OUT / "scores.csv", index=False)
    # per-year C
    py = {}
    for n in names:
        _, per = uno_c(te, 1 - preds[n][:, 19], G); py[n] = per
    pd.DataFrame(py).to_csv(OUT / "per_year_C.csv")
    # IBS contributions per row
    contrib = {}
    for n in names:
        cvec = np.zeros(len(te))
        for y in range(2017, 2027):
            m = te.year.values == y
            cvec[m] = ibs_contrib(te[m], preds[n][m], G[y])
        contrib[n] = cvec
    # risk bins per model (500 quantile bins within year)
    T = te["T"].values.astype(float); ev = te.event.values; yr = te.year.values
    dates = np.sort(te.date.unique())
    date_pos = {d: i for i, d in enumerate(dates)}
    row_date = te.date.map(date_pos).values
    rng = np.random.default_rng(20261224)
    # precompute bin index per model
    bins = {}
    for n in names:
        risk = 1 - preds[n][:, 19]
        b = np.zeros(len(te), int)
        for y in range(2017, 2027):
            m = yr == y
            qs = np.quantile(risk[m], np.linspace(0, 1, 501))
            b[m] = np.clip(np.searchsorted(qs, risk[m]) - 1, 0, 499)
        bins[n] = b
    year_idx = {y: np.where(yr == y)[0] for y in range(2017, 2027)}
    boot = {n: [] for n in names}; boot_ibs = {n: [] for n in names}
    ndates = len(dates)
    for it in range(nboot):
        starts = rng.integers(0, ndates - 19, size=int(np.ceil(ndates / 20)))
        sampled = np.concatenate([np.arange(s, s + 20) for s in starts])[:ndates]
        wdate = np.bincount(sampled, minlength=ndates).astype(float)
        w = wdate[row_date]
        for n in names:
            boot_ibs[n].append(float((w * contrib[n]).sum() / w.sum()))
            num = den = 0.0
            b = bins[n]
            for y in range(2017, 2027):
                idx = year_idx[y]
                Ty, ey, wy, by = T[idx], ev[idx], w[idx], b[idx]
                # comparator weight by bin for T>t, cumulative over t descending
                # matrix[t_bin, risk_bin] weights for rows with T==t (t capped 21)
                tc = np.clip(Ty, 0, 21).astype(int)
                mat = np.zeros((22, 500))
                np.add.at(mat, (tc, by), wy)
                comp = np.cumsum(mat[::-1], axis=0)[::-1]  # comp[t]=weight T>=t
                comp_gt = np.vstack([comp[1:], np.zeros((1, 500))])  # T>t
                cdf = np.cumsum(comp_gt, axis=1)  # cdf[t,b]=comp weight bin<=b
                total = comp_gt.sum(axis=1)
                for t in range(20):
                    em = (ey == 1) & (Ty == t)
                    if not em.any(): continue
                    be = by[em]; we = wy[em] / (G[y][t] ** 2)
                    conc = (cdf[t][be] - 0.5 * comp_gt[t][be])
                    num += float((we * conc).sum()); den += float((we * total[t]).sum())
            boot[n].append(num / den)
        if it % 100 == 0: print("boot", it, flush=True)
    res = {}
    pairs = [("ABCx", "M_flex"), ("ABCx", "DIST"), ("DIST", "KM"), ("ABCx", "KM"),
             ("M_s", "DIST_s"), ("M", "DIST"), ("RW", "KM"), ("ABC", "ABCx")]
    for a, bb in pairs:
        dc = np.array(boot[a]) - np.array(boot[bb])
        di = np.array(boot_ibs[a]) - np.array(boot_ibs[bb])
        res[f"{a}-{bb}"] = dict(
            dC=float(np.mean(dc)), dC_ci=[float(np.quantile(dc, .025)), float(np.quantile(dc, .975))],
            dIBS=float(np.mean(di)), dIBS_ci=[float(np.quantile(di, .025)), float(np.quantile(di, .975))])
        print(a, "-", bb, res[f"{a}-{bb}"], flush=True)
    json.dump(res, open(OUT / "bootstrap.json", "w"), indent=1)
    np.savez(WORK / "boot_arrays.npz",
             **{f"C_{n}": np.array(boot[n]) for n in names},
             **{f"IBS_{n}": np.array(boot_ibs[n]) for n in names})

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
