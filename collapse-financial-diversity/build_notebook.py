"""Build + execute the teaching notebook, then render HTML.

The notebook is self-contained: it downloads the Ken French 49-industry
daily file and FRED VIXCLS itself, so it runs in Colab without the repo.
Execution here is a small local executor (stdout + matplotlib figures
captured as cell outputs); HTML rendering uses nbconvert when available.
"""
import base64
import contextlib
import io
import os
import subprocess
import sys

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output

HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = []
md = lambda s: CELLS.append(new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: CELLS.append(new_code_cell(s.strip()))  # noqa: E731

md(r"""
# The Collapse of Financial Diversity
## Wangsanata (SSRN 7821560) — replication and extension

**Question.** If funds increasingly share data, model architectures and
benchmarks, do markets lose *effective* diversity — many names, few
independent directions of risk? The paper formalises this as
Algorithmic Consensus Homogenisation (ACH) and measures dependence
geometry in 49 Fama–French industry portfolios.

**Paper's answer.** Over 4,471 overlapping 60-day windows, mean
|pairwise correlation| is 0.570, PC1 share 0.600 and entropy effective
rank 7.16 out of 49 industries. Effective rank collapses around COVID
(12.40 → 2.14) and Volmageddon (17.10 → 8.06) but *rises* in the meme
squeeze (7.55 → 10.00). Its correlation with VIX peaks at −0.561.
Prediction fails: adding correlation/dimensionality to a volatility
baseline does not improve out-of-sample VIX R² (0.2693 → 0.2669).
"Topology adds nothing at daily frequency."

**Our replication.** The paper does not state its sample, but a grid
search over start/end years, weighting, return transform and window
length identifies it uniquely, and it matches the author's public repo
(github.com/wangsanataclayton-debug/Metric-decay, cited in the
acknowledgments): **average value-weighted industry returns, raw
percent, return sample 2007–2024, 60-day windows, warm-up inside the
sample**. On freshly downloaded public data every headline reproduces
to ≤0.01 (data-vintage revisions). Three paper labels do not match the
author's code, and we flag each where it matters: the predictive
"volatility" baseline is PC1 share (not volatility), the null
"correlation of interest" is one 2019 window's mean |correlation|, and
the lead–lag sign convention in the text is the mirror of the code —
effective rank is most negatively correlated with VIX **10 days after**
the VIX reading, i.e. VIX leads, geometry lags.

**Extension (ours).** To Oct 2026 the collapse has been reversing:
2026 mean |corr| 0.310, effective rank 13.6 — roughly twice the paper's
average diversity. A causal de-risking rule (halve exposure when
correlation is in its top expanding quintile) improves Sharpe
0.83 → 0.90 net of 5bp in-sample-rule terms, but only marginally beats
halving on realised volatility alone, and industry portfolios are not
directly tradable. Descriptive geometry, not a strategy.

Data recipe and traps: `DATA.md`. Full numbers: `RESULTS.md`.
""")

md(r"""
## 1. The paper, step by step

**ACH model.** Strategy $i$'s normalised return is
$s_i(t) = \sqrt{\rho}\,F(t) + \sqrt{1-\rho}\,\varepsilon_i(t)$,
with $F$ a common AR(1) factor ($\phi=0.9$) and $\varepsilon_i$
idiosyncratic. Under equal-variance normalisation the expected
pairwise correlation is exactly $\rho$. The covariance is
$\Sigma = \rho\,\mathbf{1}\mathbf{1}^\top\sigma_F^2 + (1-\rho)\sigma_\varepsilon^2 I$,
with eigenvalue $\lambda_1 = N\rho\sigma_F^2 + (1-\rho)\sigma_\varepsilon^2$
in the common direction and $(1-\rho)\sigma_\varepsilon^2$ in every
orthogonal direction: as $\rho\to1$ the covariance collapses to rank
one. (The paper corrects an earlier $N-1$ version of $\lambda_1$; $N$
is right for $\mathbf{1}\mathbf{1}^\top$.)

**Empirical objects.** Each 60-trading-day window of the 49 industry
return series gives a $49\times49$ correlation matrix. From it:

- mean |pairwise correlation| over the $49\cdot48/2=1176$ pairs, plus
  the median pair and the pairs' dispersion (sd);
- PC1 share $\lambda_1/\sum\lambda_i$;
- **effective rank** $r_{\text{eff}}=\exp(-\sum_i p_i\log p_i)$,
  $p_i=\lambda_i/\sum\lambda_j$ (entropy of the eigenvalue spectrum;
  49 if all directions equal, 1 if rank one);
- **participation ratio** $(\sum\lambda_i)^2/\sum\lambda_i^2$, a
  second, always-smaller effective-dimension count. The paper's prose
  conflates the two; its table reports both (7.16 vs 3.00), and both
  reproduce under these definitions.

**Tests.** Event contrasts, lead–lag correlation with VIX, two null
models, and expanding-window out-of-sample VIX prediction. FI-2010
limit-order-book persistence/curvature and the synthetic persistence
grid are illustrative method checks with a disclosed scaling mismatch;
we do not replicate those, and say so in `RESULTS.md`.
""")

code(r"""
# --- download the two public inputs (see DATA.md) ---
import io, re, zipfile
import numpy as np, pandas as pd, requests
import matplotlib.pyplot as plt

FF_URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
          "49_Industry_Portfolios_Daily_CSV.zip")
VIX_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS"

def load_industries(marker="Average Value Weighted"):
    z = zipfile.ZipFile(io.BytesIO(requests.get(FF_URL, timeout=120).content))
    lines = z.read(z.namelist()[0]).decode("latin1").splitlines()
    s = next(i for i, l in enumerate(lines) if marker in l)
    rows = []
    for line in lines[s + 2:]:
        if not re.match(r"^\d{8},", line):
            break
        rows.append(line)
    df = pd.read_csv(io.StringIO(lines[s + 1] + "\n" + "\n".join(rows)))
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    return df.set_index("date").replace([-99.99, -999], np.nan)

vw = load_industries()
vix_raw = pd.read_csv(io.StringIO(requests.get(VIX_URL, timeout=120).text))
vix_raw.columns = ["date", "vix"]
vix_raw["date"] = pd.to_datetime(vix_raw["date"])
vix = vix_raw.assign(vix=pd.to_numeric(vix_raw.vix, errors="coerce")) \
             .dropna().set_index("date")["vix"]
print("industries (VW, % returns):", vw.shape,
      vw.index.min().date(), "to", vw.index.max().date())
print("columns:", list(vw.columns))
print("missing cells 2007-2024:", int(vw.loc["2007":"2024"].isna().sum().sum()))
print("VIX:", vix.index.min().date(), "to", vix.index.max().date())
""")

code(r"""
# --- the metrics, and one worked window (ending 2020-03-16, COVID) ---
def window_metrics(block):
    C = np.corrcoef(block, rowvar=False)
    pair = C[np.triu_indices(C.shape[0], 1)]
    ev = np.clip(np.linalg.eigvalsh(C)[::-1], 0, None)
    p = ev / ev.sum(); pp = p[p > 0]
    return {"avg_abs_corr": np.mean(np.abs(pair)),
            "median_corr": np.median(pair), "mean_corr": np.mean(pair),
            "corr_dispersion": np.std(pair), "pc1_share": p[0],
            "eff_rank": np.exp(-np.sum(pp * np.log(pp))),
            "participation_ratio": ev.sum()**2 / np.sum(ev**2)}, ev

block = vw.loc[:"2020-03-16"].tail(60)
m, ev = window_metrics(block.values.astype(float))
print("window", block.index.min().date(), "to", block.index.max().date(),
      block.shape)
for k, v in m.items():
    print(f"  {k:22s} {v:.4f}")
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.bar(range(1, 50), ev / ev.sum())
ax.set_xlabel("eigenvalue rank"); ax.set_ylabel("share of variance")
ax.set_title("Eigenvalue spectrum, COVID window: one direction dominates")
plt.tight_layout(); plt.show()
""")

md(r"""
## 2. Identifying the sample, then the headline

The paper never states its dates (a figure spec says 2000–2024, which
cannot give 4,471 windows). Scoring candidate samples — VW/EW, raw/log/
winsorised returns, 59/60/61-day windows, start 2004–2012 × end
2020–2026 — against **all** reported moments (n, means, sds, min/max)
gives one clear winner: VW raw, 60 days, returns 2007–2024
(`results/identification_grid.csv`; next-best distinct sample scores
>20× worse). Equal-weighted overshoots correlation (≈0.61); the
2008–2025 sample that also gives ≈4,470 windows misses mean |corr| by
0.013. The author's repo implements exactly the winning specification.
""")

code(r"""
def rolling_metrics(returns, window=60):
    X = returns.values.astype(float); rows = []
    for i in range(window - 1, len(X)):
        rows.append(window_metrics(X[i - window + 1:i + 1])[0])
    return pd.DataFrame(rows, index=returns.index[window - 1:])

paper_dep = rolling_metrics(vw.loc["2007":"2024"])   # paper sample
ext_dep = rolling_metrics(vw.loc["2007":])           # + extension
print("paper windows:", len(paper_dep), paper_dep.index.min().date(),
      "to", paper_dep.index.max().date())
print("extension windows:", len(ext_dep), "to", ext_dep.index.max().date())

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for ax, col, lab in [(axes[0], "eff_rank", "effective rank"),
                     (axes[1], "avg_abs_corr", "mean |correlation|")]:
    ax.plot(ext_dep.index, ext_dep[col], lw=.8)
    ax.axvspan(pd.Timestamp("2025-01-01"), ext_dep.index.max(),
               color="orange", alpha=.18, label="extension (ours)")
    ax.set_ylabel(lab); ax.legend(fontsize=9)
axes[0].set_title("49 industries, 60-day rolling windows")
plt.tight_layout(); plt.show()
""")

code(r"""
# --- headline table vs the paper ---
paper = {"n": 4471, "mac_mean": .570389, "mac_sd": .131066,
         "mac_min": .23304, "mac_max": .869163, "medcorr_mean": .594865,
         "disp_mean": .185149, "pc1_mean": .599978, "pc1_sd": .123056,
         "eff_mean": 7.160057, "eff_sd": 3.1171, "eff_min": 2.059045,
         "eff_max": 19.795963, "pr_mean": 3.003392, "pr_sd": 1.334177}
r = paper_dep
ours = {"n": len(r), "mac_mean": r.avg_abs_corr.mean(),
        "mac_sd": r.avg_abs_corr.std(), "mac_min": r.avg_abs_corr.min(),
        "mac_max": r.avg_abs_corr.max(), "medcorr_mean": r.median_corr.mean(),
        "disp_mean": r.corr_dispersion.mean(), "pc1_mean": r.pc1_share.mean(),
        "pc1_sd": r.pc1_share.std(), "eff_mean": r.eff_rank.mean(),
        "eff_sd": r.eff_rank.std(), "eff_min": r.eff_rank.min(),
        "eff_max": r.eff_rank.max(), "pr_mean": r.participation_ratio.mean(),
        "pr_sd": r.participation_ratio.std()}
comp = pd.DataFrame([{"quantity": k, "paper": paper[k], "ours": ours[k],
                      "diff": ours[k] - paper[k]} for k in paper])
print(comp.round(6).to_string(index=False))
print("\nNote: the paper's 'avg_abs_corr median 0.594865' is the mean of")
print("median_corr; the median of avg_abs_corr itself is",
      round(r.avg_abs_corr.median(), 4))
""")

md(r"""
Every moment matches to ≤0.01; the residual is French-library vintage
revision, not specification. Effective rank averages **7.17 of 49** —
but with sd 3.12 and range 2.06–19.81, the average hides regimes: the
maximum is Nov 2017 (the great decorrelation), the minimum Oct 2011
(euro crisis), not COVID.
""")

code(r"""
# --- events: full -30..+30 path (author primary dates) ---
events = {"quant_2007": "2007-08-06", "flash_2010": "2010-05-06",
          "volmageddon_2018": "2018-02-05", "covid_2020": "2020-03-16",
          "meme_2021": "2021-01-27"}
fig, ax = plt.subplots(figsize=(9, 4.4))
for name, date in events.items():
    loc = paper_dep.index.searchsorted(pd.Timestamp(date))
    path = paper_dep.eff_rank.iloc[loc - 30:loc + 31]
    ax.plot(range(-30, 31), path, label=name)
    print(f"{name:18s} -30d {path.iloc[0]:5.2f}   0d {path.iloc[30]:5.2f}"
          f"   +30d {path.iloc[-1]:5.2f}")
ax.axvline(0, color="k", ls="--", lw=.8)
ax.set_xlabel("trading days from event"); ax.set_ylabel("effective rank")
ax.legend(fontsize=9); plt.tight_layout(); plt.show()
print("\nPaper Table 5 'before' is offset -30 in every case; 'after' is")
print("offset 0 for COVID/Volmageddon/meme but +30 for Flash/Quant -")
print("the horizon is not held fixed across events.")
""")

code(r"""
# --- lead-lag with VIX: mind the sign convention ---
j = paper_dep.join(vix.rename("vix"), how="inner").dropna()
x, y = j.eff_rank.values, j.vix.values
taus = range(-60, 61)
corr_paper_def = []   # corr(eff_rank(t+tau), VIX(t)), as written in text
for tau in taus:
    if tau >= 0:
        a, b = x[tau:], (y[:len(y) - tau] if tau else y)
    else:
        a, b = x[:tau], y[-tau:]
    corr_paper_def.append(np.corrcoef(a, b)[0, 1])
ll = pd.Series(corr_paper_def, index=list(taus))
print("paper definition: min", round(ll.min(), 4), "at tau =", ll.idxmin(),
      "(eff_rank 10 days AFTER VIX); tau=0:", round(ll.loc[0], 4))
print("author code reports the mirror image, min at tau = -10,",
      "matching the paper's -0.5614 (n=4461).")
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(ll.index, ll, label="corr(eff_rank(t+tau), VIX(t))")
ax.plot(ll.index, [ll.loc[-t] for t in ll.index], "--",
        label="author-code convention")
ax.axhline(0, color="k", lw=.8); ax.set_xlabel("tau (trading days)")
ax.legend(fontsize=9); plt.tight_layout(); plt.show()
""")

md(r"""
So the geometry does not lead volatility: a 60-day window mechanically
keeps absorbing the shock for weeks after VIX spikes, which is exactly
why the correlation keeps strengthening to +10 days. Contemporaneous
correlation is −0.54; at VIX > 40 effective rank averages 3.1, at
VIX 10–20 it averages 8.7 and reaches 19.8 — the paper's L-shape.
""")

code(r"""
# --- null models: what is actually being tested? ---
# Author design: ONE fixed window (2019-01-02..2019-03-29); statistic =
# that block's mean |corr|. Paper: empirical 0.514 vs vol-only 0.102,
# time-shift 0.117 (20 draws; we use 300).
block = vw.loc["2019-01-02":"2019-03-29"].values.astype(float)
rng = np.random.default_rng(42)
emp = window_metrics(block)[0]["avg_abs_corr"]
vol_only, shifted = [], []
for _ in range(300):
    vol_only.append(window_metrics(
        rng.normal(size=block.shape) * block.std(axis=0, ddof=1)
    )[0]["avg_abs_corr"])
    Y = np.column_stack([np.roll(block[:, k], int(rng.integers(1, 21)))
                         for k in range(49)])
    shifted.append(window_metrics(Y)[0]["avg_abs_corr"])
print(f"empirical {emp:.3f} | vol-only {np.mean(vol_only):.3f} | "
      f"time-shift {np.mean(shifted):.3f}")
print("analytic E|sample corr| under independence, T=61:",
      round(np.sqrt(2 / (np.pi * 60)), 3))
print("Both nulls destroy cross-correlation by construction, so this")
print("only rejects independence - it cannot isolate a volatility channel.")
""")

code(r"""
# --- out-of-sample VIX prediction ---
def expanding_oos(y, X, min_train=100):
    yv = np.asarray(y, float)
    Xv = np.column_stack([np.ones(len(yv)), np.asarray(X, float)])
    preds = np.full(len(yv), np.nan)
    XtX = Xv[:min_train].T @ Xv[:min_train]
    Xty = Xv[:min_train].T @ yv[:min_train]
    for t in range(min_train, len(yv)):
        beta = np.linalg.solve(XtX + 1e-10 * np.eye(XtX.shape[0]), Xty)
        preds[t] = Xv[t] @ beta
        XtX += np.outer(Xv[t], Xv[t]); Xty += Xv[t] * yv[t]
    m = ~np.isnan(preds)
    return 1 - np.sum((yv[m] - preds[m])**2) / np.sum((yv[m] - yv[m].mean())**2)

d = paper_dep.join(vix.rename("vix"), how="inner").dropna()
# author specification (paper labels differ from the code):
specs = [("A 'vol only' = pc1 -> VIX(t+5)", d.vix.shift(-5), d[["pc1_share"]], .2693),
         ("B 'vol+corr'", d.vix.shift(-5), d[["pc1_share", "avg_abs_corr"]], .2669),
         ("C 'vol+dim'", d.vix.shift(-5),
          d[["pc1_share", "avg_abs_corr", "eff_rank"]], .2669),
         ("D 'vol+dVIX' = eff+corr -> dVIX(t+1)",
          d.vix.diff().shift(-1), d[["eff_rank", "avg_abs_corr"]], -.0041),
         # labelled sensible baseline (ours): lagged VIX itself
         ("ours: VIX -> VIX(t+5)", d.vix.shift(-5), d[["vix"]], None),
         ("ours: VIX+corr+eff -> VIX(t+5)", d.vix.shift(-5),
          d[["vix", "avg_abs_corr", "eff_rank"]], None)]
for name, yy, X, paper_r2 in specs:
    dd = pd.concat([yy.rename("y"), X], axis=1).dropna()
    mt = 100 if paper_r2 is not None else 1000
    print(f"{name:42s} R2_oos {expanding_oos(dd.y, dd.drop(columns='y'), mt): .4f}"
          f"   paper {paper_r2}")
""")

md(r"""
The author's R² values reproduce, but the "volatility baseline" never
contains volatility — it is PC1 share predicting VIX five days ahead,
which is why R² is only 0.27. With lagged VIX in the baseline R² is
0.76, and adding correlation/effective rank still does not help
(0.756). The paper's negative conclusion survives its own mislabelling:
**topology adds nothing to daily VIX prediction.**
""")

code(r"""
# --- ACH theory: analytic spectrum vs 60-day sample windows ---
rng = np.random.default_rng(7); rows = []
for rho in np.arange(0, 1.0001, .05):
    lam = np.concatenate([[1 + 48 * rho], np.full(48, 1 - rho)])
    p = lam / lam.sum(); pp = p[p > 0]
    sims = []
    for _ in range(100):
        S = (np.sqrt(rho) * rng.normal(size=(60, 1))
             + np.sqrt(1 - rho) * rng.normal(size=(60, 49)))
        sims.append(window_metrics(S)[0])
    sim = pd.DataFrame(sims).mean()
    rows.append({"rho": rho, "eff_pop": np.exp(-np.sum(pp * np.log(pp))),
                 "eff_sim60": sim.eff_rank, "mac_sim60": sim.avg_abs_corr,
                 "pc1_pop": p[0]})
ach = pd.DataFrame(rows)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(ach.rho, ach.eff_pop, label="population")
axes[0].plot(ach.rho, ach.eff_sim60, "--", label="60-day windows")
axes[0].set_xlabel("rho"); axes[0].set_ylabel("effective rank")
axes[0].legend(fontsize=9)
axes[1].plot(ach.rho, ach.mac_sim60, label="mean |corr| simulated")
axes[1].plot([0, 1], [0, 1], ":", color="grey", label="rho")
axes[1].set_xlabel("rho"); axes[1].legend(fontsize=9)
plt.tight_layout(); plt.show()
print(ach.iloc[::4].round(3).to_string(index=False))
print("\nEven at rho=0 a 60x49 sample window shows eff_rank ~32, not 49:")
print("finite-window estimation noise compresses measured diversity.")
""")

code(r"""
# --- extension to the latest French data ---
yearly = ext_dep.groupby(ext_dep.index.year).agg(
    n=("eff_rank", "size"), avg_abs_corr=("avg_abs_corr", "mean"),
    pc1=("pc1_share", "mean"), eff_rank=("eff_rank", "mean"))
print(yearly.round(3).to_string())
print("\nlatest window:", ext_dep.index.max().date(),
      ext_dep.iloc[-1].round(3).to_dict())
""")

md(r"""
The long high-correlation regime (2008–2016, mean |corr| 0.57–0.72)
broke in 2017 (0.360, effective rank 13.1), was interrupted by
2020–22, and has resumed: 2024 0.399/11.3, 2025 0.421/10.8 (with a
spring-2025 correlation spike), 2026 through October **0.310/13.6**.
Whatever ACH describes, industry-level diversity in 2025–26 is about
double the paper's 2007–2024 average — the "collapse" is a regime, not
a trend. Diversification arithmetic: in the lowest effective-rank
tercile the equal-weight portfolio keeps 71% of average industry
variance (≈1.4 effective bets); in the highest tercile 39% (≈2.6 bets).
""")

code(r"""
# --- causal de-risking rule (ours, labelled) ---
port = vw.loc["2007":].mean(axis=1) / 100
d = ext_dep.join(port.rename("port"), how="inner").dropna()
d["rvol20"] = d.port.rolling(20).std() * np.sqrt(252)
d = d.dropna(); nxt = d.port.shift(-1)
def rule_stats(pos, cost_bp=5):
    valid = pos.notna() & nxt.notna()
    p, r = pos[valid], nxt[valid]
    net = p * r - p.diff().abs().fillna(0) * cost_bp / 1e4
    curve = (1 + net).cumprod()
    return (net.mean() * 252, net.std() * np.sqrt(252),
            net.mean() * 252 / (net.std() * np.sqrt(252)),
            (curve / curve.cummax() - 1).min())
thr_c = d.avg_abs_corr.expanding(504).quantile(.8)
thr_v = d.rvol20.expanding(504).quantile(.8)
for name, pos in [("buy & hold EW49", pd.Series(1.0, index=d.index)),
                  ("halve if corr top quintile",
                   pd.Series(np.where(d.avg_abs_corr > thr_c, .5, 1.), index=d.index)),
                  ("halve if realised vol top quintile",
                   pd.Series(np.where(d.rvol20 > thr_v, .5, 1.), index=d.index))]:
    a, v, s, dd = rule_stats(pos.where(thr_c.notna()))
    print(f"{name:36s} ret {a:.3f} vol {v:.3f} Sharpe {s:.3f} maxDD {dd:.3f}")
print("\nSignal at close t, position t+1, expanding thresholds, 5bp/unit")
print("turnover. Rule chosen after seeing the paper - in-sample rule")
print("selection; industry portfolios are not directly tradable.")
""")


md(r"""
## 3. Extension: JKP factor portfolios (ours)

Same geometry on Jensen-Kelly-Pedersen US equal-weighted long-short
factor returns (jkpfactors.com, CC BY-NC). A daily file exists, so
60-trading-day windows as in the paper; all 153 factors are complete
2007-2025. Caveat: N=153 > T=60, so each sample correlation matrix is
singular (rank <= 59) and levels are not directly comparable to FF49
(independence-null effective rank 48.8 here vs 32.5 for industries);
252-day windows give eff rank 14.0, 13 themes 5.6/13, monthly 60m
10.6 (`jkp_extension.py`, `results/jkp_summary.csv`).

Headline (2007-2024): mean |corr| 0.362 vs industries 0.570, signed
mean corr 0.065 vs 0.566 (long-short signs cancel), PC1 0.366,
effective rank 10.7. Factor diversity collapses in 2021-22 (eff rank
~6.1, crowding/meme/growth crash), not 2020, and does not share the
2025-26 industry diversification surge (2025 eff rank 10.1).
Correlation-state de-risking hurts Sharpe here (0.72 vs 0.81
buy-hold EW factors; realised-vol rule 0.85).
""")

code(r"""
import urllib.parse, urllib.request, zipfile, io
fname = "[usa]_[all_factors]_[daily]_[ew].zip"
url = "https://data.jkpfactors.com/public/" + urllib.parse.quote(fname)
raw = urllib.request.urlopen(url, timeout=300).read()  # ~49MB, cached by Colab runtime
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    jkp_long = pd.read_csv(z.open(z.namelist()[0]),
                           usecols=["name", "date", "ret"], parse_dates=["date"])
jkp = jkp_long.pivot(index="date", columns="name", values="ret").sort_index()
jkp = jkp.loc["2007-01-01":]
jkp = jkp.loc[:, jkp.loc[:"2024-12-31"].notna().all()]
print("JKP panel", jkp.shape, jkp.index.min().date(), jkp.index.max().date())
jkp_dep = rolling_metrics(jkp)  # 60d, N=153 > T=60: singular, see caveat
print(jkp_dep.loc[:"2024-12-31"][["avg_abs_corr", "mean_corr", "pc1_share",
                                  "eff_rank", "participation_ratio"]].mean())
print("yearly eff rank:\n", jkp_dep.groupby(jkp_dep.index.year).eff_rank.mean().round(2))
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
axes[0].plot(ext_dep.index, ext_dep.avg_abs_corr, lw=.8, label="FF49 industries")
axes[0].plot(jkp_dep.index, jkp_dep.avg_abs_corr, lw=.8, label="JKP 153 factors")
axes[0].set_ylabel("mean |corr|"); axes[0].legend(fontsize=9); axes[0].grid(alpha=.3)
axes[1].plot(ext_dep.index, ext_dep.eff_rank, lw=.8, label="FF49 (of 49)")
axes[1].plot(jkp_dep.index, jkp_dep.eff_rank, lw=.8, label="JKP (of 153, rank<=59)")
axes[1].set_ylabel("effective rank"); axes[1].legend(fontsize=9); axes[1].grid(alpha=.3)
plt.tight_layout(); plt.show()
""")

md(r"""
## 4. Verdict

**What replicates.** Everything quantitative in the industry panel,
once the unstated sample is identified (VW, 2007–2024, 60-day windows):
summary moments to ≤0.01, event values, the −0.561 lead–lag minimum,
null values 0.514/0.102/0.117, and OOS R² 0.2693/0.2669/0.2669/−0.0041.
The ACH algebra is correct (including the paper's own $N$ vs $N-1$
correction), and simulated 60-day windows recover $\rho$.

**What does not survive scrutiny.** (i) The lead–lag sign: geometry
lags VIX by ~10 days, mechanically, because the window is 60 days
long. (ii) The nulls only reject independence — 0.102 is the analytic
$E|\text{sample corr}|$ of independent series. (iii) The predictive
"volatility baseline" contains no volatility; with lagged VIX the
baseline R² is 0.76 and topology still adds nothing. (iv) Event
"after" horizons vary by event. (v) FI-2010/synthetic persistence is
illustrative only (not replicated here).

**Extension.** Diversity has roughly doubled since the paper's sample
average (2026: mean |corr| 0.310, effective rank 13.6 vs 0.570/7.16).
Correlation-state de-risking improves risk-adjusted returns in sample
(Sharpe 0.90 vs 0.83 buy-and-hold, net of 5bp) but barely beats a
realised-volatility rule (0.88), with the rule selected ex post on
non-tradable industry portfolios.

**Bottom line:** a descriptive measurement that replicates exactly and
a predictive claim that fails exactly as the paper itself reports.
The geometry is real; the warning system is not — and on post-2024
data the "collapse" is currently reversing.
""")


def execute(nb):
    """Run code cells in one namespace; capture stdout + figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ns = {"__name__": "__main__"}
    errors = 0
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        buf = io.StringIO()
        cell.outputs = []
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(cell.source, f"<cell {i}>", "exec"), ns)
        except Exception as e:  # noqa: BLE001
            errors += 1
            cell.outputs.append(new_output(
                "error", ename=type(e).__name__, evalue=str(e),
                traceback=[repr(e)]))
            print(f"cell {i} ERROR {e!r}")
        text = buf.getvalue()
        if text:
            cell.outputs.append(new_output("stream", name="stdout", text=text))
        for num in plt.get_fignums():
            fig = plt.figure(num)
            png = io.BytesIO()
            fig.savefig(png, format="png", dpi=130, bbox_inches="tight")
            cell.outputs.append(new_output(
                "display_data",
                data={"image/png": base64.b64encode(png.getvalue()).decode()},
                metadata={}))
        plt.close("all")
        cell.execution_count = i
    return errors


def main():
    nb = new_notebook(cells=CELLS, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"}})
    errors = execute(nb)
    out = os.path.join(HERE, "collapse_financial_diversity.ipynb")
    with open(out, "w") as f:
        nbformat.write(nb, f)
    print("wrote", out, len(CELLS), "cells,", errors, "errors,",
          os.path.getsize(out), "bytes")
    # rendered HTML via nbconvert if available
    for exe in ([sys.executable, "-m", "nbconvert"],
                ["/tmp/nbvenv/bin/jupyter", "nbconvert"]):
        try:
            r = subprocess.run(exe + ["--to", "html", "--output",
                                      "collapse_financial_diversity.html", out],
                               cwd=HERE, capture_output=True, text=True,
                               timeout=300)
            if r.returncode == 0:
                print("html rendered")
                break
            print("nbconvert failed:", r.stderr[-500:])
        except Exception as e:  # noqa: BLE001
            print("nbconvert unavailable:", e)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
