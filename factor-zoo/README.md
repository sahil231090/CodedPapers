# A zoo of factors or a zoo of choices? — PCA vs RP-PCA vs shrinkage vs Fama–French

Replication of the tests cited in Martin Lettau & Markus Pelger,
*A Zoo of Factors or a Zoo of Choices? A Robustness Perspective*
(draft Oct 2026, prepared for *Annual Review of Financial Economics*).
The review runs no empirical tests of its own, so this folder runs its core
cited comparison on the exact dataset behind the headline claim:
**Lettau–Pelger's 37 anomalies × 10 deciles = 370 portfolios**
(Nov 1963–Dec 2017), flipping one "choice" at a time — estimation objective
(PCA γ=−1 → RP-PCA γ=10, Kozak/ridge/lasso shrinkage), test assets
(370 deciles vs 74 extremes vs held-out French double sorts), and evaluation
standard (in-sample vs rolling vs expanding OOS) — with Fama–French as the
named-factor benchmark and a French decile panel as bonus validation.

**Start here:** [`factor_zoo.ipynb`](factor_zoo.ipynb) — §0 intro/how to run,
§1 the paper explained with dummy examples for each method, §2 coverage and
factors on the 37-anomaly dataset, §3 everything built on the 37 dataset,
§4 comparison against published values, §5 bonus Fama–French validation.
Rendered version:
[factor_zoo.html](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/factor-zoo/factor_zoo.html).
The notebook is self-contained: Run All in Colab (or locally) downloads the
data from the public sources in [DATA.md](DATA.md) into a local cache —
no account or pre-built panels needed.

**Data:** [`DATA.md`](DATA.md) is the separate, complete recipe — exact
public URLs (Kozak portfolio sorts + Feb-2018 managed portfolios from
serhiykozak.com; Ken French deciles/factors), how to build and validate
every panel, and the traps (raw vs excess sorts, the Nov-1963 start, the
two Table 1 vintages, monthly vs annualised Sharpes). Raw files from either
source are not redistributed here, only code and results.

## Headline result

**Lettau–Pelger (2020) Table 1 replicates to rounding** on the exact 370
deciles (N=370, γ=10, K=5; monthly tangency Sharpes, RMS α in %/month;
OOS = 240-month rolling window, Nov 1983–Dec 2017):

| Model | SR in (ours) | SR in (LP) | RMSα in (ours/LP) | SR out (ours) | SR out (LP) | RMSα out (ours/LP) |
|---|---:|---:|---|---:|---:|---|
| PCA, SD-normalised | 0.236 | 0.24 | 0.143/0.14 | 0.163 | 0.17 | 0.140/0.14 |
| RP-PCA γ=10, SD-normalised | 0.523 | 0.53 | 0.136/0.14 | 0.436 | 0.45 | 0.121/0.12 |
| PCA, raw | 0.248 | 0.25* | 0.142/0.14* | 0.176 | 0.17* | 0.136/0.14* |
| RP-PCA γ=10, raw | 0.559 | 0.57* | 0.132/0.13* | 0.468 | 0.47* | 0.120/0.12* |

\* RFS Supplemental Appendix Table SA.III. The SD-normalised estimator
reproduces the journal (JoE) vintage; the raw estimator reproduces the RFS
supplement — the two published vintages differ by exactly that choice.
Rolling OOS, RP-PCA beats PCA **2.65×** (0.468 vs 0.176 monthly), so the
review's "~2×" is if anything understated under LP's design; under an
expanding-window design on the same panel the ratio is 1.37× (annual
0.85 vs 0.62), and on the 15-set French panel 1.24× (0.66 vs 0.53) — the
magnitude moves with named choices, which is the paper's point. PC1 is
82.5% of variance with monthly Sharpe 0.13, while PC8 carries Sharpe 0.20
on 0.33% of variance: variance rank ≠ pricing rank. Kozak shrinkage
(expanding OOS annual Sharpe 0.86) matches RP-PCA on the 370 but lags on
French deciles (0.48); FF6 prices held-out French double sorts best.
Full numbers: [`RESULTS_370.md`](RESULTS_370.md), design pin-down in
[`LP2020_DESIGN.md`](LP2020_DESIGN.md), tables in `results/`.

## How to run

- **Notebook (recommended):** open `factor_zoo.ipynb` in Colab or Jupyter
  and Run All. §2 downloads ~9 MB of public data into `factor_zoo_cache/`
  (reused on re-runs; set `FACTOR_ZOO_CACHE` to move it) and installs
  `py7zr` if needed for Kozak's .7z archives. Runtime is a few minutes,
  mostly the rolling-window OOS in §3. Every headline is recomputed live
  and asserted against the published values in the final cell.
- **Scripts:** `python fetch_data.py` (fetch + build + validate panels;
  `--out panels/` also writes them locally), `python analysis_370.py`
  (370-panel replication, writes `results/*_370.csv` etc.),
  `python analysis.py` (French-panel estimators + OOS, writes
  `results/*_{vw,ew}.csv`). Needs numpy, pandas, matplotlib (notebook),
  py7zr (auto-installed by the fetcher); scipy speeds up the rolling OOS
  if present.

## Contents

- `factor_zoo.ipynb` / `.html` — analytics notebook (§0–§5), executed,
  outputs saved
- `DATA.md` — download / build / validate recipe for every dataset
- `fetch_data.py` — public-source downloader + panel builder (the notebook
  embeds the same code)
- `analysis_370.py` — exact-370 replication (PCA/RP-PCA/Kozak/ridge/lasso,
  rolling + expanding OOS)
- `analysis.py` — French-panel estimators, synthetic weak-factor test, OOS
- `RESULTS_370.md`, `LP2020_DESIGN.md` — results vs Table 1; design targets
- `results/` — result tables (in-sample, OOS, spectra, loadings, meta)
