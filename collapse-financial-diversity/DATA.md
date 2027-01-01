# Data — Collapse of Financial Diversity replication

Everything is public and downloaded by script; no private data, no
keys. `python3 fetch_data.py` fills `data/` (cached on re-runs,
`--force` to refresh), then `python3 analysis.py`, `python3 figures.py`,
`python3 test_metrics.py`, `python3 build_notebook.py`. The notebook
downloads the same two files itself, so it also runs standalone in
Colab.

## Sources

1. **Ken French Data Library, 49 Industry Portfolios, daily**
   (`49_Industry_Portfolios_Daily_CSV.zip` from
   mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/).
   The zip's CSV contains several stacked blocks; we parse the first
   ("Average Value Weighted Returns -- Daily") for the headline and
   the equal-weighted block only for the identification grid. Returns
   are in **percent**. Missing values are coded −99.99/−999 (none in
   2007–2026). Industry portfolios are CRSP-based, value-weighted
   within industry, reconstituted annually; they are not directly
   tradable and embed the usual French-library construction rules.
   At build time (2027-01-01) the file ran 1926-07-01 to 2026-10-30
   (French publication lag ≈2 months).
2. **FRED VIXCLS** (Cboe VIX daily close) via the public
   `fredgraph.csv?id=VIXCLS` endpoint; "." missings coerced to NaN.
   At build time it ran to 2026-12-30. VIX is a Cboe index; cite
   FRED/Cboe on reuse.

## Identified sample (the paper does not state it)

Grid search over weighting (VW/EW), transform (raw/log/winsorised
0.5–99.5%), window (59/60/61 days) and start/end years (2004–2012 ×
2020–2026), scored against every reported moment (n, means, sds,
min/max), gives a unique winner, also matching the author's public
repo (github.com/wangsanataclayton-debug/Metric-decay, cited in the
paper's acknowledgments; used here as a sourced specification,
implemented independently):

- average **value-weighted** returns, **raw percent** (correlation is
  scale-invariant; log/winsorised are measurably worse);
- return sample **2007-01-01 to 2024-12-31**, 60-trading-day windows,
  step 1, **warm-up inside the sample** → 4,471 windows ending
  2007-03-29 to 2024-12-31;
- per window: mean/median/sd of the 1,176 pairwise correlations,
  PC1 share, entropy effective rank exp(−Σ p log p), participation
  ratio (Σλ)²/Σλ², all from the correlation matrix. Industries with
  any missing day in a window would be dropped (never binds here).
- Extension: same construction, returns 2007 to latest French date
  (4,930 windows to 2026-10-30 at build time).

Residual differences vs the paper (≤0.0003 on correlations, ≤0.01 on
effective rank) are consistent with French-library vintage revisions
between the author's download and ours.

## Traps found in the paper vs the author's code

- Paper §4.1 says WRDS and a figure spec says 2000–2024; the code
  uses the public French file, 2007–2024.
- "avg_abs_corr median 0.594865" is the **mean of median_corr**; the
  median of avg_abs_corr is 0.585. `corr_dispersion` is the population
  sd of the pairwise correlations.
- Lead–lag: text defines Corr(eff_rank(t+τ), VIX(t)) with minimum at
  τ=−10; the code computes the mirror image. The minimum is at
  eff_rank **10 days after** VIX under the text's own definition.
- Nulls: one fixed window (2019-01-02..2019-03-29, 61 days), statistic
  = that block's mean |corr|, 20 draws in the paper (we use 500).
  Volatility-only = independent Gaussian with column vols preserved;
  time-shift = independent circular shifts of 1–20 days per column.
- Prediction: "vol only" = PC1 share → VIX(t+5); "vol+corr" adds
  avg_abs_corr; "vol+dim" adds both avg_abs_corr and eff_rank;
  "vol+ΔVIX" is eff_rank+avg_abs_corr → ΔVIX(t+1). Expanding window,
  min train 100, R² against the OOS mean. No volatility series and no
  lagged VIX appear anywhere in the author's specification.
- Events: author primary dates (quant 2007-08-06, flash 2010-05-06,
  Volmageddon 2018-02-05, COVID 2020-03-16, meme 2021-01-27);
  "before" = offset −30 trading days for all five, "after" = offset 0
  (COVID/Volmageddon/meme) or +30 (flash/quant).
- FI-2010 and synthetic persistence/Ollivier–Ricci numbers are
  labelled illustrative in the paper (with a disclosed
  StandardScaler/MinMax mismatch) and are not replicated here.

## Schemas of results/

`rolling_dependence_2007_latest.csv` (window-end date, the seven
metrics, VIX), `summary_vs_paper.csv`, `identification_grid.csv`
(all scored candidates), `events.csv` (offset −30..+30 paths),
`leadlag_paper_sample.csv` / `leadlag_extension.csv` (both sign
conventions), `null_models.csv`, `oos_vix.csv` (author spec + labelled
ours), `ach_grid.csv` (analytic + simulated), `yearly_extension.csv`,
`diversification_by_effrank_tercile.csv`, `tradability.csv` +
`tradability_curves.csv`, `meta.json` (data vintages/counts).

## Extension data: JKP factors (ours)

Jensen, Kelly & Pedersen (2023) via jkpfactors.com (CC BY-NC,
attribution; raw data not redistributed, `data/` gitignored):
`[usa]_[all_factors]_[daily]_[ew].zip` (153 US EW long-short factors,
daily; complete 2007–2025, latest 2025-12-31 at build),
`[usa]_[all_themes]_[daily]_[ew].zip` (13 themes), monthly all-factors
for the 60-month robustness. Long format name/date/ret, decimals,
signs as published (direction-adjusted). `jkp_extension.py` downloads
and caches panels/rolling metrics; outputs `results/jkp_*.csv`,
`figures/jkp_geometry.png`. N=153 > T=60 singularity caveat in
RESULTS.md.
