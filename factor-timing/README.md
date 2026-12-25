# Factor Timing Portfolio Construction Based on Economic Similarity

Replication of Angelos Fotopoulos (SSRN 7798779, December 2026).

**Question.** Can you time the Fama–French five factors plus Momentum by
asking "what did factors do after months whose macro state looked like
today's?" — and choosing, each month, how narrow that historical
neighbourhood should be?

**Method in one paragraph.** Seven macro state variables (equity level,
yield slope, oil, copper, T-bill, volatility, stock–bond correlation),
12-month changes, rolling z-scores. For each candidate percentile
p = 10…100, take the p% of historical months closest in Euclidean state
distance (last 36 months excluded). A dynamic scan picks the smallest p
whose next-month return distribution is still compatible with last month's
realised return (directional membership p-value > α = 0.20), carries that
p one month forward, and takes a ±1/0 position only if a Wilcoxon
(non-parametric) or t-test (Normal) gate rejects at α = 0.20.
Gross-normalised weights; long-only clips negatives; 20bp drift-adjusted
costs for net returns.

**Verdict: headline replicates.** Non-parametric long-short, gross,
Jan 1985–Sep 2025: cumulative **961% / Sharpe 0.96** vs paper **1157% /
1.03**; long-only 1071% vs 1234%; net of 20bp 645% vs 809%. Timing beats
the equal-weight benchmark (376%/0.95 vs paper 378%/0.95) on cumulative
return and Sharpe gross in all four evaluation periods, and on net
cumulative in all four, long-short and long-only — the paper's claims.
Magnitudes are ~80–85% of the paper full-sample and weaker from 2005
(103% vs 190%). Static-percentile variants run stronger than the paper,
Normal weaker — state-series reconstruction differences (FRED/OECD equity
splice instead of Yahoo ^GSPC, bond-return duration, vol proxy) move the
selections. α is fragile: α = 0.10 collapses cumulative return to 440%.
The paper's "Average" strategy could not be pinned down and is flagged
unresolved rather than replicated.

## Files

- [factor_timing.ipynb](factor_timing.ipynb) — executed teaching notebook:
  intuition, dummy example, state construction, worked scan for one month,
  all strategies, sensitivity, final table vs paper.
- Rendered HTML:
  [factor_timing.html](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/factor-timing/factor_timing.html)
- [DATA.md](DATA.md) — public-fetch recipe (French FF5+Momentum, FRED state
  variables, no Yahoo), construction, traps, licensing.
- [RESULTS_exact.md](RESULTS_exact.md) — full exact-redo write-up.
- `scripts/build_exact.py` — standalone public-fetch build.
- `results/performance.csv` — derived performance table.

Attribution: Fotopoulos (SSRN 7798779); Kenneth French data library; FRED
(Federal Reserve Bank of St. Louis). Research replication, not investment
advice.

## Extension: timing JKP factors

- [factor_timing_jkp.ipynb](factor_timing_jkp.ipynb) — same scan applied to
  the 153 JKP equal-weighted US characteristic factors. Timing raises
  cumulative return (non-parametric LS gross 668% vs EW 496%; net 519% vs
  490%) but lowers Sharpe (1.02 vs 1.23 gross; 0.92 vs 1.22 net), because
  gross-normalisation concentrates an already-diversified benchmark
  (vol 5.0% vs 3.6%). Per-factor Sharpe improves for only ~14% of factors;
  Intangibles is the one cluster with a material Sharpe gain. Rendered:
  [factor_timing_jkp.html](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/factor-timing/factor_timing_jkp.html)
- Static-percentile follow-up (same notebook, §8): fixed p, no gate.
  Static p=40 LS 505% / Sharpe 1.09 gross (475% / 1.06 net), LO 729% /
  1.20 gross — still below EW Sharpe 1.23, and no grid point
  (p = 10/20/40/60/100) beats it full-sample. Turnover is far lower
  (0.04/month vs 0.22 for the scan) and per-factor Sharpe improves for
  23% of factors vs 14%. The FF static p=40 Sharpe gain (1.10 vs EW 0.95)
  does not generalise to the broad factor set.
- `scripts/build_jkp.py`, `scripts/build_jkp_static.py` — standalone
  public-fetch builds (JKP + FRED).
- `results/performance_jkp.csv`, `results/per_factor_jkp.csv`,
  `results/cluster_jkp.csv`, `results/sensitivity_jkp.csv`,
  `results/performance_jkp_static.csv` — derived tables.
