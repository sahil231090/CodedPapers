# The Hidden Sharpe Ratio — estimator replicated, empirics as labelled analogue

Replication of Mikhail Chernov, Bryan Kelly, Semyon Malamud & Johannes
Schwab, *The Hidden Sharpe Ratio* (October 2026, SSRN 7679420).

The paper estimates the maximal Sharpe ratio $\sqrt{12\,\mu'\Sigma^{-1}\mu}$
directly — ridge-debiased GRS statistic, tight lower/upper bounds, pivotal
CLT — instead of constructing the efficient portfolio, and finds ≈ **7.34**
annualised for U.S. equities, **5.05** excluding microcaps, far above
portfolio-based benchmarks of 1.0–4.0. Ridge Markowitz portfolios provably
fall short by a non-vanishing multiplicative factor.

**Analogue framing.** The exact headline needs 5,000 ReLU random-feature
managed portfolios from the WRDS stock-level JKP panel. Here the
**estimator is replicated exactly** (independent implementation, validated
against the authors' MIT code to ~1e-9 and in Appendix M simulation), and
the empirics run on free sorted-portfolio panels (JKP factors/terciles,
OSAP deciles/liquidity-screened ex-micro) as labelled analogues.

Headline analogue results (1963–2025): ex-micro LB **4.96** vs paper 5.05;
mega **2.04** vs 2.10; micro 5.00 vs 7.59 (monotone size gradient,
compression toward micro); all-stock analogue 6.16 vs 7.34. Nonlinear and
post-2004 increments are mostly span ($P$) effects under $P$-matching —
consistent with the paper's own mechanism. $Z^{*'}=1.72$ vs paper ~1.8 at
matched complexity; ridge OOS Sharpe 2.7–3.9 vs bounds 5.0–6.5. Bonds not
replicated (TRACE/WRDS).

## Files

- [hidden_sharpe_ratio.ipynb](hidden_sharpe_ratio.ipynb) — executed
  teaching notebook: intuition, estimator step by step, dummy example with
  known truth, simulation, analogue panels, size gradient, span and
  $P$-confound lessons, final comparison table.
- Rendered HTML:
  [hidden_sharpe_ratio.html](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/hidden-sharpe-ratio/hidden_sharpe_ratio.html)
- [DATA.md](DATA.md) — public-fetch recipe (JKP CC BY-NC, OSAP CC BY,
  French), build rules, traps, licensing.
- [RESULTS_phase1.md](RESULTS_phase1.md) /
  [RESULTS_phase2.md](RESULTS_phase2.md) — full result write-ups.
- `scripts/` — independent estimator, panel build, simulation, Phase 2.
- `results/` — derived tables (oracle validation, panels, simulation
  summary, Phase 2), loaded by the notebook where recomputation is heavy.

Attribution: authors' code `DjoFE2021/HiddenSharpeRatio` (MIT) used as
validation oracle only. Data: Jensen–Kelly–Pedersen Global Factor Data
(CC BY-NC 4.0), Chen–Zimmermann Open Source Asset Pricing (CC BY 4.0),
Kenneth French data library. Research replication, not investment advice;
Sharpe ratios gross of costs, as in the paper.
