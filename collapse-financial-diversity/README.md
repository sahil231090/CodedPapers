# The Collapse of Financial Diversity — Wangsanata (SSRN 7821560)

Author's public code: [github.com/wangsanataclayton-debug/Metric-decay](https://github.com/wangsanataclayton-debug/Metric-decay) — used as sourced specification for sample identification, implemented independently here, credited in DATA.md.

**Verdict first.** The paper's industry-panel numbers replicate
essentially exactly once its unstated sample is identified — average
value-weighted 49-industry returns, raw percent, 2007–2024, 4,471
overlapping 60-day windows: mean |correlation| 0.570 (paper 0.570),
PC1 share 0.600 (0.600), entropy effective rank 7.17 of 49 (7.16),
participation ratio 3.01 (3.00). Events, the −0.561 VIX lead–lag
minimum, the nulls (0.514 vs 0.102/0.117) and the out-of-sample VIX
R² values (0.2693 → 0.2669) all reproduce. But three labels in the
paper do not match the author's own public code
(github.com/wangsanataclayton-debug/Metric-decay): the predictive
"volatility baseline" is PC1 share, not volatility; the null
"correlation of interest" is one 2019 window's mean |correlation|,
and both nulls only reject independence (0.102 is the analytic
E|sample corr| of independent series); and the lead–lag sign in the
text is mirrored — effective rank is most negatively correlated with
VIX **10 days after** the VIX reading, so geometry lags volatility,
mechanically, through the 60-day window. With lagged VIX as the
baseline, OOS R² is 0.76 and topology still adds nothing. The paper's
own negative predictive conclusion survives its mislabelling.

**Extension (ours, to Oct 2026).** The collapse is reversing. Yearly
mean |corr| / effective rank: 2017 0.360/13.1, 2020 0.605/6.4,
2022 0.586/6.0, 2024 0.399/11.3, 2025 0.421/10.8, **2026 (through
Oct) 0.310/13.6** — about twice the paper-sample average diversity.
A causal rule halving equal-weight industry exposure when correlation
is in its top expanding quintile lifts Sharpe 0.83 → 0.90 net of
5bp/unit turnover (max drawdown −38% → −26%), but only marginally
beats halving on realised volatility alone (0.88), the rule was chosen
ex post, and industry portfolios are not directly tradable.
Descriptive geometry, not a strategy.

**JKP extension (ours).** Same geometry on 153 JKP US long-short
factors (daily, 60d, 2007–2024): mean |corr| 0.362 vs industries
0.570, signed mean corr 0.065 vs 0.566, PC1 0.366, effective rank
10.7 (N=153>T=60 singularity caveat; 252d eff rank 14.0, themes
5.6/13). Factor diversity collapses in 2021–22 (eff rank ~6.1), not
2020, and does not share the 2025–26 industry diversification surge
(2025 eff rank 10.1). Correlation-state de-risking hurts Sharpe here
(0.72 vs 0.81 buy-hold; vol rule 0.85). FI-2010 persistence/curvature
and the synthetic persistence grid are illustrative in the paper and
are not replicated here.

- Notebook: [collapse_financial_diversity.ipynb](collapse_financial_diversity.ipynb)
  ([Colab](https://colab.research.google.com/drive/1HpMwylhQQ2_XWBluBqxK8ZCRxft4QrB7),
  self-contained: downloads French + FRED data itself; executed
  locally, 0 errors, Colab Run-all unconfirmed; rendered
  [HTML](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/collapse-financial-diversity/collapse_financial_diversity.html))
- Data recipe: DATA.md; numbers in RESULTS.md and results/;
  figures/ from figures.py
- Code: fetch_data.py, analysis.py, figures.py, test_metrics.py,
  jkp_extension.py, build_notebook.py
