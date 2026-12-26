# When Do Published Trading Strategies Lose Their Edge?

Replication of Tan (SSRN 7753662, December 2026).

**Question.** McLean & Pontiff (2016) showed published anomaly returns fall
after publication. But *when* does the edge actually go — at publication,
when arbitrageurs learn about it, or earlier, as soon as the original
sample ends?

**Method in one paragraph.** Take the 212 predictors in the
Chen–Zimmermann Open Source Asset Pricing (OSAP) library. Each predictor
has an original sample window and a publication year, which split its
monthly long-short returns into four periods: before sample, in sample,
after sample but before publication, and after publication. A
predictor-fixed-effects regression on period dummies (SEs clustered by
month) measures the fall in each window; month fixed effects and stacked
event-study designs then ask whether any of the fall is specifically
timed to publication once calendar time is held fixed.

**Verdict: headline replicates essentially exactly.** Same OSAP release
(2026.10), same estimator: in-sample average 0.67%/month; before sample
−0.26, after sample/before publication −0.23, after publication −0.37
points/month — identical to the paper to two decimals, t-statistics
included. Scaled decay after publication is **−55%**, and by the paper's
measures 32–95% of the fall happens *before* publication. Once calendar
time is controlled (month FE), the extra fall at publication is −0.01
[−0.13, +0.11]; the stacked event study gives −0.05 [−0.24, +0.13] —
both identical to the paper, and both consistent with a much smaller
publication effect than the raw −55% suggests. The break is at sample
end, not at publication.

**Named gap.** The paper's Table 3 uses hand-collected working-paper
dates (116 predictors, via Crossref) that are not in OSAP or the paper's
appendix; that table is documented, not replicated. Same-family stacked
controls and one liquidity-screen check are not fully pinned; see
[RESULTS_phase1.md](RESULTS_phase1.md).

## Files

- [published_strategies_decay.ipynb](published_strategies_decay.ipynb) —
  executed teaching notebook: dummy predictor, period convention,
  decay decomposition, calendar-time identification (month FE vs
  stacked, staggered-timing bias), figures, final table vs paper.
- Rendered HTML:
  [published_strategies_decay.html](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/published-strategies-decay/published_strategies_decay.html)
- [published_strategies_decay_jkp.ipynb](published_strategies_decay_jkp.ipynb) —
  extension notebook: same estimator on 142/153 JKP factors with
  publication dates from JKP's `factor_details.xlsx`. Decay −35% scaled
  (vs OSAP −55%), no fall between sample end and publication, month-FE
  −0.06 / stacked −0.07. Rendered HTML:
  [published_strategies_decay_jkp.html](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/published-strategies-decay/published_strategies_decay_jkp.html)
- [DATA.md](DATA.md) — public-fetch recipe (OSAP via `openassetpricing`;
  JKP extension section), construction, traps, licensing.
- [RESULTS_jkp.md](RESULTS_jkp.md) — JKP extension write-up;
  `scripts/build_jkp_extension.py`, `results/jkp_*` derived tables.
- [RESULTS_phase1.md](RESULTS_phase1.md) — full replication write-up.
- `scripts/build_phase1.py` — standalone public-fetch build.
- `results/table2_summary.csv`, `results/fig1_event_sample_end.csv` —
  derived tables.

Attribution: Tan (SSRN 7753662); Chen & Zimmermann Open Source Asset
Pricing. Research replication, not investment advice.
