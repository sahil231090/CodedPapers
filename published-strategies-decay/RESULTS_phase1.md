# Tan, "When Do Published Trading Strategies Lose Their Edge?" (SSRN 7753662) — Phase 1 exact replication

Data: OSAP (Chen–Zimmermann) release 2026.10 via
`openassetpricing`, exactly as paper: 212 predictors, `op` LS returns %/month to Dec 2025,
plus `deciles_vw` (179) and `ex_nyse_p20_me` checks. Script `scripts/build_phase1.py`
(cached downloads, ~70s rerun), results `results/phase1_results.json`.

## Exact design pinned (resolves Phase 0 divergence)

Periods by calendar year (paper p.4): pre `y<SampleStart`; in `SampleStart≤y≤SampleEnd`;
**post-sample `SampleEnd<y≤PubYear` (publication year counts as not yet published)**;
post-pub `y>PubYear`. Phase 0 had pub year in post-pub — that, plus pooled means instead
of predictor-FE regression, explains its 51% vs 55% and calendar-FE divergence.
Main spec: predictor FE, dummies pre/ps/pub, SE clustered by month. Scaled version:
returns ÷ predictor in-sample mean, drop 4 with in-mean <0.1%/mo. Month-FE: + month FE,
drop months after Dec 2016. Stacked: cohorts by pub year ≤2009 (165 treated, 28 groups),
controls published >5y later, ±5y window, stack×predictor + stack×month FE, in-sample
dummy allowance; sample-end stacked cohorts ≤2006 (176 treated, 27 groups), controls
still in sample, drop last sample year, pre and post-pub months.

## Table 2 replication (ours vs paper, points/month, t in brackets)

| | Original ours | Original paper | VW deciles ours | VW paper |
|---|---:|---:|---:|---:|
| Predictors | 212 | 212 | 179 | 179 |
| In-sample avg | 0.67 | 0.67 | 0.54 | 0.54 |
| Before sample | −0.26 (−4.1) | −0.26 (−4.1) | −0.25 (−3.3) | −0.25 (−3.3) |
| After sample, before pub | −0.23 (−3.6) | −0.23 (−3.6) | −0.22 (−2.8) | −0.22 (−2.8) |
| After publication | −0.37 (−6.6) | −0.37 (−6.6) | −0.36 (−5.4) | −0.36 (−5.3) |
| Pub beyond sample end | −0.14 (−1.9) | −0.14 (−1.9) | −0.13 (−1.5) | −0.13 (−1.5) |
| …month FE | −0.01 (−0.2) | −0.01 (−0.2) | −0.03 (−0.3) | −0.03 (−0.3) |
| Stacked at publication | −0.05 (−0.6) | −0.05 (−0.5) | −0.03 (−0.3) | −0.03 (−0.3) |
| Stacked at sample end | −0.17 (−2.2) | −0.16 (−1.9) | −0.13 (−1.1) | −0.10 (−0.9) |
| Lower after pub | 183/211 | 183 | 142/179 | 142 |

Essentially exact. Scaled: ps −27% (t=−2.5), pub −55% (t=−6.4), extra −29% (t=−2.6) —
paper 27/55/29, t 2.5/6.4/2.6. Shares of fall before publication: 48% scaled original,
63% points, 95% month-FE points, 32% scaled VW — all match paper text.
Month-FE pub effect CI [−0.13,+0.11], SE 0.062 (two-way 0.065) — paper identical.
First-3-years month-FE −0.09; drop/count pub year ≈0. Stacked SE 0.096 (two-way 0.102),
CI [−0.24,+0.13] — paper −0.05 [−0.24,+0.14], SEs 0.096/0.102 quoted in text.
Other-family controls (per-predictor stacks): −0.08, paper −0.08. Same-family ours
−0.02 over 110 treated vs paper +0.04 over 63 — control construction not fully pinned,
flagged. Vol +11% median, Sharpe 0.68→0.26 — exact. Fig.1: last-10y 0.74, first-2y-after
0.48, last sample year 0.79, first year after 0.41 — exact. Fig.2 event study yearly
SEs 0.15–0.22, no break at publication — matches.
Table 1: pub 1973–2016, 134 top-3 journals, median sample 28y, median gap 4y (IQR 3–6) — exact.

## Checks (secondary, spec partly inferred)

Clear-only 165: ps −0.24, pub −0.42 (same conclusions). Pre-sample post-1963 subset
(52 predictors): pre −0.27 (t=−3.0), paper −0.27 (t=3.1). Copying checks: extra fall
vs in-sample t-stat −0.08/SD points (paper larger-fall 0.12, t=2.7; ours t=−1.5),
scaled −0.09 (paper ~0.00); citations/year +0.15 (paper +0.06, wrong sign both);
top-3 journals +0.02 (paper +0.02); liq-screen scaled extra −17% vs original −29%
(paper: same share, diff 0.6% — not matched, spec gap); sample-length/gap/era
interactions small/insignificant as paper. Sign conventions in paper report fall
magnitudes; ours are signed coefficients.

## Not replicated

Table 3 working-paper dates: hand-collected by author via Crossref (116 predictors,
74/141 papers), not in OSAP or paper appendix. Documented gap; would need Crossref
matching per stated rules (first author + near-identical title, SSRN number dating) —
feasible Phase 2, imperfect. Power/MDE calculations and joint pre-trend test (p=0.31)
not recomputed; event-study coefficients/SEs reproduced.

## Verdict

**Headline replicates essentially exactly** — same data release, estimator and period
convention reproduce Table 2, scaled decay 55%, timing shares 32–95% by measure,
month-FE ≈0 and stacked −0.05 with CIs including McLean–Pontiff. Phase 0 divergence
was purely the pub-year convention + pooled estimator.

## Notebook scope (paper 10)

DATA.md (OSAP fetch, period convention trap), teaching notebook: dummy predictor
example, decay decomposition, calendar-time identification (month-FE vs stacked,
staggered-timing bias), Fig.1/2 + forest plot, final table vs paper, WP-date gap
named. All live-computed (~1–2 min), assertions on Table 2.
