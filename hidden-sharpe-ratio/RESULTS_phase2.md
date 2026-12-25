# Hidden Sharpe Ratio — Phase 2 results (analogue replication)

Paper: Chernov, Kelly, Malamud & Schwab, "The Hidden Sharpe Ratio" (Oct 2026).
Phase 1 estimator/panels reused unchanged. **Analogue framing throughout:**
test assets are free sorted portfolios (JKP size-group LS factors, JKP
terciles, OSAP deciles/LS), not the paper's 5,000 ReLU random-feature managed
portfolios from the WRDS stock-level panel. Levels are not the paper's
numbers; gradients, increments and mechanisms are the replication targets.
Bonds skipped (TRACE/WRDS), as in Phase 1.

## 1. Size groups — gradient reproduced, levels compressed

JKP size-group LS factor files (153 factors × mega/large/small/micro,
downloaded from data.jkpfactors.com, CC BY-NC), matched set of 138 factors
complete in every group, full sample 1963–2025:

| Group | Analogue LB | 97.5% CI | Paper LB | Paper CI |
|---|---|---|---|---|
| mega | 2.04 | [1.68, 2.36] | 2.10 | [1.65, 2.75] |
| large | 2.62 | [2.25, 2.93] | 3.57 | [2.68, 4.17] |
| small | 3.37 | [2.99, 3.70] | 4.88 | [4.03, 5.49] |
| micro | 5.00 | [4.58, 5.39] | 7.59 | [6.75, 8.23] |
| all (JKP LS) | 5.05 | [4.62, 5.44] | 7.34 | [6.45, 8.01] |
| ex-micro cols (mega+large+small stacked, P=414) | 3.69 | [3.08, 4.15] | 5.05 | [4.26, 5.62] |

Monotone micro→mega gradient exactly as the paper, mega essentially exact
(2.04 vs 2.10), compression growing toward micro — consistent with LS sort
portfolios spanning less of the small-eigenvalue frontier than random
features, and with micro-cap span being where random features add most.
The stacked ex-micro column panel is a span analogue only (not a stock
universe); the Phase 1 OSAP liq20 ex-micro LB 4.96 remains the closer
ex-micro analogue. Last-240m size LBs: mega 2.40, large 1.52, small 2.21,
micro 4.12 (gradient preserved except mega/large swap, wide CIs).
Rolling T=240 median LB: mega 2.71, large 3.84, small 5.37, micro 7.90;
post-2004 median roughly 35–45% below pre-2005 for large/small/micro,
mega nearly flat (2.78 → 2.61) — mirroring the paper's "decline after
2004 except mega". Corner share 62% (mega) to 86% (small), vs paper
30% (mega) to 97% (all/ex-micro): same ordering, higher floor at our
lower c.

## 2. Linear vs sort-nonlinear — increment is span (P), not nonlinearity per asset

Matched characteristics, full sample 1963–2025:

| Panel | P | c | LB | CI |
|---|---|---|---|---|
| JKP LS (linear-ish) | 138 | 0.18 | 5.05 | [4.62, 5.44] |
| JKP terciles (sort-nonlinear) | 412 | 0.54 | 6.46 | [5.74, 7.02] |
| OSAP LS (linear-ish) | 89 | 0.12 | 3.85 | [3.49, 4.18] |
| OSAP deciles (sort-nonlinear) | 890 | 1.18 | 5.52 | [4.84, 5.84] |

Sort-nonlinear panels dominate by +1.41 (JKP) / +1.67 (OSAP), qualitatively
the paper's nonlinear dominance. **But P-matched subsamples reverse it:**
50 random draws of 138 tercile columns give median LB 4.97 (< LS 5.05);
89 decile columns give 3.01 (< LS 3.85). The increment is entirely more
test assets spanning more eigendirections — which is also the paper's own
mechanism (132 linear portfolios span ≤132 directions; P=5,000 random
features open the small-eigenvalue span) — not evidence that sort
nonlinearity per asset beats linear weights. Level (non-LS) sort portfolios
carry common/market variation that dilutes per-asset Sharpe span.
Expanding-window real-time version (1980–2025, characteristics admitted by
publication year): nonlinear LB above linear at every date both exist,
gap ~1.4–1.5 by 2025 (OSAP 6.16 vs 4.79; JKP 6.38 vs 4.90), CIs disjoint
in later years. Early years have small P (complete-case + known-by-t), so
levels before ~2000 are not comparable to the paper's Fig. 5.

## 3. Post-2004 characteristics — mostly P, modest residual vintage gain

Real-time expanding window, frozen-2004 characteristic set vs all-known-by-t
(OSAP SignalDoc years; JKP factor-details citation years; all 179 OSAP
signals and 153 JKP factors dated; 65 OSAP / 57 JKP known by 2004):

| Panel | 2004 LB (P) | 2025 frozen LB (P) | 2025 realtime LB (P) |
|---|---|---|---|
| OSAP deciles | 6.76 (386) | 4.67 (382) | 6.16 (975) |
| JKP terciles | 6.68 (165) | 4.96 (165) | 6.38 (391) |

Unmatched, post-2004 characteristics appear to add +1.49/+1.42 — but in the
analogue P grows with the characteristic set, whereas the paper holds
P=5,000 fixed and only widens the characteristic dimension d. **P-matched**
(30 random realtime column draws at frozen P): 2025 median LB 5.09 vs
frozen 4.67 (OSAP), 5.18 vs 4.96 (JKP); 2010: 6.23 vs 5.58, 6.28 vs 6.00.
So ~70% of the apparent increment is span/P, leaving a modest residual
vintage gain of ~0.2–0.4 annualised — broadly consistent with the paper's
"post-2004 characteristics add little", not exactly zero in the analogue.
Frozen-set LB also falls after 2004 in both panels (6.76→4.67, 6.68→4.96),
the anomaly-decay backdrop to the paper's Fig. 5 overlap test. Note the
analogue cannot run the paper's exact test (fixed P, widening d, RF span);
that needs the stock-level panel.

## 4. Z*' decomposition, eigenvalues above a*, ridge OOS

Z*'(z_min), ridge ceiling LB/√Z*', a*/λ̄ and #{λ>a*} (smallest-z row):

| Panel | sample | c | LB | Z*' | ceiling | a*/λ̄ | #{λ>a*} | corner |
|---|---|---|---|---|---|---|---|---|
| JKP factors | full | 0.18 | 5.05 | 1.22 | 4.57 | ~0 | 138/138 | no |
| JKP terciles | full | 0.54 | 6.46 | 1.80 | 4.82 | 0.002 | 232/412 | yes |
| OSAP deciles | full | 1.29 | 6.16 | 4.51 | 2.90 | 0.002 | 644/975 | no |
| OSAP liq20 | full | 0.93 | 4.96 | 4.36 | 2.38 | 0.006 | 385/700 | yes |
| OSAP deciles | last 240m | 6.35 | 5.27 | 1.72 | 4.01 | 0.153 | 121/240 | no |
| OSAP liq20 | last 240m | 4.70 | 4.56 | 1.92 | 3.29 | 0.037 | 186/240 | yes |
| JKP terciles | last 240m | 1.90 | 5.01 | 2.88 | 2.95 | 0.011 | 85/240 | yes |
| Paper all | full | 6.6 | 7.34 | ~1.8 | ~5.5 | — | 50–180/240 rolling | 97% |

At analogue full-sample c (0.2–1.3) Z*' is either spectrum-free (≈1/(1−c)
for the LS panels, identical 1.22 across size groups) or inflated by the
c/(c−1) floor near c≈1 (OSAP full) — not comparable to the paper's 1.8 at
c=6.6. At comparable c (OSAP deciles last 240m, c=6.35) Z*'=1.72 vs paper
~1.8, ceiling 4.01, #{λ>a*}=121 inside the paper's 50–180 rolling range,
a*/λ̄=0.15. That is the cleanest like-for-like decomposition match.

Ridge Markowitz OOS (expanding train from 1963, annual refit, hold 12m,
OOS 1983–2025, 516 months, complete-case panel fixed — selection caveat):
annualised OOS Sharpe rises with z in every panel; at z_rel=1e-4:
JKP factors 2.71, terciles 2.70, OSAP deciles 2.99, liq20 1.68; at
z_rel=0.1 (ex-post best, labelled as such): 3.25 / 3.55 / 3.87 / 2.52.
All far below full-sample LBs (5.05/6.46/6.16/4.96) — the paper's
non-vanishing ridge shortfall in analogue form. Comparisons to the
full-sample ceiling are indicative only (OOS span, train c and z differ);
at matched z_rel=1e-4 OOS sits below/at ceiling except OSAP deciles
(2.99 vs 2.90, within noise of a different sample).

## Files
- `scripts/phase2_download.py` (JKP size files, cached), `scripts/phase2.py`
  (size/linear/expanding/decomp/ridge, section-cached), 
  `scripts/phase2_matched.py` (P-matched draws), `scripts/phase2_figures.py`
- `results/phase2_{size,linear,expanding,decomp,ridge,matched}.csv`
- `figures/phase2_{size_gradient,expanding,ridge_oos}.png` (fonts ≥13, checked)

## Phase 3 notebook scope
DATA.md split (public fetch: JKP factors/terciles/size files CC BY-NC,
OSAP deciles/liq20/SignalDoc CC BY, French RF; no raw redistribution beyond
licences) + analytics notebook: teaching layer (effective shrinkage,
series recovery, subdiagonality/corner honesty, span-vs-nonlinearity and
P-confound lessons from Phase 2), simulation dummy example, analogue
panels, size gradient, expanding real-time, Z*' at matched c, ridge OOS,
final comparison table with non-comparabilities named. Bonds and exact
7.4/5.0 remain out of scope (WRDS/TRACE).
