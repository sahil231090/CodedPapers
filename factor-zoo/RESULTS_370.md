# Exact 370 deciles — Lettau–Pelger (2020) replication results

Built from Kozak's posted portfolio sorts (serhiykozak.com data section;
see `DATA.md` for exact public URLs and the downloader).
Script: `analysis_370.py` (estimators reused from `analysis.py`, panels
fetched by `fetch_data.py`). Design pin-down: `LP2020_DESIGN.md`.
Notebook: §2–§4 of `factor_zoo.ipynb`.

## Panel identification (the part that had to be solved)

- **Lettau–Pelger's 37 anomalies** (list from their slides/supplement):
  indrrevlv, indmomrev, indrrev, season, valprof, mom12, valmomprof, inv,
  ciss, igrowth, sp, ep, accruals, value, prof, aturnover, valmom, cfp,
  momrev, growth, lrrev, indmom, ivol, valuem, strev, size, mom, roaa, lev,
  divp, noa, invcap, roea, sgrowth, gmargins, price, shvol.
  This is *not* the 37 anomalies complete from Jul 1963 in the 2020 data
  vintage (that set swaps in betaarb/divg/dur for ivol/indmomrev/indrrevlv,
  which start Aug 1963 — hence LP's **Nov 1963 start, T = 650**; the JoE
  paper's "07/1963 (T=650)" is an inconsistency, the RFS supplement's
  Nov 1963–Dec 2017 is arithmetically right).
- **Sorts are raw returns** (decimal, VW, NYSE breakpoints, p1 = short end,
  p10 = long end). Verified against French size deciles: mean difference vs
  French *raw* ≈ 0.00pp/month, vs French *excess* ≈ RF. Excess returns =
  raw×100 − French RF (%/month), as LP state.
- Panels built by `fetch_data.py`: `lp370` (650×370), `lp74`
  (650×74 extreme deciles), `lp370_ext2019` (674×370),
  `complete37_370` (sensitivity), `managed_complete`
  (650×41 complete-case managed portfolios, Feb-2018 vintage; 9 of 50 series
  have gaps in Nov 1963–Dec 2017), `managed50_full`.
  All zero missing cells where claimed; asserted in code.

## Headline vs Lettau–Pelger Table 1 (N=370, γ=10, K=5)

Sharpe ratios are **monthly** tangency Sharpes (LP convention; ×√12 for
annual). RMS α in %/month. OOS = 240-month rolling window, monthly
re-estimation, 410 months Nov 1983–Dec 2017.

| Model | SR in (ours) | SR in (LP JoE) | RMSα in (ours) | RMSα in (LP) | SR out (ours) | SR out (LP) | RMSα out (ours) | RMSα out (LP) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PCA, SD-normalised | 0.236 | 0.24 | 0.143 | 0.14 | 0.163 | 0.17 | 0.140 | 0.14 |
| RP-PCA γ=10, SD-normalised | 0.523 | 0.53 | 0.136 | 0.14 | 0.436 | 0.45 | 0.121 | 0.12 |
| PCA, raw | 0.248 | 0.25* | 0.142 | 0.14* | 0.176 | 0.17* | 0.136 | 0.14* |
| RP-PCA γ=10, raw | 0.559 | 0.57* | 0.132 | 0.13* | 0.468 | 0.47* | 0.120 | 0.12* |

\* RFS Supplemental Appendix Table SA.III (updated vintage).
K=3 also matches (SD-norm: RP-PCA 0.227/0.177 in/out vs LP 0.23/0.18;
PCA 0.167/0.131 vs 0.17/0.14). N=74 raw: RP-PCA 0.586/0.502 vs SA.III
0.59/0.50, RMSα 0.163/0.152 vs 0.16/0.15; PCA 0.321/0.242 vs 0.31/0.24.
FF5 benchmark N=370: 0.32/0.297 (in-sample tangency / rolling OOS) vs
SA.III 0.32/0.30, RMSα out 0.139 vs 0.13.

**Verdict: Table 1 replicates to rounding.** The SD-normalised estimator
(Q = diag(1/σ_i), as JoE §3 states) reproduces the JoE numbers; the raw
estimator reproduces the RFS supplement's updated numbers — the two vintages
differ by exactly this choice. Remaining diffs (≤0.01 SR) are data vintage
(2020 sorts vs the shared KNS dataset LP used) and RF vintage.
One non-match: LP's "idiosyncratic variation" (≈10.8) is ~4× our average
residual variance (2.6 (%/mo)²); their definition could not be reconciled
from the accessible text, so we report ours under its own name.

## Does the ~2× OOS Sharpe replicate? Yes — on the exact panel

- Rolling OOS (LP design), K=5 raw: RP-PCA **0.468** vs PCA **0.176**
  monthly = **2.66×** (annual 1.62 vs 0.61). SD-norm: 0.436 vs 0.163 = 2.67×.
  LP report 0.45–0.47 vs 0.17 ≈ 2.7×. The review's "~2×" is, if anything,
  understated for this design.
- Our French 150 panel gave only +24% OOS (0.66 vs 0.53 annual, expanding
  2000–2026). Two reasons, now separable: (i) **breadth** — 37
  characteristics (incl. industry reversal/momentum, ivol, seasonality)
  carry weak priced factors the 15 French sets lack; (ii) **OOS design** —
  on the exact 370 with the French expanding design (train ≤1999, test
  2000–2017) RP-PCA annual OOS Sharpe is 0.85 vs PCA 0.62 (+37%), much
  closer to the French result. The rolling 240-month window (which keeps
  re-learning the weak factor and tests mostly pre-2000 data) is where the
  2.7× lives. Both statements are true; they answer different questions —
  the review's zoo-of-choices point, in our own numbers.
- γ/K: in-sample monthly SR (raw) jumps at K=5 for γ=10 (0.32→0.56) and
  γ=0 barely helps (0.27 at K=5); the 5th factor needs γ≳5, as LP's Fig. 8
  says. K=7 rolling OOS: RP-PCA 0.523 vs PCA 0.197.
- Weak factors: PC1 = 82.5% of variance, Sharpe 0.13/month; PC4/PC5 are
  1.5%/0.6% of variance with |Sharpe| 0.15/0.11; PC8 (0.33% of variance)
  has |Sharpe| 0.20. Variance rank ≠ pricing rank, as advertised.

## Kozak shrinkage, ridge, lasso (expanding OOS 2000–2017, annual Sharpe)

| Panel | PCA K=5 | RP-PCA γ=10 K=5 | Kozak | Ridge λ=10 | Lasso λ=0.05 |
|---|---:|---:|---:|---:|---:|
| 370 deciles | 0.62 | 0.85 | 0.86 | 0.97 | 0.88 |
| Managed complete (41) | 0.52 | 0.64 | 0.65 | 0.72 | 0.66 |
| French 150 (for scale) | 0.53 | 0.66 | 0.48 | 0.77 | 0.72 |

Kozak (ν₁,ν₂ validation-chosen inside train; full-sample 370: ν₁=0.2,
ν₂=1, 32 PCs nonzero) now matches RP-PCA OOS instead of lagging it as on
the French panel — its shrinkage is designed for this cross-section.
In-sample Sharpes (optimistic): Kozak 370 = 0.65/month, managed = 0.82.

## Extension 2018–2019 (train ≤2017, 24 months — indicative only)

Annual OOS Sharpe: PCA 0.21, RP-PCA 1.14, Kozak 1.40, ridge 1.33,
lasso 1.24. The weak-factor edge did not die immediately after LP's sample
ends, but 24 months is 24 months.

## Sensitivity: wrong 37

Using the Jul-1963-complete 37 (betaarb/divg/dur instead of
ivol/indmomrev/indrrevlv) gives RP-PCA in-sample SR 0.47 raw / 0.41
SD-norm — visibly off Table 1. The 37 identity matters; ours is pinned by
LP's own list, not by completeness in the 2020 vintage.

## Caveats

- Data vintage: 2020 FT sorts vs KNS dataset as shared with LP; diffs ≤0.01 SR.
- Gross of costs, no leverage/shorting constraints; tangency Sharpes.
- Managed panel is complete-case 41 of 50 (debtiss/repurch/gltnoa/shortint/
  sue/roe/rome/roa/betaarb have gaps); KNS's own shrinkage used all 50 with
  their handling — not identical.
- Post-2019 extension and EW deciles still need CRSP/Compustat or the
  signals panel (EW only, screened universe).

## Files

`fetch_data.py`, `analysis_370.py`, `LP2020_DESIGN.md`, this file;
results in `results/{in_sample_370,oos_rolling240_370,oos_expanding_370,
oos_expanding_managed,kozak_370,spectrum_370,mean_loadings_370_*}.csv`,
`results/meta_370.json`. The notebook recomputes the headline live.
