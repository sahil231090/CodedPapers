# Extension: Tan decay estimator on JKP factors

Question (Sahil, 2026-12-26): run Tan's estimator on the JKP factors for
which a publication date can be found. **Feasible: 142/153 (92.8%)** via
JKP's own `factor_details.xlsx` (`cite` year + `in-sample period`); the 11
uncited lagged-denominator/change variants are excluded, listed in
`results/jkp_mapping_audit.csv`. Script `scripts/build_jkp_extension.py`
(public fetch, cached), results `results/jkp_extension_results.json`.

## Headline (142 matched, %/month, predictor FE, month-clustered)

| | JKP | OSAP/Tan |
|---|---:|---:|
| In-sample mean | 0.45 | 0.67 |
| Before sample | −0.28 (t=−4.5) | −0.26 |
| After sample, before pub | −0.03 (t=−0.7) | −0.23 |
| After publication | −0.17 (t=−2.9) | −0.37 |
| Scaled post-sample | +1% | −27% |
| Scaled post-publication | **−35%** | **−55%** |
| Extra fall at pub (pub−ps) | −0.14 | −0.14 |
| Month-FE extra fall | −0.06 [−0.14,+0.02] | −0.01 [−0.13,+0.11] |
| Stacked at publication | −0.07 (se 0.09, 106 treated) | −0.05 (se 0.10) |
| Stacked at sample end | +0.07 (se 0.09) | −0.17 |
| Lower after pub | 101/142 | 183/211 |

Sensitivities: pub≤2016 (133) scaled −32%, month-FE −0.07; positive
in-sample mean (126) points −0.22; from-1963 scaled −33%. Unchanged.

## Verdict

Qualitative story survives (decay −35% scaled, pre-sample far lower,
publication-timed effect small/insignificant under calendar controls in
both libraries). Timing decomposition does not: no measurable fall
between sample end and publication on JKP, so "most decay before
publication" is OSAP-construction-specific. Likely drivers: standardised
JKP construction vs original-paper portfolios, catalogue sample windows
smearing the post-sample break, 2023 survivor/sign selection. See
notebook for teaching version and named non-comparabilities.
