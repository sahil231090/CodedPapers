# Results — What Triggers Stock Market Jumps? (US replication)

Authors' posted WSJ codings (1,179 US jumps, 1900–2022; none in 2023) +
French daily market returns 1926–2023 for return-based regressions
(paper: CRSP 1900–2023). Independent analysis code in `analysis.py`;
full numbers in `results/`.

| Quantity | Ours | Paper |
|---|---|---|
| US jumps ≥2.5% | 1,179 (377 since 1980) | 1,179 (377) |
| Table 1 US shares 1900–2023 & 1980–2023, max abs diff | 0.005pp | exact |
| Macro / corporate / monetary / gov-spending shares | 23.6 / 11.2 / 7.7 / 6.5% | 23.58 / 11.21 / 7.65 / 6.53% |
| Unknown share, full / since 1980 | 17.4% / 10.5% | 17.42% / 10.54% |
| Policy share of US jumps | 36.2% | >36% |
| MP+GS up/down weighted ratio | 2.34 | 2.3 |
| Sovereign-military up/down ratio | 0.55 | 0.5 |
| 2020 jumps; 2012–19 jumps/year | 36; 2.88 | 36; 2.9 |
| Jump days share of days / abs variation / sq variation (1926+) | 3.8% / 19.8% / 51.0% | 3.5% / ~20% / ~50% (1900+) |
| Put slope (cum66 neg part), jump days | −0.243 (se 0.136) | −0.291 (0.127) |
| Put slope, all days | −0.161 (se 0.030) | −0.142 (0.025) |
| Clarity regression MP / GS / SovMil / OtherPol / Unknown | 0.40 / 0.15 / 0.65 / 0.02 / −1.82, R² 0.49 | 0.39 / 0.14 / 0.67 / 0.00 / −1.83, R² 0.50 |
| Clarity trend | +1.10 SD/century linear; decade means −0.85 (1900s) → +0.76 (2010s) | ~+1.5 SD 1920s→2010s |
| Table 6 clarity → post-jump 5d vol, col 1 / col 3 | −6.18 (1.82) / −2.64 (1.51) | −4.34 (1.57) / −1.75 (1.29) |
| Fig 9 horizon-10 MP − Other vol effect | −1.70 | −2.17 |

MP+GS share by jump return bin rises from 5.6% (≤−5%) to 35.4% (>+5%),
matching paper Figure 7's pattern.

## Verdict

The US findings replicate — exactly where they depend only on the posted
codings, closely where French 1926+ returns stand in for CRSP 1900+.
Jumps are mostly identifiable news (macro first, policy in aggregate
largest), unknown attributions fell from 17% to 11% since 1980, monetary +
government-spending news jumps up (2.3×) especially after crashes (the
policy put), and monetary/clarity jumps foreshadow calmer markets.
Descriptive measurement of perceived causes, not a tradable signal:
attributions are next-day newspaper accounts.

Not replicated: 18 non-US markets (incl. 38% US-news share), bond jumps,
Table 5 intraday concentration, Table 6 firm-level dispersion — codings /
data not posted or paywalled. See DATA.md.

## Extension 2023+ (our codings from WSJ archive headlines, labelled)

14 US jumps ≥2.5% from 2023 to 2026-10-30 (French returns; none in 2023,
3 in 2024, 8 in 2025, 3 in 2026; 17 near-jumps at 2–2.5%), coded
single-coder from WSJ archive-page headlines for jump day + next day
(68 archive dates, 7,496 headlines, median 120/day; collected locally
by the repo owner, not redistributed — see DATA.md). Validation on 21
known 2019–2022 jumps coded the same way (authors' shares not used):
primary match **57%** (12/21), share overlap **0.57**, up from 43%/0.42
for an earlier CNBC/squawk-headline version. Our policy share overshoots
in validation (52% vs authors 37%) and unknown undershoots (4% vs 13%),
so levels are indicative; the CNBC version gives the same trade-policy
share (42.9%) and policy 69.6% vs 71.4% here.

| Share of jumps | 1980–2022 authors | 2010s authors | 2023+ ours (n=14) |
|---|---|---|---|
| Trade Policy | 1.4% | 8.7% | **42.9%** |
| Macro | 34.7% | 53.4% | 19.6% |
| Sovereign-military | 3.0% | 0.0% | 10.7% |
| Monetary | 11.9% | 8.9% | 7.1% |
| Elections | 1.5% | 0.0% | 5.4% |
| Corporate | 14.5% | 3.6% | 5.4% |
| Unknown | 10.5% | 5.6% | 0.0% |
| Policy aggregate | 30.2% | 32.1% | **71.4%** |
| Monetary+gov-spending | 19.6% | 19.3% | 8.9% |

The 2025 tariff sequence dominates: 8 of 14 jumps are trade-policy
primary (Apr 2025 crash/pause/rebound, Oct 2025 China tariff threat),
plus the Nov 2024 election jump, Dec 2024 Fed jump, Aug 2024
carry-unwind/macro jump, two 2026 Iran-war sovmil jumps (war-ending
hopes, ceasefire) and a Jun 2026 chip-stock corporate selloff on a
strong jobs report. Policy weight splits evenly (5.0 up vs 5.0 down) —
the MP+GS up-skew does not carry to trade-policy jumps, which jump both
ways. Unknown 0% reflects single-coder attribution with a clear
headline for every jump, not necessarily higher true clarity; ease/
confidence means 2.79/2.79 vs authors' 2010s 2.63/2.59. Small n: one
jump is 7pp of share. Full codings: results/extension_codings_2023plus.csv.
