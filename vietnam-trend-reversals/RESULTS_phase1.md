# Phase 1 results — Vietnam trend reversals (Luu & Pham Ngo, SSRN 7760838)

Built 2026-12-24. Independent implementation from the paper; author seeds (VN30 PIT changes, bank spells, limit/tick
schedules) read as data from their MIT replication package
(GitHub `HungLuuSB/vn-trend-reversals`, Zenodo doi:10.5281/zenodo.24589608) —
no author code was executed. Prices: CafeF bulk raw+adjusted, exact
20 Nov 2026 vintage, plus CafeF per-ticker patch for venue-movers and
VNINDEX/VN30INDEX, and VCI history for HVG (CafeF per-ticker empty).
Adjustment is CafeF's adjusted twin (authors computed their own).

## Sample construction vs paper Table 1

| Step | Ours | Paper | Dev ours/paper | Test ours/paper |
|---|---:|---:|---:|---:|
| Universe stock-days | 146,555 | 146,555 | 41,885 / 41,885 | 104,670 / 104,670 |
| with a price | 146,161 | 145,839 | 41,548 / 41,547 | 104,613 / 104,292 |
| ≥250 prior sessions | 140,538 | 139,359 | 41,088 / 40,224 | 99,450 / 99,135 |
| inside open swing (rows) | **140,538** | **139,241** | 41,088 / 40,201 | 99,450 / 99,040 |

88 stocks with rows (paper 88; HBB/PCB/MCH none, as paper). Universe
stock-days exact in every column (banks 66,058, VN30 110,610). Priced days
+322 (test-period patch history for BVB/VBB UPCoM years is fuller than the
authors' fill). Rows +1,297 (+0.9%): priced dev is exact (+1) but our
250-prior-session filter passes 864 more dev rows — our patch pre-history
(ACB/SHB/HVG/VCI etc.) is fuller than the authors' fill, so movers clear the
history filter earlier. Paper also has 118 hist rows not inside an open
swing; we have 0 (first confirmation always precedes the 250 filter in our
build) — swing initialisation/reset convention differs somewhere.

Swing descriptives: median length 14 sessions extreme-to-extreme (paper 14),
median confirmation lag 6 (paper 6), censoring 1.7% (paper 1.6%), median D
11 (paper 11), KM S(5/10/20) = 0.737/0.531/0.271 (paper 0.737/0.530/0.271;
up 0.752/0.553/0.296 vs 0.751/0.553/0.296, down 0.721/0.506/0.243 vs
0.721/0.505/0.243). Confirmed reversals in sample 14,498 vs paper 13,980 —
the gap is HVG: counting its full VCI history gives 535 reversals;
excluding HVG, 13,963 vs 13,980. Authors evidently did not carry HVG's full
non-member history.

## Headline results (test 2017–2026, walk-forward, purge + 20-session embargo)

Year-stratified Uno C (τ=20) and IPCW integrated Brier 1–20.

| Model | C ours | C paper | IBS ours | IBS paper |
|---|---:|---:|---:|---:|
| Kaplan–Meier | 0.500 | 0.500 | 0.2050 | 0.2096 |
| Random-walk null | 0.589 | 0.588 | 0.1985 | 0.2032 |
| Age only (AGE) | 0.511 | 0.523 | 0.2052 | 0.2092 |
| Distance only (DIST) | 0.601 | 0.601 | 0.1956 | 0.1998 |
| Age + distance (M) | 0.602 | 0.602 | 0.1956 | 0.1998 |
| Boosted age+distance (M_flex) | 0.599 | 0.598 | 0.1934 | 0.1975 |
| Spline distance (DIST_s) | 0.600 | 0.601 | 0.1948 | 0.1989 |
| Spline + age (M_s) | 0.603 | 0.603 | 0.1947 | 0.1989 |
| Logistic ABC | 0.621 | 0.620 | 0.1930 | 0.1975 |
| Logistic ABCx (pre-registered) | 0.620 | 0.619 | 0.1931 | 0.1974 |
| Logistic MBCx | 0.620 | 0.619 | 0.1930 | 0.1973 |
| A only / ABx / ACx (ablations, not in paper) | 0.616 / 0.621 / 0.615 | — | 0.1939 / 0.1928 / 0.1941 | — |

C matches to ±0.001 for every model except AGE (0.511 vs 0.523; AGE's exact
feature set is not stated — we used swing_age alone). IBS is uniformly
~0.004–0.005 below the paper for every model including KM, indicating a
Brier-formula variant (Graf IPCW details are not printed); all ΔIBS
comparisons below match the paper, so rankings/decisions are unaffected.

Per-year ABCx C: 0.597–0.633 (paper ABCDx range 0.599–0.632); ABCx beats
M_flex in 9 of 10 years (paper 9/10).

## The two headline claims

- **Mostly mechanical:** DIST alone gains 0.101 of ABCx's 0.120 gain over KM
  = **84%** (paper: ~88% of the ABCDx gain, 0.101/0.116; ABCDx is Phase 2).
  RW null 0.589 vs KM 0.500 also replicates.
- **+0.020 beyond mechanics, ranking only:** ABCx − M_flex ΔC = **+0.021**,
  paired 20-session block-bootstrap 95% CI **[0.011, 0.031]** (paper +0.020,
  [0.009, 0.030]); ΔIBS = −0.0003, CI **[−0.0020, +0.0014]** (paper
  [−0.0020, +0.0015]) — includes zero, so the pre-registered
  beyond-mechanics test **fails**, exactly as in the paper.
- **Age given distance:** M_s − DIST_s ΔC CI [−0.001, +0.007] (paper
  [−0.002, +0.006]) — no age effect, as paper.

## Deviations / ambiguities

- Hyperparameters: modal Table S1 choices fixed per model (M_flex lr 0.03 /
  15 leaves, as chosen by authors all 10 years) instead of inner-year tuning
  each fold — compute limit on this machine; inner IBS differences across
  the grid were ≤0.0004 in spot checks.
- Logistic elastic-net solved exactly (L-BFGS-B split variables) rather than
  sklearn saga; validated to match saga IBS at matched settings.
- `swing_move` = extreme-vs-start in θ units (paper ambiguous); δx applied
  to every B/C feature (§4.3 text over Table 4 caption).
- CafeF adjusted prices instead of authors' own corporate-action adjustment;
  HVG raw = adjusted (VCI), limit features approximate for HVG.
- VN30 index history in CafeF starts 13 Jul 2012 (index launched Feb 2012);
  vn30_ret missing before, median-imputed. 19 later sessions also missing.
- Bootstrap C uses 500-bin risk approximation within year/T groups; IBS exact.

## Phase 2

Phase 2 (Block D global, ABCDx main model, Cox/GBM/RSF/GRU post-hoc set,
upgrade test, trading exit test, subsamples) is in `RESULTS_phase2.md`.
To rebuild either phase from public sources, see `DATA.md`.
