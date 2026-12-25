# Hidden Sharpe Ratio — Phase 1 results (analogue replication)

Paper: Chernov, Kelly, Malamud & Schwab, "The Hidden Sharpe Ratio" (Oct 2026).
Exact headline (5,000 ReLU random-feature managed portfolios from the WRDS
stock-level JKP panel) is not free-data replicable — see DATA_SOURCES.md.
Phase 1 = independent estimator + Appendix M simulation + labelled analogue
panels (OSAP deciles / liquidity-screened ex-micro, JKP factors/terciles).

## Estimator

Implemented from scratch (`scripts/estimator.py`, J=1): ridge-debiased GRS
B0/B1 (App. J.1 power sums), lower bound H1L, subdiagonal upper bound with
a_min and Algorithm-2 corner branch (App. K), grid combination with
equicoordinate quantile (App. L), and pivotal CLT covariance via the kernel
K(z1,z2) = [2(Da)^2/Dc + Da + Db]/Dz, a=4z(theta-xi), b=2z*xi, c=16Z*(z),
with exact 2-D Taylor-jet kernel derivatives for cross-grid blocks.

Two conventions matter and are documented in code:
1. z grid: z_i = (P/T) * zrel_i * lbar, zrel in {1e-4,...,1e-1},
   lbar = tr(R'R/T)/P (authors' code; paper text alone is ambiguous).
2. Resolvent uses eigenvalues of the *uncentred* second moment R'R/T, with
   theta recovered by Sherman-Morrison. Using centred-covariance eigenvalues
   in the resolvent (a literal App. J reading) breaks at small z when P>T:
   B1 > B0, bounds NaN/explosive (verified on OSAP rolling windows).
   B1 is clipped to [0.001 B0, 0.99 B0] as in authors' code (flagged per grid).

Validation vs authors' MIT code (oracle only, not copied; 12 cases: simulated
c=0.56..20.8 + all analogue panels full/rolling): max |B0 diff| ~5e-11,
|B1| ~4e-11, |LB| ~1e-9, |Umin| ~2e-9; combined 97.5% CI endpoints agree to
~0.01-0.02 annualised (equicoordinate Monte Carlo + authors' PD-shift).
`results/oracle_validation.csv`. Dummy test (known R2*=2, c=0.01):
LB=UB=1.999, CI [1.888, 2.110]; scale invariance exact.
**CLT status: implemented and validated — not a bootstrap substitute.**

Grid-combination detail resolved: point LB = max over grid, point UB =
min over grid of Umin, except corner branch where UB point = LB at smallest
z (benchmark L2) for every grid point and the upper CI uses the univariate
1.96 quantile (rank-one covariance). Finite-sample LB point can exceed UB
point slightly (e.g. OSAP deciles full 6.16 vs 6.02); CIs still bracket.

## Analogue panels (excess returns; OSAP raw % minus French RF, LS excluded)

Full sample 1963-2025, complete-case columns:

| Panel | P | c | LB | UB | 97.5% CI | corner |
|---|---|---|---|---|---|---|
| JKP factors (LS) | 138 | 0.18 | 5.05 | 5.05 | [4.62, 5.44] | no |
| JKP terciles | 412 | 0.54 | 6.46 | 6.46 | [5.74, 7.02] | yes |
| OSAP deciles | 975 | 1.29 | 6.16 | 6.02 | [5.44, 6.66] | no |
| OSAP deciles incl. LS (sens.) | 1,081 | 1.43 | 7.09 | 6.77 | [6.31, 7.59] | no |
| OSAP liq20 ex-micro | 700 | 0.93 | 4.96 | 4.96 | [3.83, 5.80] | yes |
| **Paper all-stock** | 5,000 | 6.6 | **7.34** | 7.34 | **[6.45, 8.01]** | (97% windows) |
| **Paper ex-micro** | 5,000 | 6.6 | **5.05** | 5.05 | **[4.26, 5.62]** | (97% windows) |

Read: ex-micro analogue LB 4.96 vs paper 5.05 is strikingly close despite
different test assets (700 sorted deciles vs 5,000 random features) and c.
All-stock analogue 6.16 (7.09 incl. LS) vs 7.34 — same magnitude, below
paper, consistent with smaller P/c and sort portfolios spanning less than
random features. These are analogues, not the paper's numbers.

Last 240 months: JKP factors 3.91 [2.79,4.70], terciles 5.01 [3.60,6.36],
OSAP deciles 5.27 [3.80,6.12], liq20 4.56 [2.11,6.18] (P grows to
1,128-1,523 as more signals complete; c=4.7-6.3).

Rolling T=240 (87 windows, 6m step, complete-case in window): median LB
JKP factors 8.20, terciles 11.56, OSAP deciles 10.12, liq20 7.17; corner
share 62-100%. Post-2004 median LB roughly halves vs 1983-2004 in every
panel (e.g. OSAP deciles 11.39 -> 6.51), mirroring the paper's rolling
decline. Early-window levels exceed paper's 7-11 range for terciles —
complete-case P/c and sort-portfolio span differ; do not compare levels
window-by-window.

Z*'(z_min) full sample: 1.22 (JKP factors) to 4.51 (OSAP deciles; floor
c/(c-1)=4.46 at c=1.29) vs paper ~1.8 at c=6.6 — ridge-ceiling arithmetic
is c-dependent, analogue values not directly comparable.

## Appendix M simulation

DGP exactly as App. M Table 1 (N=500, d=100, deff=25, phi=0.8, alpha=15,
gamma=0.5, zeta=0.5, 1 factor). Reduced draws vs authors' 2,000 (HPC):
n=395/200/200/200 at P=1000 (T=120/150/240/360; T=150 gives c=6.7, the
full-sample complexity), n=60/80/50 at P=5000 (T=120/240/360; T=240 gives
c=20.8, the rolling complexity). Oracle = conditionally efficient stock
portfolio SR (paper's benchmark; estimand is managed-portfolio frontier,
so relative errors mix bound tightness with oracle gap, as paper notes).

Median relative error vs oracle (LB / UB), coverage of one-sided 97.5% CLT
limits, a_min/lbar at smallest z:
- P=1000: T=120 -9.7%/+15.4%, T=150 (c=6.7) -8.1%/+15.6%,
  T=240 -5.2%/+6.9%, T=360 -3.9%/-0.1%. Coverage 99.5-100% both sides.
- P=5000: T=120 (c=41.7) -9.0%/+77.7%, T=240 (c=20.8) -5.0%/+30.3%,
  T=360 -3.2%/+21.9%. Coverage 98-100%.
- a_min/lbar medians: 0.20 (1000,120) -> 0.06 (1000,360);
  0.38 (5000,120) -> 0.18 (5000,360). Paper Fig.7 medians 0.10 (1000,360)
  to 0.36 (5000,120) at App.-L-selected z; ours at smallest z — same
  ordering/magnitude, not identical statistic.
- Corner share ~0% in simulation (vs 62-100% analogue panels, 97% paper
  headline windows): subdiagonality holds comfortably in DGP.
- Naive plug-in (pseudo-inverse) median relative error: +1% (1000,120) to
  +36% (1000,360), -5% (5000,120) to +18% (5000,360) — sign flips with c,
  useless as estimator, as paper motivates.
- Ridge portfolio OOS SR (independent second sample, best z): median
  squared shortfall vs LB (LB/ridge)^2 = 1.27-1.38 across configs, below
  the Z*'(z_min) ceiling factor 1.51-2.14 — consistent with paper's
  non-vanishing multiplicative shortfall (ridge ceiling R2*/Z*').

Verdict: bounds concentrate near oracle, LB tightens with T, UB worsens
with P — all paper comparative statics reproduced; CLT coverage >=98%
(nominal 97.5% one-sided), matching paper's >97.5% claim.

## Files
- `scripts/estimator.py`, `scripts/panels.py`, `scripts/simulate.py`,
  `scripts/validate_oracle.py`, `scripts/test_estimator.py`, `scripts/figures.py`
- `results/` oracle validation, panel full/rolling, simulation draws/summary
- `figures/` bounds_vs_z, rolling_bounds, simulation_coverage

## Phase 2 scope
Rolling dynamics in depth (size groups via JKP size-factor files, OSAP liq
screens), linear-vs-sort-nonlinear, post-2004 real-time characteristic sets
(OSAP SignalDoc / JKP factor-details years), Z*' ridge-ceiling decomposition,
eigenvalues-above-a* counts; optional random-feature stretch on recent
stock-level data. Bonds remain skipped (TRACE/WRDS). Phase 3: notebook
(DATA.md split, public fetch, teaching layer, final comparison table).
