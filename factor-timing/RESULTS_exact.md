# Factor Timing by Economic Similarity — exact redo

Paper: Angelos Fotopoulos, SSRN 7798779, 7 Dec 2026, 40pp). Supersedes the Phase 1 analogue in RESULTS_phase1.md.

## Exact design (paper)
- Factors: FF5 (Mkt-RF, SMB, HML, RMW, CMA) + Momentum, French monthly.
- State (7): S&P 500 level, 10y−3m slope, WTI, copper, 3m T-bill, VIX
  (pre-1990 realised vol prepended), stock–bond correlation (inflation-adjusted).
  12-month raw changes, rolling-120m z-scores winsorised ±3.
- Euclidean distance to historical months, last 36m excluded. Eligible history
  from 1978-03 (inferred: Table 2 N matches at every date). Evaluation
  Jan 1985–Sep 2025 (489m, Table 24 N; benchmark 375.9%/0.95 ours vs
  378.3%/0.95 paper — French vintage).
- Dynamic scan: at T, distances from X_{T−1} give candidate-percentile historical
  next-month return distributions; smallest p whose directional membership
  p-value for realised R_T exceeds α=0.20 is selected; apply p to X_T, predict
  R_{T+1} sign, position only if prediction test rejects at α=0.20 (two-sided).
  Non-parametric: empirical-CDF membership + Wilcoxon signed-rank.
  Normal: predictive t (mean sp·√(1+1/n)) + one-sample t-test.
  Scan grid step unstated; assumed p=10,15,…,100 (static tables step 5;
  footnote/conclusion start at 10th percentile).
- Weights ±1/0, gross-normalised Σ|W|=1; long-only clips negatives then
  renormalises. Benchmark always-long EW. Costs: drift-adjusted turnover,
  TC=0.002·½Σ|w_t−w̃_t| (20bp round-trip), eqs. (24)–(29).
- Static: fixed p sign, no gate; factor-specific p=[60,10,45,50,55,10]
  (in-sample selected, paper flags data snooping).
- MVO (Haddad et al.): w ∝ Σ̂⁻¹μ̂, gross-normalised, Σ̂ = expanding covariance
  of non-parametric forecast residuals; FT/FI/MT/AT/PAT mean variants, gross only.

## Deltas from Phase 1 analogue
Analogue had: quintile grid 20–100, two-sided |last−mean|≤1.96sd compatibility
same-month, |t|≥1.96 gate, state from 1992 (copper/VIX), evaluation
2007–2025, simple turnover cost. Exact: α=0.20 directional membership with
one-month percentile persistence lag, Wilcoxon gate, grid from 10, state
history to 1978, evaluation 1985–2025, drift-adjusted costs, MVO included.
Analogue conclusion (timing beats EW) survives; analogue magnitudes do not
transfer.

## Data reconstruction (free)
French FF5+Mom; FRED no-key: SPASTT01USM661N equity (paper's backfill series;
paper splices Yahoo ^GSPC — avoided), GS10, TB3MS, WTISPLC, WPUSI019011 copper
PPI (paper appendix), VIXCLS with pre-1990 rolling-12m realised vol ×√12,
CPIAUCSL. Stock–bond corr: 120m rolling corr of overlapping 3m
inflation-adjusted returns; bond return = carry − 8·Δ10y (paper: TLT spliced
to yield approximation, duration unstated; duration-17 sensitivity below).
z complete 1978-02; Table 1 moments close except equity (mean/std 0.29/1.32
ours vs 0.02/1.09 paper — splice/level difference) and vol ACF1 (0.79 vs 0.85).

## Results vs paper (cum % / Sharpe)
Gross LS, Table 20:
| Strategy | 1985–2025 ours/paper | 1995– | 2005– | 2015– |
|---|---|---|---|---|
| Benchmark | 376/378, .95/.95 | 201/201, .84/.83 | 56/55, .54/.53 | 24/24, .47/.47 |
| Simple p=40 | 514/440, 1.10/.98 | 257/227, .97/.88 | 94/84, .84/.73 | 56/43, 1.00/.74 |
| Factor-specific | 634/471, 1.13/1.00 | 357/267, 1.10/.97 | 74/73, .70/.68 | 48/38, .87/.71 |
| Normal | 574/637, .76/.82 | 203/316, .57/.74 | 84/127, .53/.69 | 40/71, .54/.79 |
| Non-parametric | 961/1157, .96/1.03 | 367/435, .80/.88 | 103/190, .65/.92 | 60/84, .81/.98 |
Gross LO non-parametric: 1071/1234, .99/1.05 (full); 62/83, .82/.95 (2015–).
Net 20bp LS non-parametric (Table 23): 645/809, .82/.90; 266/328, .68/.77;
73/149, .51/.79; 48/72, .69/.87. Net LO non-parametric: 738/875, .86/.92.
MVO gross (Table 26): FT 255/390, .89/.99; FI 231/291, .83/.85;
MT 240/326, .84/.91; AT 239/350, .84/.91; PAT 95/121, .46/.49.
"Average" strategy: definition not pinned in paper; mean-of-signs gives
821%/0.94 vs paper 200%/0.64 — not replicated, definition unresolved.

## Verdict
Headline replicates qualitatively and near-quantitatively: non-parametric
dynamic timing beats EW cum/Sharpe gross in all four periods (paper claim),
net cum in all four LS+LO; magnitudes ~80–85% of paper full-sample, weaker
2005– (54% of paper cum). Static strategies ours stronger than paper,
normal weaker — state-series reconstruction differences (equity splice,
bond-return duration, vol proxy) move selections. Chosen p: 10 in 51% of
factor-months, 100 fallback 37% (α=0.20 chosen by author to avoid 100
fixed point — it does not fully). Zero shares: SMB 81%, HML 60%, CMA 48%,
Mkt 37%, RMW 25%, Mom 15%.

## Sensitivity (non-param LS gross cum%/Sharpe, full)
Base 961/.96; log price changes 889/.92; grid step 10 936/.95; grid from 20
919/1.09; α=0.10 440/.58; α=0.30 687/1.01; bond duration 17 817/.92.
α is the fragile parameter — performance is not robust to halving it.

Figures: figures/cumulative_exact.png, figures/percentiles_exact.png.
Scripts: scripts/build_exact.py, scripts/variants_exact.py.
Results: results_exact/performance.csv.
