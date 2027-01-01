# Results — Collapse of Financial Diversity (SSRN 7821560)

Build 2027-01-01. French data to 2026-10-30, VIX to 2026-12-30.
Sample identified as VW 49-industry returns, 2007–2024, 60-day windows
(see DATA.md for the grid and the author-repo cross-check).

## Headline vs paper (4,471 windows)

| quantity | paper | ours | diff |
|---|---:|---:|---:|
| n windows | 4471 | 4471 | 0 |
| avg_abs_corr mean / sd | 0.570389 / 0.131066 | 0.570160 / 0.131190 | −0.0002 / +0.0001 |
| avg_abs_corr min / max | 0.23304 / 0.869163 | 0.232956 / 0.869163 | −0.0001 / 0 |
| median_corr mean (paper's "median") | 0.594865 | 0.594734 | −0.0001 |
| corr_dispersion mean | 0.185149 | 0.185126 | −0.0000 |
| pc1_share mean / sd | 0.599978 / 0.123056 | 0.599753 / 0.123183 | −0.0002 / +0.0001 |
| eff_rank mean / sd | 7.160057 / 3.1171 | 7.167470 / 3.122151 | +0.007 / +0.005 |
| eff_rank min / max | 2.059045 / 19.795963 | 2.059036 / 19.806089 | −0.0000 / +0.010 |
| participation mean / sd | 3.003392 / 1.334177 | 3.006288 / 1.336403 | +0.003 / +0.002 |

Exact specification; residuals are data-vintage size. Eff-rank max is
2017-11-15, min 2011-10-21 (euro crisis, not COVID). Next-best
distinct samples in the identification grid score >20× worse
(EW overshoots to ≈0.61 mean |corr|; 2008–2025 misses by 0.013).

## Events (effective rank; before = −30d)

| event | paper | ours −30d | ours 0d | ours +30d |
|---|---:|---:|---:|---:|
| COVID 2020-03-16 | 12.40 → 2.14 | 12.39 | **2.14** | 2.64 |
| Volmageddon 2018-02-05 | 17.10 → 8.06 | 17.11 | **8.06** | 5.66 |
| Flash Crash 2010-05-06 | 5.35 → 2.75 | 5.35 | 5.18 | **2.75** |
| Quant 2007-08-06 | 7.69 → 4.16 | 7.70 | 5.11 | **4.17** |
| Meme 2021-01-27 | 7.55 → 10.00 | 7.56 | **10.01** | 9.05 |

Bold = the offset the paper's "after" uses; the horizon is not held
fixed (0d for three events, +30d for two, which flatters the delayed
collapses and hides Volmageddon's further fall to 5.66).

## Lead–lag with VIX

Minimum −0.5612 at eff_rank **10 days after** VIX (paper −0.5614,
n=4,461; sign convention in the text is mirrored vs the code).
Contemporaneous −0.5361 (paper text says −0.55). Selected author-code
lags: −60 −0.4247 (paper −0.4248), −50 −0.4833 (−0.4834),
−40 −0.5165 (−0.5116), −30 −0.5364 (−0.545, paper's two middle values
do not match either convention exactly). Extension sample minimum
−0.5180 at +11 days. Interpretation: the 60-day window keeps absorbing
the shock after VIX spikes; geometry lags volatility mechanically.
L-shape confirmed: VIX>40 → eff_rank mean 3.14 (n=178); VIX 10–20 →
8.65, max 19.81.

## Null models (single 2019 window, mean |corr|)

Empirical 0.5142 (paper 0.514); volatility-only 0.1035 (0.102);
time-shift 0.1187 (0.117); 500 draws vs paper's 20. Correlation-only
Gaussian null (in code, omitted from paper) 0.5134. Analytic
E|sample corr| under independence at T=61 is 0.103 — the two reported
nulls reject independence only; they cannot isolate a volatility
channel, because both destroy cross-correlation by construction.

## Out-of-sample VIX prediction (expanding window)

Author specification as coded (paper labels in quotes):
A "vol only" = PC1→VIX(t+5) R² 0.2693 (paper 0.2693);
B +avg_abs_corr 0.2671 (0.2669); C +avg_abs_corr+eff_rank 0.2670
(0.2669); D eff+corr→ΔVIX(t+1) −0.0041 (−0.0041).
Labelled ours (min train 1000): VIX→VIX(t+5) 0.7600;
+VIX+realised-vol20 0.7569; +avg_abs_corr 0.7563; +eff_rank 0.7566;
VIX→VIX(t+1) 0.9324, +corr+eff 0.9322; corr+eff→ΔVIX −0.0005.
Topology adds nothing under either baseline.

## ACH theory

Analytic equicorrelation spectrum λ₁=1+48ρ, λ>1=1−ρ; simulated 60-day
windows (N=49) recover mean corr ≈ ρ for ρ≥0.2. Finite-window bias is
large at low ρ: at ρ=0, sample eff_rank ≈32.4 (population 49) and
mean |corr| ≈0.105; at ρ=0.6, eff_rank 7.5 sample vs 8.9 population.
So measured diversity is compressed by estimation noise even with no
consensus at all — part of the empirical 7.17 is window arithmetic.

## Extension to Oct 2026 (ours)

Yearly mean |corr| / PC1 / eff_rank: 2016 0.566/0.599/6.7;
2017 0.360/0.401/13.1; 2018 0.476/0.512/9.7; 2019 0.528/0.563/8.0;
2020 0.605/0.631/6.4; 2021 0.443/0.478/9.6; 2022 0.586/0.620/6.0;
2023 0.488/0.522/8.9; 2024 0.399/0.439/11.3; 2025 0.421/0.456/10.8;
2026 (209 windows to 30 Oct) **0.310/0.323/13.6**. Latest window
2026-10-30: |corr| 0.283, eff_rank 14.53. Decorrelation since ~2017,
interrupted 2020–22 and briefly spring 2025, has resumed; diversity
is roughly double the paper-sample average.

Diversification: by eff_rank tercile (2007–2026), implied EW-portfolio
variance ratio (1+48·mean_corr)/49 is 0.71 / 0.57 / 0.39 (≈1.4 / 1.7 /
2.6 effective bets); forward 20-day vol 22.7% / 16.0% / 13.2%;
forward 20-day return +1.9% / +0.4% / +0.5% (low-diversity states are
high-VIX states with high subsequent returns — overlapping windows,
descriptive only).

## Tradability (ours, causal, labelled)

Equal-weight 49 industries, signal at close t → position t+1,
expanding-quintile thresholds (min 504d), sample 2009-04-24 to
2026-10-29, 5bp per unit turnover: buy-and-hold return 15.1% vol
18.2% Sharpe 0.83 maxDD −38.4%; halve when avg_abs_corr top quintile
14.1% / 15.7% / **0.90** / −25.5% (turnover 0.69×/yr; 10bp Sharpe
0.90); halve when eff_rank bottom quintile 0.90; halve on realised-vol
top quintile 0.88; halve on VIX top quintile 0.84; 15% vol-target
0.74. Subperiod Sharpe (corr rule vs buy-hold): 2009–16 1.02 vs 0.95,
2017–26 0.82 vs 0.74. Caveats: rule/threshold chosen ex post,
industry portfolios not directly tradable (ETF implementation would
differ), no financing/tax, expanding threshold starts after the GFC
trough. The increment over a plain volatility rule is small.

## Not replicated / deviations

FI-2010 persistence (H₀ 359.12, H₁ 13.36) and Ollivier–Ricci (+0.26)
and the synthetic persistence/curvature grid: illustrative in the
paper, disclosed scaling mismatch, not replicated. Null draws 500 vs
paper's 20 (means stable to ±0.001). OOS "ours" specs use min-train
1000 vs author's 100. Everything else follows the identified/author
specification, implemented independently; author repo credited in
DATA.md. No publish/push yet — staging folder only.

## Extension: JKP factor portfolios (ours, labelled)

Same geometry on Jensen–Kelly–Pedersen US equal-weighted long-short
factor returns (jkpfactors.com, CC BY-NC; daily file exists, so
60-trading-day windows as in the paper; signs as published). All 153
factors are complete 2007–2025 (daily to 2025-12-31), giving the same
4,471 windows over the paper sample. Caveat: N=153 > T=60, so each
sample correlation matrix is singular (rank ≤59) and levels are not
directly comparable to FF49; independence-null effective rank is 48.8
at N=153/T=60 (32.5 at N=49), 112.9 at 252d. 252-day, 13-theme and
monthly 60-month variants in `results/jkp_summary.csv`.

Paper sample 2007–2024, daily 60d: mean |corr| **0.362** (FF49 0.570),
signed mean corr only **0.065** (FF49 0.566 — long-short factors cancel),
PC1 **0.366** (0.600), effective rank **10.7** (7.17), participation
ratio 5.38 (3.01), eff-rank range 4.89 (2022-04-21) to 17.94
(2013-02-15). 252d: |corr| 0.334, PC1 0.340, eff rank 14.0. Themes
(N=13): |corr| 0.363, PC1 0.407, eff rank 5.6 of 13. Monthly 60m:
|corr| 0.354, eff rank 10.6 — same picture at every aggregation.

Timing differs from industries: factor diversity is highest 2010–13
(yearly eff rank 12.6–15.3), collapses in **2021–22** (6.4/6.1, mean
|corr| 0.47/0.50 — meme/growth-crash factor crowding), recovers 2024
(11.4), and does **not** share the industries' 2025–26 diversification
surge: 2025 eff rank 10.1, |corr| 0.386. Events (eff rank −30d→0→+30d):
quant 13.2→11.6→8.4, flash 13.4→12.2→9.9, Volmageddon 13.2→12.7→13.5,
COVID 12.1→9.2→9.3, meme already collapsed 6.8→6.8→6.4. VIX corr
τ=0: eff rank −0.358, mean |corr| +0.269; minimum −0.372 at τ=+10d
(geometry lags VIX, as with industries, weaker).

Diversification content: eff-rank terciles → forward-20d EW-factor vol
3.7% / 2.0% / 1.4% (low/mid/high). Causal rule halving EW-factor
exposure in top expanding correlation quintile: Sharpe **0.72** vs
buy-hold **0.81**, realised-vol rule **0.85** (5bp/unit turnover;
EW 153-factor Sharpe 0.81, maxDD −13.8% → −10.5% corr rule). Unlike
industries, correlation-state de-risking *hurts* Sharpe here — high
factor correlation states are high-return crowding/unwind states, not
just high-vol states. Descriptive, not tradable as stated (153
long-short portfolios, stock-level costs understated).
