# Results — Avellaneda–Stoikov via Amargós (SSRN 7248442)

Common random numbers, N = 10,000, Δt = 0.0005, seed 42 (paper seed unstated).
Full detail in the notebook; tables in `results/`.

## Headline (paper Table 2)

| Strategy | Mean W | Std W | CE (γ=0.1) | Var(q_T) |
|---|---:|---:|---:|---:|
| AS ours | 64.129 | 7.308 | 61.458 | 11.46 |
| AS Amargós | 64.141 | 7.300 | 61.476 | 11.29 |
| Symmetric ours | 68.205 | 14.974 | 56.993 | 89.36 |
| Symmetric Amargós | 68.138 | 15.353 | 56.353 | 90.16 |
| Exact GLFT (extension) | 67.555 | 8.292 | 64.116 | 12.48 |

- Realised average AS half-spread 0.7454 (paper 0.7458).
- Symmetric Var(q_T) Skellam theory 91.53 (paper 91.48); sim/theory
  0.976 (paper 0.986).
- CE(AS) − CE(sym) = 4.47, paired bootstrap 95% CI [3.96, 4.98]
  (2,000 resamples; paper point 5.12, CI [4.56, 5.70] at 5,000).
  Gap is Monte Carlo noise in the symmetric variance estimate
  (std 14.97 vs 15.35), the noisiest quantity in the table.
- Terminal-inventory variance reduction ≈ 7.8× (paper ≈ 8.0×).

## γ sensitivity (paper Table 3, N = 2,000)

CE AS matches paper within 0.3 at every γ. CE symmetric matches at
γ ≤ 0.1 but diverges at γ = 0.5 (12.65 vs 18.61) and γ = 1
(−21.48 vs −17.62): at large γ, CE = mean − (γ/2)·Var amplifies
Monte Carlo error in the variance estimate (N = 2,000) by γ/2, and
the symmetric variance is itself large. Shape — negligible gap at
γ → 0, widening sharply — replicates. See `results/gamma_sensitivity.csv`.

## Exact Guéant et al. extension (labelled, not in paper's simulation)

Exact linear-ODE quotes (Q = 20) on the same random numbers:
mean 67.555, std 8.292, **CE 64.116**, Var(q_T) 12.48 — beats the AS
quadratic approximation by 2.66 CE points. Mechanism: exact spread
saturates (~1.34 total at τ = 1 vs AS 1.69) and exact skew saturates
in q (at q = 5, τ = 1: exact ask distance +0.41 vs AS −1.15 clipped
to 0). The approximation over-skews at the paper's own parameters;
the paper's qualitative ranking (skew ≫ symmetric) is unchanged and
its CE advantage is understated.

## Calibration demo (synthetic)

Poisson MLE recovers A = 142.5 (se 5.7), k = 1.527 (se 0.053) from
true (140, 1.5); corr(log Â, log k̂) = 0.79 — the joint-identifiability
ridge the paper warns about.

## Verdict

Mechanism and headline replicate. Width from risk/liquidity, centre
from inventory; skew turns inventory into a mean-reverting process
and buys ~4.5 CE points over symmetric quoting at γ = 0.1 despite
lower mean wealth. Exact solution adds a further ~2.7 points the
asymptotic formula leaves behind. Adverse selection remains the
model's largest omission (paper §7.2).

## Crypto calibration extension (notebook §8, labelled)

Binance USD-M perps, bookTicker+aggTrades, 2023-06-15/2023-11-15/2024-03-14
(code-fetch only, see DATA.md). A = fills/side/hour at touch distance,
k per bp, σ bps/day, spreads bps.

| Asset | Spread obs | σ/day | A/hour | k | k narrow | k wide | k tail | Floor 2/k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BTC | 0.02 | 350 | 30,224 | 3.12 | 7.69 | 1.68 | 0.09 | 0.64 |
| ETH | 0.04 | 321 | 19,570 | 3.17 | 7.08 | 1.82 | 0.19 | 0.63 |
| XRP | 1.57 | 440 | 2,911 | 2.73 | 2.93 | 2.72 | 0.31 | 0.73 |
| SOL | 0.17 | 743 | 27,037 | 1.27 | 2.21 | 0.83 | 0.13 | 1.58 |
| BNB | 0.40 | 420 | 6,069 | 1.54 | 2.62 | 1.21 | 0.17 | 1.30 |
| DOGE | 1.35 | 779 | 6,230 | 0.80 | 1.01 | 0.72 | 0.11 | 2.49 |

- AS spread floor 2/k exceeds observed spread for every asset except XRP
  (BTC 0.64 vs 0.02 bp): no γ reconciles AS spread level with observed.
- k is fit-range sensitive (BTC 7.7→3.1→1.7→0.09 narrow/primary/wide/tail):
  exponential intensity is a local approximation to a heavy tail.
- Simulation at calibrated (A,k,σ), γ grid m∈{0.25,1,4}: AS skew cuts
  Var(q_T) ~4–124× vs symmetric at same average spread; CE ranking is
  γ-dependent (AS wins at m=4 for XRP/BNB/DOGE, not BTC/ETH/SOL).
  Magnitudes are model-internal (no queue priority/adverse selection),
  not P&L. Full tables: `results/crypto_*.csv`.

## Crypto backtest extension (notebook §9, labelled)

Causal event simulation, $5k quote/side, ±$250k inventory cap, hourly
episodes with terminal liquidation (half-spread + 5 bp taker), requote
latency pipeline, queue-ahead fill model. Days 2023-11-15, 2024-01-15
(holdout), 2024-03-14; 2024-02-14 rejected (anomalous/truncated
bookTicker archive). Main config 50 ms latency, mid queue, AS m=1:

| Asset | Gross PnL 3d | Net +2bp fee | Net −1bp rebate | Capture bp | Markout 60s bp | PnL bp | Fill notional | tw \|inv\| |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BTC | −60,522 | −137,563 | −22,001 | −0.37 | −1.56 | −1.57 | $385M | $31.8k |
| ETH | −39,387 | −93,124 | −12,518 | −0.26 | −1.50 | −1.47 | $269M | $25.0k |
| XRP | −25,345 | −58,570 | −8,733 | +0.18 | −1.43 | −1.53 | $166M | $7.3k |
| SOL | −82,693 | −257,927 | +4,924 | +0.42 | −1.03 | −0.94 | $876M | $17.0k |
| BNB | −31,233 | −74,410 | −9,644 | +0.10 | −1.45 | −1.45 | $216M | $6.9k |
| DOGE | −58,732 | −120,778 | −27,709 | +0.22 | −1.88 | −1.89 | $310M | $5.4k |

- **0 of 432** asset×strategy×latency×queue configs gross positive;
  no-trade beats AS (all γ), symmetric (AS-spread and touch), and
  exact GLFT on every asset.
- Decomposition: capture vs mid at fill −0.37…+0.44 bp, 60s markout
  −0.90…−2.16 bp, adverse drift complete within ~1s. Fills are
  informed sweeps — the adverse selection AS omits.
- γ: m=4 loses least / cuts inventory ~4× vs m=0.25; skew works as
  inventory control, not edge. Latency: BTC AS m=1 mid-queue
  −$40k/−$61k/−$94k/−$156k at 10/50/250/1000 ms. Front queue fills
  more and loses more $; back queue less volume, worse bp.
- Fees: +2 bp maker (≈ Binance USD-M regular) multiplies losses on
  this turnover; −1 bp rebate only rescues SOL (and touch BTC/ETH).
  Full tables: `results/backtest_*.csv`.

## Improved backtest (notebook §10) + references (§12)

16 AS m=1 variants, 50ms, mid queue, 4 days (2023-06-15 added),
walk-forward train 3d / test 2024-03-14, pooled 6 assets. All variants
gross negative train and test (0/16 pooled; 1/96 asset-variant positive:
SOL WIDE5 +0.08bp). Widening monotone: BASE train/test −0.98/−1.58bp →
WIDE5 −0.61/−1.08bp. Imbalance pull halves turnover/losses
(IMB+WIDE2 −0.74/−1.45bp). Vol/burst filters cut dollars mainly by
trading less. Spread filter no help. Latency tail worse than fixed 50ms.
Tables: `results/backtest_improved_*.csv`; code `backtest_improved.py`.
References on market-making backtests: notebook §12.
