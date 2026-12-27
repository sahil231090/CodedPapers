# Data — none external; simulation only

This is a theory/simulation replication. There is no dataset to download,
no vendor, and no private data anywhere in the pipeline. Everything is
generated from the paper's stated parameter set (Amargós, SSRN 7248442,
Table 1):

| Parameter | Value | Meaning |
|---|---:|---|
| s0 | 100 | initial mid-price |
| σ | 2 | mid-price volatility (arithmetic Brownian motion) |
| γ | 0.1 | CARA risk aversion |
| k | 1.5 | fill-intensity decay in quote distance |
| A | 140 | baseline fill intensity at δ = 0 |
| T | 1 | horizon |
| Δt | 0.0005 | simulation step (2,000 steps) |
| N | 10,000 | Monte Carlo paths (2,000 for the γ sweep) |

## Simulation recipe (paper §6.1)

- Per step: one standard normal (shared mid-price increment
  σ√Δt·z) and two uniforms (bid/ask fill decisions), drawn in that order.
- Fill on a side iff uniform < λ(δ)Δt, λ(δ) = A·e^(−kδ)
  (Bernoulli approximation to Poisson; λΔt ≈ 0.023 at the benchmark).
- **Common random numbers:** each strategy pass re-seeds identically
  (seed 42 here; the paper does not state its seed) and consumes
  bit-identical draw sequences, so policy is the only difference.
- Fills execute at quotes around the current mid, then the mid moves.
  (Price-first ordering was checked: headline moves < 0.01 CE.)
- AS quote distances clipped at δ ≥ 0 (paper §4.4 boundary).
- Symmetric benchmark half-spread = AS realised average half-spread
  (0.7454 ours, 0.7458 paper), recalibrated at each γ in the sweep.
- Terminal wealth W = X_T + q_T·S_T; CE = E[W] − (γ/2)·Var[W]
  (mean-variance approximation, paper eq. 41).

## Exact-solution extension (§6 of notebook, labelled)

Guéant–Lehalle–Fernandez-Tapia linear ODE system in τ = T − t on
q ∈ {−20, …, 20}, w_q(0) = 1, solved by matrix exponential on a
201-point τ grid; inventory-increasing side off at q = ±20.
No data involved.

## Calibration demo (§7 of notebook, synthetic)

Bucketed Poisson counts simulated at true (A, k) = (140, 1.5),
δ ∈ [0.1, 2.0] (20 buckets, exposure 2 each, seed 7), Poisson MLE.
Synthetic only — no order-book data is used or redistributed.

## Reproduce

```sh
python3 avellaneda_stoikov.py   # headline + exact policy, ~4 s
python3 build_notebook.py       # regenerate + execute notebook and HTML
```

Dependencies: numpy, scipy, matplotlib. Notebook is self-contained
(does not import the module) so Colab Run-all needs nothing else.

## Crypto calibration extension (§8 of notebook)

Real data, code-fetch only. Source: Binance Vision
(`data.binance.vision/data/futures/um/daily/`), USD-M perpetuals
`bookTicker` (best bid/ask + quantities, ms timestamps) and `aggTrades`
(price, quantity, ms, aggressor side) for BTC/ETH/XRP/SOL/BNB/DOGE USDT
on 2023-06-15, 2023-11-15, 2024-03-14 — inside the bookTicker archive
window (2023-05-16 to 2024-03-30). Licence CC BY-NC-SA (non-commercial):
`calibrate_crypto.py` downloads (~2.6 GB total), stream-merges each trade
to the prevailing pre-trade mid with an embedded C program (needs gcc/cc
and unzip), deletes the raw zips, and writes only derived tables to
`results/crypto_*.csv`. No raw data is redistributed in this repo.

Estimators: distance δ = |trade − pre-trade mid|/mid in bps by aggressor
side; empirical intensity Λ(δ) = trades/day/side with distance ≥ δ
(trade-through rate); Λ(δ)=A·exp(−k(δ−δ₀)), δ₀ = median half-spread,
binned Poisson MLE (0.05 bp bins, δ up to δ₀+max(2,40δ₀) capped 15 bp;
narrow/wide/tail sensitivities in the CSV). σ from 1-minute mid log
returns (realised variance per day, pooled). Observed spread
duration-weighted and median from bookTicker. Tick size inferred from
minimum spread/bid step. γ not identified: grid
γ = m·spread_obs/σ_h², m ∈ {0.25,1,4}. Simulation: 1h horizon, dt=1s,
N=4,000, Poisson fills λ(δ) capped at 2A, δ clipped ≥ 0, unit inventory
= one average-sized trade; symmetric benchmark at AS realised average
half-spread (and at observed half-spread in the CSV).

## Crypto backtest extension (§9 of notebook)

Same Binance Vision source/licence as §8 (CC BY-NC-SA, code-fetch
only, raw zips deleted after processing, no redistribution).
`backtest_crypto.py` downloads bookTicker+aggTrades for
BTC/ETH/XRP/SOL/BNB/DOGE on 2023-11-15, 2024-01-15, 2024-03-14
(~2 GB, parallel prefetch with zip-integrity retry; per-asset-day
derived CSVs cached in `$AS_BT_CACHE`, default `~/.cache/as-backtest`,
so re-runs resume), stream-merges them in an embedded C simulator
(needs gcc/cc + unzip) running 72 configs simultaneously, and writes
only derived tables to `results/backtest_*.csv`. 2024-02-14 was
rejected as holdout: its bookTicker archive is anomalous (stray
end-of-day second line) and truncated (~18:34 UTC) for BTC/ETH/SOL;
the simulator also guards against stray/out-of-order quote lines.

Backtest assumptions (all in notebook §9): calibrated (A,k,σ) from §8,
γ = m·spread_obs/σ_h², m∈{0.25,1,4}; $5k quote/side, ±$250k cap,
hourly episodes, terminal liquidation at mid − half-spread − 5 bp;
tick-rounded post-only quotes, requote threshold max(2 ticks, 20% of
distance), 10 ms decision grid, latency pipeline 10/50/250/1000 ms
(stale quote live, in-flight instructions activate in order);
queue-ahead fill model (front/mid/back of displayed touch depth,
touch-depth proxy behind the touch; prints at/through the level
consume queue first); maker fees −1/0/+2 bp applied ex post to fill
notional; markouts at 1/10/60 s vs fill price. No own-impact model.

## Improved backtest (§10)

Same Binance Vision bookTicker+aggTrades, days 2023-06-15, 2023-11-15,
2024-01-15, 2024-03-14; code-fetch only, raw zips deleted, derived
tables `results/backtest_improved_*.csv`.
