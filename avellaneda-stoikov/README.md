# Optimal Market Making: the Avellaneda–Stoikov Framework

Replication of Avellaneda & Stoikov (2008), *High-frequency trading in a
limit order book*, Quantitative Finance 8(3), 217–224 (primary source;
theory quoted to its equation numbers). Amargós (SSRN 7248442) is a
secondary expository treatment; Monte Carlo design follows Amargós
(Δt=0.0005, N=10,000, CE) rather than 2008 §3.3 (Δt=0.005, 1,000 paths,
Tables 1–3, no CE) — flagged in notebook §5. CodedPapers paper 12. Theory/simulation
paper, plus labelled calibration (§8) and trading-strategy backtest (§9) on Binance crypto data;
recipe in [DATA.md](DATA.md), numbers in
[RESULTS.md](RESULTS.md).

**Idea.** Spread *width* is set by inventory risk and liquidity,
$\gamma\sigma^2(T-t)+\frac2\gamma\ln(1+\gamma/k)$; spread *centre* is
the reservation price $r=s-q\gamma\sigma^2(T-t)$, shifted against
inventory. Skew turns inventory from a random walk into a
mean-reverting process.

**Replication (common random numbers, N = 10,000, paper parameters
s₀=100, σ=2, γ=0.1, k=1.5, A=140, T=1, Δt=0.0005):**

| Strategy | Mean W | Std W | CE | Var(q_T) |
|---|---:|---:|---:|---:|
| AS ours | 64.129 | 7.308 | 61.458 | 11.46 |
| AS Amargós | 64.141 | 7.300 | 61.476 | 11.29 |
| Symmetric ours | 68.205 | 14.974 | 56.993 | 89.36 |
| Symmetric Amargós | 68.138 | 15.353 | 56.353 | 90.16 |
| Exact Guéant et al. (extension) | 67.555 | 8.292 | **64.116** | 12.48 |

Terminal-inventory variance falls ~8× under skew; CE rises ~4.5 points
despite lower mean wealth. The labelled exact-solution extension
(Guéant–Lehalle–Fernandez-Tapia linear ODE system, solved by matrix
exponential) shows the paper's quadratic approximation over-skews at
its own parameters and leaves ~2.7 CE points behind the exact quotes.

## Files

- [avellaneda_stoikov.ipynb](avellaneda_stoikov.ipynb) — teaching
  notebook ([Colab](https://colab.research.google.com/drive/1OUhfuqGLBBot81FRE64o-Z6kxx-Zi5ma),
  executed locally, Run-all in Colab unconfirmed; rendered
  [HTML](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/avellaneda-stoikov/avellaneda_stoikov.html)):
  dummy example, HJB → CARA ansatz → reservation price/spread,
  comparative statics, Monte Carlo vs symmetric benchmark,
  γ sensitivity, exact GLFT extension, synthetic A/k calibration,
  §8 calibration on BTC/ETH/XRP/SOL/BNB/DOGE perpetuals
  (AS spread floor 2/k ≫ observed except XRP; skew cuts Var(q_T)
  ~4–124× in simulation at calibrated parameters), and §9 causal
  backtest of the calibrated policy on the tape (0/432 configs gross
  positive; adverse-selection markouts −0.9 to −2.2 bp swamp capture),
  §10 opening-selection/widening improvements (still 0/16 pooled
  positive; widening monotone, imbalance pull halves losses), and
  §12 references on market-making backtests.
- [avellaneda_stoikov.py](avellaneda_stoikov.py) — core simulation,
  exact ODE solver, calibration MLE (`python3 avellaneda_stoikov.py`).
- [build_notebook.py](build_notebook.py) — regenerates and executes
  the notebook + HTML.
- [calibrate_crypto.py](calibrate_crypto.py) — downloads Binance
  bookTicker/aggTrades (code-fetch only, raw deleted), estimates
  (A, k, σ) per asset, simulates AS vs symmetric; writes
  `results/crypto_*.csv`.
- [backtest_crypto.py](backtest_crypto.py) — causal event backtest
  (§9): 72 configs/asset-day (AS γ grid, symmetric, exact GLFT ×
  latency 10–1000 ms × queue front/mid/back), hourly liquidation,
  markout decomposition; writes `results/backtest_*.csv`.
- [backtest_improved.py](backtest_improved.py) — §10 filters/widening/
  latency-tail variants, walk-forward train/test.
- [DATA.md](DATA.md) — simulation recipe + crypto data provenance/licence.
- [RESULTS.md](RESULTS.md), [results/](results/) — headline and
  γ-sensitivity tables vs paper.
