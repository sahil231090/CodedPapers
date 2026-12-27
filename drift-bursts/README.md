# Drift Bursts and Liquidity in U.S. Stocks — a crypto transplant

Replication of Jedmo (SSRN 7807301, December 2026), CodedPapers paper 11.
**Labelled analogue, not an exact replication** — read the next paragraph
before quoting any number.

**Why not exact.** Jedmo identifies drift bursts on NYSE TAQ millisecond
midquotes for continuous S&P 500 members, 2014–2024. TAQ is paywalled,
and we show the obvious free substitute cannot work: the
Christensen–Oomen–Renò (COR) statistic run on 1-minute equity bars is
structurally bounded below the paper's c = 4 cutoff (mean daily max |T|
1.83, max 2.50, **zero bursts** in 26,010 stock-days). The test needs
ticks. So we transplant the *exact statistic* to a market where free
ticks exist — Binance USD-M perpetuals BTC/ETH/SOL — and ask whether the
mechanism travels: do drift bursts occur, how often, and does the move
partly reverse afterwards, as liquidity-provision models predict?

**Sample.** The 15th of every month, Jan 2020 – Dec 2026 (84 attempted
days per symbol; pre-listing SOL days 404 and are skipped), Binance
Vision `aggTrades` tick data, COR statistic evaluated every 5 seconds,
cluster-peak events (episodes |T| > c separated by ≥ 30 min) plus the
paper's daily-max definition. See [DATA.md](DATA.md) for the fetch
recipe, licence (CC BY-NC-SA — code-fetch only, no raw redistribution),
construction, and the equity bound in full.

**Verdict: mechanism travels, calibration does not.** On 244 sampled
asset-days (BTC 84, ETH 84, SOL 76; 15th monthly, 2020–2026) bursts at
the equity cutoff c = 4 are near-daily in crypto (97.6% / 98.8% / 89.5%
of days; 9.6 / 9.4 / 2.6 clusters/day), so c = 4 is uncalibrated for a
24h high-tick market — asset-specific cutoffs for ≤1 cluster/day are
8.5 / 7.0 / 5.0, and for Jedmo's 10%-of-days frequency 11.7 / 8.4 / 6.1.
The 5-minute reversal replicates in all three (slopes −0.165 / −0.152 /
−0.174 vs Jedmo −0.18, day-block CIs excluding zero); the 60-minute
reversal is weaker and asset-dependent (−0.031 / −0.125 / −0.186 vs
−0.36), driven by positive bursts continuing in BTC/ETH while negative
bursts reverse. Signed pre-moves are smaller than equities for BTC/ETH
(+0.35% / +0.47% vs ±0.74%) and larger for SOL (+1.24%). Lagged funding
shows no within-year association with burst counts (corr ≈ 0), unlike
Jedmo's funding result — monthly sampling cannot identify that channel.

| | Jedmo equities (TAQ) | BTC | ETH | SOL |
|---|---:|---:|---:|---:|
| Sample | 818,175 stock-days, 2014–2024 | 84 days | 84 days | 76 days |
| Days with daily max \|T\| > 4 | 10.0% | 97.6% | 98.8% | 89.5% |
| Days with daily max \|T\| > 6 | 0.33% | 65.5% | 54.8% | 11.8% |
| Clusters/day at c = 4 | 1 max/day by construction | 9.62 | 9.42 | 2.58 |
| Signed r_pre, c = 4 clusters (%) | ±0.74 | +0.35 | +0.47 | +1.24 |
| Signed post-5m (%) | ∓0.12/0.13 | −0.07 | −0.09 | −0.20 |
| Signed post-60m (%) | ∓0.16/0.15 | −0.05 | −0.07 | −0.18 |
| Slope 5m (post on pre) | −0.18 | −0.165 | −0.152 | −0.174 |
| Slope 60m | −0.36 | −0.031 | −0.125 | −0.186 |
| Calibrated c (≤1 cluster/day) | 4 (by design ≈10% days) | 8.5 | 7.0 | 5.0 |

**Can you make money fading bursts? No (causal backtest, notebook §7).**
Six perpetuals (BTC/ETH/SOL/BNB/XRP/DOGE), walk-forward thresholds,
fade on |T| crossing up through c, 5s latency, 15m exit: 835 trades,
gross +4.64bp/trade vs ~13.1bp round-trip taker costs, net
−8.43bp/trade (−4.8% over 84 sampled days), breakeven taker fee
≈0.8bp/side. Loses at 2bp/side taker and 0bp maker entry; maker fills
conditioned on adverse moves collapse gross to +0.33bp (adverse
selection). SOL only net-positive (+21.5bp gross, n=38). Cluster-peak
reversal slopes overstate the tradeable edge — causal entry fades
while the burst is still building. The edge belongs to whoever is
already quoting, not a taker.

**Pilot (already run, small sample — context only).** 10 recent days per
asset (11–20 Dec 2026) plus 3 BTC midquote days from the bookTicker
archive window: every BTC/ETH day burst at c = 4 (BTC median daily
max |T| 7.58, 16.5 clusters/day), the 5-minute reversal replicated with
a similar slope (BTC −0.25, ETH −0.21 vs Jedmo −0.18; signed post5
≈ −0.11% on r_pre ≈ +0.44%), and the 60-minute reversal mostly did not
for BTC (slope +0.03). Trade ticks validated against midquotes same-day
(T correlation 0.993). The long 2020–2026 monthly sample exists to test
whether that pilot pattern survives other regimes — it does at 5 minutes, only partly at 60 (table above).

## Files

- [drift_bursts.ipynb](drift_bursts.ipynb) — teaching notebook ([Colab](https://colab.research.google.com/drive/1nrI7VAP8lavy2BlDWxOc43Tbng8a2WBV), executed locally, Run-all in Colab unconfirmed; rendered [HTML](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/drift-bursts/drift_bursts.html)): dummy
  COR simulation (diffusion vs injected drift burst), frequency,
  reversal, calibrated thresholds, year splits, an example day, the
  equity minute-bar bound, causal fade-the-burst backtest (§7),
  final table vs Jedmo. Built by
  `build_notebook.py`; loads `results/*.csv` locally or from GitHub raw
  in Colab.
- [DATA.md](DATA.md) — public-fetch recipe, licence, construction,
  equity bound, traps.
- `scripts/build_sample.py` — standalone build: downloads each
  symbol-day zip (cached, progress-logged, resumable), streams it
  through `scripts/cor_stat.c` (exact streaming COR statistic), writes
  derived tables to `results/`.
- `scripts/backtest.py` / `backtest_extra.py` /
  `backtest_fetch_extend.py` — causal fade backtest engine, grids/
  figures, BNB/XRP/DOGE tick fetch (5s COR eval cache in
  `$COR_CACHE_DIR`, default `scripts/cache`).
- `results/` — derived tables only (`daily_summary.csv`,
  `cluster_events.csv`, `reversal_summary.csv`, `year_summary.csv`,
  `calibration.json`, `example_day.csv`, `backtest_*.csv`,
  `backtest_wf_thresholds.json`). No raw ticks, ever.

Attribution: Jedmo (SSRN 7807301); Christensen, Oomen & Renò (2022) for
the drift-burst test; Binance Vision for the tick archive (CC BY-NC-SA).
Research replication, not investment advice.
