# Drift Bursts — long-sample crypto transplant results

Sample: 15th of every month, Jan 2020–Dec 2026, Binance USD-M perpetual
aggTrades (BTC 84 days, ETH 84, SOL 76 from Sep 2020 listing; 244
asset-days). Exact COR statistic (pre-avg k=3, h_mu=5m, h_sigma=25m,
HAC L=14 Parzen, 5s evaluation), cluster peaks |T|>c separated ≥30min.

## Headline vs Jedmo (SSRN 7807301, equities TAQ)

| | Jedmo | BTC | ETH | SOL |
|---|---:|---:|---:|---:|
| Days max\|T\|>4 | 10.0% | 97.6% | 98.8% | 89.5% |
| Days max\|T\|>6 | 0.33% | 65.5% | 54.8% | 11.8% |
| Clusters/day c=4 | — | 9.62 (n=808) | 9.42 (n=791) | 2.58 (n=196) |
| Signed r_pre % | ±0.74 | +0.35 | +0.47 | +1.24 |
| Signed post5 % | ∓0.12/0.13 | −0.07 | −0.09 | −0.20 |
| Signed post60 % | ∓0.16/0.15 | −0.05 | −0.07 | −0.18 |
| Slope 5m | −0.18 | −0.165 [−0.230,−0.097] | −0.152 [−0.205,−0.097] | −0.174 [−0.244,−0.082] |
| Slope 60m | −0.36 | −0.031 [−0.186,+0.096] | −0.125 [−0.272,+0.004] | −0.186 [−0.293,−0.040] |
| Calibrated c ≤1 cluster/day | 4 | 8.5 | 7.0 | 5.0 |
| Calibrated c 10% days | 4 | 11.74 | 8.36 | 6.05 |

Sign split (60m slope): BTC pos +0.208 / neg −0.265; ETH pos +0.066 /
neg −0.211; SOL pos −0.192 / neg −0.263. Positive bursts continue in
BTC/ETH; negative bursts reverse. At calibrated thresholds reversal
persists at 5m (BTC c=8.5 slope −0.252, ETH c=7 −0.022 n=46, SOL c=5
−0.190) with wider CIs.

Activity: median tick-activity ratio in burst pre-window vs day average
BTC 1.03, ETH 1.03, SOL 1.63 (crude baseline, no intraday seasonality
adjustment). Funding: raw corr(clusters, lagged |funding|) −0.38 BTC/ETH
is era-confounded; within-year corr −0.01/−0.06/+0.01 — no association
identified at monthly sampling, unlike Jedmo's funding coefficient.

Equity bound: COR on 1-minute bars, 26,010 stock-days, mean daily
max|T| 1.83, max 2.50, zero bursts at c=4 — exact equity replication
needs TAQ ticks (paywalled).

Caveats: monthly sampling, one venue perpetuals, trade ticks (same-day
midquote validation corr 0.993), overlapping cluster post-windows,
day-block bootstrap CIs.

## Causal fade backtest (notebook §7)

Six perps BTC/ETH/SOL/BNB/XRP/DOGE, 15th monthly 2020–2026 (489
asset-days), walk-forward thresholds (~1 signal/asset/day, test
2021–2026), fade |T| crossing up through c, 5s latency, 15m exit,
vol-targeted: 835 trades, gross +4.64bp/trade (day-cluster t=1.80),
round-trip cost 13.07bp, net −8.43bp/trade (t=−3.28, hit 36%),
−4.8% over 84 sampled days, breakeven taker fee ≈0.8bp/side.
Taker 2bp/side net −2.43bp; maker 0bp entry optimistic all-fill
−1.89bp; maker fills conditioned on adverse move ≥2bp: gross
+0.33bp, net −6.32bp (adverse selection). Gross by horizon H5
+0.6 / H15 +4.6 / H60 −0.1bp; latency 0–60s immaterial. By asset
gross: SOL +21.5 (n=38, only net-positive), XRP +9.8, DOGE +5.9,
BTC/ETH +3.5, BNB +1.6bp. Verdict: phenomenon real, taker trade
not viable at Binance fees; edge belongs to whoever is quoting.
