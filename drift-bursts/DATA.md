# Data — Drift Bursts and Liquidity in U.S. Stocks (Jedmo, SSRN 7807301)

**Exact replication is not free-feasible, and this folder does not pretend
otherwise.** Jedmo uses NYSE TAQ millisecond top-of-book quotes (paywalled,
via WRDS) for stocks continuously in the S&P 500, 2014–2024. No free source
has millisecond equity midquotes with displayed sizes over that span.

So this replication has two labelled parts:

1. **Crypto transplant (the main build).** The Christensen–Oomen–Renò (COR)
   drift-burst statistic is run *exactly as specified* — same pre-averaging,
   kernels, bandwidths, HAC lags and evaluation grid — on free tick data
   where true ticks exist: Binance USD-M perpetual futures
   BTCUSDT / ETHUSDT / SOLUSDT, sampled on the **15th of every month,
   Jan 2020 – Dec 2026** (84 attempted days per symbol; days before a
   contract listed return 404 and are skipped, so SOL starts later).
   This tests whether the *mechanism* — bursts, then partial reversal —
   travels to a 24h tick market. It is not an equity replication.
2. **Equity minute-bar bound (documented, not rebuilt here).** The same
   statistic adapted to free 1-minute equity trade bars produces **zero
   bursts at the paper's c = 4 cutoff** — the statistic is structurally
   bounded below 4 at minute sampling (see "The equity bound" below).
   That bound is why part 1 uses ticks.

`scripts/build_sample.py` fetches and processes everything itself.
No raw data are redistributed in this repo — only derived result tables
in `results/` and the code that re-downloads the inputs.

## Source: Binance Vision (USD-M futures)

Daily zip archives, one file per symbol-day:

```
https://data.binance.vision/data/futures/um/daily/aggTrades/{SYMBOL}/{SYMBOL}-aggTrades-{YYYY-MM-DD}.zip
e.g. https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-03-14.zip
```

- `aggTrades` columns: `agg_trade_id, price, quantity, first_trade_id,
  last_trade_id, transact_time (ms), is_buyer_maker`. We use log trade
  price and `transact_time`. Roughly 0.2–3.3m rows per symbol-day in
  sample (BTC the densest, SOL ~10× sparser than BTC).
- History: USD-M `aggTrades` from Sep 2019 to present, so the full
  2020–2026 monthly sample is covered for BTC/ETH; SOLUSDT listed later
  (first sampled 15ths return 404 and are recorded as not-listed).
- **Licence: Binance dataset terms are CC BY-NC-SA 4.0** — non-commercial,
  attribution, share-alike; commercial use needs a separate licence from
  Binance. Hence: **code-fetch only. Never commit raw zips or tick files
  to this repo.** The build script downloads each zip to a temp file,
  streams it through the statistic, keeps only the 5-second evaluation
  series in a local `cache/` (git-ignored), and deletes the zip.
  Derived aggregate tables in `results/` are our own computations.
- Caveat: perpetual futures on one venue, not spot and not equities.
  Funding/basis are not modelled (negligible at 5–60 minute horizons).

### Why trade ticks, not midquotes?

Binance Vision also archived USD-M `bookTicker` (best bid/ask + sizes,
millisecond `transaction_time`), which would give true midquotes — but
only **2023-05-16 → 2024-03-30**, after which the archive stopped. A long
free midquote sample is therefore impossible; `aggTrades` is the scalable
route. We validated the substitution on the overlap: BTC 2024-03-14,
same day, same statistic — trade-tick T vs midquote T correlation
**0.993**, max |T| 7.43 vs 7.20, share of evaluations |T| > 4: 1.86% vs
1.65%. At this statistic's timescale (5-minute drift kernel), trade ticks
are an excellent proxy for midquotes on Binance perps. `cor_stat.c`
mode 0 still implements the bookTicker/midquote path for anyone who
wants to redo that check inside the archive window.

## Construction

Statistic (Christensen–Oomen–Renò 2022, as used by Jedmo), implemented
in `scripts/cor_stat.c` as a streaming recursive-kernel filter — exact,
no approximation, validated against a brute-force Python implementation
(mu, sigma, T match to printed precision at checked evaluation times):

- Log price (trade price for `aggTrades`; log midquote in bookTicker mode).
- Pre-averaged returns, k = 3 tick blocks (paper eq. 9).
- Exponential kernels: drift bandwidth h_mu = 5 min, volatility bandwidth
  h_sigma = 25 min; HAC with L = 14 tick lags, Parzen weights (eq. 10).
- T = sqrt(h_mu / K2) · mu_hat / sigma_hat, K2 = 1/2, evaluated every
  5 seconds from 00:25 UTC. Output per symbol-day (`cache/*_eval.csv`,
  headerless): `t_sec, T, mu, sigma, price, n_obs`.
- Event selection window 00:25–23:00 UTC, so every event has a full
  60-minute post window inside the same UTC day. Crypto trades 24h;
  there is no open/close to anchor to, unlike Jedmo's 9:55 ET start.
- Cleaning: non-positive prices dropped (aggTrades); in bookTicker mode
  crossed quotes and relative spread > 0.1% also dropped. Jedmo's
  same-timestamp median and local-median quote filters are equity-TAQ
  cleaning and are not applied to crypto ticks.

Events — two definitions, because crypto is not equities:

- **Cluster peaks (main).** Contiguous episodes with |T| > c, episodes
  separated by ≥ 30 minutes below threshold; the peak-|T| evaluation in
  each episode is one event (t*). In a 24h market a single daily maximum
  hides frequency: the pilot found ~16 BTC clusters/day at c = 4.
- **Daily max (paper definition, for comparability).** max |T| per
  symbol-day, recorded in `daily_summary.csv`. Jedmo's event is
  daily max |T| > c with baseline c = 4 (robustness 4.5–6).

Thresholds: c = 4 and c = 6 are imported from equities and are
**uncalibrated for crypto** (that is itself a result). The build also
calibrates two crypto-native cutoffs per symbol and reports both:
`c90_daily` (90th percentile of daily max |T| — bursts on 10% of days,
Jedmo's c = 4 frequency) and `c_1cluster` (smallest grid cutoff giving
≤ 1 cluster/day). See `results/calibration.json`.

Returns per event (percent, log): `r_pre` 5 min ending at t*,
`r_post5`, `r_post60`. Signed versions align by sign(T): negative signed
post return = reversal. Slopes regress `r_post(h)` on `r_pre`
(Jedmo eq. 6); confidence intervals are day-block bootstrap
(300 resamples of whole days), because cluster post-windows overlap
within a day. Activity: ticks in the 5 min before t* divided by the
day's average ticks per 5 min (`n_ticks / 288`) — a trade-count analogue
of Jedmo's normalised quote activity, labelled as such.

## The equity bound (why minute bars cannot replicate Jedmo)

Run on cached 1-minute equity trade bars (307 continuous S&P 500 members,
4 months, 26,010 stock-days, regular session, log close):

| Adaptation | Mean daily max \|T\| | Max | Bursts at c = 4 |
|---|---:|---:|---:|
| Literal: pre-average k = 3 min, HAC L = 14 | 1.83 | 2.50 | **0** |
| Plain 1-min returns, L = 14 | 2.02 | — | **0** |
| Pre-average k = 3, L = 2 | 3.10 (p90 3.30) | — | **0** |

The bound is structural, not a sample-size problem: with h_mu = 5 min
there are only ~5 effective observations in the drift kernel at minute
spacing, and overlapping pre-averaged returns plus HAC lags inflate
sigma_hat relative to mu_hat, capping |T| well below 4. Drift grows
like the interval, diffusion like its square root — the COR test needs
the interval between observations to be tiny relative to h_mu, i.e.
ticks. A quantile-calibrated minute analogue (top 10% of stock-days,
cutoff 3.29) does recover the sign pattern at roughly half the paper's
magnitudes (slopes −0.12 @5m / −0.19 @60m vs Jedmo −0.18 / −0.36), but
it is a different statistic at a different cutoff and is not presented
as a replication. The notebook teaches this bound explicitly.

Other equity gaps, for the record: free minute bars are trade closes, not
midquotes, with no bid/ask, displayed sizes or spread — so Jedmo's quote
activity/imbalance/spread variables cannot be constructed from them at
all; and Jedmo's universe is survivors-only by design (continuous
2014–2024 members), which any equity analogue should either match and
label, or replace with point-in-time membership and label that.

## Traps

- **Do not redistribute Binance raw data.** CC BY-NC-SA, non-commercial.
  Code-fetch, derived tables only. `cache/` and `*.zip` are git-ignored;
  keep it that way.
- **404 ≠ failure.** Symbol-days before listing (early SOL) 404; the
  build records them as not-listed and moves on. A day that downloads
  but yields a tiny evaluation file is an error, not a quiet day.
- **Tick intensity inflates T dispersion.** In the pilot, BTC (densest)
  had T sd 1.64 vs ~1 under the null; SOL (~10× fewer ticks) had 0.95.
  Cross-asset frequency comparisons at a fixed c partly compare tick
  rates, not just burstiness — hence the calibrated cutoffs.
- **Cluster events overlap.** Post-60m windows of nearby clusters share
  price path; day-block bootstrap only partly handles the dependence.
  Treat slope CIs as approximate.
- **15th-of-month sampling** is a deliberate cost/coverage trade: 84 days
  per symbol spread over 7 years and all regimes, instead of one
  contiguous block in one regime. It cannot speak to day-to-day
  persistence or funding-state conditioning (Jedmo Table 4 has no crypto
  analogue here; there is no TED-spread equivalent in this build).
- Timestamps are UTC milliseconds; the "day" is the UTC day. Evaluation
  starts 00:25 so the 25-minute vol kernel has warm-up data.

Research replication, not investment advice.
