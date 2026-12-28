# Data — Signals Are Cheap (Wang, SSRN 7734982)

Paper: CRSP daily 2010–2025 (paywalled), factor-model residual returns/vol.
Here: labelled free-data analogue.

## Source
AlphaPilot public daily US stocks/ETFs incl. delisted, yearly Parquet:
- Prices: https://data.alphapilot.tech/kline/1d/us/{year}.parquet (2016–2025, ~45–75MB/yr)
  columns datetime, coin (ticker), open/high/low/close, volume, trade_count, vwap. Unadjusted.
- Fundamentals: https://data.alphapilot.tech/fundamentals/1d/us/{year}.parquet
  shares_out used for market-cap size ranking.
Code-fetch only; do not redistribute raw files. Provenance/licence not stated by
publisher — treat as dubious, freeze derived panel privately.

## Vetting
- Delisted present: TWTR to 2022-10-27, BBBY to 2023-05-02, ATVI to 2023-10-12,
  FRC to 2023-04-28, SIVB under retrospective ticker SIVBQ to 2023-03-09.
- Ticker reuse/renames possible (FB→META backfilled); no permanent ID.
- Unadjusted: splits appear as overnight jumps (AAPL 2020-08-31); events with
  |overnight|>40% excluded. Dividends not adjusted (small vs 3-vol threshold).
- ETFs/preferreds included in raw; suffix filter drops -P/-W/-U/-R, ETFs remain
  a contamination vs paper common stocks.

## Build
`python empirical.py` (needs pandas, pyarrow; cache dir via SIGNALS_CACHE).
Downloads are manual curl per DATA recipe above into cache as us_{year}.parquet /
fund_{year}.parquet; script caches panel.parquet and events.csv, logs progress.
Universe monthly: price≥$5, 21d median dollar vol ≥$1M, ≥252d history,
rank close×shares_out TOP500/MID(501–1500)/SMALL(1501–3000).
Event: overnight (open/prev close) net size-group mean, |.|>3×60d residual vol
(residual vs cross-sectional median, lagged). Estimation 2017–2022 (252d history
from 2016 start), holdout 2023–2025.
