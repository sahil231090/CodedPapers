# Data — Charting the Close (Schmerling, SSRN 7755459)

Paper: CRSP daily stock file (CIZ) 1993–2025, U.S. common equity
(NYSE/NYSE American/Nasdaq, share-code 10/11 analogue), no price/size
filter in training, closing bid/ask quotes (>99.8% coverage), total
returns for distribution adjustment. Rolling OOS 2001–2025 (~3,600
stocks/day, 23.1M test stock-days); fixed split train 1993–2015 /
validate 2016–2019 / test 2020–2025. No author replication package was
found (searched 29 Dec 2026; author's site posts data for a different
paper). Exact replication needs CRSP + closing quotes, which are not
free — this is a labelled analogue.

## Sources here

1. **AlphaPilot public daily US stocks/ETFs incl. delisted**, yearly
   Parquet 2016–2025: `https://data.alphapilot.tech/kline/1d/us/{year}.parquet`
   (datetime, coin=ticker, open/high/low/close, volume, trade_count,
   vwap; unadjusted) and fundamentals
   `https://data.alphapilot.tech/fundamentals/1d/us/{year}.parquet`
   (shares_out for market-cap size ranks).
2. **HuggingFace `mito0o852/OHLCV-1m`** minute bars for 33 months
   (2020-02/03/04/09/10/11/12; 2021–2025 Feb/Mar/Apr/Oct/Nov; 2024-06),
   derived to daily bars with a last-30-minute VWAP as pseudo-midquote.
   https://huggingface.co/datasets/mito0o852/OHLCV-1m
3. **Fama–French daily factors** (FF5 2×3 + momentum) from Kenneth
   French's data library, fetched by `analysis.py`.

Both price sources are **code-fetch only**: provenance/licence is not
stated (AlphaPilot) or not credible (HF card claims Finnhub for 1992
minute data, no licence). Do not redistribute raw files; derived panels
stay in a private cache (`CTC_CACHE`).

## Vetting

- Delisted names present in both sources and trade to near death
  (AlphaPilot: TWTR to 2022-10-27, SIVB as SIVBQ to 2023-03-09;
  minute bars: SIVB last 2023-03-09, TWTR last 2022-10-27):
  survivorship-passing, unlike Yahoo-style survivors-only pricing.
- Raw, unadjusted prices: splits appear as overnight jumps; returns
  with |return| > 40% are dropped. Dividends not adjusted (ex-date
  overnight returns biased down by the yield; the paper adjusts).
- No permanent ID; ticker reuse/renames possible (FB→META backfilled).
  Preferred/units/warrants with `-`, `.`, `/` in the ticker are dropped;
  ETFs and SPAC units without suffixes remain — contamination vs the
  paper's common-stock universe.
- Minute universe breaks in Dec 2020 (~8.5k → ~14–16k tickers/day as
  OTC/foreign names enter); a few partial days (e.g. 2024-11-13) and
  early-close days (close/VWAP30 are thin post-market prints) are
  flagged in the build log. Minute volume is ~77% of AlphaPilot daily
  volume (closing auction / venue coverage differs); OHLC agree to
  median 0bp, mean |diff| ~23–32bp (illiquid tail).

## Build

```
python fetch_data.py     # AlphaPilot years + 33 minute months (~10GB, raw deleted)
python build_panel.py    # daily panel per year -> cache/panel_YYYY.parquet
python train_proxy.py    # logistic proxy: train 2016-19, validate 2020, score 2020-25
python run_analysis.py   # deciles, subsamples, FF6 alphas -> results/
python minute_decomp.py  # pseudo-midquote decomposition -> results/
python train_cnn.py      # scaled CNN (optional, slow on CPU)
python simulation.py     # bid-ask bounce simulation
```

Universe (main): close ≥ $1, 20-day average dollar volume ≥ $50k,
valid overnight return and close location, 10-day window available —
~5.5–9k stocks/day (paper ~3.6k; ours is broader and more
ETF/SPAC-contaminated). Test period 2021–2025 (train 2016–2019,
validate 2020), vs paper rolling 2001–2025 / fixed test 2020–2025.

## Known non-comparabilities vs the paper

1. **No closing quotes.** The paper's midquote decomposition and
   executable (ask/bid) returns cannot be computed exactly. We use a
   last-30-min VWAP pseudo-midquote on 33 seasonal months and
   break-even half-spread arithmetic instead of quoted spreads.
2. **Sample 2016–2025, test 2021–2025** vs 1993–2025 / 2001–2025.
   Compare with the paper's 2021–2025 yearly spreads (56–118bp) and
   fixed-split 2020–2025 tables, not the 25-year 131bp headline.
3. **Universe** includes ETFs/SPACs, no exchange/share-code filter,
   price ≥ $1 and dollar-volume floor (paper: no filter).
4. **Unadjusted prices**, no distribution adjustment, split days
   dropped rather than chained.
5. **Size** from shares_out snapshots (stale between filings) vs CRSP
   market cap; value weights likewise.
6. **Model**: logistic proxy on chart-window features and a scaled CNN
   (8/16/32 filters, ~14k params vs paper 647k, trained on a 160k-image
   sample, scored on 2025 price ≥ $5) vs the paper's full CNN trained
   on millions of images. The proxy/CNN gap vs the paper's 131bp is
   partly model capacity, partly universe/sample.
7. Minute pseudo-midquote months are seasonal (Feb–Apr, Oct–Nov),
   not contiguous.
