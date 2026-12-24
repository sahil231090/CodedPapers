# Data — Vietnam trend reversals (Luu & Pham Ngo, SSRN 7760838)

How to download, build and validate every input for the replication of
Thai Hung Luu & Nhat Hao Pham Ngo, *Predictable but Mostly Mechanical:
Survival Forecasts of Trend Reversals in Vietnamese Stocks* (SSRN 7760838).
The notebook is the analytics document; this file is the plumbing. Nothing
here requires a paid subscription or an account: every source below is a
free public endpoint, tested live on 24 December 2026. Market data is
**not redistributed** with this replication (see Licensing) — you fetch it
yourself with the commands below, and the scripts rebuild the same panels
from those public sources.

**What is being built.** Point-in-time VN30 members plus every listed bank,
3 January 2012 – 20 November 2026 (prices from October 2011 to initialise),
directional-change swings at threshold θ = 2 × ATR20/price, and landmark
survival rows: state after close *t*, decision 09:00 Vietnam time on the
next session, horizons 1–20 sessions. Feature blocks A (swing state),
B (stock technicals), C (local market) and D (global overnight) are built;
block E (bank NPL ratios and news counts) is excluded — see the hard-tail
note at the end.

## Folder layout

The notebook runs from a fresh clone with **no download**: it reads the
small derived extracts in `data/` (distance-bin rates, coverage by year,
a 40-session VCB worked example, Kaplan–Meier counts, a one-row summary)
plus cached Phase 1/2 scores embedded in the notebook and in `results/`.
Those extracts are aggregates and one small worked-example slice, not
raw market data (see Licensing).

Rebuilding the full panels from the public sources below writes into a
`work/` folder inside this repository folder (override with the
`VN_WORK` environment variable); model scores are written to `results/`:

```
vietnam-trend-reversals/
  vietnam_trend_reversals.ipynb   # runs on data/ extracts + cached scores
  data/                           # derived extracts (make_notebook_extracts.py)
  results/                        # scores/bootstrap/trading CSV+JSON
  scripts/                        # fetch/build/model scripts (this file's steps)
  work/                           # your rebuild (not in the repo):
    data/raw/, data/adj/          #   CafeF bulk CSVs, renamed as in step 1
    data/patch/                   #   per-ticker patch JSONs (fetch_patch.py)
    data/author_repo/dbt/seeds/   #   authors' MIT seed tables
    global_raw/                   #   global downloads + manifest (fetch_global.py)
    panel_all.parquet, panel_universe.parquet   # build_panel.py
    rows.parquet, local_block.parquet, swings.parquet  # build_rows.py
    global_block.parquet          # build_global.py
    pred_<model>.npy, ...         # cached predictions / checkpoints
```

Intermediate files the scripts pass between themselves (all-market panel,
local block, swings, per-model prediction arrays, bootstrap arrays) all
live in `work/` during a rebuild. After a rebuild, run
`python scripts/make_notebook_extracts.py` to regenerate the `data/`
extracts from your `work/rows.parquet`.

## Sources, exactly

### 1. Vietnamese daily prices — CafeF bulk archives (core)

CafeF publishes full-history "Upto" archives, one zip per vintage, raw and
adjusted twins, three venue CSVs each (HSX, HNX, UPCoM):

```
https://cafef1.mediacdn.vn/data/ami_data/{YYYYMMDD}/CafeF.SolieuGD.Upto{DDMMYYYY}.zip
https://cafef1.mediacdn.vn/data/ami_data/{YYYYMMDD}/CafeF.SolieuGD.Raw.Upto{DDMMYYYY}.zip
```

Use the **20 November 2026 vintage** — the paper's sample end — which was
still served when checked on 24 December 2026:

```bash
curl -O https://cafef1.mediacdn.vn/data/ami_data/20261120/CafeF.SolieuGD.Upto20112026.zip
curl -O https://cafef1.mediacdn.vn/data/ami_data/20261120/CafeF.SolieuGD.Raw.Upto20112026.zip
```

Frozen-vintage fingerprints, so you can confirm you got the same files
this replication used:

| File | Bytes | SHA-256 |
|---|---:|---|
| `CafeF.SolieuGD.Raw.Upto20112026.zip` | 38,297,417 | `26a52bbbf66e71c0ad06ba56e5012b862611889f8e234dcbba86fd5e84e2484d` |
| `CafeF.SolieuGD.Upto20112026.zip` | 50,777,455 | `0a6c6c3b867b64b2e1d93484da5fad3b8ee16e9ee646e1706dd6589478015d1f` |

Each CSV has header `<Ticker>,<DTYYYYMMDD>,<Open>,<High>,<Low>,<Close>,<Volume>`
and prices in **thousand VND**. The 20 Nov 2026 vintage holds 3,381,862 raw
rows and 3,383,876 adjusted rows across the three venues (HSX back to
28 July 2000; delisted names such as ROS/FLC retained). Unzip into `work/data/raw/` and `work/data/adj/` respectively, renaming
the venue CSVs to the names `build_panel.py` reads:
`raw/CafeF.RAW_{HSX,HNX,UPCOM}.Upto20.11.2026.csv` and
`adj/CafeF.{HSX,HNX,UPCOM}.Upto20.11.2026.csv`.

> **Rolling-snapshot warning.** CafeF serves only recent vintages; older
> dated URLs return 404. Download and freeze your copy (with its hash)
> promptly. If the 20 Nov 2026 vintage is gone by the time you read this,
> take the earliest vintage still served, truncate everything at
> 20 November 2026 in the build (the scripts already cap at the sample
> end), and expect small differences from restatements — the authors note
> a rebuild is only approximate for exactly this reason.

### 2. Venue-movers and indices — CafeF per-ticker patch + VCI for HVG

The bulk archives **truncate a stock's history at its venue move**: e.g.
ACB starts 14 Dec 2020 and SHB 11 Oct 2021 in bulk (their HOSE listing
dates), MSB/OCB/VAB/PGB/BAB are similar, and LPB has a 2018–19 hole. Used
alone, bulk silently deletes early bank history. The patch fills missing
ticker-dates only (bulk wins on duplicates) from CafeF's per-ticker
endpoint, which is venue-complete:

```
https://cafef.vn/du-lieu/Ajax/PageNew/DataHistory/PriceHistory.ashx
    ?Symbol={SYM}&StartDate=01/01/{YYYY}&EndDate=12/31/{YYYY}
    &PageIndex={page}&PageSize=30
```

Behaviour (tested): dates are parsed MM/DD/YYYY; the response is roughly
the year ending at `EndDate`, **30 rows per page regardless of PageSize**;
fields include raw OHLC, adjusted close (`GiaDieuChinh`), reference price,
and matched volume/value. Adjusted OHLC is recovered as
raw × (adjusted close / raw close). `scripts/fetch_patch.py` wraps this
with retries and a polite delay; it takes `SYM:Y0-Y1` arguments and writes
one JSON per symbol. The patch set used here is the venue-movers and other
thin-history names plus the two indices (the bulk archives carry no index
levels):

```
ACB  BAB  BCM  BVB  DGC  GVR  LPB  NAB  PVF  SHB  VAB  VBB  VIB
VNINDEX  VN30INDEX
```

One name needs a second source: **HVG** returns empty from CafeF
per-ticker. Its history comes from the Vietcap (VCI) chart API,
`POST https://trading.vietcap.com.vn/api/chart/OHLCChart/gap` (batch OHLC
request; adjusted prices in VND, divided by 1,000 to match CafeF units).
VCI is venue-complete and its adjusted prices match CafeF's (spot check:
VCB 9,058.56 vs CafeF 9,058.6). For HVG, raw is set equal to adjusted
(the adjustment factor is unknown), so its price-limit features are
approximate. Save the response as `HVG_vci.json` alongside the patch JSONs.

### 3. Universe and market rules — the authors' replication package (MIT)

Point-in-time VN30 membership, bank listing spells, price-limit and
tick-size schedules, the reference-price rule and known price gaps come
from the authors' own replication package, used here as **data only** (no
author code is executed; this replication is an independent implementation
from the paper):

- GitHub: `HungLuuSB/vn-trend-reversals` (commit
  `07da0f8de0940c0d27cd5273a6b1126128f6d927`, 28 Nov 2026)
- Zenodo: doi:10.5281/zenodo.24589608 (v1.0.1)

**Attribution:** the package is © 2026 Thai Hung Luu and Nhat Hao Pham Ngo,
released under the MIT licence. The seed tables read by the build are
`vn30_changes.csv` (152 rows: 30 initial members + 61 adds + 61 removes
over 29 change dates, each with a source URL; 77 tickers ever, exactly 30
members per session from the index start on 6 Feb 2012),
`bank_spells.csv` (39 spells, 29 bank tickers, with exchange, first/last
trade dates, end reason and source), `price_limit_schedule`,
`tick_size_schedule`, `reference_price_rule` and `known_price_gaps`.
Download the package into `work/data/author_repo/` so its seeds sit at
`work/data/author_repo/dbt/seeds/` (see build order). The package contains no market data — CafeF
and Yahoo terms prevent the authors redistributing it, and the same
applies here.

### 4. Global block D — Yahoo, VIX, US 10-year, GPR

Twelve series, 14 features, exact symbols as listed in the authors'
`global_series` seed. Fetch window 1 Sep 2011 – 1 Dec 2026 (a little
post-sample raw data covers the final row's overnight window; the build
caps feature dates at 20 Nov 2026 and never uses an observation that
became public after a row's decision time).

**Yahoo Finance chart API** (no key), one request per symbol:

```
https://query1.finance.yahoo.com/v8/finance/chart/{SYMBOL}
    ?period1={unix}&period2={unix}&interval=1d&includePrePost=false
```

(`query2` is the fallback host on HTTP 429.) Symbols:

| Series | Yahoo symbol | | Series | Yahoo symbol |
|---|---|---|---|---|
| S&P 500 | `^GSPC` | | Hang Seng | `^HSI` |
| Nasdaq Composite | `^IXIC` | | Shanghai Composite | `000001.SS` |
| US dollar index | `DX-Y.NYB` | | USD/VND | `VND=X` |
| Gold futures | `GC=F` | | USD/CNY | `CNY=X` |
| Brent futures | `BZ=F` | | | |

**VIX and the US 10-year** are FRED series in the paper — `VIXCLS` and
`DGS10`, available without a key as
`https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS` (and
`id=DGS10`). If FRED is unreachable from your network, the build accepts
the official primary sources instead, which are the same underlying
series: CBOE's own VIX history
(`https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv`,
the source of VIXCLS) and the US Treasury daily par yield curve XML
(`https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml?data=daily_treasury_yield_curve&field_tdr_date_value={YYYY}`,
field `BC_10YEAR`, the source of DGS10/H.15). This replication was built
with the CBOE/Treasury substitutes; re-running where FRED is reachable
restores the FRED vintage, and the fetch manifest records which source
each series actually came from.

**Geopolitical risk (GPR):** the Caldara–Iacoviello daily index,
`https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls`
(legacy BIFF `.xls`; parsed via xlrd if available, else LibreOffice
headless conversion). One full-history vintage file back to 1985 — see
the vintage trap below.

`scripts/fetch_global.py` does all of the above, writes raw payloads
verbatim plus a `manifest.json` (URL, bytes, SHA-256, row count, date
range, fetch time per series), and can re-fetch individual series by
naming them on the command line. It is stdlib-only, one request at a
time, ≥0.6 s apart, with backoff on 429.

## Build order

Run from the repository folder. Each step prints its row counts; check
them against the validation targets before moving on.

```bash
# 0. Inputs in place (work/ is created as needed; VN_WORK overrides it):
#    work/data/raw/, work/data/adj/   CafeF bulk CSVs (step 1 above)
#    work/data/author_repo/           authors' package (seeds under dbt/seeds/)

# 1. Per-ticker patch for venue-movers + indices (writes work/data/patch/{SYM}.json)
python scripts/fetch_patch.py ACB:2011-2026 BAB:2011-2026 BCM:2011-2026 \
    BVB:2011-2026 DGC:2011-2026 GVR:2011-2026 LPB:2011-2026 NAB:2011-2026 \
    PVF:2011-2026 SHB:2011-2026 VAB:2011-2026 VBB:2011-2026 VIB:2011-2026 \
    VNINDEX:2011-2026 VN30INDEX:2011-2026
#    plus HVG from the VCI endpoint, saved as work/data/patch/HVG_vci.json

# 2. Price panels: panel_all.parquet (all tickers) + panel_universe.parquet
python scripts/build_panel.py

# 3. Swings, blocks A-C, landmark rows: rows.parquet (+ local_block,
#    swings, Table 1 counts)
python scripts/build_rows.py

# 4. Global raw downloads (+ manifest.json)
python scripts/fetch_global.py

# 5. Block D features: global_block.parquet (+ validation JSON)
python scripts/build_global.py

# 6. Phase 1 models (KM, mechanical baselines, ABCx family) and the
#    random-walk null, then scores + paired block bootstrap
python scripts/run_phase1.py
python scripts/rw_null.py
python scripts/bootstrap.py 1000

# 7. Phase 2: linear models with block D (ABCDx main model; also writes
#    rows_global.parquet and inner-year predictions for the trading test),
#    nonlinear families one at a time, bootstrap, trading, subsamples,
#    upgrade test
python scripts/run_linear_phase2.py
python scripts/run_nonlinear_phase2.py <model>   # e.g. gbm_ABC, nn_seq_ABC
python scripts/bootstrap_phase2.py 1000
python scripts/run_trading_phase2.py
python scripts/subsamples.py
python scripts/upgrade.py

# 8. Regenerate the notebook's derived extracts from work/rows.parquet
python scripts/make_notebook_extracts.py
```

Supporting modules (imported, not run directly): `scripts/models.py`
(walk-forward folds, landmark hazard, Uno C, IPCW Brier), `scripts/nonlinear.py`,
`scripts/trading.py`. Model runs cache one prediction array per model
(`pred_<model>.npy`, test rows × 20 horizons) and the nonlinear runner
checkpoints per fold (`pred_<model>_partial.npy` + a done-list), so
re-running a step resumes instead of refitting completed folds. The
bootstrap steps read those cached predictions; they do not refit models.

## Schemas

### `panel_universe.parquet` (and `panel_all.parquet`, same columns)

One row per ticker-date, sorted by ticker then date. Prices in thousand
VND. `panel_all` covers every ticker in the bulk archives plus patch
(3,397,814 ticker-days in the frozen build); `panel_universe` is the
VN30-ever ∪ banks subset (300,695 rows, 91 tickers ever).

| Column | Meaning |
|---|---|
| `ticker`, `date` | symbol; session date |
| `open_raw`, `high_raw`, `low_raw`, `close_raw` | as-traded OHLC (bulk raw twin, or patch raw) |
| `open_adj`, `high_adj`, `low_adj`, `close_adj` | corporate-action-adjusted OHLC (CafeF adjusted twin; patch: raw × adj-close/raw-close; HVG: VCI adjusted) |
| `volume` | shares traded |
| `venue` | `HSX` / `HNX` / `UPCOM` from bulk, `PATCH` for patch-filled rows |
| `ref_price`, `matched_value` | reference price and matched value where the patch provides them; missing for bulk-only rows |

### `rows.parquet` — landmark survival rows

One row per universe stock-session that passes the filters (in universe,
≥250 prior priced sessions, inside an open swing), state measured after
close *t*. 140,538 rows in this build (paper: 139,241 — see validation).

| Group | Columns |
|---|---|
| Keys / outcome | `ticker`, `date`, `year`, `is_bank`, `is_vn30`, `T` (sessions to reversal or censoring), `event` (1 = reversal confirmed), `D` (sessions to swing end, missing if none), `swing_end_date` |
| A: swing state (7) | `swing_dir` (+1/−1), `swing_age`, `log_age`, `swing_age_conf` (age since confirmation), `swing_move` (extreme vs start, in θ units), `swing_dist` (distance to reversal threshold, in (−1, 0]), `theta` |
| B: stock technicals (10) | `ret_1`, `ret_5`, `ret_20` (log, adjusted close), `atr_pct`, `rsi_14` (simple-average), `vol_rel_20`, `limit_up_hits_5`, `limit_down_hits_5`, `limit_known_5`, `close_at_limit` |
| C: local market (7) | `vnindex_ret`, `vn30_ret`, `advance_share`, `matched_value_rel_20`, `idx_swing_dir`, `idx_swing_age`, `idx_swing_dist` (VN-Index swing state) |
| Bookkeeping | `close_adj`, `extreme` (swing extreme price), `tr_hist` (last 20 true ranges, for the random-walk null), `pool_idx` (row position in the ticker's panel) |

`rows_global.parquet` (written by `run_linear_phase2.py`) is `rows` merged
with block D on `date`, plus bank-interaction columns.

### `global_block.parquet` — block D

One row per session date (the union of local-block and rows dates, capped
at 20 Nov 2026), `date` + 14 features:

`spx_ret`, `nasdaq_ret`, `hsi_ret`, `sse_ret`, `dxy_ret`, `usdvnd_ret`,
`usdcny_ret`, `gold_ret`, `brent_ret` (log returns), `vix_level`,
`vix_chg`, `ust10_chg` (changes), `gpr_level`, `gpr_chg`.

Each feature is point-in-time aligned to the 09:00-next-session decision:
level = last observation public strictly before the decision, previous
level = last observation public before 09:00 on *t*; returns/changes are
level-vs-previous, cumulating automatically over Vietnamese holidays, and
exactly 0 when nothing new became public in the window. Availability
times (market-local, DST-aware): US indices 16:00 New York, VIX 16:15,
Treasury 18:00, DXY/gold 17:00, Brent 18:00, Hang Seng 16:10 Hong Kong,
Shanghai 15:00, FX at London day-end, GPR from the Wednesday after the
next Monday (see traps).

## Validation targets

Check these as you build; they are the paper's Table 1 and descriptives
against this build. Exact agreement is expected only where stated — the
known gaps are explained and are part of the replication result, not
build errors.

| Check | This build | Paper |
|---|---:|---:|
| Universe stock-days (banks / VN30) | **146,555** (66,058 / 110,610) | 146,555 — exact, every column |
| …with a price | 146,161 | 145,839 (+322: fuller patch history for BVB/VBB UPCoM years) |
| …≥250 prior sessions | 140,538 | 139,359 |
| …inside an open swing = survival rows | **140,538** | **139,241** (+1,297, +0.9%) |
| Dev rows (2012–16) / test rows (2017–26) | 41,088 / 99,450 | 40,201 / 99,040 |
| Stocks with rows | **88** | 88 (HBB/PCB/MCH none, as in the paper) |
| Confirmed reversals in sample | 14,498 (13,963 excl. HVG) | 13,980 |
| Median swing length / confirmation lag | 14 / 6 sessions | 14 / 6 |
| Censoring rate | 1.7% | 1.6% |
| KM survival S(5/10/20) | 0.737 / 0.531 / 0.271 | 0.737 / 0.530 / 0.271 |

Why rows run +0.9% high: priced dev stock-days match the paper almost
exactly (+1), but the fuller patch pre-history (ACB/SHB/HVG and friends)
lets venue-movers clear the 250-prior-session filter earlier than in the
authors' fill (+864 dev rows there), and the paper has 118 history-passing
rows not inside an open swing where this build has 0 (first confirmation
always precedes the 250 filter here — a swing initialisation/reset
convention difference). The reversal-count gap is HVG: counting its full
VCI history gives 535 reversals; excluding HVG, 13,963 vs the paper's
13,980, so the authors evidently did not carry HVG's full non-member
history. Headline scores to sanity-check the end of the pipeline: DIST
Uno C 0.601, ABCx 0.620, ABCDx (main) 0.616, random-walk null 0.589,
Kaplan–Meier 0.500 — each within ±0.001 of the paper. (IBS levels run
~0.004–0.005 below the paper for every model including KM — a Brier
formula variant; all ΔIBS comparisons match.)

## Traps found while collecting

- **Venue-movers.** Bulk-only builds silently lose pre-move bank history
  (above). Always run the patch; dedupe ticker-dates keeping bulk over
  patch, and within bulk keep the venue row with maximum volume.
- **Back-adjustment.** Adjusted prices embed later corporate actions, so
  they are only safe for returns and ratios (swing rule, ATR, technicals).
  Price bands, limit-hit features and trading fills must use **raw**
  prices against the reference price. CafeF adjusted OHLC can sit outside
  the day's high/low early in a series — use adjusted closes. This build
  uses CafeF's adjusted twin; the authors computed their own adjustment
  (their adjudications are in the package), which is one source of small
  differences. HVG raw = adjusted (VCI), so its limit features are
  approximate.
- **Point-in-time everything.** VN30 membership is the authors' PIT seed
  (never today's basket); the 250-session filter counts priced sessions
  strictly before *t*; censoring stops on index exit, a ≥5-session halt,
  or sample end — exit censoring may be informative, as the paper notes.
  Walk-forward folds purge swings ending on/after 1 January and embargo
  20 sessions; tuning (where done) is inside the training window only.
- **09:00 timing.** Features are the state after close *t* for a 09:00
  Vietnam-time decision next session. Global series enter only once
  public before that decision, by market close timezone and DST,
  cumulating over HOSE holidays. Getting a close time or a DST boundary
  wrong leaks a US session into the row. VN30 index history in CafeF
  starts 13 Jul 2012 (the index launched Feb 2012), so `vn30_ret` is
  missing early (and on 19 later sessions) and median-imputed in models.
- **Gold rolls.** `GC=F` is a continuous front-month series with no
  contract ID, so roll days cannot be read off directly. The build infers
  them by calendar rule (3rd- and 2nd-last trading days of the late
  Jan/Mar/May/Jul/Nov roll months; reproduces 82 of 83 pre-2020
  volume-spike days, no false positives) and sets `gold_ret` missing when
  a roll-window bar became public in the row's window — 145 dates, 3.9%
  of rows; every other block-D feature is complete. Yahoo USD/VND also
  contains scale-error bad ticks; bars with |log(close/open)| > 0.05 are
  dropped for the two managed FX series only (6 USD/VND bars, 1 USD/CNY
  bar in the frozen vintage). No other series is cleaned — their extremes
  are real.
- **GPR and FRED vintages.** The GPR file is a single latest vintage;
  pre-~2021 values are pseudo-real-time (the paper's own disclosure), and
  availability is lagged to the Wednesday after the next Monday. FRED
  downloads are likewise latest-vintage. There is no way to recover the
  as-first-published values from these endpoints.
- **CafeF rolling snapshot.** See the warning in Sources: dated archives
  404 once they roll off, and a later vintage may restate history. Freeze
  and hash what you download; the hashes above pin the vintage this
  replication used.
- **Rejected alternatives** (tested, so you don't have to): Yahoo `.VN`
  tickers (HOSE-only, ACB from 2020, several 404s — cross-check only);
  VNDirect chart API (floor 2 Jan 2013, misses 2012); SSI iBoard and TCBS
  (bot-blocked); Stooq (unreachable, no Vietnam coverage); Kaggle VN30
  sets (stale, survivorship-biased); HOSE/HNX official (no free bulk API).

## Compute, caching and progress

Sizes: CafeF zips ~89 MB together, patch ~1 MB, global raw ~2 MB, seeds
under 1 MB; built Parquet panels are tens of MB. Everything is
laptop-scale except two steps: the random-walk null (99k test rows × 500
paths × 20 sessions, vectorised in row batches) and the nonlinear
families (random survival forest at 100 trees and the GRU are the slow
ones — in this build RSF ×2 and one GRU spec were left incomplete for
compute reasons and are excluded from the reported comparisons; their
completed folds are cached and resumable).

House rule for any step expected to run more than ~10 minutes: it must
(a) emit progress (per-fold / per-model / per-year log lines with
timestamps, flushed to a file), (b) cache intermediate results to disk
keyed by inputs/config so re-runs resume instead of recomputing — the
prediction and per-fold checkpoint caches above are exactly this — and
(c) obey a kill/cap rule: if there is no progress output for ~20 minutes,
kill it, diagnose, add progress + caching, and restart from cache. Never
let a silent process grind for hours.

## Licensing

This replication ships **code, results, and small derived extracts
only**. No raw CafeF, Yahoo, VCI, CBOE, Treasury or GPR market data is
redistributed: the `data/` CSVs are derived aggregates (rates, counts,
coverage shares) plus one 40-session worked-example slice of derived
swing state for a single stock, included so the notebook runs from a
fresh clone. The underlying provider series remain under their
providers' terms — in particular CafeF's — and you download them from
the sources above under those terms. The authors' seed tables are used under their MIT
licence with attribution (© 2026 Thai Hung Luu and Nhat Hao Pham Ngo;
GitHub `HungLuuSB/vn-trend-reversals`, Zenodo doi:10.5281/zenodo.24589608);
no author code was executed. Derived panels you build locally
(`panel_universe.parquet`, `rows.parquet`, `global_block.parquet`) are
transformations of provider data — treat them as provider data for
sharing purposes and rebuild rather than redistribute.

## Excluded: block E (the hard tail)

Block E — bank first-release NPL ratios and CafeF news counts — is **not
built**, by design. Of 1,151 bank NPL ratios, 889 exist only as OCR inside
the authors' frozen snapshot (available from the corresponding author on
reasonable request) or by redoing the OCR over ~1,195 scanned filing PDFs
(CafeF's `FileBCTC.ashx` endpoint is live but the PDFs have no text layer
and no publication timestamps); exact news counts need a ~400k-article
CafeF sitemap crawl back to 2012. The paper finds block E adds nothing in
any variant, so excluding it does not touch any headline claim; it is the
natural last step if the snapshot is granted or the crawl is explicitly
wanted. Everything else in the paper — blocks A–D, mechanical baselines,
random-walk null, linear/nonlinear families, upgrade test, trading test —
is covered by the build above.
