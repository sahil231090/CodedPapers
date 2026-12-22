# Data: where to download it, how to build it, how to validate it

Replication of Dushyant Thakker, *Momentum in India, Part II:
Volatility-Adjusted Momentum* (SSRN 7807058). This document is the complete
data recipe. Everything comes from public sources; no proprietary terminal,
paid feed, or pre-existing dataset is required. The analytics notebook
(`momentum_india.ipynb`) assumes the built datasets sit in a Google Drive
folder laid out as in §7 — build them with the scripts here and upload, or
point the notebook at a local copy with the same layout.

**Scope built here:** daily prices and corporate actions 2006–Aug 2026
(NSE and BSE), point-in-time constituents for nine Nifty indices,
total-return index (TRI) levels 2007–Aug 2026, and the portfolio results
for the paper's nine 2018-start universes. The paper's four 2007-start
universes need symbol-level membership before 2013, which no public source
provides cleanly (§5.3) — that gap is stated, not papered over.

## 1. Pipeline at a glance

```
NSE/BSE bhavcopy zips ──download_bhavcopy.py──▶ data/bhavcopy_raw/{nse,bse}/YYYY/*.zip
                        consolidate_bhavcopy.py ──▶ data/parquet/{nse,bse}_YYYY.parquet
NSE corp-action API ────download_corp_actions.py─▶ data/corp_actions/*.json (+ symbol/name/delisted CSVs)
                        build_adjusted.py ───────▶ data/adjusted/{nse,bse}_adj_YYYY.parquet
NSE Indices ────────────download_constituents.py─▶ data/constituents/membership_spells.parquet (+ snapshots)
NSE Indices TRI ────────download_tri.py──────────▶ data/tri/tri_daily.parquet
                        momentum_engine.py ──────▶ data/results/{metrics_by_run,summary_medians,overlap_vol}.csv
                                                   data/results/equity_curves.parquet
```

Run order (from this folder; Python 3.10+, `pandas`, `numpy`, `pyarrow`,
`requests`):

```bash
python download_bhavcopy.py --start 2006-01-01 --end 2026-08-31 --out data/bhavcopy_raw
python consolidate_bhavcopy.py
python download_corp_actions.py
python build_adjusted.py
python download_constituents.py
python download_tri.py
python momentum_engine.py
```

Sizes/times at the scripts' polite defaults: ~10,100 bhavcopy files
(~950 MB raw, ~35 min at 5 req/s aggregate), 42 yearly raw Parquet
(~640 MB), 42 yearly adjusted Parquet (~1.1 GB). Every downloader is
resume-safe: existing valid files are skipped, writes are atomic, so an
interrupted run is restarted, not restarted-from-scratch.

## 2. Prices: NSE and BSE bhavcopy

One zip per exchange per trading day, free, no account.

| Exchange / era | URL pattern |
|---|---|
| NSE legacy (to 5 Jul 2024) | `https://nsearchives.nseindia.com/content/historical/EQUITIES/{YYYY}/{MON}/cm{DD}{MON}{YYYY}bhav.csv.zip` |
| NSE UDiFF (from 8 Jul 2024) | `https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{YYYYMMDD}_F_0000.csv.zip` |
| BSE legacy (to 2023) | `https://www.bseindia.com/download/BhavCopy/Equity/EQ{DDMMYY}_CSV.ZIP` |
| BSE UDiFF (from 1 Jan 2024) | `https://www.bseindia.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_{YYYYMMDD}_F_0000.CSV` |

`download_bhavcopy.py` is stdlib-only: 8 workers behind a global 5 req/s
token bucket, zip validation (both exchanges sometimes serve HTML
soft-404s with HTTP 200 — magic bytes and the central directory are
checked), 404 logged as a holiday in `manifest.csv` and never retried,
403/429/5xx backed off with jitter. Lower `--rate` if your IP gets
throttled; datacenter IPs (Colab included) are throttled sooner than
residential ones, which is why the download is a script you run once,
not a notebook cell.

`consolidate_bhavcopy.py` normalises the four eras into yearly Parquet,
one row per security per day, all series kept:

`date, exchange, symbol, isin, bse_code, series, open, high, low, close,
last, prevclose, volume, turnover, trades`

Coverage of the reference build: NSE 5,099 trading days
(2006-01-02 → 2026-08-31, 9.32m rows), BSE 5,034 days
(2006-03-01 → 2026-08-31, 16.46m rows; the BSE archive starts in
March 2006). Zero failed downloads in either.

Traps:

- **`prevclose` is unadjusted.** On a bonus/split/demerger ex-date it is
  still yesterday's raw close. Chaining `close/prevclose` therefore
  manufactures fake crashes. Adjustment must be built from corporate
  actions (§3) — this is the single most important trap in the dataset.
- **ISIN appears only from ~2012** in NSE files. Before that, identity is
  symbol + rename chains (§3.2), with symbol-reuse risk.
- **BSE legacy `symbol` is the company name**, not a ticker. `bse_code`
  is the key.
- Only names that traded that day appear; suspended names are absent,
  which the engine must treat as "no price", not "price unchanged
  forever" (§6).
- Turnover is in rupees in all eras (needed for the paper's ₹2 crore
  liquidity screen and 5% position cap).

## 3. Corporate actions and the adjusted panel

### 3.1 Download

`download_corp_actions.py` pulls, month by month, Jan 2006–Aug 2026:

- NSE: `https://www.nseindia.com/api/corporates-corporateActions?index=equities&from_date=DD-MM-YYYY&to_date=DD-MM-YYYY`
  (bare GET with a browser User-Agent and Referer works; no login).
  Fields include symbol, ISIN, face value, free-text `subject`, ex-date.
- BSE: `https://api.bseindia.com/BseIndiaAPI/api/DefaultData/w?...`
  monthly. **Akamai returns 403 to many datacenter IPs.** The script
  detects this and continues; §3.3 describes the fallback actually used.
  Rerunning from a non-blocked IP fills BSE events directly.
- Reference files: `symbolchange.csv`, `namechange.csv`, `delisted.csv`
  from `https://nsearchives.nseindia.com/content/equities/`
  (delisted.csv ends Nov 2020 and is stale — post-2020 delistings are
  inferred from disappearance).

Reference build: 40,812 raw NSE rows → 26,280 parsed equity events
(24,153 dividend, 708 split, 705 bonus, 365 rights, 230 scheme;
>99% parse rate on price-relevant types).

### 3.2 Build (`build_adjusted.py`)

Subjects are free text and era-dependent ("Bonus 1:1", "Face Value Split
From Rs 10/- To Re 1/-", "Dividend - Rs 12 Per Share", old dividends as
% of face value, compound actions). The parser extracts, per ex-date, an
`event_factor` — the multiplier that makes yesterday's price comparable
to today's:

- bonus *a:b* → factor *(a+b)/b*
- split FV old→new → factor *FV_old/FV_new* (consolidations invert)
- rights → TERP factor *prevclose/TERP*, subscription price =
  premium + face value
- scheme/demerger → no ratio is published; a jump-implied factor is
  applied **only** when the ex-date discontinuity exceeds 25%, and the
  row is flagged. Smaller scheme moves are flagged unresolved, never
  silently adjusted. Bonus-preference shares (e.g. ZEEL 21:1, 2014) are
  excluded — they are not equity bonuses.
- dividends are recorded but **excluded from the price-return series**,
  as in the paper; a total-return variant including them is built
  alongside for sensitivity.

Identity: NSE securities get a canonical symbol via rename chains from
`symbolchange.csv`, validated against symbol trading spells and ISIN
overlap. (An unvalidated union merges distinct companies that reused a
symbol — that version was built, caught, and rejected.) BSE identity is
the scrip code.

Output `data/adjusted/{nse,bse}_adj_YYYY.parquet`, same schema both
exchanges: raw OHLC/close/prevclose/volume/turnover plus
`event_factor, dividend, ca_flag, adj_factor, adj_close`
(price return), `adj_close_total, ret_price, ret_total, gap_days`.
Series kept: NSE EQ/BE/BZ (8,288,887 rows, 3,931 securities);
BSE A/B/S/T/TS/X/XT/Z/M/MT/MS (14,775,875 rows, 7,278 securities).

### 3.3 BSE adjustment when the BSE API is blocked

If `api.bseindia.com` 403s your IP, `build_adjusted.py` adjusts BSE from
(a) NSE events mapped by ISIN — the ISIN↔BSE-code map is derived from
public BSE UDiFF bhavcopy (2024+, 10,315 ISINs; 23,481 events assigned)
— plus (b) flagged discontinuity inference for BSE-only splits/bonuses
(~640 factors, `ca_flag='inferred_discontinuity'`). The momentum
replication itself is NSE-only (index universes, liquidity, circuits);
the BSE panel is a cross-check and covers names/dates NSE misses.

### 3.4 Validation

Checks to run on any rebuild (reference-build results in brackets):

1. **Known actions**: Reliance 1:1 bonus 2009/2017/2024, TCS 1:1
   2006/2009/2018, Infosys 1:1 2006/2014/2015/2018 — factor exactly 2.0
   on the correct ex-dates. [All pass.]
2. **Unexplained jumps**: share of |ret_price| > 50% (gap ≤ 4 days).
   [NSE 415 rows, BSE 586, of 8.3m/14.8m — penny-stock circuit moves,
   consolidations, scheme jumps; inspect the top-30 list, don't just
   count.]
3. **Unresolved actions are listed, not hidden**: `unresolved_nse.csv`
   / `unresolved_bse.csv`. [260 NSE, 310 BSE — mostly schemes without a
   large jump and unparsed dividends.]
4. **Spot prices**: e.g. Reliance in the March 2020 crash week
   (₹1,018 → ₹884 → ₹1,066) and ~846 EQ names/day on NSE in 2006.

## 4. Index levels: TRI and price

`download_tri.py` POSTs to NSE Indices, chunked by calendar year:

```
POST https://www.niftyindices.com/BackPage/getTotalReturnIndexString
POST https://www.niftyindices.com/BackPage/getHistoricaldatatabletoString
body {"cinfo": "{'name':'NIFTY 50','startDate':'01-Jan-2018','endDate':'31-Dec-2018','indexName':'NIFTY 50'}"}
```

`indexName` is required — without it the site returns an HTML 500 page.
Occasional 403s: retry with backoff. Output `data/tri/tri_daily.parquet`
(`index, date, tri, ntr`) and `price_daily.parquet` (OHLC).

Coverage: all nine indices, 2007-01-02 → 2026-08-31, 4,872 rows each,
max gap 6 calendar days (long weekends). NTR exists only for Nifty 50
(full) and Nifty 500 (from ~2015). Sanity check — TRI CAGR 2018–2026:
Nifty 50 11.5%, Next 50 11.6%, 100 11.5%, 200 12.1%, 500 12.3%,
LargeMidcap 250 13.5%, Midcap 150 15.4%, Smallcap 250 12.2%,
MidSmallcap 400 14.3%. Note the asymmetry the paper builds in: stock
returns exclude dividends, the TRI benchmark includes them.

## 5. Point-in-time constituents

This is where replications usually cheat by accident. Using today's
Nifty 500 list for the whole history lifts the paper's simple-momentum
CAGR from 24.4% to 37.1% — survivorship bias is larger than the effect
being studied. Membership must be point-in-time.

### 5.1 Sources (`download_constituents.py`)

1. **Current lists** (anchor + validation):
   `https://www.niftyindices.com/IndexConstituent/ind_<name>list.csv`
   for all nine indices, ISINs included.
2. **Official monthly market-cap/weightage zips**:
   `https://www.niftyindices.com/Indices_-_Market_Capitalisation_and_Weightage/indices_data<MonYYYY>.zip`
   — month-end snapshots (symbol/close/weight) in PDFs, ~May 2013–Mar 2022
   for broad indices. Parsed into `official_monthly_snapshots.parquet`
   (86 months). These are the ground truth the spells are validated
   against.
3. **Official press releases**:
   `https://www.niftyindices.com/Press_Release/ind_prs<DDMMYYYY>.pdf` —
   exact effective dates for semi-annual (Mar/Sep) and ad-hoc changes.
   There is no index endpoint: date-walk and check the `%PDF` magic
   (missing dates return soft-404 HTML). Parsed here for Nifty 200,
   which the ready-made sets below don't cover, anchored on the official
   Jan-2018 snapshot plus knock-on constraints (entering Nifty 100 ⇒ in
   Nifty 200; leaving LargeMidcap 250 ⇒ out).
4. **Ready-made reconstructions (MIT-licensed, attributed in the script)**:
   `marketcalls/india-index-pit-universe` (2015–2026; itself rebuilt from
   official press releases anchored on official lists) supplies spells
   for Nifty 50/Next 50/100/500/Midcap 150/Smallcap 250;
   `aditya-jha/nse-historical-membership` is used for validation only.
5. **Derived unions**, verified exact on official current lists and
   monthly snapshots: LargeMidcap 250 = Nifty 100 + Midcap 150;
   MidSmallcap 400 = Midcap 150 + Smallcap 250.

### 5.2 Output and validation

`data/constituents/membership_spells.parquet`:
`index, symbol (canonical), symbol_at_entry, company, from_date,
to_date (exclusive — first non-member date; open = member at
2026-08-31), source, isin, left_censored`, plus month-end
`monthly_snapshots.parquet`. Spells start 2015-01 (50/Next 50/100/500),
2016-04 (Midcap 150/Smallcap 250, hence MidSmallcap 400 and full
LargeMidcap 250), 2018-01 (Nifty 200). ISIN coverage ~99–100%.

Validation (reference build):

- **Counts vs nominal, 2018–2026**: exact for Midcap 150 / Smallcap 250 /
  MidSmallcap 400; +0–1 elsewhere. 501 members in Nifty 500 (51 in
  Nifty 50 some months) is official — demerger dummy/DVR securities —
  not an error. Nifty 200 is the weak series: count 190–203, mean −4.8,
  ~95% accurate. Treat its results accordingly.
- **Spells vs official monthly snapshots** (Jaccard): 1.000 for
  Nifty 50/Next 50/100; 0.988–0.999 Midcap/Smallcap/MidSmallcap/500;
  0.978 Nifty 200.
- **Union/partition checks**: LargeMidcap 250 and MidSmallcap 400 unions
  exact all 104 months checked; 100 = 50 + Next 50 and
  500 = 100 + Midcap 150 + Smallcap 250 differ in ~40/104 months by the
  same dummy/DVR effect.
- **Churn sanity**: spell starts per year should look like the index's
  semi-annual review size (e.g. ~50–70/yr for Nifty 500, ~4–14 for
  Nifty 50), not zero and not hundreds.

### 5.3 The 2007–2013 gap

No public source gives symbol-level membership before the official
weightage archive starts (May 2013); earlier press releases name
companies only, and mapping names to symbols for delisted smallcaps is
manual and error-prone. So the paper's 2007-start universes
(50/Next 50/100/500) have membership here only from 2015 (official
monthly snapshots from 2013-05). Prices, corporate actions and TRI do
cover 2007. Closing this gap is the known next step; until then the
replication reports the nine 2018-start lists, where membership is
exact or near-exact.

## 6. Portfolio engine inputs and outputs

`momentum_engine.py` consumes only the three built datasets
(adjusted NSE panel, membership spells, TRI) and writes
`data/results/`: `metrics_by_run.csv` (315 runs = 9 lists × 5 review
days × 7 scores), `summary_medians.csv`, `overlap_vol.csv`,
`equity_curves.parquet`. Rules and every assumption where the paper is
silent are documented in the script docstring and the notebook.
Intermediate validation before trusting headline numbers: average
holdings 10.0/20.0 vs target, cash 0.2–1.0%, ratio-vs-simple holdings
overlap 74–86% (paper: 74–86%), turnover/charges within ~10% of the
paper's Table 4, and eligibility on 15 Jan 2024 Nifty 500 = 497 of 501
members with a full year of prices (paper: 498).

Charges modelled (2026 statutory schedule, zero brokerage): STT 0.1%
both sides, exchange 0.00307%, SEBI 0.0001%, stamp 0.015% on buys,
GST 18% on fees, DP ₹15.34 per scrip per sell day — round trip ≈0.238%
of position value.

## 7. Drive layout the notebook expects

Upload the built datasets to a Drive folder (or keep the same layout
locally) and the notebook pulls everything from there:

```
IndiaEquityMarkets/
  Pricing/Adjusted/   nse_adj_YYYY.parquet, bse_adj_YYYY.parquet, corp_actions_*.parquet
  Index/PIT/          membership_spells.parquet, monthly_snapshots.parquet,
                      official_monthly_snapshots.parquet, tri_daily.parquet, price_daily.parquet
  Results/            metrics_by_run.csv, summary_medians.csv, overlap_vol.csv, equity_curves.parquet
```

## 8. Licensing

Publish code, methodology and results — not raw data. NSE/NSE Indices
terms restrict redistribution of bhavcopy, constituent and TRI data
(the paper's author likewise redistributes none). The two GitHub
membership reconstructions are MIT-licensed and attributed in
`download_constituents.py`; everything else is downloaded by each
reader from the exchanges directly.
