# Data: where to download it, how to build it, how to validate it

Replication of Yu-Shiang Liao, *Semiconductor returns around the clock:
Asian trading hours and the overnight returns of U.S. chip stocks*
(SSRN 7812919). The paper's data are licensed (CRSP, Compustat Global,
FactSet Revere, I/B/E/S) and cannot be shared. This document is the
complete free-data recipe used here: everything comes from public sources,
no terminal, paid feed, or pre-existing dataset is required. The
analytics notebook (`semiconductor_overnight.ipynb`) assumes the built
datasets sit in a Google Drive folder laid out as in §8 — build them
with the scripts here and upload, or point the notebook at a local copy
with the same layout.

**Scope built here:** daily open/close/adjusted-close prices 2009–2025
(2009 is a buffer for lags and screens) for a U.S. universe of ~1,588
stocks classified semi / hardware / software / non-tech, the paper's
Asian semiconductor constituents by year (Taiwan/Japan/Korea, Table A1),
fixed Asian non-tech and European portfolios, SEC shares outstanding
for the market-cap screen, and the daily portfolio panel + regression
tables. Headline result on this data: β = 0.031 (2010–16) → 0.198
(2017–25) vs the paper's 0.021 → 0.171.

What is **not** replicated, stated plainly: point-in-time GICS,
survivorship-free U.S. prices (delisted names are missing — §6.1),
yearly Asian/European non-tech top-10 portfolios (fixed lists instead),
FactSet supply-chain links and I/B/E/S earnings exclusions (not free;
the paper itself finds too few unlinked firms to compare, and the
earnings exclusion is a robustness check only).

## 1. Pipeline at a glance

```
Wikipedia S&P 500/400/600 ─┐
FinanceDatabase (GitHub) ──┼─build_universe.py / download_financedatabase.py
Tiingo ticker roster ──────┘        │  data/us_universe.csv, tiingo_roster.csv
SEC EDGAR ──download_sec.py────────▶│  data/us_sec_classification.csv
                                    │  data/us_shares_outstanding.parquet
Paper Table A1 ─asia_constituents.py + build_constituents.py
                                    │  data/asia_europe_constituents.csv
Yahoo chart API ─download_prices.py─▶ data/prices_us.parquet
                                    │  data/prices_asia_europe.parquet
FinMind (Taiwan delisted) ──────────▶ data/prices_tw_delisted_finmind.parquet
audit.py ───────────────────────────▶ coverage tables (counts by year/group)
run_regressions.py ─────────────────▶ results/daily_portfolio_panel.parquet
                                      results/*.csv  (variants, yearly β, …)
```

Run order (from this folder; Python 3.10+, `pandas`, `numpy`,
`pyarrow`, `requests`):

```bash
python build_universe.py            # US universe + Tiingo roster
python download_financedatabase.py  # FinanceDatabase cross-check + extra semi
python download_sec.py              # SIC, incorporation, shares outstanding
python build_constituents.py        # Asia/Europe constituent lists (Table A1)
python download_prices.py --tickers-file data/tickers_us.csv --panel us
python download_prices.py --tickers-file data/tickers_asia_europe.csv --panel asia_europe
python download_finmind_tw.py       # Taiwan delisted names Yahoo has purged
python audit.py                     # coverage audit
python run_regressions.py           # portfolios, Eq (1), all variants
```

Every downloader is resume-safe: raw responses are cached under
`data/raw_yahoo/` / `data/raw_sec/` (gzipped JSON), existing valid
files are skipped, and requests are rate-limited politely with backoff.
An interrupted run is restarted, not restarted-from-scratch. Built
sizes: U.S. prices 5,616,562 rows / 1,543 tickers (~128 MB Parquet),
Asia+Europe 526,689 rows / 133 tickers (~13 MB), shares 79,857 rows /
1,450 tickers.

## 2. What the paper needs (and the free substitute for each piece)

| Paper (licensed) | Free substitute used here |
|---|---|
| CRSP daily open/close/total return, all NYSE/Nasdaq common stocks | Yahoo chart API daily OHLCV + `adjclose`, S&P 1500 + curated/FinanceDatabase semi additions (survivors only) |
| Point-in-time GICS 4530/4520/4510, sector ≠ 45 | Current GICS sub-industry (Wikipedia constituent lists), cross-checked vs FinanceDatabase industry and SEC SIC |
| Market cap ≥ $300m, price ≥ $5 screens | SEC EDGAR `dei` shares outstanding (lagged by filed date, split-aligned) × price; split-unadjusted previous price |
| U.S.-incorporated screen (excludes ADRs) | SEC `stateOfIncorporation`; known foreign-incorporated excluded, blank kept (sensitivity reported) |
| Compustat Global Asia top-10 semi + top-10 non-tech per country/year | Semi: exact constituents/years from the paper's Table A1 Panel A. Non-tech: fixed 30 from Table A1 Panel B (the paper's fixed-43 robustness variant) |
| Compustat Europe top-10 semi/non-tech | Fixed 9 semi / 24 non-tech large caps |
| FactSet Revere links, I/B/E/S earnings | Skipped — not free (see scope note above) |

Daily data only: no tick or intraday data is needed anywhere in the
paper. The U.S. overnight return is previous close → today's open;
Asia is close-to-close (open only for the 2018+ gap/intraday split).

## 3. Prices: Yahoo chart API (+ FinMind for Taiwan delisted)

`download_prices.py` calls the unofficial chart endpoint

```
https://query2.finance.yahoo.com/v8/finance/chart/{symbol}
    ?period1=…&period2=…&interval=1d&events=div,splits
```

for every ticker in the universe/constituent lists (U.S. plain symbols;
Asia `.TW` / `.TWO` / `.T` / `.KS` / `.KQ`; Europe local suffixes).
Fields kept: `ticker, date, open, high, low, close, volume, adjclose,
currency, exchange, long_name`. Open/close are split-adjusted;
`adjclose` is dividend-adjusted, so the paper's overnight return is
exactly

```
overnight = ln(adjclose_t / adjclose_{t-1}) − ln(close_t / open_t)
```

(close-to-close total log return minus open-to-close log return,
dividends assigned to the overnight period as in the paper).

Traps, all hit in practice:

- **Delisted = 404.** Yahoo purges acquired/bankrupt names (XLNX,
  ATVI, Elpida `6667.T`, Inotera `3474.TW` all 404). This is the main
  survivorship gap (§6.1) — it cannot be fixed from Yahoo.
- **Renamed tickers** can lose their history too (13 U.S. names renamed
  in 2026 returned no pre-2026 bars); the downloader falls back to
  `range=max` before giving up, and logs every failure
  (`download_log_*.csv`).
- **Split adjustment:** the $5 screen must use the *actual* previous
  price, so `run_regressions.py` un-adjusts with split events from the
  raw cache. NVDA's split-adjusted 2010 open is $0.46; screening on
  that would wrongly drop it.
- **Opens:** Yahoo's open is a first-trade/auction proxy vs CRSP's
  opening price; stale opens shift return from overnight to intraday.
  Null opens were 0% in the built panels; null `adjclose` ~0.002%.
- Rate-limit politely and cache: ~1,700 tickers × one request each.
  The endpoint is unofficial — it can change or throttle without
  notice. Publish code and results, not the raw Yahoo data (§7).

**Taiwan delisted fill.** FinMind's anonymous API
(`api.finmindtrade.com/api/v4/data?dataset=TaiwanStockPrice&data_id=…`,
300 req/hr anonymous) still serves delisted Taiwan names Yahoo purged
(Inotera 3474, ASE 2311, Siliconware 2325, Hermes 3658 — 7,917 rows).
Caveat: free FinMind prices are **unadjusted** (`adjclose = close` in
our panel, flagged), so those four names contribute price returns, not
total returns. TWSE's official `STOCK_DAY` endpoint also works back to
2010 and is useful for spot validation, but its terms restrict bulk
automated download; prefer FinMind/Yahoo for bulk.

Japan and Korea have no equivalent free delisted source: J-Quants'
free tier is 2 years with a 12-week delay, and KRX/pykrx is now
login-walled. Missing Asian semi constituents: Elpida (2010–12),
Shinko, Nuflare (Japan); ELK, Woongjin, Melfas, early Wonik IPS
(Korea). Coverage is TW 10/10 every year, JP 8–10/10, KR 8–10/10.

## 4. Universe and classification

**U.S.** `build_universe.py` takes current S&P 500 + MidCap 400 +
SmallCap 600 constituents from Wikipedia (which carries current GICS
sector/sub-industry), maps sub-industries to the paper's groups
(semi = Semiconductors + Semiconductor Materials & Equipment ≈ GICS
4530; hardware ≈ 4520; software ≈ 4510; non-tech = sector ≠
Information Technology), and adds curated semiconductor names outside
the S&P 1500. `download_financedatabase.py` then cross-checks against
[FinanceDatabase](https://github.com/JerBouma/FinanceDatabase)
(MIT-licensed CSVs per exchange: symbol, sector, industry group,
exchange/MIC, ISIN/CUSIP/FIGI, market-cap bucket, delisted flag) and
adds its U.S. `industry_group='Semiconductors'` names not already in
the universe. FinanceDatabase is a good universe/classification
source — it even retains delisted names like XLNX with
`delisted=True` — but its taxonomy is current-only, market cap is a
bucket (Mega/Large/…), and it has no prices or listing dates.
Cross-check: 1,487/1,521 original-universe names matched; semi 56/66,
hardware 56/71, software 59/61 agree on group.

Final universe: 1,588 tickers — semi 133 (including foreign ADRs,
flagged for exclusion), hardware 71, software 61, other-tech 17,
non-tech 1,306; 1,543 with pre-2026 price history. This is a
documented cap vs the paper's all-NYSE/Nasdaq ≥$300m universe
(~70 semi firms in sample): ours is survivors in/near the S&P 1500.
Screened semi names per day: 39 (2010) → 63 (2025).

**SEC EDGAR** (`download_sec.py`, ≤7 req/s, declare a User-Agent):
`company_tickers_exchange.json` for CIK/ticker/exchange, submissions
JSON for SIC code and state of incorporation, and the XBRL
`dei/EntityCommonStockSharesOutstanding` concept for cover-page shares
history (note the `dei` taxonomy — the `us-gaap` path 404s). SIC is
current-only, not point-in-time (45/66 classified semi names are SIC
3674; the rest are mostly equipment SICs). Shares are quarterly,
not split-adjusted, and only filed from the 2009–11 XBRL phase-in —
`run_regressions.py` lags them by filed date (no look-ahead),
split-aligns them, and backfills the first observation over 2009–11
(without this, most of 2010 fails the $300m screen for lack of data,
not lack of size). Multi-class share counts make the screen
approximate near the $300m boundary. Foreign-incorporated names are
flagged from incorporation state (74 names; semi 22 incl. ARM, TSM
ADR, GFS, CRDO); 159 have blank incorporation and are kept in the
main spec, with an exclude-blank sensitivity.

**Tiingo roster.** The supported-tickers file
(`apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip`, free,
no key; 109,840 tickers with start/end dates) is used only to
*quantify* the survivorship gap: delisted NASDAQ/NYSE/AMEX stocks not
in our universe (7,864, an upper bound including ticker changes) plus
a curated list of 29 delisted U.S. semi names (XLNX, ALTR, LLTC,
MXIM, CY, …). Tiingo's free price tier (500 unique symbols/month,
needs a free account) could fill delisted semi/hardware/software
prices in 1–2 months of quota — the obvious next improvement, not
done here.

**Fiscal.ai** was also tested (December 2026) and not used: the
connected key was free-trial (100 allowlisted companies, 250
calls/day), documented API coverage is U.S./Canada/ADR/UK/EU,
Taiwan/Japan/Korea local listings resolve but return 403 on the free
plan (and a Tokyo ticker fell back to its NYSE ADR series), delisted
XLNX/Elpida return 404, GICS is current-only, and daily market cap
starts Nov 2015. At most a paid cross-check for U.S.
classification/shares/dividends; it solves neither Asia local returns
nor survivorship.

## 5. Asia and Europe constituents

`asia_constituents.py` encodes the paper's Table A1 Panel A exactly:
the ten largest GICS-4530 stocks per country per year, 2010–2025
(480 constituent-years; 24 Taiwan + 19 Japan + 36 Korea names ever),
with ticker codes mapped manually and name-validated against Yahoo
metadata. Samsung Electronics is in the Korea semi portfolio 2010–14
only (reclassified to GICS 4520 in Aug 2014 — Table A1's years
already encode the switch; hard-code it, don't re-derive it).
Non-tech is the fixed 30 from Table A1 Panel B (10 per country, exact
codes/ISINs in the paper), because yearly top-10 non-tech needs
Japan/Korea market-cap history that isn't free. The paper's own
fixed-43 variant (13 semi + 30 non-tech, fixed) gives Δβ = 0.139 vs
0.150 main, so this substitution is measured, not hidden: our
headline is yearly-semi + fixed-non-tech, and we also report the
pure fixed-43 variant. Europe is fixed 9 semi / 24 non-tech large
caps (paper: yearly top-10 across 15 countries), for the
Europe-control robustness only.

Local-currency total log returns, equal-weighted per country;
`AsiaSemi`/`AsiaNT` are the mean of the three country portfolios.
Common trading days require ≥10 of 20 constituents trading in each
Asian market plus a U.S. trading day (paper: at least half of each
country's 20 constituents with positive volume). We get 3,428 common
days (1,524 + 1,904) vs the paper's 3,451 (1,527 + 1,924).

## 6. Validation and known biases

Reference checks the build passes (rerun `audit.py` /
`run_regressions.py` to reproduce):

- **Calendar:** 3,428 common days vs paper 3,451; split 1,524/1,904
  vs 1,527/1,924.
- **Headline:** β 0.031 → 0.198, Δ = 0.167 (t = 9.20) vs paper
  0.021 → 0.171, Δ = 0.150 (t = 8.65). Yearly β ≤0.035 through 2015,
  0.077 in 2016, ≥0.102 from 2017, 2022 dip, 2025 peak — same shape.
- **Controls/R²:** AsiaNT −0.001/−0.120 (paper −0.006/−0.098),
  U.S. non-tech overnight 1.164/1.132 (paper 1.102/1.137),
  R² 0.933/0.725 (paper 0.944/0.766).
- **Partial correlation** 0.12 → 0.33 (paper 0.10 → 0.28);
  residual-variance share 2.5% → 11.3% (paper 1.3% → 8.8%).

### 6.1 Why our β is ~0.01–0.03 higher

- **Screens/universe (main driver).** Dropping the $5/$300m/foreign
  screens entirely gives 0.038 → 0.170 (Δ = 0.132); dropping only the
  $300m screen gives Δ = 0.147, closest to the paper. Our screened
  semi portfolio is smaller (39/day in 2010) and more
  large-cap/global than CRSP's full ≥$300m universe — plausibly more
  Asia-linked.
- **Survivorship.** Delisted U.S. semi names are absent; survivors
  are disproportionately the firms that became global supply-chain
  hubs. Including known foreign-incorporated names barely moves β
  (Δ = 0.167), so ADR exclusion is not the driver; excluding
  blank-incorporation names (Δ = 0.164) or FinanceDatabase additions
  (S&P-1500-only Δ = 0.168) also barely moves it.
- **Asia composition.** Fixed-30 non-tech instead of yearly top-10,
  plus missing Elpida/Shinko/small-Korea semi names. Our fixed-43
  Δ = 0.152 vs paper fixed-43 0.139 — the same upward offset as the
  headline, pointing mainly at the U.S. portfolio.
- **Current GICS, Yahoo opens, unadjusted FinMind Taiwan delisted
  prices** add noise; given the coefficient/R² closeness they look
  second-order.

## 7. Licensing / redistribution

Publish code and derived results, not raw data. Yahoo's chart API is
unofficial and its data is not licensed for redistribution; FinMind,
Tiingo, FinanceDatabase (MIT), Wikipedia (CC BY-SA) and SEC EDGAR
(public) each carry their own terms — check them before
redistributing anything beyond derived aggregates. GICS structure is
MSCI/S&P-licensed; only the group mapping is used here. The paper's
Table A1 constituent names are facts transcribed for replication;
cite the paper.

## 8. Drive layout the notebook expects

```
SemiconductorOvernight/
  prices_us.parquet                  (5,616,562 rows)
  prices_asia_europe.parquet         (526,689 rows)
  prices_tw_delisted_finmind.parquet (7,917 rows)
  us_shares_outstanding.parquet
  us_classification.csv
  asia_europe_constituents.csv
  tiingo_roster.csv, missing_delisted_*.csv, audit_*.csv, …
  results/
    daily_portfolio_panel.parquet    (what the notebook loads)
    variants_vs_paper.csv, yearly_beta.csv, headline_coefficients.csv,
    asia_intraday_2018.csv, partial_corr_residual_share.csv,
    us_portfolio_counts_by_year.csv, asia_constituent_counts_by_year.csv
```

The notebook loads the daily portfolio panel and result tables from
`results/`, displays them, and recomputes the headline/yearly/
industry regressions live from the panel; the stock-level panels are
only touched for the worked example. To rebuild the panel from
scratch, run the pipeline in §1 — `run_regressions.py` reads the
`data/` panels the downloaders produce.
