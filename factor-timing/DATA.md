# Data — Factor Timing by Economic Similarity (Fotopoulos, SSRN 7798779)

Everything is free and public; no WRDS/CRSP/Compustat and no Yahoo Finance.
The notebook and `scripts/build_exact.py` fetch all inputs themselves.

## Factor returns (Kenneth French data library)

- FF5 monthly: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip
- Momentum monthly: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip

Six series used: Mkt-RF, SMB, HML, RMW, CMA, Mom (percent → decimal).
French vintages revise history slightly; our benchmark cumulative return is
375.9% vs the paper's 378.3% for this reason.

## State variables (FRED, no API key)

`https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES>`

| State | Series | Note |
|---|---|---|
| Equity level | SPASTT01USM661N | OECD US share-price index — the paper's backfill series. The paper splices Yahoo ^GSPC on top; we deliberately do **not** (no Yahoo dependence), using the FRED/OECD splice throughout. This is the largest reconstruction difference (Table 1 equity z mean/std 0.29/1.32 ours vs 0.02/1.09 paper). |
| Yield slope | GS10 − TB3MS | 10y minus 3m, percentage points |
| Oil | WTISPLC | WTI spot |
| Copper | WPUSI019011 | Copper PPI (paper appendix series) |
| T-bill | TB3MS | 3m secondary market rate |
| Volatility | VIXCLS | Pre-1990: rolling-12m sd of monthly equity returns × √12 (paper appendix) |
| Stock–bond corr | constructed | 120m rolling corr of overlapping 3m inflation-adjusted returns; CPI CPIAUCSL; bond return = carry − 8·Δ10y. Paper splices TLT to a yield approximation with duration unstated; duration 8 base, 17 in sensitivity. |

## Construction

1. 12-month raw changes of each state series.
2. Rolling-120m z-scores, winsorised at ±3. Complete from 1978-02.
3. Eligible historical months from 1978-03 (inferred — matches the paper's
   Table 2 observation counts at every date), last 36 months excluded.
4. Evaluation Jan 1985–Sep 2025 (489 months).

## Traps

- Scan grid step is unstated in the paper; assumed p = 10, 15, …, 100
  (static tables step 5; text starts at the 10th percentile).
- α = 0.20 is used at **both** stages (membership scan and prediction gate)
  and the chosen percentile is carried **one month forward** — easy to miss.
- Costs are drift-adjusted: cost_t = 0.002 · ½Σ|w_t − drift(w_{t−1}, r_t)|.
- The paper's "Average" strategy definition could not be pinned down;
  mean-of-signs gives 821% vs the paper's 200% — flagged unresolved, not
  presented as replicated.

Licensing: French library and FRED series are public with attribution.
Research replication, not investment advice.

## Extension: JKP factors (`factor_timing_jkp.ipynb`, `scripts/build_jkp.py`)

Same state variables and scan; timed assets are JKP characteristic factors.

- JKP US equal-weighted monthly factor returns (153 factors):
  `https://data.jkpfactors.com/public/%5Busa%5D_%5Ball_factors%5D_%5Bmonthly%5D_%5Bew%5D.zip`
  Long-format CSV (`name, date, ret`); pivot to a month × factor panel.
  All 153 factors are complete from the eligible-history start, so the
  complete-case subset is the full set. Licence: CC BY-NC, attribution to
  Jensen, Kelly & Pedersen (2023) / jkpfactors.com; raw data not redistributed.
- Cluster labels: `factor_details.xlsx` from
  `https://github.com/bkelly-lab/jkp-data/raw/main/src/jkp/data/resources/factor_details.xlsx`
  (`abr_jkp` → `group`); parsed with openpyxl.
- Evaluation Jan 1985–Sep 2025, identical to the FF replication.
  Each JKP factor is already a long-short portfolio; 20bp costs apply to
  factor-portfolio turnover only and understate stock-level implementation
  costs. Characteristic signs/set embed publication hindsight.
