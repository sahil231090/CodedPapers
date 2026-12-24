# Data — factor zoo: public sources, build, validation

Paper: Lettau & Pelger, "A Zoo of Factors or a Zoo of Choices? A Robustness
Perspective" (review; no empirical tests of its own). The notebook
(`factor_zoo.ipynb`) runs the tests it cites — PCA vs RP-PCA vs Kozak
shrinkage vs Fama–French — structured as: §0 intro/how to run, §1 paper
explanation with dummy examples, §2 coverage/factors on the 37-anomaly
dataset, §3 build on the 37 dataset, §4 comparison vs published values,
§5 bonus validation against Fama–French deciles/factors.

Everything below is fetched from public URLs by `fetch_data.py` (the
notebook embeds the same code, so Run All needs nothing pre-downloaded).
Raw files are cached locally (`factor_zoo_cache/`, override with
`FACTOR_ZOO_CACHE`) and are **not redistributed** in this repo — neither
source's terms allow that; publish the downloader instead (see Licensing).

```bash
python fetch_data.py              # download + build + validate, print shapes
python fetch_data.py --out panels/  # also write built panels locally
python analysis_370.py            # 370-panel replication -> results/
python analysis.py                # French-panel analysis -> results/
```

Requirements: numpy, pandas, matplotlib (notebook); `py7zr` for Kozak's .7z
archives (the fetcher pip-installs it if missing); scipy optional (faster
rolling OOS). Total download ≈ 9 MB (Kozak 5.9 MB + French ≈ 3.1 MB).

## Main dataset (§2–§4): Kozak 37-anomaly deciles (exact Lettau–Pelger panel)

Source: Serhiy Kozak's Data & Code page, Equity Anomaly Data section
(https://serhiykozak.com/#/data-code). Only two files are needed:

| File | URL | Size | Contents |
|---|---|---:|---|
| `FT_portfolio_sorts-monthly-05FEB2020.7z` | https://serhiykozak.com/data/FT_portfolio_sorts-monthly-05FEB2020.7z | 5,540,873 B | Monthly VW decile returns, NYSE breakpoints, 55 anomalies, Jul 1963–Dec 2019 (`monthly/ret10_<anomaly>.csv`, plus counts/book-to-market/market-cap files we don't use) |
| `SCS-anom-monthly-Feb18.7z` | https://serhiykozak.com/data/SCS-anom-monthly-Feb18.7z | 336,060 B | Feb-2018 characteristic-managed portfolios, 50 anomalies, to Dec 2017 (`SCS-anom-monthly-Feb18/managed_portfolios_anom_50.csv`) |

The page also posts daily sorts, permno assignments, a 2020 managed-portfolio
vintage and a firm-level signals panel; none are needed here. No licence is
stated on the page or in the readmes; the readmes ask users to cite
Haddad–Kozak–Santosh (portfolio sorts) and Kozak–Nagel–Santosh (managed
portfolios). Treat as research-use data; do not redistribute the raw files.

Lettau–Pelger's 37 anomalies (their list): indrrevlv, indmomrev, indrrev,
season, valprof, mom12, valmomprof, inv, ciss, igrowth, sp, ep, accruals,
value, prof, aturnover, valmom, cfp, momrev, growth, lrrev, indmom, ivol,
valuem, strev, size, mom, roaa, lev, divp, noa, invcap, roea, sgrowth,
gmargins, price, shvol. Design pin-down: `LP2020_DESIGN.md`; results:
`RESULTS_370.md`.

Traps found:

- Sorts are **raw** returns in decimal; excess = raw×100 − French RF
  (%/month), verified against French size deciles (diff vs raw ≈ 0.00pp,
  vs excess ≈ RF). p1 = short end, p10 = long end (size p1 = largest).
- ivol/indmomrev/indrrevlv start Aug 1963, so the 37-anomaly panel starts
  **Nov 1963 (T = 650)**. The Jul-1963-complete 37 in the 2020 vintage is a
  *different* set (betaarb/divg/dur in, ivol/indmomrev/indrrevlv out) and
  does not reproduce LP Table 1 (RP-PCA in-sample SR 0.47 vs 0.53).
- Sharpes in LP Table 1 are **monthly**; SD-normalised estimator = JoE
  vintage, raw estimator = RFS supplement SA.III vintage.
- Managed portfolios: Feb-2018 vintage, already excess; complete-case
  subset is 41 of 50 (9 series have gaps Nov 1963–Dec 2017).

Panels built by `fetch_data.build_panels()` (monthly excess, %/month,
index YYYYMM): `lp370` (650×370, Nov 1963–Dec 2017), `lp74` (650×74
extreme deciles), `lp370_ext2019` (674×370), `complete37_370` (654×370,
wrong-37 sensitivity), `managed_complete` (650×41), `managed50_full`
(650×50). All zero missing cells where claimed; asserted in code.

Validation reference values (notebook asserts these live): SD-normalised
RP-PCA K=5 in/rolling-out monthly SR 0.523/0.436 vs LP JoE Table 1
0.53/0.45; raw 0.559/0.468 vs RFS supplement 0.57/0.47; PCA raw rolling
0.176 (ratio 2.65×); expanding 2000–17 RP-PCA 0.85 vs PCA 0.62 annual;
Kozak expanding 0.86; PC1 82.5% of variance.

## Bonus dataset (§5): Ken French deciles and factors

Ken French Data Library, monthly CSV zips under
`https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/`
Free for research; cite Kenneth R. French / the data library. Do not
redistribute the raw files in a public repo; publish the downloader
instead. The sample is **pinned to end Oct 2026** (`FRENCH_END = 202610`
in `fetch_data.py`; files as first built were the 202610 CRSP vintage):
the library extends the files monthly and occasionally revises history, so
the downloader truncates after Oct 2026 to keep §5 numbers reproducible.
Remove the pin to extend the sample — the notebook's shape/Sharpe
assertions then need updating, and small historical revisions may move
results slightly even with the pin.

### Single-sort deciles (15 sets × 10 = 150 portfolios)

| Set | File (append to base URL above) | Coverage |
|---|---|---|
| ME (size) | Portfolios_Formed_on_ME_CSV.zip | 192607– |
| BEME | Portfolios_Formed_on_BE-ME_CSV.zip | 192607– |
| OP | Portfolios_Formed_on_OP_CSV.zip | 196307– |
| INV | Portfolios_Formed_on_INV_CSV.zip | 196307– |
| MOM (prior 12-2) | 10_Portfolios_Prior_12_2_CSV.zip | 192701– |
| STREV (prior 1-0) | 10_Portfolios_Prior_1_0_CSV.zip | 192602– |
| LTREV (prior 60-13) | 10_Portfolios_Prior_60_13_CSV.zip | 193101– |
| AC (accruals) | Portfolios_Formed_on_AC_CSV.zip | 196307– |
| BETA | Portfolios_Formed_on_BETA_CSV.zip | 196307– |
| VAR | Portfolios_Formed_on_VAR_CSV.zip | 196307– |
| RESVAR | Portfolios_Formed_on_RESVAR_CSV.zip | 196307– |
| NI (net issues) | Portfolios_Formed_on_NI_CSV.zip | 196307– |
| DP | Portfolios_Formed_on_D-P_CSV.zip | 192707– |
| EP | Portfolios_Formed_on_E-P_CSV.zip | 195107– |
| CFP | Portfolios_Formed_on_CF-P_CSV.zip | 195107– |

Both value-weighted (main) and equal-weighted (construction flip) monthly
sections parsed. Decile labels and section headers vary across files; the
parser handles all observed variants. Missing codes −99.99/−999 → NaN.
Not available as French single-sort deciles (checked, 404): composite
equity issuance (CEI) deciles. Cashflow/price is
`Portfolios_Formed_on_CF-P_CSV.zip` (not CFP).

### Double-sort 5×5 sets (held-out test assets, 4 × 25 = 100)

ME×BEME, ME×OP, ME×INV, ME×MOM (`25_Portfolios_5x5_CSV.zip`,
`25_Portfolios_ME_OP_5x5_CSV.zip`, `25_Portfolios_ME_INV_5x5_CSV.zip`,
`25_Portfolios_ME_Prior_12_2_CSV.zip`), VW and EW.

### Factors

FF3 (`F-F_Research_Data_Factors_CSV.zip`), FF5
(`F-F_Research_Data_5_Factors_2x3_CSV.zip`), Mom
(`F-F_Momentum_Factor_CSV.zip`); FF6 = FF5 + Mom. RF is the FF5 RF,
backfilled with FF3 RF before Jul 1963.

Panels built: `single_{vw,ew}_excess` (150 deciles), `double_{vw,ew}_excess`
(100), `factors`. Balanced sample **Jul 1963–Oct 2026, 760 months**, zero
missing cells.

Validation reference values: PC1 variance share 81.7% (VW), PC11
annualised Sharpe 0.52; in-sample K=5 Sharpe PCA 0.90, RP-PCA γ=10 1.28,
FF6 1.15; expanding OOS 2000–2026 Sharpe PCA 0.53, RP-PCA 0.66, FF6
0.72, Kozak 0.48, ridge 0.77, lasso 0.72; EW RP-PCA OOS 1.27.

Caveats: French breakpoints/portfolios include financials/utilities for
most sets, sorts mostly annual end-June (momentum/reversal monthly), NYSE
breakpoints — French construction taken as given, which is itself one of
the paper's "choices". EW loads heavily on microcaps. FF factors and
French test assets share construction, flattering FF on French assets
relative to Kozak assets (notebook §5).

## Cache layout (created by the fetcher, not shipped)

```
factor_zoo_cache/
  raw/        downloaded .7z/.zip originals (24 files, ~9 MB)
  extracted/  monthly/ret10_<anomaly>.csv (40 anomalies used)
              SCS-anom-monthly-Feb18/managed_portfolios_anom_50.csv
```

Delete the cache to force a fresh download. `fetch_data.py --out panels/`
additionally writes the built panels (parquet, or CSV without pyarrow) for
local use.

## Future phase (not built)

Post-2019 extension of the 370, EW NYSE deciles, raw characteristics and
per-name methods (IPCA, characteristic-space lasso, missing-data
imputation) need CRSP/Compustat (WRDS, institutional access) or Kozak's
signals panel (EW only, screened universe). Chen–Zimmermann
(openassetpricing.com) and JKP (jkpfactors.com) portfolio factors are the
cheap named-zoo add-on. Free stock-level approximations (Tiingo/Yahoo +
EDGAR) are survivorship-biased and not recommended as a CRSP substitute.

## Licensing

Ken French data free for research; cite Kenneth R. French and the data
library. Kozak data: no licence stated; cite the papers in the readmes.
Publish code and results, not raw files from either source.
