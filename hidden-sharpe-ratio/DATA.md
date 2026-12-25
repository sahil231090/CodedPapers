# Data — The Hidden Sharpe Ratio (analogue replication)

The paper's exact test assets (5,000 ReLU random-feature managed portfolios
from the stock-level Jensen–Kelly–Pedersen characteristic panel × CRSP
returns, 1963–2025) require WRDS. This replication uses free
sorted-portfolio panels as labelled analogues. Everything below is
public-fetch; no raw data is redistributed in this folder beyond derived
result tables in `results/`.

## Sources

### JKP Global Factor Data — CC BY-NC 4.0
Jensen, Kelly & Pedersen. Bulk files, no key, from `data.jkpfactors.com`:

- US monthly EW long-short factors:
  `https://data.jkpfactors.com/public/%5Busa%5D_%5Ball_factors%5D_%5Bmonthly%5D_%5Bew%5D.zip`
  (153 names incl. themes/market, 1926–2025; excess returns, USD)
- US monthly EW tercile portfolios:
  `https://data.jkpfactors.com/public/portfolios/%5Busa%5D_%5Ball_factors%5D_%5Bmonthly%5D_%5Bew%5D.zip`
  (459 = 153 × pf ∈ {1,2,3})
- Size-group factors (Phase 2), one zip per factor × size:
  `https://data.jkpfactors.com/public/factor/%5Busa%5D_%5B{factor}%5D_%5B{mega|large|small|micro}%5D.zip`
  Factor list from `https://data.jkpfactors.com/public/availability.json`
  (`factor_sizes.usa`). There is no all-ex-micro file.
- Publication years for the post-2004 test: factor-details spreadsheet in
  `github.com/bkelly-lab/jkp-data`.

Stock-level characteristics are WRDS-only (stated on jkpfactors.com) —
that is the exact-replication blocker.

### OSAP Chen–Zimmermann — CC BY 4.0
Open Source Asset Pricing, Hugging Face `OpenSourceAP/CrossSection`:

- `Portfolios/Full Sets Alt/PredictorAltPorts_DecilesEW.parquet`
- `Portfolios/Full Sets Alt/PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet`
  (liquidity screen ME > NYSE 20th percentile — the ex-micro analogue)
- `SignalDoc.csv` (publication years)

Resolve URL pattern:
`https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/main/<path>`
(URL-encode spaces). Returns are **raw percent**; subtract French RF and
divide by 100. The `LS` portfolio column is excluded from the primary
decile panel (including it is a labelled sensitivity: LB 7.09 vs 6.16).
Firm-level predictors ship without stock returns, so managed/random-feature
portfolios cannot be formed from OSAP alone.

### French data library
`https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip`
— RF for excess-return conversion of OSAP panels.

### Authors' code (validation oracle only)
`github.com/DjoFE2021/HiddenSharpeRatio`, MIT licence. Used to validate
the independent estimator in `scripts/estimator.py` on shared inputs
(`results/oracle_validation.csv`); not copied, no data in that repo.

## Build

The notebook fetches the four headline panels itself into
`hidden_sharpe_data/` (cached) and builds:

| Panel | Construction | Complete-case P, 1963–2025 |
|---|---|---|
| JKP factors | pivot `date × name`, excess | 138 |
| JKP terciles | pivot `date × (name, pf)`, excess | 412 |
| OSAP deciles | pivot `date × (signal, port≠LS)`, %/100 − RF | 975 |
| OSAP liq20 ex-micro | same, liquidity-screened file | 700 |

Month-end alignment throughout; complete-case columns within each sample
(full 1963–2025, last 240m, rolling T=240 with 6-month step). Complete-case
selection favours older signals — a documented analogue limitation.

Phase 2 panels (size groups, expanding real-time sets, P-matched draws,
ridge OOS) are built by `scripts/phase2_download.py`, `scripts/phase2.py`
and `scripts/phase2_matched.py`; their derived tables are cached in
`results/phase2_*.csv` and loaded by the notebook. The Appendix M
simulation (`scripts/simulate.py`, reduced draws vs the authors' 2,000)
is cached in `results/simulation_summary.csv`.

## Traps found while collecting

1. **z-grid scaling**: `z_i = (P/T) * zrel_i * lbar` with
   `lbar = tr(R'R/T)/P` (authors' code). The paper text's bare
   $z\in[10^{-4},10^{-1}]$ is in average-eigenvalue units.
2. **Uncentred spectrum**: the resolvent uses eigenvalues of $R'R/T$ with
   Sherman–Morrison recovery of $\theta$; centred eigenvalues give NaN
   bounds at small $z$ when $P>T$.
3. **JKP "factors" ≠ paper's linear portfolios**: jkpfactors.com LS
   factors are sorted long-short portfolios, not the paper's
   $N^{-1}X'R$ managed portfolios.
4. **OSAP returns are raw percent**, JKP returns are excess decimals —
   mixing them without RF conversion corrupts the mean vector.
5. **Corner branch**: when the subdiagonality upper bound falls below the
   benchmark lower bound, UB point = LB at smallest $z$; only the upper
   confidence limit carries information. Finite-sample LB point can
   slightly exceed UB point (OSAP deciles 6.16 vs 6.02); CIs still bracket.
6. **P confound**: analogue $P$ grows with characteristic sets and sort
   granularity, unlike the paper's fixed $P=5{,}000$ — always P-match
   before attributing increments to nonlinearity or vintage.

## Licensing / attribution

JKP data CC BY-NC 4.0 (non-commercial, attribution); OSAP CC BY 4.0;
French library free for research with attribution; authors' code MIT
(oracle only). Paper: Chernov, Kelly, Malamud & Schwab, "The Hidden
Sharpe Ratio" (Oct 2026, SSRN 7679420). Derived result tables in
`results/` are this replication's own output.
