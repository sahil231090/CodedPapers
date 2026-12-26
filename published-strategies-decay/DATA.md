# Data — When Do Published Trading Strategies Lose Their Edge? (Tan, SSRN 7753662)

Everything is free and public; no WRDS/CRSP/Compustat. The notebook and
`scripts/build_phase1.py` fetch all inputs themselves.

## Source: Open Source Asset Pricing (Chen & Zimmermann)

Release 2026.10, via the `openassetpricing` Python package
(`pip install openassetpricing`):

```python
import openassetpricing as oap
ap = oap.OpenAP()
doc = ap.dl_signal_doc("pandas")      # predictor metadata
op  = ap.dl_port("op", "pandas")      # original-paper LS portfolios
vw  = ap.dl_port("deciles_vw", "pandas")
liq = ap.dl_port("ex_nyse_p20_me", "pandas")
```

- Signal doc: 331 rows; filter `Cat.Signal == "Predictor"` → **212
  predictors** with `Year` (publication), `SampleStartYear`,
  `SampleEndYear`, journal, economic category, in-sample t-stat.
- Portfolio files are long-format (`signalname, port, date, ret, …`);
  keep `port == "LS"`, returns in **percent per month**, to Dec 2025.
  `op` = original-paper construction (212 predictors); `deciles_vw` =
  value-weighted deciles (179 predictors with data); `ex_nyse_p20_me` =
  liquidity-screen check.
- Licence: CC BY (attribution to Chen & Zimmermann / openassetpricing.com);
  raw downloads are not redistributed in this repo, only derived tables.

## Construction

Periods are assigned by **calendar year** against each predictor's own
dates:

| Period | Rule |
|---|---|
| Before sample (`pre`) | `year < SampleStartYear` |
| In sample (`in`) | `SampleStartYear ≤ year ≤ SampleEndYear` |
| After sample, before publication (`ps`) | `SampleEndYear < year ≤ Year` |
| After publication (`pub`) | `year > Year` |

Main spec: `ret` on `pre/ps/pub` dummies + predictor fixed effects, SEs
clustered by month. Scaled spec divides returns by the predictor's
in-sample mean and drops 4 predictors with in-sample mean < 0.1%/month.
Month-FE spec adds month fixed effects and drops months after Dec 2016
(no not-yet-published controls left). Stacked designs: cohorts by
publication year ≤ 2009 (165 treated, 28 groups), controls published
> 5 years later, ±5-year window, stack×predictor + stack×month FE;
sample-end version cohorts ≤ 2006 with still-in-sample controls.

## Traps

- **The publication year counts as not yet published**
  (`ps` includes `year == Year`). Putting the publication year in
  post-publication, and using pooled means instead of predictor FE,
  moves scaled decay from 55% to ~51% and breaks the calendar-time
  results — this was the one real divergence in our first pass.
- Estimator matters as much as periods: pooled period means ≠
  predictor-FE coefficients when predictors enter/exit at different
  calendar times.
- Month-FE identification dies after 2016: by then every predictor in
  the library is published, so there is no control group.
- Table 3's working-paper dates are hand-collected by the author via
  Crossref (116 predictors) and are **not** in OSAP or the appendix —
  documented gap, not replicated here.
- Sign conventions: the paper reports fall magnitudes; our coefficients
  are signed (negative = fall).

Research replication, not investment advice.

## Extension: JKP factors (`published_strategies_decay_jkp.ipynb`)

Same estimator, Jensen–Kelly–Pedersen factor library instead of OSAP.

- Factor returns (153 US equal-weighted monthly LS factors, decimals):
  `https://data.jkpfactors.com/public/%5Busa%5D_%5Ball_factors%5D_%5Bmonthly%5D_%5Bew%5D.zip`
  Long-format CSV (`name, date, ret, …`); pivot to month × factor.
  Licence CC BY-NC, attribution to Jensen, Kelly & Pedersen (2023) /
  jkpfactors.com; raw data not redistributed.
- Publication mapping: `factor_details.xlsx` from
  `https://github.com/bkelly-lab/jkp-data/raw/main/src/jkp/data/resources/factor_details.xlsx`
  — `abr_jkp` (all 153 factors), `cite` (original paper; year extracted),
  `in-sample period` (original sample window, inherited from the
  Hou–Xue–Zhang catalogue), `group`, `direction`.
- **Match rate 142/153 (92.8%)** with a citation year. The 11 without
  (`niq_be_chg1`, `niq_at_chg1`, `gp_atl1`, `ope_bel1`, `op_at`, `cop_at`,
  `saleq_gr1`, `ivol_capm_21d`, `ivol_hxz4_21d`, `iskew_capm_21d`,
  `iskew_hxz4_21d`) are lagged-denominator/change variants; excluded from
  the primary sample, no date invented. Full audit table:
  `results/jkp_mapping_audit.csv`.
- Period rules identical to OSAP above. One factor (`div12m_me`, pub 1979,
  sample to 1980) has publication before sample end: post-sample window
  empty, post-publication starts after sample end.
- Traps: JKP returns are decimals (×100 for %/month); signs are fixed by
  predicted direction and the factor set is the 2023 survivors — hindsight
  is embedded; `in-sample period` is the catalogue window for the
  characteristic, not necessarily the cited paper's headline-test window,
  which smears the post-sample window toward zero.
