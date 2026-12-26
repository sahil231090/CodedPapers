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
