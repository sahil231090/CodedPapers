# Field theory and intrinsic metric of the implied volatility surface

Replication of Le Coz, Ioselevich & Bouchaud, arXiv:2612.25552, on SPX options 2021–2023 (one of the paper's own 3-year windows).

The paper models daily implied-volatility changes on a 9×17 grid (1–9 months × normalised moneyness −0.8…+0.8) as an elastic field in warped coordinates. Five parameters — two stiffnesses (μ, ν), a maturity warp (ψ), a strike warp (α) and an axis coupling (χ) — reproduce all 11,628 pairwise correlations of surface moves.

## Result

| | μ | ψ (mo) | ν | α | χ | κ=μψ | R_θ | R_x | RMSE |
|---|---|---|---|---|---|---|---|---|---|
| This replication, SPX 2021–2023 | 0.415 | 0.823 | 0.296 | 1.966 | 0.233 | 0.342 | 0.575 | 0.694 | 1.67pp |
| Paper, SPX full sample | — | 0.052 | — | 1.71 | +0.08 | — | ~0.65 | ~0.59 | 1.0pp (equities) |

Fit error is at the sampling-noise floor for a 3-year window (split-half noise 1.48pp). Fit-by-year: α falls 2.81 → 2.03 → 1.15 across 2021–2023 while κ and the widths stay stable.

**Key replication lesson:** IV must be inverted from option mid prices, as the paper does from closing prices. Vendor-supplied IV (OptionsDX) is stale enough to destroy the fit (strike-neighbour correlation 0.956 vs the paper's 0.996–0.998; RMSE 10.9pp vs 1.67pp).

**[View the executed notebook with all outputs](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/implied-volatility-field-theory/spx_vol_surface_fit.html)** — plots, tables and animations, no setup needed.

## Watch it move

![IV surface, monthly 2021-2023](iv_surface.gif)

![Daily IV change, fortnightly frames](iv_change.gif)

## Contents

- `iv_surface.gif`, `iv_change.gif` — surface and daily-change animations.
- `spx_vol_surface_fit.html` — executed notebook rendered to HTML (all outputs).
- `spx_vol_surface_fit.ipynb` — executed notebook (outputs saved); — the full walkthrough: paper explainer, data summary, IV surface and animated surface/change dynamics, coordinate transformation, optimisation, parameter comparison vs the paper, fit-by-year stability. Open in Colab and Run all.
- `fit_spx_vol_surface.py` — gridding, empirical correlation (noise-corrected), five-parameter fit. `python fit_spx_vol_surface.py --demo` runs a synthetic recovery test.
- `optionsdx_loader.py` — loads OptionsDX end-of-day archives into the fit's input format (forwards/rates recovered from put–call parity).
- `convert_to_parquet.py` — converts OptionsDX archives to one analytics-friendly Parquet file per quarter.

## Data

Not included. SPX end-of-day chains 2021–2023 are free from [OptionsDX](https://www.optionsdx.com/product/spx-option-chain/). Convert with `convert_to_parquet.py` into `data/parquet/`, or point the notebook's data cell at your own Parquet folder. Drop any vendor IV column before fitting.

## Simplification vs the paper

The model correlation uses the continuum kernel ρ = R·K₁(R) instead of the paper's discretised lattice operator. The paper reports the lattice is within ~0.6% of its continuum limit, so fitted correlations are comparable; individual parameter values (especially μ, ν) may differ slightly from their lattice tables.
