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

## Does the model reproduce the paper's three stylised facts?

Checked numerically on this replication's fitted parameters (μ=0.415, ψ=0.823, ν=0.296, α=1.966, χ=0.233):

1. **Uniform level ≈89% of variance.** The model correlation matrix's first eigenvalue carries **89.7%** of total variance (paper's empirical value: 89.8%); the next two modes — maturity and strike tilts — carry 4.8% and 3.2% (paper: 4.4%, 3.6%). This emerges from the observed window being ~0.6 correlation lengths wide: stiff enough to move mostly as one piece, not so stiff that tilts vanish. Unlike a finite-factor model, the remaining tail is small but nonzero, so no direction is riskless.
2. **Power-law eigenvalue decay.** Log λ vs log rank over ranks 10–40 has slope **−2.33** on the model matrix, matching the empirical −2.33. This is structural, not tuned: daily increments accumulate shocks through the stiffness operator twice (ℒ⁻²), and in two dimensions that operator's spectrum is a power law whose exponent is fixed by dimension. No parameter controls the exponent — the five parameters only set where the decay starts.
3. **Asymmetric decorrelation.** This is engineered through the strike warp y(x) = (e^{αx}−1)/α with α>0: equal steps in x become exponentially larger steps toward the calls, so call-wing neighbours are effectively further apart and decorrelate faster. In this fit at 5 months, neighbour correlation is 0.9999 at the put wing (−0.8/−0.7), 0.9985 ATM and 0.9776 at the call wing (0.7/0.8). Caveat: with α=1.97 (vs the paper's 1.71) the model asymmetry in 1−ρ terms is stronger than the "~3× faster" correlation-length ratio the paper quotes — the warp buys the asymmetry at the price of making the deep put wing almost perfectly correlated, which is where some of the 1.67pp residual lives.

In short: fact 2 is derived, fact 1 emerges from the fitted stiffness scale, and fact 3 is built in through the coordinate warp — the paper's "intrinsic metric" claim that the field is uniform, but only in warped coordinates.
