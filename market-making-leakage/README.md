# Market making and informed trading: leakage of information

Explained and simulated: Álvaro Cartea, Adrien Mathieu &
Leandro Sánchez-Betancourt, *Market Making and Informed Trading:
Leakage of Information and Adverse Selection* (SSRN 7808482,
University of Oxford, December 2026).

**Run it:** [Open in Colab](https://colab.research.google.com/drive/1w2wUMV59U3-FkMyEbDnpcLmRtO7Ndda0)
— self-contained, no data download, seeded, ~40s run-all.
**Read it rendered:**
[market_making_leakage.html](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/market-making-leakage/market_making_leakage.html)

This paper is **all theory** — a model, equilibrium
characterisation, and numerical illustration at one chosen
parameter set. There is no market data and nothing is calibrated
to a real book, so this folder replicates the maths and the
simulations rather than an empirical result.

## The idea

A monopolist market maker can pay to see the same drift signal
α an informed trader trades on. Using it means skewing her
quotes by β^α·α — but the skew is visible, so it leaks her
information to him. The paper prices that trade-off (the
*shadow price* of the signal):

- **Inventory skew substitutes for information.** His buying
  shorts her; skewing quotes against her inventory (β^Q) gives
  him price impact without seeing α at all. With the signal,
  the optimal half-spread roughly halves and β^Q shrinks.
- **Leakage can make perfect information worthless.** The
  noisier his own signal, the more he learns from her quotes.
  In the limit where he has no private information, any
  β^α > 0 creates the adverse selection she is avoiding, so
  the optimal β^α = 0 and the shadow price is exactly zero.

## The optimisation, step by step

![Optimisation walkthrough](optimisation_walkthrough.gif)

The optimiser walking the exact $J^M(\beta^0,\beta^\alpha)$ surface:
**(1)** no signal, optimise $\beta^0$ alone ($\to1.41$, $J^M\approx5.89$);
**(2)** unlock skew $\beta^\alpha$ — $\beta^0$ collapses as protection
moves from spread to skew; **(3)** joint optimum from a far corner
($(0.62,0.31)$, $J^M\approx7.21$, flat ridge in $\beta^0$);
**(4)** leak limit $\varepsilon_I=\infty,\varepsilon_M=0$ — any
$\beta^\alpha>0$ publishes $\alpha$, so the optimum jumps to the
$\beta^\alpha=0$ boundary, $(\beta^0,\beta^\alpha)=(0,0)$,
$J^M=8.31$. The same animation is an interactive player in §7b of
the notebook (Colab).

## Replication results vs the paper

Clean case (β^Q = 0, no inventory penalties — closed form,
Corollary 4.4, by quadrature):

- Optimum (β⁰, β^α) = **(0.621, 0.307)**, J^M = 7.213 vs
  5.885 without the signal, **shadow price 1.328**. The paper's
  Table 1 gets 1.236 once β^Q is also optimised — the gap is
  exactly the substitution effect. Their Table 2 point
  (0.520, 0.313) sits only 0.17% below our J^M optimum: β⁰ is
  on a flat ridge, β^α ≈ 0.31 is the pinned-down control.
- **Table 2 leakage grid** (noisy signals, Kalman–Bucy
  filters) by exact quadrature: shadow prices run ~0.05–0.10
  below the paper's (mean diff −0.079; e.g. 1.307 vs 1.410 at
  ε_I = ε_M = 0.5), β^α ≈ 0.31 matches, and the pattern
  reproduces — including the ε_I = 3 non-monotonicity where a
  noisier signal for her *raises* its value because it leaks
  less (0.813 → 0.831 as ε_M goes 0.5 → 1).
- **Zero-value limit** verified: baseline J^M = 8.312, best
  forced β^α > 0 gives 7.212 — shadow price exactly 0.
- **Inventory-skew Monte Carlo** (labelled approximation in
  the notebook): β^Q = 0.191 without the signal recovers
  J^M 5.91 → 6.34; with the signal β^Q adds only
  7.48 → 7.55.
- **What-if:** time-varying β^α(t) = A(t) would shut informed
  trading down entirely (J^M = 8.312, shadow price
  1.33 → 2.43) — the paper's constant-linear-quote restriction
  is doing enormous work.

- **Order-flow mix at the equilibrium** (notebook §7c): expected
  gross quantity is **14.3% informed / 85.7% uninformed**
  (1.00 vs 5.96 over the horizon), but U-shaped in time —
  ~22% informed at $t=0.25$, ~0% mid-horizon where $A(t)$
  decays through $\beta^\alpha$ and the skew exactly taxes his
  edge, ~38% near $T$ where constant skew over-taxes the
  remaining signal value. Realised mix is path-dependent
  (seeded sample path: 7.0% informed); §7c shows expected and
  sample-path stacked mix, absolute flows, and $\alpha_t$/$S_t$
  side by side. Standalone: [`flow_mix.py`](flow_mix.py).
- **Pathwise PnL for all three parties** (notebook §7d): the
  decomposition $\Pi_M=R_U-\Pi_I$, $\Pi_U=-R_U$ holds on every
  path (zero-sum), and 20,000 seeded paths recover the §7 means
  (maker 7.17, informed 0.43, uninformed −7.61). A 3×3 figure
  puts PnL histograms on the diagonal, PnL scatter in the upper
  triangle, and stock price paths, order-weighted execution
  price vs fundamental, and total gross volume (mean 6.94) in
  the lower triangle. Maker PnL correlates −0.96 with
  uninformed PnL and only −0.28 with informed PnL; informed
  PnL is heavily right-skewed (median 0.15 vs mean 0.43).
  Standalone: [`pnl_3x3.py`](pnl_3x3.py).

## Two-agent RL rebuild: co-training converges to the equilibrium

[`market_making_leakage_nash.ipynb`](market_making_leakage_nash.ipynb)
([Colab](https://colab.research.google.com/drive/1YourLgDwklsGinA1_9EzYxObOsP7uIzR),
[rendered](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/market-making-leakage/market_making_leakage_nash.html))
rebuilds the game as-is with both sides learning: the market
maker agent commits constant $(\beta^0,\beta^\alpha,\beta^Q,\kappa)$
($\kappa\ge\kappa_0$), the informed agent controls buy/sell
speeds every step, alternating best response from away from the
optimum. It converges to the theoretical clean-case equilibrium
$(0.611,0.307,0,0.070)$ vs $(0.621,0.307,0,0.07)$, $J^M$ 7.22 vs
7.213, Nash gap $\approx0$; $\kappa$ is pushed to its lower
bound, rediscovering homogeneity. Two further regimes converge
too: strong/persistent signal
($\sigma_\alpha=7.5,\eta_\alpha=0.15$) learned
$(1.25,0.305,0.001,0.07)$ vs theory $(1.266,0.308,0,0.07)$,
Nash gap $-0.06$; weak/fast signal
($\sigma_\alpha=3.5,\eta_\alpha=0.7$) learned
$(0.12,0.303,0,0.07)$ vs $(0.134,0.302,0,0.07)$, gap $0.01$.

Parameter sensitivity (theory, re-optimised per value):
$\beta^{\alpha*}$ barely moves ($0.29$–$0.32$ across
$\sigma_\alpha,\eta_\alpha,k_0,\tilde\sigma_Z,\kappa_0$;
it is set by horizon $T$) while $\beta^{0*}$ absorbs
everything — rising with signal strength/persistence, and
hitting a corner at zero when uninformed flow is plentiful
($\tilde\sigma_Z\gtrsim59$) or very spread-sensitive
($k_0\gtrsim0.76$), where she gives the spread away and
defends with skew alone.

![J^M surface as sigma_alpha sweeps](jm_surface_sigma_alpha.gif)

![Informed speed and quotes as eta_alpha sweeps](speed_quotes_eta_alpha.gif)

![Co-training convergence, benchmark and cases A/B](convergence_cases.gif)


## Contents

- [`market_making_leakage.ipynb`](market_making_leakage.ipynb) —
  the notebook: game, signal/price paths, quote knobs,
  informed best response, FBSDE explainer, profit
  decomposition and J^M contour, shadow price vs σ_α,
  inventory-skew simulation, Kalman–Bucy filters, Table 2
  grid diffed against the paper, zero-value limit, caveats.
  Rendered: [`market_making_leakage.html`](market_making_leakage.html).
- [`market_making_leakage.py`](market_making_leakage.py) — the
  same computations as a standalone script.
- [`market_making_leakage_nash.ipynb`](market_making_leakage_nash.ipynb) —
  two-agent RL rebuild (above), with parameter sensitivity,
  two extra regimes and animations. Rendered:
  [`market_making_leakage_nash.html`](market_making_leakage_nash.html).
  Code: [`game.py`](game.py), [`train_nash.py`](train_nash.py),
  [`run_cases.py`](run_cases.py), [`sensitivity.py`](sensitivity.py);
  results: [`nash_results.json`](nash_results.json),
  [`cases_results.json`](cases_results.json),
  [`sensitivity.json`](sensitivity.json).
- [`jm_surface_sigma_alpha.gif`](jm_surface_sigma_alpha.gif),
  [`speed_quotes_eta_alpha.gif`](speed_quotes_eta_alpha.gif),
  [`convergence_cases.gif`](convergence_cases.gif) — animations above.
- [`optimisation_walkthrough.gif`](optimisation_walkthrough.gif) —
  the four-stage optimisation animation above (also §7b of the
  notebook as an interactive player in Colab).

Caveats: monopolist market maker, no filtering of α from order
flow, constant linear quotes. The mechanisms and comparative
statics are the result; the magnitudes are artefacts of the
chosen parameters.
