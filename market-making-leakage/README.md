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

## Three notebooks

1. **Theory** — [`market_making_leakage.ipynb`](market_making_leakage.ipynb)
   ([Colab](https://colab.research.google.com/drive/1w2wUMV59U3-FkMyEbDnpcLmRtO7Ndda0),
   [rendered](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/market-making-leakage/market_making_leakage.html)):
   the paper as-is, explained and simulated (above).
2. **Gradient-descent numerics** — [`market_making_gradient.ipynb`](market_making_gradient.ipynb)
   ([Colab](https://colab.research.google.com/drive/1O1eSZD0e7XWTSTUYcHIBkkvf3ZP1HJi0),
   [rendered](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/market-making-leakage/market_making_gradient.html)):
   no RL needed for the paper's constant-parameter game — the informed
   best response is closed-form, leaving a smooth strictly-concave
   two-variable quadrature objective. Nelder–Mead / gradient / Adam /
   L-BFGS-B from far starts all land on
   $(\beta^0,\beta^\alpha)=(0.621,0.307)$, $J^M=7.213$;
   alternating best response converges in 12 rounds (naive simultaneous
   best response diverges — shown); parameter sensitivity and the two
   extra regimes (strong/persistent, weak/fast) recomputed by
   re-optimisation. $\beta^{\alpha*}$ barely moves (0.29–0.32);
   $\beta^{0*}$ absorbs everything, hitting a zero corner when
   uninformed flow is plentiful or very spread-sensitive.
3. **Two-agent RL** — [`market_making_rl.ipynb`](market_making_rl.ipynb)
   ([Colab](https://colab.research.google.com/drive/1fAiWdFJqiny0KBOkHUEZyCnmaIltBl6X),
   [rendered](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/market-making-leakage/market_making_rl.html)):
   maker + informed both learning (uninformed flow exogenous),
   comparing SPSA alternating best response, PPO and SAC under
   intraday-block and state-dependent policies. Flexible makers shut
   the informed out ($J^I$ 0.02–0.17 vs 0.43 theory, share 4–8%).
   Block rankings are dominated by a $Z$-variance build/harvest cycle
   (SPSA-block $J^M=13.83$) — a formulation exploit of jumping
   parameters while uninformed volatility adjusts through its OU
   state, verified by independent cash+MTM audit and explained in the
   notebook. Cleanest economic result: SPSA state-dependent,
   $J^M=8.03$, $J^I=0.019$. SAC state-dependent fails outright
   ($J^M=1.53$).

![J^M surface as sigma_alpha sweeps](jm_surface_sigma_alpha.gif)

![Informed speed and quotes as eta_alpha sweeps](speed_quotes_eta_alpha.gif)

## Contents

- `market_making_leakage.ipynb` / `.html` / `.py` — theory notebook,
  rendered HTML, standalone script; `flow_mix.py`, `pnl_3x3.py`.
- `market_making_gradient.ipynb` / `.html` / `.py` — gradient-descent
  numerics; `gradient_results.json`, `gradient_sensitivity.csv`,
  `gradient_cases.csv`, `gradient_starts.csv`.
- `market_making_rl.ipynb` / `.html`, `rl_experiment.py` — two-agent
  RL comparison; `rl_results.csv`, `rl_audit_results.csv`.
- `optimisation_walkthrough.gif`, `jm_surface_sigma_alpha.gif`,
  `speed_quotes_eta_alpha.gif` — animations.

Caveats: monopolist market maker, no filtering of α from order
flow, constant linear quotes in the paper itself. The mechanisms and
comparative statics are the result; the magnitudes are artefacts of
the chosen parameters.
