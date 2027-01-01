# Data — simulation config and provenance

There is no external dataset. The market is simulated from the model in
Fan, Pelger & Yu, "Do AI-Algorithmic Traders Lead to Market Instability?"
(SSRN 7830758, December 2026 draft), reimplemented independently from the
paper text in `ai_traders.py`. Anyone can rerun everything from this
folder: `python test_env.py`, then `python train_grid.py --grid --seeds 8
--workers 4`, then `python analyse.py`. CPU PyTorch is the only
non-standard dependency. Results are cached per (config, seed) in
`results/cache/` during training; reruns resume from cache. The
cache (trained policies, ~25MB) is not shipped in this folder;
retraining recreates it.

## Model as implemented (paper Sections 2–4, Appendix D)

- Episode = 10 games × T = 50 steps. Fundamental ν₀ = 1000. At each game
  boundary positions liquidate at ν, the price resets to the old ν, and
  ν jumps by Uniform(−100, 100). The initial price is uniform within 100
  of ν₀. Mean absolute initial mispricing E|γ| = 50.
- One informed agent, capacity k = 2 of total 16 lots/step, observes ν.
  M uninformed agents share the remaining 14 lots equally
  (k = 14/M), each with a fresh private signal ν + ε per game,
  ε ~ N(0, φ²), φ = 0 / 25 / 50 for information gap 0% / 50% / 100%
  (φ relative to E|γ| = 50). Standard market: M = 2, gap 50%.
- Price p_t = p_{t−1} + λ z_t, λ = 1, z_t = sum of orders; orders
  execute at the post-impact price p_t. Continuous action a ∈ [−1, 1]
  maps by thresholds ±1/3 to orders {−k, 0, +k}. Position cap ±500k
  (never binds: max attainable is 50k). Cash c₀ = 2,000,000 per episode,
  no funding constraint; cash persists across games within an episode.
- Observation: the 23 variables of the paper's Table 1 — price and
  gross-volume deviations from moving averages at horizons
  {2, 3, 5, 10, 20, 35} (volume scaled by 1/1000), Hodrick–Prescott
  trend change and noise at λ_HP ∈ {10³, 10⁵, 10⁷}, time remaining
  1 − t/T, 100·(p/ν_obs − 1), position/(500k), cash/c₀ − 1,
  account/B₀ − 1 with B₀ the account value at the start of the game.
  All features use trailing data only, at the pre-trade price p_{t−1}.
- Shaped reward R_t = x_t·(ν_obs − p_t), terminal step adds
  (ν − ν_obs)·X_T; discount γ = 1 (paper Proposition 4: cumulative
  shaped reward equals realised trading profit pathwise — verified in
  `test_env.py`, together with the aggregate profit bound
  T/(T+1)·(ν − p₀)²/(2λ) and zero-sum against the market maker).
- PPO per agent: Beta policy on [−1, 1], independent 5-hidden-layer MLP
  width 32, ReLU, separate policy and value networks, batch 550 market
  steps, 3 epochs, 500 iterations = 275,000 market steps per run,
  clip 0.35. Learning rate / entropy coefficient: informed
  3.4e-4 / 1.7e-4, uninformed 4.1e-4 / 1.9e-3 (the paper's frozen
  configuration). All agents learn simultaneously; no parameter,
  experience or reward sharing.
- Evaluation: policies frozen, deterministic (Beta mean) actions, 10
  common evaluation episodes (seed 20261231) shared across configs and
  training seeds — same fundamental path and same signal z-draws,
  scaled by φ. Price gap = mean |p_t − ν| over the last 5 steps of
  each game, as % of E|γ| = 50 (paper eq. 9); full-game and early
  (steps 1–15) windows also recorded. Profits are per game.

## HP filter implementation

Exact, no approximation. At each step the filter is applied to the
trailing price history of the whole episode (across games, including
each game's starting/reset price) and the last trend value H_t, its
change H_t − H_{t−1} within that application, and the noise
p_{t−1} − H_t are read off. The trend solves (I + λ_HP D′D)h = p, so
the endpoint is a fixed linear functional of the history; we precompute
those endpoint weight vectors for every history length ≤ 512 and each
λ_HP by banded Cholesky solves once, then each step is a dot product.
`test_env.py` checks the weights against a direct dense solve.

## Documented deviations from the paper's setup

The paper trains with RLlib PPO v2 and reports the frozen values above;
several implementation choices are not pinned down in the text. Ours,
each labelled where it could move numbers:

1. **Ensemble size.** Paper: 32 seeds per config, NashConv-filtered
   (survivors in their Table E.1). Ours: 8 seeds per config,
   **unfiltered**, plus a simplified retraining screen on a subset
   (see RESULTS.md) and the exact no-trade test. Our means are
   therefore not the paper's filtered means; seed spread is reported
   so the comparison is honest. The (M=2, 100%) cell is unfiltered in
   the paper too (no survivor), which makes that cell directly
   comparable in kind.
2. **Value bootstrapping at game boundaries.** The paper's episode is
   10 games and the objective is profit per episode, which is the sum
   of per-game profits; the observation carries time within the game
   but no episode clock. We therefore treat each game as the unit for
   value bootstrapping (no bootstrap across the liquidation/reset
   boundary) and use GAE λ = 0.95. The batch size 550 = 11 games is
   consistent with the game being the training unit. Phase-0
   diagnostics (RESULTS.md) showed bootstrapping across games makes
   the value target nearly unlearnable and training unstable, and
   GAE λ = 1 leaves return-to-go variance dominant. Observations
   enter the networks raw, exactly as Table 1; a diagonal input
   conditioning variant was tested in phase 0 and rejected because it
   made the uninformed agents far more effective than in the paper.
   These choices among details the paper does not pin down were made
   after phase-0 diagnostics on the standard market only, before the
   grid was run, and are disclosed here rather than hidden.
3. **Reward scaling for learning.** Rewards are multiplied by 0.01 in
   the PPO update only (advantages are also standardised per batch);
   all reported profits are unscaled. This rescales the entropy bonus
   relative to the policy gradient compared with an unscaled
   implementation.
4. **Unspecified PPO details.** Minibatch 128 (shuffled) within the
   550-step batch, 3 epochs (uninformed agents updated jointly with
   stacked weights and shared minibatch indices — same algorithm up
   to index sharing, since their parameters are independent given
   the rollout); value-loss coefficient 0.5;
   Adam; gradient-norm clip 0.5; orthogonal init, policy head gain
   0.01 with α = β = 2 at init (α, β = softplus(raw) + 1); value and
   policy share one optimiser per agent. "Five-layer MLP" is read as
   five hidden layers of width 32.
5. **Moving-average convention.** Price/volume MA deviation is
   p_{t−1} minus the mean of the m prices before it, per game, zero
   until m+1 prices exist in the game. The paper's Table 1 formula and
   "zero in the first m+1 steps" note admit an off-by-one reading;
   this is ours.
6. **Account feature timing.** Account value uses the pre-trade price
   p_{t−1}; B₀ is cash at the start of the game (position is zero).
7. **Census reading.** Pump-and-dump / under-correction classification
   follows the paper's Section 5.2 rules as written; where the text is
   ambiguous (which overshoot side, profit valued at the observed
   pre-trade price) our reading is in `classify_game` and stated in
   RESULTS.md. Census is run on 100 evaluation episodes for the
   standard market and the M = 2 column, 10 episodes elsewhere,
   against the paper's 100 episodes for every market.

## What is not replicated

Market-power sweep (informed capacity share), two-informed competition,
SHAP feature importance, the illustrative Q-learning game, robustness
variants (order grid, λ sweep, terminal-reward pilot, two-stage
training), and the full NashConv filter at the paper's scale. The
counterfactuals we do run are the frozen/replayed-uninformed,
patient-rule replacement and honest-trader experiments at the standard
market (paper Tables 7–9), plus the no-trade test on every config.
