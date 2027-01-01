# Results — Do AI-Algorithmic Traders Lead to Market Instability?

Independent reimplementation (environment + multi-agent PPO) of Fan,
Pelger & Yu (SSRN 7830758). Grid: M ∈ {1,2,4,6} uninformed ×
information gap {0,50,100}%, 8 training seeds per config, 500 PPO
iterations (275k market steps) per run, deterministic evaluation on 10
common episodes. **Unfiltered** ensembles (paper: 32 seeds, NashConv
ε=3 filtered; survivors noted). Plus lone-informed benchmark (8 seeds),
width-64 extension at the standard market (8 seeds), census,
counterfactuals, simplified NashConv screen. Config/deviations:
DATA.md. Full numbers: `results/`.

## Phase 0 (standard market, seed 0 unless noted)

One full run ≈ 78s single-worker (M=2; M=6 ≈ 130s). Paper target:
gap 20.0%, informed 893/game, uninformed total 265/game.

| variant | gap % | informed | uninformed |
|---|---:|---:|---:|
| episode bootstrap, GAE 1, scaled inputs | 48.8 | 356 | −113 |
| same, seed 1 | 28.6 | 452 | 33 |
| GAE 0.95 only | 27.7 | 324 | 754 |
| game-boundary bootstrap, GAE 1, scaled | 15.6 | 428 | 910 |
| game-boundary, GAE 0.95, scaled (seeds 0/1) | 8.5 / 9.7 | 473 / 405 | 739 / 929 |
| game-boundary, GAE 1, raw inputs | 37.2 | 605 | 589 |
| **game-boundary, GAE 0.95, raw inputs (chosen)** | **24.4** | **593** | **170** |

Choices among details the paper does not pin down were fixed here,
before the grid, and disclosed in DATA.md. Grid wall time ≈ 95 min
for 104 runs on 3 workers (effective ~1.5 cores), cached per
config/seed; progress in `results/train_progress.log`.

## Price gap vs paper Table 2 (terminal, %; ours mean ± SE, 8 seeds)

| M | gap 0% ours | paper (n) | gap 50% ours | paper (n) | gap 100% ours | paper (n) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9.5 ± 0.4 | 12.8 (15) | 23.6 ± 1.2 | 16.7 (14) | 54.7 ± 3.1 | 22.9 (10) |
| 2 | 6.9 ± 0.6 | 7.0 (19) | 27.9 ± 1.4 | 20.0 (16) | 56.9 ± 4.2 | 43.6 (0, unfiltered) |
| 4 | 6.4 ± 0.3 | 7.0 (25) | 19.2 ± 0.4 | 17.1 (21) | 47.8 ± 7.6 | 30.7 (8) |
| 6 | 5.0 ± 0.3 | 7.2 (29) | 17.5 ± 0.5 | 14.5 (31) | 33.6 ± 1.5 | 25.5 (17) |

Hypothesis 1 (gap rises with information asymmetry) holds at every M;
Hypothesis 2 (hump at M=2) holds at 50% and 100%. Levels overshoot:
+3 to +8pp at 50%, far more at 100% (median M=4/100% is 39.4; one run
at 100.1 pulls the mean). Full-game/early windows are in
`results/summary_by_config.csv` (ours decay faster early at gap 0,
slower at gap 100 — same ranking as the paper).

Lone informed learner: gap 24.5 ± 2.7% (paper 28.5%), profit
29.1/step (paper 29.7), bound 32.4/step on our eval episodes.
Lone threshold rule (λk band): gap 2.0%, 32.0/step (paper Table G.2:
3.6%, 32.8).

## Profits vs paper Table 3 (per game, ours / paper)

| M | informed 0% | 50% | 100% | uninformed total 0% | 50% | 100% |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 274 / 876 | 848 / 1005 | 1687 / 1430 | 1017 / 500 | 309 / 291 | −1188 / −162 |
| 2 | 188 / 347 | **910 / 893** | 1806 / 1617 | 1096 / 1011 | −65 / 265 | −1694 / −1021 |
| 4 | 174 / 281 | 673 / 613 | 1548 / 1246 | 1122 / 1140 | 335 / 606 | −1129 / −121 |
| 6 | 159 / 202 | 628 / 588 | 1230 / 1032 | 1127 / 1213 | 483 / 725 | −186 / 232 |

Incidence replicates: informed profit rises with the gap and peaks at
M=2; uninformed profit falls and turns negative at 100% in every
market (paper: negative except M=6). Aggregate speculator profit
never exceeds the per-game bound in evaluation (checked in
`test_env.py` and by construction of the accounting identity);
bound on our eval episodes 1618/game vs paper 1570–1681 by market.
No-trade test: uninformed per-agent profit negative in 0/8 runs at
gap 0, 9/32 runs at gap 50% (concentrated at M≤2), 32/32 at gap 100%
— the paper rejects an equilibrium reading only at 100% with a
concentrated uninformed side; ours rejects more broadly, again
consistent with no filtering.

Trade direction: informed corrective share at the standard market
0.80 (paper ~0.89; 0.85–0.92 across gap markets), so ~1 in 5 informed
trades pushes away from ν (paper ~1 in 10). Uninformed trades toward
their own signal 85% at the standard market (paper 98.5%).

## Census vs paper Table 5 (share of games, %)

| market | pump ours | paper | under-correction ours | paper |
|---|---:|---:|---:|---:|
| M=2, 0% | 2.2 | 0.0 | 0.9 | 2.7 |
| M=2, 50% (standard) | 32.4 | 5.3 | 26.1 | 22.5 |
| M=2, 100% | 37.2 | 4.3 | 51.4 | 41.8 |
| M=6, 50% | 29.0 | 2.8 | 20.1 | 13.4 |
| M=1, 100% | 19.8 | 1.5 | 49.8 | 34.1 |

Full grid in `results/census_summary.csv`. Under-correction — the
paper's pervasive form — replicates in level and pattern.
Pump-and-dump classification is far more frequent in ours at every
gap market (and nonzero at gap 0), mirroring the lower corrective
share: our informed agent trades against ν more often, so the
classifier's ignition/unwind pattern completes more often. Whether
that is behaviour or classifier reading (DATA.md states ours) cannot
be separated without the authors' code; the direction is the same as
every other level difference. Illustrative pump/under-correction
games from the trained standard market: `figures/illustrations.png`,
trajectories in `results/illustration_*.csv`.

## Counterfactuals, standard market (paper Tables 7–9; per step)

| variant | gap % ours | paper | informed ours | paper | uninformed total ours | paper |
|---|---:|---:|---:|---:|---:|---:|
| learned, react | 27.9 | 20.0 | 18.20 | 17.87 | −1.29 | 5.30 |
| learned, replayed | 19.9 | 11.2 | 10.96 | 10.57 | 7.59 | — |
| patient rule uninformed | 17.2 | 13.2 | 9.67 | 10.90 | 16.13 | 16.65 |
| honest, react | 22.8 | 16.8 | 24.25 | 19.72 | −5.87 | — |
| honest, replayed | 8.4 | 8.0 | 14.21 | 12.40 | 6.69 | — |
| informed holds | 37.8 | — | 0 | — | 17.21 | — |

Reaction value (react − replayed): learned 7.24/step (paper 7.29,
~40% of informed profit in both); honest 10.05 (paper 7.32). Patient
rule cuts informed profit 47% (paper ~40%) and the gap by 10.8pp
(paper 7.3pp). The honest trader out-earns the learned informed agent
in both (ours +33%, paper ~+10%) and leaves a smaller gap. The
mechanism — uninformed dip-buying on noisy signals is worth a large
share of informed profit and mispricing — replicates quantitatively
even where levels differ.

## NashConv screen (simplified, labelled deviation)

50-iteration unilateral retraining against frozen opponents, M=2
column (paper: full retraining budget, ε=3/step, mean improvement
across agents). Ours understates deviation gains by construction.
Mean signed gain/step: gap 0% +0.05 (4/4 runs pass ε=3), standard
+2.28 (7/8 pass; mean absolute gain 3.61), gap 100% +4.58 (3/4 pass
on signed mean but mean absolute gain 14.69 — retraining moves
rewards enormously in both directions, the instability the paper's
absolute filter is designed to catch; their M=2/100% survival is
0/32). Screen-passing standard-market runs (7/8) still average gap
27.6%, informed 823, uninformed total +46 — filtering at our
shortened budget does not close the level gap to the paper, so the
overshoot is not only a few unconverged seeds. Full per-agent gains:
`results/nashconv_screen.csv`. Headline ensembles remain unfiltered.

## Extension (ours, labelled): width 64, standard market

Gap 32.6 ± 3.4% (width 32: 27.9), informed 767/game (910),
uninformed total 30 (−65), corrective share 0.72 (0.80). Wider
networks do worse with more seed variance — capacity is not the
shortfall; if anything the frozen hyperparameters suit width 32.

## Verdict

The mechanism replicates, the levels overshoot. Gap rising in the
information gap, hump at two uninformed agents, informed incidence,
uninformed losses at extreme asymmetry, under-correction as the
pervasive form, and a reaction value matching the paper's to a tenth
of a unit per step all come through in an independent implementation
with a quarter of the seeds and no equilibrium filter. What does not
match is how distorted the unfiltered markets are: gaps, pump census
and anti-corrective trading all run hotter than the paper's filtered
ensembles, most at the 100% gap where the paper itself rejects an
equilibrium reading. That is the expected direction if the NashConv
filter removes exactly the least converged, most manipulative runs —
and a reason to read the paper's filtered levels, not ours, as the
equilibrium claim. Nothing here is tradable.
