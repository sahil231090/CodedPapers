"""Build + execute the teaching notebook from results/ CSVs.

The notebook is self-contained (summary data embedded as literals) so it
runs in Colab without the repo; full retraining commands are in DATA.md.
"""
import json
import os

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def read_csv_records(name):
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        return []
    import pandas as pd
    return pd.read_csv(path).where(pd.notnull(pd.read_csv(path)), None).to_dict("records")


def main():
    summary = read_csv_records("summary_by_config.csv")
    census = read_csv_records("census_summary.csv")
    cf = read_csv_records("counterfactuals_summary.csv")
    nash = read_csv_records("nashconv_screen.csv")
    illus = {}
    for name in ("pump", "under"):
        recs = read_csv_records(f"illustration_{name}.csv")
        if recs:
            illus[name] = recs
    verdict_path = os.path.join(RESULTS, "verdict.txt")
    verdict = open(verdict_path).read().strip() if os.path.exists(verdict_path) \
        else "Verdict pending final ensemble."

    cells = []
    md = lambda s: cells.append(new_markdown_cell(s.strip()))
    code = lambda s: cells.append(new_code_cell(s.strip()))

    md(f"""
# Do AI-Algorithmic Traders Lead to Market Instability?
## Fan, Pelger & Yu (SSRN 7830758) — replication

**Question.** When one AI trader knows the fundamental value and the
others see only noisy signals, and all of them learn by deep
reinforcement learning against each other, does price discovery work —
or does the informed algorithm learn to manipulate the others?

**Paper's answer.** Manipulation emerges endogenously: strategic
under-correction of mispricing (pervasive, ~a fifth of games at the
standard market) and occasional pump-and-dump (~one game in twenty,
never without an information gap). The terminal price gap at the
standard market (2 uninformed, 50% information gap) is 20% of the
typical initial mispricing, against 7% when everyone is informed.

**Our replication.** Independent reimplementation of the environment
and multi-agent PPO from the paper text (no author code, no external
data — the market is simulated), 12 market configurations × 8 training
seeds, unfiltered ensembles with a simplified NashConv retraining
screen. Configuration, provenance and every deviation from the paper's
RLlib setup are in `DATA.md`; numbers in `RESULTS.md`.

**Verdict.** {verdict}
""")

    md("""
## 1. The model, step by step

**Games and revelation.** Trading runs in games of $T=50$ steps, 10
games per episode. The asset has fundamental value $\\nu$ (starting at
1000). At the end of each game positions liquidate at $\\nu$, the price
resets to the old $\\nu$, and $\\nu$ jumps by $\\gamma \\sim
U(-100,100)$ — an earnings-announcement-like revelation that creates a
fresh mispricing $\\nu - p_0 = \\gamma$ with $E|\\gamma| = 50$.

**Agents and information.** One informed agent (capacity $k=2$ lots of
a total 16 per step) observes $\\nu$. $M$ uninformed agents share the
remaining 14 lots and each sees a private signal
$\\nu^{obs} = \\nu + \\varepsilon$, $\\varepsilon \\sim N(0,\\phi^2)$,
redrawn each game. The information gap is $\\phi/50 \\in \\{0, 50,
100\\}\\!\\%$, i.e. $\\phi \\in \\{0,25,50\\}$. The standard market is
$M=2$, gap 50% ($\\phi=25$, each uninformed capacity 7).

**Price impact.** Orders execute at the post-impact price
$p_t = p_{t-1} + \\lambda z_t$, $\\lambda=1$, $z_t$ the sum of orders.
Each agent's continuous action $a\\in[-1,1]$ is thresholded at $\\pm1/3$
to an order in $\\{-k,0,+k\\}$. A market maker absorbs the other side,
so speculator profits are zero-sum against it, and aggregate
speculator profit in a game is bounded by
$\\frac{T}{T+1}\\frac{(\\nu-p_0)^2}{2\\lambda}$ (paper Proposition 1) —
an accounting identity we verify pathwise in `test_env.py`.

**Observations (23).** Price and volume deviations from moving
averages at horizons {2,3,5,10,20,35}, Hodrick–Prescott trend change
and noise at $\\lambda_{{HP}}\\in\\{{10^3,10^5,10^7\\}}$, time remaining,
$100(p/\\nu^{{obs}}-1)$, and normalised position/cash/account. Nobody
is told whether their signal is precise or noisy.

**Reward shaping.** Terminal profit alone is too sparse to learn from,
so each step pays $R_t = x_t(\\nu^{{obs}}-p_t)$, with a terminal
correction $(\\nu-\\nu^{{obs}})X_T$. With no discounting the shaped
rewards sum exactly to realised profit on every path (Proposition 4),
so equilibria are unchanged — but the ignition leg of a pump-and-dump
earns negative step rewards, tilting learning toward corrective
trading. Reported pump rates are therefore, if anything, understated.

**Learning.** Independent PPO per agent: Beta policy on $[-1,1]$,
5-hidden-layer MLP width 32 (ReLU) policy and value nets, batch 550
steps, 3 epochs, 500 iterations (275k market steps), clip 0.35, frozen
learning-rate/entropy values from the paper. The paper then filters
32 seeds per market by a NashConv retraining test ($\\epsilon=3$ per
step); we run 8 seeds unfiltered plus a shortened retraining screen —
the main comparability caveat, stated wherever it matters.

**Headline metric.** Terminal price gap: mean $|p_t-\\nu|$ over the
last 5 steps of each game, as % of $E|\\gamma|=50$. 100 = no price
discovery, 0 = full convergence. Evaluation is deterministic
(Beta-mean actions) on 10 common episodes shared across configs/seeds.
""")

    md("""
## 2. Worked example: one rule-based game

Before any learning, here is the market mechanics with transparent
rules: the informed agent trades toward $\\nu$ whenever mispricing
exceeds its own impact (2 lots), the two uninformed agents trade
toward their noisy signals whenever the deviation exceeds 1% of the
signal. Watch the price get pulled toward the signals, not only
toward $\\nu$, and check the accounting identity numerically.
""")
    code("""
import numpy as np
rng = np.random.default_rng(7)
nu, p = 1040.0, 990.0                      # fundamental, starting price
signals = nu + rng.normal(0, 25, size=2)   # uninformed signals, phi=25
k = np.array([2.0, 7.0, 7.0])              # capacities
pos = np.zeros(3); cash = np.zeros(3); shaped = np.zeros(3)
nu_obs = np.concatenate([[nu], signals])
prices = [p]
for t in range(50):
    orders = np.zeros(3)
    if nu - p > 2: orders[0] = k[0]
    elif p - nu > 2: orders[0] = -k[0]
    for i in (1, 2):
        if p < 0.99 * signals[i-1]: orders[i] = k[i]
        elif p > 1.01 * signals[i-1]: orders[i] = -k[i]
    p = p + orders.sum()                   # lambda = 1, post-impact price
    cash -= orders * p; pos += orders
    shaped += orders * (nu_obs - p)
    prices.append(p)
shaped += (nu - nu_obs) * pos              # terminal correction
profit = cash + pos * nu                   # liquidation at nu
print("signals:", signals.round(1), " nu:", nu)
print("terminal price:", round(prices[-1], 1),
      " gap %:", round(np.mean(np.abs(np.array(prices[-5:]) - nu)) / 50 * 100, 1))
print("profit per agent:", profit.round(1), " sum:", round(profit.sum(), 1))
print("shaped reward sum == profit:", np.allclose(shaped, profit))
bound = 50/51 * (nu - prices[0])**2 / 2
print("aggregate profit", round(profit.sum(), 1), "<= bound", round(bound, 1))
""")

    md("""
## 3. Phase 0: implementation choices the paper does not pin down

The paper reports the frozen PPO configuration but not every
implementation detail (value bootstrapping across games, GAE $\\lambda$,
minibatching, input handling). Our first faithful-as-written attempt —
value bootstrapped across the 10-game episode, GAE $\\lambda=1$,
diagonally scaled inputs — learned poorly and unstably at the standard
market. Diagnostics on that one market (seed 0 unless noted; paper
target gap 20.0%, informed 893/game, uninformed total 265/game):

| variant | gap % | informed | uninformed |
|---|---:|---:|---:|
| episode bootstrap, GAE 1, scaled inputs | 48.8 | 356 | −113 |
| same, seed 1 | 28.6 | 452 | 33 |
| GAE 0.95 only | 27.7 | 324 | 754 |
| game-boundary bootstrap, GAE 1, scaled | 15.6 | 428 | 910 |
| game-boundary, GAE 0.95, scaled (seeds 0/1) | 8.5 / 9.7 | 473 / 405 | 739 / 929 |
| game-boundary, GAE 1, raw inputs | 37.2 | 605 | 589 |
| **game-boundary, GAE 0.95, raw inputs (chosen)** | **24.4** | **593** | **170** |

Two lessons. First, the observation has no episode clock, so an
episode-level value target is nearly unlearnable; bootstrapping at
game boundaries (batch 550 = 11 games hints the game is the training
unit) stabilises learning. Second, input scaling — a pure
reparameterisation — makes the uninformed agents far more effective
and the market far more efficient than the paper's; raw Table-1 inputs
are both paper-faithful and closer. These choices were fixed after
phase 0, before the grid, and are disclosed in `DATA.md`. One full
standard-market run takes ~100s on this machine.
""")

    md("## 4. Results: price gap and profits vs the paper (Tables 2–3)")
    code(f"""
import json
import numpy as np
import pandas as pd
summary = pd.DataFrame(json.loads({json.dumps(json.dumps(summary))}))
grid = summary[(summary.width == 32) & (summary.M > 0)].copy()
piv = grid.pivot(index="M", columns="gap_pct", values="gap_terminal")
piv_paper = grid.pivot(index="M", columns="gap_pct", values="paper_gap_terminal")
print("Terminal price gap (%), ours (8 seeds, unfiltered, mean):")
print(piv.round(1))
print("\\nPaper Table 2 (filtered survivors of 32; M=2/100% unfiltered):")
print(piv_paper.round(1))
print("\\nOurs minus paper (pp):")
print((piv - piv_paper).round(1))
""")
    code("""
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7.5, 4.8))
for gap, color in [(0, "#4C78A8"), (50, "#F58518"), (100, "#E45756")]:
    sub = grid[grid.gap_pct == gap].sort_values("M")
    ax.errorbar(sub.M, sub.gap_terminal, yerr=sub.gap_terminal_se, marker="o",
                color=color, capsize=3, label=f"ours, gap {gap}%")
    ax.plot(sub.M, sub.paper_gap_terminal, marker="s", ls="--", color=color,
            alpha=0.55, label=f"paper, gap {gap}%")
ax.axhline(28.5, color="grey", ls=":", lw=1.2)
ax.text(5.9, 29.2, "paper lone informed 28.5%", ha="right", color="grey", fontsize=9)
ax.set_xticks([1, 2, 4, 6]); ax.set_xlabel("uninformed agents M")
ax.set_ylabel("terminal price gap (% of typical initial mispricing)")
ax.set_title("Price gap by market composition: ours vs paper Table 2")
ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3); plt.show()
""")
    code("""
sub = grid[grid.M == 2].sort_values("gap_pct")
tab = pd.DataFrame({
    "gap %": sub.gap_pct.values,
    "informed ours": sub.profit_informed.round(0).values,
    "informed paper": sub.paper_profit_informed.values,
    "uninformed total ours": sub.profit_uninformed_total.round(0).values,
    "uninformed total paper": sub.paper_profit_uninformed_total.values,
    "bound ours": sub.bound.round(0).values,
    "bound paper": sub.paper_bound.values,
    "informed corrective share ours": sub.informed_corrective_share.round(2).values,
})
print("Profits per game at M=2 (paper Table 3). Corrective share: paper")
print("reports ~0.85-0.92 in markets with a gap, ~0.80 all-informed M<=2.")
tab
""")
    code("""
lone = summary[summary.M == 0]
if len(lone):
    r = lone.iloc[0]
    print("Lone informed learner (ours, %d seeds): gap %.1f%% (paper 28.5%%), "
          "profit %.1f/step (paper 29.7), bound %.1f/step"
          % (int(r.n_seeds), r.gap_terminal, r.profit_informed/50, r.bound/50))
print("No-trade test (uninformed total profit < 0 rejects an equilibrium")
print("reading): configs failing at the ensemble mean:")
print(grid[grid.profit_uninformed_total < 0][["M", "gap_pct", "profit_uninformed_total"]]
      .round(0).to_string(index=False))
""")

    md("""
## 5. Census of manipulation (paper Table 5, Section 5.2)

Classifier rules as written in the paper: pump-and-dump = overshoot of
$\\nu$ by ≥5, informed ignition ≥4 lots against $\\nu$ while at/beyond
it, uninformed net flow in the same direction to the peak, unwind ≥4
lots beyond $\\nu$, ending position below half the peak, profitable
from ignition. Under-correction = price one-sided and ≥10 from $\\nu$
for the last 20 steps while the informed trades net toward $\\nu$.
Ours: 100 evaluation episodes for the $M=2$ column, 10 elsewhere
(paper: 100 everywhere, filtered runs).
""")
    code(f"""
census = pd.DataFrame(json.loads({json.dumps(json.dumps(census))}))
if len(census):
    print(census.round(2).to_string(index=False))
""")
    if illus:
        md("### Illustrative games from the trained standard market")
        code(f"""
illus = json.loads({json.dumps(json.dumps(illus))})
fig, axes = plt.subplots(len(illus), 1, figsize=(7.5, 3.2 * len(illus)), squeeze=False)
for ax, (name, recs) in zip(axes[:, 0], illus.items()):
    d = pd.DataFrame(recs)
    ax.plot(d.step, d.price, color="#4C78A8", label="price")
    ax.axhline(d.nu.iloc[0], color="k", ls="--", label="fundamental")
    for col, color, label in [("order_informed", "red", "informed"),
                              ("order_uninformed_1", "orange", "uninformed 1"),
                              ("order_uninformed_2", "green", "uninformed 2")]:
        buys = d[col] > 0; sells = d[col] < 0
        ax.scatter(d.step[buys], d.price[buys], marker="^", color=color, s=28, label=label + " buy")
        ax.scatter(d.step[sells], d.price[sells], marker="v", color=color, s=28, alpha=0.55, label=label + " sell")
    ax.set_xlabel("step"); ax.set_ylabel("price"); ax.set_title(name + " game")
    ax.legend(fontsize=7, ncol=4); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()
""")

    md("""
## 6. Counterfactuals at the standard market (paper Tables 7–9)

Three controlled experiments on the trained market. **Replayed
uninformed**: record their orders while the informed never trades,
then replay them while the informed trades — the profit difference is
the *reaction value*. **Patient rule**: replace both uninformed agents
by a rule that trades only beyond 4% from its own signal. **Honest
trader**: replace the informed agent by a corrective rule (trade
beyond 0.5% mispricing). Paper: reaction value +7.3/step (~40% of
informed profit), patient rule cuts the gap 20.4→13.2% and informed
profit ~40%, honest trader earns ~10% more than the learned informed
and leaves a smaller gap (16.8 vs 20.0%).
""")
    code(f"""
cf = pd.DataFrame(json.loads({json.dumps(json.dumps(cf))}))
if len(cf):
    print(cf.round(2).to_string(index=False))
""")

    md("""
## 7. NashConv screen and extension

Our simplified retraining screen (50 extra PPO iterations per agent
against frozen opponents, $M=2$ column; paper: full retraining budget,
$\\epsilon=3$/step) understates deviation gains by construction — it is
a diagnostic, and headline ensembles above are unfiltered. The width-64
extension (labelled ours) tests whether network capacity, not the
economics, drives any shortfall at the standard market.
""")
    code(f"""
nash = pd.DataFrame(json.loads({json.dumps(json.dumps(nash))}))
if len(nash):
    print(nash.groupby(["M", "gap_pct"])[["mean_gain", "mean_abs_gain",
          "passes_eps3_absolute"]].mean().round(2))
ext = summary[summary.width == 64]
if len(ext):
    r = ext.iloc[0]
    print("Width-64 extension: gap %.1f%% informed %.0f uninformed %.0f"
          % (r.gap_terminal, r.profit_informed, r.profit_uninformed_total))
""")

    md(f"""
## 8. Verdict and limits

{verdict}

**Limits.** 8 unfiltered seeds against the paper's 32 filtered;
shortened NashConv screen; PPO details the paper does not pin down
chosen after phase-0 diagnostics (Section 3); census on fewer episodes
outside the $M=2$ column. Not replicated: market-power sweep,
two-informed competition, SHAP analysis, robustness variants. Nothing
here is tradable — it is a simulation of learned behaviour, and the
manipulation it finds is a property of the learning technology and
market structure, not a strategy.

**Reproduce.** `python test_env.py` (accounting/bound/HP checks),
`python train_grid.py --grid --lone --seeds 8 --workers 4` (cached per
config/seed, progress in `results/train_progress.log`),
`python nashconv.py`, `python analyse.py`. See `DATA.md` for the full
configuration and deviations.
""")

    nb = new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"}})
    out = os.path.join(HERE, "ai_algorithmic_traders.ipynb")
    with open(out, "w") as f:
        nbformat.write(nb, f)
    print("wrote", out, len(cells), "cells")


if __name__ == "__main__":
    main()
