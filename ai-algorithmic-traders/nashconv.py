"""Simplified NashConv retraining screen (labelled deviation).

Paper: for each trained market, freeze all agents except one, continue
training that agent alone (full retraining budget, roughly N x training
cost per run), record its per-step reward improvement on the common
evaluation episodes; retain the run if the mean improvement across
agents is below epsilon = 3 per step (absolute criterion).

Ours: same procedure with a shortened retraining budget of 50 PPO
iterations (one tenth of joint training) on a subset of runs, fresh
Adam state, improvement measured as deterministic evaluation profit
per step before vs after. This is a screen, not the paper's filter:
it can only understate deviation gains. Results are reported as
diagnostics; headline ensembles remain unfiltered. The exact no-trade
test (uninformed profit < 0) is reported alongside from runs.csv.
"""
import copy
import json
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "results", "cache")
RETRAIN_ITERS = 50


def screen_one(task):
    M, gap, seed = task
    path = os.path.join(CACHE, f"nashconv_M{M}_gap{gap}_seed{seed}.json")
    if os.path.exists(path):
        return json.load(open(path))
    from ai_traders import (MarketConfig, evaluate, load_agents,
                            make_eval_specs, train_run)
    cfg = MarketConfig(M=M, gap_pct=gap)
    specs = make_eval_specs(10)
    base_agents = load_agents(cfg, os.path.join(CACHE, f"M{M}_gap{gap}_w32_seed{seed}.pt"))
    base = evaluate(cfg, base_agents, specs)
    base_per_agent = [base["profit_informed"]] + \
        [base["profit_uninformed_total"] / M] * M if M else [base["profit_informed"]]
    # per-agent baseline profits need individual values: re-evaluate
    # with game records to get each uninformed agent separately
    rec = evaluate(cfg, base_agents, specs, record_games=True)
    import numpy as np
    profits = np.asarray([g["profit"] for g in rec["games"]])
    base_per_agent = list(profits.mean(axis=0))
    gains = []
    for i in range(cfg.n_agents):
        agents = copy.deepcopy(base_agents)
        agents, _ = train_run(cfg, seed=10000 + seed * 10 + i,
                              freeze_except=i, init_agents=agents,
                              iterations=RETRAIN_ITERS)
        after = evaluate(cfg, agents, specs, record_games=True)
        profits_after = np.asarray([g["profit"] for g in after["games"]])
        gain_per_step = (profits_after.mean(axis=0)[i] - base_per_agent[i]) / 50
        gains.append(float(gain_per_step))
    out = {"M": M, "gap_pct": gap, "seed": seed,
           "retrain_iterations": RETRAIN_ITERS,
           "gain_per_step_by_agent": gains,
           "mean_gain": float(sum(gains) / len(gains)),
           "mean_abs_gain": float(sum(abs(g) for g in gains) / len(gains)),
           "mean_positive_gain": float(sum(max(g, 0) for g in gains) / len(gains)),
           "passes_eps3_absolute": bool(sum(gains) / len(gains) < 3),
           "base_profit_per_agent_per_game": [float(x) for x in base_per_agent]}
    json.dump(out, open(path, "w"), indent=1)
    print(f"nashconv M{M} gap{gap} seed{seed}: gains="
          f"{[round(g,2) for g in gains]} mean={out['mean_gain']:.2f}", flush=True)
    return out


def main():
    tasks = [(2, 50, s) for s in range(8)] + \
            [(2, 0, s) for s in range(4)] + \
            [(2, 100, s) for s in range(4)]
    tasks = [t for t in tasks if os.path.exists(
        os.path.join(CACHE, f"M{t[0]}_gap{t[1]}_w32_seed{t[2]}.pt"))]
    t0 = time.time()
    with Pool(4) as pool:
        rows = pool.map(screen_one, tasks)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "results", "nashconv_screen.csv"), index=False)
    print(df.groupby(["M", "gap_pct"])[["mean_gain", "mean_abs_gain",
                                        "passes_eps3_absolute"]].mean())
    print(f"nashconv screen done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
