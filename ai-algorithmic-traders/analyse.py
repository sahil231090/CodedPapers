"""Aggregate cached training runs, census, counterfactuals, figures.

Reads results/cache/*.json (+ .pt policies), writes CSVs to results/
and figures to figures/. Paper targets hard-coded from Tables 2, 3, 5
and Section 5.4 of Fan, Pelger & Yu (SSRN 7830758).
"""
import glob
import json
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "results", "cache")
RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")

# Paper Table 2 terminal gap (%), (M, gap) -> (value, n survivors of 32)
PAPER_GAP = {
    (1, 0): (12.8, 15), (2, 0): (7.0, 19), (4, 0): (7.0, 25), (6, 0): (7.2, 29),
    (1, 50): (16.7, 14), (2, 50): (20.0, 16), (4, 50): (17.1, 21), (6, 50): (14.5, 31),
    (1, 100): (22.9, 10), (2, 100): (43.6, 0), (4, 100): (30.7, 8), (6, 100): (25.5, 17),
}
PAPER_GAP_FULL = {
    (1, 0): 29.3, (2, 0): 17.4, (4, 0): 16.7, (6, 0): 17.3,
    (1, 50): 32.9, (2, 50): 29.2, (4, 50): 24.4, (6, 50): 22.1,
    (1, 100): 41.6, (2, 100): 49.7, (4, 100): 36.6, (6, 100): 32.9,
}
PAPER_GAP_EARLY = {
    (1, 0): 55.8, (2, 0): 36.7, (4, 0): 33.8, (6, 0): 34.4,
    (1, 50): 58.7, (2, 50): 46.4, (4, 50): 38.9, (6, 50): 36.8,
    (1, 100): 68.1, (2, 100): 59.4, (4, 100): 49.4, (6, 100): 46.4,
}
# Paper Table 3 profits per game: (informed, uninformed total, bound)
PAPER_PROFIT = {
    (1, 0): (876, 500, 1570), (2, 0): (347, 1011, 1638),
    (4, 0): (281, 1140, 1667), (6, 0): (202, 1213, 1681),
    (1, 50): (1005, 291, 1570), (2, 50): (893, 265, 1638),
    (4, 50): (613, 606, 1667), (6, 50): (588, 725, 1681),
    (1, 100): (1430, -162, 1570), (2, 100): (1617, -1021, 1638),
    (4, 100): (1246, -121, 1667), (6, 100): (1032, 232, 1681),
}
# Paper Table 5 census shares (%): (pump-and-dump, under-correction)
PAPER_CENSUS = {
    (1, 0): (0.0, 13.65), (2, 0): (0.0, 2.67), (4, 0): (0.0, 4.29), (6, 0): (0.0, 1.06),
    (1, 50): (1.73, 23.14), (2, 50): (5.27, 22.46), (4, 50): (5.23, 17.06), (6, 50): (2.84, 13.38),
    (1, 100): (1.46, 34.13), (2, 100): (4.25, 41.75), (4, 100): (7.79, 39.81), (6, 100): (6.98, 35.62),
}
PAPER_LONE_GAP = 28.5
PAPER_LONE_PROFIT_STEP = 29.7


def load_runs():
    rows = []
    for path in sorted(glob.glob(os.path.join(CACHE, "*.json"))):
        if "census" in path or "nashconv" in path:
            continue
        r = json.load(open(path))
        row = {k: r[k] for k in ("M", "gap_pct", "width", "seed", "wall_seconds")}
        row.update(r["eval10"])
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(runs):
    out = []
    for (M, gap, width), grp in runs.groupby(["M", "gap_pct", "width"]):
        def ms(col):
            return grp[col].mean(), grp[col].std(ddof=1) / np.sqrt(len(grp)) if len(grp) > 1 else np.nan
        g, gse = ms("gap_terminal")
        gf, _ = ms("gap_full"); ge, _ = ms("gap_early")
        pi, pise = ms("profit_informed")
        pu, puse = ms("profit_uninformed_total")
        corr, _ = ms("informed_corrective_share")
        own, _ = ms("uninformed_own_signal_share")
        row = {"M": M, "gap_pct": gap, "width": width, "n_seeds": len(grp),
               "gap_terminal": g, "gap_terminal_se": gse,
               "gap_full": gf, "gap_early": ge,
               "profit_informed": pi, "profit_informed_se": pise,
               "profit_uninformed_total": pu, "profit_uninformed_se": puse,
               "profit_mm": grp["profit_mm"].mean(), "bound": grp["bound"].mean(),
               "informed_corrective_share": corr,
               "uninformed_own_signal_share": own,
               "wall_seconds_mean": grp["wall_seconds"].mean()}
        if width == 32 and (M, gap) in PAPER_GAP:
            row["paper_gap_terminal"] = PAPER_GAP[(M, gap)][0]
            row["paper_n_survivors"] = PAPER_GAP[(M, gap)][1]
            row["paper_gap_full"] = PAPER_GAP_FULL[(M, gap)]
            row["paper_gap_early"] = PAPER_GAP_EARLY[(M, gap)]
            row["paper_profit_informed"] = PAPER_PROFIT[(M, gap)][0]
            row["paper_profit_uninformed_total"] = PAPER_PROFIT[(M, gap)][1]
            row["paper_bound"] = PAPER_PROFIT[(M, gap)][2]
        out.append(row)
    return pd.DataFrame(out).sort_values(["width", "gap_pct", "M"])


def census_one(task):
    M, gap, seed = task
    path = os.path.join(CACHE, f"census_M{M}_gap{gap}_seed{seed}.json")
    if os.path.exists(path):
        return json.load(open(path))
    from ai_traders import (MarketConfig, classify_game, evaluate,
                            load_agents, make_eval_specs)
    cfg = MarketConfig(M=M, gap_pct=gap)
    agents = load_agents(cfg, os.path.join(CACHE, f"M{M}_gap{gap}_w32_seed{seed}.pt"))
    n_eps = 100 if M == 2 else 10
    out = evaluate(cfg, agents, make_eval_specs(n_eps), record_games=True)
    pumps, unders, pump_prof, other_prof = [], [], [], []
    for rec in out["games"]:
        pump, under = classify_game(rec)
        pumps.append(pump); unders.append(under)
        (pump_prof if pump else other_prof).append(rec["profit"])
    rec_out = {"M": M, "gap_pct": gap, "seed": seed, "n_games": len(pumps),
               "pump_share_pct": 100 * float(np.mean(pumps)),
               "under_share_pct": 100 * float(np.mean(unders)),
               "informed_profit_pump_games": float(np.mean([p[0] for p in pump_prof])) if pump_prof else None,
               "informed_profit_other_games": float(np.mean([p[0] for p in other_prof])) if other_prof else None,
               "uninformed_per_agent_pump_games": float(np.mean([p[1:].mean() for p in pump_prof])) if pump_prof and M else None,
               "uninformed_per_agent_other_games": float(np.mean([p[1:].mean() for p in other_prof])) if other_prof and M else None}
    json.dump(rec_out, open(path, "w"), indent=1)
    return rec_out


def counterfactuals(seeds=range(8)):
    """Standard market (M=2, 50%): paper Tables 7-9 experiments."""
    from ai_traders import (GAMES, T_GAME, Market, MarketConfig, RolloutPolicy,
                            evaluate, load_agents, make_eval_specs)
    cfg = MarketConfig(M=2, gap_pct=50)
    specs = make_eval_specs(10)

    def patient(i):
        def rule(market, obs_row):
            est = market.nu_obs[i]
            if market.p < 0.96 * est:
                return market.k[i]
            if market.p > 1.04 * est:
                return -market.k[i]
            return 0.0
        return rule

    def honest(market, obs_row):
        if market.p < 0.995 * market.nu:
            return market.k[0]
        if market.p > 1.005 * market.nu:
            return -market.k[0]
        return 0.0

    def replay_eval(agents, informed_rule=None):
        """Record uninformed orders with informed holding, then replay
        them while the informed agent (learned or honest rule) trades."""
        rng = np.random.default_rng(0)
        market = Market(cfg, rng)
        rollout = RolloutPolicy(agents)
        recorded = []
        for spec in specs:
            obs = market.reset_episode(spec)
            ep_orders = []
            for step in range(GAMES * T_GAME):
                actions = rollout.deterministic(obs)
                orders = np.where(actions > 1 / 3, market.k,
                                  np.where(actions < -1 / 3, -market.k, 0.0))
                orders[0] = 0.0
                ep_orders.append(orders.copy())
                obs, _, done, info = market.step(actions, orders_override=orders)
            recorded.append(ep_orders)
        gaps, profits = [], []
        for spec, ep_orders in zip(specs, recorded):
            obs = market.reset_episode(spec)
            for step in range(GAMES * T_GAME):
                actions = rollout.deterministic(obs)
                orders = ep_orders[step].copy()
                if informed_rule is not None:
                    orders[0] = informed_rule(market, obs[0])
                else:
                    a = actions[0]
                    orders[0] = market.k[0] if a > 1 / 3 else (-market.k[0] if a < -1 / 3 else 0.0)
                obs, _, done, info = market.step(actions, orders_override=orders)
                if info["t"] >= T_GAME - 4:
                    gaps.append(abs(info["p_post"] - info["nu"]) / 50 * 100)
                if "game_profit" in info:
                    profits.append(info["game_profit"])
        profits = np.asarray(profits)
        return {"gap_terminal": float(np.mean(gaps)),
                "profit_informed": float(profits[:, 0].mean()),
                "profit_uninformed_total": float(profits[:, 1:].sum(axis=1).mean())}

    rows = []
    for seed in seeds:
        pt = os.path.join(CACHE, f"M2_gap50_w32_seed{seed}.pt")
        if not os.path.exists(pt):
            continue
        agents = load_agents(cfg, pt)
        variants = {
            "learned_react": evaluate(cfg, agents, specs),
            "learned_replayed": replay_eval(agents),
            "patient_rule_uninformed": evaluate(
                cfg, agents, specs, rule_overrides={1: patient(1), 2: patient(2)}),
            "honest_react": evaluate(cfg, agents, specs, rule_overrides={0: honest}),
            "honest_replayed": replay_eval(agents, informed_rule=honest),
            "informed_holds": evaluate(cfg, agents, specs, rule_overrides={0: "hold"}),
        }
        for name, m in variants.items():
            rows.append({"seed": seed, "variant": name,
                         "gap_terminal": m["gap_terminal"],
                         "profit_informed_per_step": m["profit_informed"] / T_GAME,
                         "profit_uninformed_total_per_step": m["profit_uninformed_total"] / T_GAME})
        print(f"counterfactuals seed{seed} done", flush=True)
    return pd.DataFrame(rows)


def illustrations():
    """Find one pump-and-dump and one under-correction game at the
    standard market across seeds (100 eval episodes), save trajectories."""
    from ai_traders import (MarketConfig, classify_game, evaluate,
                            load_agents, make_eval_specs)
    cfg = MarketConfig(M=2, gap_pct=50)
    found = {}
    for seed in range(8):
        pt = os.path.join(CACHE, f"M2_gap50_w32_seed{seed}.pt")
        if not os.path.exists(pt) or len(found) == 2:
            continue
        out = evaluate(cfg, load_agents(cfg, pt), make_eval_specs(100),
                       record_games=True)
        for rec in out["games"]:
            pump, under = classify_game(rec)
            if pump and "pump" not in found:
                found["pump"] = (seed, rec)
            if under and "under" not in found:
                found["under"] = (seed, rec)
    for name, (seed, rec) in found.items():
        df = pd.DataFrame({
            "step": np.arange(1, 51), "price": rec["prices"],
            "pre_price": rec["pre_prices"], "nu": rec["nu"],
            "order_informed": rec["orders"][:, 0],
            "order_uninformed_1": rec["orders"][:, 1],
            "order_uninformed_2": rec["orders"][:, 2],
            "nu_obs_1": rec["nu_obs"][1], "nu_obs_2": rec["nu_obs"][2],
            "seed": seed})
        df.to_csv(os.path.join(RESULTS, f"illustration_{name}.csv"), index=False)
        print(f"illustration {name}: seed{seed} nu={rec['nu']:.0f} "
              f"profit={rec['profit']}", flush=True)
    return found


def figures(summary, census_df, cf_df, found):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "figure.dpi": 150})
    os.makedirs(FIGURES, exist_ok=True)
    grid = summary[(summary.width == 32) & (summary.M > 0)]

    # 1. price gap by M, ours vs paper
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for gap, color in [(0, "#4C78A8"), (50, "#F58518"), (100, "#E45756")]:
        sub = grid[grid.gap_pct == gap].sort_values("M")
        ax.errorbar(sub.M, sub.gap_terminal, yerr=sub.gap_terminal_se,
                    marker="o", color=color, capsize=3,
                    label=f"ours, gap {gap}% (8 seeds, unfiltered)")
        ax.plot(sub.M, sub.paper_gap_terminal, marker="s", ls="--",
                color=color, alpha=0.55, label=f"paper, gap {gap}% (filtered)")
    ax.axhline(PAPER_LONE_GAP, color="grey", ls=":", lw=1.2)
    ax.text(5.9, PAPER_LONE_GAP + 0.7, "paper lone informed 28.5%",
            ha="right", color="grey", fontsize=9)
    ax.set_xticks([1, 2, 4, 6]); ax.set_xlabel("uninformed agents M")
    ax.set_ylabel("terminal price gap (% of typical initial mispricing)")
    ax.set_title("Price gap by market composition: ours vs paper Table 2")
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "gap_by_M.png")); plt.close(fig)

    # 2. profits at M=2
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.2), sharey=True)
    sub = grid[grid.M == 2].sort_values("gap_pct")
    x = np.arange(len(sub)); w = 0.36
    for ax, ours, paper, title in [
            (axes[0], "profit_informed", "paper_profit_informed", "informed"),
            (axes[1], "profit_uninformed_total", "paper_profit_uninformed_total",
             "uninformed (total)")]:
        ax.bar(x - w / 2, sub[ours], w, label="ours")
        ax.bar(x + w / 2, sub[paper], w, label="paper", alpha=0.6)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels([f"{g}%" for g in sub.gap_pct])
        ax.set_xlabel("information gap"); ax.set_title(title); ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("profit per game"); axes[0].legend()
    fig.suptitle("Trading profits, M = 2: ours vs paper Table 3")
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "profits_M2.png")); plt.close(fig)

    # 3. census
    if census_df is not None and len(census_df):
        agg = census_df.groupby(["M", "gap_pct"]).mean(numeric_only=True).reset_index()
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 4.2), sharey=True)
        for ax, col, idx, title in [(axes[0], "pump_share_pct", 0, "pump-and-dump"),
                                    (axes[1], "under_share_pct", 1, "under-correction")]:
            for gap, color in [(0, "#4C78A8"), (50, "#F58518"), (100, "#E45756")]:
                sub = agg[agg.gap_pct == gap].sort_values("M")
                ax.plot(sub.M, sub[col], marker="o", color=color, label=f"ours {gap}%")
                paper = [PAPER_CENSUS[(int(m), gap)][idx] for m in sub.M]
                ax.plot(sub.M, paper, marker="s", ls="--", color=color, alpha=0.55,
                        label=f"paper {gap}%")
            ax.set_xticks([1, 2, 4, 6]); ax.set_xlabel("M"); ax.set_title(title)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("share of games (%)"); axes[0].legend(fontsize=8)
        fig.suptitle("Manipulation census: ours vs paper Table 5")
        fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "census.png")); plt.close(fig)

    # 4. illustrations
    if found:
        fig, axes = plt.subplots(len(found), 1, figsize=(7.5, 3.2 * len(found)),
                                 squeeze=False)
        for ax, (name, (seed, rec)) in zip(axes[:, 0], found.items()):
            steps = np.arange(0, 51)
            ax.plot(steps, np.concatenate([[rec["p0"]], rec["prices"]]),
                    color="#4C78A8", label="price")
            ax.axhline(rec["nu"], color="k", ls="--", label="fundamental ν")
            for i, (label, marker, color) in enumerate([
                    ("informed buy", "^", "red"), ("uninformed buy", "^", "orange")]):
                pass
            orders = rec["orders"]
            for agent, color, label in [(0, "red", "informed"),
                                        (1, "orange", "uninformed 1"),
                                        (2, "green", "uninformed 2")]:
                buys = orders[:, agent] > 0; sells = orders[:, agent] < 0
                ax.scatter(np.arange(1, 51)[buys], rec["prices"][buys],
                           marker="^", color=color, s=28, label=f"{label} buy")
                ax.scatter(np.arange(1, 51)[sells], rec["prices"][sells],
                           marker="v", color=color, s=28, alpha=0.55,
                           label=f"{label} sell")
            ax.set_xlabel("step"); ax.set_ylabel("price")
            ax.set_title(f"{name} game (standard market, seed {seed})")
            ax.legend(fontsize=7, ncol=4); ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(FIGURES, "illustrations.png")); plt.close(fig)
    print("figures written", flush=True)


def main():
    t0 = time.time()
    runs = load_runs()
    print(f"{len(runs)} cached runs", flush=True)
    runs.to_csv(os.path.join(RESULTS, "runs.csv"), index=False)
    summary = summarise(runs)
    summary.to_csv(os.path.join(RESULTS, "summary_by_config.csv"), index=False)
    print(summary.to_string(), flush=True)

    from multiprocessing import Pool
    tasks = [(int(M), int(gap), int(seed))
             for (M, gap) in [(m, g) for m in (1, 2, 4, 6) for g in (0, 50, 100)]
             for seed in range(8)
             if os.path.exists(os.path.join(CACHE, f"M{M}_gap{gap}_w32_seed{seed}.pt"))]
    with Pool(4) as pool:
        census_rows = pool.map(census_one, tasks)
    census_df = pd.DataFrame(census_rows)
    census_df.to_csv(os.path.join(RESULTS, "census_by_run.csv"), index=False)
    agg = census_df.groupby(["M", "gap_pct"]).agg(
        pump_share_pct=("pump_share_pct", "mean"),
        pump_se=("pump_share_pct", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
        under_share_pct=("under_share_pct", "mean"),
        under_se=("under_share_pct", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
        n_seeds=("seed", "count")).reset_index()
    agg["paper_pump_share_pct"] = [PAPER_CENSUS[(int(r.M), int(r.gap_pct))][0]
                                   for r in agg.itertuples()]
    agg["paper_under_share_pct"] = [PAPER_CENSUS[(int(r.M), int(r.gap_pct))][1]
                                    for r in agg.itertuples()]
    agg.to_csv(os.path.join(RESULTS, "census_summary.csv"), index=False)
    print(agg.to_string(), flush=True)

    cf = counterfactuals()
    cf.to_csv(os.path.join(RESULTS, "counterfactuals_by_seed.csv"), index=False)
    cf_agg = cf.groupby("variant").mean(numeric_only=True)
    cf_agg.to_csv(os.path.join(RESULTS, "counterfactuals_summary.csv"))
    print(cf_agg.to_string(), flush=True)

    found = illustrations()
    figures(summary, census_df, cf, found)
    print(f"analyse done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
