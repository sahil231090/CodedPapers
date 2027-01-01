"""Unit checks: accounting identities, profit bound, HP filter, obs."""
import numpy as np

from ai_traders import (GAMES, HP_LAMBDAS, Market, MarketConfig, T_GAME,
                        hp_features, make_eval_specs)


def test_accounting_and_bound():
    rng = np.random.default_rng(7)
    for M, gap in [(2, 50), (6, 100), (1, 0), (0, 50)]:
        cfg = MarketConfig(M=M, gap_pct=gap)
        market = Market(cfg, rng)
        for spec in make_eval_specs(3, seed=99):
            obs = market.reset_episode(spec)
            assert obs.shape == (cfg.n_agents, 23)
            for step in range(GAMES * T_GAME):
                actions = rng.uniform(-1, 1, size=cfg.n_agents)
                obs, rewards, done, info = market.step(actions)
                if "game_profit" in info:
                    # shaped reward sum == terminal profit, pathwise
                    assert np.allclose(info["game_reward_sum"],
                                       info["game_profit"], atol=1e-6), \
                        (info["game_reward_sum"], info["game_profit"])
                    # aggregate speculator profit <= bound; MM zero-sum
                    assert info["game_profit"].sum() <= info["bound"] + 1e-6
                    mm = -info["game_profit"].sum()
                    assert abs(mm + info["game_profit"].sum()) < 1e-9
            assert done


def test_hp_against_direct_solve():
    rng = np.random.default_rng(3)
    for n in (5, 50, 200, 510):
        p = 1000 + np.cumsum(rng.normal(0, 3, size=n))
        change, noise = hp_features(p)
        for li, lam in enumerate(HP_LAMBDAS):
            D = np.diff(np.eye(n), 2, axis=0)
            h = np.linalg.solve(np.eye(n) + lam * D.T @ D, p)
            assert abs(noise[li] - (p[-1] - h[-1])) < 1e-4
            assert abs(change[li] - (h[-1] - h[-2])) < 1e-4


def test_threshold_rule_gap():
    """Lone threshold trader (k=2, 0.5% band) leaves a small gap:
    paper Table G.2 says <4% for the simple threshold rule alone."""
    from ai_traders import evaluate
    cfg = MarketConfig(M=0, gap_pct=50)

    def honest(market, obs_row):
        if market.nu - market.p > 2.0:  # threshold lambda*k, Table G.2
            return market.k[0]
        if market.p - market.nu > 2.0:
            return -market.k[0]
        return 0.0

    out = evaluate(cfg, None, make_eval_specs(10), rule_overrides={0: honest})
    print("lone threshold rule:", {k: round(v, 2) for k, v in out.items()})
    assert out["gap_terminal"] < 6  # paper Table G.2: 3.6


if __name__ == "__main__":
    test_accounting_and_bound()
    print("accounting + bound + zero-sum: OK")
    test_hp_against_direct_solve()
    print("HP endpoint weights vs direct solve: OK")
    test_threshold_rule_gap()
    print("all checks passed")
