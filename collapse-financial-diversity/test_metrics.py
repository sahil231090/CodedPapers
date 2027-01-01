"""Synthetic recovery / bounds tests for the dependence metrics.
Run: python3 test_metrics.py"""
import numpy as np

from analysis import window_metrics


def ach_sample(rho, n_obs=2000, n_assets=49, seed=1):
    rng = np.random.default_rng(seed)
    F = rng.normal(size=(n_obs, 1))
    eps = rng.normal(size=(n_obs, n_assets))
    return np.sqrt(rho) * F + np.sqrt(1 - rho) * eps


def test_rho_recovery():
    for rho in (0.0, 0.3, 0.6, 0.9):
        m = window_metrics(ach_sample(rho))
        # mean signed corr recovers rho; |corr| is biased up near 0
        assert abs(m["mean_corr"] - rho) < 0.03, (rho, m)
        if rho >= 0.3:
            assert abs(m["avg_abs_corr"] - rho) < 0.03, (rho, m)


def test_effrank_bounds_and_monotonicity():
    effs = [window_metrics(ach_sample(r))["eff_rank"]
            for r in (0.0, 0.3, 0.6, 0.9, 0.99)]
    assert all(1.0 <= e <= 49.0 for e in effs), effs
    assert effs == sorted(effs, reverse=True), effs
    prs = [window_metrics(ach_sample(r))["participation_ratio"]
           for r in (0.0, 0.6, 0.99)]
    assert all(1.0 <= p <= 49.0 for p in prs), prs
    assert prs[0] > prs[1] > prs[2], prs


def test_perfect_dependence():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 1))
    m = window_metrics(np.repeat(x, 49, axis=1))
    assert m["avg_abs_corr"] > 0.999 and m["pc1_share"] > 0.999
    assert m["eff_rank"] < 1.01 and m["participation_ratio"] < 1.01


def test_independence_abs_corr_bias():
    # E|sample corr| under independence ~ sqrt(2/(pi*(T-1))) = 0.104 at T=60
    rng = np.random.default_rng(3)
    vals = [window_metrics(rng.normal(size=(60, 49)))["avg_abs_corr"]
            for _ in range(50)]
    assert abs(np.mean(vals) - np.sqrt(2 / (np.pi * 59))) < 0.01, np.mean(vals)


if __name__ == "__main__":
    test_rho_recovery()
    test_effrank_bounds_and_monotonicity()
    test_perfect_dependence()
    test_independence_abs_corr_bias()
    print("all metric tests passed")
