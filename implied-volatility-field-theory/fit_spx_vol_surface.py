#!/usr/bin/env python3
"""
Fit the Le Coz / Ioselevich / Bouchaud implied-vol surface field model to SPX.

Input: one row per option per day (CSV or Parquet) with columns
    date, expiry, strike, cp, price, forward, rate
where cp is 'C'/'P', price is the mid price, forward is the SPX forward for
that expiry, and rate is the continuously-compounded risk-free rate.
If your data already has an `iv` column (decimal, e.g. 0.18), it is used
directly and price/forward/rate are only needed for the variance-swap scale.

Pipeline (mirrors the paper, with the continuum kernel R*K1(R) in place of
their discretised lattice operator -- parameter values will differ slightly
from the paper's lattice values, correlations barely at all):
    1. implied vols (Black-76 inversion if needed)
    2. normalised log-moneyness x = ln(K/F) / (sigma_var * sqrt(T))
    3. contract-following daily IV changes, interpolated onto a fixed
       9 maturities x 17 strikes = 153-node grid
    4. demean by calendar month, winsorise at 2.5%/97.5%
    5. empirical correlation, corrected for one-day quote noise
    6. least-squares fit of (mu, psi, nu, alpha, chi)

Usage:
    python fit_spx_vol_surface.py spx_options.parquet
    python fit_spx_vol_surface.py --demo          # synthetic sanity check
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import k1
from scipy.stats import norm

# ---------------------------------------------------------------- grid
THETAS = np.arange(1.0, 10.0)                 # maturities, months
XS = np.round(np.arange(-0.8, 0.81, 0.1), 2)  # normalised log-moneyness
NODES = np.array([(t, x) for t in THETAS for x in XS])   # (153, 2)


# ---------------------------------------------------------------- implied vol
def black76_iv(price, forward, strike, T, rate, cp):
    """Vectorised Newton inversion of Black-76. Returns NaN where unsolvable."""
    price, forward, strike, T, rate = map(
        lambda a: np.asarray(a, dtype=float), (price, forward, strike, T, rate))
    sign = np.where(np.asarray(cp) == "C", 1.0, -1.0)
    disc = np.exp(-rate * T)
    intrinsic = disc * np.maximum(sign * (forward - strike), 0.0)
    ok = (price > intrinsic + 1e-10) & (T > 1e-6) & (forward > 0) & (strike > 0)

    vol = np.full(price.shape, 0.20)
    sqrtT = np.sqrt(np.maximum(T, 1e-12))
    for _ in range(60):
        d1 = (np.log(forward / strike) + 0.5 * vol**2 * T) / (vol * sqrtT)
        d2 = d1 - vol * sqrtT
        model = disc * sign * (forward * norm.cdf(sign * d1)
                               - strike * norm.cdf(sign * d2))
        vega = disc * forward * norm.pdf(d1) * sqrtT
        step = np.where(vega > 1e-12, (model - price) / np.maximum(vega, 1e-12), 0.0)
        vol = np.clip(vol - step, 1e-4, 5.0)
        if np.nanmax(np.abs(step[ok])) < 1e-10:
            break
    return np.where(ok & (vol > 1e-3) & (vol < 3.0), vol, np.nan)


def variance_swap_vol(group: pd.DataFrame) -> float:
    """Model-free variance-swap vol for one (date, expiry) from OTM prices."""
    g = group.sort_values("strike")
    F, T, r = g["forward"].iloc[0], g["T"].iloc[0], g["rate"].iloc[0]
    otm = g[((g.cp == "P") & (g.strike < F)) | ((g.cp == "C") & (g.strike > F))]
    if len(otm) < 5 or T <= 0:
        atm = g.iloc[(g.strike - F).abs().argsort()[:1]]
        return float(atm["iv"].iloc[0]) if len(atm) else np.nan
    _trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    integral = _trapz(otm.price / otm.strike**2, otm.strike)
    var = 2.0 * np.exp(r * T) / T * integral
    return float(np.sqrt(var)) if var > 0 else np.nan


# ---------------------------------------------------------------- increments
def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["expiry"] = pd.to_datetime(df["expiry"])
    df["T"] = (df.expiry - df.date).dt.days / 365.25
    df["theta"] = df["T"] * 12.0                       # months
    df = df[df.theta.between(0.4, 10.5)].copy()

    if "iv" not in df or df["iv"].isna().all():
        df["iv"] = black76_iv(df.price, df.forward, df.strike, df["T"], df.rate, df.cp)
    df = df.dropna(subset=["iv"])

    # one contract per (expiry, strike): keep OTM side, it is the liquid one
    df["otm"] = ((df.cp == "P") & (df.strike < df.forward)) | \
                ((df.cp == "C") & (df.strike > df.forward))
    df = (df.sort_values("otm", ascending=False)
            .drop_duplicates(["date", "expiry", "strike"]))

    sigma_var = (df.groupby(["date", "expiry"])
                   .apply(variance_swap_vol)
                   .rename("sigma_var"))
    df = df.join(sigma_var, on=["date", "expiry"])
    df["x"] = np.log(df.strike / df.forward) / (df.sigma_var * np.sqrt(df["T"]))
    df = df[df.x.between(-1.1, 1.1)].dropna(subset=["x"])

    # contract-following increments: same expiry+strike, previous trading day
    trading_days = {d: i for i, d in enumerate(sorted(df.date.unique()))}
    df["day"] = df.date.map(trading_days)
    df = df.sort_values(["expiry", "strike", "date"])
    grp = df.groupby(["expiry", "strike"])
    df["d_iv"] = grp["iv"].diff()
    df["prev_day"] = grp["day"].shift()
    df = df[(df.day - df.prev_day) == 1].dropna(subset=["d_iv"])
    return df


def grid_increments(df: pd.DataFrame) -> pd.DataFrame:
    """Interpolate each day's contract increments onto the 153-node grid."""
    rows, dates = [], []
    for date, day in df.groupby("date"):
        # per expiry: Gaussian-kernel average onto the 17 strike nodes
        profiles, thetas = [], []
        for _, exp in day.groupby("expiry"):
            if exp.x.min() > -0.7 or exp.x.max() < 0.7:
                continue
            w = np.exp(-0.5 * ((XS[None, :] - exp.x.values[:, None]) / 0.05) ** 2)
            profiles.append(w.T @ exp.d_iv.values / w.sum(axis=0))
            thetas.append(exp.theta.iloc[0])
        if len(thetas) < 4 or min(thetas) > 1.0 or max(thetas) < 9.0:
            continue
        profiles = np.array(profiles)
        order = np.argsort(thetas)
        # linear interpolation in maturity onto 1..9 months
        grid = np.array([np.interp(THETAS, np.array(thetas)[order],
                                   profiles[order, j]) for j in range(len(XS))]).T
        rows.append(grid.ravel())
        dates.append(date)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(dates))


def empirical_correlation(inc: pd.DataFrame) -> np.ndarray:
    """Noise-corrected correlation: corr(C0 + C1 + C1'), as in the paper."""
    inc = inc - inc.groupby(inc.index.month).transform("mean")   # seasonality
    lo, hi = inc.quantile(0.025), inc.quantile(0.975)            # winsorise
    X = inc.clip(lower=lo, upper=hi, axis=1).values
    X = X - X.mean(axis=0)
    n = len(X)
    C0 = X.T @ X / n
    C1 = X[1:].T @ X[:-1] / (n - 1)          # lag-one covariance
    C = C0 + C1 + C1.T                       # one-day level noise cancels
    d = np.sqrt(np.clip(np.diag(C), 1e-18, None))
    return np.clip(C / np.outer(d, d), -1, 1)


# ---------------------------------------------------------------- model
@dataclass
class Params:
    mu: float      # maturity stiffness (inverse correlation length in z)
    psi: float     # maturity warp scale, months
    nu: float      # strike stiffness
    alpha: float   # strike warp (0 = log-moneyness; >0 stretches call wing)
    chi: float     # axis coupling, cos(angle) = -chi

    def as_array(self):
        return np.array([self.mu, self.psi, self.nu, self.alpha, self.chi])


def model_correlation(p: Params, nodes: np.ndarray = NODES) -> np.ndarray:
    theta, x = nodes[:, 0], nodes[:, 1]
    z = p.psi * np.log1p(theta / p.psi)
    y = np.expm1(p.alpha * x) / p.alpha if abs(p.alpha) > 1e-8 else x.copy()
    dz = z[:, None] - z[None, :]
    dy = y[:, None] - y[None, :]
    R2 = (p.mu * dz) ** 2 - 2 * p.chi * p.mu * p.nu * dz * dy + (p.nu * dy) ** 2
    R = np.sqrt(np.maximum(R2, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = np.where(R < 1e-10, 1.0, R * k1(np.maximum(R, 1e-10)))
    return np.clip(rho, -1, 1)


def fit(empirical: np.ndarray) -> tuple[Params, float]:
    iu = np.triu_indices(len(empirical), k=1)
    target = empirical[iu]

    def residuals(v):
        return model_correlation(Params(*v))[iu] - target

    bounds = ([0.01, 0.05, 0.01, -10.0, -0.95],
              [50.0, 24.0, 20.0,  10.0,  0.95])
    best = None
    for psi0 in (0.05, 0.5, 3.0):           # psi is sloppy: multi-start it
        for alpha0 in (0.0, 1.5):
            x0 = np.array([0.4 / psi0, psi0, 0.4, alpha0, 0.0])
            sol = least_squares(residuals, x0, bounds=bounds, method="trf",
                                xtol=1e-12, ftol=1e-12)
            if best is None or sol.cost < best.cost:
                best = sol
    rmse_pp = float(np.sqrt(np.mean(best.fun**2)) * 100)
    return Params(*best.x), rmse_pp


def report(p: Params, rmse_pp: float, empirical: np.ndarray) -> None:
    z = lambda t: p.psi * np.log1p(t / p.psi)
    y = lambda x: np.expm1(p.alpha * x) / p.alpha if abs(p.alpha) > 1e-8 else x
    print(f"mu={p.mu:.3f}  psi={p.psi:.3f} mo  nu={p.nu:.3f}  "
          f"alpha={p.alpha:.3f}  chi={p.chi:.3f}")
    print(f"kappa = mu*psi        = {p.mu * p.psi:.3f}   "
          f"(the combination the data actually pin down)")
    print(f"R_theta (1m vs 9m)    = {p.mu * (z(9) - z(1)):.3f} correlation lengths")
    print(f"R_x (-0.8 vs +0.8)    = {p.nu * (y(0.8) - y(-0.8)):.3f} correlation lengths")
    print(f"fit RMSE              = {rmse_pp:.2f} pp over "
          f"{len(empirical) * (len(empirical) - 1) // 2:,} correlations")
    if p.psi <= 0.051:
        print("note: psi hit its lower bound -> effectively the 4-parameter "
              "log-maturity model; only kappa is identified.")


# ---------------------------------------------------------------- main
def demo() -> None:
    """Generate increments from known parameters, check we recover them."""
    rng = np.random.default_rng(7)
    truth = Params(mu=2.0, psi=0.2, nu=0.4, alpha=1.7, chi=0.08)
    rho = model_correlation(truth)
    chol = np.linalg.cholesky(rho + 1e-10 * np.eye(len(rho)))
    days = pd.bdate_range("2021-01-01", periods=1000)
    inc = pd.DataFrame(rng.standard_normal((1000, len(NODES))) @ chol.T,
                       index=days)
    level_noise = 0.3 * rng.standard_normal((1001, len(NODES)))
    inc += np.diff(level_noise, axis=0)              # one-day quote noise
    fitted, rmse = fit(empirical_correlation(inc))
    print("truth :", truth)
    print("fitted:", fitted)
    report(fitted, rmse, empirical_correlation(inc))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="?", help="CSV/Parquet of daily SPX options")
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    if args.demo or not args.input:
        demo()
        return
    df = (pd.read_parquet(args.input) if args.input.endswith(".parquet")
          else pd.read_csv(args.input))
    inc = grid_increments(prepare(df))
    print(f"{len(inc)} usable days x {inc.shape[1]} nodes")
    empirical = empirical_correlation(inc)
    params, rmse = fit(empirical)
    report(params, rmse, empirical)


if __name__ == "__main__":
    main()
