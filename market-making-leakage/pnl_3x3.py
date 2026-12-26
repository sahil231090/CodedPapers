"""Pathwise PnL 3x3 at the clean-case equilibrium.

Standalone version of notebook Section 7d (Cartea et al., SSRN 7808482).
One seeded simulation computes all three parties' PnL and the market
variables (stock price, order-weighted price, volume) on the same paths.

Pathwise decomposition (clean case, beta^Q = 0, no inventory penalties):
  uninformed revenue  R_U = int [kappa*Z_t^2 + beta0*|Z_t|] dt
  informed PnL        Pi_I = int max(|(A(t)-beta_alpha)*alpha_t|-beta0, 0)^2
                             / (4*kappa) dt
  market maker PnL    Pi_M = R_U - Pi_I
  uninformed PnL      Pi_U = -R_U
so Pi_M + Pi_I + Pi_U = 0 on every path, and the means recover
J^M = 7.213, J^I = 0.432 and uninformed revenue 7.645 from Section 7.

Execution prices include quote offset plus depth cost: a buy executes at
S_t + delta_t^+ + kappa*nu_t^+, a sell at S_t - delta_t^- - kappa*nu_t^-,
with delta_t^pm = beta0 +- beta_alpha*alpha_t; uninformed flow Z_t is
treated the same way with buy/sell speeds max(Z_t, 0) / max(-Z_t, 0).
The order-weighted price is the gross-volume-weighted average execution
price over the horizon; volume is total gross quantity.
"""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

T, ETA_A, SIG_A, SIG_S = 1.0, 0.3, 5.0, 1.0
ETA_Z, K0, KAPPA, SIG_TILDE_Z = 10.0, 0.6, 0.07, 50.0
b0s, bas = 0.621, 0.307          # clean-case optimum from Section 7
N_PATHS, N_STEPS, SEED = 20_000, 500, 3
plt.rcParams.update({"font.size": 12, "axes.grid": True, "grid.alpha": .3})


def simulate(n_paths=N_PATHS, n_steps=N_STEPS, seed=SEED):
    """Return (pnl[paths, 3], t, price_paths, ow_price, fund_ow, volume)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, T, n_steps + 1)
    dt = t[1] - t[0]
    A = (1 - np.exp(-ETA_A * (T - t))) / ETA_A
    vol_Z = SIG_TILDE_Z * np.exp(-K0 * b0s)     # kappa = kappa0 in clean case

    alpha = np.zeros((n_paths, n_steps + 1))
    Z = np.zeros((n_paths, n_steps + 1))
    sd_a = SIG_A * np.sqrt((1 - np.exp(-2 * ETA_A * dt)) / (2 * ETA_A))
    sd_Z = vol_Z * np.sqrt((1 - np.exp(-2 * ETA_Z * dt)) / (2 * ETA_Z))
    for i in range(1, n_steps + 1):
        alpha[:, i] = alpha[:, i - 1] * np.exp(-ETA_A * dt) \
            + sd_a * rng.standard_normal(n_paths)
        Z[:, i] = Z[:, i - 1] * np.exp(-ETA_Z * dt) \
            + sd_Z * rng.standard_normal(n_paths)
    price = np.cumsum(alpha * dt, axis=1) \
        + SIG_S * np.cumsum(np.sqrt(dt) * rng.standard_normal(alpha.shape), axis=1)

    edge = (A - bas) * alpha
    nu_p = np.maximum(edge - b0s, 0) / (2 * KAPPA)    # informed buy speed
    nu_m = np.maximum(-edge - b0s, 0) / (2 * KAPPA)   # informed sell speed
    Z_p, Z_m = np.maximum(Z, 0), np.maximum(-Z, 0)
    d_p, d_m = b0s + bas * alpha, b0s - bas * alpha   # quote offsets

    pnl_I = np.trapz(np.maximum(np.abs(edge) - b0s, 0) ** 2 / (4 * KAPPA), t, axis=1)
    rev_U = np.trapz(KAPPA * Z ** 2 + b0s * np.abs(Z), t, axis=1)
    pnl = np.column_stack([rev_U - pnl_I, pnl_I, -rev_U])

    vol_rate = nu_p + nu_m + np.abs(Z)
    volume = np.trapz(vol_rate, t, axis=1)
    # signed execution-price deviation from fundamental, quantity-weighted
    dev_num = (nu_p * (d_p + KAPPA * nu_p) - nu_m * (d_m + KAPPA * nu_m)
               + Z_p * (d_p + KAPPA * Z_p) - Z_m * (d_m + KAPPA * Z_m))
    ow_dev = np.trapz(dev_num, t, axis=1) / volume
    fund_ow = np.trapz(price * vol_rate, t, axis=1) / volume
    return pnl, t, price, fund_ow + ow_dev, fund_ow, volume


def plot_3x3(pnl, t, price, ow_price, fund_ow, volume):
    names = ["Market maker PnL", "Informed PnL", "Uninformed PnL"]
    colors = ["#2471a3", "#c0392b", "#1e8449"]
    rng = np.random.default_rng(SEED)
    fig, ax = plt.subplots(3, 3, figsize=(13, 13))
    for i in range(3):
        for j in range(3):
            a = ax[i, j]
            if i == j:
                a.hist(pnl[:, i], bins=60, color=colors[i], alpha=.85, density=True)
                a.axvline(pnl[:, i].mean(), color="black", lw=2,
                          label=f"mean {pnl[:, i].mean():.2f}")
                a.axvline(np.median(pnl[:, i]), color="black", lw=1.5, ls="--",
                          label=f"median {np.median(pnl[:, i]):.2f}")
                a.legend(fontsize=10); a.set_ylabel("Density"); a.set_title(names[i])
            elif i < j:
                idx = rng.choice(len(pnl), 3000, replace=False)
                a.scatter(pnl[idx, j], pnl[idx, i], s=4, alpha=.25, color="#333333")
                a.set_xlabel(names[j]); a.set_ylabel(names[i]); a.set_title("PnL scatter")
            elif (i, j) == (1, 0):
                for k in range(40):
                    a.plot(t, price[k], lw=.8, alpha=.35, color="#2471a3")
                a.plot(t, price.mean(0), color="black", lw=2.5, label="Mean")
                a.fill_between(t, np.percentile(price, 10, axis=0),
                               np.percentile(price, 90, axis=0),
                               color="gray", alpha=.2, label="10-90%")
                a.set_xlabel("Time t"); a.set_ylabel(r"$S_t$")
                a.legend(fontsize=9); a.set_title(r"Stock price $S_t$")
            elif (i, j) == (2, 0):
                a.hist(ow_price, bins=60, color="#8e44ad", alpha=.75, density=True,
                       label="Order-weighted execution price")
                a.hist(fund_ow, bins=60, color="#1e8449", alpha=.55, density=True,
                       label="Order-weighted fundamental")
                a.hist(ow_price - fund_ow, bins=60, color="#c0392b", alpha=.55,
                       density=True, label="Distance (exec. - fund.)")
                a.axvline(0, color="black", lw=1)
                a.set_xlabel("Price / distance"); a.set_ylabel("Density")
                a.legend(fontsize=9); a.set_title("Order-weighted price")
            else:
                a.hist(volume, bins=60, color="#e67e22", alpha=.85, density=True)
                a.axvline(volume.mean(), color="black", lw=2,
                          label=f"mean {volume.mean():.2f}")
                a.set_xlabel("Total gross volume over horizon")
                a.set_ylabel("Density"); a.legend(fontsize=10); a.set_title("Volume")
    fig.suptitle("PnL 3x3 - diagonal histograms, upper PnL scatter\n"
                 "Lower triangle: stock price / order-weighted price / volume",
                 fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, .95])
    return fig


if __name__ == "__main__":
    pnl, t, price, ow_price, fund_ow, volume = simulate()
    labels = ["Market maker", "Informed", "Uninformed"]
    for k, lab in enumerate(labels):
        print(f"{lab:13s} PnL mean {pnl[:, k].mean():7.3f}  sd {pnl[:, k].std():.3f}  "
              f"median {np.median(pnl[:, k]):7.3f}")
    print("PnL correlations:\n", np.round(np.corrcoef(pnl.T), 3))
    print(f"Zero-sum check, max |sum| over paths: {np.abs(pnl.sum(1)).max():.2e}")
    print(f"Terminal price sd {price[:, -1].std():.3f}; volume mean "
          f"{volume.mean():.3f} sd {volume.std():.3f}; order-weighted distance "
          f"mean {(ow_price - fund_ow).mean():.3f} sd {(ow_price - fund_ow).std():.3f}")
    fig = plot_3x3(pnl, t, price, ow_price, fund_ow, volume)
    fig.savefig("pnl_3x3_lower_market.png", dpi=180, bbox_inches="tight")
    print("saved pnl_3x3_lower_market.png")
