"""Figures from results/*.csv (run analysis.py first)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": .3,
                     "figure.dpi": 150})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print(name)


def main():
    r = pd.read_csv(os.path.join(RES, "rolling_dependence_2007_latest.csv"),
                    index_col=0, parse_dates=True)
    # 1 rolling series, paper sample vs extension shading
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, col, lab in [(axes[0], "eff_rank", "effective rank (entropy)"),
                         (axes[1], "avg_abs_corr", "mean |pairwise correlation|")]:
        ax.plot(r.index, r[col], lw=.8, color="#2456a6")
        ax.axvspan(pd.Timestamp("2025-01-01"), r.index.max(),
                   color="orange", alpha=.18, label="extension (ours)")
        ax.set_ylabel(lab)
        ax.legend(loc="best", fontsize=9)
    axes[0].set_title("49 industries, 60-day rolling windows: paper sample "
                      "2007-2024 + extension to Oct 2026")
    save(fig, "rolling_effrank_corr.png")

    # 2 yearly
    y = pd.read_csv(os.path.join(RES, "yearly_extension.csv"), index_col=0)
    fig, ax1 = plt.subplots(figsize=(10, 4.2))
    ax1.bar(y.index, y.eff_rank, color="#7aa6d9", label="effective rank")
    ax1.set_ylabel("effective rank (yearly mean)")
    ax2 = ax1.twinx()
    ax2.plot(y.index, y.avg_abs_corr, "o-", color="#b03a2e",
             label="mean |corr|")
    ax2.set_ylabel("mean |correlation|")
    ax1.set_title("Yearly means: decorrelation since ~2017, interrupted 2020-22")
    save(fig, "yearly_extension.png")

    # 3 lead-lag both conventions
    ll = pd.read_csv(os.path.join(RES, "leadlag_paper_sample.csv"), index_col=0)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(ll.index, ll.corr_paper_def, label="paper definition: corr(eff_rank(t+tau), VIX(t))")
    ax.plot(ll.index, ll.corr_author_code, "--",
            label="author code convention (mirror image)")
    ax.axhline(0, color="k", lw=.8)
    ax.set_xlabel("tau (trading days)")
    ax.set_ylabel("correlation")
    ax.set_title("Lead-lag: minimum at eff_rank 10 days AFTER VIX")
    ax.legend(fontsize=9)
    save(fig, "leadlag.png")

    # 4 events
    ev = pd.read_csv(os.path.join(RES, "events.csv"))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for name, sub in ev.groupby("event"):
        ax.plot(sub.offset, sub.eff_rank, lw=1.2, label=name)
    ax.axvline(0, color="k", ls="--", lw=.8)
    ax.set_xlabel("trading days from event date")
    ax.set_ylabel("effective rank (60-day window ending that day)")
    ax.set_title("Effective rank around events (full -30..+30 path)")
    ax.legend(fontsize=8, ncol=2)
    save(fig, "events.png")

    # 5 ACH
    ach = pd.read_csv(os.path.join(RES, "ach_grid.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].plot(ach.rho, ach.eff_rank_pop, label="population")
    axes[0].plot(ach.rho, ach.eff_rank_sim60, "--", label="60-day sample windows")
    axes[0].set_xlabel("rho (common-factor share)")
    axes[0].set_ylabel("effective rank (N=49)")
    axes[0].legend(fontsize=9)
    axes[1].plot(ach.rho, ach.pc1_pop, label="PC1 population")
    axes[1].plot(ach.rho, ach.avg_abs_corr_sim60, "--",
                 label="mean |corr| simulated")
    axes[1].plot([0, 1], [0, 1], ":", color="grey", label="rho itself")
    axes[1].set_xlabel("rho")
    axes[1].legend(fontsize=9)
    fig.suptitle("ACH one-factor model: analytic vs simulated")
    save(fig, "ach_grid.png")

    # 6 eff rank vs VIX scatter (extension sample)
    j = r.dropna(subset=["vix"])
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.scatter(j.vix, j.eff_rank, s=4, alpha=.35, color="#2456a6")
    ax.set_xlabel("VIX")
    ax.set_ylabel("effective rank")
    ax.set_title("Effective rank vs VIX (2007-Oct 2026 windows)")
    save(fig, "effrank_vs_vix.png")

    # 7 tradability curves (5bp)
    c = pd.read_csv(os.path.join(RES, "tradability_curves.csv"),
                    index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for col in ["buy_hold_EW49", "halve_when_corr_top_quintile",
                "halve_when_realised_vol_top_quintile",
                "vol_target_15_realised"]:
        if col in c:
            ax.plot(c.index, c[col], lw=1.1, label=col)
    ax.set_yscale("log")
    ax.set_ylabel("growth of 1 (log scale, 5bp/unit turnover)")
    ax.set_title("Causal de-risking rules on equal-weight 49 industries (ours)")
    ax.legend(fontsize=8)
    save(fig, "tradability.png")


if __name__ == "__main__":
    main()
