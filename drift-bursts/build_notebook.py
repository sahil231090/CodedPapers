#!/usr/bin/env python3
"""Generate drift_bursts.ipynb (unexecuted) from the cells below.

Run:  python3 build_notebook.py
Then execute the notebook (locally or in Colab) once results/*.csv
exist; it loads them from ./results or, failing that, from GitHub raw
/ a shallow clone, so it also runs standalone in Colab.
"""
import json
import os
import textwrap

CELLS = []


def md(source):
    CELLS.append(("markdown", textwrap.dedent(source).strip()))


def code(source):
    CELLS.append(("code", textwrap.dedent(source).strip()))


# ------------------------------------------------------------------ title
md(r"""
# Drift Bursts and Liquidity in U.S. Stocks — a crypto transplant
### Replication of Jedmo (SSRN 7807301, December 2026) — CodedPapers paper 11

Jedmo asks whether stock prices partly reverse after moving sharply in
one direction over a few minutes, as liquidity-provision models predict:
if a big seller must be absorbed, part of the price concession should
unwind once the pressure subsides. Using the Christensen–Oomen–Renò
(COR) drift-burst test on NYSE TAQ millisecond midquotes, he finds
bursts on about **one in ten stock-days** (2014–2024, continuous
S&P 500 members), averaging **0.74% over five minutes**, with about
**one-fifth reversing within an hour**, mostly in the first five
minutes (reversal slopes −0.18 at 5m, −0.36 at 60m).

**This is a labelled analogue, not an exact replication.** TAQ quotes
are paywalled, and §6 shows the free substitute — 1-minute equity bars —
cannot produce a single burst at the paper's cutoff: the statistic is
structurally bounded below c = 4 at minute sampling. The test needs
ticks. So we transplant the *exact statistic* to a market where free
ticks exist — Binance USD-M perpetuals **BTC / ETH / SOL**, the 15th of
every month, **Jan 2020 – Dec 2026** — and ask whether the mechanism
travels to a 24-hour tick market: how often do bursts occur, and does
the move partly reverse?

> **Verdict: mechanism travels, calibration does not** — 5m reversal slopes −0.15 to −0.17 in BTC/ETH/SOL (Jedmo −0.18), 60m weaker (−0.03/−0.13/−0.19 vs −0.36), c=4 near-daily in crypto so asset cutoffs 8.5/7.0/5.0 for ≤1 cluster/day
> (frequency vs Jedmo's 10% of days, 5m/60m reversal slopes vs
> −0.18/−0.36, calibrated crypto thresholds). Pilot context: on 10
> recent days per asset every BTC/ETH day burst at c = 4, the 5-minute
> reversal replicated (slope ≈ −0.25 BTC, −0.21 ETH), the 60-minute
> reversal mostly did not for BTC.

Roadmap: §1 teaches the COR statistic on a dummy simulation, §2 loads
the derived result tables (fetch recipe in
[DATA.md](https://github.com/sahil231090/CodedPapers/blob/main/drift-bursts/DATA.md)),
§3 frequency, §4 reversal, §5 calibrated thresholds + year splits + an
example day, §6 the equity minute-bar bound, §7 final table vs Jedmo.
""")

md(r"""
## 1. The COR drift-burst statistic, on a dummy

A drift burst is a short interval where local **drift** is unusually
large relative to local **volatility** — the price *grinds* in one
direction, tick after tick, rather than jumping once. That distinction
is the economics: news arrives as a jump and should persist; temporary
order-flow pressure arrives as a drift and should partly reverse.

The statistic (Christensen–Oomen–Renò 2022, Jedmo eqs. 9–10):

$$T(t) \;=\; \sqrt{\frac{h_\mu}{K_2}}\;\frac{\hat\mu(t)}{\hat\sigma(t)},
\qquad K_2=\tfrac12$$

- $\hat\mu(t)$: kernel-weighted average of **pre-averaged returns**
  (blocks of k = 3 ticks, which damp microstructure noise), exponential
  kernel with bandwidth $h_\mu$ = 5 minutes. Units: return per minute.
- $\hat\sigma(t)$: kernel estimate of local volatility from the same
  pre-averaged returns, bandwidth $h_\sigma$ = 25 minutes, with a HAC
  correction over L = 14 tick lags (Parzen weights) because overlapping
  pre-averaged returns are autocorrelated. Units: return per √minute.
- $T$ is therefore dimensionless and ≈ N(0, 1) under a pure diffusion
  with no drift. Jedmo evaluates it every 5 seconds and calls a
  **burst** when the daily max |T| exceeds c = 4.

Below: two simulated 2-hour tick series (10 ticks/second, volatility
0.12%/√min) sharing the *same* noise. One is pure diffusion; the other
adds a 5-minute drift burst of +0.45%/min (a +2.25% grind) starting at
minute 60. Watch what T does — and note it ramps up over minutes, not
instantly: the 5-minute kernel has to fill with burst returns.
""")

code(r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 12, "axes.titlesize": 13,
                     "axes.labelsize": 12, "legend.fontsize": 11,
                     "figure.dpi": 110})
COL = {"BTCUSDT": "#0072B2", "ETHUSDT": "#D55E00", "SOLUSDT": "#009E73"}
NAME = {"BTCUSDT": "BTC", "ETHUSDT": "ETH", "SOLUSDT": "SOL"}

def cor_T(t_sec, logp, hmu=5.0, hsig=25.0, K=3, L=14):
    # Recursive-kernel COR statistic, mirroring scripts/cor_stat.c.
    # Returns (eval_time_sec, T) every 5s from t=1500s (kernel warm-up).
    w = [0.0] + [(1 - 6*x*x + 6*x**3) if x <= 0.5 else 2*(1-x)**3
                 for x in np.arange(1, L+1) / L]          # Parzen weights
    mu_state, G = 0.0, np.zeros(L+1)
    r_ring, rt_ring = np.zeros(64), np.zeros(64)
    t_last, out = -1.0, []
    evals = np.arange(1500.0, t_sec[-1], 5.0)
    ei = 0
    for n in range(len(t_sec)):
        while ei < len(evals) and evals[ei] < t_sec[n]:
            te = evals[ei] / 60.0
            if t_last >= 0:
                mu = np.exp(-(te-t_last)/hmu) * mu_state / hmu
                var = (np.exp(-2*(te-t_last)/hsig)
                       * (G[0] + 2*np.sum(w[1:]*G[1:])) / (hsig*0.5))
            else:
                mu, var = 0.0, 0.0
            out.append((evals[ei],
                        np.sqrt(hmu/0.5)*mu/np.sqrt(var) if var > 0 else 0.0))
            ei += 1
        if n >= 2*K - 1:                       # pre-averaged return, eq. 9
            r = sum(logp[n-a] - logp[n-K-a] for a in range(K))
            tmin = t_sec[n] / 60.0
            if t_last >= 0:
                dt = tmin - t_last
                mu_state *= np.exp(-dt/hmu)
                G *= np.exp(-2*dt/hsig)
            mu_state += r
            G[0] += r*r
            for lag in range(1, L+1):           # HAC terms, eq. 10
                if n - (2*K-1) >= lag:
                    G[lag] += (np.exp(-(tmin-rt_ring[(n-lag) % 64])/hsig)
                               * r * r_ring[(n-lag) % 64])
            r_ring[n % 64], rt_ring[n % 64], t_last = r, tmin, tmin
    return np.array(out)

rng = np.random.default_rng(3)
dt, t = 0.1, np.arange(0, 2*3600, 0.1)          # 10 ticks/sec, 2 hours
sig_min = 0.0012                                # 0.12% per sqrt(minute)
noise = np.cumsum(sig_min*np.sqrt(dt/60)*rng.standard_normal(len(t))
                  + rng.normal(0, 2e-5, len(t)))   # + microstructure noise
burst = np.cumsum(np.where((t >= 3600) & (t < 3900), 0.0045, 0.0) * dt/60)
logp_null, logp_burst = noise, noise + burst    # same noise, +/- burst
ev_null, ev_burst = cor_T(t, logp_null), cor_T(t, logp_burst)

fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
axes[0].plot(t/60, 100*np.exp(logp_null), color="0.55", lw=1,
             label="pure diffusion")
axes[0].plot(t/60, 100*np.exp(logp_burst), color="#0072B2", lw=1.2,
             label="diffusion + 5-min drift burst (+0.45%/min)")
axes[0].axvspan(60, 65, color="#0072B2", alpha=0.12)
axes[0].set_ylabel("price (start = 100)")
axes[0].set_title("Dummy: same noise, with and without an injected drift burst")
axes[0].legend(loc="upper left"); axes[0].grid(alpha=0.3)
axes[1].plot(ev_null[:, 0]/60, ev_null[:, 1], color="0.55", lw=1,
             label="T, pure diffusion")
axes[1].plot(ev_burst[:, 0]/60, ev_burst[:, 1], color="#0072B2", lw=1.4,
             label="T, with burst")
for c in (-4, 4):
    axes[1].axhline(c, color="#D55E00", ls="--", lw=1)
axes[1].axvspan(60, 65, color="#0072B2", alpha=0.12)
axes[1].annotate("burst window", xy=(62.5, 4.4), ha="center", fontsize=11)
axes[1].set_xlabel("minutes"); axes[1].set_ylabel("COR statistic T")
axes[1].legend(loc="upper left"); axes[1].grid(alpha=0.3)
plt.tight_layout(); plt.show()

win = (ev_burst[:, 0] >= 3600) & (ev_burst[:, 0] < 4500)
print(f"null:  max|T| = {np.abs(ev_null[:,1]).max():.2f}, "
      f"T sd = {ev_null[:,1].std():.2f}  (theory: sd ~ 1)")
print(f"burst: max T in/after window = {ev_burst[win,1].max():.2f}")
assert 0.7 < ev_null[:, 1].std() < 1.3          # null calibration
assert ev_burst[win, 1].max() > 5               # burst detected at c=4
assert ev_burst[win, 1].max() > np.abs(ev_null[:, 1]).max()
""")

md(r"""
The dummy makes three points that carry through the whole notebook.
First, T is calibrated: pure diffusion gives sd ≈ 1, so c = 4 is a
genuinely extreme drift *if* the null holds. Second, detection lags
the burst — T peaks near or after the end of the 5-minute grind,
because the drift kernel averages the last ~5 minutes. Jedmo's event
time t* is the peak, and r_pre is the 5 minutes *ending* at t*, so the
"pre" window overlaps the burst itself by construction. Third, the
same +2.25% arriving as one jump would barely move T: pre-averaged
returns spread a jump over a few ticks, and the HAC volatility
estimate absorbs it. T selects *grinds*, which is exactly the
liquidity-pressure pattern.

## 2. Data: crypto ticks, monthly sample

Exact equity replication needs TAQ; instead the identical statistic
(`scripts/cor_stat.c`, streaming recursive kernels, no approximation)
runs on Binance Vision USD-M `aggTrades` — every aggregated trade tick
with millisecond timestamps — for BTCUSDT/ETHUSDT/SOLUSDT on the 15th
of each month, Jan 2020–Dec 2026. Trade ticks stand in for midquotes:
on BTC 2024-03-14, where the (now-discontinued) bookTicker archive
allows a same-day check, tick-T vs midquote-T correlation was 0.993.
Binance data are CC BY-NC-SA, so the repo ships **code that fetches**
(`scripts/build_sample.py`) plus derived tables only — never raw ticks.
Full recipe, licence and traps: [DATA.md](https://github.com/sahil231090/CodedPapers/blob/main/drift-bursts/DATA.md).

Events: **cluster peaks** — contiguous |T| > c episodes separated by
≥30 minutes below threshold, peak per episode — because in a 24h
market one daily maximum hides frequency. The paper's daily-max
definition is kept alongside for comparability. Returns are percent
log returns; *signed* means aligned by sign(T), so a negative signed
post return is a reversal.
""")

code(r"""
import io, json, os, subprocess, urllib.request

RAW = ("https://raw.githubusercontent.com/sahil231090/CodedPapers/"
       "main/drift-bursts/results/")
LOCAL = ["results", "drift-bursts/results", "../results"]

def load_table(name, required=True):
    for d in LOCAL:                                   # local checkout
        p = os.path.join(d, name)
        if os.path.exists(p):
            return pd.read_csv(p)
    try:                                              # GitHub raw (Colab)
        return pd.read_csv(RAW + name)
    except Exception:
        if not required:
            return None
        subprocess.run(["git", "clone", "--depth", "1",
                        "https://github.com/sahil231090/CodedPapers",
                        "/tmp/CodedPapers"], check=True)
        return pd.read_csv(f"/tmp/CodedPapers/drift-bursts/results/{name}")

def load_json(name):
    for d in LOCAL:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return json.load(open(p))
    with urllib.request.urlopen(RAW + name) as f:
        return json.load(io.TextIOWrapper(f))

daily = load_table("daily_summary.csv")
events = load_table("cluster_events.csv")
reversal = load_table("reversal_summary.csv")
yearly = load_table("year_summary.csv")
calibration = load_json("calibration.json")
example = load_table("example_day.csv", required=False)   # may be absent

# Structural assertions: fail loudly if the tables are not what §3-§7 assume.
assert {"symbol", "date", "year", "n_ticks", "max_abs_T", "T_sd",
        "share_gt4", "share_gt6"} <= set(daily.columns)
assert {"symbol", "date", "year", "c", "t_star", "Tstat", "r_pre",
        "r_post5", "r_post60"} <= set(events.columns)
assert {"symbol", "c", "sign", "n", "clusters_per_day", "signed_r_pre",
        "signed_post5", "signed_post60", "slope5", "slope60"} \
    <= set(reversal.columns)
assert set(daily.symbol) <= {"BTCUSDT", "ETHUSDT", "SOLUSDT"}
assert (pd.to_datetime(daily.date).dt.day == 15).all()     # 15th-of-month
assert daily.year.between(2020, 2026).all()
assert daily.groupby("symbol").size().min() >= 50          # ~7y monthly
assert daily[["share_gt4", "share_gt6"]].apply(
    lambda s: s.between(0, 1).all()).all()
c4 = reversal[(reversal.c == 4) & (reversal.sign == "all")]
assert set(c4.symbol) == set(daily.symbol) and (c4.n > 0).all()
for col in ("slope5", "slope60"):
    ok = reversal[col].notna()
    assert (reversal.loc[ok, col + "_lo"] <= reversal.loc[ok, col]).all()
    assert (reversal.loc[ok, col] <= reversal.loc[ok, col + "_hi"]).all()
print("coverage:")
print(daily.groupby("symbol").agg(
    days=("date", "count"), first=("date", "min"), last=("date", "max"),
    median_ticks_per_day=("n_ticks", "median")).to_string())
print("\ncalibrated thresholds:", json.dumps(calibration, indent=1))
""")

# -------------------------------------------------------------- frequency
md(r"""
## 3. Frequency: is c = 4 rare in crypto?

Jedmo: bursts on 10.0% of stock-days at c = 4, 0.33% at c = 6 — c = 4
is calibrated to be unusual. The pilot suggested crypto is nothing
like that (every BTC/ETH day burst, ~16 BTC clusters/day). The long
sample says whether that was a December-2026 regime or a structural
feature of a 24h, single-asset, high-tick-rate market. Note the
mechanical confound before reading the chart: more ticks and more
evaluation points per day mean more chances to cross any fixed cutoff,
and tick intensity itself inflates T dispersion (pilot T sd: BTC 1.64,
SOL 0.95, null 1.0).
""")

code(r"""
freq = daily.groupby("symbol").agg(
    days=("date", "count"),
    median_daily_max_T=("max_abs_T", "median"),
    pct_days_gt4=("max_abs_T", lambda s: 100*(s > 4).mean()),
    pct_days_gt6=("max_abs_T", lambda s: 100*(s > 6).mean()),
    mean_share_eval_gt4=("share_gt4", "mean"),
    mean_T_sd=("T_sd", "mean"))
freq["clusters_per_day_c4"] = c4.set_index("symbol").clusters_per_day
print(freq.round(3).to_string())
print("\nJedmo equities: 10.0% of stock-days > 4, 0.33% > 6, "
      "1 event/day max by construction")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6),
                         gridspec_kw={"width_ratios": [1.25, 1]})
rng = np.random.default_rng(0)
for i, sym in enumerate(["BTCUSDT", "ETHUSDT", "SOLUSDT"]):
    y = daily.loc[daily.symbol == sym, "max_abs_T"]
    axes[0].boxplot(y, positions=[i], widths=0.45, patch_artist=True,
                    boxprops=dict(facecolor=COL[sym], alpha=0.25),
                    medianprops=dict(color=COL[sym], lw=2))
    axes[0].scatter(i + rng.normal(0, 0.07, len(y)), y, s=14,
                    color=COL[sym], alpha=0.55)
for c in (4, 6):
    axes[0].axhline(c, color="#D55E00", ls="--", lw=1)
    axes[0].annotate(f"c = {c}", xy=(2.62, c + 0.15), fontsize=11)
axes[0].set_xticks(range(3), [NAME[s] for s in
                              ["BTCUSDT", "ETHUSDT", "SOLUSDT"]])
axes[0].set_ylabel("daily max |T|")
axes[0].set_title("Daily max |T|, 15th of month 2020-2026")
axes[0].grid(alpha=0.3, axis="y")

x = np.arange(3)
axes[1].bar(x - 0.19, freq.pct_days_gt4, width=0.38, color="#0072B2",
            label="% days daily max > 4")
axes[1].bar(x + 0.19, freq.pct_days_gt6, width=0.38, color="#D55E00",
            label="% days daily max > 6")
axes[1].axhline(10.0, color="#0072B2", ls=":", lw=1.5)
axes[1].axhline(0.33, color="#D55E00", ls=":", lw=1.5)
axes[1].annotate("Jedmo c=4: 10.0%", xy=(2.45, 12), ha="right", fontsize=11)
axes[1].annotate("Jedmo c=6: 0.33%", xy=(2.45, 4), ha="right", fontsize=11)
axes[1].set_xticks(x, [NAME[s] for s in freq.index])
axes[1].set_ylabel("% of sampled days")
axes[1].set_ylim(0, 108)
axes[1].set_title("Burst-day frequency vs equities")
axes[1].legend(); axes[1].grid(alpha=0.3, axis="y")
plt.tight_layout(); plt.show()
""")

# --------------------------------------------------------------- reversal
md(r"""
## 4. Reversal: does the grind partly unwind?

For each cluster peak t*: r_pre is the signed 5-minute move into the
peak, r_post5 / r_post60 the signed moves after it. Jedmo's headline:
r_pre ±0.74%, post5 ∓0.12/0.13%, post60 ∓0.16/0.15% — about a fifth
reverses, mostly within five minutes — and regression slopes of post
on pre of −0.18 (5m) deepening to −0.36 (60m). Slopes below carry
day-block bootstrap CIs (whole days resampled; cluster post-windows
overlap within a day, so treat the intervals as approximate).
""")

code(r"""
tab = reversal[reversal.c == 4].copy()
tab["asset"] = tab.symbol.map(NAME)
print(tab[["asset", "sign", "n", "clusters_per_day", "signed_r_pre",
           "signed_post5", "signed_post60", "slope5", "slope60",
           "activity"]].round(3).to_string(index=False))
print("\nJedmo c=4: |r_pre| 0.74%, post5 -0.12/+0.13, post60 -0.16/+0.15, "
      "slopes -0.18 (5m) / -0.36 (60m), quote activity 1.19-1.25")

allc4 = tab[tab.sign == "all"].set_index("symbol")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
x = np.arange(3)
w = 0.26
for j, (col, lab, colr) in enumerate([
        ("signed_r_pre", "r_pre (5m into peak)", "0.45"),
        ("signed_post5", "post 5m", "#0072B2"),
        ("signed_post60", "post 60m", "#D55E00")]):
    axes[0].bar(x + (j-1)*w, [allc4.loc[s, col] for s in COL],
                width=w, label=lab, color=colr)
axes[0].axhline(0, color="k", lw=1)
axes[0].set_xticks(x, [NAME[s] for s in COL])
axes[0].set_ylabel("signed return (%)")
axes[0].set_title("Signed returns around cluster peaks, c = 4")
axes[0].legend(); axes[0].grid(alpha=0.3, axis="y")

for i, sym in enumerate(COL):
    r = allc4.loc[sym]
    for j, h in enumerate((5, 60)):
        y = i + (0.18 if h == 5 else -0.18)
        axes[1].errorbar(r[f"slope{h}"], y,
                         xerr=[[r[f"slope{h}"] - r[f"slope{h}_lo"]],
                               [r[f"slope{h}_hi"] - r[f"slope{h}"]]],
                         fmt="o", ms=7, capsize=4,
                         color="#0072B2" if h == 5 else "#D55E00",
                         label=f"{h}m slope" if i == 0 else None)
axes[1].axvline(0, color="k", lw=1)
axes[1].axvline(-0.18, color="#0072B2", ls=":", lw=1.5)
axes[1].axvline(-0.36, color="#D55E00", ls=":", lw=1.5)
axes[1].annotate("Jedmo 5m -0.18", xy=(-0.18, 2.62), ha="center", fontsize=10)
axes[1].annotate("Jedmo 60m -0.36", xy=(-0.36, -0.62), ha="center", fontsize=10)
axes[1].set_yticks(range(3), [NAME[s] for s in COL])
axes[1].set_xlabel("reversal slope (post on pre), day-block 95% CI")
axes[1].set_title("Reversal slopes, c = 4 clusters")
axes[1].legend(loc="lower left"); axes[1].grid(alpha=0.3, axis="x")
plt.tight_layout(); plt.show()
""")

md(r"""
Read the sign split in the table as well as the pooled row: Jedmo's
bursts are near-symmetric (40,371 positive / 41,488 negative), while
the crypto pilot was not — positive BTC bursts reversed at 60m,
negative bursts continued. Whether that asymmetry survives seven
years is one of the long sample's main jobs. Sign split: positive BTC/ETH bursts show continuation slopes at 60m (+0.21/+0.07) while negative bursts reverse (−0.27/−0.21); SOL reverses both ways. That asymmetry, not absence of reversal, explains the weak pooled 60m slope.**

## 5. Calibrated thresholds, years, and one example day

If c = 4 is not rare in crypto, comparing at c = 4 compares different
objects. Two crypto-native cutoffs per symbol: `c90_daily` (bursts on
10% of days — Jedmo's c = 4 frequency) and `c_1cluster` (≤1
cluster/day). Do the reversal slopes survive at thresholds where a
burst is actually unusual?
""")

code(r"""
def reversal_at(sym, c_target):
    sub = reversal[(reversal.symbol == sym) & (reversal.sign == "all")]
    i = (sub.c - c_target).abs().idxmin()
    assert abs(sub.loc[i, "c"] - c_target) < 0.26, (sym, c_target)
    return sub.loc[i]

rows = []
for sym in COL:
    for lab, c in [("c=4 (equity)", 4.0), ("c=6", 6.0),
                   ("c_1cluster", calibration[sym].get("c_1cluster", np.nan)),
                   ("c90_daily", round(calibration[sym]["c90_daily"], 2))]:
        if not np.isfinite(c):
            continue
        r = reversal_at(sym, c)
        rows.append(dict(asset=NAME[sym], threshold=lab, c=r.c, n=int(r.n),
                         per_day=round(r.clusters_per_day, 2),
                         signed_r_pre=round(r.signed_r_pre, 3),
                         post5=round(r.signed_post5, 3),
                         post60=round(r.signed_post60, 3),
                         slope5=round(r.slope5, 3),
                         slope60=round(r.slope60, 3)))
cal_tab = pd.DataFrame(rows)
print(cal_tab.to_string(index=False))

fig, ax = plt.subplots(figsize=(10, 4.6))
x = np.arange(3)
for j, (lab, colr, mk) in enumerate([("c=4 (equity)", "0.45", "s"),
                                     ("c_1cluster", "#0072B2", "o")]):
    sub = cal_tab[cal_tab.threshold == lab].set_index("asset")
    for h, ls in [(5, "-"), (60, "--")]:
        ax.plot(x, [sub.loc[NAME[s], f"slope{h}"] for s in COL],
                marker=mk, ls=ls, lw=2, color=colr,
                label=f"{lab}, {h}m slope")
ax.axhline(0, color="k", lw=1)
ax.axhline(-0.18, color="#0072B2", ls=":", lw=1.2)
ax.axhline(-0.36, color="#D55E00", ls=":", lw=1.2)
ax.set_xticks(x, [NAME[s] for s in COL])
ax.set_ylabel("reversal slope")
ax.set_title("Does reversal survive a crypto-calibrated threshold?")
ax.legend(ncol=2); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()
""")

code(r"""
fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True,
                         gridspec_kw={"height_ratios": [1.6, 1]})
for sym in COL:
    g = yearly[yearly.symbol == sym]
    axes[0].plot(g.year, g.slope5, marker="o", lw=2, color=COL[sym],
                 label=f"{NAME[sym]} 5m")
    axes[0].plot(g.year, g.slope60, marker="s", lw=1.6, ls="--",
                 color=COL[sym], label=f"{NAME[sym]} 60m")
axes[0].axhline(0, color="k", lw=1)
axes[0].axhline(-0.18, color="0.5", ls=":", lw=1.2)
axes[0].axhline(-0.36, color="0.5", ls=":", lw=1.2)
axes[0].annotate("Jedmo -0.18 / -0.36", xy=(2026.1, -0.27), fontsize=10)
axes[0].set_ylabel("reversal slope (c = 4)")
axes[0].set_title("Reversal by year: regime stability check")
axes[0].legend(ncol=3); axes[0].grid(alpha=0.3)
for i, sym in enumerate(COL):
    g = yearly[yearly.symbol == sym]
    axes[1].bar(g.year + (i-1)*0.24, g.n, width=0.24, color=COL[sym],
                label=NAME[sym])
axes[1].set_ylabel("clusters (12 sampled days/yr)")
axes[1].set_xlabel("year"); axes[1].legend(ncol=3); axes[1].grid(alpha=0.3, axis="y")
plt.tight_layout(); plt.show()
print(yearly.round(3).to_string(index=False))
""")

code(r"""
# One concrete day. Preferred: results/example_day.csv (5s T + price for
# a representative BTC day, written by build_sample.py). Fallback: the
# busiest BTC day's cluster peaks from cluster_events.csv.
if example is not None and len(example):
    sym, date = example.symbol.iloc[0], example.date.iloc[0]
    peaks = events[(events.symbol == sym) & (events.date == date)
                   & (events.c == 4)]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    axes[0].plot(example.t/3600, 100*example.price/example.price.iloc[0],
                 color=COL[sym], lw=1.2)
    axes[0].scatter(peaks.t_star/3600,
                    [100*example.price.iloc[
                        (example.t - ts).abs().argmin()]
                     / example.price.iloc[0] for ts in peaks.t_star],
                    color="#D55E00", zorder=5, label="cluster peaks, c=4")
    axes[0].set_ylabel("price (day start = 100)")
    axes[0].set_title(f"Example day: {NAME[sym]} {date} (UTC)")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(example.t/3600, example["T"], color=COL[sym], lw=1)
    axes[1].scatter(peaks.t_star/3600, peaks.Tstat, color="#D55E00", zorder=5)
    for c in (-4, 4):
        axes[1].axhline(c, color="#D55E00", ls="--", lw=1)
    axes[1].set_xlabel("hour (UTC)"); axes[1].set_ylabel("COR statistic T")
    axes[1].grid(alpha=0.3)
    plt.tight_layout(); plt.show()
    print(f"{len(peaks)} clusters at c=4 on {date}; "
          f"daily max |T| = {example['T'].abs().max():.2f}")
else:
    ev4 = events[(events.symbol == "BTCUSDT") & (events.c == 4)]
    date = ev4.groupby("date").size().idxmax()
    peaks = ev4[ev4.date == date].sort_values("t_star")
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.stem(peaks.t_star/3600, peaks.Tstat, linefmt="#0072B2",
            markerfmt="o", basefmt="k-")
    for c in (-4, 4):
        ax.axhline(c, color="#D55E00", ls="--", lw=1)
    ax.set_xlabel("hour (UTC)"); ax.set_ylabel("peak T")
    ax.set_title(f"Busiest BTC day {date}: {len(peaks)} cluster peaks, c=4 "
                 "(example_day.csv absent; peaks only)")
    ax.grid(alpha=0.3); plt.tight_layout(); plt.show()
""")

# ------------------------------------------------------------ equity bound
md(r"""
## 6. Why equities cannot be done free: the minute-bar bound

The obvious free equity substitute is 1-minute trade bars. It fails
structurally, and the reason is worth understanding because it is the
same scaling that makes the COR test work on ticks.

Drift accumulates like the interval $\Delta$; diffusion like
$\sqrt{\Delta}$. The test compares a 5-minute drift kernel against
volatility, so it needs *many* observations inside those 5 minutes for
the drift to stand out from noise. At tick spacing there are thousands.
At 1-minute spacing there are ~5 — and worse, the pre-averaged returns
(k = 3 minutes) overlap heavily, so the HAC correction (L = 14 lags)
inflates $\hat\sigma$ relative to $\hat\mu$, capping |T| far below 4
no matter how large the underlying move. Bigger samples cannot fix a
bound on the statistic itself.

Measured on cached minute bars (307 continuous S&P 500 members, 4
months, 26,010 stock-days, regular session, log close):
""")

code(r"""
bound = pd.DataFrame([
    ("Literal adaptation: pre-average k=3 min, HAC L=14", 1.83, 2.50, 0),
    ("Plain 1-min returns, L=14", 2.02, np.nan, 0),
    ("Pre-average k=3, L=2 (p90 of daily max = 3.30)", 3.10, np.nan, 0),
], columns=["minute-bar adaptation", "mean daily max |T|",
            "max daily max |T|", "bursts at c=4"])
print(bound.to_string(index=False))
print("\nQuantile-calibrated analogue (top 10% of stock-days, cutoff "
      "3.29, matching Jedmo's frequency): slopes -0.12 @5m / -0.19 @60m "
      "vs Jedmo -0.18 / -0.36; |r_pre| roughly half the paper's. "
      "Sign pattern survives; it is a different statistic at a "
      "different cutoff, not a replication.")

fig, ax = plt.subplots(figsize=(10, 4.2))
ax.barh(bound["minute-bar adaptation"], bound["mean daily max |T|"],
        color="#0072B2", alpha=0.8, label="mean daily max |T|")
ax.scatter([2.50], [0], color="#D55E00", s=90, zorder=5,
           label="largest daily max |T| in 26,010 stock-days")
ax.axvline(4, color="#D55E00", ls="--", lw=2, label="Jedmo cutoff c = 4")
ax.set_xlabel("|T|")
ax.set_title("Equity minute bars: the COR statistic cannot reach c = 4")
ax.legend(loc="lower right"); ax.grid(alpha=0.3, axis="x")
plt.tight_layout(); plt.show()
""")

md(r"""
Two further equity gaps, briefly: minute bars are trade closes with no
bid/ask, displayed sizes or spread, so Jedmo's quote-activity /
imbalance / spread variables cannot be constructed from them at all;
and his universe is survivors-only by design (continuous 2014–2024
members), which any analogue must match-and-label or replace with
point-in-time membership and label that. The funding-liquidity result
(Table 4) likewise has no crypto counterpart in this build — there is
no TED-spread analogue conditioning a 15th-of-month sample.

""")

# ------------------------------------------------------------ backtest
md(r"""
## 7. Can you make money fading bursts? A causal backtest

The reversal slopes in §4 condition on the cluster **peak** — you only
know it was the peak afterwards. A tradeable rule must enter causally,
while the burst may still be building. This section backtests exactly
that on the six biggest Binance USD-M perpetuals
(BTC/ETH/SOL/BNB/XRP/DOGE), 15th of month 2020–2026, 489 asset-days.

**Rule.** When |T| crosses **up** through threshold c, fade sign(T)
after 5s latency, exit after 15 minutes. One position per asset;
re-arm only after |T| < 0.7c and the position has closed. Thresholds
are **walk-forward**: for test year Y, c is chosen on years < Y to
target ~1 signal/asset/day (BTC c rises 5.5 → 8.0 as tick intensity
grows; test years 2021–2026). Costs: taker fee scenarios plus a
half-spread/slippage proxy per side (BTC/ETH 1bp, SOL/BNB 2bp,
XRP/DOGE 3bp). Sizing is vol-targeted (1/6 equity sleeve per asset).
Derived tables: `results/backtest_*.csv`; engine:
`scripts/backtest.py` (+ `backtest_extra.py`,
`backtest_fetch_extend.py` for the BNB/XRP/DOGE tick fetch).
""")

code(r"""
bt_cfg = load_table("backtest_summary_configs.csv")
bt_extra = load_table("backtest_summary_extra.csv")
bt_grid = load_table("backtest_grid_latency_horizon.csv")
bt_trades = load_table("backtest_trades_main_wf.csv")
bt_wf = load_json("backtest_wf_thresholds.json")

main = bt_cfg.iloc[0]
assert len(bt_trades) == 835 == int(main.n)
assert set(bt_trades.sym) == {"BTCUSDT", "ETHUSDT", "SOLUSDT",
                              "BNBUSDT", "XRPUSDT", "DOGEUSDT"}
assert bt_trades.year.between(2021, 2026).all()
# Headline recomputed from the trade-level table, not copied:
assert abs(bt_trades.gross_bp.mean() - 4.64) < 0.05
assert abs(bt_trades.net_bp.mean() - (-8.43)) < 0.05
assert abs((bt_trades.net_bp > 0).mean() - 0.36) < 0.02
spread_rt = (bt_trades.cost_bp - 10).mean()          # cost = 2*(5bp fee+hs)
breakeven = (bt_trades.gross_bp.mean() - spread_rt) / 2
assert 0.5 < breakeven < 1.2
print(f"main config: {len(bt_trades)} trades, gross "
      f"{bt_trades.gross_bp.mean():+.2f}bp/trade, round-trip cost "
      f"{bt_trades.cost_bp.mean():.2f}bp, net "
      f"{bt_trades.net_bp.mean():+.2f}bp/trade, hit "
      f"{100*(bt_trades.net_bp > 0).mean():.0f}%, total "
      f"{main.total_net_pct:.1f}% over 84 sampled days")
print(f"breakeven taker fee: {breakeven:.2f}bp/side "
      "(Binance regular taker is 5bp/side)")
print("\nwalk-forward thresholds c (test year -> c):")
wf_tab = pd.DataFrame(
    [(k.split("|")[0], int(k.split("|")[1]), v) for k, v in bt_wf.items()],
    columns=["sym", "year", "c"]).pivot(index="sym", columns="year",
                                       values="c")
print(wf_tab.to_string())
print("\nfee / maker sensitivities (net bp/trade):")
sens = bt_cfg[bt_cfg.label.str.contains("taker fee|maker")].copy()
print(sens[["label", "n", "gross_bp", "net_bp"]].round(2)
      .to_string(index=False))
# Adverse selection: maker fills conditioned on price moving against
# the fade destroy the gross edge.
adv = bt_cfg[bt_cfg.label.str.contains("delta>=2.0bp fill, maker0")]
assert len(adv) == 1 and adv.gross_bp.iloc[0] < 1.0
""")

code(r"""
# Equity curves on sampled days only, vol-targeted sizing as in
# scripts/backtest.py: w = clip(0.25%/(sigma*sqrt(H)), 0, 3)/6.
def bt_equity(net_bp):
    w = np.clip(0.0025 / (bt_trades.sig * np.sqrt(bt_trades.horizon)),
                0, 3) / 6
    daily = (w * net_bp / 1e4).groupby(bt_trades.date).sum()
    return pd.to_datetime(daily.index), (1 + daily).cumprod()

hs = (bt_trades.cost_bp - 10) / 2        # half-spread proxy per trade
fig, ax = plt.subplots(figsize=(11, 5.2))
for label, net in [("gross (no costs)", bt_trades.gross_bp),
                   ("taker 2bp/side", bt_trades.gross_bp - 2*(2 + hs)),
                   ("maker 0bp entry, taker exit (optimistic all-fill)",
                    bt_trades.gross_bp - (5 + hs)),
                   ("taker 5bp/side (main)", bt_trades.net_bp)]:
    x, y = bt_equity(net)
    ax.plot(x, y, lw=2, label=label)
ax.axhline(1, color="k", lw=0.8)
ax.set_ylabel("equity (sampled days only)")
ax.set_title("Fading drift bursts causally: gross edge ~4.6bp/trade "
             "vs ~13bp round-trip taker costs")
ax.legend(); ax.grid(alpha=0.3); plt.tight_layout(); plt.show()
""")

code(r"""
by_asset = bt_trades.groupby("sym").agg(
    gross_bp=("gross_bp", "mean"), net_bp=("net_bp", "mean"),
    n=("gross_bp", "size")).reindex(
    ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT"])
print("by asset (main config):")
print(by_asset.round(2).to_string())
assert by_asset.loc["SOLUSDT", "net_bp"] > 0      # only net-positive
assert (by_asset.drop("SOLUSDT").net_bp < 0).all()
by_sign = bt_trades.groupby("sign").gross_bp.agg(["mean", "size"])
print("\nby sign faded (+1 = fade up-burst):")
print(by_sign.round(2).to_string())
print("\nby year, gross bp/trade:")
print(bt_trades.groupby("year").gross_bp.agg(["mean", "size"])
      .round(2).to_string())

fig, axes = plt.subplots(1, 2, figsize=(11, 4.8),
                         gridspec_kw={"width_ratios": [1.3, 1]})
cols = ["#009E73" if v > 13.1 else "#D55E00" for v in by_asset.gross_bp]
axes[0].bar([s.replace("USDT", "") for s in by_asset.index],
            by_asset.gross_bp, color=cols, alpha=0.85)
axes[0].axhline(13.1, color="k", ls="--", lw=1.5,
                label="avg round-trip cost ~13bp")
for i, (s, r) in enumerate(by_asset.iterrows()):
    axes[0].text(i, r.gross_bp + 0.5, f"{r.gross_bp:.1f}bp\nn={int(r.n)}",
                 ha="center", fontsize=11)
axes[0].set_ylabel("gross bp/trade"); axes[0].set_ylim(0, 27)
axes[0].set_title("Gross edge by asset vs costs")
axes[0].legend(); axes[0].grid(alpha=0.3, axis="y")

lat, hor = [0, 5, 30, 60], [5, 15, 60]
M = np.array([[bt_grid[bt_grid.label == f"lat{l}s H{h}m"]
               .gross_bp.iloc[0] for h in hor] for l in lat])
im = axes[1].imshow(M, cmap="RdYlGn", vmin=-2, vmax=6)
axes[1].set_xticks(range(3), [f"H={h}m" for h in hor])
axes[1].set_yticks(range(4), [f"lat {l}s" for l in lat])
for i in range(4):
    for j in range(3):
        axes[1].text(j, i, f"{M[i, j]:.1f}", ha="center", va="center",
                     fontsize=13)
axes[1].set_title("Gross bp/trade by latency x horizon")
fig.colorbar(im, ax=axes[1])
plt.tight_layout(); plt.show()
""")

md(r"""
**Backtest verdict: the phenomenon is real, the taker trade is not.**
Causal gross edge is +4.64bp/trade (day-cluster t = 1.80) against
~13.1bp round-trip taker costs: net −8.43bp/trade (t = −3.28),
−4.8% over 84 sampled days, breakeven taker fee ≈0.8bp/side. It loses
at 2bp/side taker (−2.43bp) and at 0bp maker entry under optimistic
all-fill (−1.89bp); conditioning maker fills on price moving ≥2bp
against the fade collapses gross to +0.33bp — adverse selection: the
fills you get are the bursts that keep going. Latency 0–60s barely
matters; horizon does (gross H5 +0.6bp, H15 +4.6bp, H60 −0.1bp),
because causal entry fades while the burst is still building and
continuation offsets reversal — the §4 cluster-peak slopes overstate
the tradeable edge. SOL is the only net-positive asset (+21.5bp gross,
n = 38 — small and threshold-selected, not a cherry-pick to trade).
The edge belongs to whoever is already quoting (earn the spread, skew
quotes against the burst), not to a taker fading it. Caveats:
15th-of-month sampling, spread is a proxy not measured quotes, 5s
grid entry/exit, one venue's perpetuals, funding ignored (negligible
at 15m).

## 8. Final table vs Jedmo, and verdict
""")



code(r"""
def row(label, days, pct4, pct6, per_day, rpre, post5, post60, s5, s60, ccal):
    return dict(sample=label, days=days, pct_days_gt4=pct4, pct_days_gt6=pct6,
                clusters_per_day_c4=per_day, signed_r_pre=rpre,
                signed_post5=post5, signed_post60=post60,
                slope5=s5, slope60=s60, calibrated_c=ccal)

final = [row("Jedmo equities (TAQ, daily-max events)", 818175, 10.0, 0.33,
             "1 max/day", 0.74, -0.125, -0.155, -0.18, -0.36, "4 (=10% days)")]
for sym in COL:
    f, r = freq.loc[sym], allc4.loc[sym]
    final.append(row(f"{NAME[sym]} perp (aggTrades, cluster peaks)",
                     int(f.days), round(f.pct_days_gt4, 1),
                     round(f.pct_days_gt6, 1),
                     round(r.clusters_per_day, 2), round(r.signed_r_pre, 3),
                     round(r.signed_post5, 3), round(r.signed_post60, 3),
                     round(r.slope5, 3), round(r.slope60, 3),
                     calibration[sym].get("c_1cluster", np.nan)))
final = pd.DataFrame(final)
print(final.to_string(index=False))
assert len(final) == 4
assert (final.iloc[1:].days >= 50).all()
""")

md(r"""
**Verdict: mechanism travels, calibration does not.** Frequency: c=4 bursts on 89–99% of sampled crypto days vs 10% equity stock-days; calibrated cutoffs 8.5/7.0/5.0 (≤1 cluster/day) and 11.7/8.4/6.1 (10% of days). Reversal: 5m slopes −0.165/−0.152/−0.174 match Jedmo −0.18; 60m −0.031/−0.125/−0.186 vs −0.36, with positive-burst continuation in BTC/ETH. Equity minute bars cannot run the test at all (zero bursts, structural bound). Caveats: 15th-of-month sampling (244 asset-days), perpetuals on one venue, trade ticks not midquotes (validated 0.993 same-day), overlapping cluster windows, funding channel not identified at monthly sampling (within-year corr ≈ 0). Tradability: causal fade backtest gross +4.64bp/trade vs ~13bp round-trip taker costs — net −8.43bp/trade, breakeven fee ≈0.8bp/side; the edge belongs to whoever is already quoting, not a taker.
""")

# ------------------------------------------------------------------- main
def main():
    nb = {
        "cells": [
            {"cell_type": kind,
             "metadata": {},
             "source": [line + "\n" for line in src.splitlines()],
             **({"outputs": [], "execution_count": None}
                if kind == "code" else {})}
            for kind, src in CELLS
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3",
                           "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    # Every code cell must at least compile before we ship the skeleton.
    for i, (kind, src) in enumerate(CELLS):
        if kind == "code":
            compile(src, f"<cell {i}>", "exec")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "drift_bursts.ipynb")
    with open(out, "w") as f:
        json.dump(nb, f, indent=1)
    print(f"wrote {out}: {len(CELLS)} cells "
          f"({sum(k == 'code' for k, _ in CELLS)} code), unexecuted")


if __name__ == "__main__":
    main()
