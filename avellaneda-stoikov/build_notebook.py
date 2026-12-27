"""Generate + execute avellaneda_stoikov.ipynb and render HTML.

Custom executor (no Jupyter kernel locally): code cells run sequentially
in one namespace, stdout and matplotlib figures captured as outputs.
Colab Run-all is the reader path; executed outputs are embedded.
"""
import base64
import contextlib
import html
import io
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = []


def md(src):
    CELLS.append(("markdown", src.strip()))


def code(src):
    CELLS.append(("code", src.strip()))


md(r"""
# Optimal Market Making: the Avellaneda–Stoikov Framework

Replication of Avellaneda & Stoikov (2008), *High-frequency trading in a
limit order book*, Quantitative Finance 8(3), 217–224 — the primary source;
all theory below is quoted to its equation numbers. Marc Amargós,
*Optimal Market Making: The Avellaneda–Stoikov Framework* (SSRN 7248442),
is a secondary expository treatment; where our Monte Carlo design follows
Amargós rather than the 2008 original, that is flagged (§5). CodedPapers
paper 12. Data/simulation recipe: [DATA.md](DATA.md)
(§§1–7 simulated from the paper's parameters; §8 calibrates on Binance crypto data;
§9 backtests the calibrated policy on the tape; §10 tries to improve it).

**Question.** A market maker earns the spread, but fills arrive one side at a
time, so inventory random-walks and terminal wealth carries the price risk of
whatever position is left. How should quotes depend on inventory?

**Answer in one line.** Keep the spread *width* set by risk and liquidity,
but shift its *centre* — the reservation price
$r = s - q\gamma\sigma^2(T-t)$ — against your inventory, so fills mean-revert
the position. In the paper's Monte Carlo this cuts terminal-inventory
variance by ~8× and raises the certainty equivalent despite lower mean profit.

**Verdict up front (replicated below, common random numbers, N = 10,000):**

| Strategy | Mean W | Std W | CE | Var(q_T) |
|---|---:|---:|---:|---:|
| AS optimal skew (ours) | 64.13 | 7.31 | 61.46 | 11.46 |
| AS (Amargós Table 2) | 64.141 | 7.300 | 61.476 | 11.29 |
| Symmetric (ours) | 68.21 | 14.97 | 56.99 | 89.36 |
| Symmetric (Amargós) | 68.138 | 15.353 | 56.353 | 90.16 |
| Exact Guéant et al. (extension, §6) | 67.56 | 8.29 | **64.12** | 12.48 |

The asymptotic AS quotes are not the exact optimum at these parameters —
the exact linear-ODE solution (§6, labelled extension) earns a materially
higher CE, mostly by *not* skewing as aggressively as the quadratic
approximation prescribes at moderate inventory.
""")

md(r"""
## 1. The model, with a dummy example

Mid-price: arithmetic Brownian motion, no drift,
$$dS_t = \sigma\,dW_t,\qquad S_0=s.$$
The maker posts bid/ask at distances $\delta^b_t,\delta^a_t\ge 0$ from mid:
$p^b_t=S_t-\delta^b_t$, $p^a_t=S_t+\delta^a_t$. Fills are independent Poisson
processes with intensity decaying in distance,
$$\lambda(\delta)=A e^{-k\delta}.$$
Cash $dX_t=p^a_t dN^a_t-p^b_t dN^b_t$, inventory $q_t=N^b_t-N^a_t$, terminal
wealth $W=X_T+q_TS_T$ (residual inventory marked at mid, no liquidation cost).
Objective: maximise CARA utility $\mathbb{E}[-e^{-\gamma W}]$.

**Dummy example.** Suppose you are long $q=10$ with $\gamma=0.1$, $\sigma=2$,
half the horizon left ($T-t=0.5$). The reservation price (derived in §2) is
$r=s-10\cdot0.1\cdot4\cdot0.5=s-2$: you centre quotes 2 below mid. Your ask
moves 2 closer to mid (easier to sell, shed inventory), your bid 2 farther
(harder to buy more). Nothing about the *width* changes — only placement.
Symmetric quoting, by contrast, offers the next fill exactly 50/50 to add to
or reduce the long, so $q_t$ is a driftless Skellam random walk with
$\mathrm{Var}(q_t)=2Ae^{-k\bar\delta}t$ growing without bound.

Assumptions to keep in view (2008 §2; Amargós §2.6 ledger): no drift, arithmetic (not geometric)
Brownian motion, symmetric exponential intensities, unit order size, no fees,
**no adverse selection** (fills uninformative — the biggest omission for a
real desk, §7), no running inventory penalty or position limit.
""")

code(r"""
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({"figure.figsize": (10, 5.2), "font.size": 13,
                     "axes.grid": True, "grid.alpha": 0.3})

# 2008 §3.3 / Amargós parameters (dt, N differ: see §5)
s0, sigma, gamma, k, A, T, dt, N = 100.0, 2.0, 0.1, 1.5, 140.0, 1.0, 0.0005, 10000
edge = np.log1p(gamma / k) / gamma          # per-side edge half-spread
print(f"edge term per side (1/gamma)ln(1+gamma/k) = {edge:.4f}")
print(f"risk-neutral total spread limit 2/k       = {2/k:.4f}")
print(f"lambda at delta=0.746: {A*np.exp(-k*0.746):.1f} fills/unit time/side")
# dummy example from the text
q_dummy, tau_dummy = 10, 0.5
print(f"dummy: q=10, tau=0.5 -> reservation shift {-q_dummy*gamma*sigma**2*tau_dummy:+.2f}")
""")

md(r"""
## 2. Derivation: HJB → CARA ansatz → reservation price and spread

Value function $v(s,x,q,t)=\sup \mathbb{E}_t[-e^{-\gamma(X_T+q_TS_T)}]$,
terminal condition $v(s,x,q,T)=-e^{-\gamma(x+qs)}$. Dynamic programming over
$[t,t+dt]$ — diffusion term by Itô, each fill a Poisson jump with probability
$\lambda(\delta)dt$ — gives the HJB equation (2008 §3.1, eq. 3.3 after ansatz 3.2):

$$v_t+\tfrac12\sigma^2 v_{ss}
+\sup_{\delta^b\ge0}\lambda(\delta^b)\big[v(s,x-(s-\delta^b),q+1,t)-v\big]
+\sup_{\delta^a\ge0}\lambda(\delta^a)\big[v(s,x+(s+\delta^a),q-1,t)-v\big]=0.$$

The two suprema separate: bid distance does not enter the ask term.

**Step 1 — cash factors out.** CARA utility is exponential and cash enters
terminal wealth additively, so posit
$$v(s,x,q,t)=-e^{-\gamma x}e^{-\gamma\theta(s,q,t)}.$$
Every term of the HJB then carries the common factor $e^{-\gamma x}$; dividing
it out, optimal quotes cannot depend on wealth level. (This is *the* CARA
property: absolute risk aversion is wealth-independent.)

**Step 2 — mid-price factors out.** Posit $\theta(s,q,t)=qs+g(q,t)$, matching
$\theta(s,q,T)=qs$. In the bid jump bracket the two copies of $\gamma s$
cancel exactly, leaving $1-e^{-\gamma(\delta^b+\Delta^b g)}$ with
$\Delta^b g=g(q+1,t)-g(q,t)$ (ask side symmetric,
$1-e^{-\gamma(\delta^a-\Delta^a g)}$, $\Delta^a g=g(q,t)-g(q-1,t)$).
The PDE collapses to ODEs in $(q,t)$ only.

**Step 3 — reservation prices.** The reservation bid $r^b$ is the price that
leaves value unchanged, $v(s,x-r^b,q+1,t)=v(s,x,q,t)$, giving
$r^b=s+\Delta^b g$, $r^a=s+\Delta^a g$. With the leading-order (quadratic,
small-inventory) solution
$$g(q,t)=-\tfrac12 q^2\gamma\sigma^2(T-t)\qquad\text{(2008 eq. 3.16: }\theta_2=\tfrac12\gamma\sigma^2(T-t)\text{)}$$
— read it as: holding $q$ for the remaining horizon costs, in certainty-
equivalent terms, half of $\gamma\times$ variance $q^2\sigma^2(T-t)$ — the
midpoint reservation price is
$$\boxed{\,r(s,q,t)=s-q\gamma\sigma^2(T-t)\,}$$

**Step 4 — first-order conditions.** Each side maximises
$Ae^{-k\delta}\big[1-e^{-\gamma(\delta+c)}\big]$. Note $A$ is a pure scale
factor: it sets fill *frequency*, not optimal distance. FOC:
$e^{-\gamma(\delta+c)}=k/(k+\gamma)$, hence
$$\delta^{b*}=\tfrac1\gamma\ln\!\big(1+\tfrac\gamma k\big)-\Delta^b g,\qquad
\delta^{a*}=\tfrac1\gamma\ln\!\big(1+\tfrac\gamma k\big)+\Delta^a g,$$
and summing, with the discrete second difference of the quadratic $g$,
$$\boxed{\;\delta^{a*}+\delta^{b*}
=\underbrace{\gamma\sigma^2(T-t)}_{\text{inventory-risk premium}}
+\underbrace{\tfrac2\gamma\ln\!\big(1+\tfrac\gamma k\big)}_{\text{market-making edge}}\;}$$
Quotes are a symmetric band of this width around $r$, not around $s$:
$p^{b*}=r-\tfrac12(\delta^{a*}+\delta^{b*})$,
$p^{a*}=r+\tfrac12(\delta^{a*}+\delta^{b*})$.

**Approximation status (2008 §3.2) — important.** The quadratic term is a
small-inventory expansion of an exact linear ODE system (power transform
$w_q=e^{kg(q,t)}$, equivalently $v=-e^{-\gamma(x+qs)}w_q^{-\gamma/k}$;
Guéant–Lehalle–Fernandez-Tapia 2013). Everything in §§3–5 inherits the
approximation; §6 below solves the exact system and prices the difference.
""")

code(r"""
# Paper Figure 1: reservation price vs inventory
qs = np.arange(-10, 11)
fig, ax = plt.subplots()
for tau in [1.0, 0.5, 0.25, 0.0]:
    ax.plot(qs, s0 - qs * gamma * sigma**2 * tau, marker="o", ms=4,
            label=f"T-t = {tau:g}")
ax.axhline(s0, color="k", lw=1)
ax.set_xlabel("inventory q"); ax.set_ylabel("reservation price r")
ax.set_title("Reservation price pivots through mid, steepens with horizon left")
ax.legend()
plt.tight_layout(); plt.show()
""")

md(r"""
## 3. Spread decomposition and comparative statics

Width is set by $(\gamma,\sigma,k,T-t)$; centre is set by $q$ — the cleanest
structural implication of the asymptotic solution.

- Inventory-risk term $\gamma\sigma^2(T-t)$: linear in each argument, →0 as
  $t\to T$ (no time left, no price risk to charge for; also skew →0, a
  consequence of frictionless terminal marking, not of the approximation).
- Edge term $\frac2\gamma\ln(1+\gamma/k)$: decreasing in $k$ (thinner book,
  quote tighter) and decreasing in $\gamma$, from $2/k$ at $\gamma\to0$
  (risk-neutral symmetric quoting, no skew — the benchmark as a limit) to 0
  as $\gamma\to\infty$. The two terms move *opposite* in $\gamma$: a more
  risk-averse maker widens for inventory risk but tightens the edge,
  trading patience for fill probability.
- Boundary: interior FOCs can prescribe $\delta<0$ at large $|q|$ (ask
  through mid when very long). With the $\delta\ge0$ restriction the optimum
  sits at $\delta=0$; the simulation clips there (Amargós §4.4).
""")

code(r"""
# Spread decomposition figures: spread decomposition in gamma; half-spreads over time (q=1)
gam = np.linspace(0.005, 1.0, 200)
risk = gam * sigma**2 * 0.5
edge_tot = 2 / gam * np.log1p(gam / k)
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
axes[0].plot(gam, risk, label=r"inventory risk $\gamma\sigma^2(T-t)$, $T-t=0.5$")
axes[0].plot(gam, edge_tot, label=r"edge $(2/\gamma)\ln(1+\gamma/k)$")
axes[0].plot(gam, risk + edge_tot, "k--", label="total spread")
axes[0].axhline(2 / k, color="grey", ls=":", label="2/k (risk-neutral)")
axes[0].set_xlabel(r"risk aversion $\gamma$"); axes[0].set_ylabel("spread")
axes[0].set_title("Two spread components move opposite in gamma")
axes[0].legend(fontsize=10)

t = np.linspace(0, 1, 200); tau = 1 - t; q_fix = 1
half = 0.5 * (gamma * sigma**2 * tau + 2 * edge)
skew = q_fix * gamma * sigma**2 * tau
axes[1].plot(t, half + skew, label=r"$\delta^{b*}$ (bid distance, q=1 long)")
axes[1].plot(t, half - skew, label=r"$\delta^{a*}$ (ask distance)")
axes[1].fill_between(t, half - skew, half + skew, alpha=0.25,
                     label="skew gap $2q\\gamma\\sigma^2(T-t)$")
axes[1].set_xlabel("time t"); axes[1].set_ylabel("half-spread")
axes[1].set_title("Long inventory: bid widens, ask tightens, both decay to edge")
axes[1].legend(fontsize=10)
plt.tight_layout(); plt.show()
""")

md(r"""
## 4. Why skew controls inventory: mean-reverting drift

Write $\delta^{b*}=\bar\delta+\varepsilon$, $\delta^{a*}=\bar\delta-\varepsilon$
with skew $\varepsilon=q\gamma\sigma^2(T-t)$. Intensities
$\lambda^b=Ae^{-k\bar\delta}e^{-k\varepsilon}$,
$\lambda^a=Ae^{-k\bar\delta}e^{+k\varepsilon}$, so to first order
$$\mathbb{E}[dq]=(\lambda^b-\lambda^a)dt
\approx -2Ak e^{-k\bar\delta}\gamma\sigma^2(T-t)\,q\,dt \equiv -\kappa(t)q\,dt.$$
A linear restoring force — a jump-process analogue of Ornstein–Uhlenbeck
drift (not an OU process: $q$ is integer-valued and jump-driven). Reversion
rate $\kappa(t)\propto(T-t)$: control is front-loaded, switched off at the
close. Larger $k$ corrects faster for the same skew (intensity more
distance-sensitive in a thin book). Symmetric quoting has $\kappa=0$:
$\mathrm{Var}(q_T)=2Ae^{-k\bar\delta}T$.

Utility reconciliation: symmetric quoting can earn higher *mean* wealth
(it never sacrifices spread capture to shed inventory) while AS wins on
certainty equivalent $\mathrm{CE}=\mathbb{E}[W]-\frac\gamma2\mathrm{Var}[W]$
(mean-variance approximation to exact CARA CE; $W$ is not Gaussian).
""")

md(r"""
## 5. Monte Carlo replication (2008 §3.3; design follows Amargós §6)

**Source check.** Formulas verified against the 2008 original:
mid-price eq. (2.1), intensity $\lambda(\delta)=Ae^{-k\delta}$ eq. (2.11),
objective eq. (3.1), reservation price $r=s-q\gamma\sigma^2(T-t)$
eq. (3.17), spread $\delta^a+\delta^b=\gamma\sigma^2(T-t)+
(2/\gamma)\ln(1+\gamma/k)$ eq. (3.18). Identical in Amargós.
**Simulation design differs:** 2008 §3.3 uses $\Delta t=0.005$, 1,000
paths, $\gamma\in\{0.01,0.1,0.5\}$ (Tables 1–3; at $\gamma=0.1$:
inventory profit 62.94, std 5.89, std($q_T$) 2.80; symmetric 67.21,
13.43, 8.66; quoted spread 1.29), no certainty equivalents. Amargós
uses $\Delta t=0.0005$, 10,000 paths, common random numbers, CE
reporting and a symmetric benchmark at the AS realised average
half-spread — that is the design replicated here, so our numbers match
Amargós Table 2, not 2008 Table 1; the qualitative claim (lower mean,
much lower variance) is the same in both.

Design (Amargós): $\Delta t=0.0005$ (2,000 steps; Bernoulli fill
probabilities $\lambda\Delta t\approx0.023$ at the benchmark — the paper
shows $\Delta t=0.005$ understates $\mathrm{Var}(q_T)$ by ~23%),
$N=10{,}000$ paths, **common random numbers** (same seed, same per-step draw
order — normal, $u_b$, $u_a$ — reused across strategies, shared mid path),
symmetric benchmark quoted at the AS strategy's realised average half-spread
so only skew, not average width, differs. AS distances clipped at 0.
""")

code(r"""
# --- simulation (self-contained; same code as avellaneda_stoikov.py) ---
def run(strategy, gamma=gamma, N=N, seed=42, half_sym=None, store_paths=0):
    rng = np.random.default_rng(seed)
    steps = int(round(T / dt))
    s = np.full(N, s0); x = np.zeros(N); q = np.zeros(N, dtype=int)
    half_sum = 0.0
    q_paths = np.zeros((steps + 1, store_paths), dtype=int) if store_paths else None
    e = np.log1p(gamma / k) / gamma
    for i in range(steps):
        tau = T - i * dt
        z = rng.standard_normal(N); ub = rng.random(N); ua = rng.random(N)
        if strategy == "as":
            half = 0.5 * (gamma * sigma**2 * tau + 2 * e); half_sum += half
            skew = q * gamma * sigma**2 * tau
            db = np.maximum(half + skew, 0.0); da = np.maximum(half - skew, 0.0)
        else:
            db = da = np.full(N, half_sym)
        fb = ub < A * np.exp(-k * db) * dt
        fa = ua < A * np.exp(-k * da) * dt
        x = x - (s - db) * fb + (s + da) * fa
        q = q + fb - fa
        s = s + sigma * np.sqrt(dt) * z
        if store_paths: q_paths[i + 1] = q[:store_paths]
    return {"W": x + q * s, "q": q, "avg_half": half_sum / steps if strategy == "as" else half_sym,
            "q_paths": q_paths}

def simulate_pair(gamma=gamma, N=N, seed=42, store_paths=0):
    a = run("as", gamma, N, seed, store_paths=store_paths)
    b = run("sym", gamma, N, seed, half_sym=a["avg_half"], store_paths=store_paths)
    return a, b

def stats(W, q, gamma=gamma):
    return (W.mean(), W.std(ddof=1), W.mean() - 0.5 * gamma * W.var(ddof=1), q.var(ddof=1))

as_res, sym_res = simulate_pair(store_paths=6)
print(f"realised average AS half-spread {as_res['avg_half']:.4f}  (Amargos 0.7458)")
print(f"{'strategy':<12}{'mean W':>9}{'std W':>9}{'CE':>9}{'Var(qT)':>10}")
for name, res in [("AS ours", as_res), ("AS Amargos", None), ("sym ours", sym_res), ("sym Amargos", None)]:
    if res is not None:
        m, sd, ce, vq = stats(res["W"], res["q"])
    elif name == "AS Amargos":
        m, sd, ce, vq = 64.141, 7.300, 61.476, 11.29
    else:
        m, sd, ce, vq = 68.138, 15.353, 56.353, 90.16
    print(f"{name:<12}{m:>9.3f}{sd:>9.3f}{ce:>9.3f}{vq:>10.2f}")
theory_varq = 2 * A * np.exp(-k * as_res["avg_half"]) * T
print(f"sym Var(qT) Skellam theory {theory_varq:.2f} (Amargos 91.48), "
      f"sim/theory {sym_res['q'].var(ddof=1)/theory_varq:.3f} (Amargos 0.986)")

# paired bootstrap CI for CE difference (Amargos: [4.56, 5.70], 5,000 resamples)
rng = np.random.default_rng(0)
Wa, Ws = as_res["W"], sym_res["W"]
diffs = []
for _ in range(2000):
    idx = rng.integers(0, N, N)
    diffs.append((Wa[idx].mean() - 0.5*gamma*Wa[idx].var(ddof=1))
                 - (Ws[idx].mean() - 0.5*gamma*Ws[idx].var(ddof=1)))
lo, hi = np.percentile(diffs, [2.5, 97.5])
print(f"CE(AS)-CE(sym) bootstrap 95% CI [{lo:.2f}, {hi:.2f}]  (Amargos [4.56, 5.70])")
""")

code(r"""
# Paper Figures 4-6: sample inventory paths, qT and W distributions
fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
tt = np.linspace(0, T, as_res["q_paths"].shape[0])
for j in range(3):
    axes[0].plot(tt, as_res["q_paths"][:, j], label=f"AS path {j+1}")
    axes[0].plot(tt, sym_res["q_paths"][:, j], "--", label=f"sym path {j+1}")
axes[0].axhline(0, color="k", lw=1)
axes[0].set_xlabel("time"); axes[0].set_ylabel("inventory q")
axes[0].set_title("Same randomness: AS pulled to zero, sym wanders")
axes[0].legend(fontsize=9, ncol=2)

bins = np.arange(-32, 33, 2)
axes[1].hist(as_res["q"], bins=bins, alpha=0.65, label="AS")
axes[1].hist(sym_res["q"], bins=bins, alpha=0.65, label="symmetric")
axes[1].set_xlabel("terminal inventory qT"); axes[1].set_ylabel("paths")
axes[1].set_title(f"Var(qT): AS {as_res['q'].var(ddof=1):.1f} vs sym {sym_res['q'].var(ddof=1):.1f}")
axes[1].legend()

axes[2].hist(as_res["W"], bins=60, alpha=0.65, label="AS")
axes[2].hist(sym_res["W"], bins=60, alpha=0.65, label="symmetric")
axes[2].set_xlabel("terminal wealth W"); axes[2].set_ylabel("paths")
axes[2].set_title("Sym: higher mean, far wider; AS wins CE")
axes[2].legend()
plt.tight_layout(); plt.show()
""")

code(r"""
# Paper Table 3 / Figure 7: gamma sensitivity, N=2,000, benchmark recalibrated per gamma
paper_g = {0.01: (67.86, 67.47, 10.27, 15.08), 0.05: (64.83, 62.97, 7.71, 14.89),
           0.10: (61.60, 57.63, 7.08, 14.50), 0.50: (39.37, 18.61, 6.42, 12.79),
           1.00: (18.25, -17.62, 6.23, 10.98)}
print(f"{'gamma':>6}{'CE AS':>9}{'Amargos':>9}{'CE sym':>9}{'Amargos':>9}{'std AS':>9}{'std sym':>9}")
rows = []
for g in [0.01, 0.05, 0.1, 0.5, 1.0]:
    a, b = simulate_pair(gamma=g, N=2000)
    _, sd_a, ce_a, _ = stats(a["W"], a["q"], g)
    _, sd_b, ce_b, _ = stats(b["W"], b["q"], g)
    rows.append((g, ce_a, ce_b))
    print(f"{g:>6.2f}{ce_a:>9.2f}{paper_g[g][0]:>9.2f}{ce_b:>9.2f}{paper_g[g][1]:>9.2f}"
          f"{sd_a:>9.2f}{sd_b:>9.2f}")
rows = np.array(rows)
fig, ax = plt.subplots()
ax.plot(rows[:, 0], rows[:, 1], "o-", label="CE AS (ours)")
ax.plot(rows[:, 0], rows[:, 2], "o-", label="CE symmetric (ours)")
ax.plot(list(paper_g), [v[0] for v in paper_g.values()], "x--", label="CE AS (paper)")
ax.plot(list(paper_g), [v[1] for v in paper_g.values()], "x--", label="CE sym (paper)")
ax.set_xscale("log"); ax.set_xlabel(r"$\gamma$ (log scale)"); ax.set_ylabel("certainty equivalent")
ax.set_title("CE gap widens sharply with risk aversion")
ax.legend()
plt.tight_layout(); plt.show()
""")

md(r"""
## 6. Extension (labelled): exact Guéant–Lehalle–Fernandez-Tapia solution

The 2008 paper stops at the quadratic approximation (eqs. 3.17–3.18) and discusses the exact
treatment in prose (§§3.6, 7.1). Here we solve it. With
$v=-e^{-\gamma(x+qs)}w_q(t)^{-\gamma/k}$ the HJB suprema evaluate in closed
form (the exponent $-\gamma/k$ is exactly what cancels the exponential
intensity's nonlinearity), giving optimal distances
$$\delta^{b*}=\tfrac1\gamma\ln\!\big(1+\tfrac\gamma k\big)-\tfrac1k\ln\frac{w_{q+1}}{w_q},
\qquad
\delta^{a*}=\tfrac1\gamma\ln\!\big(1+\tfrac\gamma k\big)-\tfrac1k\ln\frac{w_{q-1}}{w_q},$$
and, in time-to-maturity $\tau=T-t$, the *linear* system
$$\frac{dw_q}{d\tau}=-\tfrac12 k\gamma\sigma^2q^2 w_q
+\tilde A\,(w_{q+1}+w_{q-1}),\qquad
\tilde A=A\Big(\frac{k}{k+\gamma}\Big)^{1+k/\gamma},\qquad w_q(0)=1,$$
on a bounded grid $q\in\{-Q,\dots,Q\}$ with the inventory-increasing side
switched off at $q=\pm Q$ (hard limit, no ad-hoc clipping). Solved by matrix
exponential. Sanity: as $\tau\to0$ the exact distances reduce to the AS
formulas (expand $\ln(w_{q\pm1}/w_q)$), which the code asserts.

What changes at the paper's parameters: exact total spread *saturates*
(~1.34 at $\tau=1$, $q=0$) instead of growing linearly to 1.69, and exact
skew saturates in $q$ instead of growing linearly — the approximation
over-skews badly at moderate $|q|$ (at $q=5$, $\tau=1$: AS ask distance
$-1.15$, i.e. clipped to 0, vs exact $+0.41$). Simulating the exact policy on
the same common random numbers prices this: CE 64.12 vs AS-approx 61.46.
The paper's qualitative claim survives; its numbers are conservative.
""")

code(r"""
from scipy.linalg import expm

def gueant_w(gamma=gamma, Q=20, n_tau=201):
    qs_ = np.arange(-Q, Q + 1); n = len(qs_)
    a_tilde = A * (k / (k + gamma)) ** (1 + k / gamma)
    M = np.zeros((n, n))
    for i, q in enumerate(qs_):
        M[i, i] = -0.5 * k * gamma * sigma**2 * q * q
        if q < Q: M[i, i + 1] += a_tilde
        if q > -Q: M[i, i - 1] += a_tilde
    taus = np.linspace(0, T, n_tau)
    ws = np.array([expm(M * tau) @ np.ones(n) for tau in taus])
    return taus, ws, Q, a_tilde

taus, ws, Q, a_tilde = gueant_w()
print(f"A_tilde = {a_tilde:.2f} (vs A = {A:g})")

def exact_deltas(q, tau):
    j = min(np.searchsorted(taus, tau), len(taus) - 1); w = ws[j]
    idx = int(np.clip(q, -Q + 1, Q - 1)) + Q
    return (edge - np.log(w[idx + 1] / w[idx]) / k,
            edge - np.log(w[idx - 1] / w[idx]) / k)

# tau -> 0 limit must match AS formulas
db_e, da_e = exact_deltas(3, 0.005)
half = 0.5 * (gamma * sigma**2 * 0.005 + 2 * edge); skew = 3 * gamma * sigma**2 * 0.005
assert abs(db_e - (half + skew)) < 0.01 and abs(da_e - (half - skew)) < 0.01
print(f"small-tau check q=3: exact ({db_e:.4f},{da_e:.4f}) vs AS ({half+skew:.4f},{half-skew:.4f})")

print(f"{'tau':>5}{'q':>4}{'exact db':>10}{'exact da':>10}{'exact tot':>11}{'AS db':>9}{'AS da':>9}{'AS tot':>9}")
for tau in [0.1, 0.5, 1.0]:
    for q in [0, 5, 10]:
        db_e, da_e = exact_deltas(q, tau)
        half = 0.5 * (gamma * sigma**2 * tau + 2 * edge); skew = q * gamma * sigma**2 * tau
        print(f"{tau:>5.1f}{q:>4}{db_e:>10.4f}{da_e:>10.4f}{db_e+da_e:>11.4f}"
              f"{half+skew:>9.4f}{half-skew:>9.4f}{2*half:>9.4f}")
""")

code(r"""
# Exact quotes vs AS approximation across inventory, and exact-policy simulation
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
qq = np.arange(-15, 16)
for tau in [0.25, 1.0]:
    db_e = [exact_deltas(q, tau)[0] for q in qq]
    da_e = [exact_deltas(q, tau)[1] for q in qq]
    half = 0.5 * (gamma * sigma**2 * tau + 2 * edge)
    axes[0].plot(qq, db_e, label=f"exact bid, tau={tau}")
    axes[0].plot(qq, da_e, label=f"exact ask, tau={tau}")
    axes[0].plot(qq, half + qq * gamma * sigma**2 * tau, "--", alpha=0.6)
    axes[0].plot(qq, half - qq * gamma * sigma**2 * tau, "--", alpha=0.6)
axes[0].axhline(0, color="k", lw=1)
axes[0].set_xlabel("inventory q"); axes[0].set_ylabel("quote distance delta")
axes[0].set_title("Exact skew saturates; AS approx (dashed) is linear in q")
axes[0].legend(fontsize=10); axes[0].set_ylim(-1.5, 4)

def run_exact(N=N, seed=42):
    rng = np.random.default_rng(seed); steps = int(round(T / dt))
    s = np.full(N, s0); x = np.zeros(N); q = np.zeros(N, dtype=int)
    for i in range(steps):
        tau = T - i * dt
        z = rng.standard_normal(N); ub = rng.random(N); ua = rng.random(N)
        j = min(np.searchsorted(taus, tau), len(taus) - 1); w = ws[j]
        idx = np.clip(q, -Q + 1, Q - 1) + Q
        db = edge - np.log(w[idx + 1] / w[idx]) / k
        da = edge - np.log(w[idx - 1] / w[idx]) / k
        fb = (ub < A * np.exp(-k * db) * dt) & (q < Q)
        fa = (ua < A * np.exp(-k * da) * dt) & (q > -Q)
        x = x - (s - db) * fb + (s + da) * fa
        q = q + fb - fa
        s = s + sigma * np.sqrt(dt) * z
    return x + q * s, q

W_ex, q_ex = run_exact()
for name, W_, q_ in [("AS approx", as_res["W"], as_res["q"]),
                     ("exact GLFT", W_ex, q_ex),
                     ("symmetric", sym_res["W"], sym_res["q"])]:
    m, sd, ce, vq = stats(W_, q_)
    print(f"{name:<12} mean {m:7.3f}  std {sd:6.3f}  CE {ce:7.3f}  Var(qT) {vq:7.2f}")
axes[1].hist(W_ex, bins=60, alpha=0.6, label="exact GLFT")
axes[1].hist(as_res["W"], bins=60, alpha=0.6, label="AS approx")
axes[1].hist(sym_res["W"], bins=60, alpha=0.5, label="symmetric")
axes[1].set_xlabel("terminal wealth W"); axes[1].set_ylabel("paths")
axes[1].set_title("Exact policy: AS-like variance, higher mean")
axes[1].legend()
plt.tight_layout(); plt.show()
""")

md(r"""
## 7. Calibration of $A$ and $k$ (synthetic demo)

Paper §6.3: $A,k$ are not separately identifiable from one book snapshot;
estimate them from fill counts across quoted distances. Synthetic recovery:
bucket distances $\delta\in[0.1,2.0]$, exposure 2 time-units per bucket,
counts $\sim\mathrm{Poisson}(Ae^{-k\delta}\times\text{exposure})$ at the
true $(A,k)=(140,1.5)$, Poisson MLE for $(\log A,\log k)$. The likelihood
ridge (correlation of estimates) is the identifiability warning made
quantitative: a single distance pins only $Ae^{-k\delta}$.
$\gamma$ is not estimated from fills at all — it is the desk's risk
preference / inventory-limit dial (Table 3 shows how much rides on it).
""")

code(r"""
from scipy.optimize import minimize
rng = np.random.default_rng(7)
deltas = np.linspace(0.1, 2.0, 20); exposure = np.full(20, 2.0)
counts = rng.poisson(A * np.exp(-k * deltas) * exposure)

def nll(p):
    lam = np.exp(p[0] - np.exp(p[1]) * deltas) * exposure
    return -np.sum(counts * np.log(lam) - lam)

r = minimize(nll, [np.log(100.0), np.log(1.0)], method="Nelder-Mead")
A_hat, k_hat = np.exp(r.x[0]), np.exp(r.x[1])
eps = 1e-5; H = np.zeros((2, 2))
for i in range(2):
    for j in range(2):
        def at(di, dj):
            p = r.x.copy(); p[i] += di; p[j] += dj; return nll(p)
        H[i, j] = (at(eps, eps) - at(eps, -eps) - at(-eps, eps) + at(-eps, -eps)) / (4 * eps**2)
cov = np.linalg.inv(H)
print(f"true  A={A:g}, k={k:g}")
print(f"MLE   A={A_hat:.1f} (se {A_hat*np.sqrt(cov[0,0]):.1f}), "
      f"k={k_hat:.3f} (se {k_hat*np.sqrt(cov[1,1]):.3f}), "
      f"corr(log A, log k)={cov[0,1]/np.sqrt(cov[0,0]*cov[1,1]):.3f}")

fig, ax = plt.subplots()
ax.plot(deltas, counts / exposure, "o", label="observed fill rate")
dd = np.linspace(0, 2.1, 100)
ax.plot(dd, A * np.exp(-k * dd), label="true $Ae^{-k\\delta}$")
ax.plot(dd, A_hat * np.exp(-k_hat * dd), "--", label="MLE fit")
ax.set_yscale("log"); ax.set_xlabel("quote distance delta"); ax.set_ylabel("fills per unit time")
ax.set_title("Calibration recovery: log-linear intensity in distance")
ax.legend()
plt.tight_layout(); plt.show()
""")

md(r"""
## 8. Calibration on real crypto (labelled extension)

Paper §6.3 treats calibration in principle; §7 above did it synthetically.
Here we estimate $(A,k,\sigma)$ on Binance USD-M perpetuals — BTC, ETH, XRP,
SOL, BNB, DOGE — from `bookTicker` (best bid/ask, ms timestamps) and
`aggTrades` on 2023-06-15, 2023-11-15 and 2024-03-14 (the free archive
window; recipe and licence in [DATA.md](DATA.md), code in
`calibrate_crypto.py`, derived tables in `results/crypto_*.csv` — this
section loads those tables, it does not re-download ~2.6 GB in Colab).

**Method.** Each trade is merged to the prevailing pre-trade mid. Its
*distance* is $\delta=|\text{trade price}-\text{mid}|/\text{mid}$ in bps,
signed by aggressor side (sell aggressor = maker bid fill, buy aggressor =
maker ask fill). A passive quote maintained at distance $\delta$ is filled
when flow trades through to that depth, so the empirical fill intensity is
the trade-through rate $\hat\Lambda(\delta)=$ trades/day/side with distance
$\ge\delta$. We fit $\Lambda(\delta)=A e^{-k(\delta-\delta_0)}$,
$\delta_0=$ observed half-spread, by binned Poisson MLE (0.05 bp bins).
$\sigma$ is 1-minute-mid realised volatility. Units throughout: bps, hours,
unit inventory = one average-sized trade. $\gamma$ is **not** identified
from fills (it is a preference), so we use a grid
$\gamma=m\cdot\text{spread}_{obs}/\sigma_h^2$, $m\in\{0.25,1,4\}$ — i.e.
skew per unit inventory at $\tau=1$h equals $m\times$ the observed spread.

**Caveats that matter.** (i) Trade-through intensity conflates sweeps and
mid-price movement toward a stale quote with the model's exogenous flow at
a maintained distance — deep fills in the data are largely *adverse*
(price has moved), which AS assumes away. (ii) No queue priority: the
empirical rate is flow reaching a price, not fills for one order behind
touch depth ($7k–$248k across these assets vs $2k–$11k average trade).
(iii) Exponential $\lambda$ is misspecified: the distance distribution is
heavy-tailed, so $\hat k$ is fit-range sensitive (reported below) even
though its sampling error is tiny. Read $A,k$ as a descriptive intensity
curve, and the simulation as model-internal — magnitudes are not P&L.
""")

code(r"""
import pandas as pd
def load_csv(name):
    for base in ["results/", "https://raw.githubusercontent.com/sahil231090/"
                 "CodedPapers/main/avellaneda-stoikov/results/"]:
        try: return pd.read_csv(base + name)
        except Exception: pass
    raise FileNotFoundError(name)
cal = load_csv("crypto_calibration.csv")
sim = load_csv("crypto_simulation.csv")
curve = load_csv("crypto_lambda_curve.csv")
show = cal.assign(asset=cal.symbol.str.replace("USDT", ""))[
    ["asset", "spread_bps_median", "spread_ticks", "sigma_day_bps",
     "sigma_hour_bps", "trades_per_day", "A_per_side_hour", "k_per_bp",
     "k_narrow", "k_wide", "k_tail", "spread_floor_bps"]]
print(show.round(3).to_string(index=False))
print("\nspread_floor = 2/k = AS total spread as gamma->0 (liquidity term only)")
print("observed median spread vs floor:",
      {r.symbol[:-4]: f"{r.spread_bps_median:.2f} vs {r.spread_floor_bps:.2f} bp"
       for r in cal.itertuples()})
""")

code(r"""
# Empirical trade-through intensity vs exponential fit (per side, per day)
fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
for ax, (sym, g) in zip(axes.ravel(), curve.groupby("symbol", sort=False)):
    row = cal[cal.symbol == sym].iloc[0]
    ax.plot(g.delta_bps, g.lambda_emp_per_side_day, label="empirical")
    ax.plot(g.delta_bps, g.lambda_fit_per_side_day, "--", label="exp fit")
    ax.axvline(row.half_spread_bps, color="grey", lw=1)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.01, 20); ax.set_ylim(0.1, 3e6)
    ax.set_title(f"{sym[:-4]}  k={row.k_per_bp:.2f}/bp")
    ax.set_xlabel("distance delta (bp)"); ax.set_ylabel("fills/day/side")
axes[0, 0].legend()
fig.suptitle("Trade-through intensity Lambda(delta): heavy tail, exponential is local")
plt.tight_layout(); plt.show()
""")

code(r"""
# AS-implied total spread (tau=1h) vs gamma, against observed spread
fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
gam = np.geomspace(1e-7, 3e-3, 200)
for ax, row in zip(axes.ravel(), cal.itertuples()):
    tot = gam * row.sigma_hour_bps**2 + (2 / gam) * np.log(1 + gam / row.k_per_bp)
    ax.plot(gam, tot, label="AS spread (1h)")
    ax.axhline(row.spread_bps_median, color="r", ls="--", label="observed")
    ax.axhline(2 / row.k_per_bp, color="grey", lw=1, label="floor 2/k")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.01, 30)
    ax.set_title(row.symbol[:-4]); ax.set_xlabel("gamma (per bp)")
    ax.set_ylabel("total spread (bp)")
axes[0, 0].legend(fontsize=10)
fig.suptitle("No gamma reconciles AS spread with observed, except XRP")
plt.tight_layout(); plt.show()
""")

code(r"""
# Simulation at calibrated params: 1h, dt=1s, Poisson fills, N=4,000.
# AS vs symmetric at AS realised half-spread (paper-style benchmark).
piv = sim.pivot_table(index=["symbol", "m"], columns="strategy",
                      values=["CE", "var_qT", "avg_half", "std_W"])
for (sym, m), r in piv.iterrows():
    print(f"{sym[:-4]:5s} m={m:<4} AS half {r[('avg_half','AS')]:.3f}bp  "
          f"CE AS {r[('CE','AS')]:9.0f} vs sym {r[('CE','SYM_ASspread')]:9.0f}  "
          f"Var(qT) AS {r[('var_qT','AS')]:7.0f} vs sym {r[('var_qT','SYM_ASspread')]:7.0f} "
          f"({r[('var_qT','SYM_ASspread')]/r[('var_qT','AS')]:.0f}x)")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for sym, g in sim[sim.strategy == "AS"].groupby("symbol", sort=False):
    s = sim[(sim.symbol == sym) & (sim.strategy == "SYM_ASspread")]
    axes[0].plot(g.m, g.CE.values - s.CE.values, "o-", label=sym[:-4])
    axes[1].plot(g.m, s.var_qT.values / g.var_qT.values, "o-", label=sym[:-4])
axes[0].axhline(0, color="grey", lw=1); axes[0].set_xscale("log")
axes[0].set_xlabel("m (skew = m x observed spread)"); axes[0].set_ylabel("CE(AS)-CE(sym), bp-units")
axes[0].set_title("CE advantage is gamma-dependent, not automatic")
axes[1].set_xscale("log"); axes[1].set_yscale("log")
axes[1].set_xlabel("m"); axes[1].set_ylabel("Var(qT) sym / AS")
axes[1].set_title("Inventory variance reduction is robust")
axes[1].legend(ncol=3, fontsize=10)
plt.tight_layout(); plt.show()
""")

md(r"""
**Crypto calibration verdict.** Three findings. (1) **Spread mismatch:**
the AS liquidity term alone floors the total spread at $2/k$ — 0.64 bp for
BTC vs 0.02 bp observed (32×), ETH 0.63 vs 0.04, SOL 1.58 vs 0.17, BNB
1.30 vs 0.40, DOGE 2.49 vs 1.35; only XRP (0.73 floor vs 1.57 observed,
tick-constrained at ~1 tick) admits a $\gamma$ matching the observed
spread. Competitive crypto spreads are far tighter than inventory-risk
pricing with trade-through intensities implies — because deep "fills" in
the data are mostly adverse price moves, and touch fills are rationed by
queue position, neither of which is in the model. (2) **$k$ is not a
constant:** BTC $\hat k$ runs 7.7 (narrow fit) → 3.1 (primary) → 1.7
(wide) → 0.09 (tail slope); the exponential is a local approximation to a
heavy-tailed intensity, exactly the identifiability warning of paper §6.3
with the sampling error ($\pm0.002$) irrelevant next to specification
error. (3) **Skew mechanism survives:** in simulation at calibrated
$(A,k,\sigma)$, AS skew cuts $\mathrm{Var}(q_T)$ by ~4–124× (mostly 20–90×) vs symmetric
quoting at the same average spread for every asset and $\gamma$; the CE
ranking, however, is $\gamma$-dependent — at low $m$ symmetric often wins
on mean capture, at $m=4$ AS wins for XRP/BNB/DOGE but not BTC/ETH/SOL,
where clipped quotes and the capped intensity bind. Inventory control is
the robust part of AS; spread *level* prediction is not, at least with
intensities estimated this way.
""")

md(r"""
## 9. Trading-strategy backtest on real crypto (labelled extension)

§8 calibrated $(A,k,\sigma)$ and simulated fills as exogenous Poisson
flow. Here we quote the calibrated AS policy into the actual book and
let the tape fill us — the adverse-selection channel the model omits is
then in the data, not assumed away. Code: `backtest_crypto.py`
(code-fetch only, raw zips deleted; derived tables
`results/backtest_*.csv`, loaded below — no re-download in Colab).

**Design.** BTC/ETH/XRP/SOL/BNB/DOGE USD-M perpetuals, `bookTicker` +
`aggTrades`, 2023-11-15 and 2024-03-14 (calibration days) plus
2024-01-15 holdout. (2024-02-14 was rejected: its `bookTicker` archive
is anomalous/truncated for BTC/ETH/SOL.) Hourly episodes matching §8:
$\tau$ = time to hour end, inventory liquidated at hour end at mid
minus half-spread minus 5 bp taker fee, then reset. Quote size \$5k
per side, inventory cap ±\$250k (side switched off at the cap),
tick-rounded post-only quotes, requote when the target moves by
$\max(2\text{ ticks},\,20\%$ of quote distance), decisions on a 10 ms
grid. **Latency** is a cancel/replace pipeline: instructions take
10/50/250/1000 ms to reach the book, the stale quote stays live
meanwhile, and in-flight instructions activate in order. **Queue:**
a print at or through our level first consumes queue ahead
(front = 0, mid = ½, back = all of displayed touch depth, or touch
depth proxy behind the touch), excess fills us up to quote size.
Strategies: AS at $\gamma$ grid $m\in\{0.25,1,4\}$, symmetric at AS
half-spread, symmetric at observed touch, exact GLFT quotes at $m=1$
(log-$w$ ODE, $Q=50$), and no-trade. 72 configs per asset-day run
simultaneously in one causal event simulation. Maker-fee scenarios
(−1 bp rebate / 0 / +2 bp, the last ≈ Binance USD-M regular maker fee)
are applied to fill notional ex post. Main config below: 50 ms, mid
queue. PnL is per \$5k quote over 3 days; turnover is enormous
because a maintained-distance quote is swept constantly, so read
bp-of-fill-notional alongside dollars.
""")

code(r"""
bt = load_csv("backtest_summary.csv")
main = bt[(bt.lat_ms == 50) & (bt.queue_frac == 0.5)].copy()
main["asset"] = main.symbol.str.replace("USDT", "")
show = main[["asset", "strat", "pnl_gross", "pnl_fee2bp", "pnl_fee-1bp",
             "fills", "fill_notional", "capture_bp", "mark60_bp", "pnl_bp",
             "sharpe_gross", "max_dd", "tw_absinv"]]
print("main config: latency 50ms, mid queue, $5k quote, 3 days, hourly liquidation")
print(show.round(2).to_string(index=False))
print("\nno-trade baseline: PnL 0, Sharpe undefined, drawdown 0")
print("configs with positive gross PnL (all latencies/queues):",
      int((bt.pnl_gross > 0).sum()), "of", len(bt))
""")

code(r"""
# Decomposition for AS m=1: capture vs mid at fill, then adverse drift.
# mark60 = PnL vs fill price marked 60s later; resid = post-60s inventory
# PnL; liquidation cost is the small wedge between mark60+resid and pnl.
m1 = main[main.strat == "AS_m1"].set_index("asset")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
x = np.arange(len(m1))
axes[0].bar(x, m1.capture_bp, label="capture vs mid at fill")
axes[0].bar(x, m1.mark60_bp - m1.capture_bp, bottom=m1.capture_bp,
            label="adverse drift to +60s")
axes[0].plot(x, m1.pnl_bp, "ko", label="total gross PnL")
axes[0].axhline(0, color="grey", lw=1)
axes[0].set_xticks(x); axes[0].set_xticklabels(m1.index)
axes[0].set_ylabel("bp of fill notional"); axes[0].legend(fontsize=10)
axes[0].set_title("AS m=1: capture is small/negative, drift kills it")
# Latency x queue sensitivity, AS m=1 gross PnL
for ax, sym in zip([axes[1]], ["BTCUSDT"]):
    g = bt[(bt.symbol == sym) & (bt.strat == "AS_m1")]
    for q in [0.0, 0.5, 1.0]:
        gg = g[g.queue_frac == q]
        ax.plot(gg.lat_ms, gg.pnl_gross / 1e3, "o-", label=f"queue {q:g}")
    ax.set_xscale("log"); ax.set_xlabel("requote latency (ms)")
    ax.set_ylabel("gross PnL, 3 days ($k)"); ax.legend(fontsize=10)
    ax.set_title("BTC AS m=1: latency and queue both hurt")
plt.tight_layout(); plt.show()
print("markouts AS m=1 (bp): 1s", np.round(m1.mark1_bp.values, 2),
      "10s", np.round(m1.mark10_bp.values, 2),
      "60s", np.round(m1.mark60_bp.values, 2))
""")

code(r"""
# Minute equity (gross, hourly liquidation resets inventory not cash),
# main config, most volatile day in sample
eq = load_csv("backtest_equity_5m.csv")
fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True)
for ax, (sym, g) in zip(axes.ravel(), eq[eq.day == "2024-03-14"].groupby("symbol", sort=False)):
    ax.plot(g.minute / 60, g.AS_m1 / 1e3, label="AS m=1")
    ax.plot(g.minute / 60, g.GLFT_m1 / 1e3, label="GLFT")
    ax.plot(g.minute / 60, g.SYM_TOUCH / 1e3, label="sym touch")
    ax.axhline(0, color="grey", lw=1)
    ax.set_title(sym[:-4]); ax.set_xlabel("hour (UTC)"); ax.set_ylabel("equity ($k)")
axes[0, 0].legend(fontsize=10)
fig.suptitle("Gross equity, 2024-03-14, 50ms latency, mid queue, $5k quote")
plt.tight_layout(); plt.show()
""")

md(r"""
**Backtest verdict: no-trade wins everywhere.** At the main config
(50 ms, mid queue) every strategy loses gross on every asset over the
3 days — AS $m=1$ loses \$25k–\$83k per \$5k quote depending on asset
(−1.4 to −1.9 bp of fill notional; SOL −0.94 bp on \$876M turnover),
and **0 of 432** asset×strategy×latency×queue configs is gross
positive. The decomposition shows why: spread capture versus the mid
at fill is only −0.37 to +0.44 bp (negative for BTC/ETH — by the time
a maintained-distance quote is swept, the mid has already moved
through it), while the 60-second markout is −0.90 to −2.16 bp.
Adverse drift is essentially complete within 1 second
(mark1 ≈ mark10 ≈ mark60): fills are informed sweeps, exactly the
channel AS assumes away. Higher $\gamma$ ($m=4$, wider + more skew)
loses least and cuts time-weighted inventory ~4× vs $m=0.25$, and AS
loses less than symmetric-at-AS-spread on inventory (tw |inv| roughly
⅓) — the skew mechanism works as inventory control — but it does not
create edge. Exact GLFT quotes do not rescue it either (SOL/BNB
slightly better, XRP/DOGE worse; its skew is far smaller than AS at
these arrival rates). Latency is brutal: BTC AS $m=1$ mid-queue goes
−\$40k (10 ms) → −\$61k (50 ms) → −\$94k (250 ms) → −\$156k (1 s);
front-of-queue fills more and loses more dollars, back-of-queue
trades less at worse bp. Fees finish it: +2 bp maker fee roughly
doubles-to-triples losses on this turnover; even a −1 bp rebate
(which Binance USD-M does not generally pay) only rescues SOL and
touch-quoting BTC/ETH. Hourly Sharpe ratios are deeply negative
(annualised from 72 hourly episodes; treat magnitude as illustrative,
sign as the result) and minute drawdowns reach \$18k–\$64k per \$5k
quote. Caveats: 3 days, one venue, queue depth behind the touch is a
proxy, no own-impact, and quote size scales dollars not bp. The
calibrated AS spread is simply not compensation for the adverse
selection in these books — a profitable version would need the
missing ingredients (informed-flow/reservation-price updating,
queue-position alpha, fee tier/rebate, or much wider quotes than AS
prescribes), not a better $\gamma$.
""")



md(r"""
## 10. Can the backtest be improved? Opening selection and widening

§9's verdict invites the obvious follow-up: quote only when conditions
are favourable ("opening selection"), or quote wider than AS prescribes
to charge for the adverse selection it omits. Code:
`backtest_improved.py`; derived tables `results/backtest_improved_*.csv`.
Same causal simulator, AS $m=1$, 50 ms, mid queue, \$5k/side, hourly
liquidation, but 16 variants on **4 days** (2023-06-15 added;
walk-forward: train 2023-06-15/2023-11-15/2024-01-15, test
2024-03-14; all variants reported on both, no threshold chosen on test):

- **Volatility filter:** stop opening new inventory when 1-minute
  realised vol (root-sum-square of 1-second mid returns, bp) exceeds
  5/10/20 bp. The inventory-reducing side stays on — a filter that also
  blocks unwinding strands inventory into the hourly liquidation.
- **Burst filter:** same, when a 5-minute drift/vol statistic
  $|T|>3$ or $>5$ (drift-burst proxy, cf. paper 11).
- **Imbalance filter:** pull the ask when touch depth is bid-heavy
  (imbalance $>0.3$) and vice versa — the side about to be adversely
  selected.
- **Spread filter:** quote only when observed spread is at least its
  calibrated median.
- **Widening:** AS half-spread multiplied by 1.5/2/3/5 (skew unchanged)
  — a crude markout charge.
- **Combinations** (vol+wide, imbalance+wide, all three) and a
  **latency-tail** variant (lognormal latency, median 50 ms, capped
  2 s) to check §9's fixed-latency assumption.
""")

code(r"""
imp = load_csv("backtest_improved_pooled.csv")
piv = imp.pivot(index="strat", columns="split", values="pnl_bp")
piv["train_$k"] = imp[imp.split=="train"].set_index("strat").pnl_gross/1e3
piv["test_$k"] = imp[imp.split=="test"].set_index("strat").pnl_gross/1e3
piv["mark60_all"] = imp[imp.split=="all"].set_index("strat").mark60_bp
order = ["BASE","VOL5","VOL10","VOL20","BURST3","BURST5","IMB","SPREAD",
         "WIDE1.5","WIDE2","WIDE3","WIDE5","VOL10+WIDE2","IMB+WIDE2",
         "VOL+IMB+WIDE2","LATTail"]
print("pooled 6 assets, gross PnL bp of fill notional (train 3d / test 1d)")
print(piv.loc[order, ["train","test","all","mark60_all","train_$k","test_$k"]].round(2).to_string())
fig, ax = plt.subplots(figsize=(12,5))
x=np.arange(len(order)); w=0.38
ax.bar(x-w/2, piv.loc[order,"train"], w, label="train (3 days)")
ax.bar(x+w/2, piv.loc[order,"test"], w, label="test (2024-03-14)")
ax.axhline(0,color="grey",lw=1); ax.set_xticks(x)
ax.set_xticklabels(order, rotation=35, ha="right")
ax.set_ylabel("gross PnL (bp of fill notional)"); ax.legend()
ax.set_title("Opening selection / widening: less negative, never positive")
plt.tight_layout(); plt.show()
""")

md(r"""
**Improved-backtest verdict.** Every variant still loses gross on both
train and test (pooled), so the §9 conclusion survives its obvious
fixes — but the fixes are not equal. **Widening is monotone:** each
step 1.5×→5× improves bp and dollars on train *and* test, because
capture rises faster than markout deteriorates; AS simply quotes too
tight for this flow. **Imbalance pulling** roughly halves turnover and
dollar losses at similar bp, and combines with widening. Volatility
and burst filters cut dollar losses mainly by trading less; per bp
they help little, because the fills that remain are still informed.
Spread filtering does not help. Latency tail is worse than fixed
50 ms at the same median — tail latency, not median, is the cost.
Fee tiers and liquidation variants (tables) move dollars, not the
sign: even a −1 bp rebate leaves pooled PnL negative except where
turnover has collapsed. A profitable maker here needs reservation-price
updating on informed flow and queue alpha (see references), not just
selection and width — but if forced to quote AS, quote much wider and
pull the adversely-selected side.
""")

md(r"""
## 11. Limitations and verdict

What the model omits, in order of consequence for a real desk (Amargós §7):
**adverse selection** — fills are uninformative here; with informed flow a
hit bid is information that should move the reservation price itself, not
just charge a premium (Glosten–Milgrom channel, absent entirely);
no fees/rebates; unit size; no liquidation penalty (hence skew → 0 at $T$ —
fix the terminal condition, not the approximation); constant $\sigma$
(deterministic $\sigma(t)$ is a mechanical substitution
$\gamma\int_t^T\sigma^2$; stochastic $\sigma$ adds a state variable);
arithmetic Brownian motion's negative-price tail.

**Replication verdict.** Formulas replicate the 2008 original exactly (eqs. 2.1, 2.11, 3.17, 3.18); Monte Carlo headline replicates Amargós Table 2: AS mean/std/CE and
$\mathrm{Var}(q_T)$ within Monte Carlo noise of Table 2 (CE 61.46 vs
61.476), symmetric benchmark likewise (CE 56.99 vs 56.353, std 14.97 vs
15.353 — the largest gap, ~1–2 MC standard errors on a variance estimate),
Skellam sanity ratio 0.976 vs paper 0.986, CE-difference CI clear of zero,
$\gamma$-sensitivity shape and magnitudes reproduced. The mechanism —
width from risk/liquidity, centre from inventory, skew as mean-reverting
control — is exactly as claimed. The labelled exact-solution extension
adds the quantitative caveat the paper states qualitatively: at its own
parameters the quadratic approximation over-skews and leaves ~2.7 CE
points (64.12 vs 61.46) on the table relative to Guéant et al.'s exact
quotes, while still dominating symmetric quoting by ~4.5–7 CE points.
""")


md(r"""
## 12. References — running market-making backtests

**Foundations.** Avellaneda & Stoikov (2008), *High-frequency trading
in a limit order book*, Quantitative Finance 8(3). Guéant, Lehalle &
Fernández-Tapia (2013), *Dealing with the inventory risk: a solution
to the market making problem*, Mathematics and Financial Economics
7. Cartea, Jaimungal & Penalva (2015), *Algorithmic and
High-Frequency Trading*, Cambridge UP — market-making, adverse
selection and calibration chapters.

**Queue and fills (the backtest core).** Moallemi & Yuan (2016),
*A model for queue position valuation in a limit order book* — front
vs back of queue and adverse selection conditional on fill. Cont,
Kukanov & Stoikov (2014), *The price impact of order book events*,
Journal of Financial Econometrics 12(1) — queue imbalance. Huang,
Lehalle & Rosenbaum (2015), *Simulating and analyzing order book
data: the queue-reactive model*, JASA 110 — generative LOB simulation.
Practitioner syntheses: [queue position and adverse
selection](https://saurabhbatra96.github.io/systematic-trading/lessons/stat-arb-microstructure/queue-position/);
[fill-simulation ladder](https://marketmaker.cc/blog/fill-simulation-partial-fills-backtest/).

**Latency and the backtest–live gap.** [The good, the bad, and
latency: exploratory trading on Bybit and
Binance](https://www.tandfonline.com/doi/full/10.1080/14697688.2025.2515933)
— live experiment, failure-to-fill models for backtests; most directly
relevant to §9–§10. Foucault, Kozhan & Tham on latency races.

**Calibration pitfalls.** Lehalle & Laruelle (2018), *Market
Microstructure in Practice*, 2nd ed. — markouts, toxicity, execution
measurement. [Avellaneda–Stoikov $k$ calibration on
BTC-USD](https://www.talestorm.co/hft/avellaneda-stoikov-k-calibration-btc-usd)
— $k$ varies several-fold with fit window, as in §8.
""")

code(r"""
# Final assertions: replication within Monte Carlo tolerance of Amargos Table 2
m, sd, ce, vq = stats(as_res["W"], as_res["q"])
assert abs(m - 64.141) < 0.5 and abs(sd - 7.300) < 0.4 and abs(ce - 61.476) < 0.5
assert 8 < vq < 15
m2, sd2, ce2, vq2 = stats(sym_res["W"], sym_res["q"])
assert abs(m2 - 68.138) < 1.0 and ce2 < ce - 3 and vq2 > 5 * vq
assert abs(as_res["avg_half"] - 0.7458) < 0.01
m3, sd3, ce3, vq3 = stats(W_ex, q_ex)
assert ce3 > ce + 1.5, "exact GLFT should beat AS approximation materially"
assert abs(A_hat - A) < 25 and abs(k_hat - k) < 0.25
# crypto calibration assertions (derived tables)
btc = cal[cal.symbol == "BTCUSDT"].iloc[0]; xrp = cal[cal.symbol == "XRPUSDT"].iloc[0]
assert 2.5 < btc.k_per_bp < 3.8 and btc.spread_floor_bps > 20 * btc.spread_bps_median
assert xrp.spread_floor_bps < xrp.spread_bps_median
assert len(cal) == 6 and (cal.sigma_day_bps > 250).all() and (cal.A_per_side_hour > 1000).all()
piv2 = sim.pivot_table(index=["symbol", "m"], columns="strategy", values="var_qT")
assert (piv2["SYM_ASspread"] / piv2["AS"] > 3).all()
# backtest assertions (derived tables): no config makes gross money
assert len(bt) == 432 and (bt.pnl_gross < 0).all()
m1 = main[main.strat == "AS_m1"]
assert len(m1) == 6 and (m1.mark60_bp < -0.8).all() and (m1.pnl_bp < 0).all()
assert (main[main.strat == "AS_m4"].tw_absinv.values
        < main[main.strat == "AS_m0.25"].tw_absinv.values).all()
assert len(imp) == 48
assert (imp[imp.split=="all"].pnl_gross < 0).all()
tr = imp[imp.split=="train"].set_index("strat"); te = imp[imp.split=="test"].set_index("strat")
assert tr.loc["WIDE5","pnl_bp"] > tr.loc["BASE","pnl_bp"]
assert te.loc["WIDE5","pnl_bp"] > te.loc["BASE","pnl_bp"]
assert tr.loc["IMB","fill_notional"] < 0.7*tr.loc["BASE","fill_notional"]
print("all assertions pass")
print(f"final: AS CE {ce:.2f} | exact CE {ce3:.2f} | sym CE {ce2:.2f} "
      f"| Var(qT) AS {vq:.1f} exact {vq3:.1f} sym {vq2:.1f}")
""")


def execute():
    ns = {}
    out_cells = []
    for idx, (kind, src) in enumerate(CELLS):
        if kind == "markdown":
            out_cells.append({"cell_type": "markdown", "metadata": {},
                              "source": src})
            continue
        buf = io.StringIO()
        plt.close("all")
        with contextlib.redirect_stdout(buf):
            exec(compile(src, f"cell{idx}", "exec"), ns)
        outputs = []
        text = buf.getvalue()
        if text:
            outputs.append({"output_type": "stream", "name": "stdout",
                            "text": text})
        for num in plt.get_fignums():
            fig = plt.figure(num)
            png = io.BytesIO()
            fig.savefig(png, format="png", dpi=110, bbox_inches="tight")
            outputs.append({
                "output_type": "display_data",
                "data": {"image/png": base64.b64encode(png.getvalue()).decode()},
                "metadata": {}})
        plt.close("all")
        out_cells.append({"cell_type": "code", "metadata": {},
                          "execution_count": idx, "source": src,
                          "outputs": outputs})
        print(f"cell {idx} ok ({len(text)} chars stdout, "
              f"{len(outputs)} outputs)")
    return out_cells


def md_to_html(src):
    # minimal markdown: headings, bold, code, tables, lists, paragraphs.
    # Math left as-is for MathJax.
    lines = src.split("\n")
    out, i = [], 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|") and i + 1 < len(lines) and set(lines[i+1]) <= set("|-: "):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip("|").split("|")])
                i += 1
            out.append("<table>" + "".join(
                "<tr>" + "".join(f"<{'th' if r == 0 else 'td'}>{inline(c)}</{'th' if r == 0 else 'td'}>"
                                 for c in row) + "</tr>"
                for r, row in enumerate(rows) if r != 1) + "</table>")
            continue
        if ln.startswith("### "):
            out.append(f"<h3>{inline(ln[4:])}</h3>")
        elif ln.startswith("## "):
            out.append(f"<h2>{inline(ln[3:])}</h2>")
        elif ln.startswith("# "):
            out.append(f"<h1>{inline(ln[2:])}</h1>")
        elif ln.strip().startswith("- "):
            items = []
            while i < len(lines) and lines[i].strip().startswith("- "):
                items.append(f"<li>{inline(lines[i].strip()[2:])}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue
        elif ln.strip():
            para = [ln]
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|")) \
                    and not lines[i].strip().startswith("- "):
                para.append(lines[i]); i += 1
            out.append(f"<p>{inline(' '.join(para))}</p>")
            continue
        i += 1
    return "\n".join(out)


def inline(s):
    import re
    s = html.escape(s, quote=False)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    return s


def main():
    cells = execute()
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3",
                                      "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.12"}},
          "nbformat": 4, "nbformat_minor": 5}
    with open(os.path.join(HERE, "avellaneda_stoikov.ipynb"), "w") as f:
        json.dump(nb, f, indent=1)
    body = []
    for c in cells:
        if c["cell_type"] == "markdown":
            body.append(md_to_html(c["source"]))
        else:
            body.append(f"<pre>{html.escape(c['source'])}</pre>")
            for o in c["outputs"]:
                if o["output_type"] == "stream":
                    body.append(f"<pre>{html.escape(o['text'])}</pre>")
                elif "image/png" in o.get("data", {}):
                    body.append(f'<img src="data:image/png;base64,{o["data"]["image/png"]}">')
    page = ("<!DOCTYPE html><html><head><meta charset=\"utf-8\">"
            "<title>Avellaneda-Stoikov Market Making</title>"
            "<script src=\"https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js\"></script>"
            "<style>body{font-family:system-ui,sans-serif;max-width:1000px;margin:40px auto;"
            "padding:0 20px;line-height:1.55;font-size:17px}pre{background:#f6f8fa;padding:14px;"
            "overflow:auto}code{background:#f0f0f0;padding:1px 4px}table{border-collapse:collapse}"
            "th,td{border:1px solid #ccc;padding:6px 10px}img{max-width:100%}</style></head><body>"
            + "\n".join(body) + "</body></html>")
    with open(os.path.join(HERE, "avellaneda_stoikov.html"), "w") as f:
        f.write(page)
    print(f"notebook {len(cells)} cells "
          f"({sum(1 for c in cells if c['cell_type']=='code')} code), executed 0 errors")


if __name__ == "__main__":
    main()
