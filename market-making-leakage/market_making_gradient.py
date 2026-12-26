"""Gradient / Nelder-Mead numerical rebuild of the clean-case equilibrium in
Cartea, Mathieu & Sanchez-Betancourt, "Market making with information
leakage" (SSRN 7808482). No reinforcement learning, no simulation noise in
the optimisation: the informed trader's best response is closed-form, so
substituting it into the market maker's problem leaves a smooth two-variable
maximisation of a deterministic quadrature objective (Corollary 4.4).

Run:  python3 market_making_gradient.py [--force]
Writes results.json, sensitivity.csv, cases.csv, starts.csv, figures/*.png
and three GIFs next to this file. Sensitivity sweeps are cached in
cache.json keyed by a hash of the sweep configuration (--force recomputes).
Progress is printed with timestamps throughout.
"""
import argparse, csv, hashlib, json, os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.optimize import minimize
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
                     "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "legend.fontsize": 12, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 100})

# ---- paper benchmark parameters (Section 6), clean case phi = xi = 0 ----
BENCH = dict(T=1.0, ETA_A=0.3, SIG_A=5.0, ETA_Z=10.0, K0=0.6, KQ=0.4,
             KAPPA=0.07, SIG_TILDE_Z=50.0)
THEORY_BETA = (0.621, 0.307, 0.0, 0.07)   # (beta0, beta_alpha, betaQ, kappa)
THEORY_JM, THEORY_JI = 7.213, 0.432
BOUNDS = [(0.0, 3.5), (0.0, 1.5)]         # (beta0, beta_alpha) box


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _grid(p, n=2001):
    t = np.linspace(0, p["T"], n)
    A = (1 - np.exp(-p["ETA_A"] * (p["T"] - t))) / p["ETA_A"]       # A(t)
    ea2 = p["SIG_A"] ** 2 / (2 * p["ETA_A"]) * (1 - np.exp(-2 * p["ETA_A"] * t))  # Var(alpha_t)
    VB = p["SIG_TILDE_Z"] ** 2 * (1 - np.exp(-2 * p["ETA_Z"] * t)) / (2 * p["ETA_Z"])
    return t, A, ea2, VB


def performances(b0, ba, params=None):
    """Exact clean-case (J^M, J^I, uninformed) at quotes (beta0, beta_alpha),
    betaQ = 0, kappa = kappa0, informed trader on her closed-form best
    response. Corollary 4.4 quadrature."""
    p = {**BENCH, **(params or {})}
    t, A, ea2, VB = _grid(p)
    f = A - ba
    sd = np.abs(f) * np.sqrt(ea2)
    z = np.where(sd > 0, -b0 / np.where(sd > 0, sd, 1.0), -np.inf)
    ji = np.trapz(((f ** 2 * ea2 + b0 ** 2) * norm.cdf(z)
                   - b0 * sd * norm.pdf(z)) / (2 * p["KAPPA"]), t)
    v = VB * np.exp(-2 * p["K0"] * b0)
    un = np.trapz(p["KAPPA"] * v + 2 * b0 * np.sqrt(v / (2 * np.pi)), t)
    return float(un - ji), float(ji), float(un)


def gradient(b0, ba, params=None):
    """Analytic gradient of J^M (envelope theorem; see notebook Section 2)."""
    p = {**BENCH, **(params or {})}
    t, A, ea2, VB = _grid(p)
    f = A - ba
    sd = np.abs(f) * np.sqrt(ea2)
    z = np.where(sd > 0, -b0 / np.where(sd > 0, sd, 1.0), -np.inf)
    dji_db0 = -np.trapz((sd * norm.pdf(z) - b0 * norm.cdf(z)) / p["KAPPA"], t)
    dji_dba = -np.trapz(f * ea2 * norm.cdf(z) / p["KAPPA"], t)
    v = VB * np.exp(-2 * p["K0"] * b0)
    dun_db0 = np.trapz(-2 * p["K0"] * p["KAPPA"] * v
                       + 2 * np.sqrt(v / (2 * np.pi)) * (1 - p["K0"] * b0), t)
    return np.array([dun_db0 - dji_db0, -dji_dba])


def jm(x, params=None):
    return performances(x[0], x[1], params)[0]


def nelder_mead(x0, params=None):
    """Nelder-Mead on -J^M with a quadratic penalty outside the box."""
    def obj(x):
        pen = 100.0 * (max(0.0, BOUNDS[0][0] - x[0]) ** 2 + max(0.0, x[0] - BOUNDS[0][1]) ** 2
                       + max(0.0, BOUNDS[1][0] - x[1]) ** 2 + max(0.0, x[1] - BOUNDS[1][1]) ** 2)
        return -jm(np.clip(x, [b[0] for b in BOUNDS], [b[1] for b in BOUNDS]), params) + pen
    path = [np.asarray(x0, float)]
    r = minimize(obj, x0, method="Nelder-Mead",
                 options=dict(xatol=1e-10, fatol=1e-12, maxiter=3000),
                 callback=lambda xk: path.append(np.asarray(xk, float)))
    return r.x, np.array(path), r.nfev


def lbfgsb(x0, params=None):
    r = minimize(lambda x: -jm(x, params), x0, jac=lambda x: -gradient(x[0], x[1], params),
                 method="L-BFGS-B", bounds=BOUNDS)
    return r.x, r.nfev


def gradient_ascent(x0, params=None, iters=250):
    """Plain projected gradient ascent, Armijo backtracking."""
    x = np.asarray(x0, float); path = [x.copy()]; step = 0.05
    lo = np.array([b[0] for b in BOUNDS]); hi = np.array([b[1] for b in BOUNDS])
    for _ in range(iters):
        g = gradient(x[0], x[1], params); s = step
        while s > 1e-13:
            xn = np.clip(x + s * g, lo, hi)
            if jm(xn, params) >= jm(x, params) + 1e-4 * float(g @ (xn - x)):
                break
            s /= 2
        x = xn; path.append(x.copy()); step = min(s * 1.3, 0.2)
    return x, np.array(path)


def adam_ascent(x0, params=None, iters=200, lr=0.05):
    """Adam on the analytic gradient (deterministic; no sampling noise)."""
    x = np.asarray(x0, float); m = np.zeros(2); v = np.zeros(2); path = [x.copy()]
    lo = np.array([b[0] for b in BOUNDS]); hi = np.array([b[1] for b in BOUNDS])
    for i in range(1, iters + 1):
        g = gradient(x[0], x[1], params)
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g ** 2
        x = np.clip(x + lr / (1 + i / 80) * (m / (1 - 0.9 ** i)) / (np.sqrt(v / (1 - 0.999 ** i)) + 1e-8), lo, hi)
        path.append(x.copy())
    return x, np.array(path)


def optimum(params=None, x0=(0.6, 0.3)):
    """Equilibrium by L-BFGS-B on the analytic gradient, plus no-signal
    optimum (beta_alpha = 0) and the shadow price of the signal."""
    p = {**BENCH, **(params or {})}
    x, _ = lbfgsb(x0, params)
    r0 = minimize(lambda v: -performances(float(np.clip(v[0], 0, 3.5)), 0.0, params)[0], [1.0],
                  method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-12))
    b0_ns = float(np.clip(r0.x[0], 0, 3.5))
    jm_, ji_, un_ = performances(x[0], x[1], params)
    jm_ns = performances(b0_ns, 0.0, params)[0]
    return dict(beta0=float(x[0]), beta_alpha=float(x[1]), betaQ=0.0,
                kappa=float(p["KAPPA"]), JM=jm_, JI=ji_, uninformed=un_,
                beta0_nosignal=b0_ns, JM_nosignal=jm_ns,
                shadow=float(jm_ - jm_ns), params=p)


def jm_surface(b0g, bag, params=None):
    """J^M on a (beta0, beta_alpha) grid, vectorised over the grid."""
    p = {**BENCH, **(params or {})}
    t, A, ea2, VB = _grid(p, n=401)
    B0, BA = np.meshgrid(b0g, bag)
    out = np.zeros_like(B0)
    for i in range(len(t)):
        f = A[i] - BA; sd = np.abs(f) * np.sqrt(ea2[i])
        z = np.where(sd > 0, -B0 / np.where(sd > 0, sd, 1.0), -np.inf)
        ji = ((f ** 2 * ea2[i] + B0 ** 2) * norm.cdf(z) - B0 * sd * norm.pdf(z)) / (2 * p["KAPPA"])
        v = VB[i] * np.exp(-2 * p["K0"] * B0)
        out += (p["KAPPA"] * v + 2 * B0 * np.sqrt(v / (2 * np.pi)) - ji) * (t[1] - t[0])
    return out


def informed_speeds(alpha, t, beta, params=None):
    """Closed-form best response nu^+- at signal alpha, time t."""
    p = {**BENCH, **(params or {})}
    b0, ba = beta[0], beta[1]
    A = (1 - np.exp(-p["ETA_A"] * (p["T"] - t))) / p["ETA_A"]
    return (np.maximum((A - ba) * alpha - b0, 0) / (2 * p["KAPPA"]),
            np.maximum(-(A - ba) * alpha - b0, 0) / (2 * p["KAPPA"]))


def simulate(beta, n=40000, steps=100, seed=1, params=None):
    """Monte Carlo with the informed trader on her closed-form best response.
    Only used to check the two directions the quadrature fixes: betaQ and
    kappa. Same seed across calls = common random numbers (paired)."""
    p = {**BENCH, **(params or {})}
    rng = np.random.default_rng(seed); dt = p["T"] / steps
    b0, ba, bq, kap = beta
    alpha = np.zeros(n); Z = np.zeros(n); QM = np.zeros(n)
    JM = np.zeros(n); JI = np.zeros(n)
    ea = np.exp(-p["ETA_A"] * dt); ez = np.exp(-p["ETA_Z"] * dt)
    sig_z = p["SIG_TILDE_Z"] * (p["KAPPA"] / kap) * np.exp(-(p["K0"] * b0 + p["KQ"] * bq))
    for s in range(steps):
        t = s * dt
        A = (1 - np.exp(-p["ETA_A"] * (p["T"] - t))) / p["ETA_A"]
        dp = b0 + ba * alpha - bq * QM; dm = b0 - ba * alpha + bq * QM
        nup = np.maximum(A * alpha - dp, 0) / (2 * kap)
        num = np.maximum(-A * alpha - dm, 0) / (2 * kap)
        var_z = sig_z ** 2 / (2 * p["ETA_Z"]) * (1 - np.exp(-2 * p["ETA_Z"] * (t + dt)))
        JM += (nup * dp + num * dm + kap * (nup ** 2 + num ** 2) + QM * alpha
               + b0 * np.sqrt(2 * var_z / np.pi) + kap * var_z) * dt
        JI += ((A * alpha - dp) * nup + (-A * alpha - dm) * num
               - kap * (nup ** 2 + num ** 2)) * dt
        QM += (np.maximum(-Z, 0) + num - np.maximum(Z, 0) - nup) * dt
        Z = ez * Z + sig_z * np.sqrt((1 - ez ** 2) / (2 * p["ETA_Z"])) * rng.standard_normal(n)
        alpha = ea * alpha + p["SIG_A"] * np.sqrt((1 - ea ** 2) / (2 * p["ETA_A"])) * rng.standard_normal(n)
    return dict(JM=float(JM.mean()), JM_se=float(JM.std() / np.sqrt(n)),
                JI=float(JI.mean()), JI_se=float(JI.std() / np.sqrt(n)))


# ---------------- sensitivity sweeps (cached) ----------------
SWEEPS = {
    "SIG_A":       (np.linspace(3, 8, 11),       r"signal vol $\sigma_\alpha$", 5.0),
    "ETA_A":       (np.linspace(0.1, 0.8, 11),   r"signal decay $\eta_\alpha$", 0.3),
    "K0":          (np.linspace(0.4, 1.0, 11),   r"flow spread-sensitivity $k_0$", 0.6),
    "SIG_TILDE_Z": (np.linspace(35, 70, 11),     r"uninformed vol $\tilde\sigma_Z$", 50.0),
    "KAPPA":       (np.linspace(0.035, 0.14, 11), r"book slope bound $\kappa_0$", 0.07),
    "T":           (np.linspace(0.75, 1.5, 11),  r"horizon $T$", 1.0),
}


def sweep_params(key, value):
    # kappa0 sweep: hold uninformed vol at benchmark depth fixed
    # (sigma_tilde scales as kappa0/kappa), isolating homogeneity.
    if key == "KAPPA":
        return {"KAPPA": float(value), "SIG_TILDE_Z": 50.0 * 0.07 / float(value)}
    return {key: float(value)}


def run_sweeps(force=False):
    cfg = {k: [float(v) for v in vals] for k, (vals, _, _) in SWEEPS.items()}
    key = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    cache_path = os.path.join(HERE, "cache.json")
    if not force and os.path.exists(cache_path):
        cache = json.load(open(cache_path))
        if cache.get("key") == key:
            log("sensitivity sweeps: cache hit, skipping recompute")
            return cache["data"]
    out = {}
    for k, (vals, label, bench) in SWEEPS.items():
        rows = []
        for v in vals:
            o = optimum(sweep_params(k, v))
            rows.append(dict(value=float(v), beta0=o["beta0"], beta_alpha=o["beta_alpha"],
                             JM=o["JM"], JI=o["JI"], shadow=o["shadow"],
                             JM_nosignal=o["JM_nosignal"], beta0_nosignal=o["beta0_nosignal"]))
            log(f"sweep {k}={v:.3f}: beta0={o['beta0']:.3f} beta_alpha={o['beta_alpha']:.3f} "
                f"JM={o['JM']:.3f} JI={o['JI']:.3f} shadow={o['shadow']:.3f}")
        out[k] = dict(label=label, bench=bench, rows=rows)
    json.dump(dict(key=key, data=out), open(cache_path, "w"), indent=1)
    return out


CASES = {
    "benchmark": dict(params={}, init=(1.2, 0.05)),
    "A_strong_persistent": dict(params=dict(SIG_A=7.5, ETA_A=0.15), init=(0.4, 0.05)),
    "B_weak_fast": dict(params=dict(SIG_A=3.5, ETA_A=0.7), init=(0.7, 0.05)),
}
FAR_STARTS = [(1.2, 0.05), (2.5, 0.0), (0.05, 0.9), (3.0, 1.2), (0.0, 0.0)]


def iters_to(path, x_star, tol=1e-3):
    d = np.linalg.norm(np.asarray(path) - np.asarray(x_star), axis=1)
    hit = np.nonzero(d < tol)[0]
    return int(hit[0]) if len(hit) else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    results = {}

    # 1. gradient check + optimum from far starts, three methods
    log("gradient check vs central finite differences")
    checks = []
    for x in [(0.621, 0.307), (1.2, 0.05), (0.1, 0.8), (2.0, 0.0)]:
        g = gradient(*x); eps = 1e-6
        fd = np.array([(jm((x[0] + eps, x[1])) - jm((x[0] - eps, x[1]))) / (2 * eps),
                       (jm((x[0], x[1] + eps)) - jm((x[0], x[1] - eps))) / (2 * eps)])
        checks.append(dict(x=list(x), analytic=g.tolist(), finite_diff=fd.tolist(),
                           max_abs_err=float(np.max(np.abs(g - fd)))))
        log(f"  x={x} analytic={np.round(g, 5)} fd={np.round(fd, 5)}")
    results["gradient_check"] = checks

    x_star, _ = lbfgsb((0.6, 0.3))
    log(f"optimum (L-BFGS-B, analytic gradient): beta={np.round(x_star, 6)} JM={jm(x_star):.6f}")
    starts = []
    paths = {}
    for s in FAR_STARTS:
        xn, pn, nfev = nelder_mead(s)
        xa, pa = adam_ascent(s)
        xg, pg = gradient_ascent(s)
        xl, nfev_l = lbfgsb(s)
        paths[str(s)] = dict(nelder_mead=pn.tolist(), adam=pa.tolist(), gradient=pg.tolist())
        row = dict(start=list(s),
                   nelder_mead=dict(beta=xn.tolist(), JM=jm(xn), nfev=int(nfev),
                                    iters_to_1e3=iters_to(pn, x_star)),
                   adam=dict(beta=xa.tolist(), JM=jm(xa), iters_to_1e3=iters_to(pa, x_star)),
                   gradient=dict(beta=xg.tolist(), JM=jm(xg), iters_to_1e3=iters_to(pg, x_star)),
                   lbfgsb=dict(beta=xl.tolist(), JM=jm(xl), nfev=int(nfev_l)))
        starts.append(row)
        log(f"start {s}: NM beta={np.round(xn, 6)} ({nfev} evals) | Adam iters_to_1e-3="
            f"{row['adam']['iters_to_1e3']} | plain gradient iters_to_1e-3={row['gradient']['iters_to_1e3']}")
    results["far_starts"] = starts
    results["paths"] = paths

    # Hessian at optimum + numerical concavity on the box
    eps = 1e-5
    H = np.column_stack([(gradient(*(x_star + eps * np.eye(2)[i]))
                          - gradient(*(x_star - eps * np.eye(2)[i]))) / (2 * eps) for i in range(2)])
    max_eig = -np.inf
    for b0 in np.linspace(0.02, 2.0, 20):
        for ba in np.linspace(0.0, 1.0, 20):
            x = np.array([b0, ba])
            Hx = np.column_stack([(gradient(*(x + eps * np.eye(2)[i]))
                                   - gradient(*(x - eps * np.eye(2)[i]))) / (2 * eps) for i in range(2)])
            max_eig = max(max_eig, float(np.linalg.eigvalsh(Hx)[-1]))
    results["hessian"] = dict(at_optimum=H.tolist(),
                              eigenvalues=np.linalg.eigvalsh(H).tolist(),
                              max_eigenvalue_on_box=float(max_eig))
    log(f"Hessian at optimum eigenvalues {np.round(np.linalg.eigvalsh(H), 3)}; "
        f"max eigenvalue on box grid {max_eig:.4f}")

    # 2. cases (benchmark / strong / weak), Nelder-Mead from the case init
    cases = {}
    for name, c in CASES.items():
        o = optimum(c["params"])
        xn, pn, nfev = nelder_mead(c["init"], c["params"])
        cases[name] = dict(params=c["params"], init=list(c["init"]), optimum=o,
                           nelder_mead=dict(beta=xn.tolist(), JM=jm(xn, c["params"]),
                                            nfev=int(nfev), path=pn.tolist()))
        log(f"case {name}: beta*=({o['beta0']:.4f},{o['beta_alpha']:.4f}) JM={o['JM']:.4f} "
            f"JI={o['JI']:.4f} shadow={o['shadow']:.4f} | NM from {c['init']} -> {np.round(xn, 4)}")
    results["cases"] = cases
    results["benchmark_optimum"] = cases["benchmark"]["optimum"]

    # 3. damped alternating best response (maker anticipates informed BR)
    beta = np.array([1.2, 0.05]); rounds = []
    for r in range(13):
        jm_, ji_, _ = performances(beta[0], beta[1])
        rounds.append(dict(round=r, beta0=float(beta[0]), beta_alpha=float(beta[1]),
                           JM=jm_, JI=ji_))
        beta = 0.5 * beta + 0.5 * x_star   # damped step toward exact maker BR
    results["damped_best_response"] = rounds
    log(f"damped best response: round0 beta=(1.2,0.05) JM={rounds[0]['JM']:.4f} -> "
        f"round12 beta=({rounds[-1]['beta0']:.4f},{rounds[-1]['beta_alpha']:.4f}) JM={rounds[-1]['JM']:.4f}")

    # 4. betaQ / kappa simulation check (common random numbers)
    sims = []
    for beta4 in [(x_star[0], x_star[1], 0.0, 0.07), (x_star[0], x_star[1], 0.1, 0.07),
                  (x_star[0], x_star[1], 0.3, 0.07), (x_star[0], x_star[1], 0.0, 0.10),
                  (x_star[0], x_star[1], 0.0, 0.14), (x_star[0], x_star[1], 0.0, 0.05)]:
        s = simulate(beta4)
        sims.append(dict(beta=[float(v) for v in beta4], **s))
        log(f"sim beta={np.round(beta4, 3)}: JM={s['JM']:.3f}±{s['JM_se']:.3f} JI={s['JI']:.3f}±{s['JI_se']:.3f}")
    results["simulation_check"] = sims

    # 5. sensitivity sweeps + CSVs
    sens = run_sweeps(force=args.force)
    results["sensitivity"] = sens
    with open(os.path.join(HERE, "sensitivity.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["parameter", "value", "beta0", "beta_alpha", "JM", "JI",
                                        "shadow", "JM_nosignal", "beta0_nosignal"])
        for k, d in sens.items():
            for r in d["rows"]:
                w.writerow([k, r["value"], r["beta0"], r["beta_alpha"], r["JM"], r["JI"],
                            r["shadow"], r["JM_nosignal"], r["beta0_nosignal"]])
    with open(os.path.join(HERE, "cases.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["case", "SIG_A", "ETA_A", "beta0", "beta_alpha", "JM", "JI",
                                        "uninformed", "beta0_nosignal", "JM_nosignal", "shadow"])
        for name, c in cases.items():
            o = c["optimum"]; p = {**BENCH, **c["params"]}
            w.writerow([name, p["SIG_A"], p["ETA_A"], o["beta0"], o["beta_alpha"], o["JM"],
                        o["JI"], o["uninformed"], o["beta0_nosignal"], o["JM_nosignal"], o["shadow"]])
    with open(os.path.join(HERE, "starts.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["start_beta0", "start_beta_alpha", "method", "beta0",
                                        "beta_alpha", "JM", "evals_or_iters_to_1e3"])
        for row in starts:
            for meth in ["nelder_mead", "adam", "gradient", "lbfgsb"]:
                m = row[meth]
                w.writerow([row["start"][0], row["start"][1], meth, m["beta"][0], m["beta"][1],
                            m["JM"], m.get("nfev", m.get("iters_to_1e3"))])

    make_figures(results, x_star)
    make_gifs(results, x_star)
    json.dump(results, open(os.path.join(HERE, "results.json"), "w"), indent=1)
    log("done: results.json, sensitivity.csv, cases.csv, starts.csv, figures/, GIFs")
    return results


def make_figures(results, x_star):
    figdir = os.path.join(HERE, "figures")
    b0g = np.linspace(0, 3.2, 161); bag = np.linspace(0, 1.3, 129)
    JM = jm_surface(b0g, bag)
    # surface + paths (colour clipped at -2 so the hill stays readable)
    fig, ax = plt.subplots(figsize=(9, 7))
    cs = ax.contourf(b0g, bag, np.maximum(JM, -2.0), levels=28, cmap="viridis")
    fig.colorbar(cs, ax=ax, label=r"$J^M$")
    for s, cols in zip(FAR_STARTS[:4], ["w", "r", "cyan", "orange"]):
        p = results["paths"][str(s)]
        pa = np.array(p["adam"]); pn = np.array(p["nelder_mead"])
        ax.plot(pa[:, 0], pa[:, 1], "-", color=cols, lw=2.5, label=f"Adam from {s}")
        ax.plot(pn[::4, 0], pn[::4, 1], ".", color=cols, ms=5, alpha=0.7)
        ax.plot(s[0], s[1], "o", color=cols, ms=10, mec="k")
    ax.plot(x_star[0], x_star[1], "r*", ms=22, mec="k", label="optimum")
    ax.set_xlabel(r"half-spread $\beta^0$"); ax.set_ylabel(r"signal skew $\beta^\alpha$")
    ax.set_title(r"$J^M(\beta^0,\beta^\alpha)$: Adam paths (lines), Nelder-Mead (dots)")
    ax.legend(loc="upper right"); fig.tight_layout()
    fig.savefig(os.path.join(figdir, "surface_paths.png")); plt.close(fig)

    # sensitivity figures
    sens = results["sensitivity"]
    for fname, series, ylabel, title in [
        ("sens_betas.png", [("beta0", r"$\beta^{0*}$ half-spread"),
                            ("beta_alpha", r"$\beta^{\alpha*}$ signal skew")],
         "optimal parameter", "Optimal quotes vs game parameters (re-optimised)"),
        ("sens_payoffs.png", [("JM", r"$J^{M*}$"), ("JI", r"$J^{I*}$"), ("shadow", "shadow price")],
         "payoff", "Equilibrium payoffs and shadow price (re-optimised)")]:
        fig, axes = plt.subplots(2, 3, figsize=(17, 10))
        for ax, (k, d) in zip(axes.ravel(), sens.items()):
            x = [r["value"] for r in d["rows"]]
            for key, lab in series:
                ax.plot(x, [r[key] for r in d["rows"]], "o-", lw=2.5, ms=6, label=lab)
            ax.axvline(d["bench"], color="k", ls="--", lw=1.5, label="benchmark")
            ax.set_xlabel(d["label"]); ax.set_ylabel(ylabel); ax.legend()
        fig.suptitle(title, fontsize=16); fig.tight_layout()
        fig.savefig(os.path.join(figdir, fname)); plt.close(fig)
    log("figures written")


def make_gifs(results, x_star):
    # GIF 1: convergence paths drawn progressively on the J^M contour
    b0g = np.linspace(0, 2.0, 121); bag = np.linspace(0, 0.8, 97)
    JM = jm_surface(b0g, bag)
    starts4 = FAR_STARTS[:4]
    cols = ["white", "red", "cyan", "orange"]
    adam_paths = [np.array(results["paths"][str(s)]["adam"]) for s in starts4]
    nframes = 37
    fig, ax = plt.subplots(figsize=(8.5, 6.5)); fig.set_dpi(80)
    def draw1(i):
        ax.clear()
        ax.contourf(b0g, bag, JM, levels=24, cmap="viridis")
        k = int(round(i / (nframes - 1) * 90))
        for s, c, p in zip(starts4, cols, adam_paths):
            q = p[:k + 1]
            ax.plot(q[:, 0], q[:, 1], "-", color=c, lw=3, label=f"from {s}")
            ax.plot(q[-1, 0], q[-1, 1], "o", color=c, ms=11, mec="k")
        ax.plot(x_star[0], x_star[1], "r*", ms=22, mec="k")
        ax.set_xlabel(r"half-spread $\beta^0$"); ax.set_ylabel(r"signal skew $\beta^\alpha$")
        ax.set_title(f"Adam on analytic gradient, iteration {k}")
        ax.legend(loc="upper right"); return []
    FuncAnimation(fig, draw1, frames=nframes, interval=140).save(
        os.path.join(HERE, "convergence_paths.gif"), writer=PillowWriter(fps=7))
    plt.close(fig); log("convergence_paths.gif written")

    # GIF 2: J^M surface + optimum as sigma_alpha sweeps 3 -> 8 -> 3
    sigs = np.concatenate([np.linspace(3, 8, 21), np.linspace(8, 3, 21)[1:-1]])
    grids = [jm_surface(b0g, bag, {"SIG_A": float(s)}) for s in sigs]
    opts = [dict(zip(("beta0", "beta_alpha"), lbfgsb((0.6, 0.3), {"SIG_A": float(s)})[0])) for s in sigs]
    vmin = min(g.min() for g in grids); vmax = max(g.max() for g in grids)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    def draw2(i):
        ax.clear()
        ax.contourf(b0g, bag, grids[i], levels=24, vmin=vmin, vmax=vmax, cmap="viridis")
        ax.plot(opts[i]["beta0"], opts[i]["beta_alpha"], "r*", ms=22, mec="k", label="optimum")
        ax.set_xlabel(r"half-spread $\beta^0$"); ax.set_ylabel(r"signal skew $\beta^\alpha$")
        ax.set_title(rf"$J^M$ as signal vol $\sigma_\alpha$ = {sigs[i]:.1f} "
                     rf"($\beta^{{0*}}$={opts[i]['beta0']:.2f}, $\beta^{{\alpha*}}$={opts[i]['beta_alpha']:.3f})")
        ax.legend(loc="upper right"); return []
    FuncAnimation(fig, draw2, frames=len(sigs), interval=160).save(
        os.path.join(HERE, "jm_surface_sigma_alpha.gif"), writer=PillowWriter(fps=6))
    plt.close(fig); log("jm_surface_sigma_alpha.gif written")

    # GIF 3: informed speed + quotes as eta_alpha sweeps (beta re-optimised)
    etas = np.concatenate([np.linspace(0.1, 0.8, 21), np.linspace(0.8, 0.1, 21)[1:-1]])
    alpha = np.linspace(-5, 5, 201)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True)
    def draw3(i):
        eta = etas[i]; _x, _ = lbfgsb((0.6, 0.3), {"ETA_A": float(eta)})
        o = dict(beta0=_x[0], beta_alpha=_x[1], JM=jm(_x, {"ETA_A": float(eta)}))
        for ax in axes:
            ax.clear()
        for t, ls in [(0, "-"), (0.5, "--"), (0.9, ":")]:
            nu, _ = informed_speeds(alpha, t, (o["beta0"], o["beta_alpha"]), {"ETA_A": float(eta)})
            axes[0].plot(alpha, nu, ls, lw=2.5, label=f"t={t}")
        axes[0].set_xlabel(r"signal $\alpha$"); axes[0].set_ylabel(r"buy speed $\nu^+$")
        axes[0].set_ylim(0, 32); axes[0].legend()
        axes[0].set_title("Informed buy speed (closed-form best response)")
        axes[1].plot(alpha, o["beta0"] + o["beta_alpha"] * alpha, lw=2.5, label=r"ask $\delta^+$")
        axes[1].plot(alpha, -(o["beta0"] - o["beta_alpha"] * alpha), lw=2.5, label=r"bid $-\delta^-$")
        axes[1].axhline(0, color="k", lw=0.8); axes[1].set_xlabel(r"signal $\alpha$")
        axes[1].set_ylabel("quote offset from fundamental"); axes[1].set_ylim(-3.2, 3.2)
        axes[1].legend()
        axes[1].set_title(rf"Quotes at optimum $\beta^{{0*}}$={o['beta0']:.2f}, "
                          rf"$\beta^{{\alpha*}}$={o['beta_alpha']:.3f}")
        fig.suptitle(rf"Signal decay $\eta_\alpha$ = {eta:.2f}  "
                     rf"($J^M$={o['JM']:.2f})", fontsize=15)
        fig.tight_layout(); return []
    FuncAnimation(fig, draw3, frames=len(etas), interval=160).save(
        os.path.join(HERE, "speed_quotes_eta_alpha.gif"), writer=PillowWriter(fps=6))
    plt.close(fig); log("speed_quotes_eta_alpha.gif written")


if __name__ == "__main__":
    main()
