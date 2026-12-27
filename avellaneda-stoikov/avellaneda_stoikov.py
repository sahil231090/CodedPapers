"""Avellaneda-Stoikov (2008) via Amargos expository treatment: core simulation.

Paper parameters (Table 1): s0=100, sigma=2, gamma=0.1, k=1.5, A=140,
T=1, dt=0.0005, N=10,000. Common random numbers across strategies:
each pass re-seeds identically and draws (normal, u_bid, u_ask) per step
in the same order, so both strategies consume bit-identical randomness.

No external data: everything is simulation from the stated parameters.
See DATA.md.
"""
import numpy as np
from scipy.linalg import expm

S0, SIGMA, GAMMA, K, A, T, DT = 100.0, 2.0, 0.1, 1.5, 140.0, 1.0, 0.0005


def edge_term(gamma=GAMMA, k=K):
    """Per-side liquidity/edge half-spread (1/gamma) ln(1+gamma/k)."""
    return np.log1p(gamma / k) / gamma


def reservation_price(s, q, tau, gamma=GAMMA, sigma=SIGMA):
    return s - q * gamma * sigma**2 * tau


def total_spread(tau, gamma=GAMMA, sigma=SIGMA, k=K):
    return gamma * sigma**2 * tau + 2.0 * edge_term(gamma, k)


def as_half_spreads(q, tau, gamma=GAMMA, sigma=SIGMA, k=K):
    """(delta_b, delta_a) unconstrained AS asymptotic quotes, eqs (25)-(26)."""
    half = 0.5 * total_spread(tau, gamma, sigma, k)
    skew = q * gamma * sigma**2 * tau
    return half + skew, half - skew


def _run(strategy, gamma=GAMMA, N=10000, seed=42, dt=DT, half_sym=None,
         exact=None, store_paths=0):
    """One pass. strategy in {'as','sym','exact'}.

    exact: (taus, ws, Q) precomputed Gueant w_q(tau) grid.
    Fills are Bernoulli(lambda*dt) at the current mid, then the mid moves.
    AS quotes are clipped at delta>=0 (paper Section 4.4 boundary).
    """
    rng = np.random.default_rng(seed)
    steps = int(round(T / dt))
    s = np.full(N, S0)
    x = np.zeros(N)
    q = np.zeros(N, dtype=int)
    half_sum = 0.0
    q_paths = np.zeros((steps + 1, store_paths), dtype=int) if store_paths else None
    for i in range(steps):
        tau = T - i * dt
        z = rng.standard_normal(N)
        ub = rng.random(N)
        ua = rng.random(N)
        if strategy == "as":
            half = 0.5 * total_spread(tau, gamma)
            half_sum += half
            db, da = as_half_spreads(q, tau, gamma)
            db = np.maximum(db, 0.0)
            da = np.maximum(da, 0.0)
        elif strategy == "sym":
            db = da = np.full(N, half_sym)
        elif strategy == "exact":
            taus, ws, Q = exact
            j = min(np.searchsorted(taus, tau), len(taus) - 1)
            w = ws[j]
            qq = np.clip(q, -Q + 1, Q - 1)
            idx = qq + Q
            e = edge_term(gamma)
            db = e - np.log(w[idx + 1] / w[idx]) / K
            da = e - np.log(w[idx - 1] / w[idx]) / K
        else:
            raise ValueError(strategy)
        pb, pa = s - db, s + da
        fb = ub < A * np.exp(-K * db) * dt
        fa = ua < A * np.exp(-K * da) * dt
        if strategy == "exact":
            Q = exact[2]
            fb = fb & (q < Q)
            fa = fa & (q > -Q)
        x = x - pb * fb + pa * fa
        q = q + fb - fa
        s = s + SIGMA * np.sqrt(dt) * z
        if store_paths:
            q_paths[i + 1] = q[:store_paths]
    W = x + q * s
    out = {"W": W, "q": q, "sT": s, "avg_half": half_sum / steps if strategy == "as" else half_sym}
    if store_paths:
        out["q_paths"] = q_paths
    return out


def simulate_pair(gamma=GAMMA, N=10000, seed=42, dt=DT, store_paths=0):
    """AS vs symmetric benchmark at AS realised average half-spread (CRN)."""
    as_res = _run("as", gamma, N, seed, dt, store_paths=store_paths)
    sym_res = _run("sym", gamma, N, seed, dt, half_sym=as_res["avg_half"],
                   store_paths=store_paths)
    return as_res, sym_res


def stats(W, q, gamma=GAMMA):
    return {
        "mean_W": float(W.mean()),
        "std_W": float(W.std(ddof=1)),
        "CE": float(W.mean() - 0.5 * gamma * W.var(ddof=1)),
        "var_qT": float(q.var(ddof=1)),
        "mean_qT": float(q.mean()),
    }


def gueant_w(gamma=GAMMA, Q=20, n_tau=201):
    """Exact GLFT linear system in tau=T-t: dw/dtau = M w, w(0)=1.

    M_qq = -0.5*k*gamma*sigma^2*q^2, off-diagonal A_tilde =
    A*(k/(k+gamma))^(1+k/gamma) to each neighbour; at q=+/-Q the
    inventory-increasing side is switched off (no neighbour term).
    Derived in the notebook Section 6 from
    v = -exp(-gamma*(x+q*s)) * w_q(t)^(-gamma/k).
    """
    qs = np.arange(-Q, Q + 1)
    n = len(qs)
    a_tilde = A * (K / (K + gamma)) ** (1.0 + K / gamma)
    M = np.zeros((n, n))
    for i, q in enumerate(qs):
        M[i, i] = -0.5 * K * gamma * SIGMA**2 * q * q
        if q < Q:
            M[i, i + 1] += a_tilde
        if q > -Q:
            M[i, i - 1] += a_tilde
    taus = np.linspace(0.0, T, n_tau)
    ws = np.array([expm(M * tau) @ np.ones(n) for tau in taus])
    return taus, ws, Q, a_tilde


def exact_half_spreads(q, tau, taus, ws, Q, gamma=GAMMA):
    j = min(np.searchsorted(taus, tau), len(taus) - 1)
    w = ws[j]
    qq = int(np.clip(q, -Q + 1, Q - 1))
    idx = qq + Q
    e = edge_term(gamma)
    db = e - np.log(w[idx + 1] / w[idx]) / K
    da = e - np.log(w[idx - 1] / w[idx]) / K
    return float(db), float(da)


def simulate_exact(gamma=GAMMA, N=10000, seed=42, dt=DT, Q=20):
    taus, ws, Q, _ = gueant_w(gamma, Q=Q)
    return _run("exact", gamma, N, seed, dt, exact=(taus, ws, Q))


def calibrate_Ak(deltas, counts, exposure):
    """Poisson MLE for lambda(delta)=A*exp(-k*delta) from bucketed fills."""
    from scipy.optimize import minimize

    deltas = np.asarray(deltas, float)
    counts = np.asarray(counts, float)
    exposure = np.asarray(exposure, float)

    def nll(p):
        lam = np.exp(p[0] - np.exp(p[1]) * deltas) * exposure
        return -np.sum(counts * np.log(lam) - lam)

    r = minimize(nll, [np.log(100.0), np.log(1.0)], method="Nelder-Mead")
    # numerical Hessian for standard errors on (log A, log k)
    eps = 1e-5
    H = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            pp = r.x.copy(); pp[i] += eps; pp[j] += eps
            pm = r.x.copy(); pm[i] += eps; pm[j] -= eps
            mp = r.x.copy(); mp[i] -= eps; mp[j] += eps
            mm = r.x.copy(); mm[i] -= eps; mm[j] -= eps
            H[i, j] = (nll(pp) - nll(pm) - nll(mp) + nll(mm)) / (4 * eps**2)
    cov = np.linalg.inv(H)
    A_hat, k_hat = np.exp(r.x[0]), np.exp(r.x[1])
    return {
        "A_hat": float(A_hat), "k_hat": float(k_hat),
        "A_se": float(A_hat * np.sqrt(cov[0, 0])),
        "k_se": float(k_hat * np.sqrt(cov[1, 1])),
        "corr_logA_logk": float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])),
    }


if __name__ == "__main__":
    import json

    as_res, sym_res = simulate_pair()
    print("avg AS half-spread", round(as_res["avg_half"], 4), "(paper 0.7458)")
    for name, res in [("AS", as_res), ("sym", sym_res)]:
        print(name, {k: round(v, 3) for k, v in stats(res["W"], res["q"]).items()})
    print("sym Var(qT) theory", round(2 * A * np.exp(-K * as_res["avg_half"]), 2),
          "(paper 91.48)")
    ex = simulate_exact()
    print("exact GLFT", {k: round(v, 3) for k, v in stats(ex["W"], ex["q"]).items()})
    print(json.dumps({"done": True}))
