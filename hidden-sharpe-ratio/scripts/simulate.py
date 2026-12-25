"""Appendix M simulation (reduced draws; authors: 2000 draws on HPC).
DGP exactly as paper Table 1 / M.1. Bounds on first T months; ridge-portfolio
OOS Sharpe on an independent second T months (same Omega/w/beta/Lambda).
Progress-logged, per-config cache CSV (resume-safe)."""
import os, sys, time, itertools
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from estimator import HiddenSharpe

N, d, deff, phi = 500, 100, 25, 0.8
ALPHA, GAMMA, ZETA = 15.0, 0.5, 0.5
MU_F, SIG_F, SIG_E = 0.07/12, 0.14/np.sqrt(12), 1.0

def one_draw(args):
    P, T, seed = args
    rng = np.random.default_rng(seed)
    # characteristic factor structure
    k = np.arange(1, deff+1)
    sig2 = k**-1.5; sig2 /= sig2.sum()
    sig_eta2 = (1-phi)/(phi*d - deff)
    Lam, _ = np.linalg.qr(rng.normal(size=(d, deff)))      # d x deff orthonormal cols
    A = Lam * np.sqrt(sig2)                                 # X = zeta A' + eta
    w = rng.normal(size=d); w /= np.linalg.norm(w)
    Omega = rng.normal(size=(P, d)).astype(np.float32)
    beta = rng.uniform(-1, 1, size=N)
    scale = ZETA*np.sqrt(2.0/d)
    att = ALPHA * T**-0.25
    Rman = np.empty((2*T, P), dtype=np.float64)
    oracle = np.empty(T)
    # stock Sigma^-1 via Sherman: (sig_e^2 I + sig_F^2 beta beta')^-1
    denom = SIG_E**2 + SIG_F**2 * beta@beta
    for t in range(2*T):
        zeta = rng.normal(size=(N, deff))
        X = zeta @ A.T + rng.normal(0, np.sqrt(sig_eta2), size=(N, d))
        alpha = att * np.sin(GAMMA * (X @ w))
        mu_t = alpha + beta * MU_F
        F = rng.normal(MU_F, SIG_F)
        R = alpha + beta*F + rng.normal(0, SIG_E, size=N)
        S = np.maximum(scale * (X.astype(np.float32) @ Omega.T), 0)  # N x P
        Rman[t] = (S.T @ R.astype(np.float32)) / N
        if t < T:
            Sinv_mu = (mu_t - SIG_F**2 * beta * (beta@mu_t)/denom) / SIG_E**2
            oracle[t] = (Sinv_mu @ R) / (1 + mu_t @ Sinv_mu)
    Rtr, Rte = Rman[:T], Rman[T:]
    hs = HiddenSharpe(Rtr); comb = hs.combined()
    sr_oracle = np.sqrt(12) * oracle.mean() / oracle.std(ddof=1)
    # naive plug-in (pseudo-inverse) in-sample max SR
    mu_hat = Rtr.mean(0); Xc = Rtr - mu_hat
    _, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    lam = sv**2/T; q = Vt @ mu_hat
    keep = lam > 1e-12*lam.max()
    plugin = np.sqrt(12*np.sum(q[keep]**2/lam[keep]))
    # ridge portfolio OOS SR at each z (weights from train, returns on test)
    # w(z) = V diag(1/(z+lam)) V' mu_hat ; test port return = Rte @ w
    Vt_mu = q; Rte_V = Rte @ Vt.T
    ridge_oos = []
    for z in hs.z:
        port = Rte_V @ (Vt_mu/(z+lam))
        ridge_oos.append(np.sqrt(12)*port.mean()/port.std(ddof=1) if port.std() > 0 else np.nan)
    row = dict(P=P, T=T, c=P/T, seed=seed, sr_oracle=sr_oracle, plugin_ann=plugin,
               LB_ann=comb['LB_ann'], UB_ann=comb['UB_ann'], L_ann=comb['L_ann'],
               U_ann=comb['U_ann'], corner=comb['corner'], Zp_minz=comb['Zp_minz'],
               amin_lbar=comb['amin_lbar_minz'], eig_gt_amin=comb['eig_gt_amin_minz'])
    for i, v in enumerate(ridge_oos):
        row[f'ridge_oos_z{i}'] = v
    for i, v in enumerate(hs.grid.LB.values):
        row[f'LB_z{i}_ann'] = np.sqrt(12*max(v, 0))
    return row

CONFIGS = [(1000,120,200),(1000,150,200),(1000,240,200),(1000,360,200),(5000,120,60),(5000,240,80),(5000,360,50)]


if __name__ == '__main__':
    os.makedirs('results', exist_ok=True); os.makedirs('cache', exist_ok=True)
    log = open('cache/sim_progress.log', 'a')
    for P, T, ndraw in CONFIGS:
        cache = f'cache/sim_P{P}_T{T}.csv'
        done = set()
        if os.path.exists(cache):
            done = set(pd.read_csv(cache).seed)
        todo = [(P, T, 100000*P + 1000*T + i) for i in range(ndraw)
                if 100000*P + 1000*T + i not in done]
        print(f'[{time.strftime("%H:%M:%S")}] P={P} T={T} c={P/T:.1f} todo={len(todo)}/{ndraw}', flush=True)
        log.write(f'{time.time():.0f} start P{P} T{T} todo {len(todo)}\n'); log.flush()
        t0 = time.time()
        with Pool(4) as pool:
            for i, row in enumerate(pool.imap_unordered(one_draw, todo, chunksize=1)):
                pd.DataFrame([row]).to_csv(cache, mode='a', header=not os.path.exists(cache), index=False)
                if (i+1) % 10 == 0 or i+1 == len(todo):
                    msg = f'[{time.strftime("%H:%M:%S")}] P={P} T={T} {i+1}/{len(todo)} elapsed {time.time()-t0:.0f}s'
                    print(msg, flush=True); log.write(msg+'\n'); log.flush()
    print('SIM DONE', flush=True)
