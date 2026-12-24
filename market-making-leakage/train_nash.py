"""Alternating best-response (fictitious-play style) co-training.
Progress-logged to cache/train_nash.log; history/weights cached by config hash.
"""
import hashlib, json, os, time
import numpy as np
from game import (Game, InformedAgent, MMAgent, evaluate, analytic_informed_fn,
                  performances_quad, optimum_quad, set_params,
                  THEORY_BETA, THEORY_JM, THEORY_JI)

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
os.makedirs(CACHE, exist_ok=True)

CONFIG = dict(rounds=14, informed_iters=25, mm_iters=50, n_envs=512,
              mm_pairs=256, eval_n=10000, seed=0,
              init_beta=[1.2, 0.05, 0.15, 0.15], informed_sigma=0.12,
              informed_lr=2e-3, mm_sigma0=0.30, mm_sigma1=0.18, mm_lr=0.06)


def config_hash(cfg=CONFIG):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]


def train(cfg=CONFIG, log=print, force=False):
    h = config_hash(cfg)
    cache_file = os.path.join(CACHE, f"nash_{h}.npz")
    hist_file = os.path.join(CACHE, f"nash_{h}_history.json")
    if os.path.exists(cache_file) and os.path.exists(hist_file) and not force:
        log(f"cache hit {h}")
        return load_cached(cfg)
    set_params(**cfg.get("params", {}))
    game = Game()
    informed = InformedAgent(seed=cfg["seed"], sigma=cfg["informed_sigma"],
                             lr=cfg["informed_lr"])
    mm = MMAgent(init_beta=tuple(cfg["init_beta"]), sigma=cfg["mm_sigma0"],
                 lr=cfg["mm_lr"])
    history = []
    ema_beta = mm.beta_mean.copy()
    t_start = time.time()

    def record(rnd, phase):
        ev = evaluate(game, mm.beta_mean, informed, n=cfg["eval_n"], seed=2024)
        rec = dict(round=rnd, phase=phase, beta=mm.beta_mean.tolist(),
                   ema_beta=ema_beta.tolist(),
                   JM=ev["JM"][0], JM_se=ev["JM"][1],
                   JI=ev["JI"][0], JI_se=ev["JI"][1],
                   elapsed=time.time() - t_start)
        history.append(rec)
        log(f"[{rec['elapsed']:6.1f}s] round {rnd} {phase}: "
            f"beta={np.round(mm.beta_mean,3)} JM={rec['JM']:.3f} JI={rec['JI']:.3f}")
        return rec

    record(0, "init")
    for rnd in range(1, cfg["rounds"] + 1):
        # freeze MM, train informed
        informed.train_iters(game, mm.beta_mean, iters=cfg["informed_iters"],
                             n_envs=cfg["n_envs"], seed=1000 * rnd, log=None)
        record(rnd, "after_informed")
        # freeze informed, train MM (sigma annealed)
        frac = rnd / cfg["rounds"]
        mm.sigma = cfg["mm_sigma0"] + frac * (cfg["mm_sigma1"] - cfg["mm_sigma0"])
        mm.train_iters(game, informed, iters=cfg["mm_iters"],
                       n_pairs=cfg["mm_pairs"], seed=2000 * rnd, log=None)
        ema_beta = 0.7 * ema_beta + 0.3 * mm.beta_mean
        record(rnd, "after_mm")
        # checkpoint every round (resume-safe)
        _save(cache_file, hist_file, informed, mm, history, cfg)
    log(f"done in {time.time()-t_start:.0f}s, cache {h}")
    return informed, mm, history


def _save(cache_file, hist_file, informed, mm, history, cfg):
    st = informed.get_state()
    arrays = {f"pol_{i}": p for i, p in enumerate(st["pol"])}
    arrays.update({f"val_{i}": p for i, p in enumerate(st["val"])})
    arrays["mm_mu"] = mm.mu
    arrays["beta_mean"] = mm.beta_mean
    np.savez(cache_file, **arrays)
    with open(hist_file, "w") as f:
        json.dump(dict(config=cfg, history=history), f, indent=1)


def load_cached(cfg=CONFIG):
    set_params(**cfg.get("params", {}))
    h = config_hash(cfg)
    cache_file = os.path.join(CACHE, f"nash_{h}.npz")
    hist_file = os.path.join(CACHE, f"nash_{h}_history.json")
    z = np.load(cache_file)
    informed = InformedAgent(seed=cfg["seed"], sigma=cfg["informed_sigma"],
                             lr=cfg["informed_lr"])
    informed.set_state(dict(
        pol=[z[f"pol_{i}"] for i in range(6)],
        val=[z[f"val_{i}"] for i in range(6)],
        sigma=cfg["informed_sigma"]))
    mm = MMAgent(init_beta=tuple(cfg["init_beta"]))
    mm.mu = z["mm_mu"].copy()
    with open(hist_file) as f:
        history = json.load(f)["history"]
    return informed, mm, history


def exploitability(game, informed, mm, log=print, params=None):
    set_params(**(params or {}))
    """Nash gap: each agent's gain from best-responding to the frozen other."""
    beta = mm.beta_mean
    ev = evaluate(game, beta, informed, n=20000, seed=777)

    class Analytic:
        act_mean = staticmethod(analytic_informed_fn(beta))
    ev_an = evaluate(game, beta, Analytic(), n=20000, seed=777)
    gap_I = ev_an["JI"][0] - ev["JI"][0]

    # MM best response by grid search vs frozen learned informed (common seed)
    best = (-1e9, None)
    t0 = time.time()
    th = optimum_quad(params)
    b0_grid = np.unique(np.clip(np.round(np.linspace(max(0.0,(th['beta0'] if th else 0.62)-0.5),(th['beta0'] if th else 0.62)+0.5,6),2),0,2.5))
    for b0 in b0_grid:
        for ba in np.arange(0.05, 0.56, 0.1):
            for bq in (0.0, 0.1):
                for kap in tuple(sorted({round(float(__import__('game').KAPPA),4),0.10,0.15})):
                    e = evaluate(game, [b0, ba, bq, kap], informed, n=3000, seed=888)
                    if e["JM"][0] > best[0]:
                        best = (e["JM"][0], [float(b0), float(ba), float(bq), float(kap)])
        log(f"  grid b0={b0:.1f} done ({time.time()-t0:.0f}s) best={best[0]:.3f} at {best[1]}")
    # re-evaluate best grid point at larger n, same seed family
    ev_best = evaluate(game, best[1], informed, n=20000, seed=777)
    gap_M = ev_best["JM"][0] - ev["JM"][0]
    return dict(beta=beta.tolist(), JM=ev["JM"], JI=ev["JI"],
                analytic_JI_at_beta=ev_an["JI"], gap_informed=float(gap_I),
                mm_best_grid_beta=best[1], mm_best_grid_JM=ev_best["JM"],
                gap_mm=float(gap_M), nash_gap=float(gap_I + gap_M))


if __name__ == "__main__":
    logf = open(os.path.join(CACHE, "train_nash.log"), "a", buffering=1)
    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n")
    informed, mm, history = train(log=log)
    game = Game()
    ex = exploitability(game, informed, mm, log=log)
    log(f"exploitability: {json.dumps(ex, indent=1)}")
    final = history[-1]
    results = dict(config=CONFIG, history=history, exploitability=ex,
                   theory=dict(beta=THEORY_BETA.tolist(), JM=THEORY_JM, JI=THEORY_JI),
                   final_beta=mm.beta_mean.tolist(),
                   final_JM=final["JM"], final_JI=final["JI"])
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    log("wrote results.json")
