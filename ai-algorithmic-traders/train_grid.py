"""Train the ensemble grid with per-run caching and progress logging.

Usage:
  python train_grid.py --phase0            # one standard-market run, timed
  python train_grid.py --grid --seeds 8 --workers 4
  python train_grid.py --extension --seeds 8 --workers 4   # width 64, standard
  python train_grid.py --lone --seeds 8 --workers 4        # lone informed

Each (config, seed) result is cached in results/cache/<key>_seed<s>.json
plus the trained policies in <key>_seed<s>.pt; reruns resume from cache.
Progress is appended (flushed) to results/train_progress.log.
Slowest configs (largest M) are scheduled first.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "results", "cache")
LOG = os.path.join(HERE, "results", "train_progress.log")


def log_line(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")
        f.flush()


def run_one(task):
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    M, gap, width, seed = task
    os.makedirs(CACHE, exist_ok=True)
    key = f"M{M}_gap{gap}_w{width}"
    json_path = os.path.join(CACHE, f"{key}_seed{seed}.json")
    pt_path = os.path.join(CACHE, f"{key}_seed{seed}.pt")
    if os.path.exists(json_path) and os.path.exists(pt_path):
        log_line(f"cache hit {key} seed{seed}")
        return key, seed, "cached"
    from ai_traders import (MarketConfig, evaluate, make_eval_specs,
                            save_agents, train_run)
    cfg = MarketConfig(M=M, gap_pct=gap, width=width)
    t0 = time.time()
    log_line(f"start {key} seed{seed}")

    def progress(msg):
        if "iter 500" in msg or "iter 250" in msg:
            log_line(f"{key} seed{seed} {msg}")

    agents, history = train_run(cfg, seed=seed, log_fn=progress)
    metrics = evaluate(cfg, agents, make_eval_specs(10))
    wall = time.time() - t0
    save_agents(agents, pt_path)
    record = {"M": M, "gap_pct": gap, "width": width, "seed": seed,
              "iterations": cfg.iterations, "wall_seconds": wall,
              "train_reward_history_informed_per_step": history,
              "eval10": metrics}
    with open(json_path, "w") as f:
        json.dump(record, f, indent=1)
    log_line(f"done {key} seed{seed} wall={wall:.0f}s "
             f"gap_term={metrics['gap_terminal']:.1f} "
             f"inf_profit={metrics['profit_informed']:.0f} "
             f"uninf_total={metrics['profit_uninformed_total']:.0f}")
    return key, seed, "trained"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase0", action="store_true")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--extension", action="store_true")
    ap.add_argument("--lone", action="store_true")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    tasks = []
    if args.phase0:
        tasks = [(2, 50, 32, 0)]
    if args.grid:
        # slowest first within each seed round, so a partial ensemble
        # is balanced across configs if compute runs out
        for seed in range(args.seeds):
            for M in (6, 4, 2, 1):
                for gap in (100, 50, 0):
                    tasks.append((M, gap, 32, seed))
    if args.extension:
        tasks += [(2, 50, 64, seed) for seed in range(args.seeds)]
    if args.lone:
        tasks += [(0, 50, 32, seed) for seed in range(args.seeds)]
    if not tasks:
        ap.error("nothing to do")
    log_line(f"=== {len(tasks)} tasks, workers={args.workers} ===")
    t0 = time.time()
    if args.workers == 1 or len(tasks) == 1:
        for task in tasks:
            run_one(task)
    else:
        with Pool(args.workers) as pool:
            for result in pool.imap_unordered(run_one, tasks):
                log_line(f"finished {result} elapsed={time.time() - t0:.0f}s")
    log_line(f"=== all done in {time.time() - t0:.0f}s ===")


if __name__ == "__main__":
    main()
