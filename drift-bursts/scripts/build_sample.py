#!/usr/bin/env python3
"""Build the drift-bursts crypto sample and derived result tables.

Two stages, both cached and resumable:

  fetch    Download Binance Vision USD-M aggTrades daily zips for
           BTCUSDT/ETHUSDT/SOLUSDT on the 15th of every month,
           Jan 2020 - Dec 2026 (84 attempted days per symbol), stream
           each zip through the exact COR statistic (cor_stat.c,
           compiled on first run), and keep only the 5-second
           evaluation series in cache/. Raw zips are deleted
           immediately: Binance data are CC BY-NC-SA, code-fetch
           only, never redistributed (see ../DATA.md).
  analyse  Read cache/*_eval.csv and write derived tables to
           ../results/: daily_summary.csv, cluster_events.csv,
           reversal_summary.csv, year_summary.csv, calibration.json,
           example_day.csv.

Progress is logged with timestamps to cache/progress.log and stdout,
one line per symbol-day, so a long run is never silent. Re-running
skips symbol-days already in cache/; delete a cache file to force
that day to rebuild. Symbol-days before a contract listed (early
SOL) return HTTP 404 and are recorded as not-listed, not errors.

Usage:
  python3 scripts/build_sample.py                 # fetch + analyse
  python3 scripts/build_sample.py --fetch-only
  python3 scripts/build_sample.py --analyse-only  # tables from cache
  python3 scripts/build_sample.py --limit 6       # smoke test
  python3 scripts/build_sample.py --symbols BTCUSDT --workers 4
"""
import argparse
import datetime
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
URL = ("https://data.binance.vision/data/futures/um/daily/aggTrades/"
       "{sym}/{sym}-aggTrades-{date}.zip")
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
EVAL_RE = re.compile(r"(BTCUSDT|ETHUSDT|SOLUSDT)-aggTrades-(\d{4}-\d{2}-\d{2})_eval\.csv")


def sample_dates():
    return [f"{y}-{m:02d}-15" for y in range(2020, 2027) for m in range(1, 13)]


class Logger:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path

    def __call__(self, msg):
        line = f"{datetime.datetime.now(datetime.timezone.utc).isoformat()} {msg}"
        print(line, flush=True)
        with open(self.path, "a") as f:
            f.write(line + "\n")


# ---------------------------------------------------------------- fetch

def ensure_cor_binary(log):
    """Compile cor_stat.c next to this script if missing or stale."""
    src = os.path.join(HERE, "cor_stat.c")
    binary = os.path.join(HERE, "cor_stat")
    if (not os.path.exists(binary)
            or os.path.getmtime(binary) < os.path.getmtime(src)):
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if cc is None:
            raise RuntimeError("no C compiler found (need cc/gcc/clang) "
                               "to build scripts/cor_stat.c")
        log(f"compiling cor_stat.c with {cc}")
        subprocess.run([cc, "-O2", "-o", binary, src, "-lm"], check=True)
    return binary


def fetch_one(job, cache_dir, cor_binary):
    sym, date = job
    out = os.path.join(cache_dir, f"{sym}-aggTrades-{date}_eval.csv")
    if os.path.exists(out) and os.path.getsize(out) > 1000:
        return sym, date, "cached"
    url = URL.format(sym=sym, date=date)
    zip_path = os.path.join(cache_dir, f".tmp-{sym}-{date}.zip")
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(url, zip_path)
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return sym, date, "404-not-listed"
            if attempt == 2:
                return sym, date, f"error-{e}"
            time.sleep(2 * (attempt + 1))
        except Exception as e:  # network hiccup: retry, then report
            if attempt == 2:
                return sym, date, f"error-{e}"
            time.sleep(2 * (attempt + 1))
    day_start_ms = int(datetime.datetime.fromisoformat(date)
                       .replace(tzinfo=datetime.timezone.utc).timestamp() * 1000)
    tmp = out + ".tmp"
    try:
        with open(tmp, "wb") as fout:
            if shutil.which("unzip"):
                p1 = subprocess.Popen(["unzip", "-p", zip_path],
                                      stdout=subprocess.PIPE)
                p2 = subprocess.Popen([cor_binary, "1", str(day_start_ms)],
                                      stdin=p1.stdout, stdout=fout)
                p1.stdout.close()
                rc = p2.wait()
                p1.wait()
            else:  # fallback: extract the single CSV member to a temp file
                import zipfile
                with zipfile.ZipFile(zip_path) as z:
                    member = z.namelist()[0]
                    csv_path = zip_path + ".csv"
                    with z.open(member) as src, open(csv_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                with open(csv_path, "rb") as fin:
                    rc = subprocess.run([cor_binary, "1", str(day_start_ms)],
                                        stdin=fin, stdout=fout).returncode
                os.remove(csv_path)
        if rc != 0 or os.path.getsize(tmp) < 1000:
            raise RuntimeError(f"cor_stat rc={rc}")
        os.rename(tmp, out)
        return sym, date, "done"
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        return sym, date, f"process-error-{e}"
    finally:
        if os.path.exists(zip_path):
            os.remove(zip_path)


def fetch(cache_dir, symbols, workers, limit, log):
    os.makedirs(cache_dir, exist_ok=True)
    cor_binary = ensure_cor_binary(log)
    jobs = [(s, d) for s in symbols for d in sample_dates()]
    if limit:
        jobs = jobs[:limit]
    log(f"fetch start: {len(jobs)} symbol-days, {workers} workers")
    done, counts = 0, {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fetch_one, j, cache_dir, cor_binary) for j in jobs]
        for fut in as_completed(futs):
            done += 1
            sym, date, status = fut.result()
            counts[status] = counts.get(status, 0) + 1
            log(f"fetch {done}/{len(jobs)} {sym} {date} {status}")
    log(f"fetch finished: {counts}")
    return counts


# -------------------------------------------------------------- analyse

def load_eval(fn):
    m = EVAL_RE.match(os.path.basename(fn))
    if not m:
        return None
    sym, date = m.groups()
    d = pd.read_csv(fn, names=["t", "T", "mu", "sigma", "price", "n"])
    d["symbol"] = sym
    d["date"] = date
    return d


def clusters(d, c):
    """Cluster-peak events: |T|>c episodes separated by >=30min below
    threshold; one event (the peak) per episode. Event window
    00:25-23:00 UTC so r_post60 is always inside the day."""
    v = d[(d.t >= 1500) & (d.t <= 82800)]
    above = (v["T"].abs() > c).values
    tv = v.t.values
    idx = np.where(above)[0]
    if len(idx) == 0:
        return []
    start = prev = idx[0]
    groups = []
    for j in idx[1:]:
        if tv[j] - tv[prev] > 1800:
            groups.append((start, prev))
            start = j
        prev = j
    groups.append((start, prev))
    logp = np.log(d.price.values)
    tt = d.t.values
    n = d.n.values

    def ret(t0, dt):
        i0 = np.searchsorted(tt, t0)
        i1 = np.searchsorted(tt, t0 + dt)
        return (logp[i1] - logp[i0]) * 100 if i1 < len(tt) else np.nan

    def ticks(t0, dt):
        i0 = np.searchsorted(tt, t0)
        i1 = np.searchsorted(tt, t0 + dt)
        return n[i1] - n[i0] if i1 < len(tt) else np.nan

    out = []
    for a, b in groups:
        seg = v.iloc[a:b + 1]
        pk = seg.loc[seg["T"].abs().idxmax()]
        ts = pk["t"]
        out.append(dict(
            symbol=d.symbol.iloc[0], date=d.date.iloc[0],
            year=int(d.date.iloc[0][:4]), c=c, t_star=ts, Tstat=pk["T"],
            r_pre=ret(ts - 300, 300), r_post5=ret(ts, 300),
            r_post60=ret(ts, 3600), ticks_pre5=ticks(ts - 300, 300),
            ticks_post5=ticks(ts, 300), dur_min=(tv[b] - tv[a]) / 60))
    return out


def slope_ci(df, horizon, n_boot=300, seed=0):
    """OLS slope of r_post(horizon) on r_pre, day-block bootstrap CI."""
    x = df.r_pre.values
    y = df[horizon].values
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 10:
        return np.nan, np.nan, np.nan, len(x)
    slope = np.polyfit(x, y, 1)[0]
    rng = np.random.default_rng(seed)
    days = df.date.values[ok]
    uniq = np.unique(days)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([np.where(days == d)[0] for d in pick])
        if np.std(x[idx]) > 0:
            boots.append(np.polyfit(x[idx], y[idx], 1)[0])
    return slope, np.quantile(boots, .025), np.quantile(boots, .975), len(x)


def analyse(cache_dir, results_dir, log):
    os.makedirs(results_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(cache_dir, "*_eval.csv")))
    if not files:
        raise RuntimeError(f"no *_eval.csv in {cache_dir}; run fetch first")
    daily_rows, all_data = [], {}
    for fn in files:
        d = load_eval(fn)
        if d is None:
            continue
        sym, date = d.symbol.iloc[0], d.date.iloc[0]
        all_data[(sym, date)] = d
        v = d[(d.t >= 1500) & (d.t <= 82800)]
        star = v.loc[v["T"].abs().idxmax()]
        daily_rows.append(dict(
            symbol=sym, date=date, year=int(date[:4]),
            n_ticks=int(d.n.max()), max_abs_T=abs(star["T"]),
            T_sd=v["T"].std(), share_gt4=(v["T"].abs() > 4).mean(),
            share_gt6=(v["T"].abs() > 6).mean(),
            price_start=d.price.iloc[0], price_end=d.price.iloc[-1],
            day_ret=np.log(d.price.iloc[-1] / d.price.iloc[0]) * 100))
    daily = pd.DataFrame(daily_rows).sort_values(["symbol", "date"])
    daily.to_csv(os.path.join(results_dir, "daily_summary.csv"), index=False)
    log("daily summary:\n" + daily.groupby("symbol").agg(
        days=("date", "count"), first=("date", "min"), last=("date", "max"),
        maxT_med=("max_abs_T", "median"),
        maxT_p90=("max_abs_T", lambda x: x.quantile(.9)),
        share4=("share_gt4", "mean"), Tsd=("T_sd", "mean"),
        ticks_med=("n_ticks", "median")).round(3).to_string())

    # Memoised cluster extraction: calibration grid + event build reuse it.
    cluster_cache = {}

    def get_clusters(sym, date, c):
        key = (sym, date, float(c))
        if key not in cluster_cache:
            cluster_cache[key] = clusters(all_data[(sym, date)], float(c))
        return cluster_cache[key]

    # Calibrated thresholds: c90 = 90th pct of daily max (bursts on 10%
    # of days, Jedmo's c=4 frequency); c_1cluster = smallest grid cutoff
    # giving <= 1 cluster/day.
    cal = {}
    for sym, g in daily.groupby("symbol"):
        cal[sym] = {"c90_daily": float(g.max_abs_T.quantile(.9))}
        for c in np.arange(4, 20.1, .5):
            rate = np.mean([len(get_clusters(sym, dt, c)) for dt in g.date])
            if rate <= 1.0:
                cal[sym]["c_1cluster"] = float(c)
                cal[sym]["rate_at_c1"] = float(rate)
                break
        log(f"calibration {sym}: {cal[sym]}")
    with open(os.path.join(results_dir, "calibration.json"), "w") as f:
        json.dump(cal, f, indent=1)

    events = []
    for (sym, date) in all_data:
        for c in [4.0, 6.0, cal[sym].get("c_1cluster", np.nan),
                  round(cal[sym]["c90_daily"], 2)]:
            if np.isfinite(c):
                events += get_clusters(sym, date, float(c))
    ev = pd.DataFrame(events)
    # Activity baseline: day's average ticks per 5 minutes.
    base = daily.set_index(["symbol", "date"]).n_ticks / 288
    ev["activity_ratio"] = [r.ticks_pre5 / base.loc[(r.symbol, r.date)]
                            for r in ev.itertuples()]
    ev.to_csv(os.path.join(results_dir, "cluster_events.csv"), index=False)
    log(f"cluster events: {len(ev)} rows across thresholds "
        f"{sorted(ev.c.unique())}")

    rows = []
    for (sym, c), g in ev.groupby(["symbol", "c"]):
        for sign, gg in [("all", g), ("pos", g[g.Tstat > 0]),
                         ("neg", g[g.Tstat < 0])]:
            s5 = slope_ci(gg, "r_post5")
            s60 = slope_ci(gg, "r_post60")
            rows.append(dict(
                symbol=sym, c=c, sign=sign, n=len(gg),
                clusters_per_day=len(gg) / (daily.symbol == sym).sum(),
                signed_r_pre=(gg.r_pre * np.sign(gg.Tstat)).mean(),
                signed_post5=(gg.r_post5 * np.sign(gg.Tstat)).mean(),
                signed_post60=(gg.r_post60 * np.sign(gg.Tstat)).mean(),
                slope5=s5[0], slope5_lo=s5[1], slope5_hi=s5[2],
                slope60=s60[0], slope60_lo=s60[1], slope60_hi=s60[2],
                activity=gg.activity_ratio.median()))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(results_dir, "reversal_summary.csv"), index=False)
    log("reversal summary:\n" + res.round(3).to_string())

    rows = []
    for (sym, yr), g in ev[ev.c == 4].groupby(["symbol", "year"]):
        s5 = slope_ci(g, "r_post5")
        s60 = slope_ci(g, "r_post60")
        rows.append(dict(
            symbol=sym, year=yr, n=len(g),
            signed_r_pre=(g.r_pre * np.sign(g.Tstat)).mean(),
            signed_post5=(g.r_post5 * np.sign(g.Tstat)).mean(),
            signed_post60=(g.r_post60 * np.sign(g.Tstat)).mean(),
            slope5=s5[0], slope60=s60[0]))
    yr = pd.DataFrame(rows)
    yr.to_csv(os.path.join(results_dir, "year_summary.csv"), index=False)
    log("year summary (c=4):\n" + yr.round(3).to_string())


    # Funding (Binance Vision monthly fundingRate, code-fetch): lagged
    # daily mean/abs funding merged onto daily summary.
    try:
        import io, zipfile, urllib.request
        from concurrent.futures import ThreadPoolExecutor
        def _fund(args):
            sym, y, m = args
            u = ("https://data.binance.vision/data/futures/um/monthly/"
                 f"fundingRate/{sym}/{sym}-fundingRate-{y}-{m:02d}.zip")
            try:
                data = urllib.request.urlopen(u, timeout=30).read()
            except Exception:
                return None
            z = zipfile.ZipFile(io.BytesIO(data))
            d = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])))
            d["date"] = pd.to_datetime(d.calc_time, unit="ms", utc=True).dt.strftime("%Y-%m-%d")
            d["symbol"] = sym
            return d
        jobs = [(sym, y, m) for sym in daily.symbol.unique()
                for y in range(2020, 2027) for m in range(1, 13)]
        with ThreadPoolExecutor(8) as ex_:
            parts = [r for r in ex_.map(_fund, jobs) if r is not None]
        fall = pd.concat(parts).sort_values(["symbol", "date"])
        fg = fall.groupby(["symbol", "date"]).last_funding_rate.agg(
            funding_mean="mean", funding_absmean=lambda x: x.abs().mean()).reset_index()
        fg["funding_abs_lag"] = fg.groupby("symbol").funding_absmean.shift(1)
        fg["funding_lag"] = fg.groupby("symbol").funding_mean.shift(1)
        cnt = (ev[ev.c == 4].groupby(["symbol", "date"]).size()
               .rename("clusters4").reset_index())
        daily = daily.merge(cnt, how="left").fillna({"clusters4": 0}).merge(
            fg[["symbol", "date", "funding_abs_lag", "funding_lag"]], how="left")
        daily.to_csv(os.path.join(results_dir, "daily_summary.csv"), index=False)
        log("funding merged onto daily summary")
    except Exception as e:
        log(f"funding merge skipped: {e}")

    # Example day for the notebook figure: the BTC day whose daily max
    # |T| is closest to the BTC median (representative, not extreme).
    btc = daily[daily.symbol == "BTCUSDT"]
    if len(btc):
        med = btc.max_abs_T.median()
        ex_date = btc.iloc[(btc.max_abs_T - med).abs().argmin()].date
        ex = all_data[("BTCUSDT", ex_date)][["t", "T", "mu", "sigma",
                                            "price", "n"]].copy()
        ex.insert(0, "date", ex_date)
        ex.insert(0, "symbol", "BTCUSDT")
        ex.iloc[::6].to_csv(os.path.join(results_dir, "example_day.csv"), index=False)  # 30s stride
        log(f"example day: BTCUSDT {ex_date} (daily max |T| closest to "
            f"median {med:.2f}), {len(ex)} evaluations")
    log(f"analyse finished: tables in {results_dir}")
    return daily, ev, res, yr, cal


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fetch-only", action="store_true")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--limit", type=int, default=None,
                    help="fetch only the first N symbol-days (smoke test)")
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS,
                    choices=SYMBOLS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache-dir", default=os.path.join(REPO, "cache"))
    ap.add_argument("--results-dir", default=os.path.join(REPO, "results"))
    args = ap.parse_args(argv)
    log = Logger(os.path.join(args.cache_dir, "progress.log"))
    if not args.analyse_only:
        fetch(args.cache_dir, args.symbols, args.workers, args.limit, log)
    if not args.fetch_only:
        analyse(args.cache_dir, args.results_dir, log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
