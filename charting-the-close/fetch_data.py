"""Download free data for the Charting the Close analogue.

1. AlphaPilot daily US stocks/ETFs 2016-2025 (prices + shares_out),
   ~45-75MB/year. Code-fetch only: provenance/licence not stated by the
   publisher, do not redistribute raw files.
2. HuggingFace mito0o852/OHLCV-1m minute bars for 33 months
   (2020-02/03/04/09/10/11/12; 2021-2025 Feb/Mar/Apr/Oct/Nov; 2024-06),
   ~290MB/month, derived to daily bars with a last-30-min VWAP
   pseudo-midquote, raw deleted after deriving. Same licence caveat.
Downloads resume/retry, progress is timestamped and flushed, derived
months are cached so re-runs resume. Set CTC_CACHE to choose the cache.
"""
import os, time, subprocess, gc
import numpy as np, pandas as pd

CACHE = os.environ.get("CTC_CACHE", "./cache")
os.makedirs(f"{CACHE}/alphapilot", exist_ok=True)
os.makedirs(f"{CACHE}/raw", exist_ok=True)

def log(*a):
    msg = time.strftime("%Y-%m-%d %H:%M:%S") + " " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(f"{CACHE}/fetch.log", "a") as f:
        f.write(msg + "\n")

def download(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        log("cache hit", path); return
    for attempt in range(1, 7):
        log("downloading", url, "attempt", attempt)
        r = subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-C", "-",
                            "-o", path + ".part", url])
        if r.returncode == 0 and os.path.getsize(path + ".part") > 1_000_000:
            os.replace(path + ".part", path); log("done", path); return
        time.sleep(5 * attempt)
    raise RuntimeError(f"download failed {url}")

MONTHS = (["2020-02", "2020-03", "2020-04", "2020-09", "2020-10", "2020-11",
           "2020-12", "2024-06"]
          + [f"{y}-{m:02d}" for y in range(2021, 2026) for m in (2, 3, 4, 10, 11)])

def derive_minute_month(month):
    """Minute bars -> daily bars with last-30-min VWAP (pseudo-midquote)."""
    out = f"{CACHE}/daily_{month}.parquet"
    if os.path.exists(out):
        log(month, "derived cache hit"); return
    raw = f"{CACHE}/raw/ohlcv_{month}.parquet"
    download("https://huggingface.co/datasets/mito0o852/OHLCV-1m/resolve/main/"
             f"data/ohlcv_{month}.parquet", raw)
    import pyarrow.parquet as pq
    parts = []
    pf = pq.ParquetFile(raw)
    for batch in pf.iter_batches(batch_size=1_048_576):
        df = batch.to_pandas()
        ts = pd.to_datetime(df.timestamp, utc=True).dt.tz_convert("America/New_York")
        minute = ts.dt.hour * 60 + ts.dt.minute
        df = df.assign(date=ts.dt.date, minute=minute)
        df = df[(df.minute >= 570) & (df.minute < 960) & (df.volume > 0) & (df.close > 0)]
        parts.append(df)
    df = pd.concat(parts, ignore_index=True); del parts; gc.collect()
    df = df.sort_values(["ticker", "timestamp"]).drop_duplicates(
        ["ticker", "timestamp"], keep="last")
    df["dvol_bar"] = df.volume * df.close
    g = df.groupby(["ticker", "date"], sort=False)
    daily = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                  close=("close", "last"), volume=("volume", "sum"),
                  dvol=("dvol_bar", "sum"), nbars=("minute", "count")).reset_index()
    for name, lo in [("vwap30", 930), ("vwap5", 955), ("vwap_open30", 570)]:
        hi = lo + (30 if name != "vwap5" else 5)
        sub = df[(df.minute >= lo) & (df.minute < hi)]
        v = sub.groupby(["ticker", "date"]).apply(
            lambda x: np.average(x.close, weights=x.volume), include_groups=False)
        vol = sub.groupby(["ticker", "date"]).volume.sum()
        daily = daily.merge(v.rename(name), on=["ticker", "date"], how="left")
        daily = daily.merge(vol.rename("vol" + name[4:]), on=["ticker", "date"], how="left")
    sub = df[df.minute <= 900].sort_values("minute")
    px = sub.groupby(["ticker", "date"]).close.last().rename("px1500")
    daily = daily.merge(px, on=["ticker", "date"], how="left")
    daily.to_parquet(out, index=False)
    os.remove(raw)
    log(month, "derived", len(daily), "ticker-days; raw deleted")

if __name__ == "__main__":
    for y in range(2016, 2026):
        download(f"https://data.alphapilot.tech/kline/1d/us/{y}.parquet",
                 f"{CACHE}/alphapilot/us_{y}.parquet")
        download(f"https://data.alphapilot.tech/fundamentals/1d/us/{y}.parquet",
                 f"{CACHE}/alphapilot/fund_{y}.parquet")
    for m in sorted(set(MONTHS)):
        derive_minute_month(m)
    log("all done")
