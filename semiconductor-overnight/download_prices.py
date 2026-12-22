#!/usr/bin/env python3
"""Download daily OHLCV + adjclose from Yahoo chart API (free, unofficial).

Resume-safe: raw JSON cached gzipped under data/raw_yahoo/<ticker>.json.gz;
existing cache files are skipped unless --refresh. Polite: small thread pool
with per-request jitter; 429/5xx backoff. Publish code/results, not raw data.

Usage:
  python3 download_prices.py --tickers-file data/tickers_us.csv --panel us
Ticker CSV must have columns: ticker (Yahoo symbol), plus any metadata kept
in the universe file (not here). Output: data/prices_<panel>.parquet with
columns ticker,date,open,high,low,close,adjclose,volume,currency,exchange,
long_name. Also data/download_log_<panel>.csv (attempted/succeeded/rows/range).
"""
import argparse, csv, gzip, json, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import pandas as pd
import requests

BASE = os.path.dirname(os.path.abspath(__file__))
HEADERS = {"User-Agent": "Mozilla/5.0 (research; semiconductor-overnight replication)"}
P1 = int(datetime(2009, 1, 1, tzinfo=timezone.utc).timestamp())
P2 = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())


def fetch(ticker, cache_dir, refresh=False):
    path = os.path.join(cache_dir, ticker.replace("/", "_") + ".json.gz")
    if os.path.exists(path) and not refresh:
        with gzip.open(path, "rt") as f:
            return ticker, json.load(f), "cache"
    url = (f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}"
           f"?period1={P1}&period2={P2}&interval=1d&events=div,splits")
    for attempt in range(5):
        time.sleep(random.uniform(0.05, 0.25))
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
        except requests.RequestException as e:
            if attempt == 4:
                return ticker, {"error": str(e)}, "error"
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            data = r.json()
            with gzip.open(path, "wt") as f:
                json.dump(data, f)
            return ticker, data, "downloaded"
        if r.status_code == 400 and "range=max" not in url:
            # Renamed/delisted-in-2026 tickers reject explicit ranges; retry max
            url = (f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}"
                   f"?range=max&interval=1d&events=div,splits")
            continue
        if r.status_code == 404:
            with gzip.open(path, "wt") as f:
                json.dump({"error": "404"}, f)
            return ticker, {"error": "404"}, "404"
        if r.status_code in (429, 500, 502, 503):
            time.sleep(min(60, 5 * 2 ** attempt) + random.uniform(0, 3))
            continue
        return ticker, {"error": f"http{r.status_code}"}, f"http{r.status_code}"
    return ticker, {"error": "retries_exhausted"}, "error"


def parse(ticker, data):
    if "error" in data:
        return None, data["error"], {}
    try:
        res = data["chart"]["result"][0]
    except (KeyError, IndexError, TypeError):
        return None, "no_result", {}
    meta = res.get("meta", {})
    ts = res.get("timestamp") or []
    if not ts:
        return None, "empty", meta
    q = res["indicators"]["quote"][0]
    adj = (res["indicators"].get("adjclose") or [{}])[0].get("adjclose")
    # Exchange-local calendar date: timestamp is session start in exchange tz
    offset = meta.get("gmtoffset", 0)
    dates = [datetime.fromtimestamp(t + offset, tz=timezone.utc).date() for t in ts]
    df = pd.DataFrame({
        "ticker": ticker, "date": dates,
        "open": q.get("open"), "high": q.get("high"), "low": q.get("low"),
        "close": q.get("close"), "volume": q.get("volume"),
        "adjclose": adj if adj else [None] * len(ts),
        "currency": meta.get("currency"), "exchange": meta.get("exchangeName"),
        "long_name": meta.get("longName") or meta.get("shortName"),
    })
    df = df.dropna(subset=["close"]).drop_duplicates("date").sort_values("date")
    return df, "ok", meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers-file", required=True)
    ap.add_argument("--panel", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    tickers = pd.read_csv(args.tickers_file)["ticker"].dropna().unique().tolist()
    tickers = [t for t in tickers if str(t).strip()]
    cache_dir = os.path.join(BASE, "data", "raw_yahoo")
    os.makedirs(cache_dir, exist_ok=True)
    frames, log = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch, t, cache_dir, args.refresh): t for t in tickers}
        for i, fut in enumerate(as_completed(futs), 1):
            ticker, data, how = fut.result()
            df, status, meta = parse(ticker, data)
            if df is not None and len(df):
                frames.append(df)
                log.append(dict(ticker=ticker, status=status, how=how, rows=len(df),
                                first=str(df.date.min()), last=str(df.date.max()),
                                long_name=meta.get("longName"), currency=meta.get("currency")))
            else:
                log.append(dict(ticker=ticker, status=status, how=how, rows=0,
                                first="", last="", long_name=meta.get("longName"),
                                currency=meta.get("currency")))
            if i % 100 == 0:
                print(f"{args.panel}: {i}/{len(tickers)}", flush=True)
    panel = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(panel):
        panel["date"] = pd.to_datetime(panel["date"])
        panel = panel.sort_values(["ticker", "date"])
    out = os.path.join(BASE, "data", f"prices_{args.panel}.parquet")
    panel.to_parquet(out, index=False)
    logdf = pd.DataFrame(log).sort_values("ticker")
    logdf.to_csv(os.path.join(BASE, "data", f"download_log_{args.panel}.csv"), index=False)
    ok = (logdf.status == "ok").sum()
    print(f"{args.panel}: attempted={len(tickers)} ok={ok} rows={len(panel)} -> {out}")
    print(logdf.status.value_counts().to_dict())


if __name__ == "__main__":
    main()
