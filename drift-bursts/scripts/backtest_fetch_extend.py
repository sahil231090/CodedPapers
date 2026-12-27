#!/usr/bin/env python3
"""Fetch Binance USD-M aggTrades for extension symbols, stream through cor_stat.c (compiled on first run),
cache 5s eval series. Raw zips deleted (CC BY-NC-SA, code-fetch only)."""
import os, subprocess, sys, time, datetime

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get("COR_CACHE_DIR", os.path.join(BASE, "cache"))
os.makedirs(CACHE, exist_ok=True)
BIN = os.path.join(BASE, "cor_stat")
if not os.path.exists(BIN):
    subprocess.run(["cc", "-O2", "-o", BIN, os.path.join(BASE, "cor_stat.c"), "-lm"], check=True)
SYMS = sys.argv[1:] or ["BNBUSDT", "XRPUSDT", "DOGEUSDT"]
dates = [f"{y}-{m:02d}-15" for y in range(2020, 2027) for m in range(1, 13)]

for sym in SYMS:
    done = skip = miss = 0
    for d in dates:
        out = os.path.join(CACHE, f"{sym}-aggTrades-{d}_eval.csv")
        if os.path.exists(out) and os.path.getsize(out) > 100000:
            skip += 1; continue
        url = f"https://data.binance.vision/data/futures/um/daily/aggTrades/{sym}/{sym}-aggTrades-{d}.zip"
        z = f"/tmp/{sym}-{d}.zip"
        r = subprocess.run(["curl", "-sL", "-w", "%{http_code}", "-o", z, url],
                           capture_output=True, text=True)
        code = r.stdout.strip()
        if code != "200" or not os.path.exists(z) or os.path.getsize(z) < 10000:
            miss += 1
            print(f"{datetime.datetime.now():%H:%M:%S} {sym} {d} MISS http={code}", flush=True)
            if os.path.exists(z): os.remove(z)
            continue
        tmp = out + ".tmp"
        with open(tmp, "w") as fh:
            p1 = subprocess.Popen(["unzip", "-p", z], stdout=subprocess.PIPE)
            p2 = subprocess.Popen([BIN], stdin=p1.stdout, stdout=fh)
            p1.stdout.close(); p2.wait(); p1.wait()
        os.remove(z)
        n = sum(1 for _ in open(tmp))
        if n < 16000:
            print(f"{datetime.datetime.now():%H:%M:%S} {sym} {d} SHORT rows={n}", flush=True)
            os.remove(tmp); miss += 1; continue
        os.rename(tmp, out); done += 1
        if done % 12 == 0:
            print(f"{datetime.datetime.now():%H:%M:%S} {sym} progress done={done} skip={skip} miss={miss} at {d}", flush=True)
    print(f"{datetime.datetime.now():%H:%M:%S} {sym} FINAL done={done} skip={skip} miss={miss}", flush=True)
