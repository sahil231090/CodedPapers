"""Download the two public inputs (no keys, no private data).

1. Ken French Data Library, 49 Industry Portfolios, daily CSV zip
   (value- and equal-weighted blocks, returns in percent).
2. FRED VIXCLS (Cboe VIX daily close) via the public fredgraph CSV.

Files land in data/ next to this script; re-runs reuse the cache unless
--force is passed. See DATA.md for schemas and traps.
"""
import os
import sys
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SOURCES = {
    "49_Industry_Portfolios_Daily_CSV.zip":
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
        "49_Industry_Portfolios_Daily_CSV.zip",
    "VIXCLS.csv":
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS",
}


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def main(force=False):
    os.makedirs(DATA, exist_ok=True)
    for fname, url in SOURCES.items():
        dest = os.path.join(DATA, fname)
        if os.path.exists(dest) and os.path.getsize(dest) > 10_000 and not force:
            log("cache hit", fname, os.path.getsize(dest), "bytes")
            continue
        for attempt in range(1, 5):
            try:
                log("downloading", url, "attempt", attempt)
                r = requests.get(url, timeout=120)
                r.raise_for_status()
                with open(dest + ".part", "wb") as f:
                    f.write(r.content)
                os.replace(dest + ".part", dest)
                log("done", fname, len(r.content), "bytes")
                break
            except Exception as e:  # noqa: BLE001 - retry then surface
                log("failed", fname, repr(e))
                if attempt == 4:
                    raise
                time.sleep(5 * attempt)


if __name__ == "__main__":
    main(force="--force" in sys.argv)
