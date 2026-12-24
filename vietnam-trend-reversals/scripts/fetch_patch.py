"""Fetch CafeF per-ticker history (venue-complete) for patch tickers + indices.

Endpoint behaviour (tested 2026-12-24): dates parsed MM/DD/YYYY; response is
the ~1 year ending at EndDate, 30 rows/page regardless of PageSize.
Fields: raw OHLC, adjusted close (GiaDieuChinh), reference price, matched
volume/value. Adjusted OHLC recovered as raw * adj_close/raw_close.
"""
import os
import json, time, urllib.request, sys
from pathlib import Path

WORK = Path(os.environ.get("VN_WORK",
                 Path(__file__).resolve().parent.parent / "work"))
OUT = WORK / "data" / "patch"
OUT.mkdir(parents=True, exist_ok=True)

def fetch_year(sym, year):
    rows = []
    page = 1
    while True:
        u = ("https://cafef.vn/du-lieu/Ajax/PageNew/DataHistory/PriceHistory.ashx"
             f"?Symbol={sym}&StartDate=01/01/{year-1}&EndDate=12/31/{year}"
             f"&PageIndex={page}&PageSize=30")
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    d = json.load(r)
                break
            except Exception as e:
                if attempt == 2:
                    print(f"FAIL {sym} {year} p{page}: {e}", flush=True)
                    return rows
                time.sleep(2)
        batch = d["Data"]["Data"] or []
        total = d["Data"]["TotalCount"]
        rows.extend(batch)
        if len(rows) >= total or not batch:
            break
        page += 1
        time.sleep(0.15)
    # keep only rows in requested year (window may spill into prior Dec)
    return [r for r in rows if r["Ngay"].endswith(f"/{year}")]

def fetch(sym, y0, y1):
    allrows = []
    for y in range(y0, y1 + 1):
        r = fetch_year(sym, y)
        print(sym, y, len(r), flush=True)
        allrows.extend(r)
    seen = {}
    for r in allrows:
        seen[r["Ngay"]] = r
    out = sorted(seen.values(), key=lambda r: (r["Ngay"][6:], r["Ngay"][3:5], r["Ngay"][:2]))
    (OUT / f"{sym}.json").write_text(json.dumps(out))
    print(sym, "total", len(out), out[0]["Ngay"] if out else None, out[-1]["Ngay"] if out else None)
    return out

if __name__ == "__main__":
    # args: SYM:Y0-Y1 ...
    for a in sys.argv[1:]:
        sym, yrs = a.split(":")
        y0, y1 = yrs.split("-")
        fetch(sym, int(y0), int(y1))
