#!/usr/bin/env python3
"""Download Nifty index TRI (+NTR) and price-index OHLC from niftyindices.com.

Public source only. Endpoint (route-based since Sep 2026):
  POST https://www.niftyindices.com/BackPage/getTotalReturnIndexString
  POST https://www.niftyindices.com/BackPage/getHistoricaldatatabletoString
Body: {"cinfo": "{'name':'NIFTY 50','startDate':'01-Jan-2018','endDate':'31-Dec-2018','indexName':'NIFTY 50'}"}
(indexName is required; without it the site returns an HTML 500 page.)
Chunked by calendar year, polite 0.5s between calls, retries on HTML/403.
Output: data/tri/tri_daily.parquet/.csv, price_daily.parquet/.csv
"""
import argparse, json, time
from pathlib import Path
import pandas as pd
import requests

INDICES = ["NIFTY 50", "NIFTY NEXT 50", "NIFTY 100", "NIFTY 200", "NIFTY 500",
           "NIFTY LARGEMIDCAP 250", "NIFTY MIDCAP 150", "NIFTY SMALLCAP 250",
           "NIFTY MIDSMALLCAP 400"]
BASE = "https://www.niftyindices.com/BackPage/"
HEADERS = {"User-Agent": "Mozilla/5.0", "Content-Type": "application/json; charset=UTF-8",
           "X-Requested-With": "XMLHttpRequest",
           "Referer": "https://www.niftyindices.com/reports/historical-data",
           "Origin": "https://www.niftyindices.com"}

def fetch(session, method, name, start, end, tries=4):
    cinfo = ("{'name':'%s','startDate':'%s','endDate':'%s','indexName':'%s'}"
             % (name, start, end, name))
    for i in range(tries):
        try:
            r = session.post(BASE + method, json={"cinfo": cinfo},
                             headers=HEADERS, timeout=90)
            if r.status_code == 200 and r.text.lstrip().startswith("["):
                return json.loads(r.text)
            print(f"  retry {name} {start} status={r.status_code} len={len(r.text)}")
        except Exception as e:
            print(f"  retry {name} {start} {e}")
        time.sleep(3 * (i + 1))
    return []

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-year", type=int, default=2007)
    ap.add_argument("--end", default="2026-08-31")
    ap.add_argument("--out", default=str(Path(__file__).parent / "data" / "tri"))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    end = pd.Timestamp(args.end)
    s = requests.Session()
    s.get("https://www.niftyindices.com/reports/historical-data",
          headers=HEADERS, timeout=30)
    tri_rows, px_rows = [], []
    for name in INDICES:
        for y in range(args.start_year, end.year + 1):
            a = f"01-Jan-{y}"; b = min(pd.Timestamp(y, 12, 31), end)
            b = b.strftime("%d-%b-%Y")
            rows = fetch(s, "getTotalReturnIndexString", name, a, b)
            for r in rows:
                tri_rows.append({"index": name.title().replace("Nifty", "Nifty"),
                                 "date": r.get("Date"),
                                 "tri": r.get("TotalReturnsIndex"),
                                 "ntr": r.get("NTR_Value")})
            rows = fetch(s, "getHistoricaldatatabletoString", name, a, b)
            for r in rows:
                px_rows.append({"index": name, "date": r.get("HistoricalDate") or r.get("Date"),
                                "open": r.get("OPEN"), "high": r.get("HIGH"),
                                "low": r.get("LOW"), "close": r.get("CLOSE")})
            print(name, y, len(tri_rows), len(px_rows), flush=True)
            time.sleep(0.5)
    tri = pd.DataFrame(tri_rows)
    tri["date"] = pd.to_datetime(tri["date"], format="%d %b %Y", errors="coerce")
    for c in ["tri", "ntr"]:
        tri[c] = pd.to_numeric(tri[c].replace("-", None), errors="coerce")
    tri = tri.dropna(subset=["date", "tri"]).drop_duplicates(["index", "date"]).sort_values(["index", "date"])
    px = pd.DataFrame(px_rows)
    px["date"] = pd.to_datetime(px["date"], format="%d %b %Y", errors="coerce")
    for c in ["open", "high", "low", "close"]:
        px[c] = pd.to_numeric(px[c], errors="coerce")
    px = px.dropna(subset=["date", "close"]).drop_duplicates(["index", "date"]).sort_values(["index", "date"])
    # normalise index labels
    label = {n: n.title().replace("Midcap", "Midcap").replace("Smallcap", "Smallcap")
             .replace("Largemidcap", "LargeMidcap").replace("Midsmallcap", "MidSmallcap")
             for n in INDICES}
    tri["index"] = tri["index"].replace({k.title(): v for k, v in label.items()})
    px["index"] = px["index"].replace(label)
    tri.to_parquet(out / "tri_daily.parquet", index=False)
    tri.to_csv(out / "tri_daily.csv", index=False)
    px.to_parquet(out / "price_daily.parquet", index=False)
    px.to_csv(out / "price_daily.csv", index=False)
    print(tri.groupby("index")["date"].agg(["min", "max", "count"]))
    print(px.groupby("index")["date"].agg(["min", "max", "count"]))

if __name__ == "__main__":
    main()
