"""Fetch raw Block D (global overnight) series for the Vietnam trend-reversal
replication (Luu & Pham Ngo, SSRN 7760838), Phase 2 workstream A.

Series (paper Section 3.4 / Table S3; symbols as listed in the authors'
global_series seed, read as data only):
  Yahoo Finance chart API : ^GSPC ^IXIC DX-Y.NYB GC=F BZ=F ^HSI 000001.SS
                            VND=X CNY=X
  FRED (no key, fredgraph.csv): VIXCLS (VIX), DGS10 (UST 10y yield, %)
  Caldara-Iacoviello GPR daily xls from matteoiacoviello.com

Raw payloads are written verbatim to work/global_raw/
plus manifest.json (url, bytes, sha256, rows, date range, fetched_at).
Nothing is transformed here; see build_global.py for availability timing
and feature construction.

Fetch window: 2011-09-01 to 2026-12-01. The estimation sample ends
2026-11-20 (last HOSE session); a little post-sample raw data is fetched
so the final row's overnight window (decision 09:00 Asia/Ho_Chi_Minh on
the next HOSE session, 2026-11-23) is covered, but build_global.py caps
feature dates at the sample end and never uses an observation that became
public after a row's decision time. GPR is a single full-history vintage
file (1985-); build_global.py subsets it.

Stdlib only. Polite rate: one request at a time, >=0.6s apart, retries
with backoff (longer on HTTP 429). Yahoo sometimes 429s/blocks query1;
query2 is tried as fallback and the URL that succeeded is recorded.

FRED fallback (2026-12-24: fred.stlouisfed.org timed out repeatedly from
this VM's egress, proxy tunnel established then no data; the same URL
loaded via a web-text fetch, so it is an egress block, not a bad URL).
If FRED cannot be fetched after 2 tries, official primary sources are
used instead and recorded as such in the manifest:
  vix   -> CBOE VIX_History.csv (VIXCLS is the CBOE VIX close)
  ust10 -> U.S. Treasury daily par yield curve XML, BC_10YEAR, per year
           (DGS10/H.15 is sourced from the Treasury par yield curve;
           spot-checked Dec 2026 against ^TNX within 1bp)
Re-running where FRED is reachable restores the exact FRED vintage;
build_global.py parses whichever raw file is present.
"""
import os
import csv
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

WORK = Path(os.environ.get("VN_WORK",
                 Path(__file__).resolve().parent.parent / "work"))
OUT = WORK / "global_raw"
FETCH_START = "2011-09-01"
FETCH_END = "2026-12-01"  # inclusive-ish; build caps at sample end

YAHOO = {  # series_id -> Yahoo symbol
    "spx": "^GSPC",
    "nasdaq": "^IXIC",
    "dxy": "DX-Y.NYB",
    "gold": "GC=F",
    "brent": "BZ=F",
    "hsi": "^HSI",
    "sse": "000001.SS",
    "usdvnd": "VND=X",
    "usdcny": "CNY=X",
}
FRED = {"vix": "VIXCLS", "ust10": "DGS10"}
CBOE_VIX_URL = ("https://cdn.cboe.com/api/global/us_indices/"
                "daily_prices/VIX_History.csv")
TREASURY_XML = ("https://home.treasury.gov/resource-center/"
                "data-chart-center/interest-rates/pages/xml"
                "?data=daily_treasury_yield_curve&field_tdr_date_value={}")
GPR_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
      "Accept": "application/json,text/csv,*/*"}


def fetch_bytes(url, tries=4, timeout=60):
    """GET with retry/backoff. Returns bytes; raises on final failure."""
    last = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # HTTPError, URLError, timeout, ...
            last = e
            wait = 2 ** attempt * 2
            if isinstance(e, urllib.error.HTTPError) and e.code == 429:
                wait = 15 * (attempt + 1)
            print(f"  retry {attempt + 1}/{tries} after {e!r}; sleep {wait}s",
                  flush=True)
            if attempt < tries - 1:
                time.sleep(wait)
    raise RuntimeError(f"failed to fetch {url}: {last!r}")


def yahoo_url(symbol, host="query1"):
    p1 = int(datetime.fromisoformat(FETCH_START)
             .replace(tzinfo=timezone.utc).timestamp())
    # period2 is exclusive on Yahoo; add a day so FETCH_END is included.
    p2 = int(datetime.fromisoformat(FETCH_END)
             .replace(tzinfo=timezone.utc).timestamp()) + 86400
    q = urllib.parse.urlencode({"period1": p1, "period2": p2,
                                "interval": "1d", "includePrePost": "false"})
    return (f"https://{host}.finance.yahoo.com/v8/finance/chart/"
            f"{urllib.parse.quote(symbol, safe='')}?{q}")


def parse_yahoo_meta(raw):
    """(rows, first_date, last_date) from a Yahoo chart payload.

    Dates are the bar dates in the exchange timezone (meta field), which
    is how build_global.py interprets them before applying close times.
    """
    d = json.loads(raw)
    res = d["chart"]["result"][0]
    tzname = res["meta"].get("exchangeTimezoneName", "UTC")
    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo(tzname)
    except Exception:
        tz = timezone.utc
    closes = res["indicators"]["quote"][0]["close"]
    dates = [datetime.fromtimestamp(ts, tz).date().isoformat()
             for ts, c in zip(res["timestamp"], closes) if c is not None]
    return len(dates), (dates[0] if dates else None), (dates[-1] if dates else None)


def parse_fred_meta(raw):
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8", "replace"))))
    data = [r for r in rows[1:] if len(r) >= 2 and r[1] not in (".", "")]
    if not data:
        return 0, None, None
    return len(data), data[0][0], data[-1][0]


def parse_gpr_meta(path):
    """Row count / date range of the GPR .xls via LibreOffice conversion.

    The file is legacy BIFF .xls (needs xlrd if present); soffice
    converts it losslessly enough for a manifest count. Returns
    (None, None, None) if soffice is unavailable -- build_global.py does
    the authoritative parse.
    """
    try:
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(
                ["soffice", "--headless", "--norestore", "--convert-to",
                 "csv", "--outdir", td, str(path)],
                check=True, capture_output=True, timeout=180)
            csv_path = next(Path(td).glob("*.csv"))
            rows = list(csv.reader(io.StringIO(
                csv_path.read_text(encoding="utf-8", errors="replace"))))
    except Exception as e:
        print(f"  GPR manifest parse skipped ({e!r})", flush=True)
        return None, None, None
    # First column holds dates (format varies by locale); count data rows
    # below the header whose first cell is non-empty.
    data = [r for r in rows[1:] if r and r[0].strip()]
    if not data:
        return 0, None, None
    return len(data), data[0][0].strip(), data[-1][0].strip()


def record(manifest, series_id, source, symbol, url, raw, fname, meta):
    path = OUT / fname
    path.write_bytes(raw)
    rows, d0, d1 = meta
    manifest[series_id] = {
        "source": source, "symbol": symbol, "url": url, "file": fname,
        "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
        "rows": rows, "date_first": d0, "date_last": d1,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    print(f"{series_id:8s} {symbol:10s} {len(raw):>9,}B rows={rows} "
          f"{d0}..{d1}", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    if (OUT / "manifest.json").exists():
        manifest = json.loads((OUT / "manifest.json").read_text())
    failures = []

    def save_manifest():
        window = {"start": FETCH_START, "end": FETCH_END,
                  "note": "build caps feature dates at sample end 2026-11-20"}
        ordered = {k: v for k, v in manifest.items() if k != "_fetch_window"}
        ordered["_fetch_window"] = window
        (OUT / "manifest.json").write_text(json.dumps(ordered, indent=2))

    only = sys.argv[1:] or None  # optional series_ids to (re)fetch

    for sid, sym in YAHOO.items():
        if only and sid not in only:
            continue
        raw, url = None, None
        for host in ("query1", "query2"):
            url = yahoo_url(sym, host)
            try:
                raw = fetch_bytes(url)
                # Yahoo can return HTTP 200 with chart.error set.
                err = json.loads(raw)["chart"].get("error")
                if err:
                    raise RuntimeError(f"yahoo chart error: {err}")
                break
            except Exception as e:
                print(f"{sid}: {host} failed ({e!r})", flush=True)
                raw = None
                time.sleep(2)
        if raw is None:
            failures.append(sid)
            print(f"{sid}: FAILED", flush=True)
            continue
        record(manifest, sid, "yahoo", sym, url, raw,
               f"yahoo_{sid}.json", parse_yahoo_meta(raw))
        save_manifest()
        time.sleep(0.6)

    for sid, sym in FRED.items():
        if only and sid not in only:
            continue
        url = ("https://fred.stlouisfed.org/graph/fredgraph.csv"
               f"?id={sym}&cosd={FETCH_START}&coed={FETCH_END}")
        try:
            raw = fetch_bytes(url, tries=2, timeout=30)
            if b"observation_date" not in raw[:200] and b"DATE" not in raw[:200]:
                raise RuntimeError(f"unexpected FRED payload: {raw[:120]!r}")
            record(manifest, sid, "fred", sym, url, raw,
                   f"fred_{sid}.csv", parse_fred_meta(raw))
            save_manifest()
            time.sleep(0.6)
            continue
        except Exception as e:
            print(f"{sid}: FRED failed ({e!r}); trying official fallback",
                  flush=True)
        try:
            if sid == "vix":
                raw = fetch_bytes(CBOE_VIX_URL)
                # DATE,OPEN,HIGH,LOW,CLOSE with MM/DD/YYYY dates.
                rows = list(csv.reader(io.StringIO(raw.decode())))
                dates = [datetime.strptime(r[0], "%m/%d/%Y").date().isoformat()
                         for r in rows[1:] if r and r[-1]]
                record(manifest, sid, "cboe_fallback_for_fred_VIXCLS",
                       "VIX", CBOE_VIX_URL, raw, "cboe_vix.csv",
                       (len(dates), dates[0], dates[-1]))
            else:  # ust10: Treasury par yield XML, one file per year
                files, n, d0, d1 = [], 0, None, None
                import re
                for year in range(2011, 2027):
                    u = TREASURY_XML.format(year)
                    raw = fetch_bytes(u)
                    fname = f"treasury_ust10_{year}.xml"
                    (OUT / fname).write_bytes(raw)
                    dates = re.findall(
                        r"<d:NEW_DATE[^>]*>(\d{4}-\d{2}-\d{2})", raw.decode())
                    files.append({"file": fname, "url": u,
                                  "bytes": len(raw),
                                  "sha256": hashlib.sha256(raw).hexdigest(),
                                  "rows": len(dates)})
                    n += len(dates)
                    d0 = d0 or (dates[0] if dates else None)
                    d1 = dates[-1] if dates else d1
                    print(f"ust10 {year}: {len(dates)} rows", flush=True)
                    time.sleep(0.6)
                manifest[sid] = {
                    "source": "treasury_fallback_for_fred_DGS10",
                    "symbol": "BC_10YEAR", "files": files, "rows": n,
                    "date_first": d0, "date_last": d1,
                    "fetched_at_utc": datetime.now(timezone.utc).isoformat()}
                print(f"ust10    BC_10YEAR rows={n} {d0}..{d1}", flush=True)
            save_manifest()
        except Exception as e:
            failures.append(sid)
            print(f"{sid}: fallback FAILED ({e!r})", flush=True)
        time.sleep(0.6)

    if not only or "gpr" in only:
        try:
            raw = fetch_bytes(GPR_URL)
            path = OUT / "gpr_daily_recent.xls"
            path.write_bytes(raw)
            record(manifest, "gpr", "gpr", "GPRD", GPR_URL, raw,
                   "gpr_daily_recent.xls", parse_gpr_meta(path))
            save_manifest()
        except Exception as e:
            failures.append("gpr")
            print(f"gpr: FAILED ({e!r})", flush=True)

    save_manifest()
    print(f"manifest -> {OUT / 'manifest.json'}", flush=True)
    if failures:
        raise SystemExit(f"failed series: {failures}")

if __name__ == "__main__":
    main()
