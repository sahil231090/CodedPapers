#!/usr/bin/env python3
"""Fast, polite, resume-safe NSE + BSE bhavcopy downloader (stdlib only).

Examples
--------
  # Full history both exchanges into ./bhavcopy_raw/{nse,bse}/YYYY/*.zip
  python download_bhavcopy.py --start 2006-01-01 --end 2026-08-31 --out bhavcopy_raw

  # Just the top-up the momentum replication needs
  python download_bhavcopy.py --exchange nse --start 2017-01-01 --end 2026-08-31

Design
------
* ThreadPool (default 8 workers) behind a global token-bucket rate limiter
  (default 5 req/s aggregate) so parallelism hides latency without hammering.
* Resume-safe: existing non-empty valid zips are skipped; writes are atomic
  (.part then rename), so killing / restarting (or a Colab disconnect) is fine.
* Weekdays only; HTTP 404 is logged as holiday/no-file in manifest.csv and
  never retried. 403/429/5xx/timeouts get exponential backoff with jitter.
* Every downloaded file is validated as a real zip (magic bytes + central
  directory listing) -- NSE/BSE sometimes serve HTML soft-404s with HTTP 200.
* manifest.csv (append, flushed per row) records date, exchange, url, status
  (ok/skip/holiday/failed), bytes, seconds. Re-running only fetches gaps.

URLs
----
NSE legacy (to 5 Jul 2024):
  https://nsearchives.nseindia.com/content/historical/EQUITIES/{YYYY}/{MON}/cm{DD}{MON}{YYYY}bhav.csv.zip
NSE UDiFF (from 8 Jul 2024):
  https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{YYYYMMDD}_F_0000.csv.zip
BSE legacy (to ~2023):
  https://www.bseindia.com/download/BhavCopy/Equity/EQ{DDMMYY}_CSV.ZIP
BSE UDiFF (from 1 Jan 2024):
  https://www.bseindia.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_{YYYYMMDD}_F_0000.CSV
  (served as plain CSV; stored zipped locally for uniformity)
"""
import argparse, csv, io, os, random, sys, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
NSE_UDIFF_FROM = date(2024, 7, 8)
BSE_UDIFF_FROM = date(2024, 1, 1)


def url_for(exchange: str, d: date) -> tuple[str, str]:
    """Return (url, local_filename)."""
    mon = d.strftime("%b").upper()
    if exchange == "nse":
        if d >= NSE_UDIFF_FROM:
            name = f"BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
            return f"https://nsearchives.nseindia.com/content/cm/{name}", name
        name = f"cm{d:%d}{mon}{d:%Y}bhav.csv.zip"
        return (f"https://nsearchives.nseindia.com/content/historical/EQUITIES/"
                f"{d:%Y}/{mon}/{name}"), name
    if exchange == "bse":
        if d >= BSE_UDIFF_FROM:
            name = f"BhavCopy_BSE_CM_0_0_0_{d:%Y%m%d}_F_0000.CSV"
            return f"https://www.bseindia.com/download/BhavCopy/Equity/{name}", name + ".zip"
        name = f"EQ{d:%d%m%y}_CSV.ZIP"
        return f"https://www.bseindia.com/download/BhavCopy/Equity/{name}", name
    raise ValueError(exchange)


class RateLimiter:
    """Global token bucket: aggregate requests/second across all threads."""
    def __init__(self, per_sec: float):
        self.interval = 1.0 / per_sec
        self.lock = threading.Lock()
        self.next_t = 0.0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_t)
            self.next_t = start + self.interval
        delay = start - time.monotonic()
        if delay > 0:
            time.sleep(delay)


def valid_zip_bytes(data: bytes) -> bool:
    if data[:2] != b"PK":
        return False
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            return len(z.namelist()) > 0 and z.testzip() is None
    except Exception:
        return False


def fetch(exchange: str, d: date, out_root: Path, limiter: RateLimiter,
          retries: int = 4, timeout: int = 30) -> dict:
    url, name = url_for(exchange, d)
    dest = out_root / exchange / f"{d:%Y}" / name
    rec = dict(date=d.isoformat(), exchange=exchange, url=url, file=str(dest),
               status="", bytes=0, seconds=0.0, note="")
    if dest.exists() and dest.stat().st_size > 0:
        rec.update(status="skip", bytes=dest.stat().st_size)
        return rec
    dest.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    for attempt in range(retries + 1):
        limiter.wait()
        try:
            req = Request(url, headers={"User-Agent": UA,
                                        "Accept": "application/zip,*/*",
                                        "Referer": "https://www.nseindia.com/" if exchange == "nse"
                                                   else "https://www.bseindia.com/"})
            with urlopen(req, timeout=timeout) as r:
                data = r.read()
            # BSE UDiFF is plain CSV -> wrap in zip for uniform storage
            if name.endswith(".CSV.zip") and data[:2] != b"PK":
                if b"," not in data[:200]:
                    rec.update(status="holiday", note="200 but not CSV",
                               seconds=round(time.monotonic() - t0, 2))
                    return rec
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                    z.writestr(name[:-4], data)
                data = buf.getvalue()
            if not valid_zip_bytes(data):
                # HTML soft-404 with HTTP 200 == no file that day
                rec.update(status="holiday", note="200 but not a zip",
                           seconds=round(time.monotonic() - t0, 2))
                return rec
            part = dest.with_suffix(dest.suffix + ".part")
            part.write_bytes(data)
            os.replace(part, dest)
            rec.update(status="ok", bytes=len(data),
                       seconds=round(time.monotonic() - t0, 2))
            return rec
        except HTTPError as e:
            if e.code == 404:
                rec.update(status="holiday", note="404",
                           seconds=round(time.monotonic() - t0, 2))
                return rec
            rec["note"] = f"HTTP {e.code}"
            if e.code not in (403, 429, 500, 502, 503, 504):
                break
        except (URLError, TimeoutError, ConnectionError, ValueError) as e:
            rec["note"] = f"{type(e).__name__}: {e}"[:120]
        if attempt < retries:
            time.sleep(min(30, 2 ** attempt) + random.uniform(0, 1))
    rec.update(status="failed", seconds=round(time.monotonic() - t0, 2))
    return rec


def weekdays(start: date, end: date):
    d = start
    while d <= end:
        if d.weekday() < 5:
            yield d
        d += timedelta(days=1)


def download(exchanges, start, end, out_root: Path, workers=8, rate=5.0,
             dates=None, progress=True):
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = out_root / "manifest.csv"
    new = not manifest.exists()
    mf = open(manifest, "a", newline="")
    writer = csv.DictWriter(mf, fieldnames=["date", "exchange", "url", "file",
                                            "status", "bytes", "seconds", "note"])
    if new:
        writer.writeheader(); mf.flush()
    limiter = RateLimiter(rate)
    jobs = [(ex, d) for ex in exchanges for d in (dates or weekdays(start, end))]
    counts, total_bytes, t0 = {}, 0, time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(fetch, ex, d, out_root, limiter) for ex, d in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            writer.writerow(rec); mf.flush()
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1
            total_bytes += rec["bytes"] if rec["status"] == "ok" else 0
            if progress and (i % 100 == 0 or i == len(jobs)):
                el = time.monotonic() - t0
                print(f"\r{i}/{len(jobs)}  {counts}  {total_bytes/1e6:.0f} MB  "
                      f"{el:.0f}s elapsed, ETA {el/i*(len(jobs)-i):.0f}s   ",
                      end="", flush=True)
    mf.close()
    elapsed = time.monotonic() - t0
    if progress:
        print(f"\nDone in {elapsed:.0f}s: {counts}, {total_bytes/1e6:.1f} MB downloaded")
    return counts, total_bytes, elapsed


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--exchange", choices=["nse", "bse", "both"], default="both")
    p.add_argument("--start", default="2006-01-01")
    p.add_argument("--end", default="2026-08-31")
    p.add_argument("--out", default="bhavcopy_raw")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--rate", type=float, default=5.0, help="aggregate req/s cap")
    a = p.parse_args()
    exchanges = ["nse", "bse"] if a.exchange == "both" else [a.exchange]
    download(exchanges, date.fromisoformat(a.start), date.fromisoformat(a.end),
             Path(a.out), workers=a.workers, rate=a.rate)


if __name__ == "__main__":
    main()
