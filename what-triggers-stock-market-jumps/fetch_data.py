"""Fetch public data for What Triggers Stock Market Jumps? replication.
Sources (see DATA.md):
 1. Authors' posted US WSJ jump codings (Google Sheet linked from
    sites.google.com/view/stock-market-jumps and stockmarketjumps.com/research)
 2. Ken French daily factors (market return = Mkt-RF + RF), 1926-
Downloads to data/ with caching; prints progress with timestamps.
"""
import io, os, time, zipfile, urllib.request

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SHEET_ID = "1fkIIishR6LsAtZSv-_cpvyJtuSytemiVYjGUiRgYvNI"
GID = "1300357885"
FF_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        log(f"cached {dest}"); return dest
    log(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        blob = r.read()
    with open(dest, "wb") as f: f.write(blob)
    log(f"wrote {dest} ({len(blob)} bytes)")
    return dest

def main():
    os.makedirs(DATA, exist_ok=True)
    fetch(f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=csv&gid={GID}",
          os.path.join(DATA, "wsj_jumps.csv"))
    zpath = fetch(FF_URL, os.path.join(DATA, "ff_daily.zip"))
    with zipfile.ZipFile(zpath) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        z.extract(name, DATA)
    log("done")

if __name__ == "__main__":
    main()
