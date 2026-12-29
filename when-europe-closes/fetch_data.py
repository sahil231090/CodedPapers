"""Fetch free 1-minute bars and derive 5-minute bins for Tan (SSRN 7807782).

Source: HuggingFace mito0o852/OHLCV-1m monthly Parquet (code-fetch only;
provenance/licence dubious, never redistribute raw files). Only the months
containing DST-mismatch spells and their 28-day control windows, 2020-2025,
are downloaded (~9.5 GB). September/December are omitted:
they contain only the outermost 28-day control tails of autumn spells
(~3-5 control days per spell), so autumn controls are truncated at the
October/November month boundary (see DATA.md). Derived per-month caches make re-runs resume.
Progress is timestamped and flushed (long-compute discipline).
"""
import os, time, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

CACHE = os.environ.get("WEC_CACHE", os.path.expanduser("./cache"))
os.makedirs(CACHE, exist_ok=True)
BASE = "https://huggingface.co/datasets/mito0o852/OHLCV-1m/resolve/main/data/ohlcv_{}.parquet"
MONTHS = [f"{y}-{m:02d}" for y in range(2020, 2026) for m in (2, 3, 4, 10, 11)]

ADR = "ASML AZN BP BTI BUD DEO EQNR GSK HSBC NGG NVO NVS PHG RELX RIO SAP SNY STM UL".split()
US = ("A AAL AAPL ABT ADBE ADI ADM AEP AFL ALL AMAT AMD AMGN AMT AMZN AON APA APD AXP AZO BA BAC BAX BBY BDX BF-B "
"BIIB BLK BMY BSX C CAT CB CCI CCL CFG CHD CI CL CLSK CLX CMCSA CMI CMS COF COIN COP COST CPB CPT CRM CSCO CSX CVS CVX "
"CWEN D DAL DE DG DHI DHR DIS DLR DLTR DOW DUK DVN ECL ED ELV EMR EOG EQIX EQT ESS ETN ETR EXC EXR F FAST FDX FITB FOXA "
"GE GILD GIS GLW GM GOOGL GS GWW HAL HAS HBAN HD HEI HLT HON HPQ HSY HUM IBM IFF INTC INTU IP ISRG ITW JNJ JPM KBH KEY "
"KLAC KMB KMI KO KR LBRDK LEN LLY LMT LOW LRCX LUV LYB M MA MAR MARA MCD MCO MDLZ MDT MET META MKC MMM MO MPC MRK MS "
"MSFT MSTR MTD MU NEE NEM NKE NOC NOV NSC NTAP NUE NVDA NWSA OKE ORCL ORLY OXY PCAR PCG PEP PFE PG PGR PH PHM PLTR PM "
"PNC PPG PRU PSA PSX QCOM REGN RF RIOT ROST RTX SBUX SCHW SHW SLB SO SPGI STLD SYF SYK T TER TFC TGT TJX TMO TMUS TOL "
"TROW TRV TSLA TXN UAA UAL UDR UNH UNP USB V VLO VRTX VZ WEC WFC WMB WMT XEL XOM Z").split()
GROUPS = {
    "European ADRs": ADR, "Europe ETF (VGK)": ["VGK"], "U.S. stocks": US,
    "U.S. equity ETFs": "IJH IJR IVV IWM QQQ QQQM RSP SOXX SPY VOO XBI XLE XOP".split(),
    "Other ETFs": "BITO BNO GDX GLD IAU SLV SOXL SOXS SVXY TQQQ UNG USO".split(),
    "Asian ADRs": "BABA BIDU HDB IBN KB NIO PKX SONY TM TSM".split(),
    "Asia ETFs": "EWJ EWT EWY FXI INDA".split(),
}
ALL = [t for v in GROUPS.values() for t in v]
# vendor ticker forms / renames: FB->META (2022), ANTM->ELV (2022), BF.B for BF-B
ALIAS = {"FB": "META", "ANTM": "ELV", "BF.B": "BF-B"}
FETCH_TICKERS = sorted(set(ALL) | set(ALIAS))

def log(*a):
    msg = time.strftime("%Y-%m-%d %H:%M:%S") + " " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(os.path.join(CACHE, "fetch.log"), "a") as f:
        f.write(msg + "\n")

def _valid_parquet(path):
    try:
        import pyarrow.parquet as pq
        return pq.ParquetFile(path).metadata.num_rows > 1_000_000
    except Exception:
        return False

def download(month):
    raw = os.path.join(CACHE, f"ohlcv_{month}.parquet")
    if os.path.exists(raw) and _valid_parquet(raw):
        log(month, "raw cache hit"); return raw
    tmp = raw + ".part"
    for attempt in range(1, 7):
        log(month, "downloading attempt", attempt,
            "resume from", os.path.getsize(tmp) // 1_000_000 if os.path.exists(tmp) else 0, "MB")
        r = subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-C", "-",
                            "-o", tmp, BASE.format(month)])
        if r.returncode == 0 and _valid_parquet(tmp):
            os.replace(tmp, raw)
            log(month, "downloaded", os.path.getsize(raw) // 1_000_000, "MB")
            return raw
        log(month, "attempt failed rc", r.returncode, "size",
            os.path.getsize(tmp) // 1_000_000 if os.path.exists(tmp) else 0, "MB")
        if os.path.exists(tmp) and r.returncode == 0:
            os.remove(tmp)  # complete but corrupt: restart
        time.sleep(5 * attempt)
    raise RuntimeError(f"download failed {month}")

def derive(month):
    out = os.path.join(CACHE, f"derived_{month}.parquet")
    mins = os.path.join(CACHE, f"minutes_{month}.parquet")
    if os.path.exists(out) and os.path.exists(mins):
        log(month, "derived cache hit"); return
    raw = download(month)
    df = pd.read_parquet(raw, columns=["timestamp", "open", "close", "volume", "ticker"],
                         filters=[("ticker", "in", FETCH_TICKERS)])
    df["ticker"] = df["ticker"].replace(ALIAS)
    df = df.sort_values(["ticker", "timestamp"]).drop_duplicates(["ticker", "timestamp"], keep="last")
    ts = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("America/New_York")
    minute = ts.dt.hour * 60 + ts.dt.minute
    df = df.assign(date=ts.dt.date, minute=minute)
    df = df[(df.minute >= 570) & (df.minute < 960) & (df.volume > 0) & (df.close > 0)]
    df = df.sort_values(["ticker", "date", "minute"])
    g = df.groupby(["ticker", "date"], sort=False)
    prev_close = g["close"].shift(1)
    df["ret"] = np.where(prev_close.notna(), np.log(df.close / prev_close), np.log(df.close / df.open))
    df["bin"] = ((df.minute - 570) // 5).astype(int)
    df["dvol"] = df.volume * df.close
    df["rv"] = df.ret ** 2
    df["absret"] = df.ret.abs()
    bins = (df.groupby(["ticker", "date", "bin"], as_index=False)
              .agg(vol=("volume", "sum"), dvol=("dvol", "sum"), rv=("rv", "sum"),
                   absret=("absret", "sum"), ret=("ret", "sum"), nbars=("minute", "count")))
    bins.to_parquet(out, index=False)
    m = df[df.ticker.isin(ADR + ["VGK"]) & (df.minute >= 600) & (df.minute < 840)]
    m.groupby(["ticker", "date", "minute"], as_index=False).agg(vol=("volume", "sum")).to_parquet(mins, index=False)
    log(month, "derived bins", len(bins), "tickers", bins.ticker.nunique(), "days", bins.date.nunique())

if __name__ == "__main__":
    log("start", len(MONTHS), "months, cache", CACHE)
    from concurrent.futures import as_completed
    failed = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(derive, m): m for m in MONTHS}
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as e:
                log(futs[f], "FAILED", repr(e)); failed.append(futs[f])
    for m in failed:  # one sequential retry pass
        log(m, "sequential retry")
        derive(m)
    log("done")
