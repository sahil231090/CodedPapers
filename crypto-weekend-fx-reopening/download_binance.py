"""Download Binance hourly spot klines from data.binance.vision (free, no key).
Writes data/binance/<PAIR>_1h.parquet. 404 months = pair not listed/delisted
or archive gaps (notably BTCZAR/USDTZAR)."""
import io, zipfile, concurrent.futures as cf, requests, pandas as pd, json, os
PAIRS=("BTCUSDT USDCUSDT BTCEUR EURUSDT BTCGBP GBPUSDT BTCAUD AUDUSDT BTCJPY BTCBRL USDTBRL "
 "BTCMXN BTCZAR USDTZAR BTCPLN USDTPLN BTCRON USDTRON BTCTRY USDTTRY BTCARS USDTARS "
 "BTCUAH USDTUAH BTCRUB USDTRUB").split()
months=pd.period_range("2019-01","2026-11",freq="M")  # Nov 2026 latest complete monthly as of 21 Dec
COLS=["open_time","open","high","low","close","volume","close_time","quote_volume","trades","taker_buy_base","taker_buy_quote","ignore"]
s=requests.Session()
def fetch(args):
    sym,m=args
    url=f"https://data.binance.vision/data/spot/monthly/klines/{sym}/1h/{sym}-1h-{m}.zip"
    try:
        r=s.get(url,timeout=30)
        if r.status_code!=200: return sym,m,None
        z=zipfile.ZipFile(io.BytesIO(r.content)); name=z.namelist()[0]
        raw=z.read(name).decode()
        header=raw.splitlines()[0].startswith("open_time")
        df=pd.read_csv(io.StringIO(raw),header=0 if header else None,names=None if header else COLS)
        df.columns=[c.strip() for c in df.columns]
        return sym,m,df
    except Exception as e:
        return sym,m,f"ERR {e}"
tasks=[(p,str(m)) for p in PAIRS for m in months]
results={}
with cf.ThreadPoolExecutor(16) as ex:
    for sym,m,df in ex.map(fetch,tasks):
        results.setdefault(sym,[]).append((m,df))
summary={}
for sym in PAIRS:
    frames=[d for m,d in sorted(results[sym]) if isinstance(d,pd.DataFrame)]
    got=[m for m,d in sorted(results[sym]) if isinstance(d,pd.DataFrame)]
    errs=[(m,d) for m,d in results[sym] if isinstance(d,str)]
    if not frames:
        summary[sym]={"months":0,"note":"no monthly files (pair not listed / delisted before archive)"}; continue
    df=pd.concat(frames,ignore_index=True)
    # normalise timestamps (us in 2025+ spot files, ms before)
    for c in ["open_time","close_time"]:
        v=pd.to_numeric(df[c],errors="coerce")
        df[c]=pd.to_datetime(v.where(v<1e15,v//1000),unit="ms",utc=True)
    for c in COLS[2:]:
        if c in df: df[c]=pd.to_numeric(df[c],errors="coerce")
    df=df.drop_duplicates("open_time").sort_values("open_time")
    os.makedirs("data/binance",exist_ok=True); path=f"data/binance/{sym}_1h.parquet"
    df.to_parquet(path,index=False,compression="zstd")
    exp=pd.date_range(df.open_time.min(),df.open_time.max(),freq="h")
    summary[sym]={"months":len(got),"first_month":got[0],"last_month":got[-1],"rows":len(df),
      "start":str(df.open_time.min()),"end":str(df.open_time.max()),
      "missing_hours_in_span":int(len(exp)-len(df)),"bytes":os.path.getsize(path),"errors":errs[:3]}
    print(sym,summary[sym])
json.dump(summary,open("data/binance/coverage.json","w"),indent=1,default=str)
