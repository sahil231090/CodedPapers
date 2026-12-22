#!/usr/bin/env python3
"""Download NSE corporate actions monthly 2006-2026 + symbol/name/delisted files."""
import json, time, urllib.request, urllib.error
from pathlib import Path
import calendar
BASE=Path(__file__).parent/'data'/'corp_actions'; BASE.mkdir(parents=True,exist_ok=True)
HDR={'User-Agent':'Mozilla/5.0 (X11; Linux x86_64)','Referer':'https://www.nseindia.com/companies-listing/corporate-filings-actions','Accept':'application/json'}
def get(url,tries=4):
    for i in range(tries):
        try:
            req=urllib.request.Request(url,headers=HDR)
            return urllib.request.urlopen(req,timeout=60).read()
        except Exception as e:
            print('retry',url,e); time.sleep(3*(i+1))
    raise RuntimeError(url)
rows=[]
for y in range(2006,2027):
    for m in range(1,13):
        if y==2026 and m>8: break
        f=BASE/f'nse_ca_{y}{m:02d}.json'
        if not f.exists():
            last=calendar.monthrange(y,m)[1]
            url=f'https://www.nseindia.com/api/corporates-corporateActions?index=equities&from_date=01-{m:02d}-{y}&to_date={last}-{m:02d}-{y}'
            d=get(url); f.write_bytes(d); time.sleep(0.5)
        try: n=len(json.loads(f.read_bytes()))
        except Exception: n=-1
        rows.append((y,m,n)); print(y,m,n)
for name,url in [('symbolchange.csv','https://nsearchives.nseindia.com/content/equities/symbolchange.csv'),
 ('namechange.csv','https://nsearchives.nseindia.com/content/equities/namechange.csv'),
 ('delisted.csv','https://nsearchives.nseindia.com/content/equities/delisted.csv')]:
    (BASE/name).write_bytes(get(url)); print(name,(BASE/name).stat().st_size)
print('total rows',sum(n for _,_,n in rows if n>0))

# --- BSE corporate actions (public api.bseindia.com; Akamai may 403 datacenter IPs) ---
try:
    import requests
    sess=requests.Session()
    bh={'User-Agent':'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36',
        'Referer':'https://www.bseindia.com/corporates/corporate_act','Origin':'https://www.bseindia.com','Accept':'application/json, text/plain, */*'}
    bdir=BASE/'bse'; bdir.mkdir(exist_ok=True); fails=0
    for y in range(2006,2027):
        for m in range(1,13):
            if y==2026 and m>8: break
            f=bdir/f'bse_ca_{y}{m:02d}.json'
            if f.exists() and f.stat().st_size>10: continue
            last=calendar.monthrange(y,m)[1]
            url=f'https://api.bseindia.com/BseIndiaAPI/api/DefaultData/w?scripcode=&Fdate={y}{m:02d}01&TDate={y}{m:02d}{last}&Purposecode=&ddlcategorys=E&ddlindustrys=&segment=0&strSearch=S'
            r=sess.get(url,headers=bh,timeout=60)
            if r.status_code==200 and r.content[:1] in b'[{':
                f.write_bytes(r.content); print('bse',y,m,len(r.content))
            else:
                fails+=1; print('bse FAIL',y,m,r.status_code)
                if fails>=5: print('BSE API blocked (Akamai); continuing with NSE events'); raise SystemExit(0)
            time.sleep(0.5)
except SystemExit: raise
except Exception as e:
    print('BSE download skipped:',e)
