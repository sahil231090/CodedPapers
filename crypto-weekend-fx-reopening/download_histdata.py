"""Download HistData.com 1-minute FX bid bars (free; pip install histdata).
Writes data/histdata/<PAIR>_M1.parquet with datetime_utc = fixed EST + 5h."""
import os, zipfile, io, json, pandas as pd
from histdata import download_hist_data as dl
from histdata.api import Platform as P, TimeFrame as TF
os.makedirs("data/histdata",exist_ok=True); os.chdir("data/histdata")
PAIRS="eurusd gbpusd audusd usdjpy usdmxn usdzar usdpln usdtry".split()
summary={}
for pair in PAIRS:
    frames=[]; files=[]
    for year in range(2019,2026):
        try:
            f=dl(year=str(year),month=None,pair=pair,platform=P.GENERIC_ASCII,time_frame=TF.ONE_MINUTE,output_directory='.')
            files.append(f)
        except Exception as e: print(pair,year,"FAIL",e)
    for month in range(1,12):  # 2026 Jan-Nov
        try:
            f=dl(year='2026',month=str(month),pair=pair,platform=P.GENERIC_ASCII,time_frame=TF.ONE_MINUTE,output_directory='.')
            files.append(f)
        except Exception as e: print(pair,2026,month,"FAIL",e)
    for f in files:
        if not f or not os.path.exists(f): continue
        z=zipfile.ZipFile(f); csv=[n for n in z.namelist() if n.endswith('.csv')][0]
        df=pd.read_csv(io.BytesIO(z.read(csv)),sep=';',header=None,names=['datetime_est','open','high','low','close','volume'])
        frames.append(df)
    if not frames: summary[pair]={"error":"no files"}; continue
    df=pd.concat(frames).drop_duplicates('datetime_est').sort_values('datetime_est')
    df['datetime_utc']=pd.to_datetime(df.datetime_est,format='%Y%m%d %H%M%S')+pd.Timedelta(hours=5)
    df['datetime_utc']=df['datetime_utc'].dt.tz_localize('UTC')
    out=f"{pair.upper()}_M1.parquet"; df.to_parquet(out,index=False,compression='zstd')
    summary[pair]={"files":len(files),"rows":len(df),"start_utc":str(df.datetime_utc.min()),"end_utc":str(df.datetime_utc.max()),"parquet_bytes":os.path.getsize(out)}
    print(pair,summary[pair],flush=True)
json.dump(summary,open('coverage.json','w'),indent=1)
