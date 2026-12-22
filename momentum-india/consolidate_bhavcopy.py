#!/usr/bin/env python3
"""Consolidate raw bhavcopy zips to yearly parquet, normalised columns."""
import glob, io, os, re, sys, zipfile
import pandas as pd

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
RAW = os.path.join(BASE, 'bhavcopy_raw')
OUT = os.path.join(BASE, 'parquet')
os.makedirs(OUT, exist_ok=True)

# normalised -> possible source names (upper)
MAP = {
 'symbol': ['SYMBOL','TckrSymb','SC_NAME'],
 'isin': ['ISIN'],
 'bse_code': ['SC_CODE','FinInstrmId'],
 'series': ['SERIES','SctySrs','SC_GROUP'],
 'open': ['OPEN','OpnPric'], 'high': ['HIGH','HghPric'], 'low': ['LOW','LwPric'],
 'close': ['CLOSE','ClsPric'], 'last': ['LAST','LastPric'],
 'prevclose': ['PREVCLOSE','PrvsClsgPric'],
 'volume': ['TOTTRDQTY','NO_OF_SHRS','TtlTradgVol'],
 'turnover': ['TOTTRDVAL','NET_TURNOV','TtlTrfVal'],
 'trades': ['TOTALTRADES','NO_TRADES','TtlNbOfTxsExctd'],
 'date_src': ['TIMESTAMP','TradDt','DATE'],
}
NUM = ['open','high','low','close','last','prevclose','volume','turnover','trades']

def date_from_name(p):
    n = os.path.basename(p)
    m = re.search(r'(\d{2})([A-Z]{3})(\d{4})', n)  # NSE legacy cm01AUG2006
    if m: return pd.to_datetime(''.join(m.groups()), format='%d%b%Y')
    m = re.search(r'(\d{8})', n)  # UDiFF YYYYMMDD
    if m: return pd.to_datetime(m.group(1), format='%Y%m%d')
    m = re.search(r'EQ(\d{2})(\d{2})(\d{2})', n, re.I)  # BSE EQDDMMYY
    if m:
        d, mo, y = m.groups(); return pd.Timestamp(2000+int(y), int(mo), int(d))
    return pd.NaT

def parse(p, exch):
    with zipfile.ZipFile(p) as z:
        names = [n for n in z.namelist() if n.lower().endswith('.csv')]
        if not names: return None
        raw = z.read(names[0])
    try:
        df = pd.read_csv(io.BytesIO(raw), dtype=str, low_memory=False)
    except Exception:
        df = pd.read_csv(io.BytesIO(raw), dtype=str, engine='python', on_bad_lines='skip')
    df.columns = [c.strip() for c in df.columns]
    out = pd.DataFrame(index=df.index)
    for norm, srcs in MAP.items():
        col = next((s for s in srcs if s in df.columns), None)
        out[norm] = df[col] if col else None
    # UDiFF: keep equity segment only if present
    if 'Sgmt' in df.columns:
        out = out[df['Sgmt'].astype(str).str.upper().isin(['CM','EQ','CAPITAL MARKET']) | df['Sgmt'].isna()]
    if 'FinInstrmTp' in df.columns:
        keep = df.loc[out.index, 'FinInstrmTp'].astype(str).str.upper().isin(['STK','EQ','EQUITY','nan','None',''])
        # only filter if it actually distinguishes
        if keep.mean() > 0.3: out = out[keep]
    out['date'] = date_from_name(p)
    out['exchange'] = exch
    for c in NUM: out[c] = pd.to_numeric(out[c], errors='coerce')
    for c in ['symbol','isin','series']:
        out[c] = out[c].astype('string').str.strip()
    out['bse_code'] = pd.to_numeric(out['bse_code'], errors='coerce').astype('Int64') if exch=='bse' else pd.array([pd.NA]*len(out), dtype='Int64')
    return out.drop(columns=['date_src'])

def main():
    summary = []
    for exch in ['nse','bse']:
        for ydir in sorted(glob.glob(os.path.join(RAW, exch, '*'))):
            year = os.path.basename(ydir)
            files = sorted(glob.glob(os.path.join(ydir, '*.[zZ][iI][pP]')))
            if not files: continue
            frames, bad = [], 0
            for f in files:
                try:
                    d = parse(f, exch)
                    if d is not None and len(d): frames.append(d)
                except Exception as e:
                    bad += 1; print('BAD', f, e, flush=True)
            if not frames: continue
            df = pd.concat(frames, ignore_index=True)
            df = df.sort_values(['date','symbol']).reset_index(drop=True)
            cols = ['date','exchange','symbol','isin','bse_code','series','open','high','low','close','last','prevclose','volume','turnover','trades']
            df = df[cols]
            dest = os.path.join(OUT, f'{exch}_{year}.parquet')
            df.to_parquet(dest, compression='zstd', index=False)
            summary.append((exch, year, len(files), bad, len(df), df.date.min(), df.date.max(), df.date.nunique(), os.path.getsize(dest)))
            print(summary[-1], flush=True)
    pd.DataFrame(summary, columns=['exchange','year','files','bad','rows','min_date','max_date','days','bytes']).to_csv(os.path.join(OUT,'consolidation_summary.csv'), index=False)

if __name__ == '__main__':
    main()
