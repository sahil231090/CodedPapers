#!/usr/bin/env python3
"""Corporate actions parsing + adjusted NSE/BSE panels (price-return & total-return)."""
import json, re, glob, gc
from pathlib import Path
import numpy as np, pandas as pd
ROOT=Path(__file__).parent; DATA=ROOT/'data'
OUT=DATA/'adjusted'; OUT.mkdir(parents=True,exist_ok=True)

# ---------- parse NSE corp actions ----------
def parse_subject(s, fv):
    s_low=s.lower(); ev=[]
    # bonus ratio (avoid debenture/crps bonus)
    if 'bonus' in s_low and not re.search(r'bonus\s*(deb|crps|ncrps|preference)',s_low):
        m=re.search(r'bonus[^0-9]*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)',s_low)
        if m: a,b=float(m.group(1)),float(m.group(2)); ev.append(('bonus',(a+b)/b,None))
        else: ev.append(('bonus_unparsed',None,None))
    # split / consolidation FV x to y
    if 'split' in s_low or 'consolidation' in s_low or 'sub-division' in s_low or 'sub division' in s_low:
        m=re.search(r'(?:from\s*)?(?:rs\.?|re\.?)\s*([\d\.]+)[^0-9]*to\s*(?:rs\.?|re\.?)\s*([\d\.]+)',s_low)
        if m and float(m.group(2))>0: ev.append(('split',float(m.group(1))/float(m.group(2)),None))
        else: ev.append(('split_unparsed',None,None))
    # rights
    if 'rights' in s_low:
        m=re.search(r'rights[^0-9]*(\d+(?:\.\d+)?)\s*(?:eq|equity)?\s*:\s*(\d+(?:\.\d+)?)',s_low)
        prem=re.search(r'@\s*(?:premium|prem\.?)?\s*(?:rs\.?|re\.?)\s*([\d,]+(?:\.\d+)?)',s_low)
        if m:
            a,b=float(m.group(1)),float(m.group(2))
            price=(float(prem.group(1).replace(',',''))+ (fv or 0)) if prem else (fv or 0)  # prem is premium over FV; at par if absent
            ev.append(('rights',None,(a,b,price)))
        else: ev.append(('rights_unparsed',None,None))
    # dividend: Rs amount(s) or %
    div=0.0
    if 'dividend' in s_low or re.search(r'\bdiv\b|intdiv|int div',s_low):
        # percent of face value
        for m in re.finditer(r'(?:dividend|div)[^0-9%]{0,12}(\d+(?:\.\d+)?)\s*%',s_low):
            if fv: div+=float(m.group(1))/100*fv
        if div==0:
            for m in re.finditer(r'(?:dividend|div)[^0-9]{0,15}(?:rs\.?|re\.?)\s*([\d,]+(?:\.\d+)?)',s_low):
                div+=float(m.group(1).replace(',',''))
        if div>0: ev.append(('dividend',None,div))
        else: ev.append(('dividend_unparsed',None,None))
    if re.search(r'demerger|scheme|amalgamation|capital reduction|arrangement',s_low) and not ev:
        ev.append(('scheme',None,None))
    elif re.search(r'demerger',s_low):
        ev.append(('scheme',None,None))
    return ev

rows=[]
for f in sorted(glob.glob(str(DATA/'corp_actions'/'*.json'))):
    for r in json.loads(Path(f).read_bytes()):
        if r.get('series') not in ('EQ','BE','BZ','SM','ST'): continue
        try: fv=float(r['faceVal'])
        except: fv=None
        ex=pd.to_datetime(r['exDate'],format='%d-%b-%Y',errors='coerce')
        if pd.isna(ex): continue
        for typ,factor,extra in parse_subject(r['subject'],fv):
            rows.append(dict(source='nse_api',ex_date=ex,symbol=r['symbol'],isin=r.get('isin'),
                series=r.get('series'),type=typ,factor=factor,extra=str(extra) if extra else None,
                dividend=extra if typ=='dividend' else np.nan,subject=r['subject'],company=r.get('comp')))
nse_ca=pd.DataFrame(rows)
# dedupe exact
nse_ca=nse_ca.drop_duplicates(subset=['ex_date','symbol','type','factor','dividend','subject'])
print('NSE CA parsed',len(nse_ca)); print(nse_ca.type.value_counts().to_dict())

# ---------- BSE corp actions from public API downloads (if present) ----------
# download_corp_actions.py fetches api.bseindia.com DefaultData monthly; Akamai
# blocks some datacenter IPs, in which case BSE adjustment falls back to NSE
# events mapped by ISIN + discontinuity inference (flagged in panel).
brows=[]
for f in sorted(glob.glob(str(DATA/'corp_actions'/'bse'/'*.json'))):
    try: recs=json.loads(Path(f).read_bytes())
    except: continue
    if isinstance(recs,dict): recs=recs.get('Table',[])
    for r in recs:
        subj=str(r.get('purpose') or r.get('Purpose') or '')
        ex=pd.to_datetime(r.get('Ex_date') or r.get('ex_date'),errors='coerce')
        if pd.isna(ex): continue
        for typ,factor,extra in parse_subject(subj,None):
            brows.append(dict(source='bse_api',ex_date=ex,symbol=r.get('short_name'),isin=r.get('isin'),
                bse_code=pd.to_numeric(r.get('scrip_code'),errors='coerce'),type=typ,factor=factor,
                dividend=extra if typ=='dividend' else np.nan,extra=str(extra) if extra else None,
                subject=subj,company=r.get('long_name')))
bse_ca=pd.DataFrame(brows,columns=['source','ex_date','symbol','isin','bse_code','type','factor','dividend','extra','subject','company'])
print('BSE API CA',len(bse_ca))
ca=pd.concat([nse_ca.drop(columns=['series'],errors='ignore'),bse_ca],ignore_index=True)
ca.to_parquet(DATA/'corp_actions_parsed.parquet',index=False)

# ---------- security master ----------
# symbol rename chains (NSE)
sc=pd.read_csv(DATA/'corp_actions'/'symbolchange.csv'); sc.columns=[c.strip() for c in sc.columns]
parent={}
def find(x):
    parent.setdefault(x,x)
    while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
    return x
def union(a,b):
    ra,rb=find(a),find(b)
    if ra!=rb: parent[rb]=ra
# validated below after symbol spells scanned (reuse-safe)
# canonical = member with latest appearance handled later; root as id initially
def canon(sym): return find(str(sym).strip())


# ---------- maps from public bhavcopy itself ----------
def scan(exchange,cols,years):
    return pd.concat([pd.read_parquet(DATA/'parquet'/f'{exchange}_{y}.parquet',columns=cols) for y in years],ignore_index=True)
_n=scan('nse',['symbol','isin','series'],range(2012,2027)); _n=_n[_n.series.isin(['EQ','BE','BZ'])].dropna(subset=['isin'])
sym_isin=_n.groupby('symbol')['isin'].agg(lambda s:s.mode().iloc[0]).to_dict()
isin_sym=_n.groupby('isin')['symbol'].agg(lambda s:s.mode().iloc[0]).to_dict(); del _n
_b=scan('bse',['symbol','isin','bse_code'],range(2024,2027)).dropna(subset=['isin'])
bse_to_isin=_b.groupby('bse_code')['isin'].first().to_dict()
isin_to_bse=_b.groupby('isin')['bse_code'].first().to_dict()
bse_sym2code=_b.groupby('symbol')['bse_code'].first().to_dict(); del _b; gc.collect()
print('maps sym_isin',len(sym_isin),'isin_to_bse',len(isin_to_bse))
_sp=scan('nse',['symbol','isin','series','date'],range(2006,2027)); _sp=_sp[_sp.series.isin(['EQ','BE','BZ'])]
spell=_sp.groupby('symbol').agg(dmin=('date','min'),dmax=('date','max'))
spell_isin=_sp.dropna(subset=['isin']).groupby('symbol')['isin'].agg(set).to_dict(); del _sp
n_edge=0
for _,r in sc.iterrows():
    o,n=str(r['OLD SYMBOL']).strip(),str(r['NEW SYMBOL']).strip()
    if o not in spell.index or n not in spell.index: continue
    if spell.loc[o,'dmax']<=spell.loc[n,'dmin']+pd.Timedelta(days=30):
        io,inn=spell_isin.get(o,set()),spell_isin.get(n,set())
        if not io or not inn or io&inn: union(o,n); n_edge+=1
print('validated rename edges',n_edge,'of',len(sc))

def load(exchange,series_keep):
    dfs=[]
    for y in range(2006,2027):
        d=pd.read_parquet(DATA/'parquet'/f'{exchange}_{y}.parquet',columns=['date','exchange','symbol','isin','bse_code','series','open','high','low','close','prevclose','volume','turnover','trades'])
        d=d[d['series'].isin(series_keep)].copy(); d['date']=pd.to_datetime(d['date']).astype('datetime64[ns]')
        for c in ['symbol','series','exchange']: d[c]=d[c].astype('category')
        dfs.append(d)
    df=pd.concat(dfs,ignore_index=True); del dfs
    return df[df.close>0]

def events_for(exchange):
    ev=ca.copy()
    if exchange=='nse':
        ev['security_id']=ev['symbol'].fillna(ev['isin'].map(isin_sym)).map(lambda s: canon(s) if isinstance(s,str) else None)
        ev=ev.sort_values('source').drop_duplicates(subset=['security_id','ex_date','type','factor','dividend'],keep='first')
    else:
        if 'bse_code' not in ev: ev['bse_code']=np.nan
        ev['bse_code']=ev['bse_code'].fillna(ev['isin'].map(isin_to_bse)).fillna(ev['symbol'].map(bse_sym2code))
        ev=ev.dropna(subset=['bse_code']); ev['security_id']=ev['bse_code'].astype(int).astype(str)
        ev=ev.sort_values('source',ascending=False).drop_duplicates(subset=['security_id','ex_date','type','factor','dividend'],keep='first')
    return ev.dropna(subset=['security_id','ex_date'])

def build(df,ev,exchange):
    df=df.sort_values(['security_id','date']).reset_index(drop=True)
    codes,uniques=pd.factorize(df['security_id'])
    df['_code']=codes
    df['prev_close_row']=df.groupby('_code')['close'].shift(1)
    df['prev_date']=df.groupby('_code')['date'].shift(1)
    med=df.assign(r=df.close/df.prev_close_row-1).groupby('date')['r'].median()
    df['mkt_med']=df['date'].map(med)
    # per-security row slices (sorted)
    bounds=np.searchsorted(codes,np.arange(len(uniques)+1))
    sec_index={sid:i for i,sid in enumerate(uniques)}
    dates=df['date'].values; closes=df['close'].values; prevc=df['prev_close_row'].values
    mkt=df['mkt_med'].values
    event_factor=np.ones(len(df)); dividend=np.zeros(len(df)); flags={}
    unresolved=[]
    for _,e in ev.iterrows():
        sid,ex,typ=e.security_id,e.ex_date,e.type
        ci=sec_index.get(sid)
        if ci is None:
            if typ in ('bonus','split','rights','scheme'): unresolved.append((sid,str(ex.date()),typ,'security not in panel'))
            continue
        lo,hi=bounds[ci],bounds[ci+1]
        pos=lo+np.searchsorted(dates[lo:hi],np.datetime64(ex))
        if pos>=hi or dates[pos]>np.datetime64(ex+pd.Timedelta(days=10)):
            if typ in ('bonus','split','rights','scheme'): unresolved.append((sid,str(ex.date()),typ,'no trading row within 10d'))
            continue
        f=None; pc=prevc[pos]
        if typ in ('bonus','split') and pd.notna(e.factor) and e.factor>0: f=float(e.factor)
        elif typ=='rights' and e.extra:
            try:
                a,b,price=eval(e.extra)
                if np.isfinite(pc) and pc>0:
                    terp=(pc*b+price*a)/(a+b); f=pc/terp if terp>0 else None
            except: pass
            if f is None: unresolved.append((sid,str(ex.date()),typ,'rights no prevclose/parse'))
        elif typ=='scheme':
            if np.isfinite(pc) and pc>0:
                raw=closes[pos]/pc-1
                if raw<-0.25 or raw>0.6:
                    f=pc*(1+(mkt[pos] if np.isfinite(mkt[pos]) else 0))/closes[pos]
                    flags.setdefault(pos,[]).append('scheme_jump_factor')
                else: unresolved.append((sid,str(ex.date()),typ,f'scheme no large jump raw={raw:.2%}'))
            else: unresolved.append((sid,str(ex.date()),typ,'scheme no prevclose'))
        elif typ.endswith('unparsed'):
            unresolved.append((sid,str(ex.date()),typ,'unparsed subject'))
        if f and f>0 and abs(f-1)>1e-9:
            event_factor[pos]*=f; flags.setdefault(pos,[]).append(typ)
        if typ=='dividend' and pd.notna(e.dividend): dividend[pos]+=float(e.dividend)
    df['event_factor']=event_factor; df['dividend']=dividend
    df['gap_days']=(df.date-df.prev_date).dt.days
    cand=np.array([1.25,1.5,2,2.5,3,4,5,6,10,20])
    raw=df.close/df.prev_close_row
    ratio=(1+df.mkt_med.fillna(0))/raw
    mask=(df.event_factor==1)&(df.gap_days<=4)&(df.turnover>0)&(raw<0.72)&(df.prev_close_row>5)
    inferred=0
    for i in np.where(mask)[0]:
        r=ratio.iloc[i]; j=np.argmin(abs(cand-r)/cand)
        if abs(cand[j]-r)/cand[j]<0.04:
            event_factor[i]=cand[j]; flags.setdefault(i,[]).append('inferred_discontinuity'); inferred+=1
    df['event_factor']=event_factor
    print(exchange,'inferred discontinuity factors',inferred)
    ca_flag=np.full(len(df),'',dtype=object)
    for pos,fl in flags.items(): ca_flag[pos]=';'.join(fl)
    df['ca_flag']=ca_flag
    df['ret_price']=df.close*df.event_factor/df.prev_close_row-1
    df['ret_total']=(df.close*df.event_factor+df.dividend)/df.prev_close_row-1
    df.loc[df.prev_close_row.isna(),['ret_price','ret_total']]=np.nan
    df['cum_event']=df.groupby('_code')['event_factor'].cumprod()
    total=df.groupby('_code')['cum_event'].transform('last')
    df['adj_factor']=df.cum_event/total
    df['adj_close']=df.close*df.adj_factor
    df['tr_gross']=1+df.ret_total.fillna(0)
    df['tr_index']=df.groupby('_code')['tr_gross'].cumprod()
    first_adj=df.groupby('_code')['adj_close'].transform('first')
    first_tr=df.groupby('_code')['tr_index'].transform('first')
    df['adj_close_total']=first_adj*df.tr_index/first_tr
    cols=['date','exchange','security_id','symbol','isin','bse_code','series','open','high','low','close','prevclose','volume','turnover','trades','event_factor','dividend','ca_flag','adj_factor','adj_close','adj_close_total','ret_price','ret_total','gap_days']
    return df.drop(columns=['isin']).rename(columns={'isin_filled':'isin'})[cols],unresolved

for exchange,series in [('nse',['EQ','BE','BZ']),('bse',['A','B','S','T','TS','X','XT','Z','M','MT','MS'])]:
    if exchange=='bse':
        # stream years into 8 chunk files by bse_code to bound memory
        import pyarrow.parquet as pq, pyarrow as pa
        writers={}
        for y in range(2006,2027):
            d=pd.read_parquet(DATA/'parquet'/f'bse_{y}.parquet',columns=['date','exchange','symbol','isin','bse_code','series','open','high','low','close','prevclose','volume','turnover','trades'])
            d=d[d['series'].isin(series)&(d.close>0)].copy(); d['date']=pd.to_datetime(d['date']).astype('datetime64[ns]')
            d['security_id']=d['bse_code'].astype('Int64').astype(str)
            d['isin_filled']=d['isin'].fillna(d['bse_code'].map(bse_to_isin))
            d['_chunk']=(d['bse_code'].fillna(0).astype(int)%8)
            for c,g in d.groupby('_chunk'):
                t=pa.Table.from_pandas(g.drop(columns=['_chunk']),preserve_index=False)
                if c not in writers: writers[c]=pq.ParquetWriter(DATA/f'bse_raw_chunk{c}.parquet',t.schema,compression='zstd')
                writers[c].write_table(t)
            del d
        for w in writers.values(): w.close()
        df=None
    else:
        df=load(exchange,series)
    if exchange=='nse':
        df['security_id']=df['symbol'].astype(str).map(canon)
        df['isin_filled']=df['isin'].fillna(df['symbol'].astype(str).map(sym_isin))
    elif df is not None:
        df['security_id']=df['bse_code'].astype('Int64').astype(str)
        df['isin_filled']=df['isin'].fillna(df['bse_code'].map(bse_to_isin))
    ev=events_for(exchange)
    print(exchange,'rows',len(df) if df is not None else 'chunked','events',len(ev),ev.type.value_counts().to_dict(),flush=True)
    ev.to_parquet(DATA/f'corp_actions_{exchange}_assigned.parquet',index=False)
    # chunk by security to bound memory
    if df is not None:
        secs=df['security_id'].unique(); chunk_of={s:i%8 for i,s in enumerate(secs)}
        df['_chunk']=df['security_id'].map(chunk_of)
    parts=[]; unres_all=[]
    for c in range(8):
        sub=pd.read_parquet(DATA/f'bse_raw_chunk{c}.parquet') if df is None else df[df._chunk==c].drop(columns=['_chunk'])
        evc=ev[ev.security_id.isin(set(sub.security_id.unique()))]
        panel,unres=build(sub,evc,exchange); unres_all+=unres
        p=DATA/f'{exchange}_panel_part{c}.parquet'; panel.to_parquet(p,index=False); parts.append(p)
        print(exchange,'chunk',c,len(panel),flush=True); del sub,panel; gc.collect()
    del df,ev; gc.collect()
    pd.DataFrame(unres_all,columns=['security_id','ex_date','type','reason']).to_csv(DATA/f'unresolved_{exchange}.csv',index=False)
    # yearly merge + validation streaming parts
    import pyarrow.parquet as pq, pyarrow as pa
    writers={}
    stats=[]
    for p in parts:
        panel=pd.read_parquet(p)
        v=panel[panel.gap_days<=4]
        stats.append((len(panel),panel.security_id.nunique(),int((v.ret_price.abs()>0.25).sum()),int((v.ret_price.abs()>0.5).sum())))
        top=v.reindex(v.ret_price.abs().sort_values(ascending=False).index).head(30)
        top[['date','security_id','symbol','close','event_factor','ca_flag','ret_price','turnover']].to_csv(DATA/f'top_abs_returns_{exchange}_part.csv',mode='a',header=not (DATA/f'top_abs_returns_{exchange}_part.csv').exists(),index=False)
        for y,g in panel.groupby(panel.date.dt.year):
            t=pa.Table.from_pandas(g,preserve_index=False)
            if y not in writers: writers[y]=pq.ParquetWriter(OUT/f'{exchange}_adj_{y}.parquet',t.schema,compression='zstd')
            writers[y].write_table(t)
        del panel; gc.collect()
    for w in writers.values(): w.close()
    print(exchange,'panel rows',sum(s[0] for s in stats),'securities',sum(s[1] for s in stats),
          '|ret|>25%',sum(s[2] for s in stats),'|ret|>50%',sum(s[3] for s in stats),'unresolved',len(unres_all),flush=True)
print('done')
