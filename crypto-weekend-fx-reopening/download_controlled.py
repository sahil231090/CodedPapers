"""Download controlled-economy benchmarks (all free public APIs): NBU official
USD/UAH, BCRA A3500, Bank of Russia official, MOEX USD000UTSTOM hourly/daily,
tgju Tehran dollar, Nobitex BTC-IRT daily. Writes data/controlled/*.{parquet,csv}.
Note: NBU weighted cash rate is parsed separately from bank.gov.ua AER_CASH.xls."""
import urllib.request, json, time, os, re
import pandas as pd, xml.etree.ElementTree as ET
OUT='data/controlled'; os.makedirs(OUT,exist_ok=True)
def get(url,timeout=60):
    for i in range(6):
        try:
            req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 (research replication)'})
            with urllib.request.urlopen(req,timeout=timeout) as r: return r.read()
        except Exception as e:
            if i==5: raise
            time.sleep(2*(i+1))
def save(df,name):
    df.to_parquet(f'{OUT}/{name}.parquet',compression='zstd',index=False)
    df.to_csv(f'{OUT}/{name}.csv',index=False)
    print(name,len(df),df.iloc[:,0].min(),df.iloc[:,0].max())
# NBU official
rows=[]
for y in range(2018,2027):
    u=f'https://bank.gov.ua/NBU_Exchange/exchange_site?start={y}0101&end={y}1231&valcode=usd&sort=exchangedate&order=asc&json'
    rows+=json.loads(get(u)); time.sleep(.2)
df=pd.DataFrame(rows); df['date']=pd.to_datetime(df.exchangedate,format='%d.%m.%Y'); df['calcdate']=pd.to_datetime(df.calcdate,format='%d.%m.%Y',errors='coerce')
save(df[['date','calcdate','cc','rate','rate_per_unit']].sort_values('date'),'nbu_official_usduah')
# BCRA REF A3500
rows=[]
for y in range(2018,2027):
    u=f'https://api.bcra.gob.ar/estadisticascambiarias/v1.0/Cotizaciones/REF?fechadesde={y}-01-01&fechahasta={y}-12-21&limit=1000'
    d=json.loads(get(u))
    for r in d['results']:
        for det in r['detalle']: rows.append({'date':r['fecha'],'rate':det['tipoCotizacion']})
    time.sleep(.2)
df=pd.DataFrame(rows); df['date']=pd.to_datetime(df.date); save(df.drop_duplicates('date').sort_values('date'),'bcra_a3500_usdars')
# CBR official
rows=[]
for y in range(2018,2027):
    u=f'https://www.cbr.ru/scripts/XML_dynamic.asp?date_req1=01/01/{y}&date_req2=31/12/{y}&VAL_NM_RQ=R01235'
    root=ET.fromstring(get(u))
    for rec in root.findall('Record'):
        rows.append({'date':pd.to_datetime(rec.get('Date'),format='%d.%m.%Y'),'rate':float(rec.findtext('VunitRate').replace(',','.'))})
    time.sleep(.2)
save(pd.DataFrame(rows).sort_values('date'),'cbr_official_usdrub')
# MOEX hourly + daily via http ISS
for interval,name in [(60,'moex_usd000utstom_1h'),(24,'moex_usd000utstom_1d')]:
    rows=[]
    for y in range(2018,2027):
        start=0
        while True:
            u=f'http://iss.moex.com/iss/engines/currency/markets/selt/boards/CETS/securities/USD000UTSTOM/candles.json?interval={interval}&from={y}-01-01&till={y}-12-31&start={start}'
            d=json.loads(get(u)); c=d['candles']; data=c['data']
            if not data: break
            rows+=[dict(zip(c['columns'],r)) for r in data]; start+=len(data)
            if len(data)<500: break
            time.sleep(.1)
        print(name,y,len(rows))
    df=pd.DataFrame(rows).drop_duplicates('begin').sort_values('begin'); df['begin']=pd.to_datetime(df['begin']); df['end']=pd.to_datetime(df['end'])
    save(df,name)
# tgju
d=json.loads(get('https://api.tgju.org/v1/market/indicator/summary-table-data/price_dollar_rl'))
def num(s): return float(re.sub(r'[^0-9.]','',str(s))) if re.search(r'\d',str(s)) else None
rows=[{'date':r[6].replace('/','-'),'jalali':r[7],'open':num(r[0]),'low':num(r[1]),'high':num(r[2]),'close':num(r[3])} for r in d['data']]
df=pd.DataFrame(rows); df['date']=pd.to_datetime(df.date); save(df[df.date>='2018-01-01'].sort_values('date'),'tgju_tehran_dollar_irr')
# Nobitex daily chunked yearly
rows=[]
for y in range(2018,2027):
    import datetime as dt
    a=int(dt.datetime(y,1,1,tzinfo=dt.timezone.utc).timestamp()); b=int(dt.datetime(y+1,1,1,tzinfo=dt.timezone.utc).timestamp())
    u=f'https://apiv2.nobitex.ir/market/udf/history?symbol=BTCIRT&resolution=D&from={a}&to={b}'
    try:
        d=json.loads(get(u)); print('nobitex',y,d.get('s'),len(d.get('t',[])))
        if d.get('s')=='ok':
            for i,t in enumerate(d['t']): rows.append({'timestamp_utc':pd.to_datetime(t,unit='s',utc=True),'open':d['o'][i],'high':d['h'][i],'low':d['l'][i],'close':d['c'][i],'volume':d['v'][i]})
    except Exception as e: print('nobitex err',y,e)
    time.sleep(.3)
df=pd.DataFrame(rows).drop_duplicates('timestamp_utc').sort_values('timestamp_utc'); save(df,'nobitex_btcirt_daily')
