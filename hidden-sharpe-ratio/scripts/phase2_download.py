"""Download JKP size-group factor files (153 factors x mega/large/small/micro),
cached per file; progress logged. Public source: data.jkpfactors.com CC BY-NC."""
import os, json, time, zipfile, io
import urllib.request
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE)
SIZES = ['mega', 'large', 'small', 'micro']
avail = json.load(open('work/jkp_availability.json'))
factors = avail['factor_sizes']['usa']
print(f"{time.strftime('%H:%M:%S')} factors={len(factors)}", flush=True)
os.makedirs('cache/jkp_size', exist_ok=True)
for size in SIZES:
    out = f'cache/panel_JKP_size_{size}.parquet'
    if os.path.exists(out):
        print('cached', out, flush=True); continue
    frames = []
    for i, f in enumerate(factors):
        fn = f'cache/jkp_size/{size}_{f}.csv'
        if not os.path.exists(fn):
            url = f'https://data.jkpfactors.com/public/factor/%5Busa%5D_%5B{f}%5D_%5B{size}%5D.zip'
            try:
                data = urllib.request.urlopen(url, timeout=30).read()
                z = zipfile.ZipFile(io.BytesIO(data))
                df = pd.read_csv(z.open(z.namelist()[0]))
            except Exception as e:
                print('FAIL', size, f, e, flush=True); continue
            df.to_csv(fn, index=False)
        else:
            df = pd.read_csv(fn)
        frames.append(df)
        if i % 25 == 0:
            print(f"{time.strftime('%H:%M:%S')} {size} {i}/{len(factors)}", flush=True)
    all_df = pd.concat(frames, ignore_index=True)
    piv = all_df.pivot_table(index='date', columns='name', values='ret')
    piv.index = pd.PeriodIndex(pd.to_datetime(piv.index), freq='M').to_timestamp('M')
    piv = piv.sort_index()
    piv.to_parquet(out)
    print('saved', out, piv.shape, flush=True)
print('DOWNLOAD DONE')
