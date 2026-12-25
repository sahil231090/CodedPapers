"""P-matched sensitivity: paper holds P=5,000 fixed; analogue panels grow P
with characteristics/sorts, confounding vintage/nonlinearity with span.
Random column subsamples at matched P isolate per-asset contribution.
Point LB only (no CLT) for draws; progress logged, cached."""
import os, sys, time
import numpy as np, pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE); sys.path.insert(0, 'scripts')
from estimator import HiddenSharpe
def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)
def lb(R):
    hs = HiddenSharpe(np.asarray(R, float))
    return np.sqrt(12*max(hs.LB_pt, 0))
rng = np.random.default_rng(7)
rows = []
# --- nonlinear P-matched, full sample ---
fac = pd.read_parquet('cache/panel_JKP_factors_153_LS.parquet').loc['1963':'2025']
ter = pd.read_parquet('cache/panel_JKP_terciles.parquet').loc['1963':'2025']
chars = sorted(set(fac.dropna(axis=1).columns) & {c[0] for c in ter.dropna(axis=1).columns})
ter_m = ter[[c for c in ter.columns if c[0] in chars]].dropna(axis=1)
incl = pd.read_parquet('cache/panel_OSAP_deciles_incl_LS.parquet').loc['1963':'2025']
sigs = [s for s in sorted({c[0] for c in incl.dropna(axis=1).columns if c[1]=='LS'} &
        {c[0] for c in incl.dropna(axis=1).columns if c[1]!='LS'})
        if sum(1 for c in incl.dropna(axis=1).columns if c[0]==s and c[1]!='LS') >= 10]
dec_m = incl[[c for c in incl.columns if c[0] in sigs and c[1]!='LS']].dropna(axis=1)
for label, piv, P in [('JKP terciles P-matched to LS', ter_m, len(chars)),
                      ('OSAP deciles P-matched to LS', dec_m, len(sigs))]:
    for d in range(50):
        cols = rng.choice(piv.columns, size=P, replace=False)
        rows.append(dict(test='nonlinear_Pmatched', panel=label, year=2025, draw=d, P=P,
                         LB_ann=lb(piv[cols].values)))
    log(label, 'done')
# --- post-2004 P-matched at expanding endpoints ---
sd = pd.read_csv('work/SignalDoc.csv'); osap_year = dict(zip(sd.Acronym, sd.Year))
fd = pd.read_excel('work/factor_details.xlsx')
fd['year'] = fd['cite'].astype(str).str.extract(r'\((\d{4})\)')[0].astype(float)
jkp_year = fd.dropna(subset=['abr_jkp']).groupby('abr_jkp')['year'].min().to_dict()
incl_all = pd.read_parquet('cache/panel_OSAP_deciles_incl_LS.parquet')
ter_all = pd.read_parquet('cache/panel_JKP_terciles.parquet')
for yr in [2010, 2015, 2020, 2025]:
    for label, piv0, ymap, key in [
            ('OSAP deciles realtime P-matched to frozen', incl_all, osap_year, lambda c: c[0]),
            ('JKP terciles realtime P-matched to frozen', ter_all, jkp_year, lambda c: c[0])]:
        sub = piv0.loc['1963':f'{yr}-12-31']
        if 'OSAP' in label:
            sub = sub[[c for c in sub.columns if c[1] != 'LS']]
        frozen = sub[[c for c in sub.columns if ymap.get(key(c), 9999) <= 2004]].dropna(axis=1)
        realtime = sub[[c for c in sub.columns if ymap.get(key(c), 9999) <= yr]].dropna(axis=1)
        P = frozen.shape[1]
        rows.append(dict(test='post2004_frozen', panel=label, year=yr, draw=-1, P=P,
                         LB_ann=lb(frozen.values)))
        for d in range(30):
            cols = rng.choice(realtime.columns, size=P, replace=False)
            rows.append(dict(test='post2004_Pmatched', panel=label, year=yr, draw=d, P=P,
                             LB_ann=lb(realtime[cols].values)))
        log(label, yr, 'P', P, 'realtimeP', realtime.shape[1])
pd.DataFrame(rows).to_csv('results/phase2_matched.csv', index=False)
log('MATCHED DONE')
