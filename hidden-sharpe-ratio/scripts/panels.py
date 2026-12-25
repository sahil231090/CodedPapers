"""Analogue panels: OSAP deciles / liq-screen ex-micro, JKP factors/terciles.
Full sample 1963-2025 complete-case + rolling T=240 (6-month step).
OSAP returns are raw percent -> subtract French RF; LS column excluded in
primary panel (sensitivity incl. LS in full sample). JKP returns are excess.
"""
import sys, os, zipfile, time
import numpy as np, pandas as pd
sys.path.insert(0, 'scripts')
from estimator import HiddenSharpe

def french_rf():
    with zipfile.ZipFile('work/ff.zip') as f:
        txt = f.read(f.namelist()[0]).decode(errors='ignore').splitlines()
    rows = []
    for ln in txt:
        p = [x.strip() for x in ln.split(',')]
        if len(p) == 5 and p[0].isdigit() and len(p[0]) == 6:
            rows.append((pd.Period(p[0], freq='M').to_timestamp('M'), float(p[4]) / 100))
    return pd.Series(dict(rows)).sort_index()

def load_zip(z):
    with zipfile.ZipFile('work/' + z) as f:
        return pd.read_csv(f.open(f.namelist()[0]), parse_dates=['date'])

def build_panels():
    rf = french_rf()
    panels = {}
    fac = load_zip('jkp_usa_factors_ew.zip')
    panels['JKP factors (153 LS)'] = fac.pivot_table(index='date', columns='name', values='ret')
    por = load_zip('jkp_usa_portfolios_ew.zip')
    panels['JKP terciles'] = por.pivot_table(index='date', columns=['name', 'pf'], values='ret')
    for nm, f in [('OSAP deciles', 'osap_deciles_ew.parquet'),
                  ('OSAP deciles incl LS', 'osap_deciles_ew.parquet'),
                  ('OSAP liq20 ex-micro', 'osap_liq20.parquet')]:
        df = pd.read_parquet('work/' + f); df['date'] = pd.to_datetime(df['date'])
        if 'incl LS' not in nm:
            df = df[df.port != 'LS']
        piv = df.pivot_table(index='date', columns=['signalname', 'port'], values='ret') / 100
        piv.index = pd.PeriodIndex(piv.index, freq='M').to_timestamp('M')
        piv = piv.sub(rf.reindex(piv.index), axis=0)   # excess returns
        panels[nm] = piv
    # month-end alignment
    for nm in panels:
        panels[nm].index = pd.PeriodIndex(panels[nm].index, freq='M').to_timestamp('M')
        panels[nm] = panels[nm].sort_index()
    return panels

def run_one(R):
    hs = HiddenSharpe(R); comb = hs.combined()
    comb['clipped_any'] = bool(hs.grid.clipped.any())
    comb['LB_z_ann'] = [float(np.sqrt(12 * max(v, 0))) for v in hs.grid.LB.values]
    comb['B0'] = hs.grid.B0.tolist(); comb['B1'] = hs.grid.B1.tolist()
    return comb

if __name__ == '__main__':
    panels = build_panels()
    os.makedirs('results', exist_ok=True); os.makedirs('cache', exist_ok=True)
    for nm, piv in panels.items():
        piv.to_parquet(f"cache/panel_{nm.replace(' ', '_').replace('(', '').replace(')', '')}.parquet")
        print(nm, piv.shape, piv.index.min().date(), piv.index.max().date(), flush=True)
    rows = []
    for nm, piv in panels.items():
        sub = piv.loc['1963-01-01':'2025-12-31'].dropna(axis=1)
        r = run_one(sub.values); r.update(panel=nm, sample='1963-2025 full')
        rows.append(r)
        print(f"[{time.strftime('%H:%M:%S')}] {nm} full P={r['P']} c={r['c']:.2f} "
              f"LB={r['LB_ann']:.2f} UB={r['UB_ann']:.2f} CI=[{r['L_ann']:.2f},{r['U_ann']:.2f}] corner={r['corner']}", flush=True)
        sub2 = piv.iloc[-240:].dropna(axis=1)
        r = run_one(sub2.values); r.update(panel=nm, sample='last 240m')
        rows.append(r)
        print(f"  last240 P={r['P']} c={r['c']:.2f} LB={r['LB_ann']:.2f} UB={r['UB_ann']:.2f} "
              f"CI=[{r['L_ann']:.2f},{r['U_ann']:.2f}] corner={r['corner']}", flush=True)
    pd.DataFrame(rows).to_json('results/panels_full.json', orient='records', indent=1)
    pd.DataFrame(rows).drop(columns=['LB_z_ann', 'B0', 'B1']).to_csv('results/panels_full.csv', index=False)

    # rolling T=240, 6-month step, complete-case within window
    roll = []
    for nm, piv in panels.items():
        if 'incl LS' in nm:
            continue
        idx = piv.loc['1963-01-01':'2025-12-31'].index
        for end in range(240, len(idx) + 1, 6):
            win = piv.loc[idx[end-240:end]].dropna(axis=1)
            if win.shape[1] < 50:
                continue
            r = run_one(win.values)
            r.update(panel=nm, end_date=str(idx[end-1].date()))
            roll.append(r)
        print(f"[{time.strftime('%H:%M:%S')}] rolling {nm} done", flush=True)
    rdf = pd.DataFrame(roll)
    rdf.to_json('results/panels_rolling.json', orient='records', indent=1)
    rdf.drop(columns=['LB_z_ann', 'B0', 'B1']).to_csv('results/panels_rolling.csv', index=False)
    print(rdf.groupby('panel')[['P', 'LB_ann', 'UB_ann', 'L_ann', 'U_ann', 'corner']].agg(['min', 'median', 'max']).round(2).to_string())
    print('PANELS DONE')
