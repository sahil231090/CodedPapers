"""Phase 2 Hidden Sharpe analogue: size groups, linear vs sort-nonlinear,
post-2004 characteristics, Z*' decomposition, ridge OOS. Reuses Phase 1
estimator. Analogue framing mandatory (see RESULTS_phase2.md).
Progress-logged; each section cached to results/phase2_*.csv (rerun skips
sections whose cache exists unless FORCE=1)."""
import os, sys, time, json
import numpy as np, pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE); sys.path.insert(0, 'scripts')
from estimator import HiddenSharpe
FORCE = os.environ.get('FORCE') == '1'
def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)

def run(R):
    hs = HiddenSharpe(np.asarray(R, float)); c = hs.combined()
    g = hs.grid.iloc[0]  # smallest z row: paper Z*'(1e-4), a*
    # a_star: amin if not corner else a_corner solving U(a)=L2 (smaller root)
    DJ = g.B0 + g.B1; Z = g.Zstar; L2 = hs.L2; lb = hs.lbar_u
    if hs.corner and not (np.isfinite(g.Umin) and g.Umin > L2):
        A, B, C = L2/lb, DJ - L2, Z*g.B1
        disc = B*B - 4*A*C
        roots = [(-B-np.sqrt(disc))/(2*A), (-B+np.sqrt(disc))/(2*A)] if disc >= 0 else [np.nan]
        cand = [r for r in roots if np.isfinite(r) and 0 < r < lb]
        a_star = min(cand) if cand else np.nan
    else:
        a_star = g.amin
    c.update(Zp=g.Zp, amin_lbar=g.amin_lbar, a_star_lbar=a_star/lb if np.isfinite(a_star) else np.nan,
             eig_gt_amin=int(g.eig_gt_amin),
             eig_gt_astar=int(np.sum(hs.lam > a_star)) if np.isfinite(a_star) else -1,
             ridge_ceiling_ann=c['LB_ann']/np.sqrt(g.Zp) if g.Zp > 0 else np.nan,
             Zp_floor=c['c']/(c['c']-1) if c['c'] > 1 else np.nan,
             clipped_any=bool(hs.grid.clipped.any()))
    return c

def section(name, fn):
    out = f'results/phase2_{name}.csv'
    if os.path.exists(out) and not FORCE:
        log('cached', out); return pd.read_csv(out)
    log('start', name); df = fn(); df.to_csv(out, index=False); log('done', name, df.shape)
    return df

def load(p): return pd.read_parquet(p)
PANELS = {
 'JKP factors': load('cache/panel_JKP_factors_153_LS.parquet'),
 'JKP terciles': load('cache/panel_JKP_terciles.parquet'),
 'OSAP deciles': load('cache/panel_OSAP_deciles.parquet'),
 'OSAP deciles incl LS': load('cache/panel_OSAP_deciles_incl_LS.parquet'),
 'OSAP liq20 ex-micro': load('cache/panel_OSAP_liq20_ex-micro.parquet'),
}
SIZES = ['mega', 'large', 'small', 'micro']
for s in SIZES:
    p = f'cache/panel_JKP_size_{s}.parquet'
    if os.path.exists(p):
        PANELS[f'JKP size {s}'] = load(p)

# ---------- 1. Size groups (matched factor set) ----------
def size_section():
    full = {s: PANELS[f'JKP size {s}'].loc['1963':'2025'] for s in SIZES}
    common = sorted(set.intersection(*[set(df.dropna(axis=1).columns) for df in full.values()]))
    log('size matched factors', len(common))
    rows = []
    for s in SIZES + ['all', 'ex-micro cols']:
        if s in SIZES:
            piv = full[s][common]
        elif s == 'all':
            piv = PANELS['JKP factors'].loc['1963':'2025'][common]
        else:  # mega+large+small columns stacked (span analogue, not a universe)
            piv = pd.concat([full[g][common].add_prefix(g+'_') for g in ['mega','large','small']], axis=1)
        for sample, sub in [('1963-2025 full', piv), ('last 240m', piv.iloc[-240:])]:
            r = run(sub.values); r.update(group=s, sample=sample, matched_factors=len(common))
            rows.append(r); log('size', s, sample, 'P', r['P'], 'LB', round(r['LB_ann'],2))
    # rolling T=240 6m step, matched set fixed
    for s in SIZES:
        piv = PANELS[f'JKP size {s}'].loc['1963':'2025'][common]
        idx = piv.index
        for end in range(240, len(idx)+1, 6):
            win = piv.iloc[end-240:end].dropna(axis=1)
            if win.shape[1] < 50: continue
            r = run(win.values); r.update(group=s, sample='rolling240', end_date=str(idx[end-1].date()))
            rows.append(r)
        log('size rolling done', s)
    return pd.DataFrame(rows)

# ---------- 2. Linear vs sort-nonlinear (matched characteristics) ----------
def matched_panels():
    fac = PANELS['JKP factors'].loc['1963':'2025']; ter = PANELS['JKP terciles'].loc['1963':'2025']
    chars = sorted(set(fac.dropna(axis=1).columns) &
                   {c[0] for c in ter.dropna(axis=1).columns})
    jkp_lin = fac[chars]
    jkp_non = ter[[c for c in ter.columns if c[0] in chars]].dropna(axis=1)
    incl = PANELS['OSAP deciles incl LS'].loc['1963':'2025']
    sigs = sorted({c[0] for c in incl.dropna(axis=1).columns if c[1] == 'LS'} &
                  {c[0] for c in incl.dropna(axis=1).columns if c[1] != 'LS'})
    # require all 10 deciles complete for signal
    sigs = [s for s in sigs if sum(1 for c in incl.dropna(axis=1).columns if c[0]==s and c[1]!='LS') >= 10]
    osap_lin = incl[[(s,'LS') for s in sigs]]
    osap_non = incl[[c for c in incl.columns if c[0] in sigs and c[1] != 'LS']].dropna(axis=1)
    return chars, sigs, {'JKP LS (linear-ish)': jkp_lin, 'JKP terciles (sort-nonlinear)': jkp_non,
                         'OSAP LS (linear-ish)': osap_lin, 'OSAP deciles (sort-nonlinear)': osap_non}

def linear_section():
    chars, sigs, mp = matched_panels()
    log('matched JKP chars', len(chars), 'OSAP signals', len(sigs))
    rows = []
    for nm, piv in mp.items():
        for sample, sub in [('1963-2025 full', piv), ('last 240m', piv.iloc[-240:].dropna(axis=1))]:
            r = run(sub.values); r.update(panel=nm, sample=sample); rows.append(r)
            log('lin', nm, sample, r['P'], round(r['LB_ann'],2))
    return pd.DataFrame(rows)

# ---------- 3. Expanding realtime: linear/nonlinear + post-2004 ----------
def year_maps():
    sd = pd.read_csv('work/SignalDoc.csv')
    osap_year = dict(zip(sd.Acronym, sd.Year))
    fd = pd.read_excel('work/factor_details.xlsx')
    fd['year'] = fd['cite'].astype(str).str.extract(r'\((\d{4})\)')[0].astype(float)
    jkp_year = fd.dropna(subset=['abr_jkp']).groupby('abr_jkp')['year'].min().to_dict()
    return osap_year, jkp_year

def expanding_section():
    osap_year, jkp_year = year_maps()
    incl = PANELS['OSAP deciles incl LS']
    ter = PANELS['JKP terciles']; fac = PANELS['JKP factors']
    rows = []
    for yr in range(1980, 2026):
        end = f'{yr}-12-31'
        specs = []
        # OSAP deciles realtime vs frozen-2004; OSAP LS realtime
        for label, portfilter, ymax in [('OSAP deciles realtime', 'dec', yr),
                                        ('OSAP deciles frozen2004', 'dec', 2004),
                                        ('OSAP LS realtime', 'LS', yr)]:
            if 'frozen' in label and yr < 2004: continue
            sub = incl.loc['1963':end]
            cols = [c for c in sub.columns
                    if (c[1] != 'LS' if portfilter == 'dec' else c[1] == 'LS')
                    and osap_year.get(c[0], 9999) <= ymax]
            specs.append((label, sub[cols].dropna(axis=1)))
        for label, piv0, kind, ymax in [('JKP terciles realtime', ter, 'ter', yr),
                                        ('JKP terciles frozen2004', ter, 'ter', 2004),
                                        ('JKP LS realtime', fac, 'fac', yr)]:
            if 'frozen' in label and yr < 2004: continue
            sub = piv0.loc['1963':end]
            if kind == 'ter':
                cols = [c for c in sub.columns if jkp_year.get(c[0], 9999) <= ymax]
            else:
                cols = [c for c in sub.columns if jkp_year.get(c, 9999) <= ymax]
            specs.append((label, sub[cols].dropna(axis=1)))
        for label, sub in specs:
            if sub.shape[1] < 30 or sub.shape[0] < 100: continue
            r = run(sub.values); r.update(panel=label, year=yr); rows.append(r)
        if yr % 5 == 0: log('expanding', yr)
    return pd.DataFrame(rows)

# ---------- 4. Z*' decomposition on main panels ----------
def decomp_section():
    rows = []
    targets = {k: PANELS[k] for k in ['JKP factors','JKP terciles','OSAP deciles','OSAP liq20 ex-micro']}
    for s in SIZES: targets[f'JKP size {s}'] = PANELS[f'JKP size {s}']
    for nm, piv in targets.items():
        sub = piv.loc['1963':'2025'].dropna(axis=1)
        r = run(sub.values); r.update(panel=nm, sample='1963-2025 full'); rows.append(r)
        sub2 = piv.iloc[-240:].dropna(axis=1)
        r = run(sub2.values); r.update(panel=nm, sample='last 240m'); rows.append(r)
    return pd.DataFrame(rows)

# ---------- 5. Ridge portfolio OOS (expanding, annual refit) ----------
def ridge_section():
    rows = []
    targets = {k: PANELS[k].loc['1963':'2025'].dropna(axis=1)
               for k in ['JKP factors','JKP terciles','OSAP deciles','OSAP liq20 ex-micro']}
    for nm, piv in targets.items():
        R = piv.values; dates = piv.index; T, P = R.shape
        for zrel in [1e-4, 1e-3, 1e-2, 1e-1]:
            oos = []
            for start in range(240, T, 12):  # train 1963.. , hold next 12m
                tr = R[:start]; mu = tr.mean(0); Xc = tr - mu
                _, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
                lam = sv**2/start; lbar = np.mean(np.sum(tr**2,0)/start)
                z = (P/start)*zrel*lbar
                q = Vt @ mu
                w = Vt.T @ (q/(z+lam)) + (mu - Vt.T @ q)/z
                oos.extend(R[start:start+12] @ w)
            oos = np.array(oos)
            sr = oos.mean()/oos.std(ddof=1)*np.sqrt(12) if oos.std() > 0 else np.nan
            rows.append(dict(panel=nm, P=P, zrel=zrel, oos_months=len(oos),
                             oos_sr_ann=sr, oos_mean_ann=oos.mean()*12,
                             oos_vol_ann=oos.std(ddof=1)*np.sqrt(12)))
            log('ridge', nm, zrel, round(sr,3))
    return pd.DataFrame(rows)

if __name__ == '__main__':
    which = sys.argv[1:] or ['size','linear','expanding','decomp','ridge']
    fns = dict(size=size_section, linear=linear_section, expanding=expanding_section,
               decomp=decomp_section, ridge=ridge_section)
    for w in which:
        df = section(w, fns[w]); print(w, df.shape, flush=True)
    log('PHASE2 DONE')
