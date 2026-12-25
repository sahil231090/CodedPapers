"""Static-percentile timing on JKP factors (extension of build_jkp.py).

Same state construction, eligible history (1978-03), 36m exclusion and
evaluation (1985-01..2025-09) as the dynamic scan, but the percentile is
fixed (p in 10,20,40,60,100), position = sign of mean next-month return of
the nearest p% of historical months, no significance gate -- the paper's
"Simple p=40" construction. Gross-normalised +/-1 weights, LO clips
negatives, drift-adjusted 20bp costs. Public fetch only (JKP + FRED),
cached in .cache_jkp/ shared with build_jkp.py.
"""
import os, time, urllib.request
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__)) + '/..'
CACHE = os.path.join(ROOT, '.cache_jkp')
os.makedirs(CACHE, exist_ok=True); os.makedirs(f'{ROOT}/results', exist_ok=True)
os.makedirs(f'{ROOT}/figures', exist_ok=True)
def log(m): print(time.strftime('%H:%M:%S'), m, flush=True)
def fetch(url, name):
    p = os.path.join(CACHE, name)
    if not os.path.exists(p):
        urllib.request.urlretrieve(url, p); log(f'fetched {name}')
    return p

jkp_zip = fetch('https://data.jkpfactors.com/public/%5Busa%5D_%5Ball_factors%5D_%5Bmonthly%5D_%5Bew%5D.zip',
                'jkp_factors.zip')
raw = pd.read_csv(jkp_zip, usecols=['name', 'date', 'ret'], parse_dates=['date'])
F = raw.pivot(index='date', columns='name', values='ret').sort_index()
F.index = F.index.to_period('M')

def fred(sid):
    p = fetch(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}', f'{sid}.csv')
    df = pd.read_csv(p); df.columns = ['date', 'v']
    df['date'] = pd.to_datetime(df['date']); df['v'] = pd.to_numeric(df['v'], errors='coerce')
    s = df.dropna().set_index('date')['v']; s.index = s.index.to_period('M')
    return s[~s.index.duplicated(keep='last')].sort_index()

eq = fred('SPASTT01USM661N'); gs10, tb3 = fred('GS10'), fred('TB3MS')
wti = fred('WTISPLC'); copper = fred('WPUSI019011')
vix = fred('VIXCLS'); cpi = fred('CPIAUCSL')
realvol = eq.pct_change().rolling(12).std() * np.sqrt(12) * 100
vol = vix.copy(); vol.loc[vol.index < pd.Period('1990-01', 'M')] = realvol
vol = vol.combine_first(realvol)
s3 = eq.pct_change(3) - cpi.pct_change(3)
b3 = (gs10.shift(3) / 100) / 4 - 8.0 * (gs10 - gs10.shift(3)) / 100 - cpi.pct_change(3)
state = pd.DataFrame({'equity': eq, 'curve': gs10 - tb3, 'oil': wti, 'copper': copper,
                      'tbill': tb3, 'vol': vol, 'sbcorr': s3.rolling(120).corr(b3)})
ann = state.diff(12)
z = ((ann - ann.rolling(120).mean()) / ann.rolling(120).std()).clip(-3, 3).dropna()

ELIG_START = pd.Period('1978-03', 'M')
months = pd.period_range('1985-01', '2025-09', freq='M')
need = pd.period_range(ELIG_START + 1, '2025-09', freq='M')
FACTORS = [c for c in F.columns if F.loc[need, c].notna().all()]
F = F[FACTORS]; log(f'complete-case factors {len(FACTORS)}')
hist_months = [m for m in z.index if m >= ELIG_START]
H = z.loc[hist_months].values
nxt = F.reindex(pd.PeriodIndex(hist_months) + 1).values

def order_for(s):
    d = ((H - z.loc[s].values) ** 2).sum(axis=1)
    idx = np.array([i for i, m in enumerate(hist_months) if m <= s - 36])
    return idx[np.argsort(d[idx])]

PGRID = [10, 20, 40, 60, 100]
signs = {p: np.zeros((len(months), len(FACTORS))) for p in PGRID}
for i, t in enumerate(months):
    if i % 100 == 0: log(f'month {i}/{len(months)} {t}')
    o = order_for(t - 1); X = nxt[o]; n = len(o)
    cs = np.cumsum(X, axis=0)
    for p in PGRID:
        k = max(1, int(np.ceil(p / 100 * n)))
        signs[p][i] = np.sign(cs[k - 1] / k)
signs = {p: pd.DataFrame(signs[p], index=months, columns=FACTORS) for p in PGRID}

def weights(S, long_only=False):
    if long_only: S = S.clip(lower=0)
    return S.div(S.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
def port_ret(W): return (W * F.reindex(W.index)).sum(axis=1)
def net_ret(W, x=0.002):
    r = port_ret(W); net = r.copy()
    for i, t in enumerate(W.index):
        if i == 0: continue
        drift = W.iloc[i - 1] * (1 + F.loc[t]) / (1 + r.loc[t])
        net.loc[t] = r.loc[t] - x * 0.5 * np.abs(W.loc[t] - drift).sum()
    return net
def turnover(W): return 0.5 * W.diff().abs().sum(axis=1).iloc[1:].mean()
def perf(r):
    r = r.dropna(); w = (1 + r).cumprod()
    return dict(n=len(r), cum_pct=(w.iloc[-1] - 1) * 100,
                sharpe=r.mean() / r.std() * np.sqrt(12),
                sortino=r.mean() / r[r < 0].std() * np.sqrt(12),
                mdd_pct=(w / w.cummax() - 1).min() * 100,
                ann_vol_pct=r.std() * np.sqrt(12) * 100)

periods = {'1985-2025': ('1985-01', '2025-09'), '1995-2025': ('1995-01', '2025-09'),
           '2005-2025': ('2005-01', '2025-09'), '2015-2025': ('2015-01', '2025-09')}
strats = {'EW benchmark': pd.DataFrame(1 / len(FACTORS), index=months, columns=FACTORS)}
for p in PGRID:
    strats[f'Static p={p} LS'] = weights(signs[p])
    strats[f'Static p={p} LO'] = weights(signs[p], True)
rows = []
for pname, (a, b) in periods.items():
    for name, W in strats.items():
        for costs, r in [('gross', port_ret(W)), ('net20bp', net_ret(W))]:
            s = perf(r.loc[a:b]); s.update(period=pname, strategy=name, costs=costs,
                                           turnover=turnover(W.loc[a:b]))
            rows.append(s)
res = pd.DataFrame(rows)
res.to_csv(f'{ROOT}/results/performance_jkp_static.csv', index=False)
pd.set_option('display.width', 220)
for costs in ['gross', 'net20bp']:
    print('\n', costs, 'cum%')
    print(res[res.costs == costs].pivot(index='strategy', columns='period', values='cum_pct').round(1).to_string())
    print(res[res.costs == costs].pivot(index='strategy', columns='period', values='sharpe').round(2).to_string())
print('turnover', {k: round(turnover(v), 3) for k, v in strats.items()})
for p in PGRID:
    print(f'p={p} long/short share', round((signs[p] > 0).mean().mean(), 3),
          round((signs[p] < 0).mean().mean(), 3))

# per-factor Sharpe improvement share by p (timed sign x return vs always-long)
ew_sh = np.array([perf(F.loc[months, f])['sharpe'] for f in FACTORS])
pf_rows = []
for p in PGRID:
    tsh = np.array([perf(signs[p][f] * F.loc[months, f])['sharpe'] for f in FACTORS])
    pf_rows.append(dict(p=p, median_ew_sharpe=np.median(ew_sh),
                        median_timed_sharpe=np.median(tsh),
                        share_improved=(tsh > ew_sh).mean()))
    if p == 40:
        pd.DataFrame(dict(factor=FACTORS, ew_sharpe=ew_sh, timed_sharpe=tsh,
                          long_share=(signs[p] > 0).mean().values)
                     ).to_csv(f'{ROOT}/results/per_factor_jkp_static40.csv', index=False)
pf = pd.DataFrame(pf_rows); pf.to_csv(f'{ROOT}/results/per_factor_jkp_static_summary.csv', index=False)
print('\nper-factor\n', pf.round(3).to_string())

plt.rcParams.update({'font.size': 13})
full = res[res.period == '1985-2025']
ew_g = full[(full.strategy == 'EW benchmark') & (full.costs == 'gross')].iloc[0]
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, tag in [(axes[0], 'LS'), (axes[1], 'LO')]:
    for costs, ls in [('gross', '-'), ('net20bp', '--')]:
        d = full[(full.strategy.str.endswith(tag)) & (full.costs == costs)].copy()
        d['p'] = d.strategy.str.extract(r'p=(\d+)').astype(int)
        ax.plot(d.p, d.sharpe, 'o' + ls, lw=2, label=costs)
    ax.axhline(ew_g.sharpe, color='k', lw=1.5, label='EW gross')
    ax.set_xlabel('static percentile p'); ax.set_ylabel('Sharpe 1985-2025')
    ax.set_title(f'Static timing {tag} on 153 JKP factors'); ax.grid(alpha=.3); ax.legend(fontsize=11)
fig.tight_layout(); fig.savefig(f'{ROOT}/figures/static_jkp.png', dpi=150)
log('done')
