"""Extension: Fotopoulos dynamic scan applied to JKP US factors.

Same design as build_exact.py (alpha=0.20 both stages, grid p=10,15,...,100,
36m exclusion, eligible history from 1978-03, evaluation 1985-01..2025-09,
gross-normalised +/-1/0, LO clip, drift-adjusted 20bp costs), but the timed
assets are the 153 JKP equal-weighted characteristic long-short factors
instead of FF5+Momentum. Public fetch only: JKP, FRED, factor_details.xlsx.
Progress-logged; downloads cached in .cache_jkp/.
"""
import io, os, time, urllib.request, zipfile
import numpy as np, pandas as pd
from scipy import stats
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

# ---------- JKP factors ----------
jkp_zip = fetch('https://data.jkpfactors.com/public/%5Busa%5D_%5Ball_factors%5D_%5Bmonthly%5D_%5Bew%5D.zip',
                'jkp_factors.zip')
raw = pd.read_csv(jkp_zip, usecols=['name', 'date', 'ret'], parse_dates=['date'])
F = raw.pivot(index='date', columns='name', values='ret').sort_index()
F.index = F.index.to_period('M')
log(f'JKP panel {F.shape} {F.index.min()}..{F.index.max()}')

# ---------- state variables (identical to build_exact.py) ----------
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
log(f'z {z.index.min()}..{z.index.max()} n={len(z)}')

ELIG_START = pd.Period('1978-03', 'M'); GRID = list(range(10, 101, 5))
months = pd.period_range('1985-01', '2025-09', freq='M')
# complete-case factors over eligible history + evaluation (disclosed)
need = pd.period_range(ELIG_START + 1, '2025-09', freq='M')
FACTORS = [c for c in F.columns if F.loc[need, c].notna().all()]
F = F[FACTORS]
log(f'complete-case factors {len(FACTORS)} of 153')
hist_months = [m for m in z.index if m >= ELIG_START]
H = z.loc[hist_months].values
nxt = F.reindex(pd.PeriodIndex(hist_months) + 1).values   # next-month returns
assert not np.isnan(nxt[[i for i, m in enumerate(hist_months) if m + 1 <= months[-1]]]).any()

def order_for(s):
    d = ((H - z.loc[s].values) ** 2).sum(axis=1)
    idx = np.array([i for i, m in enumerate(hist_months) if m <= s - 36])
    return idx[np.argsort(d[idx])]

def run(alpha=0.20):
    """Return sign/pstar DataFrames (months x factors) for both methods."""
    signs = {m: np.zeros((len(months), len(FACTORS))) for m in ['normal', 'nonparam']}
    pstars = {m: np.zeros((len(months), len(FACTORS)), dtype=int) for m in signs}
    predmean = np.zeros((len(months), len(FACTORS)))
    for i, t in enumerate(months):
        if i % 100 == 0: log(f'alpha={alpha} month {i}/{len(months)} {t}')
        Rlast = F.loc[t - 1].values
        # --- scan stage: X_{t-2}, membership of realised R_{t-1} ---
        o = order_for(t - 2); X = nxt[o]; n = len(o)
        ks = np.array([max(1, int(np.ceil(p / 100 * n))) for p in GRID])
        cdf = np.cumsum(X <= Rlast, axis=0)[ks - 1] / ks[:, None]
        pscan_np = np.where(Rlast >= 0, 1 - cdf, cdf)
        cs = np.cumsum(X, axis=0); cs2 = np.cumsum(X ** 2, axis=0)
        mu = cs[ks - 1] / ks[:, None]
        var = (cs2[ks - 1] - ks[:, None] * mu ** 2) / (ks[:, None] - 1)
        tt = (Rlast - mu) / (np.sqrt(var) * np.sqrt(1 + 1 / ks[:, None]))
        pscan_no = np.where(Rlast >= 0, 1 - stats.t.cdf(tt, ks[:, None] - 1),
                            stats.t.cdf(tt, ks[:, None] - 1))
        pstar = {}
        for method, ps in [('nonparam', pscan_np), ('normal', pscan_no)]:
            hit = ps > alpha
            first = np.where(hit.any(axis=0), hit.argmax(axis=0), len(GRID) - 1)
            pstar[method] = np.array(GRID)[first]; pstars[method][i] = pstar[method]
        # --- prediction stage: X_{t-1} at chosen p ---
        o = order_for(t - 1); X = nxt[o]; n = len(o)
        cs = np.cumsum(X, axis=0); cs2 = np.cumsum(X ** 2, axis=0)
        for method in ['nonparam', 'normal']:
            k = np.maximum(1, np.ceil(pstar[method] / 100 * n).astype(int))
            mu = cs[k - 1, np.arange(len(FACTORS))] / k
            if method == 'nonparam':
                predmean[i] = mu
                pv = np.array([stats.wilcoxon(X[:k[j], j]).pvalue
                               if np.any(X[:k[j], j] != 0) else 1.0
                               for j in range(len(FACTORS))])
            else:
                var = (cs2[k - 1, np.arange(len(FACTORS))] - k * mu ** 2) / (k - 1)
                pv = 2 * stats.t.sf(np.abs(mu / (np.sqrt(var) / np.sqrt(k))), k - 1)
            signs[method][i] = np.where(pv < alpha, np.sign(mu), 0.0)
    return ({m: pd.DataFrame(signs[m], index=months, columns=FACTORS) for m in signs},
            {m: pd.DataFrame(pstars[m], index=months, columns=FACTORS) for m in pstars},
            pd.DataFrame(predmean, index=months, columns=FACTORS))

def weights(S, long_only=False):
    if long_only: S = S.clip(lower=0)
    g = S.abs().sum(axis=1).replace(0, np.nan)
    return S.div(g, axis=0).fillna(0)
def port_ret(W): return (W * F.reindex(W.index)).sum(axis=1)
def net_ret(W, x=0.002):
    r = port_ret(W); net = r.copy()
    for i, t in enumerate(W.index):
        if i == 0: continue
        drift = W.iloc[i - 1] * (1 + F.loc[t]) / (1 + r.loc[t])
        net.loc[t] = r.loc[t] - x * 0.5 * np.abs(W.loc[t] - drift).sum()
    return net
def turnover(W):
    return 0.5 * W.diff().abs().sum(axis=1).iloc[1:].mean()
def perf(r):
    r = r.dropna(); w = (1 + r).cumprod()
    return dict(n=len(r), cum_pct=(w.iloc[-1] - 1) * 100,
                sharpe=r.mean() / r.std() * np.sqrt(12),
                sortino=r.mean() / r[r < 0].std() * np.sqrt(12),
                mdd_pct=(w / w.cummax() - 1).min() * 100,
                ann_vol_pct=r.std() * np.sqrt(12) * 100)

periods = {'1985-2025': ('1985-01', '2025-09'), '1995-2025': ('1995-01', '2025-09'),
           '2005-2025': ('2005-01', '2025-09'), '2015-2025': ('2015-01', '2025-09')}
signs, pstars, predmean = run(0.20)
benchW = pd.DataFrame(1 / len(FACTORS), index=months, columns=FACTORS)
strats = {'EW benchmark': benchW}
for method, label in [('nonparam', 'Non-parametric'), ('normal', 'Normal')]:
    for lo, tag in [(False, 'LS'), (True, 'LO')]:
        strats[f'{label} {tag}'] = weights(signs[method], lo)
rows = []
for pname, (a, b) in periods.items():
    for name, W in strats.items():
        for costs, r in [('gross', port_ret(W)), ('net20bp', net_ret(W))]:
            s = perf(r.loc[a:b]); s.update(period=pname, strategy=name, costs=costs,
                                           turnover=turnover(W.loc[a:b]))
            rows.append(s)
res = pd.DataFrame(rows); res.to_csv(f'{ROOT}/results/performance_jkp.csv', index=False)
pd.set_option('display.width', 220)
for costs in ['gross', 'net20bp']:
    print('\n', costs, 'cum%')
    print(res[res.costs == costs].pivot(index='strategy', columns='period', values='cum_pct').round(1).to_string())
    print(res[res.costs == costs].pivot(index='strategy', columns='period', values='sharpe').round(2).to_string())
print('turnover', {k: round(turnover(v), 3) for k, v in strats.items()})
for m in signs:
    print(m, 'zero share', round((signs[m] == 0).mean().mean(), 3),
          'long share', round((signs[m] > 0).mean().mean(), 3),
          'short share', round((signs[m] < 0).mean().mean(), 3))
    print(m, 'p dist', pstars[m].stack().value_counts(normalize=True).sort_index().round(3).to_dict())

# per-factor: timed (sign x return, unnormalised) vs always-long
pf = []
for f in FACTORS:
    r = F.loc[months, f]; tr = signs['nonparam'][f] * r
    pf.append(dict(factor=f, ew_sharpe=perf(r)['sharpe'], timed_sharpe=perf(tr)['sharpe'],
                   ew_cum=perf(r)['cum_pct'], timed_cum=perf(tr)['cum_pct'],
                   zero_share=(signs['nonparam'][f] == 0).mean(),
                   mean_p=pstars['nonparam'][f].mean()))
pf = pd.DataFrame(pf)
# clusters from factor_details.xlsx (group column), parsed with openpyxl
fd_path = fetch('https://github.com/bkelly-lab/jkp-data/raw/main/src/jkp/data/resources/factor_details.xlsx',
                'factor_details.xlsx')
from openpyxl import load_workbook
ws = load_workbook(fd_path, read_only=True, data_only=True)['details']
rows_fd = list(ws.iter_rows(values_only=True))
fd = pd.DataFrame(rows_fd[1:], columns=rows_fd[0]).dropna(subset=['abr_jkp']).drop_duplicates('abr_jkp')
pf = pf.merge(fd[['abr_jkp', 'group']], left_on='factor', right_on='abr_jkp', how='left').drop(columns='abr_jkp')
pf.to_csv(f'{ROOT}/results/per_factor_jkp.csv', index=False)
cl = pf.groupby('group').agg(n=('factor', 'size'), ew_sharpe=('ew_sharpe', 'median'),
                             timed_sharpe=('timed_sharpe', 'median'),
                             share_improved=('timed_sharpe', lambda s: np.nan),
                             zero_share=('zero_share', 'mean'), mean_p=('mean_p', 'mean'))
cl['share_improved'] = pf.groupby('group').apply(
    lambda d: (d.timed_sharpe > d.ew_sharpe).mean())
# cluster portfolios: EW within cluster, timed LS gross/net
for g, d in pf.groupby('group'):
    cols = d.factor.tolist()
    Wb = pd.DataFrame(1 / len(cols), index=months, columns=cols)
    Wt = weights(signs['nonparam'][cols])
    cl.loc[g, 'ew_cum'] = perf(port_ret(Wb))['cum_pct']; cl.loc[g, 'ew_port_sharpe'] = perf(port_ret(Wb))['sharpe']
    cl.loc[g, 'timed_cum'] = perf(port_ret(Wt))['cum_pct']; cl.loc[g, 'timed_port_sharpe'] = perf(port_ret(Wt))['sharpe']
    cl.loc[g, 'timed_net_cum'] = perf(net_ret(Wt))['cum_pct']; cl.loc[g, 'timed_net_sharpe'] = perf(net_ret(Wt))['sharpe']
cl.round(3).to_csv(f'{ROOT}/results/cluster_jkp.csv')
print('\nper-factor median Sharpe EW vs timed', pf.ew_sharpe.median(), pf.timed_sharpe.median(),
      'share improved', (pf.timed_sharpe > pf.ew_sharpe).mean())
print(cl.round(2).to_string())

# alpha fragility (nonparam LS gross/net, full period)
sens = []
for alpha in [0.10, 0.30]:
    s2, p2, _ = run(alpha); W = weights(s2['nonparam'])
    for costs, r in [('gross', port_ret(W)), ('net20bp', net_ret(W))]:
        d = perf(r); d.update(alpha=alpha, costs=costs, turnover=turnover(W),
                              zero_share=(s2['nonparam'] == 0).mean().mean())
        sens.append(d)
W = strats['Non-parametric LS']
for costs, r in [('gross', port_ret(W)), ('net20bp', net_ret(W))]:
    d = perf(r); d.update(alpha=0.20, costs=costs, turnover=turnover(W),
                          zero_share=(signs['nonparam'] == 0).mean().mean())
    sens.append(d)
sens = pd.DataFrame(sens).sort_values(['alpha', 'costs'])
sens.to_csv(f'{ROOT}/results/sensitivity_jkp.csv', index=False)
print('\nsensitivity\n', sens.round(2).to_string())

# figures
plt.rcParams.update({'font.size': 13})
fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
for ax, tag in [(axes[0], 'LS'), (axes[1], 'LO')]:
    for name in ['EW benchmark', f'Normal {tag}', f'Non-parametric {tag}']:
        r = port_ret(strats[name]); ax.plot(r.index.to_timestamp(), (1 + r).cumprod(), label=name, lw=2)
    ax.set_yscale('log'); ax.grid(alpha=.3); ax.legend(fontsize=11); ax.set_ylabel('cum. wealth (gross)')
axes[0].set_title(f'Fotopoulos scan on {len(FACTORS)} JKP factors — gross, gross-normalised')
fig.tight_layout(); fig.savefig(f'{ROOT}/figures/cumulative_jkp.png', dpi=150)
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
pstars['nonparam'].stack().value_counts(normalize=True).sort_index().plot.bar(ax=axes[0])
axes[0].set_xlabel('chosen percentile'); axes[0].set_ylabel('share of factor-months')
axes[0].set_title('Chosen p (non-parametric)'); axes[0].grid(alpha=.3)
axes[1].scatter(pf.ew_sharpe, pf.timed_sharpe, s=28, alpha=.75)
lims = [min(pf.ew_sharpe.min(), pf.timed_sharpe.min()), max(pf.ew_sharpe.max(), pf.timed_sharpe.max())]
axes[1].plot(lims, lims, 'k--', lw=1); axes[1].set_xlabel('always-long Sharpe')
axes[1].set_ylabel('timed Sharpe'); axes[1].set_title('Per-factor: timed vs always-long')
axes[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(f'{ROOT}/figures/diagnostics_jkp.png', dpi=150)
log('done')
