import os
import pandas as pd, nbformat as nbf

nb = nbf.v4.new_notebook(metadata={"kernelspec": {"display_name": "Python 3",
                                                  "language": "python", "name": "python3"}})
C = []
def md(s): C.append(nbf.v4.new_markdown_cell(s))
def code(s): C.append(nbf.v4.new_code_cell(s))

md("""# Charting the Close — Schmerling (SSRN 7755459)

**Question.** Train the Jiang–Kelly–Xiu chart-image CNN to predict overnight (close-to-open) returns. What does it learn?

**Paper's answer.** A spectacular anomaly that is mostly microstructure: top-minus-bottom decile **131bp/night** out of sample 2001–2025 (FF6 alpha 131bp, t=48, positive every year), but top-decile stocks close **44bp below the closing midquote**; midquote-to-midquote the spread is **3bp**, and paying the closing spread **loses 93bp/night** (live trading lost 98bp/position). A smaller large-cap component survives: largest-30% value-weighted, buy at ask / sell at bid, **7bp/night alpha 2004–2025** (t=10.4), capacity tens of millions at most.

**This notebook.** A labelled free-data analogue (exact redo needs CRSP + closing quotes). Daily panel 2016–2025 (AlphaPilot, delisted-included), train 2016–2019, validate 2020, test **2021–2025**: a logistic proxy on chart-window features and a close-location sort, plus a scaled CNN scored on 2025, a bounce simulation, and a pseudo-midquote (last-30-min VWAP) decomposition on 33 months of minute bars. Data build: [DATA.md](DATA.md).""")

code("""import numpy as np, pandas as pd, matplotlib.pyplot as plt
plt.rcParams.update({'figure.figsize':(10,6),'font.size':13,'axes.grid':True,'grid.alpha':.3})
def load_csv(name):
    for p in [f'results/{name}',
              f'https://raw.githubusercontent.com/sahil231090/CodedPapers/main/charting-the-close/results/{name}']:
        try: return pd.read_csv(p)
        except Exception: pass
    raise FileNotFoundError(name)""")

md("""## 1. The mechanism in one dummy example

A stock's value (midquote) is $100 all day and overnight. Its spread is $99.60 bid / $100.40 ask (80bp). The last trade of the day hits the **bid**: closing trade price $99.60. Next morning it opens at the midquote $100.

- Trade-price overnight return: 100/99.60 − 1 = **+40bp**. A model that spots "closed at the bottom of its range" predicts this perfectly.
- Midquote-to-open return: 100/100 − 1 = **0**. Nothing happened.
- Executable return: you cannot buy at the $99.60 print after the fact; you pay the ask $100.40 and sell at $100: **−40bp**.

Sort thousands of stocks by where the close sits inside the spread and the long–short trade-price spread is roughly the average spread of the extreme deciles, the midquote spread is ~0, and the executable spread is roughly minus the spread. That is the paper's 131 / 3 / −93bp pattern in miniature. The chart image makes it easy to see: a close tick at the very bottom of a wide last bar is the visual signature of a last trade at the bid of an illiquid stock.""")

code("""# Dummy arithmetic, bp
mid, half = 100.0, 0.40
close_at_bid, open_px = mid - half, mid
print('trade close->open   ', round((open_px/close_at_bid-1)*1e4), 'bp')
print('midquote close->open', round((open_px/mid-1)*1e4), 'bp')
print('executable (pay ask)', round((open_px/(mid+half)-1)*1e4), 'bp')""")

md("""## 2. Simulation: a bounce-reader earns the paper's pattern

Roll-style world: midquotes are a random walk with no overnight drift (except a small large-cap component), closing prints sit at bid/ask, spreads are wider for illiquid stocks. The score is a noisy read of where the close sits vs the midquote — what a chart model can see. Parameters are calibrated to the paper's Table 2 (extreme-decile spread ~132bp, top decile closes 44bp below mid), so the pattern is the point, not an exact fit. Full code: `simulation.py`.""")

code("""rng = np.random.default_rng(7)
N, D = 3600, 500
liq = rng.random(N)
h = rng.lognormal(np.log(np.exp(np.log(120)-liq*np.log(120/1.5))), 0.55)  # half-spread bp
u = rng.random((D, N))
x = np.where(u < .42, -1., np.where(u < .84, 1., rng.uniform(-1, 1, (D, N))))
cm = x * h                                    # close vs midquote, bp
true = np.where(liq > .7, -x*4., 0.) + rng.normal(0, 150, (D, N))
open_bounce = (-x*.45 + rng.choice([-1, 1], (D, N))*.35) * h
r_trd, r_mid = true - cm + open_bounce, true + open_bounce
r_midmid = true*.1 + rng.normal(0, 15, (D, N))
score = -cm + rng.normal(0, 95, (D, N))       # noisy bounce reader
dec = np.argsort(np.argsort(score, axis=1), axis=1) * 10 // N
def dec_mean(r): return [np.nanmean(np.where(dec == d, r, np.nan)) for d in range(10)]
sim = pd.DataFrame({'trade': dec_mean(r_trd), 'mid_open': dec_mean(r_mid),
                    'mid_mid': dec_mean(r_midmid), 'close_vs_mid': dec_mean(cm)},
                   index=range(1, 11))
exec_ls = (np.nanmean(np.where(dec == 9, r_trd-(h-cm), np.nan))
           - np.nanmean(np.where(dec == 0, r_trd+(h+cm), np.nan)))
print('sim LS: trade %.0f, mid-open %.0f, mid-mid %.0f, executable %.0f bp'
      % (sim.trade.iloc[9]-sim.trade.iloc[0], sim.mid_open.iloc[9]-sim.mid_open.iloc[0],
         sim.mid_mid.iloc[9]-sim.mid_mid.iloc[0], exec_ls))
print('paper:  trade 131, mid-open 41, mid-mid 3, executable -93 bp')
fig, ax = plt.subplots()
for c in ['trade', 'mid_open', 'mid_mid']:
    ax.plot(sim.index, sim[c], 'o-', label=c)
ax.axhline(0, color='k', lw=.8); ax.set_xlabel('score decile'); ax.set_ylabel('bp/night')
ax.legend(); ax.set_title('Simulation: bounce-reader deciles (no true alpha except large caps)')
plt.show()""")

md("""## 3. Paper design, and what changes here

**Paper.** 10-day OHLC chart images (32×30, brightness encoding restoring return magnitudes), Jiang et al. CNN (647k params), label = overnight return above the daily median, expanding refits every 5 years, decile portfolios EW/VW, FF6 alphas, Newey–West t-stats. Decomposition with CRSP closing bid/ask; retraining on midquote labels; live implementation Sep–Oct 2026.

**Here.** Same label and decile machinery, three scores: (i) **close location** −(C−L)/(H−L), the one-number version of "closed at the bottom of the bar"; (ii) a **logistic proxy** on 13 chart-window features (close location, intraday return, range, close vs VWAP, 10-day return/vol, gap, price, liquidity interactions), train 2016–2019 / validate 2020 / test 2021–2025; (iii) a **scaled CNN** (8/16/32 filters, ~14k params, pure NumPy) on the paper's exact image encoding, trained on 160k sampled images, scored on 2025 price ≥ $5. No closing quotes: pseudo-midquote = last-30-min VWAP on 33 seasonal months of minute bars; executable returns via break-even half-spread arithmetic. Universe close ≥ $1, 20d dollar volume ≥ $50k (~5.5–9k/day vs paper ~3.6k; ETFs/SPACs remain). See DATA.md for every non-comparability.""")

code("""cov = load_csv('coverage.csv')
display(cov)
fig, ax = plt.subplots()
ax.bar(cov.year, cov.universe_per_day)
ax.set_ylabel('universe stocks/day'); ax.set_title('Analogue universe by year (paper: ~3,600/day)')
plt.show()""")

md("""## 4. Deciles: the proxy finds the same shape, smaller

Paper Table 2 (2001–2025): decile overnight trade returns rise monotonically −52 → +78bp; top decile closes 44bp below mid, 56% at/near the bid; extreme-decile spreads ~132bp vs ~50bp in the middle. Ours (proxy score, 2021–2025):""")

code("""dec = load_csv('deciles_proxy.csv')
display(dec.round(1))
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
axes[0].bar(dec.dec+1, dec.r_trd); axes[0].axhline(0, color='k', lw=.8)
axes[0].set_xlabel('proxy decile'); axes[0].set_ylabel('overnight bp')
axes[0].set_title('Overnight return by decile, 2021-25')
axes[1].bar(dec.dec+1, dec.close_loc)
axes[1].set_xlabel('proxy decile'); axes[1].set_ylabel('close location in day range')
axes[1].set_title('Top decile closes near the low (paper: 44bp below mid)')
plt.tight_layout(); plt.show()""")

md("""## 5. Headline spreads and subsamples

Equal-weighted long–short, 2021–2025. The effect concentrates exactly where the paper says it should: illiquid and small stocks, and it shrinks with price/liquidity screens. Close-location alone gets most of the proxy — the "chart" signal is largely one number.""")

code("""H = load_csv('headline.csv')
t = H[H.ret == 'r_trd'].pivot_table(index='sample', columns='score', values='LS_bp')
order = ['all_EW','px5_EW','illiq_EW','liq_EW','size_bot30_EW','size_top30_EW','size_top30_VW','all_VW']
display(t.reindex(order).round(1))
fig, ax = plt.subplots(figsize=(11, 6))
tt = t.reindex(order)
ax.barh(tt.index, tt.proxy, label='logistic proxy')
ax.barh(tt.index, tt.closeloc, alpha=.55, label='close location only')
ax.set_xlabel('long-short overnight bp/night, 2021-25'); ax.legend()
ax.set_title('Where the predictability lives: illiquid/small, not large/liquid')
plt.tight_layout(); plt.show()
yr = load_csv('yearly_proxy.csv')
print('proxy yearly LS (bp):'); print(yr.round(1).to_string(index=False))
print('paper yearly 2021-25: 56, 98, 118, 109, 84 (rolling CNN, all stocks EW)')""")

md("""## 6. Decomposition with a pseudo-midquote

Minute-bar subsample (33 seasonal months, 2021–2025 test days): pseudo-mid = last-30-min VWAP. Top-decile stocks close below it, bottom-decile above it — the bounce signature — and measuring entry at the pseudo-mid removes the overnight spread and more. The pseudo-mid is not a quote (it averages the last half hour's trades, trend included), so levels are not comparable to the paper's −89bp close-vs-mid long–short gap; the sign pattern is the test.""")

code("""mdc = load_csv('minute_decomp.csv')
display(mdc[mdc['sample'] == 'all'].round(1))
mdec = load_csv('minute_deciles_proxy.csv')
fig, ax = plt.subplots()
for c, lab in [('r_trd','close trade -> open'), ('r_mid_open','pseudo-mid -> open'),
               ('r_mid_mid','pseudo-mid -> pseudo-mid')]:
    ax.plot(mdec.dec+1, mdec[c], 'o-', label=lab)
ax.axhline(0, color='k', lw=.8); ax.set_xlabel('proxy decile'); ax.set_ylabel('bp')
ax.legend(); ax.set_title('Minute subsample: entry at pseudo-mid removes the spread')
plt.show()""")

md("""## 7. Executable? Break-even half-spreads

Without quotes we cannot charge the paper's exact closing spread. Instead: how large an entry half-spread per leg can each portfolio bear? Break-even = LS/2. Paper benchmarks: extreme-decile quoted half-spread ~66bp (all-stock EW), large-cap half-spread ~2.6bp from 2004. The all-stock portfolio needs half-spreads under ~23bp to survive — the paper's actual is roughly triple that. The large-cap VW portfolio breaks even at ~6bp, comfortably above the paper's 2.6bp — consistent with the paper's surviving 7bp executable alpha, before impact/fees/borrow.""")

code("""be = load_csv('breakeven.csv')
b = be[be.score == 'proxy'].set_index('sample')
display(b[['LS_bp','breakeven_half_spread_bp','net_h2','net_h5','net_h10','net_h25']].reindex(order).round(1))
fig, ax = plt.subplots(figsize=(11, 6))
ax.barh(b.index, b.breakeven_half_spread_bp)
ax.axvline(66, color='r', ls='--', label='paper extreme-decile half-spread ~66bp')
ax.axvline(2.6, color='g', ls='--', label='paper large-cap half-spread ~2.6bp')
ax.set_xlabel('break-even entry half-spread per leg (bp)'); ax.legend(fontsize=11)
ax.set_title('Who survives the spread?')
plt.tight_layout(); plt.show()""")

md("""## 8. Cumulative paths and factor alphas""")

code("""daily = load_csv('daily_ls.csv'); daily['date'] = pd.to_datetime(daily.date)
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=False)
for ax, col, lab in [(axes[0], 'proxy_all_EW_r_trd', 'all EW, trade price'),
                     (axes[0], 'proxy_all_EW_r_cc', 'all EW, close-to-close'),
                     (axes[1], 'proxy_size_top30_VW_r_trd', 'large-cap VW, trade price')]:
    ax.plot(daily.date, daily[col].cumsum()/100, label=lab)
for ax in axes:
    ax.set_ylabel('cumulative % (sum of daily)'); ax.legend(fontsize=11)
axes[0].set_title('All stocks EW'); axes[1].set_title('Largest 30% VW')
plt.tight_layout(); plt.show()
print(load_csv('ff6_alpha.csv').round(2).to_string(index=False))""")

if os.path.exists("results/cnn_2025.csv"):
    md("""## 9. Scaled CNN on the paper's images (2025)

Same 32×30 brightness images, same label, width scaled to 8/16/32 filters (~14k vs 647k parameters), trained on 160k sampled images 2016–2019, early-stopped on 2020, scored on the 2025 price ≥ $5 universe. Capacity check, honest result: on synthetic bounce data this CNN recovers the mechanism (AUC 0.733, decile spread +121bp, corr with close-location −0.875), but on real data at this scale/training it does not (validation AUC 0.518, 2025 Jan–May 0.48–0.52; full-year scoring capped). The paper's CNN itself is not replicated at scale — the proxy/close-location results above carry the analogue.""")
    code("""cnn = load_csv('cnn_2025.csv')
display(cnn.round(2))""")

md("""## 10. Ours vs paper, and verdict

| Quantity | Paper | Here (analogue) |
|---|---|---|
| EW long–short overnight, trade price | 131bp (2001–25), 84–118bp/yr 2021–25 | proxy ~47bp, close-location ~38bp (2021–25) |
| FF6 alpha | 131bp, t=48 | proxy ~47bp, t≈34 |
| Top decile close vs mid | −44bp, 56% at bid | close location 0.22 vs 0.86 bottom; −12bp vs pseudo-mid |
| Midquote entry | 41bp; mid-to-mid 3bp | pseudo-mid entry removes spread (minute subsample) |
| Executable EW | −93bp | break-even half-spread ~23bp vs paper actual ~66bp → loses |
| Smallest 30% / largest 30% | 251bp / 19bp EW trade | ~95bp / ~11bp EW trade |
| Large-cap VW executable alpha | 7.2bp 2004–25, t=10.4 | trade 11.7bp, break-even half-spread ~6bp vs paper 2.6bp |
| Price ≥ $5 screen | 131 → 55bp | 47 → 31bp |

**Verdict.** The mechanism replicates on free data with a one-number score: close location alone earns most of what the proxy earns, the predictability concentrates in illiquid/small stocks, top-decile names close near their lows/below pseudo-mid, and the all-stock portfolio cannot pay realistic spreads. Levels are smaller than the paper's — broader/ETF-contaminated universe, 2021–2025 test, weaker model, unadjusted prices — so this is evidence for the bounce interpretation, not a re-estimate of 131bp. The large-cap residual also appears (VW trade ~12bp, alpha ~12bp) and survives paper-sized spreads on break-even arithmetic, before impact and fees; capacity would be small, as the paper finds. Tradability: the headline is not tradable; the large-cap overnight tilt might be, at tens of millions at most, and it reverses intraday.

**Rerun.** `fetch_data.py` → `build_panel.py` → `train_proxy.py` → `run_analysis.py` → `minute_decomp.py` (see DATA.md). Notebook figures load `results/*.csv` (cached; labelled cached, not recomputed live).""")

nb["cells"] = C
with open("charting_the_close.ipynb", "w") as f:
    nbf.write(nb, f)
print("cells", len(C))
