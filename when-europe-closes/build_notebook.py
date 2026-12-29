import pandas as pd, nbformat as nbf
est = pd.read_csv("results/estimates.csv")
def get(g, o="volshare", c="close_window"):
    return float(est[(est.group == g) & (est.outcome == o)][c].iloc[0])
adr, adr_se = get("European ADRs"), get("European ADRs", c="close_window_se")
us, us_se = get("U.S. stocks"), get("U.S. stocks", c="close_window_se")
nb = nbf.v4.new_notebook(metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
C = []
def md(s): C.append(nbf.v4.new_markdown_cell(s))
def code(s): C.append(nbf.v4.new_code_cell(s))

md(f"""# When Europe Closes — Tan (SSRN 7807782)

**Question.** For 3–4 weeks a year the U.S. and Europe run on different daylight-saving schedules, so the European cash-equity close (16:30 London) falls at 12:30 New York time instead of 11:30, while every U.S.-scheduled event stays put. Does the European clock shape the intraday distribution of U.S. trading volume?

**Answer.** Yes, sharply. The 15 minutes around the European close carry **{adr:.2f}pp more of daily volume** for European ADRs than the same New York minutes on normal days in our 2020–2025 free-data analogue (paper: 3.14pp for 2020–2026, 2.93pp excluding the unusually large 2026), and **{us:.3f}pp** for large U.S. stocks (paper: 0.193pp). The ADR spike moves exactly one hour and peaks in the last minute of each home exchange's closing call.

Data build: see [DATA.md](DATA.md). Paper: Polygon 1-minute bars, 280 securities, 2020–Nov 2026. Here: same 280 tickers and design on free HF minute bars, 2020–2025 (12 of the paper's 14 spells; the free source ends Mar 2026). Labelled analogue, not exact.""")

code("""import numpy as np, pandas as pd, matplotlib.pyplot as plt
plt.rcParams.update({'figure.figsize':(10,6),'font.size':13,'axes.grid':True,'grid.alpha':.3})
def load_csv(name):
    for p in [f'results/{name}', f'https://raw.githubusercontent.com/sahil231090/CodedPapers/main/when-europe-closes/results/{name}']:
        try: return pd.read_csv(p)
        except Exception: pass
    raise FileNotFoundError(name)
def hhmm(m): return "%d:%02d" % (int(m)//60, int(m)%60)""")

md("""## 1. The natural experiment

The U.S. moves clocks on the second Sunday of March / first Sunday of November; Europe on the last Sundays. In the mismatch weeks New York is 4 hours behind London instead of 5. Nothing U.S.-scheduled moves — open, close, 08:30/10:00 macro releases, 14:00 FOMC — so any intraday feature that shifts by exactly one hour is tied to the European clock. That is the whole identification: no matching, no model of the "normal" morning.

**Dummy example.** Suppose an ADR trades 1.0% of its daily volume in a normal midday 5-minute bin, but 2.8% in the bin starting at the European close, 1.6% in the bin before and 1.5% after. On mismatch days those three fat bins sit at 12:25–12:40 New York time instead of 11:25–11:40. Comparing the same New York bins across regimes, the close window (sum of the three extra shares) is what the regression below estimates — roughly (1.6+2.8+1.5) − 3×1.0 ≈ 2.9pp in this toy, before adjusting for the higher level while Europe is still open.""")

code("""# Toy: volume share (%) by 5-min bin, normal vs mismatch
bins = np.arange(6, 54)  # 10:00-14:00
base = 1.0 + 0.4*np.exp(-(bins-6)/8)
def profile(close_bin):
    y = base.copy(); y[close_bin-6-1:close_bin-6+2] += [0.6, 1.8, 0.5]; return y
fig, ax = plt.subplots()
ax.plot(bins, profile(24), 'o-', label='normal day (Europe closes 11:30 NY)')
ax.plot(bins, profile(36), 's--', label='mismatch day (Europe closes 12:30 NY)')
ax.set_xticks(bins[::6]); ax.set_xticklabels([hhmm(570+5*b) for b in bins[::6]])
ax.set_xlabel('New York time (5-min bin start)'); ax.set_ylabel('% of daily volume')
ax.legend(); ax.set_title('Dummy example: the spike moves one hour, nothing else does'); plt.show()""")

md("""## 2. Data and sample

Same 280 securities as the paper's Appendix B (19 European ADRs, VGK, 220 U.S. stocks, 13 U.S. equity ETFs, 12 other ETFs, 10 Asian ADRs, 5 Asia ETFs). Mismatch days are trading days when London is 4 hours ahead of New York at noon; controls are normal days within 28 calendar days of a spell. FOMC/ECB/quadruple-witching/half days and European holidays are dropped (paper Appendix Table A13). A security-day needs ≥60 of 78 five-minute bins with trades; a security needs data on ≥half the sample days. Outcome: each 5-minute bin's share of the day's 09:30–15:59 volume, in percent, equal-weighted across securities in a group (security-bin control means removed, then added back as the group control profile — the paper's construction).""")

code("""sample = load_csv('sample_days.csv'); cov = load_csv('coverage.csv')
print(f"sample days {len(sample)}: mismatch {int(sample.mismatch.sum())}, control {int((~sample.mismatch).sum())} "
      f"(paper 2020-2026: 99 + 496)")
print(sample.groupby('spell').agg(days=('date','count'), mismatch=('mismatch','sum')).to_string())
display(cov.groupby('group').agg(securities=('ticker','nunique'), median_days=('days','median')).round(0))""")

md("## 3. The spike moves one hour")

code("""prof = load_csv('group_profiles.csv')
fig, axes = plt.subplots(2, 2, figsize=(11, 9), sharex=True)
for j, g in enumerate(['European ADRs', 'U.S. stocks']):
    p = prof[(prof.group == g) & (prof.bin >= 6) & (prof.bin < 54)]
    for mm, lab, style in [(False, 'normal (close 11:30)', 'o-'), (True, 'mismatch (close 12:30)', 's--')]:
        s = p[p.mismatch == mm]
        axes[0, j].plot(s.bin, s.share, style, ms=4, label=lab)
    d = (p[p.mismatch].set_index('bin').share - p[~p.mismatch].set_index('bin').share)
    axes[1, j].bar(d.index, d.values, width=0.8)
    axes[1, j].axhline(0, color='k', lw=0.8)
    for ax in axes[:, j]:
        ax.axvline(24, color='grey', ls=':'); ax.axvline(36, color='grey', ls=':')
    axes[0, j].set_title(g); axes[0, j].legend(fontsize=11)
    axes[1, j].set_xlabel('New York time (5-min bin start)')
axes[0, 0].set_ylabel('% of daily volume'); axes[1, 0].set_ylabel('mismatch − normal (pp)')
for ax in axes[1]:
    ax.set_xticks(range(6, 54, 6)); ax.set_xticklabels([hhmm(570+5*b) for b in range(6, 54, 6)], rotation=30)
fig.suptitle('Intraday volume share: normal vs mismatch days, 2020-2025', fontsize=15)
plt.tight_layout(); plt.show()""")

md("""## 4. The two-clock regression

For group-average bin share $y_{db}$ on day $d$, bin $b$ (New York time), with $c_d$ the bin starting at the European close (11:30 normal, 12:30 mismatch):

$$y_{db} = \\alpha_b + \\gamma_{pre}\\mathbf{1}[b=c_d-1] + \\gamma_{close}\\mathbf{1}[b=c_d] + \\gamma_{post}\\mathbf{1}[b=c_d+1] + \\delta\\mathbf{1}[b<c_d-1] + \\varepsilon_{db}$$

Bin fixed effects $\\alpha_b$ absorb everything tied to New York time (the U-shape, U.S. news, lunch). The **close window** $\\gamma_{pre}+\\gamma_{close}+\\gamma_{post}$ is the extra share of daily volume in the 15 minutes around the European close; $\\delta$ is the extra share per bin while Europe is still open. On normal days the European terms are collinear with the bin effects — identification comes only from the one-hour shift. Estimated on bins 10:00–14:00, standard errors clustered by calendar week.""")

code("""est = load_csv('estimates.csv')
paper = {  # Table 4: close window (pp), 2020-2026
 'European ADRs': 3.137, 'Europe ETF (VGK)': 2.781, 'U.S. stocks': 0.193,
 'U.S. equity ETFs': 0.166, 'Other ETFs': 0.338, 'Asian ADRs': 0.293, 'Asia ETFs': 0.617}
v = est[est.outcome == 'volshare'].set_index('group')
tab = pd.DataFrame({'N': v.n_sec, 'close bin (pp)': v.close, 'close window (pp)': v.close_window,
                    'SE': v.close_window_se, 'Europe open (pp/bin)': v.open,
                    'base share 11:30 (%)': v.base_share_1130,
                    'paper close window': pd.Series(paper)})
display(tab.round(3))
print('ADR paper excluding 2026: 2.93pp — the right comparison for our 2020-2025 sample.')
r = est[est.outcome == 'rvshare'].set_index('group')
print(f"Realized-variance share, close window: ADRs {r.loc['European ADRs','close_window']:.2f}pp (paper 2.28), "
      f"U.S. stocks {r.loc['U.S. stocks','close_window']:.3f}pp (paper 0.189)")
a = est[est.outcome == 'amihud'].set_index('group')
print(f"Log |return| per dollar, close bin: ADRs {a.loc['European ADRs','close']:.2f} (paper -0.64), "
      f"U.S. stocks {a.loc['U.S. stocks','close']:.3f} (paper about -0.033)")""")

md("""## 5. Minute-level: each ADR peaks at its own home close

At one-minute resolution the ADR spike should sit at 11:34 New York time on normal days and 12:34 on mismatch days — 16:34 London time in both, the last minute of the London/Xetra/Euronext closing call (uncross 16:35). Novartis (SIX, ends 17:30 CET), Novo Nordisk (Copenhagen, 17:00 CET) and Equinor (Oslo, 16:25 CET) should peak earlier, at their own auctions.""")

code("""mp = load_csv('minute_profiles.csv')
adr19 = "ASML AZN BP BTI BUD DEO EQNR GSK HSBC NGG NVO NVS PHG RELX RIO SAP SNY STM UL".split()
g = mp[mp.ticker.isin(adr19)].groupby(['mismatch', 'minute']).share.mean().reset_index()
fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharey=True)
for mm, lab in [(False, 'normal days'), (True, 'mismatch days')]:
    s = g[g.mismatch == mm]
    axes[0].plot(s.minute, s.share, label=lab)
    axes[1].plot(s.minute + (240 if mm else 300), s.share, label=lab)
axes[0].set_xlabel('New York time'); axes[0].set_title('European ADRs, 1-minute volume share — New York clock')
axes[1].set_xlabel('London time'); axes[1].set_title('Same data — London clock (curves should coincide)')
for ax in axes:
    ax.set_ylabel('% of daily volume'); ax.legend()
    ticks = range(600, 841, 30) if ax is axes[0] else range(900, 1141, 30)
    ax.set_xticks(list(ticks)); ax.set_xticklabels([hhmm(t) for t in ticks])
plt.tight_layout(); plt.show()
adr = load_csv('adr_table.csv')
adr['peak normal (NY)'] = adr.peak_min_normal_ny.map(hhmm)
adr['peak mismatch (NY)'] = adr.peak_min_mismatch_ny.map(hhmm)
display(adr[['ticker', 'peak normal (NY)', 'peak mismatch (NY)', 'close_window_main', 'close_window_home']].round(2))
print(f"ADRs peaking exactly one hour later on mismatch days: "
      f"{int((adr.peak_min_mismatch_ny - adr.peak_min_normal_ny == 60).sum())} of {len(adr)} (paper: 19 of 19)")""")

md("## 6. Robustness: every spell, both seasons, placebos")

code("""sp = load_csv('spell_estimates.csv'); pl = load_csv('placebo.csv')
fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharey=False)
for ax, gname in zip(axes, ['European ADRs', 'U.S. stocks']):
    s = sp[(sp.group == gname) & sp.spell.str.contains('spring|autumn')]
    ax.bar(range(len(s)), s.close_window, yerr=1.96*s.close_window_se, capsize=3)
    ax.axhline(0, color='k', lw=0.8); ax.set_title(gname)
    ax.set_xticks(range(len(s))); ax.set_xticklabels([x.replace(' ', '\\n') for x in s.spell], fontsize=9)
    ax.set_ylabel('close window (pp)')
fig.suptitle('Close-window estimate by spell (95% CI, week-clustered)', fontsize=14)
plt.tight_layout(); plt.show()
display(sp[~sp.spell.str.contains('spring|autumn')].round(3))
display(pl.round(3))
print('Placebos shift every mismatch date by 35 calendar days; paper finds estimates close to zero.')""")

md("""## 7. Application: VWAP volume curves

A VWAP algorithm schedules trades along a historical intraday volume curve, usually on the local (New York) clock — which puts the ADR spike an hour early on mismatch days. Following the paper's Table 11: static curve = average shares of normal days among the previous 60 sample days; calendar-aware curve adds the group's mismatch-minus-normal profile (10:30–13:30) estimated from earlier spells only (ours: earlier spells in 2020–2025; paper: from 2011). Misallocated volume is half the L1 distance between forecast and actual shares; tracking error is |forecast-weighted bin VWAP − day VWAP|.""")

code("""vw = load_csv('vwap.csv'); display(vw.round(2))
print('Paper Table 11 (2020-2026): ADRs misallocated 23.82 -> 22.89%, |tracking error| 5.33 -> 5.02bp;')
print('VGK 28.39 -> 27.64%, 2.96 -> 2.94bp; U.S. stocks ~17.01 -> 17.01%, 6.63 -> 6.61bp.')""")

md(f"""## 8. Results vs paper

| Quantity | Paper (2020–2026, Polygon) | Ours (2020–2025, free bars) |
|---|---:|---:|
| ADR close window | 3.137pp (SE 0.106); **2.93pp excl. 2026** | {adr:.3f}pp (SE {adr_se:.3f}) |
| U.S. stock close window | 0.193pp (SE 0.018) | {us:.3f}pp (SE {us_se:.3f}) |
| ADR peak minute | 11:34 normal / 12:34 mismatch, 19/19 ADRs | see §5 |
| Spells positive | 14/14 both groups | see §6 (12 spells) |
| Placebos (±35d) | ≈ 0 | see §6 |
| VWAP ADR misallocation | 23.82% → 22.89% | see §7 |

Non-comparabilities: sample ends 2025 (2026's unusually large spike excluded — compare with 2.93pp); vendor differs; META/ELV include pre-rename bars; VWAP aware-profile estimated in-sample from 2020, not 2011. See DATA.md.

## 9. Verdict

The effect replicates: the European close is a real, sharply timed volume event in New York, huge for European ADRs and small but precise for U.S. stocks with no European listing, and it moves with the European clock exactly as the design predicts. It is a volume-pattern fact, not a tradable signal — the paper's return-reversal tests are weak (a few bp, not shown profitable after costs) and the practical use is execution: a calendar-aware VWAP curve misallocates about a percentage point less ADR volume on mismatch days and cuts tracking error by a few tenths of a bp. Cheap to fix, recurring 13–20 days a year, worth little per order. Caveats: the design identifies the European clock as a bundle (cash close, closing auctions, index-futures settlement, end of the European working day move together); who trades is not identified; our analogue inherits the paper's 2026 convenience-sample universe.""")
nb.cells = C
nbf.write(nb, "when_europe_closes.ipynb")
print(len(C), "cells")
