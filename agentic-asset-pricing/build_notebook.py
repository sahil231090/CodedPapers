"""Build + execute teaching notebook; HTML via nbconvert if available."""
import base64, contextlib, io, os, subprocess, sys
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output
HERE=os.path.dirname(os.path.abspath(__file__)); CELLS=[]
md=lambda s: CELLS.append(new_markdown_cell(s.strip()))
code=lambda s: CELLS.append(new_code_cell(s.strip()))
md(r"""
# Agentic Asset Pricing
## Ding, Giesecke, Pan & Pelger (SSRN 7831418) — replication + labelled analogue

**Question.** An agentic AI searches thousands of return predictors and
reports the best. When does a discovery deserve belief? Three things
break classical multiple testing: the hypothesis family is the random
outcome of adaptive search, multiplicity lives in the attempts (not the
reported list), and the LLM may remember the test data.

**Paper's answer.** Certification protocol: (1) boundary at LLM training
cutoff, unrestricted search before, candidates registered; (2) each
candidate bets on its daily score, evidence account $E\leftarrow E(1+\lambda X)$
(an e-value, anytime valid); (3) closed e-BH (discovery, FDR) and
e-Holm (strict, FWER) lists with error control conditional on the
realised search, any dependence, read any day. Simulations: hurdle t>3
false-discovers in 97% of null worlds, protocol ~2%, power retained.
Empirical: 46/50 discovery, 18/50 strict on 542 post-cutoff days.

**Ours.** Simulation arm replicated at score level (2,000 worlds/world);
empirical arm is a labelled JKP analogue (platform/candidates/CRSP not
public) certifying 0/50 — signal strength gap, not procedure failure.
See `DATA.md` first for design/deviations.
""")
code(r"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':12,'figure.figsize':(10,5)})
# locate results (repo layout or Colab: upload results/ beside notebook)
base='.' if os.path.exists('results/table1_simulation.csv') else 'agentic-asset-pricing'
tab=pd.read_csv(f'{base}/results/table1_simulation.csv')
print(tab.shape); tab.head()
""")
md(r"""
## 1. Protocol in equations
Null $H_{0r}: E[X_{r,t+1}\mid\mathcal H_t]\le0$ every origin, ledger
$\mathcal H_t$ includes the search. Account $E_{r,T}=1$,
$E_{r,t+1}=E_{r,t}(1+\lambda_{r,t}X_{r,t+1})$, stake predictable,
cap 0.9, score bounded (five-sigma clip). Ville: $P(\sup_u E_u\ge1/\alpha\mid\mathcal H_T)\le\alpha$.
Closure: list $L$ certified iff for every hypothetical null set $J$,
$\bar E_J \ge f_J(L)/\alpha$ — FDR loss $|L\cap J|/\max(|L|,1)$ gives
closed e-BH, FWER loss $1\{|L\cap J|\ge1\}$ gives e-Holm:
$E_r \ge 1/\alpha+\sum_{j:E_j<1/\alpha}(1/\alpha-E_j)$.
Deadline stake eq. (10) targets $h=M/(\alpha(k+1))$.
""")
code(r"""
# Worked example: one candidate, mean score 0.01, sd 0.06, five-sigma scale
rng=np.random.default_rng(1); T=542
for mu,label in [(0.0,'null'),(0.005,'weak'),(0.01,'strong')]:
    x=np.clip(rng.normal(mu,0.06,(2000,T))/(5*0.06),-1,1)
    E=np.ones(2000); sup=np.ones(2000)
    for t in range(T):
        lam=0.8
        E*= (1+lam*x[:,t]); sup=np.maximum(sup,E)
    print(label,'median E_T',round(float(np.median(E)),3),'P(sup>=10)',round(float((sup>=10).mean()),3))
""")
md("## 2. Simulation: Table 1 worlds A/B/C (ours vs paper)")
code(r"""
piv=tab.pivot_table(index='label',columns='world',values='estimate')
paper=tab.pivot_table(index='label',columns='world',values='paper_table1')
order=['Protocol discovery (closed e-BH, end)','Protocol strict (e-Holm, end)',
'Protocol strict (e-Holm, union over daily reads)','Ablation fresh-window t, BH',
'Ablation fresh-window t, BY','Ablation fresh-window t, Holm',
'Current practice in-sample hurdle t>3','Current practice in-sample BH (registered)']
fig,axes=plt.subplots(1,3,figsize=(13,5),sharey=True)
for ax,w,title in zip(axes,['A','B','C'],['A: false discovery','B: power persists','C: power halves']):
    y=np.arange(len(order))
    ax.barh(y,piv.loc[order,w],height=.55,label='ours')
    ax.scatter(paper.loc[order,w],y,color='black',zorder=5,label='paper')
    ax.axvline(0.10,color='red',ls='--'); ax.set_title(title); ax.set_xlim(0,1.05)
axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels(order,fontsize=9)
axes[0].invert_yaxis(); axes[0].legend()
plt.tight_layout(); plt.show()
print(piv.loc[order].round(3))
""")
md(r"""
In-sample practice declares discoveries almost always under the null;
protocol keeps false rate ≪0.10 including daily reads; power 84%→56%
when edge halves, matching fresh-window BY. Fresh window does most
work; e-accounts add anytime + conditional validity.
""")
code(r"""
cond=pd.read_csv(f'{base}/results/conditional.csv')
c=cond[(cond.world=='A')]
print(c.pivot_table(index='procedure',columns='backtest_quality_quartile',values='conditional_rate').round(3))
""")
md("## 3. Empirical labelled analogue: JKP top-50, boundary Oct 2023")
code(r"""
summ=pd.read_csv(f'{base}/results/empirical_summary.csv'); print(summ.to_string())
cand=pd.read_csv(f'{base}/results/empirical_candidates.csv')
print(cand.sort_values('account_end_five_sigma',ascending=False).head(10).to_string())
""")
code(r"""
path=pd.read_csv(f'{base}/results/empirical_accounts_path.csv',index_col=0,parse_dates=True)
fig,ax=plt.subplots(figsize=(11,5))
for c in path.columns: ax.plot(path.index,np.maximum(path[c],1e-4),lw=.7,alpha=.6)
ax.set_yscale('log'); ax.axhline(500,color='red',ls='--',label='first-cert target 500')
ax.axhline(10,color='grey',ls=':',label='alone 10'); ax.axhline(1,color='black',lw=.8)
ax.set_ylabel('evidence account (log)'); ax.set_title('JKP analogue accounts: 0 certified (paper family: 46 discovery / 18 strict)')
ax.legend(); plt.tight_layout(); plt.show()
print('median end account',float(path.iloc[-1].median()),'max',float(path.iloc[-1].max()))
""")
md(r"""
## 4. Verdict
Simulation/protocol replicates: adaptive search destroys in-sample
corrections (97–100% false), protocol controls error conditional on
search and retains power. Empirical 46/18 not replicable free; JKP
analogue 0/50 even with leakage — known factors didn't repeat
2023–2025 and deadline betting overbets low-Sharpe signals. Certificate
≠ novelty, persistence, or profit after costs. Not tradable as stated.
Full numbers: `RESULTS.md`; design/deviations: `DATA.md`.
""")
nb=new_notebook(cells=CELLS,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
# execute locally capturing stdout + figures
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
g={'__name__':'__main__'}; os.chdir(HERE)
for cell in nb.cells:
    if cell.cell_type!='code': continue
    buf=io.StringIO(); plt.close('all')
    with contextlib.redirect_stdout(buf):
        exec(compile(cell.source,'<cell>','exec'),g)
    outs=[]
    if buf.getvalue(): outs.append(new_output('stream',name='stdout',text=buf.getvalue()))
    for n in plt.get_fignums():
        b=io.BytesIO(); plt.figure(n).savefig(b,format='png',dpi=150,bbox_inches='tight')
        outs.append(new_output('display_data',data={'image/png':base64.b64encode(b.getvalue()).decode()},metadata={}))
    plt.close('all'); cell.outputs=outs; cell.execution_count=1
nbformat.write(nb,os.path.join(HERE,'agentic_asset_pricing.ipynb'))
print('notebook cells',len(nb.cells),'errors 0')
for exe in ([sys.executable,'-m','nbconvert'],['/tmp/nbvenv/bin/jupyter','nbconvert']):
    try:
        r=subprocess.run(exe+['--to','html','agentic_asset_pricing.ipynb','--output','agentic_asset_pricing.html'],cwd=HERE,capture_output=True,text=True,timeout=180)
        print('nbconvert',r.returncode,r.stderr[-300:]); break
    except Exception as e: print('nbconvert unavailable',e)
