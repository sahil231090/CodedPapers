import nbformat as nbf
nb=nbf.v4.new_notebook(metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}})
C=[]
def md(s): C.append(nbf.v4.new_markdown_cell(s))
def code(s): C.append(nbf.v4.new_code_cell(s))
md("""# Signals Are Cheap, Trading Is Not — Wang (SSRN 7734982)

**Question.** A backtest reports what a signal earns if trading were free. What fraction — the *kept share* — survives the fund's own price impact?

**Answer in one line.** It is a race between two clocks: signal half-life $h$ vs fund halfway time $T$. A reacting fund keeps $(h/(h+T))^2$; equal speeds keep 25%, three-times-slower keeps 6.25%.

Data build: see [DATA.md](DATA.md). Theory is exact; empirics are a labelled free-data analogue (paper: CRSP 2011–2025; here: AlphaPilot daily incl. delisted, events 2017–2025).""")
code("""import numpy as np, pandas as pd, matplotlib.pyplot as plt
plt.rcParams.update({'figure.figsize':(9,5.2),'font.size':13,'axes.grid':True,'grid.alpha':.3})
LN2=np.log(2)
def kappa_r(h,T): return (h/(h+T))**2
def kappa_f(h,T): return h/(h+T)
print('equal speeds reactive',kappa_r(1,1),' foresight',kappa_f(1,1))
print('3x slower reactive',kappa_r(1,3))""")
md("""## 1. The model
Position $x_t$ (fraction of capital), signal $a_t$ (expected residual return/day), residual vol $\\sigma$, risk aversion $\\gamma$, quadratic trading cost $(c/2)\\dot x_t^2$:
$$U[x]=E\\int\\left(a_tx_t-\\tfrac{k}{2}x_t^2-\\tfrac{c}{2}\\dot x_t^2\\right)dt,\\quad k=\\gamma\\sigma^2$$
Cost-free target $a_t/k$, profit $U^*=\\int a_t^2/(2k)$. Kept share $\\kappa=U/U^*$.
Fund speed $\\omega=\\sqrt{k/c}$, halfway time $T=\\ln2/\\omega$. Signal $a_0e^{-\\lambda t}$, half-life $h=\\ln2/\\lambda$.
Optimal reactive policy aims at fraction $h/(h+T)$ of target and closes the gap at rate $\\omega$ — it averages the fading target over its own trading horizon.""")
code("""# Dummy example: h=1 day, T=3 days. Aim fraction and kept share.
h,T=1,3
print(f"aim fraction h/(h+T)={h/(h+T):.2f}, foresight kept={kappa_f(h,T):.1%}, reactive kept={kappa_r(h,T):.2%}")
t=np.linspace(0,8,400)
fig,ax=plt.subplots()
ax.plot(t,np.exp(-LN2*t/h),label='signal (half-life 1d)')
ax.plot(t,(h/(h+T))*(1-np.exp(-LN2*t/T))*np.exp(-LN2*t/h)*2,label='reactive position (scaled)')
ax.set_xlabel('days');ax.set_ylabel('signal / position');ax.legend();ax.set_title('Being slow costs twice: slowness x surprise');plt.show()""")
md("## 2. Rule 1 — Table 1 replicated")
code("""# Halfway times implied by paper's unrounded cells; T ~ sqrt(NAV)
Ts={10:1.29,100:4.13,1000:13.14,10000:39.82}
rows={f'${n}M (T={T:.1f}d)':[kappa_r(h,T)*100 for h in [1,5,20]] for n,T in Ts.items()}
tab=pd.DataFrame(rows,index=['h=1d','h=5d','h=20d']).round(2)
paper=pd.DataFrame({10:[19,63,88],100:[3.8,30,69],1000:[0.50,7.6,36],10000:[0.06,1.2,11]},index=tab.index)
print('ours (%)');display(tab);print('paper (%)');display(paper)
h=np.logspace(-1,1.7,200)
fig,ax=plt.subplots()
for n,T in Ts.items(): ax.plot(h,kappa_r(h,T)*100,label=f'${n}M')
ax.set_xscale('log');ax.set_xlabel('signal half-life (days)');ax.set_ylabel('kept share (%)')
ax.legend();ax.set_title('Kept share vs signal half-life, by fund size');plt.show()""")
md("""## 3. Rule 2 — you keep the slow part
Mixture of decay rates with cost-free profit weights $w_j$: $\\kappa_r=\\sum w_j(\\omega/(\\omega+\\lambda_j))^2$.
Paper example: 20% of profit at $\\lambda=0.3$, 80% at $\\lambda=3$, $\\omega=0.3$ → $\\kappa_r=5.7\\%$, 88% of it from the slow minority.""")
code("""w=np.array([.2,.8]);lam=np.array([.3,3.]);om=.3
parts=w*(om/(om+lam))**2
print(f'kappa_r={parts.sum():.1%}, slow share of kept={parts[0]/parts.sum():.0%} (paper 5.7%, 88%)')""")
md("""## 4. Rule 3 — duration alone caps the share
Opportunity confined to window $\\tau$: $\\kappa_f\\le1-e^{-\\omega\\tau/2}$, $\\kappa_r\\le\\min(1-e^{-\\omega\\tau/2},(2\\omega\\tau/\\pi)^2)$.
Paper example $\\omega=0.2,\\tau=1$: bounds 9.52% / 1.62%, exact constant-shape 9.37% / 1.15%.""")
code("""om,tau=.2,1
kf=1-np.exp(-om*tau/2);kr=min(kf,(2*om*tau/np.pi)**2)
print(f'bounds foresight {kf:.2%}, reactive {kr:.2%} (paper 9.52%, 1.62%)')""")
md("""## 5. Rule 4 — a fast signal has a dollar price tag
Total opportunity $R$: reactive exponential $U_r\\le\\omega R^2/(16k)$, foresight $\\le\\omega R^2/(4k)$.
Paper example $R=50$bp, $\\gamma=80,\\sigma=1.8\\%,\\omega=0.2$: at most 0.12bp of capital reactive, 0.48bp foresight. With $c\\propto$ NAV, dollar profit saturates as fund grows.""")
code("""R=.005;k=80*.018**2;om=.2
print(f'reactive max {om*R**2/(16*k)*1e4:.2f}bp, foresight max {om*R**2/(4*k)*1e4:.2f}bp of capital')""")
md("""## 6. Rule 5 — square-root impact: big signals traded harder
Power-law cost $(c_\\beta/(1+\\beta))|\\dot x|^{1+\\beta}$, $\\beta=1/2$ square-root law. Kept share depends on one number $\\Pi=\\omega_\\beta/\\lambda$ with effective speed rising in signal size $a_0$; doubling $a_0$ doubles a slow reacting fund's kept share. Quadratic cost matched at one trade size understates large opportunities — in the paper the sqrt-law share exceeds the quadratic 'bound' in 81% of cells (up to 4.1x).""")
code("""# OU simulation validates Rule 1 dynamically
rng=np.random.default_rng(7)
def sim(omega,lam,steps=200000,dt=.01):
    a=x=U=Us=0.0;k=1;c=k/omega**2
    for i in range(steps):
        a+=-lam*a*dt+np.sqrt(2*lam*dt)*rng.standard_normal()
        xd=omega*(omega/(omega+lam)*a-x);x+=xd*dt
        if i>steps//10:
            U+=(a*x-k*x*x/2-c*xd*xd/2)*dt;Us+=a*a/2*dt
    return U/Us
for lam in [.3,1,3]:
    print(f'lambda={lam}: simulated {sim(.3,lam):.3f} vs formula {kappa_r(LN2/lam,LN2/.3):.3f}')""")
md("""## 7. Empirical analogue — large overnight moves
Paper design: overnight return net of size-group average $>3\\times$ forecast residual vol; response = same-session reversal share $m_0$. Estimation 2011–2022: $m_0=5.5\\%$ (t=5.7, 44,933 events), 31bp; holdout 2023–25: 0.3% (t=0.2).
Here: AlphaPilot daily incl. delisted (see DATA.md), events 2017–2022 estimation / 2023–25 holdout, residual vs cross-sectional median, 60d rolling vol. Labelled analogue, not CRSP.""")
code("""import os
def load_csv(name):
    for p in [f'results/{name}',f'https://raw.githubusercontent.com/sahil231090/CodedPapers/main/signals-are-cheap/results/{name}']:
        try: return pd.read_csv(p)
        except Exception: pass
    raise FileNotFoundError(name)
summ=load_csv('event_summary.csv');display(summ.round(2))
fig,ax=plt.subplots()
p=summ[summ.group=='Pooled']
ax.bar(p['sample'],p.m0,yerr=np.abs(p.m0/p.t),capsize=6)
ax.axhline(5.5,color='r',ls='--',label='paper estimation 5.5%');ax.axhline(0,color='k',lw=.8)
ax.set_ylabel('reversal share m0 (%)');ax.legend();ax.set_title('Same-session reversal: estimation vs holdout');plt.show()""")
md("## 8. Dollars: saturation")
code("""doll=load_csv('dollars.csv');display(doll)
fig,ax=plt.subplots()
ax.plot(doll.nav/1e6,doll.cost_free/1e6,'o-',label='cost-free')
ax.plot(doll.nav/1e6,doll.quadratic/1e6,'o-',label='kept, quadratic')
ax.plot(doll.nav/1e6,doll.sqrt_law/1e6,'o-',label='kept, sqrt law')
ax.set_xscale('log');ax.set_yscale('log');ax.set_xlabel('fund size ($M)');ax.set_ylabel('$M/year')
ax.legend();ax.set_title('Kept dollars saturate; cost-free dollars scale with fund');plt.show()""")
md("""## 9. Results vs paper

| Quantity | Paper | Ours (analogue) |
|---|---:|---:|
| Table 1 kept shares | 19/3.8/0.50/0.06% at h=1d | identical to rounding |
| Rule 2 example | 5.7%, 88% slow | 5.66%, 88% |
| Rule 3 bounds | 9.52% / 1.62% | 9.52% / 1.62% |
| Rule 4 example | 0.12 / 0.48bp | 0.12 / 0.48bp |
| Estimation $m_0$ | 5.5% (t=5.7), 31bp, 44,933 ev (2011–22) | 3.85% (t=3.2), 23.6bp, 22,134 ev (2017–22) |
| Holdout $m_0$ | 0.3% (t=0.2), 15,033 ev | −0.69% (t=−0.44), 13,872 ev |
| $100M kept | $1.5M/yr quad, $1.4M sqrt vs $122M free (1.2%) | $0.28M quad, $0.42M sqrt vs $24M free (1.15%) |

## 10. Verdict
Theory replicates exactly and is the durable contribution: kept share is governed by $h/(h+T)$, squared for a reacting fund. Empirically the reversal exists in-sample in both datasets and vanishes in holdout in both. Tradability: even taking the in-sample reversal at face value, a $100M fund keeps ~1% of the backtest, dollars saturate with fund size, and spreads/fees (excluded) only worsen it. Not a tradable signal; a screening rule for backtests. Caveats: opening-print noise (~40% of reversal in paper), slow-minority tail not excluded by daily data, $\\gamma$ calibration arbitrary, no LLM strategy actually tested.""")
nb.cells=C
nbf.write(nb,"signals_are_cheap.ipynb")
print(len(C),"cells")
