"""Standalone script version of market_making_leakage.ipynb (Cartea et al., SSRN 7808482)."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import minimize

rng = np.random.default_rng(7)
plt.rcParams.update({'figure.figsize':(10,6),'font.size':13,'axes.grid':True,'grid.alpha':.3,
                     'axes.titlesize':15,'legend.fontsize':11})

# Benchmark parameters (paper, Section 6)
T, ETA_A, SIG_A, SIG_S = 1.0, 0.3, 5.0, 1.0
ETA_Z, K0, KQ, KAPPA, SIG_TILDE_Z = 10.0, 0.6, 0.4, 0.07, 50.0
print(f"T={T}, eta_alpha={ETA_A}, sigma_alpha={SIG_A}, kappa0={KAPPA}, sigma_tilde_Z={SIG_TILDE_Z}")
print(f"A(0) = (1-exp(-eta*T))/eta = {(1-np.exp(-ETA_A*T))/ETA_A:.3f}  <- value of a unit of today's signal")

dt, nsteps, npaths = 0.002, 500, 4000
tt = np.linspace(0, T, nsteps+1)
alpha = np.zeros((npaths, nsteps+1)); S = np.zeros_like(alpha)
for i in range(nsteps):
    alpha[:,i+1] = alpha[:,i] - ETA_A*alpha[:,i]*dt + SIG_A*np.sqrt(dt)*rng.standard_normal(npaths)
    S[:,i+1] = S[:,i] + alpha[:,i]*dt + SIG_S*np.sqrt(dt)*rng.standard_normal(npaths)
A = (1-np.exp(-ETA_A*(T-tt)))/ETA_A

fig, ax = plt.subplots(1,3,figsize=(15,5.5))
for j in range(6): ax[0].plot(tt, alpha[j], lw=1.2)
ax[0].axhline(0,color='k',lw=.8); ax[0].set_title(r'Signal paths $\alpha_t$'); ax[0].set_xlabel('t')
for j in range(6): ax[1].plot(tt, S[j], lw=1.2)
ax[1].set_title(r'Fundamental price $S_t$ ($S_0=0$)'); ax[1].set_xlabel('t')
ax[2].plot(tt, A, lw=2.5); ax[2].set_title(r'$A(t)$: value of a unit of signal'); ax[2].set_xlabel('t')
ax[2].annotate(f'A(0)={A[0]:.2f}', (0,A[0]), xytext=(8,-18), textcoords='offset points')
plt.tight_layout(); plt.show()
print(f"Simulated sd(alpha_T)={alpha[:,-1].std():.2f}; theory sqrt(sigma_a^2/(2 eta) (1-exp(-2 eta T)))="
      f"{np.sqrt(SIG_A**2/(2*ETA_A)*(1-np.exp(-2*ETA_A*T))):.2f}")

a_grid = np.linspace(-6,6,200)
fig, ax = plt.subplots(1,2,figsize=(14,6), sharey=True)
for ba in [0,0.15,0.30,0.60]:
    ax[0].plot(a_grid, 0.52+ba*a_grid, lw=2, label=fr'ask $\delta^+$, $\beta^\alpha$={ba}')
    ax[0].plot(a_grid, -(0.52-ba*a_grid), lw=1, ls='--')
ax[0].axhline(0,color='k',lw=.8); ax[0].set_xlabel(r'signal $\alpha$'); ax[0].set_ylabel('quote displacement from $S$')
ax[0].set_title('Signal skew shifts both quotes (dashed = bid)'); ax[0].legend()
for qm in [-4,-2,0,2,4]:
    ax[1].plot(a_grid, 0.52+0.30*a_grid-0.19*qm, lw=2, label=fr'$Q^M$={qm}')
ax[1].axhline(0,color='k',lw=.8); ax[1].set_xlabel(r'signal $\alpha$')
ax[1].set_title(r'Ask $\delta^+$ vs inventory ($\beta^Q=0.19$): short $\Rightarrow$ quotes up'); ax[1].legend()
plt.tight_layout(); plt.show()

fig, ax = plt.subplots(1,2,figsize=(14,6))
b0g = np.linspace(0,2,100)
for bq in [0,0.1,0.19,0.3]:
    ax[0].plot(b0g, 8.5*np.exp(-(K0*b0g+KQ*bq)), lw=2, label=fr'$\beta^Q$={bq}')
ax[0].set_xlabel(r'half-spread $\beta^0$'); ax[0].set_ylabel(r'$\mathbb{E}[O_T]$')
ax[0].set_title('Expected uninformed flow'); ax[0].legend()
Z = np.zeros(nsteps+1)
for i in range(nsteps):
    Z[i+1] = Z[i]-ETA_Z*Z[i]*dt + SIG_TILDE_Z*np.exp(-K0*0.52)*np.sqrt(dt)*rng.standard_normal()
ax[1].plot(tt, Z, lw=1.2); ax[1].fill_between(tt, np.maximum(Z,0), color='tab:green', alpha=.4, label=r'buy speed $\nu^{U,+}$')
ax[1].fill_between(tt, np.minimum(Z,0), color='tab:red', alpha=.4, label=r'sell speed $-\nu^{U,-}$')
ax[1].set_xlabel('t'); ax[1].set_title(r'One uninformed-flow path $Z_t$'); ax[1].legend()
plt.tight_layout(); plt.show()

def speed(a, t, b0=0.52, ba=0.30):
    At = (1-np.exp(-ETA_A*(T-t)))/ETA_A
    return np.maximum((At-ba)*a-b0,0)/(2*KAPPA), np.maximum(-(At-ba)*a-b0,0)/(2*KAPPA)

fig, ax = plt.subplots(1,2,figsize=(14,6))
for t in [0,0.3,0.6,0.9]:
    vp,_ = speed(a_grid,t); ax[0].plot(a_grid, vp, lw=2, label=f't={t}')
ax[0].set_xlabel(r'signal $\alpha$'); ax[0].set_ylabel(r'buy speed $\nu^+$')
ax[0].set_title(r'Informed buy speed ($\beta^0$=0.52, $\beta^\alpha$=0.30)'); ax[0].legend()
AA, TT = np.meshgrid(a_grid, tt[::10])
VP = np.maximum(((1-np.exp(-ETA_A*(T-TT)))/ETA_A-0.30)*AA-0.52,0)/(2*KAPPA)
im = ax[1].pcolormesh(AA, TT, VP, shading='auto', cmap='viridis')
ax[1].set_xlabel(r'signal $\alpha$'); ax[1].set_ylabel('t'); ax[1].set_title(r'$\nu^+(\alpha,t)$: edge decays with horizon')
fig.colorbar(im, ax=ax[1]); plt.tight_layout(); plt.show()
print(f"At alpha=4, t=0: buy speed with beta^alpha=0 is {speed(4,0,ba=0)[0]:.1f}, "
      f"with beta^alpha=0.30 is {speed(4,0)[0]:.1f}")

# Adjoint path in the clean case: Y_t = A(t) alpha_t, vs the signal itself
j = 3
fig, ax = plt.subplots(figsize=(11,6))
ax.plot(tt, alpha[j], lw=1.5, label=r'signal $\alpha_t$')
ax.plot(tt, A*alpha[j], lw=2.5, label=r'adjoint $Y_t^I=A(t)\alpha_t$ (marginal inventory value)')
ax.axhline(0,color='k',lw=.8); ax.set_xlabel('t'); ax.legend()
ax.set_title('Backward process in the clean case: future drift, discounted by horizon')
plt.tight_layout(); plt.show()

_t = np.linspace(0,T,2001)
_A = (1-np.exp(-ETA_A*(T-_t)))/ETA_A
_VBASE = SIG_TILDE_Z**2*(1-np.exp(-2*ETA_Z*_t))/(2*ETA_Z)

def performances(b0, ba, sig_a=SIG_A):
    b0=max(b0,0.0)
    # Corollary 4.4: returns (J^M, J^I, uninformed profit), clean case
    ea2 = sig_a**2/(2*ETA_A)*(1-np.exp(-2*ETA_A*_t))
    ft = _A-ba; sd = np.abs(ft)*np.sqrt(ea2)
    z = np.where(sd>0, -b0/np.where(sd>0,sd,1), -np.inf)
    ji = np.trapz((ft**2*ea2+b0**2)*norm.cdf(z)-b0*sd*norm.pdf(z), _t)/(2*KAPPA)
    v = _VBASE*np.exp(-2*K0*b0)
    un = np.trapz(KAPPA*v+2*b0*np.sqrt(v/(2*np.pi)), _t)
    return un-ji, ji, un

def optimise(sig_a=SIG_A, with_signal=True):
    if with_signal:
        r = minimize(lambda x:-performances(x[0],x[1],sig_a)[0],[0.5,0.3],
                     method='L-BFGS-B',bounds=[(0,3),(0,1.5)])
        return (r.x[0],r.x[1]), -r.fun
    r = minimize(lambda x:-performances(x[0],0,sig_a)[0],[0.9],method='Nelder-Mead')
    return (r.x[0],0.0), -r.fun

(b0s,bas), jm_s = optimise(); (b0n,_), jm_n = optimise(with_signal=False)
res = pd.DataFrame([
    ['with signal', b0s, bas, jm_s, performances(b0s,bas)[1], performances(b0s,bas)[2]],
    ['without signal', b0n, 0.0, jm_n, performances(b0n,0)[1], performances(b0n,0)[2]],
], columns=['regime','beta0*','beta_alpha*','J^M','J^I (adverse selection)','uninformed profit'])
print(res.round(3).to_string(index=False))
print(f"\nShadow price p_alpha (beta^Q=0) = {jm_s-jm_n:.3f}")
print("Paper Table 1 (beta^Q also optimised): (0.471, 0.301, beta^Q=0.065) vs (0.948, beta^Q=0.191), p=1.236")
jm_paper = performances(0.520,0.313)[0]
print(f"J^M at paper Table 2 point (0.520,0.313) = {jm_paper:.3f}, "
      f"{100*(jm_s-jm_paper)/jm_s:.2f}% below our optimum -> beta0 is flat, beta_alpha is pinned down")

fig, ax = plt.subplots(1,2,figsize=(14,6.5))
b0g2, bag = np.linspace(0.05,1.8,80), np.linspace(0,0.7,70)
grid = np.array([[performances(x,y)[0] for x in b0g2] for y in bag])
cs = ax[0].contourf(b0g2,bag,grid,levels=24,cmap='viridis')
ax[0].plot(b0s,bas,'r*',ms=16,label=f'ours ({b0s:.2f},{bas:.2f})')
ax[0].plot(0.52,0.313,'wo',ms=8,label='paper Table 2 (0.52,0.31)')
ax[0].set_xlabel(r'half-spread $\beta^0$'); ax[0].set_ylabel(r'signal skew $\beta^\alpha$')
ax[0].set_title(r'$J^M(\beta^0,\beta^\alpha)$ clean case: note the flat ridge in $\beta^0$'); ax[0].legend()
fig.colorbar(cs,ax=ax[0])
prof = [max(performances(x,y)[0] for x in np.linspace(0,2,121)) for y in bag]
ax[1].plot(bag,prof,lw=2.5); ax[1].axvline(bas,color='r',ls='--',label=fr'optimal $\beta^\alpha$={bas:.2f}')
ax[1].axhline(jm_n,color='grey',ls=':',label='no signal')
ax[1].set_xlabel(r'$\beta^\alpha$ (half-spread re-optimised)'); ax[1].set_ylabel(r'$J^M$')
ax[1].set_title('Skew too little / too much both cost her'); ax[1].legend()
plt.tight_layout(); plt.show()

from matplotlib.animation import FuncAnimation, PillowWriter
from IPython.display import HTML

def perf_leak(b0, ba):
    # eps_I=inf, eps_M=0: ba>0 -> he recovers alpha (clean case);
    # ba=0 exactly -> he knows nothing, J^I=0, J^M = uninformed profit
    jm, ji, un = performances(b0, ba)
    return (un, 0.0, un) if ba == 0 else (jm, ji, un)

def coord_ascent(start, lock_ba=False, leak=False, n=18):
    f = perf_leak if leak else performances
    b0, ba = start; sb, sa = 0.35, 0.12; pts = []
    for _ in range(n):
        pts.append((b0, ba)); cur = f(b0, ba)[0]; best = None
        for c in [(b0+sb,ba),(b0-sb,ba),(b0,ba+sa),(b0,ba-sa),
                  (b0+sb,ba+sa),(b0-sb,ba+sa),(b0+sb,ba-sa),(b0-sb,ba-sa)]:
            if c[0] < 0 or c[1] < 0 or c[1] > 0.75 or (lock_ba and c[1] != 0): continue
            v = f(c[0], c[1])[0]
            if v > cur + 1e-9 and (best is None or v > best[2]): best = (c[0], c[1], v)
        if best: b0, ba = best[0], best[1]
        else: sb *= 0.55; sa *= 0.55
    pts.append((b0, ba)); return pts

s1 = coord_ascent((1.9, 0.0), lock_ba=True)          # stage 1: beta0 only
s2 = coord_ascent(s1[-1])                            # stage 2: unlock skew
pts3 = []
minimize(lambda x: -performances(x[0], x[1])[0], [1.7, 0.65], method='Nelder-Mead',
         callback=lambda xk: pts3.append(tuple(xk)),
         options={'maxiter': 60, 'xatol': 0.002, 'fatol': 0.0005})
s3 = [(1.7, 0.65)] + pts3                            # stage 3: joint, far corner
s4 = coord_ascent((1.7, 0.65), leak=True) + [(0.35, 0.0), (0.0, 0.0)]  # stage 4: leak
for name, s in [('1 no signal', s1), ('2 unlock skew', s2), ('3 joint', s3), ('4 leak', s4)]:
    f = perf_leak if name.startswith('4') else performances
    print(name, 'ends at beta0=%.3f beta_alpha=%.3f  J^M=%.3f' % (*s[-1], f(*s[-1])[0]))

b0g3, bag3 = np.linspace(0, 2, 81), np.linspace(0, 0.75, 61)
grid_clean = np.array([[performances(x, y)[0] for x in b0g3] for y in bag3])
grid_leak = grid_clean.copy()
grid_leak[0, :] = [perf_leak(x, 0.0)[0] for x in b0g3]  # bright boundary row

stages = [
 ("1 · No signal: optimise β⁰ only (βᵅ = 0)", s1, False,
  "wider spread deters flow,\nbut protects vs adverse selection"),
 ("2 · Unlock skew βᵅ", s2, False,
  "skew taxes his edge directly:\nβ⁰ collapses as βᵅ rises"),
 ("3 · Joint optimum from a far corner", s3, False,
  "flat ridge in β⁰;\nβᵅ ≈ 0.31 is pinned down"),
 ("4 · Leak limit εI=∞, εM=0", s4, True,
  "any βᵅ>0 publishes α;\noptimum jumps to βᵅ=0, β⁰=0"),
]
frames = []
for si, (_, pts, _, _) in enumerate(stages):
    idx = sorted(set(np.linspace(0, len(pts)-1, min(len(pts), 10)).round().astype(int)))
    frames += [(si, int(i)) for i in idx] + [(si, len(pts)-1)]  # +1 hold frame

fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=50)
im = ax.imshow(grid_clean, origin='lower', extent=[0, 2, 0, 0.75], aspect='auto',
               cmap='viridis', vmin=2, vmax=8.4)
fig.colorbar(im, ax=ax, label=r'$J^M$')
line, = ax.plot([], [], 'w-', lw=2.5)
dot, = ax.plot([], [], 'o', color='#ff4757', ms=10, mec='w')
ax.set_xlabel(r'half-spread $\beta^0$'); ax.set_ylabel(r'signal skew $\beta^\alpha$')
txt = ax.text(0.02, 0.97, '', transform=ax.transAxes, va='top', color='w', fontsize=12,
              bbox=dict(boxstyle='round', fc='black', alpha=0.55, ec='none'))

def update(fr):
    si, i = frames[fr]; title, pts, lk, note = stages[si]
    im.set_data(grid_leak if lk else grid_clean)
    xs = [p[0] for p in pts[:i+1]]; ys = [p[1] for p in pts[:i+1]]
    line.set_data(xs, ys); dot.set_data([xs[-1]], [ys[-1]])
    jm, ji, un = (perf_leak if lk else performances)(xs[-1], ys[-1])
    ax.set_title(title, fontsize=15)
    txt.set_text(f"iter {i}:  β⁰={xs[-1]:.3f}  βᵅ={ys[-1]:.3f}\n"
                 f"Jᴹ={jm:.3f} = uninformed {un:.2f} − Jᴵ {ji:.2f}\n{note}")
    return line, dot, txt, im

anim = FuncAnimation(fig, update, frames=len(frames), interval=220, blit=False)
try:  # GIF for GitHub/README (JS players are stripped there); higher dpi than jshtml
    fig.set_dpi(110); anim.save('optimisation_walkthrough.gif', writer=PillowWriter(fps=6))
    fig.set_dpi(55); print('saved optimisation_walkthrough.gif')
except Exception as e:
    print('GIF save skipped:', e)
html = anim.to_jshtml()
plt.close(fig)
HTML(html)

# Expected order-flow mix at the clean-case optimum (analytic, Gaussian)
b0f, baf = float(b0s), float(bas)          # 0.621, 0.307 from Section 7
tf = np.linspace(0, T, 1001)
Af = (1-np.exp(-ETA_A*(T-tf)))/ETA_A
sd_alpha = SIG_A*np.sqrt((1-np.exp(-2*ETA_A*tf))/(2*ETA_A))
s_edge = np.abs(Af-baf)*sd_alpha           # sd of (A-beta_alpha)*alpha_t
# E[max(|X|-b0,0)]/(2*kappa), X~N(0,s^2)  =  [s*phi(b0/s)-b0*Phi(-b0/s)]/kappa
exp_inf = np.where(s_edge>1e-12,
                   (s_edge*norm.pdf(b0f/np.maximum(s_edge,1e-12))
                    - b0f*norm.cdf(-b0f/np.maximum(s_edge,1e-12)))/KAPPA, 0.0)
vol_Z = SIG_TILDE_Z*np.exp(-K0*b0f)        # kappa = kappa0 in the clean case
sd_Z = vol_Z*np.sqrt((1-np.exp(-2*ETA_Z*tf))/(2*ETA_Z))
exp_un = np.sqrt(2/np.pi)*sd_Z             # E|Z_t|
share_exp = 100*exp_inf/np.maximum(exp_inf+exp_un, 1e-12); share_exp[0] = 0
agg_exp = np.trapz(exp_inf, tf)/(np.trapz(exp_inf, tf)+np.trapz(exp_un, tf))*100
# Exact Var(S_t): S_t = int alpha + sigma_S W, alpha OU from 0 (Gaussian)
var_S = (SIG_A**2/ETA_A**2)*(tf - 2*(1-np.exp(-ETA_A*tf))/ETA_A
                             + (1-np.exp(-2*ETA_A*tf))/(2*ETA_A)) + SIG_S**2*tf
z90 = norm.ppf(0.90)

fig, ax = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
ax[0].fill_between(tf, 0, share_exp, color='#c0392b', alpha=.9, label='Informed')
ax[0].fill_between(tf, share_exp, 100, color='#2471a3', alpha=.85, label='Uninformed')
ax[0].set_ylim(0, 100); ax[0].set_ylabel('Share (%)'); ax[0].legend(loc='center right')
ax[0].set_title(f'1 - Expected stacked order-flow mix (aggregate {agg_exp:.1f}% informed)')
ax[1].plot(tf, exp_inf, color='#c0392b', lw=2.5, label=r'$\mathbb{E}[\nu^++\nu^-]$ informed')
ax[1].plot(tf, exp_un, color='#2471a3', lw=2.5, label=r'$\mathbb{E}|Z_t|$ uninformed')
ax[1].set_ylabel('Quantity / time'); ax[1].legend(loc='center right')
ax[1].set_title('2 - Expected absolute order flows')
l1, = ax[2].plot(tf, np.zeros_like(tf), color='#c0392b', lw=2, label=r'$\mathbb{E}[\alpha_t]=0$')
ax[2].fill_between(tf, -z90*sd_alpha, z90*sd_alpha, color='#c0392b', alpha=.18,
                   label=r'$\alpha_t$ 10-90% band')
ax2 = ax[2].twinx()
l2, = ax2.plot(tf, np.zeros_like(tf), color='#1e8449', lw=2, label=r'$\mathbb{E}[S_t]=0$')
ax2.fill_between(tf, -z90*np.sqrt(var_S), z90*np.sqrt(var_S), color='#1e8449', alpha=.18,
                 label=r'$S_t$ 10-90% band')
ax[2].set_ylabel(r'$\alpha_t$', color='#c0392b'); ax2.set_ylabel(r'$S_t$', color='#1e8449')
ax[2].set_xlabel('Time t (horizon T=1)')
ax[2].set_title('3 - Alpha signal and fundamental mid price: mean and 10-90% bands')
h1, lab1 = ax[2].get_legend_handles_labels(); h2, lab2 = ax2.get_legend_handles_labels()
ax[2].legend(h1+h2, lab1+lab2, loc='upper left', fontsize=10)
plt.tight_layout(); plt.show()
print(f"Expected gross quantity: informed {np.trapz(exp_inf,tf):.2f}, "
      f"uninformed {np.trapz(exp_un,tf):.2f}, informed share {agg_exp:.1f}%")
for tq in [0.25, 0.5, 0.75, 0.99]:
    i = np.argmin(abs(tf-tq)); print(f"  t={tq}: expected informed share {share_exp[i]:.1f}%")

# One sample path (seeded): stacked mix, absolute flows, alpha and price
rng_f = np.random.default_rng(11)
dtf = tf[1]-tf[0]
alpha_p = np.zeros_like(tf); Z_p = np.zeros_like(tf)
for i in range(1, len(tf)):
    alpha_p[i] = (alpha_p[i-1]*np.exp(-ETA_A*dtf)
                  + SIG_A*np.sqrt((1-np.exp(-2*ETA_A*dtf))/(2*ETA_A))*rng_f.standard_normal())
    Z_p[i] = (Z_p[i-1]*np.exp(-ETA_Z*dtf)
              + vol_Z*np.sqrt((1-np.exp(-2*ETA_Z*dtf))/(2*ETA_Z))*rng_f.standard_normal())
S_p = np.cumsum(alpha_p*dtf) + SIG_S*np.cumsum(np.sqrt(dtf)*rng_f.standard_normal(len(tf)))
inf_p = np.maximum(np.abs((Af-baf)*alpha_p)-b0f, 0)/(2*KAPPA)
un_p = np.abs(Z_p)
share_p = 100*inf_p/np.maximum(inf_p+un_p, 1e-12)
agg_p = np.trapz(inf_p, tf)/(np.trapz(inf_p, tf)+np.trapz(un_p, tf))*100

fig, ax = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
ax[0].fill_between(tf, 0, share_p, color='#c0392b', alpha=.9, label='Informed')
ax[0].fill_between(tf, share_p, 100, color='#2471a3', alpha=.85, label='Uninformed')
ax[0].set_ylim(0, 100); ax[0].set_ylabel('Share (%)'); ax[0].legend(loc='center right')
ax[0].set_title(f'1 - Stacked order-flow mix, one sample path (aggregate {agg_p:.1f}% informed)')
ax[1].plot(tf, inf_p, color='#c0392b', lw=2, label='Informed gross speed')
ax[1].plot(tf, un_p, color='#2471a3', lw=1.4, alpha=.85, label=r'Uninformed gross speed $|Z_t|$')
ax[1].set_ylabel('Quantity / time'); ax[1].legend(loc='upper right')
ax[1].set_title('2 - Absolute order flows')
l1, = ax[2].plot(tf, alpha_p, color='#c0392b', lw=2, label=r'Signal $\alpha_t$')
ax[2].axhline(0, color='k', lw=.8); ax[2].set_ylabel(r'$\alpha_t$', color='#c0392b')
ax2 = ax[2].twinx()
l2, = ax2.plot(tf, S_p, color='#1e8449', lw=2, label=r'Fundamental mid $S_t$')
ax2.set_ylabel(r'$S_t$', color='#1e8449')
ax[2].set_xlabel('Time t (horizon T=1)')
ax[2].set_title('3 - Alpha signal and fundamental mid price')
ax[2].legend(handles=[l1, l2], loc='upper left')
plt.tight_layout(); plt.show()
print(f"Sample path gross quantity: informed {np.trapz(inf_p,tf):.2f}, "
      f"uninformed {np.trapz(un_p,tf):.2f}, informed share {agg_p:.1f}% "
      f"(expected aggregate {agg_exp:.1f}%)")

sigmas = np.linspace(0,6,25)
shadow = [optimise(s)[1]-optimise(s,with_signal=False)[1] for s in sigmas]
b0_nosig = [optimise(s,with_signal=False)[0][0] for s in sigmas]
fig, ax = plt.subplots(1,2,figsize=(14,6))
ax[0].plot(sigmas,shadow,lw=2.5); ax[0].plot(5,jm_s-jm_n,'ro',ms=9)
ax[0].annotate(f'benchmark: p={jm_s-jm_n:.2f}',(5,jm_s-jm_n),xytext=(-150,12),textcoords='offset points')
ax[0].set_xlabel(r'signal volatility $\sigma_\alpha$'); ax[0].set_ylabel(r'shadow price $p_\alpha$')
ax[0].set_title(r'Value of the signal (paper Fig. 4, $\beta^Q=0$)')
ax[1].plot(sigmas,b0_nosig,lw=2.5)
ax[1].set_xlabel(r'$\sigma_\alpha$'); ax[1].set_ylabel(r'optimal $\beta^0$ without signal')
ax[1].set_title('No signal: more informative alpha -> wider spread (paper Fig. 5)')
plt.tight_layout(); plt.show()

def simulate(b0, ba, bq, npaths=3000, seed=11):
    r = np.random.default_rng(seed)
    QI = np.zeros(npaths); QU = np.zeros(npaths); Z = np.zeros(npaths); al = np.zeros(npaths)
    JI = np.zeros(npaths); JM = np.zeros(npaths)
    for i in range(nsteps):
        At = A[i]
        vp = np.maximum(At*al-b0-ba*al-bq*QU-2*bq*QI,0)/(2*KAPPA)
        vm = np.maximum(-At*al-b0+ba*al+bq*QU+2*bq*QI,0)/(2*KAPPA)
        QM = -QI-QU
        dp = b0+ba*al-bq*QM; dm = b0-ba*al+bq*QM
        vup, vum = np.maximum(Z,0), np.maximum(-Z,0)
        JI += (-(dp+KAPPA*vp)*vp-(dm+KAPPA*vm)*vm+al*QI)*dt
        JM += ((dp+KAPPA*vp)*vp+(dm+KAPPA*vm)*vm+(dp+KAPPA*vup)*vup+(dm+KAPPA*vum)*vum
               -al*(QI+QU))*dt
        QI += (vp-vm)*dt; QU += Z*dt
        Z += -ETA_Z*Z*dt + SIG_TILDE_Z*np.exp(-(K0*b0+KQ*bq))*np.sqrt(dt)*r.standard_normal(npaths)
        al += -ETA_A*al*dt + SIG_A*np.sqrt(dt)*r.standard_normal(npaths)
    return JM.mean(), JM.std()/np.sqrt(npaths), JI.mean()

rows=[]
for label,b0,ba,bq in [('no signal, betaQ=0',0.948,0,0),
                       ('no signal, betaQ=0.191 (paper opt)',0.948,0,0.191),
                       ('with signal (paper opt)',0.471,0.301,0.065),
                       ('with signal, betaQ=0',0.471,0.301,0)]:
    jm,se,ji = simulate(b0,ba,bq); rows.append([label,b0,ba,bq,jm,se,ji])
sim = pd.DataFrame(rows,columns=['regime','beta0','beta_alpha','betaQ','J^M (MC approx)','se','J^I'])
print(sim.round(3).to_string(index=False))
print("\nRead: turning on betaQ without the signal recovers part of the signal's value;")
print("with the signal, betaQ adds much less. (Approximation: levels not comparable to quadrature.)")

def riccati(eps):
    # posterior variance P_t for one noisy signal (paper eq. 47)
    if np.isinf(eps): return SIG_A**2/(2*ETA_A)*(1-np.exp(-2*ETA_A*_t))
    P = np.zeros_like(_t); h = _t[1]-_t[0]
    f = lambda x: -2*ETA_A*x+SIG_A**2-(SIG_A**2-ETA_A*x)**2/(SIG_A**2+eps**2)
    for i in range(len(_t)-1):
        k1=f(P[i]); k2=f(P[i]+h*k1/2); k3=f(P[i]+h*k2/2); k4=f(P[i]+h*k3)
        P[i+1]=P[i]+h*(k1+2*k2+2*k3+k4)/6
    return P

def riccati_dual(em, ei):
    if np.isinf(ei): return riccati(em)
    if np.isinf(em): return riccati(ei)
    P=np.zeros_like(_t); h=_t[1]-_t[0]; s=em**2+ei**2; den=SIG_A**2*s+em**2*ei**2
    f=lambda x:-2*ETA_A*x+SIG_A**2-(SIG_A**2-ETA_A*x)**2*s/den
    for i in range(len(_t)-1):
        k1=f(P[i]); k2=f(P[i]+h*k1/2); k3=f(P[i]+h*k2/2); k4=f(P[i]+h*k3)
        P[i+1]=P[i]+h*(k1+2*k2+2*k3+k4)/6
    return P

# Simulate filters: epsM=0.5 (her signal good), epsI=3 (his poor) -> leak valuable to him
em, ei = 0.5, 3.0
PM, PI, PD = riccati(em), riccati(ei), riccati_dual(em,ei)
gain = lambda P,e: (SIG_A**2-ETA_A*np.interp(tt,_t,P))/(SIG_A**2+e**2)
gM, gI = gain(PM,em), gain(PI,ei)
Pd = np.interp(tt,_t,PD); den = SIG_A**2*(em**2+ei**2)+em**2*ei**2
gD_M = (SIG_A**2-ETA_A*Pd)*ei**2/den; gD_I = (SIG_A**2-ETA_A*Pd)*em**2/den

npaths2=2000
al=np.zeros(npaths2); hM=np.zeros(npaths2); hI=np.zeros(npaths2); hD=np.zeros(npaths2)
err={k:[] for k in ['M','I','D']}
path={k:np.zeros(nsteps+1) for k in ['a','M','I','D']}
for i in range(nsteps):
    da = -ETA_A*al*dt + SIG_A*np.sqrt(dt)*rng.standard_normal(npaths2)
    dYM = da + em*np.sqrt(dt)*rng.standard_normal(npaths2)
    dYI = da + ei*np.sqrt(dt)*rng.standard_normal(npaths2)
    hM += -ETA_A*hM*dt + gM[i]*(dYM+ETA_A*hM*dt)
    hI += -ETA_A*hI*dt + gI[i]*(dYI+ETA_A*hI*dt)
    hD += -ETA_A*hD*dt + gD_M[i]*(dYM+ETA_A*hD*dt) + gD_I[i]*(dYI+ETA_A*hD*dt)
    al += da
    if i%50==0:
        err['M'].append(np.mean((al-hM)**2)); err['I'].append(np.mean((al-hI)**2)); err['D'].append(np.mean((al-hD)**2))
    path['a'][i+1],path['M'][i+1],path['I'][i+1],path['D'][i+1]=al[0],hM[0],hI[0],hD[0]

fig, ax = plt.subplots(1,2,figsize=(14,6))
ax[0].plot(tt,path['a'],lw=2,label=r'true $\alpha_t$')
ax[0].plot(tt,path['M'],lw=1.5,label=r'her filter $\hat\alpha^{\varepsilon_M}$, $\varepsilon_M$=0.5')
ax[0].plot(tt,path['I'],lw=1.5,label=r'his filter $\hat\alpha^{\varepsilon_I}$, $\varepsilon_I$=3')
ax[0].plot(tt,path['D'],lw=2,ls='--',label='dual filter (what leak gives him)')
ax[0].set_xlabel('t'); ax[0].legend(); ax[0].set_title('One path: filters vs truth')
ax[1].plot(_t,PM,label=r'$P^{\varepsilon_M}$'); ax[1].plot(_t,PI,label=r'$P^{\varepsilon_I}$')
ax[1].plot(_t,PD,label=r'$P^{\varepsilon_M,\varepsilon_I}$ dual')
ax[1].set_xlabel('t'); ax[1].set_ylabel('posterior variance'); ax[1].legend()
ax[1].set_title('Riccati error variances'); plt.tight_layout(); plt.show()
print(f"Terminal RMSE: hers={np.sqrt(err['M'][-1]):.2f} (theory {np.sqrt(PM[-1]):.2f}), "
      f"his={np.sqrt(err['I'][-1]):.2f} (theory {np.sqrt(PI[-1]):.2f}), "
      f"dual={np.sqrt(err['D'][-1]):.2f} (theory {np.sqrt(PD[-1]):.2f})")

_vara = SIG_A**2/(2*ETA_A)*(1-np.exp(-2*ETA_A*_t))
_cache={}
def _P(e):
    if e not in _cache: _cache[e]=riccati(e)
    return _cache[e]
def _PD(a,b):
    if (a,b) not in _cache: _cache[(a,b)]=riccati_dual(a,b)
    return _cache[(a,b)]

def JM_noisy(b0, ba, em, ei):
    b0=max(b0,0.0)
    varM = _vara-_P(em)
    if ba>0:  # leak on: his estimate is the dual filter
        varG = _A**2*(_vara-_PD(em,ei)) + ba**2*varM - 2*_A*ba*varM
    else:     # no leak: his estimate is his own filter
        varG = _A**2*(_vara-_P(ei))
    sd=np.sqrt(np.maximum(varG,0))
    z=np.where(sd>0,-b0/np.where(sd>0,sd,1),-np.inf)
    ji=np.trapz((varG+b0**2)*norm.cdf(z)-b0*sd*norm.pdf(z),_t)/(2*KAPPA)
    v=_VBASE*np.exp(-2*K0*b0)
    return np.trapz(KAPPA*v+2*b0*np.sqrt(v/(2*np.pi)),_t)-ji

paper = {(0.5,0.5):1.410,(0.5,1):1.379,(0.5,3):1.077,(0.5,5):0.752,
         (1,0.5):1.361,(1,1):1.347,(1,3):1.076,(1,5):0.754,
         (3,0.5):0.918,(3,1):0.930,(3,3):0.878,(3,5):0.670}
rows=[]
for (ei_,em_),pp in paper.items():
    r=minimize(lambda x:-JM_noisy(x[0],x[1],em_,ei_),[0.52,0.31],
               method='L-BFGS-B',bounds=[(0,3),(0.001,1.5)])
    r0=minimize(lambda x:-JM_noisy(x[0],0,em_,ei_),[0.9],method='Nelder-Mead')
    rows.append([ei_,em_,-r.fun+r0.fun,pp,-r.fun+r0.fun-pp,r.x[0],r.x[1]])
tab=pd.DataFrame(rows,columns=['eps_I','eps_M','shadow ours','shadow paper','diff','beta0*','beta_alpha*'])
print(tab.round(3).to_string(index=False))
print(f"\nMean diff {tab['diff'].mean():+.3f}: quadrature shadow prices run ~0.1 below the paper's,")
print("while beta_alpha* matches theirs (~0.31) and beta0* sits higher on the flat ridge (theirs 0.52).")
print("Pattern matches, including eps_I=3: shadow rises eps_M 0.5->1 (noisier signal leaks less).")

fig, ax = plt.subplots(1,2,figsize=(14,6.5))
for ei_ in [0.5,1,3]:
    sub=tab[tab.eps_I==ei_]
    ax[0].plot(sub.eps_M,sub['shadow ours'],'o-',lw=2.5,label=fr'ours $\varepsilon_I$={ei_}')
    ax[0].plot(sub.eps_M,sub['shadow paper'],'s--',lw=1.5,label=fr'paper $\varepsilon_I$={ei_}')
ax[0].set_xlabel(r'her noise $\varepsilon_M$'); ax[0].set_ylabel(r'shadow price $p_{\alpha,\varepsilon}$')
ax[0].set_title('Leakage grid vs paper Table 2'); ax[0].legend(ncol=2)
for em_ in [0.5,5]:
    sub=tab[tab.eps_M==em_]
    ax[1].plot(sub.eps_I,sub['shadow ours'],'o-',lw=2.5,label=fr'$\varepsilon_M$={em_}')
ax[1].set_xlabel(r'his noise $\varepsilon_I$'); ax[1].set_ylabel(r'$p_{\alpha,\varepsilon}$')
ax[1].set_title('Noisier his signal -> her information worth less'); ax[1].legend()
plt.tight_layout(); plt.show()

bag2=np.linspace(0.02,0.7,35)
jm_forced=[max(JM_noisy(x,y,0.0,np.inf) for x in np.linspace(0,2,81)) for y in bag2]
jm_base=max(JM_noisy(x,0,0.0,np.inf) for x in np.linspace(0,2,81))
fig, ax = plt.subplots(figsize=(11,6.5))
ax.plot(bag2,jm_forced,'o-',lw=2.5,label=r'forced $\beta^\alpha>0$ (leak on)')
ax.axhline(jm_base,color='grey',ls=':',lw=2,label=r'$\beta^\alpha=0$ exactly (no leak)')
ax.set_xlabel(r'signal skew $\beta^\alpha$'); ax.set_ylabel(r'$J^M$ ($\beta^0$ re-optimised)')
ax.set_title(r'$\varepsilon_I=\infty,\ \varepsilon_M=0$: any use of perfect information destroys value')
ax.legend(); plt.tight_layout(); plt.show()
print(f"Baseline J^M={jm_base:.3f}; best forced beta_alpha>0 gives {max(jm_forced):.3f}; shadow price = 0")

un_at = lambda b0: np.trapz(KAPPA*_VBASE*np.exp(-2*K0*b0)
                             +2*b0*np.sqrt(_VBASE*np.exp(-2*K0*b0)/(2*np.pi)),_t)
print(f"Time-varying beta_alpha(t)=A(t), beta0=0: J^M = uninformed profit = {un_at(0):.3f}, J^I = 0")
print(f"Constant beta_alpha optimum (clean case):  J^M = {jm_s:.3f}")
print(f"No signal:                                  J^M = {jm_n:.3f}")
print(f"\nShadow price would jump {jm_s-jm_n:.2f} -> {un_at(0)-jm_n:.2f} if skew could track A(t).")
print("Caveat: with noisy signals beta_alpha(t)=A(t) would still leak her filter;")
print("the shut-down is exact only when she observes alpha perfectly.")