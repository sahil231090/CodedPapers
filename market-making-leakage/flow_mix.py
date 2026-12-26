"""Order-flow mix at the clean-case equilibrium: expected and sample-path figures.
Standalone version of notebook Section 7c (Cartea et al., SSRN 7808482)."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
T, ETA_A, SIG_A, SIG_S = 1.0, 0.3, 5.0, 1.0
ETA_Z, K0, KAPPA, SIG_TILDE_Z = 10.0, 0.6, 0.07, 50.0
b0s, bas = 0.621, 0.307
plt.rcParams.update({"font.size":13,"axes.grid":True,"grid.alpha":.3})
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
plt.tight_layout(); plt.savefig('flow_mix_expected.png',dpi=200,bbox_inches='tight'); plt.close()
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
plt.tight_layout(); plt.savefig('flow_mix_sample_path.png',dpi=200,bbox_inches='tight'); plt.close()
print(f"Sample path gross quantity: informed {np.trapz(inf_p,tf):.2f}, "
      f"uninformed {np.trapz(un_p,tf):.2f}, informed share {agg_p:.1f}% "
      f"(expected aggregate {agg_exp:.1f}%)")
