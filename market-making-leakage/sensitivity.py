"""Theoretical parameter sensitivity (Corollary 4.4 quadrature, re-optimised per value)
+ animations. Run: python3 sensitivity.py  -> sensitivity.json, previews/, gifs/"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.stats import norm
from game import optimum_quad, performances_quad, BENCH, set_params

HERE=os.path.dirname(os.path.abspath(__file__))
SWEEPS={
 "SIG_A":      (np.linspace(3,8,11),   r"signal vol $\sigma_\alpha$", 5.0),
 "ETA_A":      (np.linspace(0.1,0.8,11), r"signal decay $\eta_\alpha$", 0.3),
 "K0":         (np.linspace(0.4,1.0,11), r"flow spread-sensitivity $k_0$", 0.6),
 "SIG_TILDE_Z":(np.linspace(35,70,11), r"uninformed vol $\tilde\sigma_Z$", 50.0),
 "KAPPA":      (np.linspace(0.035,0.14,11), r"book slope bound $\kappa_0$", 0.07),
 "T":          (np.linspace(0.75,1.5,11), r"horizon $T$", 1.0),
}
def sweep():
    out={}
    for k,(vals,label,bench) in SWEEPS.items():
        rows=[]
        for v in vals:
            # kappa0 sweep: hold uninformed vol at benchmark depth fixed (sigma_tilde ~ kappa0/kappa),
            # isolating homogeneity: betas invariant, payoffs scale as 1/kappa
            o=optimum_quad({k:float(v), "SIG_TILDE_Z":50.0*0.07/float(v)} if k=="KAPPA" else {k:float(v)})
            rows.append(dict(value=float(v),beta0=o["beta0"],beta_alpha=o["beta_alpha"],
                             JM=o["JM"],JI=o["JI"],shadow=o["shadow"],
                             JM_nosignal=o["JM_nosignal"],beta0_nosignal=o["beta0_nosignal"]))
            print(k,round(float(v),3),[round(rows[-1][x],3) for x in ("beta0","beta_alpha","JM","JI","shadow")],flush=True)
        out[k]=dict(label=label,bench=bench,rows=rows)
    json.dump(out,open(os.path.join(HERE,"sensitivity.json"),"w"),indent=1)
    return out

def figs(data):
    os.makedirs(os.path.join(HERE,"previews"),exist_ok=True)
    plt.rcParams.update({"font.size":12,"axes.grid":True,"grid.alpha":.3})
    for fname,series,ylabel,title in [
        ("sens_betas.png",[("beta0",r"$\beta^{0*}$ half-spread"),("beta_alpha",r"$\beta^{\alpha*}$ signal skew")],
         "optimal parameter","Optimal quote parameters vs game parameters (re-optimised, theory)"),
        ("sens_payoffs.png",[("JM",r"$J^{M*}$"),("JI",r"$J^{I*}$"),("shadow","shadow price")],
         "payoff","Equilibrium payoffs and shadow price vs game parameters (theory)")]:
        fig,axes=plt.subplots(2,3,figsize=(17,10),sharex=False)
        for ax,(k,d) in zip(axes.ravel(),data.items()):
            x=[r["value"] for r in d["rows"]]
            for key,lab in series:
                ax.plot(x,[r[key] for r in d["rows"]],"o-",lw=2.5,ms=5,label=lab)
            ax.axvline(d["bench"],color="k",ls="--",lw=1.5,label="benchmark")
            ax.set_xlabel(d["label"]); ax.set_ylabel(ylabel); ax.legend(fontsize=10)
        fig.suptitle(title,fontsize=16); plt.tight_layout()
        fig.savefig(os.path.join(HERE,"previews",fname),dpi=110); plt.close(fig)
        print("wrote previews/"+fname,flush=True)

def jm_grid(sig_a,b0g,bag):
    """Vectorised J^M(beta0,beta_alpha) at given sigma_alpha (benchmark else)."""
    p={**BENCH,"SIG_A":sig_a}; t=np.linspace(0,p["T"],801)
    A=(1-np.exp(-p["ETA_A"]*(p["T"]-t)))/p["ETA_A"]
    ea2=p["SIG_A"]**2/(2*p["ETA_A"])*(1-np.exp(-2*p["ETA_A"]*t))
    VB=p["SIG_TILDE_Z"]**2*(1-np.exp(-2*p["ETA_Z"]*t))/(2*p["ETA_Z"])
    B0,BA=np.meshgrid(b0g,bag); JM=np.zeros_like(B0)
    for i in range(len(t)):
        ft=A[i]-BA; sd=np.abs(ft)*np.sqrt(ea2[i])
        z=np.where(sd>0,-B0/np.where(sd>0,sd,1),-np.inf)
        ji=((ft**2*ea2[i]+B0**2)*norm.cdf(z)-B0*sd*norm.pdf(z))/(2*p["KAPPA"])
        v=VB[i]*np.exp(-2*p["K0"]*B0)
        un=p["KAPPA"]*v+2*B0*np.sqrt(v/(2*np.pi))
        JM+= (un-ji)*(t[1]-t[0])
    return JM

def gifs():
    os.makedirs(os.path.join(HERE,"gifs"),exist_ok=True)
    plt.rcParams.update({"font.size":12,"axes.grid":True,"grid.alpha":.3})
    # GIF 1: J^M contour + optimum as sigma_alpha sweeps 3 -> 8 -> 3
    b0g=np.linspace(0,2.0,81); bag=np.linspace(0,0.8,65)
    sigs=np.concatenate([np.linspace(3,8,21),np.linspace(8,3,21)[1:-1]])
    grids=[jm_grid(s,b0g,bag) for s in sigs]
    opts=[optimum_quad({"SIG_A":float(s)}) for s in sigs]
    vmin=min(g.min() for g in grids); vmax=max(g.max() for g in grids)
    fig,ax=plt.subplots(figsize=(9,7))
    def draw1(i):
        ax.clear(); cs=ax.contourf(b0g,bag,grids[i],levels=24,vmin=vmin,vmax=vmax,cmap="viridis")
        ax.plot(opts[i]["beta0"],opts[i]["beta_alpha"],"r*",ms=20,mec="k",label="optimum")
        ax.axhline(0.307,color="w",ls="--",lw=1.5)
        ax.set_xlabel(r"half-spread $\beta^0$"); ax.set_ylabel(r"signal skew $\beta^\alpha$")
        ax.set_title(rf"$J^M(\beta^0,\beta^\alpha)$ as signal vol $\sigma_\alpha$ = {sigs[i]:.1f}"
                     rf"  (optimum $\beta^{{0*}}$={opts[i]['beta0']:.2f}, $\beta^{{\alpha*}}$={opts[i]['beta_alpha']:.3f})")
        ax.legend(loc="upper right"); return []
    FuncAnimation(fig,draw1,frames=len(sigs),interval=160).save(
        os.path.join(HERE,"gifs","jm_surface_sigma_alpha.gif"),writer=PillowWriter(fps=6))
    plt.close(fig); print("gif1 done",flush=True)
    # GIF 2: informed speed + quotes as eta_alpha sweeps (beta re-optimised each frame)
    etas=np.concatenate([np.linspace(0.1,0.8,21),np.linspace(0.8,0.1,21)[1:-1]])
    alpha=np.linspace(-5,5,201); fig,axes=plt.subplots(1,2,figsize=(14,6),sharex=True)
    def draw2(i):
        eta=etas[i]; o=optimum_quad({"ETA_A":float(eta)})
        for ax in axes: ax.clear()
        for t,ls in [(0,"-"),(0.5,"--"),(0.9,":")]:
            A=(1-np.exp(-eta*(1-t)))/eta
            nu=np.maximum((A-o["beta_alpha"])*alpha-o["beta0"],0)/(2*0.07)
            axes[0].plot(alpha,nu,ls,lw=2.5,label=f"t={t}")
        axes[0].set_xlabel(r"signal $\alpha$"); axes[0].set_ylabel(r"buy speed $\nu^+$")
        axes[0].set_ylim(0,32); axes[0].legend(); axes[0].set_title("Informed buy speed (analytic best response)")
        axes[1].plot(alpha,o["beta0"]+o["beta_alpha"]*alpha,lw=2.5,label=r"ask $\delta^+$")
        axes[1].plot(alpha,-(o["beta0"]-o["beta_alpha"]*alpha),lw=2.5,label=r"bid $-\delta^-$")
        axes[1].axhline(0,color="k",lw=.8); axes[1].set_xlabel(r"signal $\alpha$")
        axes[1].set_ylabel("quote offset from fundamental"); axes[1].set_ylim(-3.2,3.2)
        axes[1].legend(); axes[1].set_title(rf"Quotes at optimum $\beta^{{0*}}$={o['beta0']:.2f}, $\beta^{{\alpha*}}$={o['beta_alpha']:.3f}")
        fig.suptitle(rf"Signal decay $\eta_\alpha$ = {eta:.2f}  ($J^M$={o['JM']:.2f}, shadow={o['shadow']:.2f})",fontsize=15)
        plt.tight_layout(); return []
    FuncAnimation(fig,draw2,frames=len(etas),interval=160).save(
        os.path.join(HERE,"gifs","speed_quotes_eta_alpha.gif"),writer=PillowWriter(fps=6))
    plt.close(fig); print("gif2 done",flush=True)

if __name__=="__main__":
    set_params(); data=sweep(); figs(data); gifs(); set_params()
    for root,_,fs in os.walk(os.path.join(HERE,"gifs")):
        for f in fs: print(f,os.path.getsize(os.path.join(root,f)))
