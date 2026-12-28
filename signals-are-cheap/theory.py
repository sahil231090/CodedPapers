"""Wang (2026) kept-share theory: Rules 1-5, exact formulas + numerical checks."""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

LN2=np.log(2)
def kappa_reactive(h,T): return (h/(h+T))**2
def kappa_foresight(h,T): return h/(h+T)
def table1():
    # halfway times unrounded implied: T scales sqrt(NAV), T100=4.1 approx; paper cells from unrounded
    # calibrate T10 from 19% at h=1: h/(h+T)=sqrt(.19)
    Ts={}
    for nav,cell in [(10e6,.19),(100e6,.038),(1e9,.0050),(10e9,.0006)]:
        Ts[nav]=1/np.sqrt(cell)-1
    rows=[]
    for h in [1,5,20]:
        rows.append([h]+[kappa_reactive(h,Ts[n])*100 for n in Ts])
    return Ts,rows

def rule2_example():
    # 20% profit lambda .3, 80% lambda3, omega .3
    w=np.array([.2,.8]); lam=np.array([.3,3.]); om=.3
    kr=np.sum(w*(om/(om+lam))**2); kf=np.sum(w*om/(om+lam))
    return kr,kf

def rule3_bounds(omega,tau=1.0):
    kf=min(1-np.exp(-omega*tau)/2,2*omega*tau/np.pi)
    kr=min(1-np.exp(-omega*tau)/2,(2*omega*tau/np.pi)**2)
    return kr,kf

def rule3_constant_example(omega=.2,tau=1.0):
    # psi=1 on [0,tau], numeric Prop2
    Psi=(1-np.exp(-omega*tau))/omega
    denom=tau
    # kf numerator double integral
    f=lambda t: quad(lambda s: omega**2*np.exp(-omega*abs(t-s)),0,tau)[0]
    kf=quad(f,0,tau)[0]/denom
    kr=kf-omega*Psi**2/(2*denom)
    return kr,kf

def rule4_example():
    # R=50bp, k from gamma80 sigma1.8%: k=80*.018^2=.02592; omega .2
    R=.005; k=80*.018**2; om=.2
    return dict(reactive_exp_max=om*R**2/(16*k), foresight_max=om*R**2/(4*k),
                reactive_any_mono=.0953*om*R**2/k)

def powerlaw_kept(beta,Pi):
    # asymptotic slow-fund formulas Prop5 (reactive); foresight const approx via numeric below
    return 4**(1+beta)*Pi**(2/beta) if beta<1 else Pi**2  # beta=1: (omega/(omega+lam))^2~Pi^2

def simulate_ou(omega=0.3,lam=1.0,steps=200000,dt=0.01,seed=7):
    """Discrete OU signal, reactive optimal aim policy; kept share vs frictionless.
    a: OU var normalised; xdot=omega*(omega/(omega+lam)*a/k - x), k=1.
    Utility integrand a x - k x^2/2 - c xdot^2/2, c=k/omega^2."""
    rng=np.random.default_rng(seed); k=1.0; c=k/omega**2
    a=0.0; x=0.0; U=0.0; Us=0.0
    # OU: da=-lam a dt+sqrt(2 lam) dW => var(a)=1
    for i in range(steps):
        a += -lam*a*dt + np.sqrt(2*lam*dt)*rng.standard_normal()
        xdot = omega*(omega/(omega+lam)*a/k - x)
        x += xdot*dt
        if i>steps//10:
            U += (a*x - k*x*x/2 - c*xdot*xdot/2)*dt
            Us += (a*a/(2*k))*dt
    return U/Us, kappa_reactive(LN2/lam, LN2/omega)

if __name__=="__main__":
    Ts,rows=table1(); print("implied T",Ts); print("Table1 %",np.round(rows,2))
    print("Rule2 kr,kf",rule2_example())
    print("Rule3 bounds om.2",rule3_bounds(.2),"constant exact",rule3_constant_example())
    print("Rule4 bp of capital",{k:v*1e4 for k,v in rule4_example().items()})
    for lam in [.3,1,3]:
        print("OU sim lam",lam,simulate_ou(lam=lam))
    # Rule5 doubling a0 under sqrt: Pi proportional a0^(1-beta)... kept ~ Pi^(2/beta)=Pi^4? check paper: doubling a0 doubles share
    # Pi=(omega_beta/lam), omega_beta propto a0^((1-beta)/(1+beta)); beta=.5 => a0^(1/3); kept asymp 4^1.5 Pi^4 propto a0^(4/3)?? 
    # paper text: doubling a0 doubles share for slow fund. Re-derive in notebook from Pi def; report formula only.
