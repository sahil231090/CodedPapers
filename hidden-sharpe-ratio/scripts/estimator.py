"""Independent J=1 implementation of Chernov-Kelly-Malamud-Schwab (2026)
'The Hidden Sharpe Ratio' bounds, from Appendix J/K/L of the paper.

Point bounds: App. J.1 power sums over centred sample-covariance eigenvalues.
Upper bound / corner branch: App. K, Algorithm 2.
CLT: pivotal covariance via the kernel
    K(z1,z2) = [2 (Da)^2/Dc + Da + Db] / Dz,   Df = f(z2)-f(z1),
with a(z)=4z(theta-xi), b(z)=2z xi, c(z)=16 Z*(z); diagonal blocks are the
z1->z2 limits (App. H/I), off-diagonal blocks are kernel derivatives
d^p/dz1^p d^q/dz2^q K, computed exactly with 2-D Taylor jets.
Grid combination: App. L equicoordinate quantile (Monte Carlo).

z grid convention (authors' code / DATA_SOURCES.md trap):
    z_i = (P/T) * zrel_i * lbar,  lbar = tr(R'R/T)/P  (uncentred),
zrel in {1e-4,1e-3,1e-2,1e-1}.  Option zscale='paper' uses z=zrel*lbar_c.
"""
import numpy as np
from scipy.stats import norm

ZREL = np.array([1e-4, 1e-3, 1e-2, 1e-1])

# ---------- 1-D Taylor jets: coeff[k] = f^(k)(z0)/k! ----------
def jet_mul(a, b):
    n = len(a); out = np.zeros(n)
    for k in range(n):
        out[k] = np.dot(a[:k+1], b[k::-1])
    return out

def jet_div(a, b):
    n = len(a); out = np.zeros(n)
    for k in range(n):
        out[k] = (a[k] - np.dot(out[:k], b[k:0:-1])) / b[0]
    return out

def jet_const(v, n=5):
    out = np.zeros(n); out[0] = v; return out

# ---------- 2-D jets truncated (1,1): [f, fx, fy, fxy] ----------
def j2_mul(a, b):
    return np.array([a[0]*b[0],
                     a[1]*b[0] + a[0]*b[1],
                     a[2]*b[0] + a[0]*b[2],
                     a[3]*b[0] + a[1]*b[2] + a[2]*b[1] + a[0]*b[3]])

def j2_div(a, b):
    # solve q*b = a
    q = np.zeros(4)
    q[0] = a[0]/b[0]
    q[1] = (a[1] - q[0]*b[1])/b[0]
    q[2] = (a[2] - q[0]*b[2])/b[0]
    q[3] = (a[3] - q[1]*b[2] - q[2]*b[1] - q[0]*b[3])/b[0]
    return q

class HiddenSharpe:
    def __init__(self, R, zrel=ZREL, zscale='authors'):
        R = np.asarray(R, dtype=float)
        self.T, self.P = R.shape
        self.c = self.P / self.T
        mu = R.mean(0)
        # Uncentred second-moment spectrum (authors' formulation): the
        # resolvent/Stieltjes transform uses eigenvalues of R'R/T, and
        # theta(z)=mu'(zI+Sigma_c)^-1 mu is recovered from
        # theta_before=mu'(zI+R'R/T)^-1 mu via Sherman-Morrison,
        # theta = theta_before/(1-theta_before).  Using centred eigenvalues
        # in the resolvent instead breaks at small z when P>T (null space).
        _, sv, Vt = np.linalg.svd(R, full_matrices=False)
        lam = sv**2 / self.T
        q = Vt @ mu
        if self.P > self.T:
            lam = np.concatenate([lam, np.zeros(self.P - self.T)])
            q2 = np.concatenate([q**2, np.zeros(self.P - self.T)])
        else:
            q2 = q**2
        self.lam, self.q2 = lam, q2
        self.lbar_u = lam.mean()
        self.lbar_c = self.lbar_u - np.mean(mu**2)
        self.zrel = np.asarray(zrel, float)
        if zscale == 'authors':
            self.z = self.c * self.zrel * self.lbar_u
        elif zscale == 'paper':
            self.z = self.zrel * self.lbar_c
        else:
            raise ValueError(zscale)
        self._grid()

    def _jets_at(self, z):
        """a,b,c jets (order 4) and level quantities at penalty z."""
        P, c = self.P, self.c
        S = [np.sum((z + self.lam)**-k) for k in range(1, 6)]   # S1..S5
        Tk = [np.sum(self.q2 * (z + self.lam)**-k) for k in range(1, 6)]
        n = 5
        tb = np.array([(-1)**k * Tk[k] for k in range(n)])      # theta_before jet
        theta = jet_div(tb, jet_const(1.0, n) - tb)             # Sherman-Morrison
        S1 = np.array([(-1)**k * S[k] for k in range(n)])
        zjet = np.zeros(n); zjet[0] = z; zjet[1] = 1.0
        D = jet_const(1 - c, n) + (c / P) * jet_mul(zjet, S1)
        xi = jet_div(jet_const(1.0, n), D); xi[0] -= 1.0
        Zstar = jet_div(zjet, D)
        a = 4 * jet_mul(zjet, theta - xi)
        b = 2 * jet_mul(zjet, xi)
        cfun = 16 * Zstar
        thetad = jet_mul(D, theta + jet_const(1.0, n)); thetad[0] -= 1.0
        return dict(S=S, Tk=Tk, theta=theta, D=D, xi=xi, Zstar=Zstar,
                    a=a, b=b, c=cfun, thetad=thetad)

    def _grid(self):
        rows = []
        self.jets = [self._jets_at(z) for z in self.z]
        for zrel, z, J in zip(self.zrel, self.z, self.jets):
            B0 = J['thetad'][0]
            Z = J['Zstar'][0]; Zp = J['Zstar'][1]          # Z*'(z)
            B1_raw = -Z * J['thetad'][1] / Zp
            B0 = max(B0, 1.1e-8)
            B1 = float(np.clip(B1_raw, 0.001 * B0, 0.99 * B0))
            valid = True
            LB = B0 + B1 / (1 - B1 / B0) if valid else np.nan
            DJ = B0 + B1
            amin = (-B1 * Z + np.sqrt((B1 * Z)**2 + B1 * Z * DJ * self.lbar_u)) / DJ \
                if (DJ > 0 and B1 > 0) else np.nan
            Umin = (DJ + Z * B1 / amin) / (1 - amin / self.lbar_u) \
                if np.isfinite(amin) and amin < self.lbar_u else np.nan
            rows.append(dict(zrel=zrel, z=z, theta=J['theta'][0], xi=J['xi'][0],
                             Zstar=Z, Zp=Zp, B0=B0, B1=B1, B1_raw=B1_raw, clipped=bool(B1 != B1_raw), ratio=B1 / B0 if B0 else np.nan,
                             LB=LB, amin=amin, amin_lbar=amin / self.lbar_u, Umin=Umin,
                             valid=valid,
                             eig_gt_amin=int(np.sum(self.lam > amin)) if np.isfinite(amin) else -1))
        import pandas as pd
        self.grid = pd.DataFrame(rows)
        # Algorithm 2 corner rule: benchmark L2 = LB at smallest z
        self.L2 = self.grid.LB.iloc[0]
        self.corner = not bool(np.all(self.grid.Umin.values > self.L2))
        self.UB_grid = np.full(len(self.z), self.L2) if self.corner else self.grid.Umin.values.copy()
        self.LB_pt = np.nanmax(self.grid.LB.values)
        self.UB_pt = self.L2 if self.corner else np.nanmin(self.grid.Umin.values)
        self._clt()

    # ----- CLT covariance of (B0,B1) across grid -----
    def _sigma_diag(self, J):
        """Cov of sqrt(T)(Theta_d, Theta_d') at one z (kernel diagonal limits)."""
        def d(f, k):  # k-th derivative
            return np.math.factorial(k) * f[k] if hasattr(np, 'math') else __import__('math').factorial(k) * f[k]
        A = [d(J['a'], k) for k in range(4)]
        B = [d(J['b'], k) for k in range(4)]
        C = [d(J['c'], k) for k in range(4)]
        s00 = 2 * A[1]**2 / C[1] + A[1] + B[1]
        s01 = -A[1]**2 * C[2] / C[1]**2 + 2 * A[1] * A[2] / C[1] + 0.5 * (A[2] + B[2])
        s11 = (-A[1]**2 * C[3] / (3 * C[1]**2) + A[1]**2 * C[2]**2 / C[1]**3
               - 2 * A[1] * A[2] * C[2] / C[1]**2 + 2 * A[1] * A[3] / (3 * C[1])
               + A[2]**2 / C[1] + (A[3] + B[3]) / 6.0)
        return np.array([[s00, s01], [s01, s11]])

    def _kernel_block(self, i, j):
        """Cov of sqrt(T)(Theta_d,Theta_d') at z_i vs z_j."""
        if i == j:
            return self._sigma_diag(self.jets[i])
        Ji, Jj = self.jets[i], self.jets[j]
        def as_x(f): return np.array([f[0], f[1], 0.0, 0.0])   # function of z1
        def as_y(f): return np.array([f[0], 0.0, f[1], 0.0])   # function of z2
        Da = as_y(Jj['a']) - as_x(Ji['a'])
        Db = as_y(Jj['b']) - as_x(Ji['b'])
        Dc = as_y(Jj['c']) - as_x(Ji['c'])
        Dz = np.array([self.z[j] - self.z[i], -1.0, 1.0, 0.0])
        K = j2_div(2 * j2_div(j2_mul(Da, Da), Dc) + Da + Db, Dz)
        # K=[K, dK/dz1, dK/dz2, d2K/dz1dz2]
        # Cov(Theta_d(z1),Theta_d(z2))=K; Cov(Theta_d'(z1),Theta_d(z2))=dK/dz1; etc.
        return np.array([[K[0], K[2]], [K[1], K[3]]])

    def _clt(self):
        M = len(self.z)
        # Cov_B[i,j] 2x2
        self.covB = np.zeros((M, M, 2, 2))
        for i in range(M):
            for j in range(M):
                Ji = np.diag([1.0, -self.jets[i]['Zstar'][0] / self.jets[i]['Zstar'][1]])
                Jj = np.diag([1.0, -self.jets[j]['Zstar'][0] / self.jets[j]['Zstar'][1]])
                self.covB[i, j] = Ji @ self._kernel_block(i, j) @ Jj.T
        g = self.grid
        gradLB = np.column_stack([1 - g.B1**2 / (g.B0 - g.B1)**2,
                                  g.B0**2 / (g.B0 - g.B1)**2])
        if self.corner:
            gradUB = np.tile(gradLB[0], (M, 1))  # wrt B(z0); handled below
        else:
            a = g.amin.values; Z = g.Zstar.values
            gradUB = np.column_stack([np.ones(M) / (1 - a / self.lbar_u),
                                      (1 + Z / a) / (1 - a / self.lbar_u)])
        self.gradLB, self.gradUB = gradLB, gradUB
        self.covLB = np.einsum('ia,ijab,jb->ij', gradLB, self.covB, gradLB)
        if self.corner:
            v = self.covLB[0, 0]
            self.covUB = np.full((M, M), v)
        else:
            self.covUB = np.einsum('ia,ijab,jb->ij', gradUB, self.covB, gradUB)

    @staticmethod
    def _equicoord(cov, level=0.975, n=200_000, seed=0):
        sd = np.sqrt(np.diag(cov))
        if np.any(~np.isfinite(sd)) or np.any(sd <= 0):
            return np.nan
        R = cov / np.outer(sd, sd)
        R = (R + R.T) / 2
        w, V = np.linalg.eigh(R)
        w = np.clip(w, 0, None)
        rng = np.random.default_rng(seed)
        Z = rng.normal(size=(n, len(sd))) @ (V * np.sqrt(w)).T
        return float(np.quantile(Z.max(1), level))

    def combined(self, level=0.975):
        """App. L combined point + one-sided confidence limits (squared SR, monthly)."""
        sdL = np.sqrt(np.diag(self.covLB) / self.T)
        sdU = np.sqrt(np.diag(self.covUB) / self.T)
        qL = self._equicoord(self.covLB, level)
        qU = norm.ppf(level) if self.corner else self._equicoord(self.covUB, level)
        LB = self.grid.LB.values
        L_alpha = np.nanmax(LB - qL * sdL)
        U_alpha = np.nanmin(self.UB_grid + qU * sdU)
        return dict(P=self.P, T=self.T, c=self.c, corner=self.corner,
                    LB_pt=self.LB_pt, UB_pt=self.UB_pt, L2=self.L2,
                    L_alpha=L_alpha, U_alpha=U_alpha, qL=qL, qU=qU,
                    LB_ann=np.sqrt(12 * max(self.LB_pt, 0)),
                    UB_ann=np.sqrt(12 * max(self.UB_pt, 0)),
                    L_ann=np.sqrt(12 * max(L_alpha, 0)),
                    U_ann=np.sqrt(12 * max(U_alpha, 0)),
                    Zp_minz=self.grid.Zp.iloc[0],
                    amin_lbar_minz=self.grid.amin_lbar.iloc[0],
                    eig_gt_amin_minz=int(self.grid.eig_gt_amin.iloc[0]))

def bounds(R, **kw):
    hs = HiddenSharpe(R, **kw)
    return hs, hs.combined()
