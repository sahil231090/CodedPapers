"""Two-agent RL rebuild of Cartea, Mathieu & Sanchez-Betancourt (SSRN 7808482),
clean case (phi = xi = 0), paper as-is.

Market maker agent: commits constant quote parameters (beta0, beta_alpha,
betaQ, kappa) for the episode, kappa >= kappa0=0.07 (book slope/depth).
J^M is homogeneous of degree -1 in kappa and optimal betas are independent
of kappa, so theory says kappa -> kappa0 bound (deepest book); the agent
must learn that.
Informed trader agent: chooses buy/sell speeds (nu+, nu-) every step from
raw-ish state (t, alpha, delta+, delta-, Q^I). No analytic best-response
formula anywhere in the training loop; it is only an overlay/target.

Rewards (Ito-rewritten, expectation-exact):
  rM = [nu+ d+ + nu- d- + kappa*(sum of per-agent nu^2) + Q^M alpha] dt
       with the uninformed part Rao-Blackwellised (expectation over Z)
  rI = [(A(t)alpha - d+)nu+ + (-A(t)alpha - d-)nu- - kappa(nu+^2+nu-^2)] dt
       (shaped form of E[int alpha Q^I dt - ...] via Fubini; same expectation,
        far lower variance -- disclosed in the notebook)
J^M + J^I = uninformed profit in expectation (not zero-sum).

Training: alternating best response (fictitious-play style).
  informed: PPO (NumPy MLP, manual backprop)
  MM:       REINFORCE on logit-space Gaussian over the 3 constants,
            antithetic pairs + common random numbers
Progress-logged; results cached by config hash.
"""
import hashlib, json, os, time
import numpy as np

# ---- paper benchmark parameters (Section 6), clean case ----
T, ETA_A, SIG_A, SIG_S = 1.0, 0.3, 5.0, 1.0
ETA_Z, K0, KQ, KAPPA, SIG_TILDE_Z = 10.0, 0.6, 0.4, 0.07, 50.0
PHI = XI = 0.0
BETA_LOW = np.array([0.0, 0.0, 0.0, KAPPA])  # kappa bounded below by kappa0
BETA_HIGH = np.array([2.0, 1.2, 0.5, 0.30])
BENCH = dict(T=1.0, ETA_A=0.3, SIG_A=5.0, SIG_S=1.0, ETA_Z=10.0, K0=0.6,
             KQ=0.4, KAPPA=0.07, SIG_TILDE_Z=50.0)
PARAMS = dict(BENCH)

def set_params(**kw):
    """Override game parameters (sensitivity / extra cases). Unknown keys rejected.
    KAPPA here is kappa0, the lower bound on the MM's kappa action; SIG_TILDE_Z is
    uninformed vol at kappa=kappa0 (simulator scales it by kappa0/kappa)."""
    global T, ETA_A, SIG_A, SIG_S, ETA_Z, K0, KQ, KAPPA, SIG_TILDE_Z, BETA_LOW, PARAMS
    bad = set(kw) - set(BENCH)
    if bad: raise KeyError(f"unknown params {bad}")
    PARAMS = {**BENCH, **kw}
    T, ETA_A, SIG_A, SIG_S = PARAMS["T"], PARAMS["ETA_A"], PARAMS["SIG_A"], PARAMS["SIG_S"]
    ETA_Z, K0, KQ = PARAMS["ETA_Z"], PARAMS["K0"], PARAMS["KQ"]
    KAPPA, SIG_TILDE_Z = PARAMS["KAPPA"], PARAMS["SIG_TILDE_Z"]
    BETA_LOW = np.array([0.0, 0.0, 0.0, KAPPA])
    return dict(PARAMS)
THEORY_BETA = np.array([0.621, 0.307, 0.0, KAPPA])     # clean-case optimum
THEORY_JM, THEORY_JI = 7.213, 0.432
PAPER_TABLE1_BETA = np.array([0.471, 0.301, 0.065, KAPPA])  # with penalties phi,xi>0


def A_of_t(t):
    return (1.0 - np.exp(-ETA_A * (T - t))) / ETA_A


def performances_quad(b0, ba, params=None):
    """Corollary 4.4 exact clean-case (J^M, J^I, uninformed), betaQ=0, kappa=kappa0.
    params: overrides dict (same keys as set_params); default current PARAMS."""
    from scipy.stats import norm
    p = {**PARAMS, **(params or {})}
    _t = np.linspace(0, p["T"], 2001)
    _A = (1 - np.exp(-p["ETA_A"] * (p["T"] - _t))) / p["ETA_A"]
    _VB = p["SIG_TILDE_Z"] ** 2 * (1 - np.exp(-2 * p["ETA_Z"] * _t)) / (2 * p["ETA_Z"])
    ea2 = p["SIG_A"] ** 2 / (2 * p["ETA_A"]) * (1 - np.exp(-2 * p["ETA_A"] * _t))
    ft = _A - ba
    sd = np.abs(ft) * np.sqrt(ea2)
    z = np.where(sd > 0, -b0 / np.where(sd > 0, sd, 1), -np.inf)
    ji = np.trapz((ft ** 2 * ea2 + b0 ** 2) * norm.cdf(z)
                      - b0 * sd * norm.pdf(z), _t) / (2 * p["KAPPA"])
    v = _VB * np.exp(-2 * p["K0"] * b0)
    un = np.trapz(p["KAPPA"] * v + 2 * b0 * np.sqrt(v / (2 * np.pi)), _t)
    return un - ji, ji, un


def optimum_quad(params=None):
    """Theoretical clean-case optimum by quadrature: with-signal (beta0,beta_alpha)
    re-optimised, plus no-signal optimum and shadow price."""
    from scipy.optimize import minimize
    p = {**PARAMS, **(params or {})}
    r = minimize(lambda x: -performances_quad(x[0], x[1], p)[0], [0.6, 0.3],
                 bounds=[(0, 3.5), (0, 1.5)], method="L-BFGS-B")
    r0 = minimize(lambda x: -performances_quad(x[0], 0.0, p)[0], [1.0],
                  bounds=[(0, 3.5)], method="L-BFGS-B")
    jm, ji, un = performances_quad(r.x[0], r.x[1], p)
    jm0 = performances_quad(r0.x[0], 0.0, p)[0]
    return dict(beta0=float(r.x[0]), beta_alpha=float(r.x[1]), betaQ=0.0,
                kappa=float(p["KAPPA"]), JM=float(jm), JI=float(ji),
                uninformed=float(un), beta0_nosignal=float(r0.x[0]),
                JM_nosignal=float(jm0), shadow=float(jm - jm0), params=p)


def analytic_speed(alpha, t, beta, QM=0.0):
    """Paper best response (overlay only, never used in training)."""
    b0, ba, bq, kap = beta
    d_p = b0 + ba * alpha - bq * QM
    d_m = b0 - ba * alpha + bq * QM
    return (np.maximum(A_of_t(t) * alpha - d_p, 0) / (2 * kap),
            np.maximum(-A_of_t(t) * alpha - d_m, 0) / (2 * kap))


# ---------------- simulator ----------------
class Game:
    """Vectorised episodes. beta: (n,4) constants per episode (beta0,beta_alpha,betaQ,kappa).
    informed_fn(obs_dict) -> nu (n,2). Noise can be pre-generated for
    common random numbers across antithetic pairs."""

    def __init__(self, n_steps=100):
        self.n_steps = n_steps
        self.dt = T / n_steps

    def run(self, beta, informed_fn, seed=0, noise=None, collect=False):
        beta = np.atleast_2d(np.asarray(beta, float))
        n = len(beta)
        rng = np.random.default_rng(seed)
        if noise is None:
            noise = rng.standard_normal((n, self.n_steps, 2))
        b0, ba, bq, kap = beta[:, 0], beta[:, 1], beta[:, 2], beta[:, 3]
        alpha = np.zeros(n); Z = np.zeros(n)
        QM = np.zeros(n); QI = np.zeros(n)
        JM = np.zeros(n); JI = np.zeros(n); JI_true = np.zeros(n)
        traj = [] if collect else None
        ea = np.exp(-ETA_A * self.dt); ez = np.exp(-ETA_Z * self.dt)
        sig_z = SIG_TILDE_Z * (KAPPA / kap) * np.exp(-(K0 * b0 + KQ * bq))
        for s in range(self.n_steps):
            t = s * self.dt; At = A_of_t(t)
            d_p = b0 + ba * alpha - bq * QM
            d_m = b0 - ba * alpha + bq * QM
            obs = np.column_stack([np.full(n, t), np.full(n, At), alpha / 3.0,
                                   d_p / 2.0, d_m / 2.0, QI / 10.0, kap / 0.1])
            nu = np.maximum(informed_fn(obs), 0.0)
            nu_p, nu_m = nu[:, 0], nu[:, 1]
            nu_u_p, nu_u_m = np.maximum(Z, 0), np.maximum(-Z, 0)
            # MM reward, uninformed part Rao-Blackwellised
            var_z = sig_z**2 / (2 * ETA_Z) * (1 - np.exp(-2 * ETA_Z * (t + self.dt)))
            rM = (nu_p * d_p + nu_m * d_m
                  + kap * (nu_p**2 + nu_m**2)
                  + QM * alpha
                  + b0 * np.sqrt(2 * var_z / np.pi) + kap * var_z) * self.dt
            rI = ((At * alpha - d_p) * nu_p + (-At * alpha - d_m) * nu_m
                  - kap * (nu_p**2 + nu_m**2)) * self.dt
            rI_true = (alpha * QI - nu_p * d_p - nu_m * d_m
                       - kap * (nu_p**2 + nu_m**2)) * self.dt
            JM += rM; JI += rI; JI_true += rI_true
            if collect:
                traj.append((obs, nu.copy(), rI.copy(), rM.copy()))
            QI = QI + (nu_p - nu_m) * self.dt
            QM = QM + (nu_u_m + nu_m - nu_u_p - nu_p) * self.dt
            Z = ez * Z + sig_z * np.sqrt((1 - ez**2) / (2 * ETA_Z)) * noise[:, s, 0]
            alpha = ea * alpha + SIG_A * np.sqrt((1 - ea**2) / (2 * ETA_A)) * noise[:, s, 1]
        out = {"JM": JM, "JI": JI, "JI_true": JI_true, "QI_T": QI, "QM_T": QM}
        if collect:
            out["traj"] = traj
        return out


# ---------------- tiny NumPy MLP + Adam ----------------
class MLP:
    def __init__(self, din, dout, hid=32, rng=None, out_bias=None, out_scale=0.1):
        rng = rng or np.random.default_rng(0)
        s = lambda a, b: rng.standard_normal((a, b)) * np.sqrt(2.0 / a)
        self.W = [s(din, hid), s(hid, hid), s(hid, dout) * out_scale]
        self.b = [np.zeros(hid), np.zeros(hid),
                  np.array(out_bias, float) if out_bias is not None else np.zeros(dout)]

    def forward(self, x):
        h1 = np.tanh(x @ self.W[0] + self.b[0])
        h2 = np.tanh(h1 @ self.W[1] + self.b[1])
        return h2 @ self.W[2] + self.b[2], (x, h1, h2)

    def backward(self, cache, dout):
        x, h1, h2 = cache
        gW = [None] * 3; gb = [None] * 3
        gW[2] = h2.T @ dout; gb[2] = dout.sum(0)
        dh2 = (dout @ self.W[2].T) * (1 - h2**2)
        gW[1] = h1.T @ dh2; gb[1] = dh2.sum(0)
        dh1 = (dh2 @ self.W[1].T) * (1 - h1**2)
        gW[0] = x.T @ dh1; gb[0] = dh1.sum(0)
        return gW, gb

    def params(self):
        return self.W + self.b

    def get(self):
        return [p.copy() for p in self.params()]

    def set(self, ps):
        self.W = [p.copy() for p in ps[:3]]; self.b = [p.copy() for p in ps[3:]]


class Adam:
    def __init__(self, shapes, lr=3e-4):
        self.m = [np.zeros(s) for s in shapes]; self.v = [np.zeros(s) for s in shapes]
        self.lr, self.t = lr, 0

    def step(self, params, grads):
        self.t += 1
        for i in range(len(params)):
            g = np.clip(grads[i], -10, 10)
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g**2
            mh = self.m[i] / (1 - 0.9**self.t); vh = self.v[i] / (1 - 0.999**self.t)
            params[i] -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def softplus(x):
    return np.logaddexp(0.0, x)


# ---------------- informed trader agent (PPO) ----------------
NU_SCALE = 8.0  # nu = relu(NU_SCALE * raw); raw init ~ -0.1 (near-zero speed)

class InformedAgent:
    """nu = NU_SCALE * softplus(MLP(obs) + sigma*eps). Init near zero speed."""

    def __init__(self, seed=0, sigma=0.08, lr=2e-3):
        rng = np.random.default_rng(seed)
        self.pol = MLP(4, 1, hid=32, rng=rng, out_bias=[-0.25], out_scale=0.05)  # mirror-symmetric, edge feature
        self.val = MLP(7, 1, hid=32, rng=rng, out_bias=[0.0])
        self.sigma = sigma
        self.opt_p = Adam([p.shape for p in self.pol.params()], lr=lr)
        self.opt_v = Adam([p.shape for p in self.val.params()], lr=lr)
        self.rng = np.random.default_rng(seed + 999)

    @staticmethod
    def _mirror(obs):
        m = obs.copy()
        m[:, 2] *= -1          # alpha
        m[:, 3], m[:, 4] = obs[:, 4], obs[:, 3]   # swap delta+, delta-
        m[:, 5] *= -1          # Q^I
        return m

    @staticmethod
    def _features(obs):
        # edge = A(t)*alpha - delta+  (paper marginal value minus quote);
        # shape/coefficient/threshold are learned, not imposed
        edge = obs[:, 1] * (obs[:, 2] * 3.0) - obs[:, 3] * 2.0
        # Q^I excluded: irrelevant to myopic shaped reward at betaQ=0 and a runaway-feedback risk
        return np.column_stack([obs[:, 0], edge / 2.0, np.zeros(len(obs)), obs[:, 6]])

    def raw_mean(self, obs):
        buy = self.pol.forward(self._features(obs))[0]
        sell = self.pol.forward(self._features(self._mirror(obs)))[0]
        return np.hstack([buy, sell])

    def _forward_mu(self, obs):
        buy, c1 = self.pol.forward(self._features(obs))
        sell, c2 = self.pol.forward(self._features(self._mirror(obs)))
        return np.hstack([buy, sell]), (c1, c2)

    def _backward_mu(self, cache, dmu):
        gW1, gb1 = self.pol.backward(cache[0], dmu[:, [0]])
        gW2, gb2 = self.pol.backward(cache[1], dmu[:, [1]])
        return [a + b for a, b in zip(gW1, gW2)], [a + b for a, b in zip(gb1, gb2)]

    def act_mean(self, obs):
        return np.maximum(NU_SCALE * self.raw_mean(obs), 0.0)

    def train_iters(self, game, beta, iters, n_envs=1024, seed=0, log=print):
        """PPO vs frozen MM beta (same for all episodes)."""
        beta_arr = np.tile(np.asarray(beta, float), (n_envs, 1))
        for it in range(iters):
            eps_store = []
            # collect with stochastic policy: need per-step eps -> custom loop
            traj = self._collect(game, beta_arr, seed=seed + it)
            obs, raw_act, logp_old, ret, r_step, obs_next = traj
            # advantages
            V = self.val.forward(obs)[0][:, 0]   # baseline b(s) for immediate reward
            adv = r_step - V  # shaped reward is myopic & alpha exogenous (exact if betaQ=0)
            adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
            m = len(obs)
            for epoch in range(3):
                idx = self.rng.choice(m, size=min(8192, m), replace=False)
                o, a_raw, lp_old, A_, R_ = obs[idx], raw_act[idx], logp_old[idx], adv_n[idx], r_step[idx]
                mu, cache = self._forward_mu(o)
                z = (a_raw - mu) / self.sigma
                logp = -0.5 * np.sum(z**2, axis=1)
                ratio = np.exp(np.clip(logp - lp_old, -20, 20))
                clipped = np.clip(ratio, 0.8, 1.2)
                active = (ratio * A_ <= clipped * A_).astype(float)
                # d(-ratio*A)/dmu = ratio*A*(a-mu)/sigma^2 where active
                dmu = -(active * ratio * A_)[:, None] * (a_raw - mu) / self.sigma**2
                dmu /= len(idx)
                gW, gb = self._backward_mu(cache, dmu)
                self.opt_p.step(self.pol.params(), gW + gb)
                v, vcache = self.val.forward(o)
                dv = 2.0 * (v[:, 0] - R_)[:, None] / len(idx)
                gW, gb = self.val.backward(vcache, dv)
                self.opt_v.step(self.val.params(), gW + gb)
            if log and (it % 5 == 0 or it == iters - 1):
                log(f"    informed PPO iter {it}: JI(ep mean, stoch)={self._last_ep_JI:.3f}")
        return self

    def _collect(self, game, beta_arr, seed):
        n = len(beta_arr)
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal((n, game.n_steps, 2))
        store = {"obs": [], "raw": [], "logp": [], "r": []}
        # monkey-run game with stochastic informed fn recording actions
        def fn(obs):
            mu = self.raw_mean(obs)
            eps = rng.standard_normal(mu.shape)
            raw = mu + self.sigma * eps
            store["obs"].append(obs.copy()); store["raw"].append(raw.copy())
            store["logp"].append(-0.5 * np.sum(eps**2, axis=1))
            return np.maximum(NU_SCALE * raw, 0.0)
        out = game.run(beta_arr, fn, noise=noise, collect=True)
        r = np.array([step[2] for step in out["traj"]])      # (steps,n) rI
        # return-to-go, reward scaled x10 for value/advantage conditioning
        ret = np.cumsum(r[::-1], axis=0)[::-1] * 10.0
        obs = np.concatenate(store["obs"]); raw = np.concatenate(store["raw"])
        logp = np.concatenate(store["logp"])
        self._last_ep_JI = out["JI"].mean()
        obs_next = np.vstack([obs[game.n_steps:], np.zeros((game.n_steps, obs.shape[1]))]) if False else _next_obs(obs, game.n_steps, n)
        return obs, raw, logp, _flatten_steps(ret), _flatten_steps(r * 10.0), obs_next

    def get_state(self):
        return {"pol": self.pol.get(), "val": self.val.get(), "sigma": self.sigma}

    def set_state(self, st):
        self.pol.set(st["pol"]); self.val.set(st["val"]); self.sigma = st["sigma"]


def _next_obs(obs, n_steps, n):
    o = obs.reshape(n_steps, n, -1)
    nxt = np.zeros_like(o); nxt[:-1] = o[1:]
    return nxt.reshape(-1, obs.shape[1])


def _flatten_steps(ret_steps_by_env):
    # ret shape (steps, n); obs stacked step-major -> flatten step-major
    return ret_steps_by_env.reshape(-1)


def ret_ep_mean(traj):
    return 0.0  # placeholder replaced by agent._last_ep_JI in logs


# ---------------- market maker agent (REINFORCE on constants) ----------------
class MMAgent:
    """Gaussian policy in logit space over (beta0,beta_alpha,betaQ,kappa)."""

    def __init__(self, init_beta=(1.2, 0.05, 0.15, 0.15), sigma=0.30, lr=0.05):
        f = (np.array(init_beta) - BETA_LOW) / (BETA_HIGH - BETA_LOW)
        self.mu = np.log(f / (1 - f))
        self.sigma = sigma
        self.lr = lr
        self.m = np.zeros(4); self.v = np.zeros(4); self.t = 0
        self.rng = np.random.default_rng(7)

    @property
    def beta_mean(self):
        f = 1 / (1 + np.exp(-self.mu))
        return BETA_LOW + f * (BETA_HIGH - BETA_LOW)

    def train_iters(self, game, informed, iters, n_pairs=256, seed=0, log=print):
        for it in range(iters):
            eps = self.rng.standard_normal((n_pairs, 4))
            betas, signs = [], []
            for sgn in (+1, -1):
                logit = self.mu + sgn * self.sigma * eps
                f = 1 / (1 + np.exp(-logit))
                betas.append(BETA_LOW + f * (BETA_HIGH - BETA_LOW))
                signs.append(np.full(n_pairs, sgn))
            beta = np.vstack(betas); eps_all = np.vstack([eps, eps])
            sgn_all = np.concatenate(signs)
            # common random numbers: same path noise for antithetic pair
            rng = np.random.default_rng(seed + it)
            noise_pair = rng.standard_normal((n_pairs, game.n_steps, 2))
            noise = np.vstack([noise_pair, noise_pair])
            out = game.run(beta, informed.act_mean, noise=noise)
            R = out["JM"]
            adv = (R - R.mean()) / (R.std() + 1e-8)
            # REINFORCE grad wrt mu: adv * (sgn*eps)/sigma
            grad = np.mean(adv[:, None] * (sgn_all[:, None] * eps_all) / self.sigma, axis=0)
            # Adam ascent
            self.t += 1
            self.m = 0.9 * self.m + 0.1 * grad
            self.v = 0.999 * self.v + 0.001 * grad**2
            mh = self.m / (1 - 0.9**self.t); vh = self.v / (1 - 0.999**self.t)
            self.mu += self.lr * mh / (np.sqrt(vh) + 1e-8)
            if log and (it % 10 == 0 or it == iters - 1):
                log(f"    MM REINFORCE iter {it}: beta_mean={np.round(self.beta_mean,3)} "
                    f"JM(sample)={R.mean():.3f}")
        return self


def evaluate(game, beta, informed, n=20000, seed=2024):
    beta_arr = np.tile(np.asarray(beta, float), (n, 1))
    out = game.run(beta_arr, informed.act_mean, seed=seed)
    return {k: (float(out[k].mean()), float(out[k].std() / np.sqrt(n)))
            for k in ("JM", "JI", "JI_true")}


def analytic_informed_fn(beta):
    def fn(obs):
        t = obs[0, 0]; alpha = obs[:, 2] * 3.0
        # QM unknown from obs; delta already encodes it: nu from delta directly
        d_p, d_m = obs[:, 3] * 2.0, obs[:, 4] * 2.0
        kap = beta[3]
        return np.column_stack([np.maximum(A_of_t(t) * alpha - d_p, 0) / (2 * kap),
                                np.maximum(-A_of_t(t) * alpha - d_m, 0) / (2 * kap)])
    return fn


def make_obs(t, alpha, beta, QI=0.0, QM=0.0):
    alpha = np.atleast_1d(np.asarray(alpha, float))
    b0, ba, bq = beta[0], beta[1], beta[2]
    d_p = b0 + ba * alpha - bq * QM
    d_m = b0 - ba * alpha + bq * QM
    return np.column_stack([np.full(len(alpha), t), np.full(len(alpha), A_of_t(t)),
                            alpha / 3.0, d_p / 2.0, d_m / 2.0,
                            np.full(len(alpha), QI / 10.0),
                            np.full(len(alpha), beta[3] / 0.1)])
