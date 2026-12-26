"""Two-agent RL strategy comparison for the market-making leakage clean case.

Local-only experiment module (reusable from a notebook: import rl_experiment).

Game (clean case, Cartea et al. SSRN 7808482 as replicated in the parent folder)
--------------------------------------------------------------------------------
T=1, eta_alpha=0.3, sigma_alpha=5, sigma_S=1, eta_Z=10, k0=0.6, kQ=0.4,
kappa0=0.07 (book slope lower bound), sigma_tilde_Z=50 at kappa=kappa0.
Theory constant policy: (beta0,beta_alpha,betaQ,kappa)=(0.621,0.307,0,0.07),
J^M=7.213, J^I=0.432, informed gross-flow share 14.3%.

Quotes:  delta+ = beta0 + beta_alpha*alpha - betaQ*Q^M
         delta- = beta0 - beta_alpha*alpha + betaQ*Q^M ,  Q^M=-(Q^I+Q^U)
Uninformed flow Z is exogenous OU with volatility
    sigma_Z = sigma_tilde_Z * (kappa0/kappa) * exp(-(k0*beta0+kQ*betaQ))
(the 1/kappa factor is the paper's sigma_Z = sigma_hat_Z/kappa * exp(...),
normalised so sigma_tilde_Z=50 at kappa=kappa0; J^M is homogeneous of
degree -1 in kappa, hence the hard lower bound kappa>=kappa0).

Rewards are drift (Rao-Blackwellised) PnL increments, potential-shaped by
Phi = Q * A(t) * alpha with A(t)=(1-exp(-eta_alpha*(T-t)))/eta_alpha, so
    r^I = -(delta+ + kappa*nu+)*nu+ - (delta- + kappa*nu-)*nu- + A*alpha*nu
    r^M =  (delta+ + kappa*nu+)*nu+ + (delta- + kappa*nu-)*nu-
         + (delta+ + kappa*Z+)*Z+   + (delta- + kappa*Z-)*Z-  - A*alpha*(nu+Z)
Expected totals equal the unshaped J^M, J^I (Phi_0=Phi_T=0); the zero-mean
sigma_S*Q*dW martingale is omitted, so pathwise PnL variance is understated
relative to full cash+MTM PnL.  Means are exact.

Policy classes (both agents learn in every cell)
------------------------------------------------
block : maker raw params per block (10 blocks x [beta0,beta_alpha,betaQ,kappa],
        direct values, clipped to bounds by env), informed per block (aggressiveness multiplier m
        and extra hurdle h applied to the myopic edge speed
        nu = m*([A*alpha-delta+-h]+ - [-A*alpha-delta--h]+)/(2*kappa)).
state : maker MLP (t,alpha,Q^M)->4 raw params; informed MLP
        (t,alpha,delta+,delta-,Q^I)->signed speed 30*tanh(u).

Algorithms (numpy only, no torch): alternating best-response SPSA (classic
a_k*grad_hat steps, common random numbers), PPO (clipped surrogate + GAE for
state policies; episodic Gaussian PPO with standardised advantage for block
schedules), SAC (entropy-regularised twin-Q actor-critic; sequential replay
for state policies, episodic twin-Q over the sampled schedule for block).
"""
import hashlib, json, math, os, time
import numpy as np

CODE_VERSION = "rl-v6"
T, ETA_A, SIG_A, SIG_S = 1.0, 0.3, 5.0, 1.0
ETA_Z, K0, KQ, KAPPA0, SIG_TILDE_Z = 10.0, 0.6, 0.4, 0.07, 50.0
N_STEPS, N_BLOCKS = 100, 10
DT = T / N_STEPS
THEORY = dict(beta0=0.621, beta_alpha=0.307, betaQ=0.0, kappa=0.07,
              JM=7.213, JI=0.432, share=0.143)
MAKER_LO = np.array([0.0, 0.0, 0.0, KAPPA0])
MAKER_HI = np.array([1.5, 0.9, 0.4, 0.35])
INF_LO = np.array([0.0, -0.3])          # m, hurdle
INF_HI = np.array([2.5, 1.0])
MAKER_INIT = np.array([0.9, 0.1, 0.05, 0.15])
INF_INIT = np.array([0.5, 0.2])
NU_MAX = 30.0
HIDDEN = 32

def A_of_t(t):
    return (1.0 - np.exp(-ETA_A * (T - t))) / ETA_A

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

# Direct parameterisation: policy outputs parameter values, env clips to bounds.
# (Sigmoid raw params were rejected in pilot: reaching beta0~0/kappa=kappa0
#  needs 2-4 raw units and gradients vanish at the bounds that matter.)
def raw_to_maker(raw):
    return np.clip(raw, MAKER_LO, MAKER_HI)

def maker_to_raw(x):
    return np.array(x, float)

def raw_to_inf(raw):
    return np.clip(raw, INF_LO, INF_HI)

def inf_to_raw(x):
    return np.array(x, float)

MAKER_STD0 = np.array([0.15, 0.08, 0.03, 0.02])
INF_STD0 = np.array([0.20, 0.10])
MAKER_LR_SCALE = np.array([1.0, 0.5, 0.25, 0.1])
INF_LR_SCALE = np.array([1.0, 0.5])

# ---------------------------------------------------------------- analytic --
def analytic_theory(b0=0.621, ba=0.307, kappa=KAPPA0):
    """Quadrature J^M, J^I, informed share for constant (b0,ba), betaQ=0."""
    from scipy.special import ndtr
    t = np.linspace(0, T, 4001)
    A = A_of_t(t)
    ea2 = SIG_A**2 / (2 * ETA_A) * (1 - np.exp(-2 * ETA_A * t))
    sd = np.abs(A - ba) * np.sqrt(ea2)
    z = np.where(sd > 0, -b0 / np.maximum(sd, 1e-12), -np.inf)
    pdf = np.exp(-0.5 * np.where(np.isfinite(z), z, 0)**2) / math.sqrt(2 * math.pi)
    ji = np.trapz(((A - ba)**2 * ea2 + b0**2) * ndtr(z) - b0 * sd * pdf, t) / (2 * kappa)
    vol = SIG_TILDE_Z * (KAPPA0 / kappa) * np.exp(-K0 * b0)
    v = vol**2 * (1 - np.exp(-2 * ETA_Z * t)) / (2 * ETA_Z)
    un = np.trapz(kappa * v + b0 * np.sqrt(2 * v / math.pi), t)
    s_edge = sd
    exp_inf = np.where(s_edge > 1e-12,
                       (s_edge * np.exp(-0.5 * (b0 / np.maximum(s_edge, 1e-12))**2)
                        / math.sqrt(2 * math.pi)
                        - b0 * ndtr(-b0 / np.maximum(s_edge, 1e-12))) / kappa, 0.0)
    exp_un = np.sqrt(2 / math.pi) * np.sqrt(v)
    share = np.trapz(exp_inf, t) / (np.trapz(exp_inf, t) + np.trapz(exp_un, t))
    return dict(JM=float(un - ji), JI=float(ji), uninformed=float(un),
                share=float(share), gross_inf=float(np.trapz(exp_inf, t)),
                gross_un=float(np.trapz(exp_un, t)))

# ------------------------------------------------------------------- MLP ----
def init_mlp(n_in, n_out, rng, bias_out=None, hidden=HIDDEN, out_scale=0.01):
    return dict(
        W1=rng.standard_normal((n_in, hidden)) * math.sqrt(1.0 / n_in),
        b1=np.zeros(hidden),
        W2=rng.standard_normal((hidden, n_out)) * out_scale,
        b2=np.zeros(n_out) if bias_out is None else np.array(bias_out, float))

def mlp_forward(p, x):
    h_pre = x @ p['W1'] + p['b1']
    h = np.tanh(h_pre)
    y = h @ p['W2'] + p['b2']
    return y, (x, h)

def mlp_backward(p, cache, gy):
    x, h = cache
    grads = dict(W2=h.T @ gy, b2=gy.sum(0))
    gh = (gy @ p['W2'].T) * (1 - h**2)
    grads['W1'] = x.T @ gh
    grads['b1'] = gh.sum(0)
    gx = gh @ p['W1'].T
    return grads, gx

MLP_KEYS = ['W1', 'b1', 'W2', 'b2']

def flatten_params(p):
    if isinstance(p, dict):
        return np.concatenate([p[k].ravel() for k in MLP_KEYS])
    return np.asarray(p, float).ravel().copy()

def unflatten_params(vec, template):
    if isinstance(template, dict):
        out, i = {}, 0
        for k in MLP_KEYS:
            n = template[k].size
            out[k] = vec[i:i + n].reshape(template[k].shape).copy()
            i += n
        return out
    return vec.reshape(np.asarray(template).shape).copy()

def clip_grads(g, max_norm=5.0):
    if isinstance(g, dict):
        norm = math.sqrt(sum(float((g[k]**2).sum()) for k in g))
        if norm > max_norm:
            s = max_norm / norm
            return {k: g[k] * s for k in g}, norm
        return g, norm
    norm = float(np.linalg.norm(g))
    if norm > max_norm:
        return g * (max_norm / norm), norm
    return g, norm

class Adam:
    """Adam for dict-of-arrays or flat array; step(..., sign=+1) ascends."""
    def __init__(self, template):
        if isinstance(template, dict):
            self.m = {k: np.zeros_like(template[k]) for k in template}
            self.v = {k: np.zeros_like(template[k]) for k in template}
        else:
            self.m = np.zeros_like(np.asarray(template, float))
            self.v = np.zeros_like(np.asarray(template, float))
        self.t = 0

    def step(self, params, grads, lr, sign=+1, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        def upd(p, g, m, v):
            m[:] = b1 * m + (1 - b1) * g
            v[:] = b2 * v + (1 - b2) * g**2
            mh = m / (1 - b1**self.t)
            vh = v / (1 - b2**self.t)
            return p + sign * lr * mh / (np.sqrt(vh) + eps)
        if isinstance(params, dict):
            return {k: upd(params[k], grads[k], self.m[k], self.v[k]) for k in params}
        return upd(np.asarray(params, float), np.asarray(grads, float), self.m, self.v)

def polyak(target, source, tau=0.005):
    return {k: (1 - tau) * target[k] + tau * source[k] for k in target}

def copy_params(p):
    if isinstance(p, dict):
        return {k: v.copy() for k, v in p.items()}
    return np.array(p, float, copy=True)

# ---------------------------------------------------------------- policies --
def init_policies(kind, seed=123):
    """Same initialisation across algorithms within a policy class."""
    rng = np.random.default_rng(seed)
    if kind == 'block':
        maker = np.tile(maker_to_raw(MAKER_INIT), (N_BLOCKS, 1))
        informed = np.tile(inf_to_raw(INF_INIT), (N_BLOCKS, 1))
    else:
        maker = init_mlp(3, 4, rng, bias_out=maker_to_raw(MAKER_INIT))
        informed = init_mlp(5, 1, rng, bias_out=[0.0])
    return maker, informed

def theory_policies():
    maker = np.tile(maker_to_raw([THEORY['beta0'], THEORY['beta_alpha'], 0.0, THEORY['kappa']]),
                    (N_BLOCKS, 1))
    informed = np.tile(inf_to_raw([1.0, 0.0]), (N_BLOCKS, 1))
    return maker, informed

def maker_obs(t, alpha, QM):
    return np.column_stack([np.full_like(alpha, t), np.clip(alpha / 5, -2, 2),
                            np.clip(QM / 5, -2, 2)])

def informed_obs(t, alpha, dp, dm, QI):
    return np.column_stack([np.full_like(alpha, t), np.clip(alpha / 5, -2, 2),
                            np.clip(dp / 2, -2, 2), np.clip(dm / 2, -2, 2),
                            np.clip(QI / 5, -2, 2)])

# ---------------------------------------------------------------- simulator --
def make_innovations(n_paths, rng, n_steps=N_STEPS):
    return (rng.standard_normal((n_paths, n_steps)),
            rng.standard_normal((n_paths, n_steps)))

def rollout(kind, maker, informed, innovations, rng=None,
            maker_std=None, informed_std=None,
            maker_theta_sample=None, informed_theta_sample=None,
            collect=False):
    """Vectorised batch rollout. Deterministic unless std/sample given.

    Returns dict with per-path JM, JI, gross volumes, path-mean series, and
    (if collect) per-step transitions for both agents.
    """
    alpha_eps, z_eps = innovations
    B, N = alpha_eps.shape
    dt = T / N
    steps_per_block = N // N_BLOCKS
    alpha = np.zeros(B); Z = np.zeros(B); QI = np.zeros(B); QU = np.zeros(B)
    JM = np.zeros(B); JI = np.zeros(B)
    vol_inf = np.zeros(B); vol_un = np.zeros(B)
    rho_a = math.exp(-ETA_A * dt)
    sd_a = SIG_A * math.sqrt((1 - math.exp(-2 * ETA_A * dt)) / (2 * ETA_A))
    rho_z = math.exp(-ETA_Z * dt)
    sd_z_unit = math.sqrt((1 - math.exp(-2 * ETA_Z * dt)) / (2 * ETA_Z))
    series = {k: np.zeros(N) for k in
              ['beta0', 'beta_alpha', 'betaQ', 'kappa', 'spread', 'inf_flow',
               'un_flow', 'share', 'm', 'hurdle', 'abs_nu', 'QM_abs', 'QI_abs']}
    tr = None
    if collect:
        tr = {k: [] for k in ['obs_m', 'act_m', 'logp_m', 'r_m',
                              'obs_i', 'act_i', 'logp_i', 'r_i']}
    for i in range(N):
        t = i * dt
        At = A_of_t(t)
        blk = min(i // steps_per_block, N_BLOCKS - 1)
        QM = -(QI + QU)
        # --- maker action
        if kind == 'block':
            if maker_theta_sample is not None:
                raw_m = maker_theta_sample[:, blk, :]
            else:
                raw_m = np.tile(maker[blk], (B, 1))
            obs_m = None
        else:
            obs_m = maker_obs(t, alpha, QM)
            mean_m, _ = mlp_forward(maker, obs_m)
            if maker_std is not None:
                raw_m = mean_m + maker_std * rng.standard_normal((B, 4))
            else:
                raw_m = mean_m
        params = raw_to_maker(raw_m)
        b0, ba, bQ, kappa = params[:, 0], params[:, 1], params[:, 2], params[:, 3]
        dp = b0 + ba * alpha - bQ * QM
        dm = b0 - ba * alpha + bQ * QM
        # --- informed action
        if kind == 'block':
            if informed_theta_sample is not None:
                raw_i = informed_theta_sample[:, blk, :]
            else:
                raw_i = np.tile(informed[blk], (B, 1))
            mh = raw_to_inf(raw_i)
            m_mult, hurdle = mh[:, 0], mh[:, 1]
            e_buy = At * alpha - dp
            e_sell = -At * alpha - dm
            nu = m_mult * (np.maximum(e_buy - hurdle, 0)
                           - np.maximum(e_sell - hurdle, 0)) / (2 * kappa)
            obs_i = None
            act_i = raw_i
        else:
            obs_i = informed_obs(t, alpha, dp, dm, QI)
            mean_i, _ = mlp_forward(informed, obs_i)
            mean_i = mean_i[:, 0]
            if informed_std is not None:
                u = mean_i + informed_std[0] * rng.standard_normal(B)
            else:
                u = mean_i
            nu = NU_MAX * np.tanh(u)
            act_i = u[:, None]
            m_mult = np.full(B, np.nan); hurdle = np.full(B, np.nan)
        vp, vm = np.maximum(nu, 0), np.maximum(-nu, 0)
        zp, zm = np.maximum(Z, 0), np.maximum(-Z, 0)
        r_i = (-(dp + kappa * vp) * vp - (dm + kappa * vm) * vm
               + At * alpha * nu) * dt
        r_m = ((dp + kappa * vp) * vp + (dm + kappa * vm) * vm
               + (dp + kappa * zp) * zp + (dm + kappa * zm) * zm
               - At * alpha * (nu + Z)) * dt
        JI += r_i; JM += r_m
        vol_inf += np.abs(nu) * dt; vol_un += np.abs(Z) * dt
        series['beta0'][i] = b0.mean(); series['beta_alpha'][i] = ba.mean()
        series['betaQ'][i] = bQ.mean(); series['kappa'][i] = kappa.mean()
        series['spread'][i] = (2 * b0).mean()
        series['inf_flow'][i] = np.abs(nu).mean()
        series['un_flow'][i] = np.abs(Z).mean()
        series['abs_nu'][i] = np.abs(nu).mean()
        series['QM_abs'][i] = np.abs(QM).mean(); series['QI_abs'][i] = np.abs(QI).mean()
        if kind == 'block':
            series['m'][i] = m_mult.mean(); series['hurdle'][i] = hurdle.mean()
        if collect:
            if kind == 'state':
                logp_m = (-0.5 * (((raw_m - mean_m) / maker_std)**2
                                  + np.log(2 * math.pi * maker_std**2))).sum(1)
                logp_i = -0.5 * (((act_i[:, 0] - mean_i) / informed_std[0])**2
                                 + math.log(2 * math.pi * informed_std[0]**2))
                tr['obs_m'].append(obs_m); tr['act_m'].append(raw_m)
                tr['logp_m'].append(logp_m)
                tr['obs_i'].append(obs_i); tr['act_i'].append(act_i)
                tr['logp_i'].append(logp_i)
            tr['r_m'].append(r_m); tr['r_i'].append(r_i)
        # --- state updates (exact OU transitions)
        QI = QI + nu * dt
        QU = QU + Z * dt
        vol_z = SIG_TILDE_Z * (KAPPA0 / kappa) * np.exp(-(K0 * b0 + KQ * bQ))
        Z = rho_z * Z + vol_z * sd_z_unit * z_eps[:, i]
        alpha = rho_a * alpha + sd_a * alpha_eps[:, i]
    series['share'] = series['inf_flow'] / np.maximum(
        series['inf_flow'] + series['un_flow'], 1e-12)
    out = dict(JM=JM, JI=JI, vol_inf=vol_inf, vol_un=vol_un,
               share=float(vol_inf.sum() / max(vol_inf.sum() + vol_un.sum(), 1e-12)),
               QI_T=QI, QM_T=-(QI + QU), series=series)
    if collect and kind == 'state':
        for k in tr:
            tr[k] = np.stack(tr[k], axis=1)          # (B,N,...)
        # next-obs by shifting; terminal obs at t=1
        B_ = B
        term_m = np.column_stack([np.ones(B_), np.clip(alpha / 5, -2, 2),
                                  np.clip(out['QM_T'] / 5, -2, 2)])
        term_i = np.column_stack([np.ones(B_), np.clip(alpha / 5, -2, 2),
                                  np.zeros(B_), np.zeros(B_),
                                  np.clip(QI / 5, -2, 2)])
        tr['obs_m_next'] = np.concatenate([tr['obs_m'][:, 1:], term_m[:, None]], axis=1)
        tr['obs_i_next'] = np.concatenate([tr['obs_i'][:, 1:], term_i[:, None]], axis=1)
        tr['done'] = np.zeros((B, N)); tr['done'][:, -1] = 1.0
        out['transitions'] = tr
    elif collect:
        out['transitions'] = {k: np.stack(v, axis=1) for k, v in tr.items() if v}
    return out

def evaluate(kind, maker, informed, innovations):
    r = rollout(kind, maker, informed, innovations)
    B = len(r['JM'])
    return dict(
        JM=float(r['JM'].mean()), JM_se=float(r['JM'].std() / math.sqrt(B)),
        JI=float(r['JI'].mean()), JI_se=float(r['JI'].std() / math.sqrt(B)),
        JM_sd=float(r['JM'].std()), JI_sd=float(r['JI'].std()),
        JM_q10=float(np.percentile(r['JM'], 10)), JM_q90=float(np.percentile(r['JM'], 90)),
        JI_q10=float(np.percentile(r['JI'], 10)), JI_q90=float(np.percentile(r['JI'], 90)),
        share=r['share'], vol_inf=float(r['vol_inf'].mean()),
        vol_un=float(r['vol_un'].mean()),
        mean_spread=float(r['series']['spread'].mean()),
        mean_beta0=float(r['series']['beta0'].mean()),
        mean_beta_alpha=float(r['series']['beta_alpha'].mean()),
        mean_betaQ=float(r['series']['betaQ'].mean()),
        mean_kappa=float(r['series']['kappa'].mean()),
        QI_T_abs=float(np.abs(r['QI_T']).mean()),
        QM_T_abs=float(np.abs(r['QM_T']).mean()),
        series={k: v.tolist() for k, v in r['series'].items()},
        pnl_JM=r['JM'], pnl_JI=r['JI'])

# ------------------------------------------------------------------ config --
def default_config(scale=1.0):
    s = scale
    return dict(
        code_version=CODE_VERSION, n_steps=N_STEPS, n_blocks=N_BLOCKS,
        eval_paths=4000, val_paths=1000, eval_seed=20261226, val_seed=777,
        init_seed=123,
        spsa=dict(rounds_block=max(2, int(60 * s)), rounds_state=max(2, int(50 * s)),
                  steps_per_round=6, batch=128, batch_state=256, c_state=0.02,
                  a_maker_block=[0.02, 0.02, 0.01, 0.001],
                  a_inf_block=[0.10, 0.05],
                  cap_maker_block=[0.05, 0.03, 0.02, 0.005],
                  cap_inf_block=[0.05, 0.03],
                  a_maker_state=0.0015, a_inf_state=0.003, cap_state=0.01, cap_inf_state=0.005),
        ppo_block=dict(iters=max(3, int(300 * s)), batch=512, epochs=4,
                       minibatch=128, lr=0.01, clip=0.2, entropy=0.001),
        ppo_state=dict(iters=max(3, int(400 * s)), batch=192, epochs=3,
                       minibatch=4096, lr_actor=0.002, lr_value=0.002,
                       clip=0.2, entropy=0.001, gae_lambda=0.92,
                       logstd_inf=math.log(0.08)),
        sac_block=dict(iters=max(3, int(300 * s)), batch=512, grad_steps=20,
                       sample=1024, lr_actor=0.0005, lr_q=0.002,
                       temp_maker=0.02, temp_inf=0.005, replay_cap=10000),
        sac_state=dict(iters=max(3, int(300 * s)), batch=192, grad_steps=30,
                       sample=512, lr_actor=0.00005, lr_q=0.001, gamma=0.999,
                       temp_maker=0.005, temp_inf=0.001, replay_cap=150000,
                       logstd_inf=math.log(0.20), warmup_iters=5,
                       actor_delay=3,
                       tau=0.005),
    )

def config_hash(cfg, cell):
    blob = json.dumps([cfg, cell], sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:12]

class Logger:
    def __init__(self, path=None):
        self.path = path; self.t0 = time.time()
    def __call__(self, msg):
        line = f"[{time.strftime('%H:%M:%S')} +{time.time()-self.t0:7.1f}s] {msg}"
        print(line, flush=True)
        if self.path:
            with open(self.path, 'a') as f:
                f.write(line + '\n')

def _val_eval(kind, maker, informed, val_innov):
    r = rollout(kind, maker, informed, val_innov)
    return float(r['JM'].mean()), float(r['JI'].mean())

# -------------------------------------------------------------------- SPSA --
def train_spsa(kind, cfg, val_innov, log, seed=1):
    """Alternating best-response SPSA: classic a_k * grad_hat steps (Adam
    preconditioning was rejected in pilot - sign-like per-coordinate steps
    blow up MLP weights), common random numbers for the +/- pair."""
    c = cfg['spsa']
    rng = np.random.default_rng(seed)
    maker, informed = init_policies(kind, cfg['init_seed'])
    rounds = c['rounds_block'] if kind == 'block' else c['rounds_state']
    if kind == 'block':
        pert_m = np.tile(np.array([0.08, 0.04, 0.02, 0.01]), N_BLOCKS)
        pert_i = np.tile(np.array([0.10, 0.05]), N_BLOCKS)
        a_m = np.tile(np.array(c['a_maker_block']), N_BLOCKS)
        a_i = np.tile(np.array(c['a_inf_block']), N_BLOCKS)
        cap_m = np.tile(np.array(c['cap_maker_block']), N_BLOCKS)
        cap_i = np.tile(np.array(c['cap_inf_block']), N_BLOCKS)
        lo_m = np.tile(MAKER_LO - 0.1, N_BLOCKS); hi_m = np.tile(MAKER_HI + 0.1, N_BLOCKS)
        lo_i = np.tile(INF_LO - 0.1, N_BLOCKS); hi_i = np.tile(INF_HI + 0.1, N_BLOCKS)
    else:
        pert_m = pert_i = c['c_state']
        a_m, a_i = c['a_maker_state'], c['a_inf_state']
        cap_m, cap_i = c['cap_state'], c['cap_inf_state']
        lo_m = lo_i = -3.0; hi_m = hi_i = 3.0
    vec_m, vec_i = flatten_params(maker), flatten_params(informed)
    hist, episodes = [], 0
    for rnd in range(rounds):
        decay = 0.35 + 0.65 * (1 - rnd / max(rounds - 1, 1))
        grad_norms = []
        for agent in ['maker', 'informed']:
            for _ in range(c['steps_per_round']):
                bs = c['batch'] if kind == 'block' else c['batch_state']
                innov = make_innovations(bs, rng)
                episodes += 2 * bs
                if agent == 'maker':
                    delta = rng.choice([-1.0, 1.0], size=vec_m.shape)
                    plus = unflatten_params(np.clip(vec_m + pert_m * delta, lo_m, hi_m), maker)
                    minus = unflatten_params(np.clip(vec_m - pert_m * delta, lo_m, hi_m), maker)
                    jp = rollout(kind, plus, informed, innov)['JM'].mean()
                    jm_ = rollout(kind, minus, informed, innov)['JM'].mean()
                    grad = ((jp - jm_) / 2.0) * delta / pert_m
                    step = np.clip(a_m * decay * grad, -cap_m, cap_m)
                    vec_m = np.clip(vec_m + step, lo_m, hi_m)
                    maker = unflatten_params(vec_m, maker)
                else:
                    delta = rng.choice([-1.0, 1.0], size=vec_i.shape)
                    plus = unflatten_params(np.clip(vec_i + pert_i * delta, lo_i, hi_i), informed)
                    minus = unflatten_params(np.clip(vec_i - pert_i * delta, lo_i, hi_i), informed)
                    jp = rollout(kind, maker, plus, innov)['JI'].mean()
                    jm_ = rollout(kind, maker, minus, innov)['JI'].mean()
                    grad = ((jp - jm_) / 2.0) * delta / pert_i
                    step = np.clip(a_i * decay * grad, -cap_i, cap_i)
                    vec_i = np.clip(vec_i + step, lo_i, hi_i)
                    informed = unflatten_params(vec_i, informed)
                grad_norms.append(float(np.sqrt((grad**2).mean())))
        jm_v, ji_v = _val_eval(kind, maker, informed, val_innov)
        hist.append(dict(iter=rnd, JM_val=jm_v, JI_val=ji_v, lr=float(decay),
                         grad_norm=float(np.mean(grad_norms))))
        if rnd % 10 == 0 or rnd == rounds - 1:
            log(f"  spsa/{kind} round {rnd}/{rounds} JM={jm_v:.3f} JI={ji_v:.3f}")
    return maker, informed, hist, dict(episodes=episodes)


def _block_agent_spec(name, theta):
    if name == 'maker':
        std0, scale, lo, hi = MAKER_STD0, MAKER_LR_SCALE, MAKER_LO, MAKER_HI
    else:
        std0, scale, lo, hi = INF_STD0, INF_LR_SCALE, INF_LO, INF_HI
    return (np.tile(np.log(std0), N_BLOCKS), np.tile(scale, N_BLOCKS),
            np.tile(lo - 0.1, N_BLOCKS), np.tile(hi + 0.1, N_BLOCKS))

# --------------------------------------------------------------- PPO block --
def _gaussian_logp(x, mean, logstd):
    return (-0.5 * (((x - mean) / np.exp(logstd))**2
                    + np.log(2 * math.pi) + 2 * logstd)).sum(axis=tuple(range(1, x.ndim)))

def train_ppo_block(cfg, val_innov, log, seed=2):
    c = cfg['ppo_block']; kind = 'block'
    rng = np.random.default_rng(seed)
    maker, informed = init_policies(kind, cfg['init_seed'])
    agents = {}
    for name, theta in [('maker', maker), ('informed', informed)]:
        logstd0, lr_scale, lo, hi = _block_agent_spec(name, theta)
        agents[name] = dict(mean=theta.ravel().copy(), logstd=logstd0,
                            shape=theta.shape, lr_scale=lr_scale, lo=lo, hi=hi)
        agents[name]['adam'] = Adam(np.concatenate([agents[name]['mean'],
                                                    agents[name]['logstd']]))
    hist, episodes = [], 0
    for it in range(c['iters']):
        lr = c['lr'] * (0.3 + 0.7 * (1 - it / max(c['iters'] - 1, 1)))
        samples, old_logp = {}, {}
        for name in agents:
            a = agents[name]
            eps = rng.standard_normal((c['batch'], a['mean'].size))
            samples[name] = a['mean'] + np.exp(a['logstd']) * eps
            old_logp[name] = _gaussian_logp(samples[name], a['mean'], a['logstd'])
        r = rollout(kind, maker, informed, make_innovations(c['batch'], rng),
                    maker_theta_sample=samples['maker'].reshape(c['batch'], N_BLOCKS, 4),
                    informed_theta_sample=samples['informed'].reshape(c['batch'], N_BLOCKS, 2))
        episodes += c['batch']
        returns = {'maker': r['JM'], 'informed': r['JI']}
        grad_norms = []
        for name in agents:
            a = agents[name]
            adv = (returns[name] - returns[name].mean()) / (returns[name].std() + 1e-8)
            x = samples[name]
            for _ in range(c['epochs']):
                perm = rng.permutation(c['batch'])
                for s0 in range(0, c['batch'], c['minibatch']):
                    idx = perm[s0:s0 + c['minibatch']]
                    xb, ab = x[idx], adv[idx]
                    logp = _gaussian_logp(xb, a['mean'], a['logstd'])
                    ratio = np.exp(np.clip(logp - old_logp[name][idx], -20, 20))
                    active = ((ab > 0) & (ratio < 1 + c['clip'])) | \
                             ((ab < 0) & (ratio > 1 - c['clip']))
                    g_logp = np.where(active, ratio * ab, 0.0) / len(idx)
                    std = np.exp(a['logstd'])
                    z = (xb - a['mean']) / std
                    g_mean = (g_logp[:, None] * z / std).sum(0)
                    g_logstd = (g_logp[:, None] * (z**2 - 1)).sum(0) \
                        + c['entropy'] * np.ones_like(a['logstd'])
                    grad = np.concatenate([g_mean, g_logstd])
                    grad, gn = clip_grads(grad, 5.0); grad_norms.append(gn)
                    vec = np.concatenate([a['mean'], a['logstd']])
                    lr_vec = lr * np.concatenate([a['lr_scale'],
                                                  0.05 * np.ones_like(a['logstd'])])
                    vec = a['adam'].step(vec, grad, lr_vec, sign=+1)
                    a['mean'] = np.clip(vec[:a['mean'].size], a['lo'], a['hi'])
                    a['logstd'] = np.clip(vec[a['mean'].size:], -4.0, -0.5)
        maker = agents['maker']['mean'].reshape(N_BLOCKS, 4)
        informed = agents['informed']['mean'].reshape(N_BLOCKS, 2)
        if it % 10 == 0 or it == c['iters'] - 1:
            jm_v, ji_v = _val_eval(kind, maker, informed, val_innov)
            hist.append(dict(iter=it, JM_val=jm_v, JI_val=ji_v,
                             JM_train=float(r['JM'].mean()), JI_train=float(r['JI'].mean()),
                             std_maker=float(np.exp(agents['maker']['logstd']).mean()),
                             std_inf=float(np.exp(agents['informed']['logstd']).mean()),
                             grad_norm=float(np.mean(grad_norms))))
            if it % 50 == 0 or it == c['iters'] - 1:
                log(f"  ppo/block iter {it}/{c['iters']} JM={jm_v:.3f} JI={ji_v:.3f}")
    return maker, informed, hist, dict(episodes=episodes)

# --------------------------------------------------------------- PPO state --
def _gae(rewards, values, lam):
    B, N = rewards.shape
    adv = np.zeros_like(rewards); last = np.zeros(B)
    for i in reversed(range(N)):
        v_next = values[:, i + 1] if i + 1 < N else np.zeros(B)
        delta = rewards[:, i] + v_next - values[:, i]
        last = delta + lam * last
        adv[:, i] = last
    return adv

def train_ppo_state(cfg, val_innov, log, seed=3):
    c = cfg['ppo_state']; kind = 'state'
    rng = np.random.default_rng(seed)
    maker, informed = init_policies(kind, cfg['init_seed'])
    spec = {
        'maker': dict(actor=maker, logstd=np.log(MAKER_STD0),
                      value=init_mlp(3, 1, rng, hidden=HIDDEN), obs_dim=3, act_dim=4),
        'informed': dict(actor=informed, logstd=np.full(1, c['logstd_inf']),
                         value=init_mlp(5, 1, rng, hidden=HIDDEN), obs_dim=5, act_dim=1),
    }
    for a in spec.values():
        a['adam_actor'] = Adam(a['actor']); a['adam_value'] = Adam(a['value'])
        a['adam_logstd'] = Adam(a['logstd'])
    hist, episodes = [], 0
    for it in range(c['iters']):
        decay = 0.3 + 0.7 * (1 - it / max(c['iters'] - 1, 1))
        r = rollout(kind, spec['maker']['actor'], spec['informed']['actor'],
                    make_innovations(c['batch'], rng), rng=rng,
                    maker_std=np.exp(spec['maker']['logstd']),
                    informed_std=np.exp(spec['informed']['logstd']), collect=True)
        episodes += c['batch']
        tr = r['transitions']
        grad_norms = []
        for name, a in spec.items():
            obs = tr['obs_m'] if name == 'maker' else tr['obs_i']
            act = tr['act_m'] if name == 'maker' else tr['act_i']
            rew = tr['r_m'] if name == 'maker' else tr['r_i']
            old_logp = tr['logp_m'] if name == 'maker' else tr['logp_i']
            B, N, _ = obs.shape
            vals, _ = mlp_forward(a['value'], obs.reshape(B * N, -1))
            vals = vals.reshape(B, N)
            adv = _gae(rew, vals, c['gae_lambda'])
            targets = (adv + vals).ravel()
            adv_n = ((adv - adv.mean()) / (adv.std() + 1e-8)).ravel()
            obs_f, act_f, old_f = obs.reshape(B * N, -1), act.reshape(B * N, -1), old_logp.ravel()
            for _ in range(c['epochs']):
                perm = rng.permutation(B * N)
                for s0 in range(0, B * N, c['minibatch']):
                    idx = perm[s0:s0 + c['minibatch']]
                    xb, ab, advb = obs_f[idx], act_f[idx], adv_n[idx]
                    mean, cache = mlp_forward(a['actor'], xb)
                    std = np.exp(a['logstd'])
                    logp = _gaussian_logp(ab, mean, a['logstd'])
                    ratio = np.exp(np.clip(logp - old_f[idx], -20, 20))
                    active = ((advb > 0) & (ratio < 1 + c['clip'])) | \
                             ((advb < 0) & (ratio > 1 - c['clip']))
                    g_logp = np.where(active, ratio * advb, 0.0) / len(idx)
                    z = (ab - mean) / std
                    g_mean = g_logp[:, None] * z / std
                    grads, _ = mlp_backward(a['actor'], cache, g_mean)
                    grads, gn = clip_grads(grads, 5.0); grad_norms.append(gn)
                    a['actor'] = a['adam_actor'].step(a['actor'], grads,
                                                      c['lr_actor'] * decay, sign=+1)
                    g_logstd = (g_logp[:, None] * (z**2 - 1)).sum(0) \
                        + c['entropy'] * np.ones_like(a['logstd'])
                    a['logstd'] = np.clip(a['adam_logstd'].step(
                        a['logstd'], g_logstd, c['lr_actor'] * decay, sign=+1), -4.0, -0.5)
                    # value regression (descent)
                    v_pred, v_cache = mlp_forward(a['value'], xb)
                    err = v_pred[:, 0] - targets[idx]
                    gv, _ = mlp_backward(a['value'], v_cache,
                                         (2 * err / len(idx))[:, None])
                    gv, _ = clip_grads(gv, 5.0)
                    a['value'] = a['adam_value'].step(a['value'], gv,
                                                      c['lr_value'] * decay, sign=-1)
        if it % 10 == 0 or it == c['iters'] - 1:
            jm_v, ji_v = _val_eval(kind, spec['maker']['actor'],
                                   spec['informed']['actor'], val_innov)
            hist.append(dict(iter=it, JM_val=jm_v, JI_val=ji_v,
                             JM_train=float(r['JM'].mean()), JI_train=float(r['JI'].mean()),
                             std_maker=float(np.exp(spec['maker']['logstd']).mean()),
                             std_inf=float(np.exp(spec['informed']['logstd']).mean()),
                             grad_norm=float(np.mean(grad_norms))))
            if it % 50 == 0 or it == c['iters'] - 1:
                log(f"  ppo/state iter {it}/{c['iters']} JM={jm_v:.3f} JI={ji_v:.3f}")
    return spec['maker']['actor'], spec['informed']['actor'], hist, dict(episodes=episodes)


def _block_theta_feature(name, theta):
    lo, hi = (MAKER_LO, MAKER_HI) if name == 'maker' else (INF_LO, INF_HI)
    lo_t, hi_t = np.tile(lo, N_BLOCKS), np.tile(hi, N_BLOCKS)
    return (np.clip(theta, lo_t, hi_t) - lo_t) / (hi_t - lo_t)

def _block_theta_feature_grad(name, theta):
    lo, hi = (MAKER_LO, MAKER_HI) if name == 'maker' else (INF_LO, INF_HI)
    lo_t, hi_t = np.tile(lo, N_BLOCKS), np.tile(hi, N_BLOCKS)
    inside = (theta > lo_t) & (theta < hi_t)
    return inside / (hi_t - lo_t)

def _sac_act_feature(name, act):
    """Bounded action features for Q(s,a): prevents linear extrapolation
    of Q in raw action (pilot failure: actor pushed speed to extremes)."""
    if name == 'maker':
        return (np.clip(act, MAKER_LO, MAKER_HI) - MAKER_LO) / (MAKER_HI - MAKER_LO)
    return np.tanh(act)

def _sac_act_feature_grad(name, act):
    if name == 'maker':
        inside = (act > MAKER_LO) & (act < MAKER_HI)
        return inside / (MAKER_HI - MAKER_LO)
    return 1 - np.tanh(act)**2

# --------------------------------------------------------------- SAC block --
def train_sac_block(cfg, val_innov, log, seed=4):
    """Episodic entropy-regularised twin-Q actor-critic over schedule samples."""
    c = cfg['sac_block']; kind = 'block'
    rng = np.random.default_rng(seed)
    maker, informed = init_policies(kind, cfg['init_seed'])
    agents = {}
    for name, theta, temp in [('maker', maker, c['temp_maker']),
                              ('informed', informed, c['temp_inf'])]:
        dim = theta.size
        logstd0, lr_scale, lo, hi = _block_agent_spec(name, theta)
        agents[name] = dict(
            mean=theta.ravel().copy(), logstd=logstd0,
            shape=theta.shape, temp=temp, lr_scale=lr_scale, lo=lo, hi=hi,
            q1=init_mlp(dim, 1, rng, hidden=64), q2=init_mlp(dim, 1, rng, hidden=64),
            replay_x=np.zeros((0, dim)), replay_y=np.zeros(0))
        a = agents[name]
        a['adam_actor'] = Adam(np.concatenate([a['mean'], a['logstd']]))
        a['adam_q1'] = Adam(a['q1']); a['adam_q2'] = Adam(a['q2'])
    hist, episodes = [], 0
    for it in range(c['iters']):
        samples = {}
        for name, a in agents.items():
            samples[name] = a['mean'] + np.exp(a['logstd']) * \
                rng.standard_normal((c['batch'], a['mean'].size))
        r = rollout(kind, maker, informed, make_innovations(c['batch'], rng),
                    maker_theta_sample=samples['maker'].reshape(c['batch'], N_BLOCKS, 4),
                    informed_theta_sample=samples['informed'].reshape(c['batch'], N_BLOCKS, 2))
        episodes += c['batch']
        returns = {'maker': r['JM'], 'informed': r['JI']}
        grad_norms = []
        for name, a in agents.items():
            a['replay_x'] = np.concatenate([a['replay_x'], samples[name]])[-c['replay_cap']:]
            a['replay_y'] = np.concatenate([a['replay_y'], returns[name]])[-c['replay_cap']:]
            for _ in range(c['grad_steps']):
                idx = rng.integers(0, len(a['replay_y']), size=c['sample'])
                xb, yb = _block_theta_feature(name, a['replay_x'][idx]), a['replay_y'][idx]
                for qk, ak in [('q1', 'adam_q1'), ('q2', 'adam_q2')]:
                    pred, cache = mlp_forward(a[qk], xb)
                    err = pred[:, 0] - yb
                    grads, _ = mlp_backward(a[qk], cache, (2 * err / len(idx))[:, None])
                    grads, gn = clip_grads(grads, 5.0)
                    a[qk] = a[ak].step(a[qk], grads, c['lr_q'], sign=-1)
                # actor: reparameterised sample, maximise min-Q + temp*entropy
                eps = rng.standard_normal((c['sample'], a['mean'].size))
                std = np.exp(a['logstd'])
                theta_s = a['mean'] + std * eps
                feat_s = _block_theta_feature(name, theta_s)
                q1v, cache1 = mlp_forward(a['q1'], feat_s)
                q2v, cache2 = mlp_forward(a['q2'], feat_s)
                use1 = (q1v[:, 0] <= q2v[:, 0])
                g_theta = np.zeros_like(theta_s)
                for use, qk, cache in [(use1, 'q1', cache1), (~use1, 'q2', cache2)]:
                    if use.any():
                        gy = np.zeros((c['sample'], 1)); gy[use, 0] = 1.0 / c['sample']
                        _, gx = mlp_backward(a[qk], cache, gy)
                        g_theta += gx * _block_theta_feature_grad(name, theta_s)
                grad_norms.append(float(np.linalg.norm(g_theta)))
                g_mean = g_theta.sum(0)
                g_logstd = (g_theta * (std * eps)).sum(0) + a['temp']
                grad = np.concatenate([g_mean, g_logstd])
                grad, _ = clip_grads(grad, 5.0)
                vec = np.concatenate([a['mean'], a['logstd']])
                lr_vec = c['lr_actor'] * np.concatenate(
                    [a['lr_scale'], 0.05 * np.ones_like(a['logstd'])])
                vec = a['adam_actor'].step(vec, grad, lr_vec, sign=+1)
                a['mean'] = np.clip(vec[:a['mean'].size], a['lo'], a['hi'])
                a['logstd'] = np.clip(vec[a['mean'].size:], -4.0, -0.5)
        maker = agents['maker']['mean'].reshape(N_BLOCKS, 4)
        informed = agents['informed']['mean'].reshape(N_BLOCKS, 2)
        if it % 10 == 0 or it == c['iters'] - 1:
            jm_v, ji_v = _val_eval(kind, maker, informed, val_innov)
            hist.append(dict(iter=it, JM_val=jm_v, JI_val=ji_v,
                             JM_train=float(r['JM'].mean()), JI_train=float(r['JI'].mean()),
                             std_maker=float(np.exp(agents['maker']['logstd']).mean()),
                             std_inf=float(np.exp(agents['informed']['logstd']).mean()),
                             grad_norm=float(np.mean(grad_norms))))
            if it % 50 == 0 or it == c['iters'] - 1:
                log(f"  sac/block iter {it}/{c['iters']} JM={jm_v:.3f} JI={ji_v:.3f}")
    return maker, informed, hist, dict(episodes=episodes)

# --------------------------------------------------------------- SAC state --
class Replay:
    def __init__(self, cap):
        self.cap = cap; self.data = None; self.n = 0; self.ptr = 0
    def add(self, arrays):
        flat = {k: v.reshape(-1, *v.shape[2:]) if v.ndim > 2 else v.ravel()
                for k, v in arrays.items()}
        m = len(next(iter(flat.values())))
        if self.data is None:
            self.data = {k: np.zeros((self.cap, *v.shape[1:])) for k, v in flat.items()}
        idx = (self.ptr + np.arange(m)) % self.cap
        for k, v in flat.items():
            self.data[k][idx] = v
        self.ptr = (self.ptr + m) % self.cap
        self.n = min(self.n + m, self.cap)
    def sample(self, rng, size):
        idx = rng.integers(0, self.n, size=size)
        return {k: v[idx] for k, v in self.data.items()}

def train_sac_state(cfg, val_innov, log, seed=5):
    """Sequential SAC: twin Q(s,a), target Qs, replay, Gaussian actor
    (unsquashed raw action; bounds applied by the environment transform)."""
    c = cfg['sac_state']; kind = 'state'
    rng = np.random.default_rng(seed)
    maker, informed = init_policies(kind, cfg['init_seed'])
    spec = {}
    for name, actor, obs_dim, act_dim, ls, temp in [
            ('maker', maker, 3, 4, None, c['temp_maker']),
            ('informed', informed, 5, 1, c['logstd_inf'], c['temp_inf'])]:
        a = dict(actor=actor, logstd=(np.log(MAKER_STD0) if ls is None else np.full(act_dim, ls)), temp=temp,
                 q1=init_mlp(obs_dim + act_dim, 1, rng, hidden=64),
                 q2=init_mlp(obs_dim + act_dim, 1, rng, hidden=64),
                 replay=Replay(c['replay_cap']))
        a['tq1'], a['tq2'] = copy_params(a['q1']), copy_params(a['q2'])
        a['adam_actor'] = Adam(a['actor']); a['adam_logstd'] = Adam(a['logstd'])
        a['adam_q1'] = Adam(a['q1']); a['adam_q2'] = Adam(a['q2'])
        spec[name] = a
    hist, episodes = [], 0
    for it in range(c['iters']):
        r = rollout(kind, spec['maker']['actor'], spec['informed']['actor'],
                    make_innovations(c['batch'], rng), rng=rng,
                    maker_std=np.exp(spec['maker']['logstd']),
                    informed_std=np.exp(spec['informed']['logstd']), collect=True)
        episodes += c['batch']
        tr = r['transitions']
        spec['maker']['replay'].add(dict(obs=tr['obs_m'], act=tr['act_m'],
                                         rew=tr['r_m'], obs_next=tr['obs_m_next'],
                                         done=tr['done']))
        spec['informed']['replay'].add(dict(obs=tr['obs_i'], act=tr['act_i'],
                                            rew=tr['r_i'], obs_next=tr['obs_i_next'],
                                            done=tr['done']))
        grad_norms = []
        if it >= 1:
            for gs in range(c['grad_steps']):
                for name, a in spec.items():
                    b = a['replay'].sample(rng, c['sample'])
                    obs, act, rew = b['obs'], b['act'], b['rew']
                    obs_n, done = b['obs_next'], b['done']
                    # target: sample next action from current actor
                    mean_n, _ = mlp_forward(a['actor'], obs_n)
                    std = np.exp(a['logstd'])
                    act_n = mean_n + std * rng.standard_normal(mean_n.shape)
                    logp_n = _gaussian_logp(act_n, mean_n, a['logstd'])
                    sa_n = np.column_stack([obs_n, _sac_act_feature(name, act_n)])
                    tq = np.minimum(mlp_forward(a['tq1'], sa_n)[0][:, 0],
                                    mlp_forward(a['tq2'], sa_n)[0][:, 0])
                    y = rew + c['gamma'] * (1 - done) * (tq - a['temp'] * logp_n)
                    sa = np.column_stack([obs, _sac_act_feature(name, act)])
                    for qk, ak in [('q1', 'adam_q1'), ('q2', 'adam_q2')]:
                        pred, cache = mlp_forward(a[qk], sa)
                        err = pred[:, 0] - y
                        grads, _ = mlp_backward(a[qk], cache,
                                                (2 * err / len(y))[:, None])
                        grads, _ = clip_grads(grads, 5.0)
                        a[qk] = a[ak].step(a[qk], grads, c['lr_q'], sign=-1)
                    if it < c['warmup_iters'] or gs % c['actor_delay'] != 0:
                        a['tq1'] = polyak(a['tq1'], a['q1'], c['tau'])
                        a['tq2'] = polyak(a['tq2'], a['q2'], c['tau'])
                        continue
                    # actor update through min-Q
                    mean, cache_a = mlp_forward(a['actor'], obs)
                    eps = rng.standard_normal(mean.shape)
                    act_s = mean + std * eps
                    sa_s = np.column_stack([obs, _sac_act_feature(name, act_s)])
                    q1v, cache1 = mlp_forward(a['q1'], sa_s)
                    q2v, cache2 = mlp_forward(a['q2'], sa_s)
                    use1 = q1v[:, 0] <= q2v[:, 0]
                    g_act = np.zeros_like(act_s)
                    for use, qk, cache in [(use1, 'q1', cache1), (~use1, 'q2', cache2)]:
                        if use.any():
                            gy = np.zeros((len(obs), 1)); gy[use, 0] = 1.0 / len(obs)
                            _, gx = mlp_backward(a[qk], cache, gy)
                            g_act += gx[:, obs.shape[1]:] * _sac_act_feature_grad(name, act_s)
                    grad_norms.append(float(np.linalg.norm(g_act)))
                    grads, _ = mlp_backward(a['actor'], cache_a, g_act)
                    grads, _ = clip_grads(grads, 5.0)
                    a['actor'] = a['adam_actor'].step(a['actor'], grads,
                                                      c['lr_actor'], sign=+1)
                    g_logstd = (g_act * (std * eps)).sum(0) + a['temp']
                    a['logstd'] = np.clip(a['adam_logstd'].step(
                        a['logstd'], g_logstd, 0.1 * c['lr_actor'], sign=+1), -4.0, -0.5)
                    a['tq1'] = polyak(a['tq1'], a['q1'], c['tau'])
                    a['tq2'] = polyak(a['tq2'], a['q2'], c['tau'])
        if it % 10 == 0 or it == c['iters'] - 1:
            jm_v, ji_v = _val_eval(kind, spec['maker']['actor'],
                                   spec['informed']['actor'], val_innov)
            hist.append(dict(iter=it, JM_val=jm_v, JI_val=ji_v,
                             JM_train=float(r['JM'].mean()), JI_train=float(r['JI'].mean()),
                             std_maker=float(np.exp(spec['maker']['logstd']).mean()),
                             std_inf=float(np.exp(spec['informed']['logstd']).mean()),
                             grad_norm=float(np.mean(grad_norms)) if grad_norms else 0.0))
            if it % 50 == 0 or it == c['iters'] - 1:
                log(f"  sac/state iter {it}/{c['iters']} JM={jm_v:.3f} JI={ji_v:.3f}")
    return spec['maker']['actor'], spec['informed']['actor'], hist, dict(episodes=episodes)

TRAINERS = {
    ('spsa', 'block'): lambda cfg, v, log: train_spsa('block', cfg, v, log, seed=11),
    ('spsa', 'state'): lambda cfg, v, log: train_spsa('state', cfg, v, log, seed=12),
    ('ppo', 'block'): lambda cfg, v, log: train_ppo_block(cfg, v, log, seed=21),
    ('ppo', 'state'): lambda cfg, v, log: train_ppo_state(cfg, v, log, seed=22),
    ('sac', 'block'): lambda cfg, v, log: train_sac_block(cfg, v, log, seed=31),
    ('sac', 'state'): lambda cfg, v, log: train_sac_state(cfg, v, log, seed=32),
}
CELLS = [(a, k) for a in ['spsa', 'ppo', 'sac'] for k in ['block', 'state']]

# ------------------------------------------------------------- Nash gap -----
def nash_gap_approx(kind, maker, informed, innovations, base):
    """Lower-bound deviation gains from explicit candidate sets (common seeds).

    Maker candidates: constant schedules on a (beta0,beta_alpha,betaQ) grid,
    kappa=kappa0, against the trained informed policy.
    Informed candidates: (m,hurdle) myopic-edge schedules against the trained
    maker policy (for state maker, quotes/kappa come from the maker MLP).
    """
    best_m, best_m_desc = base['JM'], 'trained'
    for b0 in [0.0, 0.15, 0.3, 0.45, 0.621, 0.8, 1.0]:
        for ba in [0.0, 0.15, 0.307, 0.45, 0.6]:
            for bQ in [0.0, 0.1]:
                cand = np.tile(maker_to_raw([b0, ba, bQ, KAPPA0]), (N_BLOCKS, 1))
                # maker candidate is a block schedule; informed keeps its class:
                # emulate by rollout with kind of informed via mixed call below
                jm = _mixed_rollout(cand, kind, informed, innovations)['JM'].mean()
                if jm > best_m:
                    best_m, best_m_desc = float(jm), f'const b0={b0},ba={ba},bQ={bQ}'
    # time-varying skew candidate: beta_alpha = A(t) per block, beta0=0
    cand = np.array([maker_to_raw([0.0, A_of_t((j + 0.5) / N_BLOCKS), 0.0, KAPPA0])
                     for j in range(N_BLOCKS)])
    jm = _mixed_rollout(cand, kind, informed, innovations)['JM'].mean()
    if jm > best_m:
        best_m, best_m_desc = float(jm), 'beta_alpha=A(t) blocks, b0=0'
    # harvest-cycle schedules: build Z-variance at (b0=0,kappa=kappa0),
    # harvest at (b0_hi,kappa_hi,bQ_hi); beta_alpha=A(t) throughout
    for cycle in ['BH', 'BBH', 'BHH', 'BBBH']:
        for phase in range(len(cycle)):
            pat = [cycle[(j + phase) % len(cycle)] for j in range(N_BLOCKS)]
            for b0_hi, kap_hi, bq_hi in [(0.8, 0.2, 0.0), (1.5, 0.35, 0.0),
                                         (1.5, 0.35, 0.4), (1.5, 0.07, 0.0)]:
                cand = np.array([
                    maker_to_raw([0.0, A_of_t((j + 0.5) / N_BLOCKS), 0.0, KAPPA0])
                    if pat[j] == 'B' else
                    maker_to_raw([b0_hi, A_of_t((j + 0.5) / N_BLOCKS), bq_hi, kap_hi])
                    for j in range(N_BLOCKS)])
                jm = _mixed_rollout(cand, kind, informed, innovations)['JM'].mean()
                if jm > best_m:
                    best_m = float(jm)
                    best_m_desc = (f'harvest {cycle} phase{phase} '
                                   f'b0={b0_hi},kappa={kap_hi},bQ={bq_hi}')
    best_i, best_i_desc = base['JI'], 'trained'
    for m in [0.0, 0.5, 0.8, 1.0, 1.2, 1.5]:
        for h in [-0.2, 0.0, 0.2, 0.5]:
            cand_i = np.tile(inf_to_raw([m, h]), (N_BLOCKS, 1))
            ji = _mixed_rollout_inf(kind, maker, cand_i, innovations)['JI'].mean()
            if ji > best_i:
                best_i, best_i_desc = float(ji), f'm={m},h={h}'
    gain_m = max(0.0, best_m - base['JM'])
    gain_i = max(0.0, best_i - base['JI'])
    return dict(gain_maker=gain_m, gain_informed=gain_i,
                nash_gap=gain_m + gain_i, best_maker_JM=best_m,
                best_maker_desc=best_m_desc, best_informed_JI=best_i,
                best_informed_desc=best_i_desc)

def _mixed_rollout(maker_block, informed_kind, informed, innovations):
    """Block-schedule maker vs informed of either class."""
    if informed_kind == 'block':
        return rollout('block', maker_block, informed, innovations)
    return _rollout_mixed(maker_block, None, None, informed, innovations)

def _mixed_rollout_inf(maker_kind, maker, informed_block, innovations):
    if maker_kind == 'block':
        return rollout('block', maker, informed_block, innovations)
    return _rollout_mixed(None, maker, informed_block, None, innovations)

def _rollout_mixed(maker_block, maker_mlp, informed_block, informed_mlp, innovations):
    """Deterministic rollout with one agent block-schedule, other state MLP."""
    alpha_eps, z_eps = innovations
    B, N = alpha_eps.shape; dt = T / N; spb = N // N_BLOCKS
    alpha = np.zeros(B); Z = np.zeros(B); QI = np.zeros(B); QU = np.zeros(B)
    JM = np.zeros(B); JI = np.zeros(B)
    rho_a = math.exp(-ETA_A * dt)
    sd_a = SIG_A * math.sqrt((1 - math.exp(-2 * ETA_A * dt)) / (2 * ETA_A))
    rho_z = math.exp(-ETA_Z * dt)
    sd_z_unit = math.sqrt((1 - math.exp(-2 * ETA_Z * dt)) / (2 * ETA_Z))
    for i in range(N):
        t = i * dt; At = A_of_t(t); blk = min(i // spb, N_BLOCKS - 1)
        QM = -(QI + QU)
        if maker_block is not None:
            raw_m = np.tile(maker_block[blk], (B, 1))
        else:
            raw_m, _ = mlp_forward(maker_mlp, maker_obs(t, alpha, QM))
        p = raw_to_maker(raw_m)
        b0, ba, bQ, kappa = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        dp = b0 + ba * alpha - bQ * QM
        dm = b0 - ba * alpha + bQ * QM
        if informed_block is not None:
            mh = raw_to_inf(np.tile(informed_block[blk], (B, 1)))
            nu = mh[:, 0] * (np.maximum(At * alpha - dp - mh[:, 1], 0)
                             - np.maximum(-At * alpha - dm - mh[:, 1], 0)) / (2 * kappa)
        else:
            u, _ = mlp_forward(informed_mlp, informed_obs(t, alpha, dp, dm, QI))
            nu = NU_MAX * np.tanh(u[:, 0])
        vp, vm = np.maximum(nu, 0), np.maximum(-nu, 0)
        zp, zm = np.maximum(Z, 0), np.maximum(-Z, 0)
        JI += (-(dp + kappa * vp) * vp - (dm + kappa * vm) * vm + At * alpha * nu) * dt
        JM += ((dp + kappa * vp) * vp + (dm + kappa * vm) * vm
               + (dp + kappa * zp) * zp + (dm + kappa * zm) * zm
               - At * alpha * (nu + Z)) * dt
        QI += nu * dt; QU += Z * dt
        vol_z = SIG_TILDE_Z * (KAPPA0 / kappa) * np.exp(-(K0 * b0 + KQ * bQ))
        Z = rho_z * Z + vol_z * sd_z_unit * z_eps[:, i]
        alpha = rho_a * alpha + sd_a * alpha_eps[:, i]
    return dict(JM=JM, JI=JI)


# ------------------------------------------------- independent cash+MTM audit --
def cash_mtm_rollout(kind, maker, informed, innovations, s_eps):
    """Independent audit simulator: explicit cash accounts + terminal
    inventory marked at S_T, no potential shaping, no drift rewriting.
    dS = alpha dt + sigma_S dW; buys execute at S+delta+ + kappa*nu+,
    sells at S-delta- - kappa*nu-.  JM+JI+JU = 0 pathwise by construction
    (cash transfers cancel, inventories sum to zero)."""
    alpha_eps, z_eps = innovations
    B, N = alpha_eps.shape; dt = T / N; spb = N // N_BLOCKS
    alpha = np.zeros(B); Z = np.zeros(B); S = np.zeros(B)
    QI = np.zeros(B); QU = np.zeros(B)
    XM = np.zeros(B); XI = np.zeros(B); XU = np.zeros(B)
    comp = {k: np.zeros(B) for k in ['kappa_Z2', 'beta0_absZ', 'ba_alpha_Z',
                                     'minus_bQ_QM_Z']}
    rho_a = math.exp(-ETA_A * dt)
    sd_a = SIG_A * math.sqrt((1 - math.exp(-2 * ETA_A * dt)) / (2 * ETA_A))
    rho_z = math.exp(-ETA_Z * dt)
    sd_z = math.sqrt((1 - math.exp(-2 * ETA_Z * dt)) / (2 * ETA_Z))
    for i in range(N):
        t = i * dt; At = A_of_t(t); blk = min(i // spb, N_BLOCKS - 1)
        QM = -(QI + QU)
        if kind == 'block':
            raw_m = np.tile(maker[blk], (B, 1))
        else:
            raw_m, _ = mlp_forward(maker, maker_obs(t, alpha, QM))
        p = raw_to_maker(raw_m)
        b0, ba, bQ, kappa = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        dp = b0 + ba * alpha - bQ * QM
        dm = b0 - ba * alpha + bQ * QM
        if kind == 'block':
            mh = raw_to_inf(np.tile(informed[blk], (B, 1)))
            nu = mh[:, 0] * (np.maximum(At * alpha - dp - mh[:, 1], 0)
                             - np.maximum(-At * alpha - dm - mh[:, 1], 0)) / (2 * kappa)
        else:
            u, _ = mlp_forward(informed, informed_obs(t, alpha, dp, dm, QI))
            nu = NU_MAX * np.tanh(u[:, 0])
        vp, vm = np.maximum(nu, 0), np.maximum(-nu, 0)
        zp, zm = np.maximum(Z, 0), np.maximum(-Z, 0)
        ask, bid = S + dp, S - dm
        XI += (-(ask + kappa * vp) * vp + (bid - kappa * vm) * vm) * dt
        XU += (-(ask + kappa * zp) * zp + (bid - kappa * zm) * zm) * dt
        XM += ((ask + kappa * vp) * vp + (ask + kappa * zp) * zp
               - (bid - kappa * vm) * vm - (bid - kappa * zm) * zm) * dt
        comp['kappa_Z2'] += kappa * Z**2 * dt
        comp['beta0_absZ'] += b0 * np.abs(Z) * dt
        comp['ba_alpha_Z'] += ba * alpha * Z * dt
        comp['minus_bQ_QM_Z'] += -bQ * QM * Z * dt
        QI += nu * dt; QU += Z * dt
        vol_z = SIG_TILDE_Z * (KAPPA0 / kappa) * np.exp(-(K0 * b0 + KQ * bQ))
        Z = rho_z * Z + vol_z * sd_z * z_eps[:, i]
        S = S + alpha * dt + SIG_S * math.sqrt(dt) * s_eps[:, i]
        alpha = rho_a * alpha + sd_a * alpha_eps[:, i]
    QM = -(QI + QU)
    return dict(JM=XM + QM * S, JI=XI + QI * S, JU=XU + QU * S,
                revU=sum(comp.values()), components=comp)

def audit_policies(policies, innovations, s_seed=424242):
    """policies: list of (cell, kind, maker, informed). Common alpha/Z
    innovations (the eval seeds) and common S Brownian innovations."""
    B, N = innovations[0].shape
    s_eps = np.random.default_rng(s_seed).standard_normal((B, N))
    rows = []
    for cell, kind, maker, informed in policies:
        shaped = rollout(kind, maker, informed, innovations)
        cash = cash_mtm_rollout(kind, maker, informed, innovations, s_eps)
        dM, dI = cash['JM'] - shaped['JM'], cash['JI'] - shaped['JI']
        rows.append(dict(
            cell=cell,
            shaped_JM=float(shaped['JM'].mean()), shaped_JI=float(shaped['JI'].mean()),
            cash_JM=float(cash['JM'].mean()),
            cash_JM_se=float(cash['JM'].std() / math.sqrt(B)),
            cash_JI=float(cash['JI'].mean()),
            cash_JI_se=float(cash['JI'].std() / math.sqrt(B)),
            cash_JU=float(cash['JU'].mean()), revU=float(cash['revU'].mean()),
            diff_JM=float(dM.mean()), diff_JM_se=float(dM.std() / math.sqrt(B)),
            diff_JI=float(dI.mean()), diff_JI_se=float(dI.std() / math.sqrt(B)),
            sum3_max_abs=float(np.abs(cash['JM'] + cash['JI'] + cash['JU']).max()),
            components={k: float(v.mean()) for k, v in cash['components'].items()}))
    return rows

# ------------------------------------------------------------ run / report --
def stability(hist):
    if len(hist) < 4:
        return dict(JM_last_sd=0.0, JI_last_sd=0.0, JM_final_minus_best=0.0)
    k = max(3, len(hist) // 4)
    jm = np.array([h['JM_val'] for h in hist]); ji = np.array([h['JI_val'] for h in hist])
    return dict(JM_last_sd=float(jm[-k:].std()), JI_last_sd=float(ji[-k:].std()),
                JM_final_minus_best=float(jm[-1] - jm.max()),
                JM_val_first=float(jm[0]), JM_val_best=float(jm.max()))

def validate_theory(log):
    ana = analytic_theory()
    out = dict(analytic=ana, stated=dict(JM=THEORY['JM'], JI=THEORY['JI'],
                                         share=THEORY['share']))
    maker, informed = theory_policies()
    for n_steps in [50, 100, 200]:
        rng = np.random.default_rng(999)
        innov = make_innovations(20000, rng, n_steps=n_steps)
        ev = evaluate('block', maker, informed, innov)
        out[f'sim_N{n_steps}'] = {k: ev[k] for k in
                                  ['JM', 'JM_se', 'JI', 'JI_se', 'share',
                                   'vol_inf', 'vol_un', 'mean_spread']}
        log(f"validation N={n_steps}: JM={ev['JM']:.3f} (se {ev['JM_se']:.3f}) "
            f"JI={ev['JI']:.3f} (se {ev['JI_se']:.3f}) share={100*ev['share']:.1f}%")
    log(f"analytic: JM={ana['JM']:.3f} JI={ana['JI']:.3f} share={100*ana['share']:.1f}% "
        f"(stated 7.213 / 0.432 / 14.3%)")
    return out

def _save_cell_cache(path_json, path_npz, maker, informed, payload, pnl_jm, pnl_ji):
    with open(path_json, 'w') as f:
        json.dump(payload, f)
    np.savez(path_npz, maker_flat=flatten_params(maker),
             informed_flat=flatten_params(informed), pnl_JM=pnl_jm, pnl_JI=pnl_ji)

def _load_cell_cache(path_json, path_npz, kind):
    with open(path_json) as f:
        payload = json.load(f)
    z = np.load(path_npz)
    maker0, informed0 = init_policies(kind, 123)
    maker = unflatten_params(z['maker_flat'], maker0)
    informed = unflatten_params(z['informed_flat'], informed0)
    return maker, informed, payload, z['pnl_JM'], z['pnl_JI']

def run_all(out_dir, scale=1.0, force=False, cells=None):
    os.makedirs(os.path.join(out_dir, 'cache'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'figures'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'params'), exist_ok=True)
    log = Logger(os.path.join(out_dir, 'run.log'))
    cfg = default_config(scale)
    log(f"start scale={scale} cells={cells or CELLS} out={out_dir}")
    validation = validate_theory(log)
    eval_innov = make_innovations(cfg['eval_paths'],
                                  np.random.default_rng(cfg['eval_seed']))
    val_innov = make_innovations(cfg['val_paths'],
                                 np.random.default_rng(cfg['val_seed']))
    nash_innov = (eval_innov[0][:2000], eval_innov[1][:2000])
    # theory baseline on common eval seeds
    tm, ti = theory_policies()
    theory_ev = evaluate('block', tm, ti, eval_innov)
    theory_base_sub = evaluate('block', tm, ti, nash_innov)
    theory_nash = nash_gap_approx('block', tm, ti, nash_innov, theory_base_sub)
    log(f"theory eval: JM={theory_ev['JM']:.3f} JI={theory_ev['JI']:.3f} "
        f"share={100*theory_ev['share']:.1f}% nash_gap~{theory_nash['nash_gap']:.3f} "
        f"({theory_nash['best_maker_desc']})")
    results = []
    trained = {}
    for algo, kind in (cells or CELLS):
        cell = f"{algo}_{kind}"
        h = config_hash(cfg, cell)
        cj = os.path.join(out_dir, 'cache', f"{cell}_{h}.json")
        cn = os.path.join(out_dir, 'cache', f"{cell}_{h}.npz")
        if os.path.exists(cj) and os.path.exists(cn) and not force:
            maker, informed, payload, pnl_jm, pnl_ji = _load_cell_cache(cj, cn, kind)
            log(f"{cell}: cache hit {h}")
        else:
            log(f"{cell}: training (hash {h})")
            t0 = time.time()
            maker, informed, hist, meta = TRAINERS[(algo, kind)](cfg, val_innov, log)
            wall = time.time() - t0
            ev = evaluate(kind, maker, informed, eval_innov)
            base_sub = evaluate(kind, maker, informed, nash_innov)
            nash = nash_gap_approx(kind, maker, informed, nash_innov, base_sub)
            payload = dict(cell=cell, algo=algo, kind=kind, hash=h, wall_s=wall,
                           meta=meta, hist=hist, stability=stability(hist),
                           eval={k: v for k, v in ev.items()
                                 if k not in ('pnl_JM', 'pnl_JI')},
                           nash=nash)
            pnl_jm, pnl_ji = ev['pnl_JM'], ev['pnl_JI']
            _save_cell_cache(cj, cn, maker, informed, payload, pnl_jm, pnl_ji)
            log(f"{cell}: done {wall:.1f}s JM={ev['JM']:.3f} JI={ev['JI']:.3f} "
                f"share={100*ev['share']:.1f}% gap~{nash['nash_gap']:.3f}")
        payload['pnl_JM'] = pnl_jm; payload['pnl_JI'] = pnl_ji
        results.append(payload)
        trained[cell] = (maker, informed)
        np.savez(os.path.join(out_dir, 'params', f"{cell}.npz"),
                 maker_flat=flatten_params(maker),
                 informed_flat=flatten_params(informed))
    np.savez(os.path.join(out_dir, 'trained_params.npz'),
             **{f"{c}__maker": flatten_params(m) for c, (m, i) in trained.items()},
             **{f"{c}__informed": flatten_params(i) for c, (m, i) in trained.items()})
    theory_payload = dict(eval={k: v for k, v in theory_ev.items()
                                if k not in ('pnl_JM', 'pnl_JI')},
                          nash=theory_nash, pnl_JM=theory_ev['pnl_JM'],
                          pnl_JI=theory_ev['pnl_JI'])
    audit = audit_policies(
        [('theory_const', 'block', tm, ti)] +
        [(r['cell'], r['kind'], trained[r['cell']][0], trained[r['cell']][1])
         for r in results], eval_innov)
    for a in audit:
        log(f"audit {a['cell']}: shaped JM={a['shaped_JM']:.3f} cash JM={a['cash_JM']:.3f} "
            f"diff={a['diff_JM']:+.3f}+-{a['diff_JM_se']:.3f} | shaped JI={a['shaped_JI']:.3f} "
            f"cash JI={a['cash_JI']:.3f} diff={a['diff_JI']:+.3f}+-{a['diff_JI_se']:.3f} "
            f"| revU={a['revU']:.3f} sum3max={a['sum3_max_abs']:.1e}")
    make_figures(out_dir, results, theory_payload)
    write_outputs(out_dir, cfg, validation, theory_payload, results, log, audit=audit)
    log("all done")
    return results, theory_payload, validation

ALGO_COLOR = {'spsa': '#2471a3', 'ppo': '#c0392b', 'sac': '#1e8449'}

def make_figures(out_dir, results, theory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'figure.figsize': (11, 6.5), 'font.size': 12,
                         'axes.grid': True, 'grid.alpha': 0.3})
    figdir = os.path.join(out_dir, 'figures')
    t = (np.arange(N_STEPS) + 0.5) / N_STEPS
    def style(r):
        return dict(color=ALGO_COLOR[r['algo']],
                    ls='-' if r['kind'] == 'block' else '--', lw=2.2,
                    label=f"{r['algo'].upper()} {r['kind']}")
    # training curves
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True)
    for r in results:
        x = np.linspace(0, 1, len(r['hist']))
        ax[0].plot(x, [h['JM_val'] for h in r['hist']], **style(r))
        ax[1].plot(x, [h['JI_val'] for h in r['hist']], **style(r))
    ax[0].axhline(THEORY['JM'], color='k', ls=':', label='theory const')
    ax[1].axhline(THEORY['JI'], color='k', ls=':', label='theory const')
    ax[0].set_title('Maker $J^M$ on validation seeds'); ax[1].set_title('Informed $J^I$')
    for a in ax:
        a.set_xlabel('training progress (fraction)'); a.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(f'{figdir}/training_curves.png', dpi=130); plt.close(fig)
    # parameter paths
    fig, ax = plt.subplots(3, 2, figsize=(13, 11), sharex=True)
    panels = [('beta0', r'$\beta^0$ half-spread', THEORY['beta0']),
              ('beta_alpha', r'$\beta^\alpha$ signal skew', THEORY['beta_alpha']),
              ('betaQ', r'$\beta^Q$ inventory skew', 0.0),
              ('kappa', r'$\kappa$ book slope', THEORY['kappa']),
              ('m', 'informed multiplier $m$ (block only)', 1.0),
              ('hurdle', 'informed hurdle $h$ (block only)', 0.0)]
    for a, (key, title, th) in zip(ax.ravel(), panels):
        for r in results:
            if key in ('m', 'hurdle') and r['kind'] != 'block':
                continue
            a.plot(t, r['eval']['series'][key], **style(r))
        if key == 'beta_alpha':
            a.plot(t, A_of_t(t), color='grey', lw=1.5, ls='-.', label='$A(t)$')
        a.axhline(th, color='k', ls=':', lw=1.2)
        a.set_title(title); a.set_xlabel('t')
    ax[0, 0].legend(fontsize=9, ncol=2)
    fig.tight_layout(); fig.savefig(f'{figdir}/parameter_paths.png', dpi=130); plt.close(fig)
    # spread + flow mix
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.5), sharex=True)
    for r in results:
        s = r['eval']['series']
        ax[0].plot(t, s['spread'], **style(r))
        ax[1].plot(t[1:], 100 * np.array(s['share'])[1:], **style(r))
        ax[2].plot(t, s['inf_flow'], **style(r))
    ts = theory['eval']['series']
    ax[0].plot(t, ts['spread'], color='k', ls=':', lw=2, label='theory')
    ax[1].plot(t[1:], 100 * np.array(ts['share'])[1:], color='k', ls=':', lw=2, label='theory')
    ax[2].plot(t, ts['inf_flow'], color='k', ls=':', lw=2, label='theory')
    ax[2].plot(t, ts['un_flow'], color='grey', ls=':', lw=1.5, label='uninformed (theory)')
    ax[0].set_title('Quoted spread $2\\beta^0$ (mean)'); ax[0].set_ylabel('spread')
    ax[1].set_title('Informed share of gross flow (%)'); ax[1].set_ylabel('%')
    ax[2].set_title('Informed gross speed $E|\\nu|$'); ax[2].set_ylabel('qty/time')
    for a in ax:
        a.set_xlabel('t'); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f'{figdir}/spread_flow_mix.png', dpi=130); plt.close(fig)
    # PnL distributions
    labels = ['theory'] + [f"{r['algo'].upper()}\n{r['kind']}" for r in results]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    ax[0].boxplot([theory['pnl_JM']] + [r['pnl_JM'] for r in results],
                  labels=labels, showfliers=False)
    ax[1].boxplot([theory['pnl_JI']] + [r['pnl_JI'] for r in results],
                  labels=labels, showfliers=False)
    ax[0].set_title('Maker PnL distribution (drift/shaped, eval seeds)')
    ax[1].set_title('Informed PnL distribution')
    for a in ax:
        a.tick_params(axis='x', labelsize=9)
    fig.tight_layout(); fig.savefig(f'{figdir}/pnl_distributions.png', dpi=130); plt.close(fig)
    # Nash gap
    fig, ax = plt.subplots(figsize=(11, 5.5))
    names = ['theory'] + [f"{r['algo'].upper()} {r['kind']}" for r in results]
    gm = [theory['nash']['gain_maker']] + [r['nash']['gain_maker'] for r in results]
    gi = [theory['nash']['gain_informed']] + [r['nash']['gain_informed'] for r in results]
    ax.bar(names, gm, label='maker deviation gain', color='#2471a3')
    ax.bar(names, gi, bottom=gm, label='informed deviation gain', color='#c0392b')
    ax.set_ylabel('approx. Nash gap (lower bound)')
    ax.set_title('Best-response deviation gains vs candidate sets (common seeds)')
    ax.legend(); plt.setp(ax.get_xticklabels(), rotation=20, ha='right')
    fig.tight_layout(); fig.savefig(f'{figdir}/nash_gap.png', dpi=130); plt.close(fig)

def _row(r):
    e, n, s = r['eval'], r['nash'], r['stability']
    return dict(cell=r['cell'], algo=r['algo'], kind=r['kind'],
                JM=e['JM'], JM_se=e['JM_se'], JI=e['JI'], JI_se=e['JI_se'],
                share_pct=100 * e['share'], mean_spread=e['mean_spread'],
                mean_beta0=e['mean_beta0'], mean_beta_alpha=e['mean_beta_alpha'],
                mean_betaQ=e['mean_betaQ'], mean_kappa=e['mean_kappa'],
                vol_inf=e['vol_inf'], vol_un=e['vol_un'],
                JM_sd=e['JM_sd'], JI_sd=e['JI_sd'],
                QI_T_abs=e['QI_T_abs'], QM_T_abs=e['QM_T_abs'],
                nash_gap=n['nash_gap'], gain_maker=n['gain_maker'],
                gain_informed=n['gain_informed'],
                best_maker_dev=n['best_maker_desc'],
                best_informed_dev=n['best_informed_desc'],
                JM_last_sd=s['JM_last_sd'], JI_last_sd=s['JI_last_sd'],
                JM_final_minus_best=s['JM_final_minus_best'],
                episodes=r['meta']['episodes'], wall_s=r['wall_s'])

def write_outputs(out_dir, cfg, validation, theory, results, log, audit=None):
    import csv
    rows = [_row(r) for r in results]
    te, tn = theory['eval'], theory['nash']
    theory_row = dict(cell='theory_const', algo='theory', kind='const',
                      JM=te['JM'], JM_se=te['JM_se'], JI=te['JI'], JI_se=te['JI_se'],
                      share_pct=100 * te['share'], mean_spread=te['mean_spread'],
                      mean_beta0=te['mean_beta0'], mean_beta_alpha=te['mean_beta_alpha'],
                      mean_betaQ=te['mean_betaQ'], mean_kappa=te['mean_kappa'],
                      vol_inf=te['vol_inf'], vol_un=te['vol_un'],
                      JM_sd=te['JM_sd'], JI_sd=te['JI_sd'],
                      QI_T_abs=te['QI_T_abs'], QM_T_abs=te['QM_T_abs'],
                      nash_gap=tn['nash_gap'], gain_maker=tn['gain_maker'],
                      gain_informed=tn['gain_informed'],
                      best_maker_dev=tn['best_maker_desc'],
                      best_informed_dev=tn['best_informed_desc'],
                      JM_last_sd=0.0, JI_last_sd=0.0, JM_final_minus_best=0.0,
                      episodes=0, wall_s=0.0)
    with open(os.path.join(out_dir, 'results.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(theory_row.keys()))
        w.writeheader(); w.writerow(theory_row)
        for row in rows:
            w.writerow(row)
    if audit:
        with open(os.path.join(out_dir, 'audit_results.csv'), 'w', newline='') as f:
            flat = []
            for a in audit:
                row = {k: v for k, v in a.items() if k != 'components'}
                row.update({f"revU_{k}": v for k, v in a['components'].items()})
                flat.append(row)
            w = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
            w.writeheader()
            for row in flat:
                w.writerow(row)
    payload = dict(config=cfg, validation=validation, audit=audit,
                   theory=dict(eval=theory['eval'], nash=theory['nash']),
                   cells=[{k: v for k, v in r.items()
                           if k not in ('pnl_JM', 'pnl_JI')} for r in results],
                   rows=rows, theory_row=theory_row)
    with open(os.path.join(out_dir, 'results.json'), 'w') as f:
        json.dump(payload, f, indent=1)
    ranked = sorted(rows, key=lambda x: -x['JM'])
    ranked_gap = sorted(rows, key=lambda x: x['nash_gap'])
    v = validation
    def tbl(rs):
        lines = ['| cell | J^M | J^I | share % | spread | mean β⁰/β^α/β^Q/κ | Nash gap~ | gain M/I | stab sd J^M | eps | wall s |',
                 '|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|']
        for x in rs:
            lines.append(
                f"| {x['cell']} | {x['JM']:.3f}±{x['JM_se']:.3f} | {x['JI']:.3f}±{x['JI_se']:.3f} "
                f"| {x['share_pct']:.1f} | {x['mean_spread']:.3f} "
                f"| {x['mean_beta0']:.2f}/{x['mean_beta_alpha']:.2f}/{x['mean_betaQ']:.2f}/{x['mean_kappa']:.3f} "
                f"| {x['nash_gap']:.3f} | {x['gain_maker']:.3f}/{x['gain_informed']:.3f} "
                f"| {x['JM_last_sd']:.3f} | {x['episodes']} | {x['wall_s']:.0f} |")
        return '\n'.join(lines)
    failures = []
    for x in rows:
        notes = []
        if x['JM'] < theory_row['JM'] - 0.05:
            notes.append(f"J^M below theory constant ({x['JM']:.2f} vs {theory_row['JM']:.2f})")
        if x['JI'] < 0:
            notes.append(f"informed loses money (J^I={x['JI']:.3f})")
        if x['nash_gap'] > 0.3:
            notes.append(f"large approx Nash gap {x['nash_gap']:.3f} "
                         f"(best maker dev: {x['best_maker_dev']}; "
                         f"best informed dev: {x['best_informed_dev']})")
        if x['JM_last_sd'] > 0.15:
            notes.append(f"unstable late training (J^M val sd {x['JM_last_sd']:.3f})")
        if x['JM_final_minus_best'] < -0.2:
            notes.append(f"final val J^M {abs(x['JM_final_minus_best']):.2f} below best seen")
        if x['mean_kappa'] > 0.12 and x['JM'] < theory_row['JM']:
            notes.append(f"kappa did not reach lower bound (mean {x['mean_kappa']:.3f})")
        failures.append(f"- **{x['cell']}**: " + ('; '.join(notes) if notes else 'no flagged failure'))
    audit_tbl = '\n'.join(
        f"| {a['cell']} | {a['shaped_JM']:.3f} | {a['cash_JM']:.3f} "
        f"| {a['diff_JM']:+.3f}±{a['diff_JM_se']:.3f} | {a['shaped_JI']:.3f} "
        f"| {a['cash_JI']:.3f} | {a['diff_JI']:+.3f}±{a['diff_JI_se']:.3f} "
        f"| {a['revU']:.3f} |" for a in (audit or []))
    report = f"""# Two-agent RL strategy comparison — market-making leakage (local only)

Both agents learn in every cell. Strategies: alternating best-response SPSA,
PPO (clipped), SAC (entropy actor-critic), all manual numpy (no torch).
Policies: intraday blocks (10 blocks; maker β⁰,β^α,β^Q,κ per block; informed
aggressiveness multiplier m + hurdle h on the myopic edge speed per block) and
state-dependent MLPs (maker (t,α,Q^M)→4 params; informed
(t,α,δ⁺,δ⁻,Q^I)→signed speed). Common evaluation seeds
({cfg['eval_paths']} paths, seed {cfg['eval_seed']}); Nash-gap candidates on the
first 2000 of the same seeds. Not published.

## Simulator validation (constant theory policy first)

Theory stated: J^M=7.213, J^I=0.432, share 14.3% at (0.621, 0.307, 0, 0.07).
Quadrature here: J^M={v['analytic']['JM']:.3f}, J^I={v['analytic']['JI']:.3f},
share {100*v['analytic']['share']:.1f}%.
Simulator (20,000 paths): N=50 J^M={v['sim_N50']['JM']:.3f}±{v['sim_N50']['JM_se']:.3f},
J^I={v['sim_N50']['JI']:.3f}, share {100*v['sim_N50']['share']:.1f}%;
N=100 J^M={v['sim_N100']['JM']:.3f}±{v['sim_N100']['JM_se']:.3f},
J^I={v['sim_N100']['JI']:.3f}±{v['sim_N100']['JI_se']:.3f},
share {100*v['sim_N100']['share']:.1f}%;
N=200 J^M={v['sim_N200']['JM']:.3f}, J^I={v['sim_N200']['JI']:.3f},
share {100*v['sim_N200']['share']:.1f}%.
Theory policy on the common eval seeds: J^M={theory_row['JM']:.3f},
J^I={theory_row['JI']:.3f}, share {theory_row['share_pct']:.1f}%.

## Ranking by maker profit J^M (eval, common seeds)

{tbl(ranked)}

Theory constant for reference: J^M={theory_row['JM']:.3f}, J^I={theory_row['JI']:.3f},
share {theory_row['share_pct']:.1f}%, approx Nash gap {theory_row['nash_gap']:.3f}
(best maker deviation: {theory_row['best_maker_dev']}).

Ranking by approx Nash gap (smallest first): {', '.join(x['cell']+f" ({x['nash_gap']:.3f})" for x in ranked_gap)}.

## Honest failures / flags

{chr(10).join(failures)}

## Independent cash+MTM audit (no shaping)

Each trained policy was re-evaluated in an independent simulator with explicit
cash accounts, fundamental price dS=α·dt+σ_S·dW, executions at
S+δ⁺+κν⁺ / S−δ⁻−κν⁻, uninformed flow at the actual Z_t, and terminal
inventories marked at S_T — no potential shaping, no drift rewriting. Common
α/Z innovations (the eval seeds) plus common S innovations; differences are
paired. J^M+J^I+J^U=0 pathwise to machine precision in every cell
(max |sum| < 1e-13), and shaped vs cash means agree within ~1-2 paired SEs
(residual = S/α discretisation), so the shaping telescoping
(Φ=Q·A(t)·α, Φ_0=Φ_T=0 since A(T)=0) and the reward accounting are correct.

| cell | shaped J^M | cash J^M | diff±se | shaped J^I | cash J^I | diff±se | E[revU] |
|---|---:|---:|---|---:|---:|---|---:|
{audit_tbl}

**Why J^M+J^I=E[revU] can exceed the ~8.31 constant-parameter ceiling:**
that ceiling maximises E[κZ²+β⁰|Z|] over *constant* (β⁰,κ) with Z in its
stationary variance for those parameters. With time-varying parameters
revU = ∫[κ_t Z_t² + β⁰_t|Z_t| + β^α_t α_t Z_t − β^Q_t Q^M_t Z_t]dt, and
Var(Z_t) is a *state* built under past parameters: build blocks
(β⁰≈0, κ=0.07) drive Var(Z) toward 125, harvest blocks (β⁰=1.5, κ=0.35)
collect κ·Var(Z)+β⁰·E|Z| ≈ 0.35·100+1.5·8 ≈ 47/time-unit initially while
Var(Z) decays at rate 2η_Z=20. The audit decomposition confirms it
(spsa_block E[revU] components in `audit_results.csv`: κZ² and β⁰|Z| terms
far above any constant-parameter values, β^ααZ ≈ 0 as independence requires).
So 13.83 is not an accounting bug — it is the harvest cycle described below,
available only because the brief's block class lets parameters jump while Z
adjusts only through its volatility. It would disappear under the paper's
constant-parameter restriction or if Z responded contemporaneously to quotes.

## Design and caveats

- **Expanded policy class changes the equilibrium.** Constant β^α is the paper's
  restriction; block/state makers can track β^α(t)≈A(t) with β⁰→0, shutting the
  informed out (J^I→0, share→0) and earning close to the β⁰=0 uninformed
  revenue. Beating J^M=7.213 therefore does *not* contradict theory — the
  theory constant has a large maker deviation gain in this class (see table).
  Read J^M rankings together with J^I/share and the Nash gap.
- **Block ranking is dominated by a Z-variance harvest cycle — a formulation
  exploit, not leakage economics.** Uninformed speed Z_t does not respond
  instantaneously to quotes; only its volatility does
  (σ_Z ∝ exp(-(k0β⁰+kQβ^Q))/κ). A block maker can therefore *build* Var(Z) in
  cheap blocks (β⁰≈0, κ=0.07, β^α≈A(t): σ_Z≈50) and *harvest* it in expensive
  blocks (β⁰=1.5, κ=0.35, β^Q=0.4), collecting κ·E[Z²]+β⁰·E|Z| on a Z stock
  built under cheap quotes while it decays at rate η_Z=10. SPSA block found
  the full sawtooth (J^M≈13.8, PnL sd ≈8.3 — the harvest is high-variance),
  SAC block a β⁰ sawtooth with an end-of-day κ spike, PPO block a milder
  version. The paper's constant-parameter restriction rules this out; within
  the brief's block class it is legitimate, so block J^M mainly measures
  *discovery of the harvest cycle*. State MLPs (smooth in t) did not find a
  sawtooth. Any economic reading should either restrict κ/β⁰ variation speed,
  make Z respond to quotes contemporaneously, or compare within policy class.
- **κ lower bound is load-bearing.** J^M is homogeneous of degree −1 in κ and
  σ_Z ∝ 1/κ, so κ∈[0.07,0.35] with 0.07 the paper's deepest book; without the
  bound the maker problem is unbounded. β⁰∈[0,1.5], β^α∈[0,0.9], β^Q∈[0,0.4]
  via clipping; informed speed capped at ±30 (state) / via m≤2.5 (block).
- **Rewards** are drift PnL increments, potential-shaped by Q·A(t)·α (expected
  totals unchanged); the zero-mean σ_S·Q dW martingale is omitted, so PnL
  *variances* in the boxplots understate full cash+MTM PnL. Means are exact.
- **Block informed policy bakes in the myopic edge formula** (m,h on
  [Aα−δ∓−h]⁺/2κ); state informed must learn the speed map from scratch.
  Block-vs-state informed comparisons are therefore not like-for-like in
  prior knowledge — by design of the brief (aggressiveness per block).
- **PPO/SAC block variants are episodic**: the schedule is sampled once per
  episode (Gaussian over raw block params). PPO uses the clipped surrogate
  with standardised episodic advantage; SAC is an entropy-regularised twin-Q
  actor-critic over the sampled schedule with replay (no bootstrap — there is
  no within-episode state for a committed schedule). State PPO is standard
  clipped PPO + GAE (γ=1, λ=0.92); state SAC is sequential twin-Q SAC with
  target networks and replay (γ=0.999, Q-warmup + delayed actor updates,
  Gaussian unsquashed raw actions,
  bounds via the environment transform). Both agents update simultaneously
  in PPO/SAC (non-stationary opponent; SAC replay contains stale opponent
  behaviour, capped to recent data); SPSA alternates best responses with
  common random numbers and classic a_k*grad_hat steps with per-dimension caps.
- **Nash gap is a lower-bound approximation**: maker deviations are constant
  (β⁰,β^α,β^Q) grid schedules (κ=0.07), the β^α=A(t),β⁰=0 block schedule, and
  parametrised harvest-cycle schedules (build/harvest patterns);
  informed deviations are (m,h) myopic-edge schedules. A zero gap only means
  no candidate in these sets improves — not a true Nash certificate, and
  state-dependent deviations could gain more.
- **SAC state failed in every pilot variant tried** (maker κ→0.35 cap,
  β⁰→1.5, J^M≈1.5): the maker Q(s,a) with s=(t,α,Q^M) does not observe Z, so
  it prices the instantaneous harvest term κ·Z² but not the future flow loss
  from σ_Z(κ,β⁰); episodic-return methods (SPSA/PPO) price the total effect
  and push κ to its lower bound. State informed also never earned positive
  J^I under PPO/SAC (maker adapts faster / speed map must be learned from
  scratch, unlike the block m,h prior).
- **Budgets are roughly, not exactly, matched** (episodes and wall time in the
  table; SPSA episodes count both ± evaluations). Single training seed per
  cell — ranking differences within ~2 eval SEs, or driven by one seed's
  late-training stability, should not be over-read. Initialisation is common
  across algorithms within a policy class (maker β=(0.9,0.1,0.05), κ=0.15;
  informed m=0.5,h=0.2 / zero speed), deliberately away from theory.
- Discretisation N=100 steps/day (10/block), exact OU transitions for α and Z,
  left-Riemann reward quadrature (validation above shows the N-sensitivity).

## Files

- `rl_experiment.py` — reusable module (simulator, policies, SPSA/PPO/SAC,
  evaluation, Nash-gap candidates, figures/report); `run_experiment.py` — CLI.
- `results.csv`, `results.json` (config, validation, audit, histories, path series);
  `audit_results.csv` (cash+MTM audit incl. revU decomposition).
- `figures/training_curves.png`, `parameter_paths.png`, `spread_flow_mix.png`,
  `pnl_distributions.png`, `nash_gap.png`.
- `trained_params.npz`, `params/<cell>.npz` — trained parameters (flattened;
  unflatten with `init_policies(kind)` templates).
- `cache/<cell>_<config-hash>.{{json,npz}}` — per-cell cache keyed by config;
  `run.log` — timestamped progress log.
"""
    with open(os.path.join(out_dir, 'REPORT.md'), 'w') as f:
        f.write(report)
    log('wrote results.csv/json, REPORT.md, figures')

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--cells', default=None,
                    help='comma list like spsa_block,ppo_state')
    args = ap.parse_args()
    cells = None
    if args.cells:
        cells = [tuple(c.split('_', 1)) for c in args.cells.split(',')]
    run_all(args.out, scale=args.scale, force=args.force, cells=cells)
