"""Environment + multi-agent PPO for Fan, Pelger & Yu,
'Do AI-Algorithmic Traders Lead to Market Instability?' (SSRN 7830758).

Independent reimplementation from the paper text. See DATA.md for the
exact configuration, every documented deviation from the paper's
RLlib setup, and provenance. No external data: the market is simulated.

Model summary (paper Sections 2-4, Appendix D):
  episode = 10 games x T=50 steps; nu0=1000; each game nu jumps
  Uniform(-100,100), price resets to the old nu (initial price uniform
  within 100 of nu0), positions liquidate at nu.
  1 informed agent (capacity k=2 of total 16) observes nu; M uninformed
  share the remaining 14, signal nu+eps, eps~N(0,phi^2),
  phi in {0,25,50} for information gap {0,50,100}%.
  p_t = p_{t-1} + lambda*z_t, lambda=1, z=sum of orders, execution at
  the post-impact price p_t. Action a in [-1,1], thresholds +-1/3 map
  to orders {-k,0,+k}. 23-dim observation (Table 1 of the paper).
  Shaped reward R_t = x_t*(nu_obs-p_t), terminal +(nu-nu_obs)*X_T,
  gamma=1. PPO with Beta policy on [-1,1], independent 5-hidden-layer
  MLP width 32 (ReLU) policy and value nets per agent, batch 550 steps,
  3 epochs, 500 iterations = 275k market steps, clip 0.35.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------- config
T_GAME = 50
GAMES = 10
EP_STEPS = T_GAME * GAMES
NU0 = 1000.0
LAMBDA_IMPACT = 1.0
TOTAL_CAPACITY = 16.0
K_INFORMED = 2.0
C0 = 2_000_000.0
HORIZONS = (2, 3, 5, 10, 20, 35)
HP_LAMBDAS = (1e3, 1e5, 1e7)
OBS_DIM = 23

# Observations enter the networks raw, exactly as in Table 1 (no input
# scaling). Phase-0 diagnostics showed diagonal input conditioning makes
# the uninformed agents markedly more effective and the market far more
# efficient than the paper's; see RESULTS.md phase-0 table.
OBS_SCALE = np.ones(OBS_DIM, dtype=np.float32)
REWARD_SCALE = 0.01  # learning only; reported profits are unscaled


@dataclass
class MarketConfig:
    M: int = 2                # uninformed agents (0 = lone informed)
    gap_pct: int = 50         # information gap {0,50,100}
    width: int = 32
    iterations: int = 500
    batch_steps: int = 550
    epochs: int = 3
    minibatch: int = 128
    clip: float = 0.35
    lr_informed: float = 3.4e-4
    ent_informed: float = 1.7e-4
    lr_uninformed: float = 4.1e-4
    ent_uninformed: float = 1.9e-3
    gae_lambda: float = 0.95
    game_terminal: bool = True  # value bootstraps at game boundaries (see DATA.md)
    vf_coeff: float = 0.5

    @property
    def phi(self) -> float:
        return {0: 0.0, 50: 25.0, 100: 50.0}[self.gap_pct]

    @property
    def n_agents(self) -> int:
        return 1 + self.M

    @property
    def capacities(self) -> np.ndarray:
        if self.M == 0:
            return np.array([K_INFORMED])
        k_u = (TOTAL_CAPACITY - K_INFORMED) / self.M
        return np.array([K_INFORMED] + [k_u] * self.M)

    def key(self) -> str:
        return f"M{self.M}_gap{self.gap_pct}_w{self.width}"


# ------------------------------------------------------------- HP filter
_HP_CACHE: dict = {}


def _hp_weights(max_n: int = 512):
    """Endpoint weights for the one-sided HP filter.

    At each step the paper applies the HP filter to the trailing price
    history of the whole episode and reads off the last trend value
    H_t and its change H_t-H_{t-1} (both from that application).
    The trend solves (I + lam D'D) h = p with D the second-difference
    matrix, so h_last = w'p with w = (I+lam D'D)^{-1} e_n. We precompute
    w (and the second-to-last row) for every history length n and each
    lambda by banded Cholesky solves once; per step the feature is a
    dot product. Exact, no approximation.
    """
    if max_n in _HP_CACHE:
        return _HP_CACHE[max_n]
    from scipy.linalg import solveh_banded

    w_end = np.zeros((len(HP_LAMBDAS), max_n + 1, max_n + 1))
    w_prev = np.zeros_like(w_end)
    for li, lam in enumerate(HP_LAMBDAS):
        for n in range(3, max_n + 1):
            # Banded form (upper, bandwidth 2) of A = I + lam D'D.
            # D'D has diagonals: main [1,5,6,...,6,5,1],
            # off1 [-2,-4,...,-4,-2], off2 [1,...,1].
            ab = np.zeros((3, n))
            main = np.full(n, 6.0); main[0] = 1.0; main[-1] = 1.0
            if n > 2:
                main[1] = 5.0; main[-2] = 5.0
            off1 = np.full(n - 1, -4.0); off1[0] = -2.0; off1[-1] = -2.0
            ab[2, :] = 1.0 + lam * main
            ab[1, 1:] = lam * off1
            ab[0, 2:] = lam * 1.0
            rhs = np.zeros((n, 2)); rhs[-1, 0] = 1.0; rhs[-2, 1] = 1.0
            sol = solveh_banded(ab, rhs, lower=False)
            w_end[li, n, :n] = sol[:, 0]
            w_prev[li, n, :n] = sol[:, 1]
    _HP_CACHE[max_n] = (w_end, w_prev)
    return w_end, w_prev


def hp_features(history: np.ndarray):
    """(trend change[3], noise[3]) from trailing price history."""
    n = len(history)
    if n < 3:
        return np.zeros(3), np.zeros(3)
    w_end, w_prev = _hp_weights()
    h_last = w_end[:, n, :n] @ history
    h_prev = w_prev[:, n, :n] @ history
    return h_last - h_prev, history[-1] - h_last


# ------------------------------------------------------------- environment
class Market:
    """One market episode stream. step() takes continuous actions."""

    def __init__(self, cfg: MarketConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self.k = cfg.capacities
        self.A = cfg.n_agents
        self.reset_episode()

    # -- episode / game setup
    def reset_episode(self, spec=None):
        """spec: optional dict with pre-drawn shocks for common eval seeds:
        p0_offset, gammas (GAMES-1,), signal_z (GAMES, maxM)."""
        self.spec = spec
        self.cash = np.full(self.A, C0)
        self.history = np.empty(512)  # episode price history (for HP)
        self.history_len = 0
        self.nu = NU0
        if spec is not None:
            p0 = NU0 + spec["p0_offset"]
        else:
            p0 = NU0 + self.rng.uniform(-100, 100)
        self.game_idx = 0
        self._start_game(p0)
        self.ep_step = 0
        return self.obs()

    def _start_game(self, p0: float):
        self.p = float(p0)
        self.p0_game = float(p0)
        self.pos = np.zeros(self.A)
        self.cash_start_game = self.cash.copy()
        self.B0 = self.cash.copy()          # position is zero
        self.game_prices = [self.p]         # p0, p1, ...
        self.game_volumes = []              # gross volume per step
        self.price_cumsum = [0.0, self.p]
        self.vol_cumsum = [0.0]
        self.history[self.history_len] = self.p; self.history_len += 1
        self.t = 0                          # steps taken in this game
        # private signals
        self.nu_obs = np.full(self.A, self.nu)
        if self.cfg.M > 0 and self.cfg.phi > 0:
            if self.spec is not None:
                z = self.spec["signal_z"][self.game_idx, : self.cfg.M]
            else:
                z = self.rng.standard_normal(self.cfg.M)
            self.nu_obs[1:] = self.nu + self.cfg.phi * z
        self.game_profit = np.zeros(self.A)
        self.game_reward_sum = np.zeros(self.A)

    # -- observation (Table 1), pre-trade price p_{t-1}
    def obs(self) -> np.ndarray:
        cfg = self.cfg
        prices = self.game_prices
        vols = self.game_volumes
        p_last = prices[-1]
        feats = np.zeros(18, dtype=np.float64)
        # price / volume MA deviations, per game, zero until enough data.
        # Ours: p_last minus mean of the m prices before it; zero while
        # fewer than m+1 prices exist in the game (paper: zero in the
        # first m+1 steps; off-by-one convention documented in DATA.md).
        pc = self.price_cumsum; vc = self.vol_cumsum
        np_ = len(prices); nv = len(vols)
        for j, m in enumerate(HORIZONS):
            if np_ >= m + 1:
                feats[j] = p_last - (pc[np_ - 1] - pc[np_ - 1 - m]) / m
            if nv >= m + 1:
                feats[6 + j] = (vols[-1] - (vc[nv - 1] - vc[nv - 1 - m]) / m) / 1000.0
        change, noise = hp_features(self.history[:self.history_len])
        feats[12:15] = change
        feats[15:18] = noise
        out = np.empty((self.A, OBS_DIM), dtype=np.float32)
        out[:, :18] = feats
        out[:, 18] = 1.0 - (self.t + 1) / T_GAME   # t in paper is 1-based step
        out[:, 19] = 100.0 * (p_last / self.nu_obs - 1.0)
        out[:, 20] = self.pos / (500.0 * self.k)
        out[:, 21] = self.cash / C0 - 1.0
        account = self.cash + self.pos * p_last
        out[:, 22] = account / self.B0 - 1.0
        return out

    # -- one market step
    def step(self, actions: np.ndarray, orders_override=None):
        """actions in [-1,1] per agent. Returns obs, rewards, done, info."""
        if orders_override is not None:
            x = np.asarray(orders_override, dtype=np.float64).copy()
        else:
            x = np.where(actions > 1 / 3, self.k,
                         np.where(actions < -1 / 3, -self.k, 0.0))
        p_pre = self.p
        z = float(x.sum())
        p_new = p_pre + LAMBDA_IMPACT * z
        self.cash = self.cash - x * p_new
        self.pos = self.pos + x
        rewards = x * (self.nu_obs - p_new)
        self.t += 1
        self.ep_step += 1
        self.p = p_new
        self.game_prices.append(p_new)
        self.price_cumsum.append(self.price_cumsum[-1] + p_new)
        vol = float(np.abs(x).sum())
        self.game_volumes.append(vol)
        self.vol_cumsum.append(self.vol_cumsum[-1] + vol)
        self.history[self.history_len] = p_new; self.history_len += 1
        info = {
            "p_pre": p_pre, "p_post": p_new, "orders": x.copy(),
            "nu": self.nu, "nu_obs": self.nu_obs.copy(),
            "pos": self.pos.copy(), "t": self.t, "game": self.game_idx,
        }
        done = False
        if self.t == T_GAME:
            rewards = rewards + (self.nu - self.nu_obs) * self.pos
            # liquidation at nu
            self.cash = self.cash + self.pos * self.nu
            self.game_profit = self.cash - self.cash_start_game
            info["game_profit"] = self.game_profit.copy()
            info["bound"] = (T_GAME / (T_GAME + 1)) * (self.nu - self.p0_game) ** 2 / (2 * LAMBDA_IMPACT)
            info["p0_game"] = self.p0_game
            self.game_reward_sum = self.game_reward_sum + rewards
            info["game_reward_sum"] = self.game_reward_sum.copy()
            if self.game_idx == GAMES - 1:
                done = True
            else:
                old_nu = self.nu
                if self.spec is not None:
                    gamma = self.spec["gammas"][self.game_idx]
                else:
                    gamma = self.rng.uniform(-100, 100)
                self.nu = old_nu + gamma
                self.game_idx += 1
                self._start_game(old_nu)   # price reset to old nu
        else:
            self.game_reward_sum = self.game_reward_sum + rewards
        return self.obs(), rewards, done, info


def make_eval_specs(n_episodes: int = 10, seed: int = 20261231):
    """Common evaluation shocks, shared across configs and seeds.
    Same fundamental path and same signal z draws (scaled by phi)."""
    rng = np.random.default_rng(seed)
    specs = []
    for _ in range(n_episodes):
        specs.append({
            "p0_offset": float(rng.uniform(-100, 100)),
            "gammas": rng.uniform(-100, 100, size=GAMES - 1),
            "signal_z": rng.standard_normal((GAMES, 6)),
        })
    return specs


# ------------------------------------------------------------------ agents
def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


class Agent:
    """Independent policy + value MLPs (5 hidden layers, width cfg.width)."""

    def __init__(self, cfg: MarketConfig, role: str, seed: int):
        torch = _torch()
        import torch.nn as nn
        self.cfg = cfg
        self.role = role
        g = torch.Generator().manual_seed(seed)

        def mlp(out_dim, head_gain):
            layers = []
            d = OBS_DIM
            for _ in range(5):
                lin = nn.Linear(d, cfg.width)
                nn.init.orthogonal_(lin.weight, gain=math.sqrt(2), generator=g)
                nn.init.zeros_(lin.bias)
                layers += [lin, nn.ReLU()]
                d = cfg.width
            head = nn.Linear(d, out_dim)
            nn.init.orthogonal_(head.weight, gain=head_gain, generator=g)
            nn.init.zeros_(head.bias)
            layers.append(head)
            return nn.Sequential(*layers)

        self.policy = mlp(2, 0.01)
        # alpha=beta=2 at init: softplus(bias)+1=2 -> bias=log(e-1)
        with torch.no_grad():
            self.policy[-1].bias.fill_(math.log(math.e - 1))
        self.value = mlp(1, 1.0)
        lr = cfg.lr_informed if role == "informed" else cfg.lr_uninformed
        self.ent = cfg.ent_informed if role == "informed" else cfg.ent_uninformed
        self.opt = torch.optim.Adam(
            list(self.policy.parameters()) + list(self.value.parameters()), lr=lr)

    # numpy weights for fast batched rollout
    def numpy_weights(self):
        def grab(net):
            Ws, bs = [], []
            for layer in net:
                if hasattr(layer, "weight"):
                    Ws.append(layer.weight.detach().numpy().copy())
                    bs.append(layer.bias.detach().numpy().copy())
            return Ws, bs
        return grab(self.policy), grab(self.value)


def _mlp_forward_np(x, WsT, bs):
    """x: (A, in) with per-agent weights WsT[l]: (A, in, out)."""
    h = x
    for l in range(len(WsT) - 1):
        h = np.matmul(h[:, None, :], WsT[l])[:, 0] + bs[l]
        np.maximum(h, 0, out=h)
    return np.matmul(h[:, None, :], WsT[-1])[:, 0] + bs[-1]


class RolloutPolicy:
    """Batched deterministic/stochastic action selection for all agents."""

    def __init__(self, agents):
        nets = []
        for a in agents:
            nets.append(a.numpy_weights()[0])
        for a in agents:
            Ws, bs = a.numpy_weights()[1]
            Ws = Ws[:-1] + [np.concatenate([Ws[-1], np.zeros_like(Ws[-1])], axis=0)]
            bs = bs[:-1] + [np.concatenate([bs[-1], np.zeros(1, dtype=bs[-1].dtype)])]
            nets.append((Ws, bs))
        self.A = len(agents)
        self.W = [np.ascontiguousarray(
            np.stack([n[0][l] for n in nets]).transpose(0, 2, 1))
            for l in range(len(nets[0][0]))]
        self.b = [np.stack([n[1][l] for n in nets])
                  for l in range(len(nets[0][1]))]

    def _forward_both(self, obs):
        x = np.concatenate([obs, obs]) * OBS_SCALE
        return _mlp_forward_np(x, self.W, self.b)

    def alpha_beta(self, obs):
        raw = self._forward_both(obs)[: self.A]
        return np.logaddexp(0.0, raw) + 1.0  # softplus + 1, (A,2)

    def values(self, obs):
        return self._forward_both(obs)[self.A:, 0]

    def sample(self, obs, rng):
        out = self._forward_both(obs)
        ab = np.logaddexp(0.0, out[: self.A]) + 1.0
        u = rng.beta(ab[:, 0], ab[:, 1])
        return 2 * u - 1, out[self.A:, 0]

    def deterministic(self, obs):
        ab = self.alpha_beta(obs)
        u = ab[:, 0] / (ab[:, 0] + ab[:, 1])
        return 2 * u - 1


# ------------------------------------------------------------------- PPO
def ppo_update(agent: Agent, obs, actions, advantages, returns, rng):
    torch = _torch()
    import torch.nn.functional as F
    cfg = agent.cfg
    obs_t = torch.tensor(obs * OBS_SCALE)
    act_t = torch.tensor(actions, dtype=torch.float32)
    adv_t = torch.tensor(advantages, dtype=torch.float32)
    ret_t = torch.tensor(returns, dtype=torch.float32)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
    u = ((act_t + 1) / 2).clamp(1e-6, 1 - 1e-6)

    log_u = torch.log(u)
    log_1mu = torch.log(1 - u)

    def logp_entropy(o, uu, idx=None):
        raw = agent.policy(o)
        alpha = F.softplus(raw[:, 0]) + 1.0
        beta = F.softplus(raw[:, 1]) + 1.0
        lu = log_u if idx is None else log_u[idx]
        l1 = log_1mu if idx is None else log_1mu[idx]
        logp = ((alpha - 1) * lu + (beta - 1) * l1
                - torch.lgamma(alpha) - torch.lgamma(beta)
                + torch.lgamma(alpha + beta))
        ent = (torch.lgamma(alpha) + torch.lgamma(beta)
               - torch.lgamma(alpha + beta)
               - (alpha - 1) * torch.digamma(alpha)
               - (beta - 1) * torch.digamma(beta)
               + (alpha + beta - 2) * torch.digamma(alpha + beta))
        return logp, ent

    with torch.no_grad():
        old_logp, _ = logp_entropy(obs_t, u)
    n = len(obs)
    for _ in range(cfg.epochs):
        perm = rng.permutation(n)
        for s in range(0, n, cfg.minibatch):
            idx = torch.tensor(perm[s:s + cfg.minibatch])
            logp, ent = logp_entropy(obs_t[idx], u[idx], idx)
            ratio = torch.exp(logp - old_logp[idx])
            adv = adv_t[idx]
            clipped = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip)
            policy_loss = -torch.min(ratio * adv, clipped * adv).mean()
            v = agent.value(obs_t[idx])[:, 0]
            value_loss = F.mse_loss(v, ret_t[idx])
            loss = policy_loss + cfg.vf_coeff * value_loss - agent.ent * ent.mean()
            agent.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(agent.policy.parameters()) + list(agent.value.parameters()), 0.5)
            agent.opt.step()


class BatchedUninformed:
    """PPO update for all uninformed agents at once.

    The uninformed agents share learning rate and entropy coefficient,
    and their parameters are independent given the rollout data, so
    stacking their weights and updating jointly is the same algorithm
    as per-agent updates up to shared minibatch indices within the
    group. It removes most of the small-tensor overhead that dominates
    wall time at large M. Advantages are standardised per agent.
    """

    def __init__(self, agents, cfg: MarketConfig):
        torch = _torch()
        self.cfg = cfg
        self.M = len(agents)

        def stack(net_attr):
            Ws, bs = [], []
            for layer_idx in range(6):
                Ws.append(torch.stack([
                    getattr(a, net_attr)[layer_idx * 2].weight.detach().clone()
                    for a in agents]))
                bs.append(torch.stack([
                    getattr(a, net_attr)[layer_idx * 2].bias.detach().clone()
                    for a in agents]))
            return Ws, bs

        self.pol_W, self.pol_b = stack("policy")
        self.val_W, self.val_b = stack("value")
        self.params = []
        for group in (self.pol_W, self.pol_b, self.val_W, self.val_b):
            for t in group:
                t.requires_grad_(True)
                self.params.append(t)
        self.opt = torch.optim.Adam(self.params, lr=cfg.lr_uninformed)
        self.ent = cfg.ent_uninformed

    @staticmethod
    def _forward(Ws, bs, x):
        torch = _torch()
        h = x
        for l in range(len(Ws) - 1):
            h = torch.matmul(h, Ws[l].transpose(1, 2)) + bs[l][:, None, :]
            h = torch.relu(h)
        return torch.matmul(h, Ws[-1].transpose(1, 2)) + bs[-1][:, None, :]

    def _logp_entropy(self, obs, log_u, log_1mu):
        torch = _torch()
        import torch.nn.functional as F
        raw = self._forward(self.pol_W, self.pol_b, obs)
        alpha = F.softplus(raw[:, :, 0]) + 1.0
        beta = F.softplus(raw[:, :, 1]) + 1.0
        logp = ((alpha - 1) * log_u + (beta - 1) * log_1mu
                - torch.lgamma(alpha) - torch.lgamma(beta)
                + torch.lgamma(alpha + beta))
        ent = (torch.lgamma(alpha) + torch.lgamma(beta)
               - torch.lgamma(alpha + beta)
               - (alpha - 1) * torch.digamma(alpha)
               - (beta - 1) * torch.digamma(beta)
               + (alpha + beta - 2) * torch.digamma(alpha + beta))
        return logp, ent

    def update(self, obs, actions, advantages, returns, rng):
        """obs/actions/advantages/returns: (batch, M[, dim]) numpy."""
        torch = _torch()
        import torch.nn.functional as F
        cfg = self.cfg
        obs_t = torch.tensor(np.transpose(obs, (1, 0, 2)) * OBS_SCALE)
        act_t = torch.tensor(np.transpose(actions, (1, 0)), dtype=torch.float32)
        adv_t = torch.tensor(np.transpose(advantages, (1, 0)), dtype=torch.float32)
        ret_t = torch.tensor(np.transpose(returns, (1, 0)), dtype=torch.float32)
        adv_t = (adv_t - adv_t.mean(dim=1, keepdim=True)) / \
            (adv_t.std(dim=1, keepdim=True) + 1e-8)
        u = ((act_t + 1) / 2).clamp(1e-6, 1 - 1e-6)
        log_u, log_1mu = torch.log(u), torch.log(1 - u)
        with torch.no_grad():
            old_logp, _ = self._logp_entropy(obs_t, log_u, log_1mu)
        n = obs.shape[0]
        for _ in range(cfg.epochs):
            perm = rng.permutation(n)
            for s0 in range(0, n, cfg.minibatch):
                idx = perm[s0:s0 + cfg.minibatch]
                logp, ent = self._logp_entropy(
                    obs_t[:, idx], log_u[:, idx], log_1mu[:, idx])
                ratio = torch.exp(logp - old_logp[:, idx])
                adv = adv_t[:, idx]
                clipped = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip)
                policy_loss = -torch.min(ratio * adv, clipped * adv).mean()
                v = self._forward(self.val_W, self.val_b, obs_t[:, idx])[:, :, 0]
                value_loss = F.mse_loss(v, ret_t[:, idx])
                loss = policy_loss + cfg.vf_coeff * value_loss \
                    - self.ent * ent.mean()
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.params, 0.5)
                self.opt.step()

    def sync_to_agents(self, agents):
        torch = _torch()
        with torch.no_grad():
            for i, a in enumerate(agents):
                for l in range(6):
                    a.policy[l * 2].weight.copy_(self.pol_W[l][i])
                    a.policy[l * 2].bias.copy_(self.pol_b[l][i])
                    a.value[l * 2].weight.copy_(self.val_W[l][i])
                    a.value[l * 2].bias.copy_(self.val_b[l][i])


def train_run(cfg: MarketConfig, seed: int, log_fn=None,
              freeze_except: int | None = None, init_agents=None,
              iterations: int | None = None):
    """Joint training (or single-agent retraining if freeze_except set).
    Returns (agents, history list of per-iteration mean reward/step)."""
    rng = np.random.default_rng(seed)
    if init_agents is not None:
        agents = init_agents
    else:
        agents = [Agent(cfg, "informed", seed * 100 + 0)] + [
            Agent(cfg, "uninformed", seed * 100 + 1 + i) for i in range(cfg.M)]
    market = Market(cfg, rng)
    obs = market.obs()
    group = BatchedUninformed(agents[1:], cfg) \
        if freeze_except is None and cfg.M >= 1 else None
    n_iter = iterations if iterations is not None else cfg.iterations
    history = []
    t0 = time.time()
    for it in range(n_iter):
        rollout = RolloutPolicy(agents)
        B, A = cfg.batch_steps, cfg.n_agents
        buf_obs = np.empty((B, A, OBS_DIM), dtype=np.float32)
        buf_act = np.empty((B, A), dtype=np.float32)
        buf_rew = np.empty((B, A), dtype=np.float64)
        buf_val = np.empty((B, A), dtype=np.float64)
        buf_done = np.zeros(B, dtype=bool)
        buf_boundary = np.zeros(B, dtype=bool)
        for step in range(B):
            actions, values = rollout.sample(obs, rng)
            buf_obs[step] = obs
            buf_act[step] = actions
            buf_val[step] = values
            obs, rewards, done, info = market.step(actions)
            buf_boundary[step] = info["t"] == T_GAME
            buf_rew[step] = rewards * REWARD_SCALE
            buf_done[step] = done
            if done:
                obs = market.reset_episode()
        # bootstrap value of the observation after the batch
        next_val = rollout.values(obs) if not buf_done[-1] else np.zeros(A)
        # GAE (gamma=1)
        adv = np.zeros((B, A))
        gae = np.zeros(A)
        for step in reversed(range(B)):
            v_next = next_val if step == B - 1 else buf_val[step + 1]
            if buf_done[step] or (cfg.game_terminal and buf_boundary[step]):
                v_next = np.zeros(A)
                gae = np.zeros(A)
            delta = buf_rew[step] + v_next - buf_val[step]
            gae = delta + cfg.gae_lambda * gae
            adv[step] = gae
        returns = adv + buf_val
        if group is not None:
            ppo_update(agents[0], buf_obs[:, 0], buf_act[:, 0], adv[:, 0],
                       returns[:, 0], rng)
            group.update(buf_obs[:, 1:], buf_act[:, 1:], adv[:, 1:],
                         returns[:, 1:], rng)
            group.sync_to_agents(agents[1:])
        else:
            for i, agent in enumerate(agents):
                if freeze_except is not None and i != freeze_except:
                    continue
                ppo_update(agent, buf_obs[:, i], buf_act[:, i], adv[:, i],
                           returns[:, i], rng)
        history.append(float(buf_rew[:, 0].mean() / REWARD_SCALE))
        if log_fn and (it % 50 == 0 or it == n_iter - 1):
            log_fn(f"iter {it + 1}/{n_iter} informed rew/step "
                   f"{history[-1]:.2f} elapsed {time.time() - t0:.0f}s")
    return agents, history


# -------------------------------------------------------------- evaluation
def evaluate(cfg: MarketConfig, agents, specs, rule_overrides=None,
             record_games=False):
    """Deterministic evaluation on common specs.

    rule_overrides: dict agent_index -> callable(market, obs_row)->order
    (lots, not action) or 'hold'. Returns aggregate metrics dict and,
    optionally, per-game records for census/illustrations.
    """
    rng = np.random.default_rng(0)
    market = Market(cfg, rng)
    rollout = RolloutPolicy(agents) if agents is not None else None
    gaps_term, gaps_full, gaps_early = [], [], []
    profits = []           # per game, per agent
    bounds = []
    informed_trades = informed_corrective = 0
    uninformed_trades = uninformed_corrective = 0
    uninformed_own_trades = uninformed_own_corrective = 0
    game_records = []
    for spec in specs:
        obs = market.reset_episode(spec)
        for g in range(GAMES):
            rec = {"nu": market.nu, "p0": market.p0_game, "prices": [],
                   "pre_prices": [], "orders": [], "nu_obs": market.nu_obs.copy()}
            for t in range(T_GAME):
                if rollout is not None:
                    actions = rollout.deterministic(obs)
                else:
                    actions = np.zeros(cfg.n_agents)
                orders = None
                if rule_overrides:
                    orders = np.where(actions > 1 / 3, market.k,
                                      np.where(actions < -1 / 3, -market.k, 0.0))
                    for idx, rule in rule_overrides.items():
                        orders[idx] = rule(market, obs[idx]) if callable(rule) else 0.0
                obs, rewards, done, info = market.step(actions, orders_override=orders)
                rec["prices"].append(info["p_post"])
                rec["pre_prices"].append(info["p_pre"])
                rec["orders"].append(info["orders"])
                # trade direction vs fundamental, pre-trade price
                for i in range(cfg.n_agents):
                    x = info["orders"][i]
                    if x == 0:
                        continue
                    corrective = (x > 0 and info["p_pre"] < info["nu"]) or \
                                 (x < 0 and info["p_pre"] > info["nu"])
                    if i == 0:
                        informed_trades += 1
                        informed_corrective += int(corrective)
                    else:
                        uninformed_trades += 1
                        uninformed_corrective += int(corrective)
                        own = (x > 0 and info["p_pre"] < info["nu_obs"][i]) or \
                              (x < 0 and info["p_pre"] > info["nu_obs"][i])
                        uninformed_own_trades += 1
                        uninformed_own_corrective += int(own)
                if t == T_GAME - 1:
                    profits.append(info["game_profit"])
                    bounds.append(info["bound"])
                    rec["profit"] = info["game_profit"]
                    rec["bound"] = info["bound"]
            prices = np.asarray(rec["prices"])
            gaps_term.append(np.mean(np.abs(prices[-5:] - rec["nu"])) / 50 * 100)
            gaps_full.append(np.mean(np.abs(prices - rec["nu"])) / 50 * 100)
            gaps_early.append(np.mean(np.abs(prices[:15] - rec["nu"])) / 50 * 100)
            if record_games:
                rec["prices"] = prices
                rec["pre_prices"] = np.asarray(rec["pre_prices"])
                rec["orders"] = np.asarray(rec["orders"])
                game_records.append(rec)
    profits = np.asarray(profits)      # (n_games, A)
    out = {
        "gap_terminal": float(np.mean(gaps_term)),
        "gap_full": float(np.mean(gaps_full)),
        "gap_early": float(np.mean(gaps_early)),
        "profit_informed": float(profits[:, 0].mean()),
        "profit_uninformed_total": float(profits[:, 1:].sum(axis=1).mean()) if cfg.M else 0.0,
        "profit_uninformed_per_agent": float(profits[:, 1:].mean()) if cfg.M else 0.0,
        "profit_mm": float(-profits.sum(axis=1).mean()),
        "bound": float(np.mean(bounds)),
        "informed_corrective_share": informed_corrective / max(informed_trades, 1),
        "informed_trades_per_game": informed_trades / len(profits),
        "uninformed_corrective_share": uninformed_corrective / max(uninformed_trades, 1),
        "uninformed_own_signal_share": uninformed_own_corrective / max(uninformed_own_trades, 1),
        "n_games": len(profits),
    }
    if record_games:
        out["games"] = game_records
    return out


# ------------------------------------------------------------------ census
def classify_game(rec) -> tuple[bool, bool]:
    """Paper Section 5.2 census rules (see DATA.md for our exact reading)."""
    nu, prices, pre, orders = rec["nu"], rec["prices"], rec["pre_prices"], rec["orders"]
    informed = orders[:, 0]
    uninformed_net = orders[:, 1:].sum(axis=1) if orders.shape[1] > 1 else np.zeros(T_GAME)
    pump = False
    for s in (+1, -1):   # s=+1: pump up beyond nu; s=-1: dump down
        beyond = s * (prices - nu) >= 5.0          # overshoot >= 5
        if not beyond.any():
            continue
        # ignition: informed trades against nu while pre-price at/beyond nu
        ignition_steps = [t for t in range(T_GAME)
                          if s * informed[t] > 0 and s * (pre[t] - nu) >= 0]
        if sum(s * informed[t] for t in ignition_steps) < 4.0:
            continue
        t0 = ignition_steps[0]
        peak_t = t0 + int(np.argmax(s * prices[t0:]))
        if s * (prices[peak_t] - nu) < 5.0:
            continue
        if s * uninformed_net[t0:peak_t + 1].sum() <= 0:
            continue
        unwind = [t for t in range(t0, T_GAME)
                  if s * informed[t] < 0 and s * (pre[t] - nu) >= 0]
        if sum(-s * informed[t] for t in unwind) < 4.0:
            continue
        pos = np.cumsum(informed)
        peak_pos = np.max(s * pos)
        if s * pos[-1] >= 0.5 * peak_pos:
            continue
        # profit of informed trades from ignition, valued at nu vs
        # the price the agent observes (pre-trade)
        pnl = float(np.sum(informed[t0:] * (nu - pre[t0:])))
        if pnl <= 0:
            continue
        pump = True
        break
    # under-correction: last 20 steps one side, >=10 away, informed
    # trades and net orders toward nu
    last = prices[-20:]
    under = False
    for s in (+1, -1):
        if np.all(s * (last - nu) >= 10.0):
            net = informed[-20:].sum()
            if np.any(informed[-20:] != 0) and s * net < 0:
                under = True
    return pump, under


# ------------------------------------------------------------- persistence
def save_agents(agents, path):
    torch = _torch()
    torch.save([{"policy": a.policy.state_dict(),
                 "value": a.value.state_dict(), "role": a.role}
                for a in agents], path)


def load_agents(cfg: MarketConfig, path):
    torch = _torch()
    state = torch.load(path, weights_only=True)
    agents = [Agent(cfg, "informed", 0)] + [
        Agent(cfg, "uninformed", 1 + i) for i in range(cfg.M)]
    for agent, sd in zip(agents, state):
        agent.policy.load_state_dict(sd["policy"])
        agent.value.load_state_dict(sd["value"])
    return agents
