"""Phase-2 nonlinear / alternative survival models for Luu & Pham Ngo (SSRN 7760838).

Families (paper section 4.5, Table 7, Appendix Table S1):
  cox_ridge   Cox PH, ridge alpha, x + delta*x for blocks B/C/D (linear model)
  gbm_hazard  HistGradientBoosting landmark hazard, raw features + numeric step
  rsf         Random survival forest (scikit-survival), raw features
  nn_static   MLP discrete-time hazard, raw static features
  nn_seq      GRU over last 60 sessions joined with raw static features -> MLP
              -> 20 step hazards, discrete-time likelihood, 3 seeds averaged

Conventions inherited from Phase 1 (scripts/models.py):
  * every model: training-median impute + standardise (landmark rows);
    interactions formed from imputed raw x, then standardised (models.design);
  * walk-forward folds from models.fold_masks (purge swing_end_date >= Jan 1,
    embargo 20 HOSE sessions); metrics models.uno_c / models.ibs_contrib with
    G from the fold's training rows;
  * modal (plurality) hyperparameters from Table S1 instead of inner tuning,
    as Phase 1 did.  See PAPER_SPECS for the exact modal cell per model.

Underspecified choices made here (paper silent; flagged in module docstring of
each class): Cox/RSF outcome time uncapped (cap=20 available), Breslow ties,
GBM step as numeric feature, NN architecture/optimiser details, sequence
channel standardisation and log-volume zero handling.

Cox/RSF/NN need scikit-survival + torch installed, e.g.:
  python scripts/nonlinear.py --model gbm_ABC --years 2026
(scikit-survival 0.28 pins scikit-learn 1.9.1; GBM and the numpy Cox
fallback run under a plain scikit-learn install.)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import A, B, C, WORK, censor_G, design, fold_masks, ibs_contrib, uno_c  # noqa: E402

HORIZON = 20
SEQ_LEN = 60
SEQ_CHANNELS = ["log_ret", "log_high_low", "log_close_open", "log_vol_rel20"]
SEEDS = (20261224, 20261225, 20261226)

# Paper Table 7 targets and Table S1 modal hyperparameters.
# blocks: feature blocks used; interact: delta*x on B/C/D (linear models only).
# ABCD specs need the block-D column list passed in (workstream A owns block D).
PAPER_SPECS = {
    "cox_ABCx":      dict(family="cox_ridge", blocks="ABC",  interact=True,
                          hp=dict(alpha=100.0), target=(0.619, 0.1974)),
    "cox_ABCDx":     dict(family="cox_ridge", blocks="ABCD", interact=True,
                          hp=dict(alpha=1.0), target=(0.614, 0.1984)),
    "gbm_ABC":       dict(family="gbm_hazard", blocks="ABC", interact=False,
                          hp=dict(learning_rate=0.03, max_leaf_nodes=15),
                          target=(0.612, 0.1957)),
    "gbm_ABCD":      dict(family="gbm_hazard", blocks="ABCD", interact=False,
                          hp=dict(learning_rate=0.03, max_leaf_nodes=15),
                          target=(0.597, 0.1995)),
    "rsf_ABC":       dict(family="rsf", blocks="ABC", interact=False,
                          hp=dict(min_samples_leaf=50), target=(0.611, 0.1953)),
    "rsf_ABCD":      dict(family="rsf", blocks="ABCD", interact=False,
                          hp=dict(min_samples_leaf=50), target=(0.605, 0.1969)),
    # nn_static modal cell is hidden16/wd1e-4/epochs15 (3 of 10 years; hidden
    # 16 vs 32 split 5/5 overall).  nn_seq modal cell hidden32 (9/10 ABC).
    "nn_static_ABCD": dict(family="nn_static", blocks="ABCD", interact=False,
                           hp=dict(hidden=16, weight_decay=1e-4, epochs=15),
                           target=(0.614, 0.1955)),
    "nn_seq_ABC":    dict(family="nn_seq", blocks="ABC", interact=False,
                          hp=dict(hidden=32, weight_decay=1e-4, epochs=15),
                          target=(0.617, 0.1943)),
    "nn_seq_ABCD":   dict(family="nn_seq", blocks="ABCD", interact=False,
                          hp=dict(hidden=32, weight_decay=1e-4, epochs=15),
                          target=(0.614, 0.1954)),
    # Not in the paper (static ABC, for attribution / smoke tests):
    "nn_static_ABC": dict(family="nn_static", blocks="ABC", interact=False,
                          hp=dict(hidden=16, weight_decay=1e-4, epochs=15),
                          target=None),
}


def resolve_spec(name, D=None):
    """Return (family, feats, interact_feats, hp) for a PAPER_SPECS name.

    D: list of block-D column names (required for ABCD specs).
    """
    spec = PAPER_SPECS[name]
    blocks = {"A": A, "B": B, "C": C, "D": list(D) if D else None}
    feats, interact = [], []
    for blk in spec["blocks"]:
        cols = blocks[blk]
        if cols is None:
            raise ValueError(f"{name} needs block-D columns: pass D=[...]")
        feats += cols
        if spec["interact"] and blk != "A":
            interact += cols
    return spec["family"], feats, interact, dict(spec["hp"])


# --------------------------------------------------------------------------
# shared preprocessing / outcome helpers
# --------------------------------------------------------------------------
class _Base:
    family = "base"

    def _prep_fit(self, rows, feats, interact):
        self.feats_, self.interact_ = list(feats), list(interact or [])
        X, self.med_, self.mu_, self.sd_ = design(rows, self.feats_, self.interact_)
        return X

    def _prep(self, rows):
        X, *_ = design(rows, self.feats_, self.interact_,
                       self.med_, self.mu_, self.sd_)
        return X

    @staticmethod
    def _outcome(rows, cap=None):
        """(time, event) for Cox/RSF.  cap=20 censors outcomes after step 20
        (event kept iff T<=20); cap=None uses the row's full time to reversal
        (paper: Cox 'fitted to each row's time to reversal').  Rows with
        T<=0 (censored with no observed future session) carry no information
        and are dropped by the caller."""
        T = rows["T"].values.astype(float)
        ev = rows.event.values.astype(int)
        if cap is not None:
            ev = np.where(T <= cap, ev, 0)
            T = np.minimum(T, cap)
        return T, ev

    @staticmethod
    def _step_targets(rows):
        """Discrete-time hazard targets: mask/Y of shape (n,20)."""
        T = rows["T"].values.astype(float)
        ev = rows.event.values.astype(int)
        steps = np.minimum(np.maximum(T, 0), HORIZON).astype(int)
        mask = np.arange(1, HORIZON + 1)[None, :] <= steps[:, None]
        Y = np.zeros((len(rows), HORIZON), dtype=np.float32)
        idx = np.where((ev == 1) & (T >= 1) & (T <= HORIZON))[0]
        Y[idx, T[idx].astype(int) - 1] = 1.0
        return mask, Y

    @staticmethod
    def _empirical_hazard(rows):
        """Per-step empirical hazard on training rows (NN output-bias init)."""
        T = rows["T"].values.astype(float)
        ev = rows.event.values.astype(int)
        haz = np.empty(HORIZON)
        for s in range(1, HORIZON + 1):
            at = (T >= s).sum()
            d = ((T == s) & (ev == 1)).sum()
            haz[s - 1] = d / at if at else 1e-4
        return np.clip(haz, 1e-5, 0.95)


def _clip_surv(S):
    S = np.clip(np.asarray(S, dtype=float), 0.0, 1.0)
    return np.minimum.accumulate(S, axis=1)


# --------------------------------------------------------------------------
# Cox ridge
# --------------------------------------------------------------------------
class CoxRidge(_Base):
    """Cox PH with ridge penalty alpha (grid 1/10/100, Table S1).

    Backend: scikit-survival CoxPHSurvivalAnalysis if importable (its alpha
    naming matches the paper's grid; penalty alpha*||b||^2/(2n) added to the
    mean negative partial log-likelihood), else the numpy Newton/Breslow
    fallback below with identical penalty semantics.  Ties: Breslow
    (scikit-survival default; integer session times are heavily tied, Efron
    available via ties='efron' on the sksurv backend).
    Survival: S(h|x) = exp(-H0(h) * exp(x'b)), h=1..20, Breslow baseline.
    """

    family = "cox_ridge"

    def __init__(self, alpha=100.0, cap=None, ties="breslow", backend="auto"):
        self.alpha, self.cap, self.ties, self.backend = alpha, cap, ties, backend

    def fit(self, rows, feats, interact=(), seq=None):
        X = self._prep_fit(rows, feats, interact)
        T, ev = self._outcome(rows, self.cap)
        keep = T > 0
        self.n_dropped_ = int((~keep).sum())
        X, T, ev = X[keep], T[keep], ev[keep]
        backend = self.backend
        if backend == "auto":
            try:
                import sksurv  # noqa: F401
                backend = "sksurv"
            except ImportError:
                backend = "numpy"
        self.backend_ = backend
        if backend == "sksurv":
            from sksurv.linear_model import CoxPHSurvivalAnalysis
            y = np.array([(bool(e), t) for e, t in zip(ev, T)],
                         dtype=[("event", bool), ("time", float)])
            m = CoxPHSurvivalAnalysis(alpha=self.alpha, ties=self.ties)
            m.fit(X, y)
            self.coef_ = m.coef_
            self.cum_baseline_hazard_ = m.cum_baseline_hazard_(
                np.arange(1, HORIZON + 1, dtype=float))
            self._sksurv_model = m
        else:
            if self.ties != "breslow":
                raise ValueError("numpy Cox fallback supports Breslow ties only")
            self.coef_, self.cum_baseline_hazard_ = _cox_ridge_numpy(
                X, T, ev, self.alpha)
        return self

    def predict_survival(self, rows, seq=None):
        X = self._prep(rows)
        eta = np.clip(X @ self.coef_, -30, 30)
        return _clip_surv(np.exp(-np.exp(eta)[:, None]
                                 * self.cum_baseline_hazard_[None, :]))


def _cox_ridge_numpy(X, T, ev, alpha, max_iter=100, tol=1e-9):
    """Newton maximisation of Breslow partial likelihood with penalty
    alpha*||b||^2/(2n) (scikit-survival semantics).  Returns (coef, H0[1..20])."""
    n, p = X.shape
    order = np.argsort(-T)                      # descending time
    Xs, Ts, evs = X[order], T[order], ev[order]
    event_times = np.unique(Ts[evs == 1])       # ascending
    # For each event time, risk set = rows with T >= t = prefix in desc order.
    risk_end = {t: int(np.searchsorted(-Ts, -t, side="right"))
                for t in event_times}
    ev_mask = evs == 1

    def objective(beta):
        eta = np.clip(Xs @ beta, -30, 30)
        w = np.exp(eta)
        # cumulative risk-set sums in descending-time order
        cw = np.cumsum(w)
        cwx = np.cumsum(w[:, None] * Xs, axis=0)
        ll = float(eta[ev_mask].sum())
        grad = Xs[ev_mask].sum(axis=0).copy()
        hess = np.zeros((p, p))
        # second-moment cumulative, built blockwise over event times desc
        S2 = np.zeros((p, p))
        prev = 0
        for t in event_times[::-1]:
            end = risk_end[t]
            if end > prev:
                Xb, wb = Xs[prev:end], w[prev:end]
                S2 += Xb.T @ (wb[:, None] * Xb)
                prev = end
            d = float(((Ts == t) & ev_mask).sum())
            S0 = cw[end - 1]
            m1 = cwx[end - 1] / S0
            ll -= d * np.log(S0)
            grad -= d * m1
            hess += d * (S2 / S0 - np.outer(m1, m1))
        pen = alpha * (beta @ beta) / (2.0 * n)
        grad_pen = grad - alpha * beta / n
        hess_pen = hess + (alpha / n) * np.eye(p)
        return ll / n - pen, grad_pen / n, hess_pen / n, w

    beta = np.zeros(p)
    val, grad, hess, _ = objective(beta)
    for _ in range(max_iter):
        step = np.linalg.solve(hess + 1e-10 * np.eye(p), grad)
        scale = 1.0
        for _ in range(50):                     # backtracking line search
            cand = beta + scale * step
            val_c, grad_c, hess_c, _ = objective(cand)
            if val_c >= val - 1e-12:
                break
            scale *= 0.5
        beta, val_new, grad, hess = cand, val_c, grad_c, hess_c
        if abs(val_new - val) < tol * (abs(val) + tol):
            val = val_new
            break
        val = val_new
    # Breslow baseline cumulative hazard at h=1..20
    eta = np.clip(X @ beta, -30, 30)
    w = np.exp(eta)
    H0 = np.zeros(HORIZON)
    cum = 0.0
    for h in range(1, HORIZON + 1):
        d = float(((T == h) & (ev == 1)).sum())
        risk = w[T >= h].sum()
        if d and risk > 0:
            cum += d / risk
        H0[h - 1] = cum
    return beta, H0


# --------------------------------------------------------------------------
# Gradient-boosted landmark hazard
# --------------------------------------------------------------------------
class GBMHazard(_Base):
    """Histogram gradient boosting on the landmark step expansion
    (300 iterations, L2=1; lr/leaves modal 0.03/15).  Step s enters as a
    numeric feature, matching the Phase-1 M_flex implementation; all other
    HistGradientBoostingClassifier parameters at sklearn defaults except
    early_stopping=False (300 iterations are then actually run)."""

    family = "gbm_hazard"

    def __init__(self, learning_rate=0.03, max_leaf_nodes=15, max_iter=300,
                 l2_regularization=1.0, seed=20261224):
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.max_iter = max_iter
        self.l2_regularization = l2_regularization
        self.seed = seed

    def fit(self, rows, feats, interact=(), seq=None):
        from sklearn.ensemble import HistGradientBoostingClassifier
        X = self._prep_fit(rows, feats, interact).astype(np.float32)
        T = rows["T"].values.astype(float)
        ev = rows.event.values.astype(int)
        steps = np.minimum(np.maximum(T, 0), HORIZON).astype(int)
        idx = np.repeat(np.arange(len(rows)), steps)
        s = (np.arange(steps.sum())
             - np.repeat(np.cumsum(steps) - steps, steps) + 1)
        y = ((ev[idx] == 1) & (s == T[idx])).astype(np.int8)
        Xs = np.hstack([X[idx], s.reshape(-1, 1).astype(np.float32)])
        del X, idx
        self.clf_ = HistGradientBoostingClassifier(
            max_iter=self.max_iter, learning_rate=self.learning_rate,
            max_leaf_nodes=self.max_leaf_nodes,
            l2_regularization=self.l2_regularization,
            early_stopping=False, random_state=self.seed)
        self.clf_.fit(Xs, y)
        return self

    def predict_survival(self, rows, seq=None):
        X = self._prep(rows).astype(np.float32)
        n = len(X)
        S = np.ones((n, HORIZON + 1))
        for s in range(1, HORIZON + 1):
            haz = self.clf_.predict_proba(
                np.hstack([X, np.full((n, 1), float(s), dtype=np.float32)]))[:, 1]
            S[:, s] = S[:, s - 1] * (1.0 - haz)
        return _clip_surv(S[:, 1:])


# --------------------------------------------------------------------------
# Random survival forest
# --------------------------------------------------------------------------
class RSF(_Base):
    """scikit-survival RandomSurvivalForest: 100 trees, max_features='sqrt',
    min_samples_leaf modal 50; other parameters at library defaults
    (bootstrap=True, min_samples_split=6, unlimited depth).  n_jobs=2:
    more workers thrash under this VM's 1.5-CPU quota (27 threads at
    n_jobs=-1 did not finish the 2026 fold in 17 min).  Outcome time
    uncapped by default (cap=20 available).  Requires scikit-survival."""

    family = "rsf"

    def __init__(self, n_estimators=100, min_samples_leaf=50,
                 max_features="sqrt", cap=None, seed=20261224, n_jobs=2):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.cap, self.seed, self.n_jobs = cap, seed, n_jobs

    def fit(self, rows, feats, interact=(), seq=None):
        from sksurv.ensemble import RandomSurvivalForest
        X = self._prep_fit(rows, feats, interact)
        T, ev = self._outcome(rows, self.cap)
        keep = T > 0
        self.n_dropped_ = int((~keep).sum())
        y = np.array([(bool(e), t) for e, t in zip(ev[keep], T[keep])],
                     dtype=[("event", bool), ("time", float)])
        self.forest_ = RandomSurvivalForest(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features, n_jobs=self.n_jobs,
            random_state=self.seed)
        self.forest_.fit(X[keep], y)
        return self

    def predict_survival(self, rows, seq=None, chunk=2000):
        X = self._prep(rows)
        hs = np.arange(1, HORIZON + 1, dtype=float)
        out = np.empty((len(X), HORIZON))
        for i in range(0, len(X), chunk):
            fns = self.forest_.predict_survival_function(X[i:i + chunk])
            out[i:i + chunk] = np.array([f(hs) for f in fns])
        return _clip_surv(out)


# --------------------------------------------------------------------------
# Neural hazards (PyTorch CPU)
# --------------------------------------------------------------------------
def _torch():
    import torch
    return torch


class _NNBase(_Base):
    """Shared discrete-time hazard training.

    Architecture (paper: 'a hidden layer then outputs 20 step hazards';
    width = the tuned 'hidden'; activation/optimiser unstated):
      [GRU last state (nn_seq only)] joined with static features
      -> Linear(hidden) -> ReLU -> Linear(20) hazards (sigmoid in loss).
    Output bias initialised at logit(per-step empirical training hazard),
    output weights at zero, so every seed starts at the marginal hazard
    curve.  Loss: mean over rows of summed step BCE (discrete-time
    likelihood).  Adam(lr=1e-3, weight_decay=wd), batch 512, shuffled per
    epoch under the seed, no dropout, no early stopping, fixed epochs.
    Final prediction averages survival curves over `seeds` (paper: 3 seeds).
    Sequence channels are median-imputed and standardised per channel with
    training-row moments (pooled over the 60 positions); static features via
    models.design.  Requires torch (CPU)."""

    def __init__(self, hidden=32, weight_decay=1e-4, epochs=15, seeds=SEEDS,
                 lr=1e-3, batch_size=512, gru_hidden=None, torch_threads=2):
        self.hidden = hidden
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.seeds = tuple(seeds)
        self.lr = lr
        self.batch_size = batch_size
        self.gru_hidden = gru_hidden or hidden
        self.torch_threads = torch_threads
        self.use_seq = False

    # -- sequence preprocessing -------------------------------------------
    def _seq_fit_stats(self, seq):
        flat = np.asarray(seq, dtype=np.float32).reshape(-1, len(SEQ_CHANNELS))
        self.seq_med_ = np.nanmedian(flat, axis=0)
        filled = np.where(np.isnan(flat), self.seq_med_, flat)
        self.seq_mu_ = filled.mean(axis=0)
        self.seq_sd_ = filled.std(axis=0)
        self.seq_sd_[self.seq_sd_ == 0] = 1.0

    def _seq_prep(self, seq):
        arr = np.asarray(seq, dtype=np.float32)
        arr = np.where(np.isnan(arr), self.seq_med_, arr)
        return ((arr - self.seq_mu_) / self.seq_sd_).astype(np.float32)

    # -- torch module ------------------------------------------------------
    def _build_net(self, n_static, haz0, seed):
        torch = _torch()
        import torch.nn as nn
        torch.manual_seed(seed)
        use_seq, gru_hidden, hidden = self.use_seq, self.gru_hidden, self.hidden

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = (nn.GRU(input_size=len(SEQ_CHANNELS),
                                   hidden_size=gru_hidden, batch_first=True)
                            if use_seq else None)
                d_in = n_static + (gru_hidden if use_seq else 0)
                self.fc1 = nn.Linear(d_in, hidden)
                self.fc2 = nn.Linear(hidden, HORIZON)
                with torch.no_grad():
                    self.fc2.weight.zero_()
                    self.fc2.bias.copy_(torch.tensor(
                        np.log(haz0 / (1 - haz0)), dtype=torch.float32))

            def forward(self, x_static, x_seq=None):
                if self.gru is not None:
                    _, h = self.gru(x_seq)          # h: (1, n, gru_hidden)
                    x = torch.cat([h[-1], x_static], dim=1)
                else:
                    x = x_static
                return self.fc2(torch.relu(self.fc1(x)))

        return Net()

    def fit(self, rows, feats, interact=(), seq=None):
        torch = _torch()
        # 4 torch threads thrash badly under the 1.5-CPU quota (measured
        # 34x slower than 2 threads on the static net); cap at 2.
        torch.set_num_threads(self.torch_threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        X = self._prep_fit(rows, feats, interact).astype(np.float32)
        if self.use_seq:
            if seq is None:
                raise ValueError("nn_seq fit needs seq aligned to rows")
            self._seq_fit_stats(seq)
            SEQ = self._seq_prep(seq)
        else:
            SEQ = None
        mask, Y = self._step_targets(rows)
        mask = mask.astype(np.float32)
        haz0 = self._empirical_hazard(rows)
        self.nets_ = []
        self.train_loss_ = []
        n = len(rows)
        for seed in self.seeds:
            net = self._build_net(X.shape[1], haz0, seed)
            opt = torch.optim.Adam(net.parameters(), lr=self.lr,
                                   weight_decay=self.weight_decay)
            rng = np.random.default_rng(seed)
            Xt = torch.from_numpy(X)
            Yt = torch.from_numpy(Y)
            Mt = torch.from_numpy(mask)
            St = torch.from_numpy(SEQ) if SEQ is not None else None
            loss_hist = []
            for epoch in range(self.epochs):
                perm = rng.permutation(n)
                tot, cnt = 0.0, 0
                net.train()
                for i in range(0, n, self.batch_size):
                    b = perm[i:i + self.batch_size]
                    bt = torch.from_numpy(b)
                    logits = net(Xt[bt], St[bt] if St is not None else None)
                    bce = torch.nn.functional.binary_cross_entropy_with_logits(
                        logits, Yt[bt], reduction="none")
                    loss = (bce * Mt[bt]).sum() / len(b)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    tot += float(loss.detach()) * len(b)
                    cnt += len(b)
                loss_hist.append(tot / cnt)
            net.eval()
            self.nets_.append(net)
            self.train_loss_.append(loss_hist)
        return self

    def predict_survival(self, rows, seq=None, chunk=4096):
        torch = _torch()
        X = self._prep(rows).astype(np.float32)
        SEQ = self._seq_prep(seq) if self.use_seq else None
        if self.use_seq and seq is None:
            raise ValueError("nn_seq predict needs seq aligned to rows")
        S = np.zeros((len(rows), HORIZON))
        with torch.no_grad():
            for net in self.nets_:
                for i in range(0, len(rows), chunk):
                    logits = net(
                        torch.from_numpy(X[i:i + chunk]),
                        torch.from_numpy(SEQ[i:i + chunk])
                        if SEQ is not None else None)
                    haz = torch.sigmoid(logits).numpy()
                    S[i:i + chunk] += np.cumprod(1.0 - haz, axis=1)
        return _clip_surv(S / len(self.nets_))


class NNStatic(_NNBase):
    family = "nn_static"

    def __init__(self, hidden=16, **kw):
        super().__init__(hidden=hidden, **kw)
        self.use_seq = False


class NNSeq(_NNBase):
    family = "nn_seq"

    def __init__(self, hidden=32, **kw):
        super().__init__(hidden=hidden, **kw)
        self.use_seq = True


FAMILIES = {"cox_ridge": CoxRidge, "gbm_hazard": GBMHazard, "rsf": RSF,
            "nn_static": NNStatic, "nn_seq": NNSeq}


def make_model(name, D=None, **overrides):
    """Build (model, feats, interact) from a PAPER_SPECS name or family name.
    Keyword overrides replace modal hyperparameters."""
    if name in PAPER_SPECS:
        family, feats, interact, hp = resolve_spec(name, D=D)
        hp.update(overrides)
        return FAMILIES[family](**hp), feats, interact
    if name in FAMILIES:
        return FAMILIES[name](**overrides), None, None
    raise ValueError(f"unknown model {name!r}")


# --------------------------------------------------------------------------
# Sequence construction
# --------------------------------------------------------------------------
def build_sequences(rows, panel):
    """Last-60-session sequences for each row, aligned to `rows` order.

    Channels per session t (stock's own priced sessions, up to and including
    the row date): log(C_t/C_{t-1}), log(H_t/L_t), log(C_t/O_t) on adjusted
    prices, log(volume_t / mean(volume_{t-19..t})).  Zero/NaN volume (or a
    zero 20-session mean) gives NaN in the volume channel, imputed later with
    the training median; the first priced session has NaN log return.
    Returns float32 array (len(rows), 60, 4)."""
    panel = panel.sort_values(["ticker", "date"], kind="mergesort")
    seq = np.full((len(rows), SEQ_LEN, len(SEQ_CHANNELS)), np.nan,
                  dtype=np.float32)
    row_pos = {}
    for i, (tk, dt) in enumerate(zip(rows.ticker.values, rows.date.values)):
        row_pos.setdefault(tk, []).append((dt, i))
    missing = []
    for tk, grp in panel.groupby("ticker", sort=False):
        if tk not in row_pos:
            continue
        dates = grp.date.values
        close = grp.close_adj.values.astype(float)
        feats = np.empty((len(grp), len(SEQ_CHANNELS)))
        with np.errstate(divide="ignore", invalid="ignore"):
            feats[0, 0] = np.nan
            feats[1:, 0] = np.log(close[1:] / close[:-1])
            feats[:, 1] = np.log(grp.high_adj.values / grp.low_adj.values)
            feats[:, 2] = np.log(close / grp.open_adj.values)
            vol = grp.volume.values.astype(float)
            csum = np.concatenate([[0.0], np.nancumsum(np.where(np.isnan(vol), 0, vol))])
            cnt = np.concatenate([[0], np.cumsum(~np.isnan(vol))])
            mean20 = np.full(len(grp), np.nan)
            if len(grp) >= 20:
                s = csum[20:] - csum[:-20]
                c = cnt[20:] - cnt[:-20]
                mean20[19:] = np.where(c == 20, s / 20.0, np.nan)
            ratio = vol / mean20
            feats[:, 3] = np.where(ratio > 0, np.log(np.where(ratio > 0, ratio, 1)), np.nan)
        feats[~np.isfinite(feats)] = np.nan
        for dt, i in row_pos[tk]:
            pos = int(np.searchsorted(dates, dt))
            if pos >= len(dates) or dates[pos] != dt or pos < SEQ_LEN - 1:
                missing.append((tk, str(dt), pos))
                continue
            seq[i] = feats[pos - SEQ_LEN + 1:pos + 1]
    if missing:
        raise ValueError(f"{len(missing)} rows lack a full 60-session "
                         f"sequence, e.g. {missing[:5]}")
    return seq


def load_or_build_sequences(rows, cache=WORK / "seq60.npy",
                            panel_path=WORK / "panel_universe.parquet"):
    cache = Path(cache)
    if cache.exists():
        seq = np.load(cache, mmap_mode="r")
        if seq.shape == (len(rows), SEQ_LEN, len(SEQ_CHANNELS)):
            return seq
        raise ValueError(f"cached {cache} shape {seq.shape} != rows {len(rows)}; "
                         "delete it to rebuild (rows order must match rows.parquet)")
    panel = pd.read_parquet(panel_path)
    seq = build_sequences(rows, panel)
    np.save(cache, seq)
    meta = dict(channels=SEQ_CHANNELS, shape=list(seq.shape), dtype="float32",
                alignment="rows.parquet row order",
                nan_counts={c: int(np.isnan(seq[:, :, j]).sum())
                            for j, c in enumerate(SEQ_CHANNELS)},
                source="panel_universe.parquet adjusted OHLC + volume")
    json.dump(meta, open(WORK / "seq60_meta.json", "w"), indent=1)
    return seq


def load_sessions(cache=WORK / "sessions.npy"):
    """HOSE session calendar (same rule as build_rows.sessions), cached."""
    cache = Path(cache)
    if cache.exists():
        return pd.DatetimeIndex(np.load(cache))
    panel_all = pd.read_parquet(WORK / "panel_all.parquet",
                                 columns=["date", "venue"])
    hsx = panel_all[panel_all.venue == "HSX"]
    cnt = hsx.groupby("date").size()
    sess = cnt[cnt > 50].index
    sess = pd.DatetimeIndex(sorted(
        sess[(sess >= "2011-01-01") & (sess <= "2026-11-20")]))
    np.save(cache, sess.values)
    return sess


# --------------------------------------------------------------------------
# Walk-forward runner
# --------------------------------------------------------------------------
def score_fold(rows_test, S, G):
    """Uno C (single year) and IPCW IBS for one fold, Phase-1 definitions."""
    risk = 1.0 - S[:, HORIZON - 1]
    c, _ = uno_c(rows_test, risk, {int(rows_test.year.iloc[0]): G})
    ibs = float(ibs_contrib(rows_test, S, G).mean())
    return float(c), ibs


def run_fold(name, rows, sess, year, seq=None, D=None, **overrides):
    """Fit `name` on the purged/embargoed training window for test `year`,
    predict that year.  `seq` (if given) aligns to the full `rows`.
    Returns (S_test, info)."""
    masks = fold_masks(rows, sess)[year]
    tr_idx = np.where(masks["train"])[0]
    te_idx = np.where(masks["test"])[0]
    model, feats, interact = make_model(name, D=D, **overrides)
    if feats is None:
        raise ValueError("family name needs feats: use a PAPER_SPECS name")
    seq_tr = np.asarray(seq[tr_idx]) if seq is not None else None
    seq_te = np.asarray(seq[te_idx]) if seq is not None else None
    t0 = time.time()
    model.fit(rows.iloc[tr_idx], feats, interact, seq=seq_tr)
    t_fit = time.time() - t0
    t0 = time.time()
    S = model.predict_survival(rows.iloc[te_idx], seq=seq_te)
    t_pred = time.time() - t0
    G = censor_G(rows.iloc[tr_idx])
    c, ibs = score_fold(rows.iloc[te_idx], S, G)
    info = dict(model=name, year=int(year), n_train=int(len(tr_idx)),
                n_test=int(len(te_idx)), C=c, IBS=ibs,
                fit_seconds=round(t_fit, 2), predict_seconds=round(t_pred, 2),
                hp={k: getattr(model, k) for k in
                    ("alpha", "learning_rate", "max_leaf_nodes",
                     "min_samples_leaf", "hidden", "weight_decay", "epochs")
                    if hasattr(model, k)})
    if hasattr(model, "train_loss_"):
        info["train_loss_final"] = [round(h[-1], 5) for h in model.train_loss_]
    return S, info


def run_walk_forward(name, rows, sess, years=range(2017, 2027), seq=None,
                     D=None, save=True, **overrides):
    """All folds; returns (S_all, infos) with S_all aligned to
    test_idx = rows with year>=2017 in rows order (Phase-1 convention).
    Saves WORK/pred_<name>.npy when save and years cover 2017-2026."""
    years = list(years)
    test_idx = np.where(rows.year.values >= 2017)[0]
    S_all = np.zeros((len(test_idx), HORIZON))
    infos = []
    for y in years:
        S, info = run_fold(name, rows, sess, y, seq=seq, D=D, **overrides)
        pos = np.where(rows.year.values[test_idx] == y)[0]
        S_all[pos] = S
        infos.append(info)
        print(json.dumps(info), flush=True)
    if save and years == list(range(2017, 2027)):
        np.save(WORK / f"pred_{name}.npy", S_all)
    return S_all, infos


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="PAPER_SPECS name")
    ap.add_argument("--years", default="2026",
                    help="comma list, or 'all' for 2017-2026")
    ap.add_argument("--save", action="store_true",
                    help="save pred_<model>.npy (full 2017-2026 only)")
    ap.add_argument("--cap", type=int, default=None,
                    help="Cox/RSF outcome cap (default uncapped)")
    args = ap.parse_args()
    rows = pd.read_parquet(WORK / "rows.parquet")
    sess = load_sessions()
    seq = None
    if PAPER_SPECS[args.model]["family"] == "nn_seq":
        seq = load_or_build_sequences(rows)
    years = (list(range(2017, 2027)) if args.years == "all"
             else [int(y) for y in args.years.split(",")])
    overrides = {}
    if args.cap is not None:
        overrides["cap"] = args.cap
    run_walk_forward(args.model, rows, sess, years=years, seq=seq,
                     save=args.save, **overrides)


if __name__ == "__main__":
    main()
