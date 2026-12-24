"""Walk-forward landmark hazard models + Uno C / IPCW IBS + block bootstrap.
Independent implementation from the paper."""
import os
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

WORK = Path(os.environ.get("VN_WORK",
                 Path(__file__).resolve().parent.parent / "work"))
WORK.mkdir(parents=True, exist_ok=True)
OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(parents=True, exist_ok=True)
rng_global = np.random.default_rng(20261224)

A = ["swing_dir", "swing_age", "log_age", "swing_age_conf", "swing_move",
     "swing_dist", "theta"]
B = ["ret_1", "ret_5", "ret_20", "atr_pct", "rsi_14", "vol_rel_20",
     "limit_up_hits_5", "limit_down_hits_5", "limit_known_5", "close_at_limit"]
C = ["vnindex_ret", "vn30_ret", "advance_share", "matched_value_rel_20",
     "idx_swing_dir", "idx_swing_age", "idx_swing_dist"]
MECH = ["swing_age", "log_age", "swing_dist"]

def design(rows, feats, interact, med=None, mu=None, sd=None):
    X = rows[feats].astype(float).copy()
    if interact:
        for f in interact:
            X[f + "_xdir"] = rows[f].astype(float) * rows["swing_dir"]
    if med is None:
        med = X.median(); X = X.fillna(med)
        mu, sd = X.mean(), X.std(ddof=0).replace(0, 1.0)
    else:
        X = X.fillna(med)
    return ((X - mu) / sd).values, med, mu, sd

def step_expand(rows, X):
    """returns step design (dummies+features), target, row index"""
    T = rows["T"].values.astype(float); ev = rows.event.values.astype(int)
    steps = np.minimum(np.nan_to_num(T, nan=0), 20).astype(int)
    total = steps.sum()
    idx = np.repeat(np.arange(len(rows)), steps)
    s = np.arange(total) - np.repeat(np.cumsum(steps) - steps, steps) + 1
    y = ((ev[idx] == 1) & (s == T[idx])).astype(int)
    D = np.zeros((total, 20)); D[np.arange(total), s - 1] = 1.0
    return np.hstack([D, X[idx]]), y, idx, s

def predict_surv_logistic(clf, X):
    n = len(X); S = np.ones((n, 21))
    for s in range(1, 21):
        D = np.zeros((n, 20)); D[:, s - 1] = 1.0
        haz = clf.predict_proba(np.hstack([D, X]))[:, 1]
        S[:, s] = S[:, s - 1] * (1 - haz)
    return S[:, 1:]

def fit_logistic(rows_tr, feats, interact, Cpen, l1):
    X, med, mu, sd = design(rows_tr, feats, interact)
    Xs, y, _, _ = step_expand(rows_tr, X)
    solver = "saga" if l1 > 0 else "lbfgs"
    clf = LogisticRegression(alpha=1.0/Cpen, l1_ratio=l1, solver=solver,
                             max_iter=300 if l1 > 0 else 200, tol=1e-3)
    clf.fit(Xs, y)
    return clf, med, mu, sd

def surv_logistic(model, rows, feats, interact):
    clf, med, mu, sd = model
    X, *_ = design(rows, feats, interact, med, mu, sd)
    return predict_surv_logistic(clf, X)

def spline_dist(d):
    from scipy.interpolate import BSpline
    knots = np.array([-1, -1, -1, -1, -0.75, -0.5, -0.25, 0, 0, 0, 0], float)
    out = []
    dd = np.clip(d, -0.999999, 0)
    for j in range(len(knots) - 4):
        c = np.zeros(len(knots) - 4); c[j] = 1
        out.append(BSpline(knots, c, 3)(dd))
    return np.column_stack(out)

class SplineModel:
    pass

def fit_spline(rows_tr, extra_feats, Cpen, l1):
    base = spline_dist(rows_tr.swing_dist.values.astype(float))
    cols = [base]
    med = mu = sd = None
    if extra_feats:
        X, med, mu, sd = design(rows_tr, extra_feats, [])
        cols.append(X)
    Xall = np.hstack(cols)
    # standardise spline cols too
    smu, ssd = Xall.mean(0), Xall.std(0); ssd[ssd == 0] = 1
    Xall = (Xall - smu) / ssd
    Xs, y, _, _ = step_expand(rows_tr, Xall)
    solver = "saga" if l1 > 0 else "lbfgs"
    clf = LogisticRegression(alpha=1.0/Cpen, l1_ratio=l1, solver=solver,
                             max_iter=300 if l1 > 0 else 200, tol=1e-3)
    clf.fit(Xs, y)
    m = SplineModel(); m.clf, m.med, m.mu, m.sd = clf, med, mu, sd
    m.smu, m.ssd, m.extra = smu, ssd, extra_feats
    return m

def surv_spline(m, rows):
    cols = [spline_dist(rows.swing_dist.values.astype(float))]
    if m.extra:
        X, *_ = design(rows, m.extra, [], m.med, m.mu, m.sd); cols.append(X)
    Xall = (np.hstack(cols) - m.smu) / m.ssd
    return predict_surv_logistic(m.clf, Xall)

def fit_gbm(rows_tr, lr, leaves):
    X, med, mu, sd = design(rows_tr, MECH, [])
    steps = np.minimum(rows_tr["T"].values.astype(float), 20).astype(int)
    idx = np.repeat(np.arange(len(rows_tr)), steps)
    s = np.arange(steps.sum()) - np.repeat(np.cumsum(steps) - steps, steps) + 1
    y = ((rows_tr.event.values[idx] == 1) & (s == rows_tr["T"].values[idx])).astype(int)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=lr,
          max_leaf_nodes=leaves, l2_regularization=1.0, early_stopping=False,
          random_state=20261224)
    clf.fit(np.hstack([X[idx], s.reshape(-1, 1).astype(float)]), y)
    return clf, med, mu, sd

def surv_gbm(model, rows):
    clf, med, mu, sd = model
    X, *_ = design(rows, MECH, [], med, mu, sd)
    n = len(X); S = np.ones((n, 21))
    for s in range(1, 21):
        haz = clf.predict_proba(np.hstack([X, np.full((n, 1), float(s))]))[:, 1]
        S[:, s] = S[:, s - 1] * (1 - haz)
    return S[:, 1:]

def km_surv(rows_tr, n):
    T = rows_tr["T"].values.astype(float); ev = rows_tr.event.values.astype(int)
    S = np.ones(21)
    for h in range(1, 21):
        at = (T >= h).sum(); d = ((T == h) & (ev == 1)).sum()
        S[h] = S[h - 1] * (1 - d / at) if at else S[h - 1]
    return np.tile(S[1:], (n, 1))

def censor_G(rows_tr):
    T = rows_tr["T"].values.astype(float); ev = rows_tr.event.values.astype(int)
    G = np.ones(21)
    for h in range(1, 21):
        at = (T >= h).sum(); c = ((T == h) & (ev == 0)).sum()
        G[h] = G[h - 1] * (1 - c / at) if at else G[h - 1]
    return G  # G[h], h=0..20

def ibs_contrib(rows, S, G):
    T = rows["T"].values.astype(float); ev = rows.event.values.astype(int)
    out = np.zeros(len(rows))
    for h in range(1, 21):
        term = np.zeros(len(rows))
        m1 = (T <= h) & (ev == 1)
        term[m1] = (S[m1, h - 1] ** 2) / G[np.minimum(T[m1].astype(int), 20)]
        m2 = T > h
        term[m2] = ((1 - S[m2, h - 1]) ** 2) / G[h]
        out += term / 20.0
    return out

def uno_c(rows, risk, G_by_year, weights=None):
    """year-stratified Uno C; returns overall, per-year dict"""
    w = np.ones(len(rows)) if weights is None else weights
    T = rows["T"].values.astype(float); ev = rows.event.values.astype(int)
    yr = rows.year.values
    num = den = 0.0; per = {}
    for y in sorted(np.unique(yr)):
        m = yr == y
        Ty, ey, ry, wy = T[m], ev[m], risk[m], w[m]
        G = G_by_year[y]
        n_y = d_y = 0.0
        order = np.argsort(ry)
        for t in range(0, 20):
            ev_m = (ey == 1) & (Ty == t)
            if not ev_m.any(): continue
            comp = Ty > t
            if not comp.any(): continue
            comp_r = np.sort(ry[comp]); comp_w = wy[comp][np.argsort(ry[comp])]
            cw = np.concatenate([[0], np.cumsum(comp_w)])
            total_w = cw[-1]
            ri = ry[ev_m]
            lo = np.searchsorted(comp_r, ri, side="left")
            hi = np.searchsorted(comp_r, ri, side="right")
            conc = cw[lo] + 0.5 * (cw[hi] - cw[lo])
            wt = wy[ev_m] / (G[min(t, 20)] ** 2)
            n_y += float((wt * conc).sum()); d_y += float((wt * total_w).sum())
        per[int(y)] = n_y / d_y if d_y else np.nan
        num += n_y; den += d_y
    return num / den, per

def fold_masks(rows, sess):
    masks = {}
    for y in range(2017, 2027):
        jan1 = pd.Timestamp(y, 1, 1)
        pos = int(np.searchsorted(sess.values, np.datetime64(jan1)))
        embargo_start = sess[pos - 20]
        train = (rows.date < embargo_start) & \
                (rows.swing_end_date.isna() | (rows.swing_end_date < jan1))
        # NaT swing end = still open at sample end -> ends after jan1: purge
        train = (rows.date < embargo_start) & (rows.swing_end_date < jan1)
        test = rows.year == y
        jan1_in = pd.Timestamp(y - 1, 1, 1)
        pos_in = int(np.searchsorted(sess.values, np.datetime64(jan1_in)))
        emb_in = sess[pos_in - 20]
        inner_train = (rows.date < emb_in) & (rows.swing_end_date < jan1_in)
        inner_valid = rows.year == (y - 1)
        masks[y] = dict(train=train.values, test=test.values,
                        inner_train=inner_train.values, inner_valid=inner_valid.values)
    return masks

LOGISTIC_MODELS = {
    "AGE": (["swing_age"], []),
    "DIST": (["swing_dist"], []),
    "M": (MECH, []),
    "A": (A, []),
    "ABx": (A + B, B),
    "ACx": (A + C, C),
    "ABC": (A + B + C, []),
    "ABCx": (A + B + C, B + C),
    "MBCx": (MECH + B + C, B + C),
}
GRID = [(c, l) for c in (0.01, 0.1, 1.0) for l in (0.0, 0.5)]

def run_models(rows, sess, model_names):
    masks = fold_masks(rows, sess)
    test_idx = np.where(rows.year.values >= 2017)[0]
    preds = {}   # name -> S array aligned to test_idx
    G_by_year = {}
    chosen = {}
    for y in range(2017, 2027):
        tr = rows[masks[y]["train"]]; te_mask = masks[y]["test"]
        G_by_year[y] = censor_G(tr)
        print(f"fold {y}: train {len(tr)} test {te_mask.sum()}", flush=True)
    for name in model_names:
        t0 = time.time()
        S_all = np.zeros((len(test_idx), 20))
        chosen[name] = {}
        for y in range(2017, 2027):
            tr = rows[masks[y]["train"]]; te = rows[masks[y]["test"]]
            itr = rows[masks[y]["inner_train"]]; iva = rows[masks[y]["inner_valid"]]
            G_in = censor_G(itr)
            pos = np.where(rows.year.values[test_idx] == y)[0]
            if name == "KM":
                S_all[pos] = km_surv(tr, len(te)); continue
            if name == "M_flex":
                best = None
                for lr in (0.03, 0.1):
                    for leaves in (15, 31):
                        m = fit_gbm(itr, lr, leaves)
                        ibs = ibs_contrib(iva, surv_gbm(m, iva), G_in).mean()
                        if best is None or ibs < best[0]: best = (ibs, lr, leaves)
                chosen[name][y] = best[1:]
                S_all[pos] = surv_gbm(fit_gbm(tr, best[1], best[2]), te); continue
            if name in ("DIST_s", "M_s"):
                extra = [] if name == "DIST_s" else ["swing_age", "log_age"]
                best = None
                for cpen, l1 in GRID:
                    m = fit_spline(itr, extra, cpen, l1)
                    ibs = ibs_contrib(iva, surv_spline(m, iva), G_in).mean()
                    if best is None or ibs < best[0]: best = (ibs, cpen, l1)
                chosen[name][y] = best[1:]
                S_all[pos] = surv_spline(fit_spline(tr, extra, best[1], best[2]), te)
                continue
            feats, interact = LOGISTIC_MODELS[name]
            best = None
            for cpen, l1 in GRID:
                m = fit_logistic(itr, feats, interact, cpen, l1)
                ibs = ibs_contrib(iva, surv_logistic(m, iva, feats, interact), G_in).mean()
                if best is None or ibs < best[0]: best = (ibs, cpen, l1)
            chosen[name][y] = best[1:]
            S_all[pos] = surv_logistic(fit_logistic(tr, feats, interact, best[1], best[2]),
                                       te, feats, interact)
        preds[name] = S_all
        print(name, "done", round(time.time() - t0, 1), "s chosen", chosen[name], flush=True)
        np.save(WORK / f"pred_{name}.npy", S_all)
    json.dump({k: {str(y): list(map(float, v)) for y, v in d.items()}
               for k, d in chosen.items()}, open(WORK / "chosen.json", "w"), indent=1)
    return preds, G_by_year, test_idx

def score(rows, preds, G_by_year, test_idx):
    te = rows.iloc[test_idx].reset_index(drop=True)
    out = []
    per_year = {}
    for name, S in preds.items():
        risk = 1 - S[:, 19]
        c, per = uno_c(te, risk, G_by_year)
        ibs = np.average([ibs_contrib(te[te.year == y], S[te.year.values == y],
                                   G_by_year[y]).mean()
                       for y in range(2017, 2027)],
                      weights=[(te.year == y).sum() for y in range(2017, 2027)])
        out.append(dict(model=name, C=c, IBS=ibs))
        per_year[name] = per
        print(name, round(c, 4), round(ibs, 4), flush=True)
    return pd.DataFrame(out), per_year

# --- exact elastic-net hazard via L-BFGS-B split variables (validated vs saga IBS) ---
from scipy.optimize import minimize as _minimize
def _fit_hazard_exact(X, T, ev, alpha, l1_ratio):
    n, p = X.shape
    steps = np.minimum(T, 20).astype(int)
    mask = np.arange(1, 21)[None, :] <= steps[:, None]
    Y = np.zeros((n, 20))
    idx = np.where((ev == 1) & (T <= 20) & (T >= 1))[0]
    Y[idx, T[idx].astype(int) - 1] = 1.0
    def fg(z):
        w = z[:20+p] - z[20+p:2*(20+p)]; b0 = z[-1]
        eta = b0 + w[:20][None, :] + (X @ w[20:])[:, None]
        ll = np.sum(mask * (np.logaddexp(0, eta) - Y * eta))
        pen = alpha * ((1-l1_ratio)/2 * (w @ w) + l1_ratio * np.abs(w).sum())
        pr = 1/(1+np.exp(-eta)); r = (pr - Y) * mask
        g_w = np.concatenate([r.sum(0), X.T @ r.sum(1)]) \
            + alpha*(1-l1_ratio)*w + alpha*l1_ratio*np.sign(w)
        return ll + pen, np.concatenate([g_w, -g_w, [r.sum()]])
    z0 = np.zeros(2*(20+p)+1); z0[-1] = -2.0
    res = _minimize(fg, z0, jac=True, method="L-BFGS-B",
                    bounds=[(0, None)]*(2*(20+p)) + [(None, None)],
                    options=dict(maxiter=300, ftol=1e-10, gtol=1e-5))
    return res.x[:20+p] - res.x[20+p:2*(20+p)], res.x[-1]

class ExactLogistic:
    pass

def fit_logistic_exact(rows_tr, feats, interact, Cpen, l1):
    X, med, mu, sd = design(rows_tr, feats, interact)
    w, b0 = _fit_hazard_exact(X, rows_tr["T"].values.astype(float),
                              rows_tr.event.values.astype(int), 1.0/Cpen, l1)
    m = ExactLogistic(); m.w, m.b0, m.med, m.mu, m.sd = w, b0, med, mu, sd
    return m

def surv_logistic_exact(m, rows, feats, interact):
    X, *_ = design(rows, feats, interact, m.med, m.mu, m.sd)
    eta = m.b0 + m.w[:20][None, :] + (X @ m.w[20:])[:, None]
    return np.cumprod(1 - 1/(1+np.exp(-eta)), axis=1)

def fit_spline_exact(rows_tr, extra_feats, Cpen, l1):
    base = spline_dist(rows_tr.swing_dist.values.astype(float))
    cols = [base]; med = mu = sd = None
    if extra_feats:
        X, med, mu, sd = design(rows_tr, extra_feats, []); cols.append(X)
    Xall = np.hstack(cols)
    smu, ssd = Xall.mean(0), Xall.std(0); ssd[ssd == 0] = 1
    Xall = (Xall - smu) / ssd
    w, b0 = _fit_hazard_exact(Xall, rows_tr["T"].values.astype(float),
                              rows_tr.event.values.astype(int), 1.0/Cpen, l1)
    m = ExactLogistic(); m.w, m.b0, m.med, m.mu, m.sd = w, b0, med, mu, sd
    m.smu, m.ssd, m.extra = smu, ssd, extra_feats
    return m

def surv_spline_exact(m, rows):
    cols = [spline_dist(rows.swing_dist.values.astype(float))]
    if m.extra:
        X, *_ = design(rows, m.extra, [], m.med, m.mu, m.sd); cols.append(X)
    Xall = (np.hstack(cols) - m.smu) / m.ssd
    eta = m.b0 + m.w[:20][None, :] + (Xall @ m.w[20:])[:, None]
    return np.cumprod(1 - 1/(1+np.exp(-eta)), axis=1)

# modal hyperparameters from paper Table S1 (see SPEC); inner tuning only
# where flagged in run script, to keep compute feasible on 1.5 cores
FIXED_HP = {"AGE": (1.0, 0.0), "DIST": (1.0, 0.0), "M": (1.0, 0.0),
            "DIST_s": (0.01, 0.0), "M_s": (0.01, 0.0),
            "A": (0.01, 0.5), "ABx": (0.01, 0.5), "ACx": (0.01, 0.5),
            "ABC": (0.01, 0.5), "ABCx": (0.01, 0.5), "MBCx": (0.01, 0.5)}

def run_models_fixed(rows, sess, model_names):
    masks = fold_masks(rows, sess)
    test_idx = np.where(rows.year.values >= 2017)[0]
    G_by_year = {y: censor_G(rows[masks[y]["train"]]) for y in range(2017, 2027)}
    preds = {}
    for name in model_names:
        t0 = time.time(); S_all = np.zeros((len(test_idx), 20))
        for y in range(2017, 2027):
            tr = rows[masks[y]["train"]]; te = rows[masks[y]["test"]]
            pos = np.where(rows.year.values[test_idx] == y)[0]
            if name == "KM":
                S_all[pos] = km_surv(tr, len(te))
            elif name == "M_flex":
                S_all[pos] = surv_gbm(fit_gbm(tr, 0.03, 15), te)
            elif name in ("DIST_s", "M_s"):
                extra = [] if name == "DIST_s" else ["swing_age", "log_age"]
                cpen, l1 = FIXED_HP[name]
                S_all[pos] = surv_spline_exact(fit_spline_exact(tr, extra, cpen, l1), te)
            else:
                feats, interact = LOGISTIC_MODELS[name]
                cpen, l1 = FIXED_HP[name]
                S_all[pos] = surv_logistic_exact(
                    fit_logistic_exact(tr, feats, interact, cpen, l1), te, feats, interact)
            print(name, y, round(time.time()-t0, 1), flush=True)
        preds[name] = S_all
        np.save(WORK / f"pred_{name}.npy", S_all)
        print(name, "done", round(time.time()-t0, 1), flush=True)
    return preds, G_by_year, test_idx
