"""Scaled chart-image CNN for the CodedPapers analogue of Schmerling,
"Charting the Close" (SSRN 7755459), in pure NumPy (no torch/sklearn).

Paper architecture (as specified for this replication)
-------------------------------------------------------
Input: 10-day OHLC chart image, 32 rows x 30 cols, 1 channel.
Three blocks of: 5x3 conv (64 / 128 / 256 filters), batchnorm, leaky ReLU,
2x1 max-pool. Then a fully-connected layer with 50% dropout to 1 logit.
Adam lr 1e-4, batch 1024, class-balanced BCE; label = overnight return above
the daily cross-sectional median (label construction is the caller's job).

Two details are pinned down by the paper's parameter count, 647,425:
"same" conv padding (2 rows, 1 col) + 2x1 pooling three times takes
32x30 -> 4x30, so the FC layer sees 256*4*30 = 30,720 inputs and
  conv/BN/FC trainable params sum to exactly 647,425.  Any valid-padding
variant does not reproduce that count (and collapses the height).

Scaled model here: default filters (8, 16, 32) = 13,729 trainable params
(2.1% of the paper's).  The wider (16, 32, 64) = 46,657 was benchmarked
first and rejected on throughput: on this VM (4 vCPU, shared/throttled)
batch-512 fwd+bwd runs ~220 img/s at (8, 16, 32) vs ~130 img/s at
(16, 32, 64), i.e. 500k images x 3 epochs projects to ~113 min vs
~188 min -- neither meets a 30-min budget on this machine in pure NumPy;
see benchmark in test_cnn_synthetic.py.  filters=(4, 8, 16) (4,465
params, ~280 img/s, ~89 min) is available if runtime binds harder than
capacity.  predict_logit runs ~790 img/s.
Everything else -- kernel, padding, pooling, BN, dropout, loss -- is kept
identical to the paper so the analogue differs only in width.

Assumptions where the spec is silent (PyTorch defaults):
  * leaky ReLU slope 0.01;
  * batchnorm eps 1e-5, momentum 0.1, biased variance in training,
    unbiased variance folded into the running estimate;
  * dropout (inverted, p=0.5) on the flattened features feeding the FC;
  * class-balanced BCE implemented as per-sample weights
    w_i = 0.5 / prevalence(class_i) (mean weight 1), computed on the
    training labels in fit().  With a median-split label this is ~1 anyway.

Image encoding (make_images)
----------------------------
Each of the 10 days gets 3 pixel columns: open tick (left), low-high bar
(middle), close tick (right).  All OHLC prices in the window are min-max
scaled onto 32 rows: row 0 = window maximum price, row 31 = window
minimum, row(p) = round((pmax - p) / (pmax - pmin) * 31) (np.rint,
ties-to-even), clipped to [0, 31].  A flat window (pmax == pmin) puts
every tick/bar on row 16.  The bar fills every row from row(high) to
row(low) inclusive.  Background is 0.  Pixel brightness is
    v = 0.4 + 0.6 * min(|r| / 0.05, 1)
with r = overnight gap (open_t / close_{t-1} - 1) for the open tick,
close-to-close return (close_t / close_{t-1} - 1) for the bar, and
intraday return (close_t / open_t - 1) for the close tick.

The first drawn day needs the previous close for its open-tick and bar
brightness.  Supply it either by passing 11 days (the first day is used
only for that previous close; it is not drawn and not in the min/max) or
via prev_close=.  If neither is given, day-0 gap/close-to-close returns
are taken as 0 (brightness 0.4) -- documented here because it silently
changes 2 of the 30 columns; prefer passing the extra day.

Public API
----------
make_images(ohlc_windows, prev_close=None) -> float32 (N, 32, 30)
    ohlc_windows: (N, 10, 4) or (N, 11, 4), columns [open, high, low, close].
SmallCNN(filters=(...), seed=0, dropout_p=0.5, ...)
    .fit(X, y, Xval=None, yval=None, epochs=..., batch=512, lr=1e-4,
         seed=None, log=True, patience=3, grad_clip=None) -> self
        X: (N, 32, 30) float images (float16 ok; converted per batch),
        y: (N,) 0/1.  Early stopping on validation loss (best weights,
        incl. BN running stats, restored at the end).  log=True prints
        timestamped epoch lines; log=<callable> receives each epoch dict.
        History in .history_, .best_epoch_, .best_val_loss_.
    .predict_logit(X) -> (N,) float64 logits (eval mode, chunked)
    .predict_proba(X) -> (N,)
    .count_parameters() -> int ; .summary() -> dict
auc_score(y, score) -> float   (rank/Mann-Whitney, ties handled)

Implementation notes: NHWC layout, im2col + BLAS GEMM per conv, internal
chunking over the batch (chunk=32, tuned on this VM) to bound the im2col
matrices and keep them cache-resident; cols are recomputed in the backward
pass from cached block inputs rather than stored.  float32
throughout training.  dtype=np.float64 is supported for gradient checks.
"""

from __future__ import annotations

import time
from datetime import datetime

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

__all__ = ["make_images", "SmallCNN", "auc_score", "PAPER_FILTERS",
           "PAPER_PARAMS", "param_count"]

IMG_H, IMG_W, N_DAYS = 32, 30, 10
PAPER_FILTERS = (64, 128, 256)
PAPER_PARAMS = 647_425


def param_count(filters) -> int:
    """Trainable parameters (conv weights+biases, BN gamma+beta, FC)."""
    f1, f2, f3 = filters
    total = 0
    cin = 1
    for f in filters:
        total += 15 * cin * f + f      # conv weight + bias
        total += 2 * f                 # BN gamma + beta
        cin = f
    total += f3 * 4 * IMG_W + 1        # FC: 4 rows survive 3x (2x1 pool)
    return total


assert param_count(PAPER_FILTERS) == PAPER_PARAMS


# --------------------------------------------------------------------------
# Image encoding
# --------------------------------------------------------------------------

def make_images(ohlc_windows, prev_close=None, chunk=32768):
    """Encode 10-day OHLC windows as 32x30 chart images (see module doc).

    Parameters
    ----------
    ohlc_windows : array_like, shape (N, 10, 4) or (N, 11, 4)
        Columns [open, high, low, close].  With 11 days, day 0 supplies
        only the previous close for the first drawn day's brightness.
    prev_close : array_like, shape (N,), optional
        Previous close for (N, 10, 4) input.  Ignored for 11-day input.

    Returns float32 array (N, 32, 30), values in {0} U [0.4, 1.0].
    """
    w = np.asarray(ohlc_windows, dtype=np.float64)
    if w.ndim != 3 or w.shape[2] != 4 or w.shape[1] not in (10, 11):
        raise ValueError(
            f"ohlc_windows must be (N, 10, 4) or (N, 11, 4), got {w.shape}")
    n = w.shape[0]
    if w.shape[1] == 11:
        prev = w[:, 0, 3].copy()
        w = w[:, 1:, :]
    elif prev_close is not None:
        prev = np.asarray(prev_close, dtype=np.float64).reshape(n)
    else:
        prev = None
    if not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("OHLC prices must be finite and positive")
    if prev is not None and (not np.all(np.isfinite(prev)) or np.any(prev <= 0)):
        raise ValueError("prev_close must be finite and positive")

    images = np.zeros((n, IMG_H, IMG_W), dtype=np.float32)
    rows = np.arange(IMG_H)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        o, h, lo, c = (w[s:e, :, k] for k in range(4))     # each (m, 10)
        pmax = w[s:e].max(axis=(1, 2))                     # (m,)
        pmin = w[s:e].min(axis=(1, 2))
        span = pmax - pmin

        def row_of(p):
            # row 0 = max price; flat window -> row 16
            frac = np.where(span[:, None] > 0,
                            (pmax[:, None] - p) / np.where(span[:, None] > 0,
                                                           span[:, None], 1.0),
                            16.0 / 31.0)
            return np.clip(np.rint(frac * 31.0), 0, 31).astype(np.int64)

        r_open, r_high, r_low, r_close = row_of(o), row_of(h), row_of(lo), row_of(c)

        prev_c = np.empty_like(c)
        prev_c[:, 1:] = c[:, :-1]
        prev_c[:, 0] = prev[s:e] if prev is not None else c[:, 0]  # r=0 fallback

        def bright(r):
            return (0.4 + 0.6 * np.minimum(np.abs(r) / 0.05, 1.0)).astype(np.float32)

        v_open = bright(o / prev_c - 1.0)
        v_bar = bright(c / prev_c - 1.0)
        v_close = bright(c / o - 1.0)

        img = images[s:e]
        # bars: middle column of each day, rows row(high)..row(low)
        bar_mask = ((rows[None, None, :] >= r_high[:, :, None])
                    & (rows[None, None, :] <= r_low[:, :, None]))  # (m,10,32)
        img[:, :, 1::3] = np.where(bar_mask.transpose(0, 2, 1),
                                   v_bar[:, None, :], 0.0)
        # ticks
        m_idx = np.arange(e - s)[:, None]
        day = np.arange(N_DAYS)[None, :]
        img[m_idx, r_open, 3 * day] = v_open
        img[m_idx, r_close, 3 * day + 2] = v_close
    return images


def auc_score(y, score) -> float:
    """ROC AUC via Mann-Whitney ranks (average ranks for ties)."""
    y = np.asarray(y).astype(np.float64).ravel()
    score = np.asarray(score, dtype=np.float64).ravel()
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=np.float64)
    sorted_score = score[order]
    # average ranks within tie groups
    i = 0
    r = np.empty(len(score), dtype=np.float64)
    while i < len(score):
        j = i
        while j + 1 < len(score) and sorted_score[j + 1] == sorted_score[i]:
            j += 1
        r[i:j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    ranks[order] = r
    return float((ranks[y > 0.5].sum() - n_pos * (n_pos + 1) / 2.0)
                 / (n_pos * n_neg))


# --------------------------------------------------------------------------
# CNN
# --------------------------------------------------------------------------

class SmallCNN:
    """Paper CNN scaled to `filters` (default set from CPU benchmark).

    Layout NHWC internally; inputs are (N, 32, 30).  Conv weights are
    stored as GEMM matrices W of shape (5*3*Cin, Cout), tap-major
    (row index = (kh*3 + kw)*Cin + cin), which is what im2col produces.
    """

    # Default filters: see benchmark note in test_cnn_synthetic.py.
    DEFAULT_FILTERS = (8, 16, 32)

    def __init__(self, filters=None, seed=0, dropout_p=0.5,
                 leaky_slope=0.01, bn_momentum=0.1, bn_eps=1e-5,
                 dtype=np.float32, chunk=32):
        self.filters = tuple(filters) if filters is not None else self.DEFAULT_FILTERS
        if len(self.filters) != 3:
            raise ValueError("filters must be a 3-tuple")
        self.seed = seed
        self.dropout_p = float(dropout_p)
        self.alpha = float(leaky_slope)
        self.bn_momentum = float(bn_momentum)
        self.bn_eps = float(bn_eps)
        self.dtype = np.dtype(dtype)
        self.chunk = int(chunk)
        rng = np.random.default_rng(seed)
        dt = self.dtype

        def he(fan_in, shape):
            std = np.sqrt(2.0 / ((1.0 + self.alpha ** 2) * fan_in))
            return (rng.standard_normal(shape) * std).astype(dt)

        f1, f2, f3 = self.filters
        self.params = {
            "W1": he(15 * 1, (15 * 1, f1)),   "b1": np.zeros(f1, dt),
            "g1": np.ones(f1, dt),            "be1": np.zeros(f1, dt),
            "W2": he(15 * f1, (15 * f1, f2)), "b2": np.zeros(f2, dt),
            "g2": np.ones(f2, dt),            "be2": np.zeros(f2, dt),
            "W3": he(15 * f2, (15 * f2, f3)), "b3": np.zeros(f3, dt),
            "g3": np.ones(f3, dt),            "be3": np.zeros(f3, dt),
            "Wfc": he(f3 * 4 * IMG_W, (f3 * 4 * IMG_W, 1)),
            "bfc": np.zeros(1, dt),
        }
        self.running = {}
        for i, f in enumerate(self.filters, 1):
            self.running[f"rm{i}"] = np.zeros(f, dt)
            self.running[f"rv{i}"] = np.ones(f, dt)
        self._adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_t = 0
        self._ones = {}
        self.history_ = []
        self.best_epoch_ = None
        self.best_val_loss_ = None

    # -- introspection -----------------------------------------------------
    def count_parameters(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def summary(self) -> dict:
        return {
            "filters": self.filters,
            "params": self.count_parameters(),
            "paper_filters": PAPER_FILTERS,
            "paper_params": PAPER_PARAMS,
            "param_ratio_vs_paper": self.count_parameters() / PAPER_PARAMS,
            "dropout_p": self.dropout_p,
            "leaky_slope": self.alpha,
        }

    def _snapshot(self):
        return ({k: v.copy() for k, v in self.params.items()},
                {k: v.copy() for k, v in self.running.items()})

    def _restore(self, snap):
        self.params = {k: v.copy() for k, v in snap[0].items()}
        self.running = {k: v.copy() for k, v in snap[1].items()}

    # -- conv primitives ---------------------------------------------------
    @staticmethod
    def _im2col(x):
        """x (n,H,W,C) -> col (n*H*W, 5*3*C), tap-major, same padding."""
        n, h, w, c = x.shape
        xp = np.pad(x, ((0, 0), (2, 2), (1, 1), (0, 0)))
        win = sliding_window_view(xp, (5, 3), axis=(1, 2))  # (n,H,W,C,5,3)
        return win.transpose(0, 1, 2, 4, 5, 3).reshape(n * h * w, 15 * c)

    def _conv_fwd(self, x, W, b):
        n, h, w, _ = x.shape
        cout = W.shape[1]
        y = np.empty((n, h, w, cout), dtype=self.dtype)
        for s in range(0, n, self.chunk):
            e = min(n, s + self.chunk)
            col = self._im2col(x[s:e])
            y[s:e] = (col @ W + b).reshape(e - s, h, w, cout)
        return y

    def _conv_bwd(self, dy, x, W):
        # cols recomputed chunkwise from the cached block input x:
        # cheaper than storing/reading ~0.5 MB of col per image.
        n, h, w, c = x.shape
        cout = W.shape[1]
        dx = np.empty((n, h, w, c), dtype=self.dtype)
        dW = np.zeros_like(W)
        db = self._col_sums(dy)
        for s in range(0, n, self.chunk):
            e = min(n, s + self.chunk)
            dy2 = dy[s:e].reshape(-1, cout)
            col = self._im2col(x[s:e])
            dW += col.T @ dy2
            # dcol^T = W @ dy^T is the fast GEMM orientation here;
            # its (kh, kw, cin, n, h, w) layout transposes to tap blocks
            dct = W @ dy2.T
            d = np.ascontiguousarray(
                dct.reshape(5, 3, c, e - s, h, w).transpose(0, 1, 3, 4, 5, 2))
            dxp = np.zeros((e - s, h + 4, w + 2, c), dtype=self.dtype)
            for i in range(5):
                for j in range(3):
                    dxp[:, i:i + h, j:j + w, :] += d[i, j]
            dx[s:e] = dxp[:, 2:-2, 1:-1, :]
        return dx, dW, db

    def _col_sums(self, a):
        """Sum over all but the last (channel) axis, via GEMV (fast)."""
        a2 = a.reshape(-1, a.shape[-1])
        ones = self._ones.get(a2.shape[0])
        if ones is None:
            ones = np.ones(a2.shape[0], dtype=self.dtype)
            self._ones[a2.shape[0]] = ones
        return ones @ a2

    # -- forward / backward -------------------------------------------------
    def _forward(self, x, training, rng=None, update_running=True):
        """x (N,32,30,1) NHWC. Returns (logit (N,), cache or None)."""
        cache = [] if training else None
        h = x
        for i in (1, 2, 3):
            W, b = self.params[f"W{i}"], self.params[f"b{i}"]
            gamma, beta = self.params[f"g{i}"], self.params[f"be{i}"]
            block_in = h
            y = self._conv_fwd(h, W, b)
            if training:
                m = y.shape[0] * y.shape[1] * y.shape[2]
                mu = self._col_sums(y) / m
                y2 = y.reshape(-1, y.shape[-1])
                var = np.einsum("ij,ij->j", y2, y2) / m - mu * mu
                np.maximum(var, 0.0, out=var)
                inv = (1.0 / np.sqrt(var + self.bn_eps)).astype(self.dtype)
                xhat = y - mu
                xhat *= inv
                np.multiply(xhat, gamma, out=y)   # reuse conv buffer
                y += beta
                if update_running:
                    mom = self.bn_momentum
                    self.running[f"rm{i}"] = ((1 - mom) * self.running[f"rm{i}"]
                                               + mom * mu).astype(self.dtype)
                    self.running[f"rv{i}"] = (
                        (1 - mom) * self.running[f"rv{i}"]
                        + mom * var * (m / (m - 1.0))).astype(self.dtype)
            else:
                inv = 1.0 / np.sqrt(self.running[f"rv{i}"] + self.bn_eps)
                scale = (gamma * inv).astype(self.dtype)
                y *= scale
                y += (beta - self.running[f"rm{i}"] * scale).astype(self.dtype)
                xhat = None
            # leaky ReLU: max(y, alpha*y); mask kept for backward.
            # (boolean-index scaling is ~30x slower than this in NumPy)
            pos = y > 0 if training else None
            np.maximum(y, y * self.alpha, out=y)
            # 2x1 max-pool
            top, bot = y[:, 0::2], y[:, 1::2]
            top_wins = top >= bot if training else None
            pooled = np.maximum(top, bot)
            if training:
                cache.append(dict(block_in=block_in, xhat=xhat, inv=inv,
                                  pos=pos, top_wins=top_wins))
            h = pooled
        flat = h.reshape(h.shape[0], -1)
        drop_mask = None
        if training and self.dropout_p > 0:
            keep = 1.0 - self.dropout_p
            drop_mask = ((rng.random(flat.shape, dtype=self.dtype) < keep)
                         .astype(self.dtype) / keep)
            flat_d = flat * drop_mask
        else:
            flat_d = flat
        logit = (flat_d @ self.params["Wfc"] + self.params["bfc"]).ravel()
        if training:
            cache.append(dict(flat_d=flat_d, drop_mask=drop_mask,
                              pooled_shape=h.shape))
        return logit, cache

    def _backward(self, dlogit, cache):
        grads = {}
        fc = cache[-1]
        flat_d, drop_mask = fc["flat_d"], fc["drop_mask"]
        grads["Wfc"] = flat_d.T @ dlogit[:, None]
        grads["bfc"] = np.array([dlogit.sum()], dtype=self.dtype)
        dflat = dlogit[:, None] @ self.params["Wfc"].T
        if drop_mask is not None:
            dflat = dflat * drop_mask
        dh = dflat.reshape(fc["pooled_shape"])
        for i in (3, 2, 1):
            blk = cache[i - 1]
            # pool backward
            dy = np.empty(blk["pos"].shape, dtype=self.dtype)
            np.multiply(dh, blk["top_wins"], out=dy[:, 0::2])
            np.multiply(dh, ~blk["top_wins"], out=dy[:, 1::2])
            # leaky backward: dy * (pos ? 1 : alpha), without fancy indexing
            tmp = dy * blk["pos"]
            dy *= self.alpha
            tmp *= (1.0 - self.alpha)
            dy += tmp
            # BN backward (dy mutated in place into dxhat -> dconv_out;
            # xhat buffer reused once its reductions are taken)
            xhat, inv = blk["xhat"], blk["inv"]
            dy2 = dy.reshape(-1, dy.shape[-1])
            xh2 = xhat.reshape(-1, xhat.shape[-1])
            grads[f"be{i}"] = self._col_sums(dy)
            grads[f"g{i}"] = np.einsum("ij,ij->j", dy2, xh2)
            dy *= self.params[f"g{i}"]                       # dxhat
            m = dy2.shape[0]
            s1 = self._col_sums(dy)
            s2 = np.einsum("ij,ij->j", dy2, xh2)
            dy *= m
            dy -= s1
            xhat *= s2
            dy -= xhat
            dy *= (inv / m).astype(self.dtype)               # d conv output
            dx, dW, db = self._conv_bwd(dy, blk["block_in"],
                                        self.params[f"W{i}"])
            grads[f"W{i}"], grads[f"b{i}"] = dW, db
            dh = dx
        return grads

    def _loss_and_grads(self, x, y, sample_weight, rng,
                        update_running=True):
        logit, cache = self._forward(x, training=True, rng=rng,
                                     update_running=update_running)
        loss, dlogit = self._bce(logit, y, sample_weight)
        grads = self._backward(dlogit.astype(self.dtype), cache)
        return loss, grads, logit

    @staticmethod
    def _bce(logit, y, sample_weight):
        """Weighted mean BCE from logits; returns (loss, dlogit)."""
        logit = logit.astype(np.float64)
        y = y.astype(np.float64)
        w = sample_weight.astype(np.float64)
        per = np.logaddexp(0.0, logit) - y * logit
        loss = float(np.mean(w * per))
        p = 1.0 / (1.0 + np.exp(-logit))
        dlogit = w * (p - y) / len(y)
        return loss, dlogit

    def _adam_step(self, grads, lr):
        self._adam_t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - b1 ** self._adam_t
        bc2 = 1.0 - b2 ** self._adam_t
        for k, p in self.params.items():
            g = grads[k].astype(self.dtype, copy=False)
            m, v = self._adam_m[k], self._adam_v[k]
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * (g * g)
            step = (lr / bc1) * m / (np.sqrt(v / bc2) + eps)
            p -= step.astype(self.dtype, copy=False)

    # -- data plumbing -------------------------------------------------------
    def _batch_x(self, X, idx):
        xb = np.asarray(X)[idx]
        if xb.ndim == 3:
            xb = xb[..., None]
        return xb.astype(self.dtype, copy=False)

    @staticmethod
    def _check_X(X):
        X = np.asarray(X)
        if X.ndim == 4 and X.shape[3] == 1:
            X = X[..., 0]
        if X.ndim != 3 or X.shape[1:] != (IMG_H, IMG_W):
            raise ValueError(f"X must be (N, {IMG_H}, {IMG_W}), got {X.shape}")
        return X

    # -- public training / inference -----------------------------------------
    def fit(self, X, y, Xval=None, yval=None, epochs=10, batch=512,
            lr=1e-4, seed=None, log=True, patience=3, grad_clip=None):
        """Train with Adam + class-balanced BCE; early stop on val loss.

        seed controls shuffling/dropout (weight init seed is in __init__).
        log: True -> timestamped prints; callable -> called with epoch dict;
        False/None -> silent.  Best-validation weights are restored.
        """
        X = self._check_X(X)
        y = np.asarray(y, dtype=np.float64).ravel()
        n = len(y)
        if len(X) != n:
            raise ValueError("X and y length mismatch")
        has_val = Xval is not None and yval is not None
        if has_val:
            Xval = self._check_X(Xval)
            yval = np.asarray(yval, dtype=np.float64).ravel()
        # class-balanced weights (mean 1)
        prev = y.mean()
        if prev <= 0 or prev >= 1:
            raise ValueError("y must contain both classes")
        w_pos, w_neg = 0.5 / prev, 0.5 / (1.0 - prev)
        sample_w = np.where(y > 0.5, w_pos, w_neg)
        rng = np.random.default_rng(self.seed if seed is None else seed)
        self._ones = {}
        self.history_ = []
        best_loss, best_snap, bad_epochs = np.inf, None, 0
        self.best_epoch_, self.best_val_loss_ = None, None

        def emit(rec):
            self.history_.append(rec)
            if callable(log):
                log(rec)
            elif log:
                msg = (f"[{datetime.now().isoformat(timespec='seconds')}] "
                       f"epoch {rec['epoch']}/{epochs} "
                       f"train_loss={rec['train_loss']:.4f}")
                if "val_loss" in rec:
                    msg += (f" val_loss={rec['val_loss']:.4f} "
                            f"val_auc={rec['val_auc']:.4f}")
                msg += f" ({rec['seconds']:.1f}s)"
                print(msg, flush=True)

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            order = rng.permutation(n)
            loss_sum, seen = 0.0, 0
            for s in range(0, n, batch):
                idx = order[s:s + batch]
                if len(idx) < 2:
                    continue  # BN needs >1 sample; drop a lone remainder
                xb = self._batch_x(X, idx)
                loss, grads, _ = self._loss_and_grads(
                    xb, y[idx], sample_w[idx], rng)
                if grad_clip is not None:
                    norm = np.sqrt(sum(float((g.astype(np.float64) ** 2).sum())
                                       for g in grads.values()))
                    if norm > grad_clip:
                        scale = grad_clip / norm
                        grads = {k: g * scale for k, g in grads.items()}
                self._adam_step(grads, lr)
                loss_sum += loss * len(idx)
                seen += len(idx)
            rec = dict(epoch=epoch, train_loss=loss_sum / max(seen, 1),
                       seconds=time.time() - t0)
            if has_val:
                vlogit = self.predict_logit(Xval)
                vw = np.where(yval > 0.5, w_pos, w_neg)
                rec["val_loss"], _ = self._bce(vlogit, yval, vw)
                rec["val_auc"] = auc_score(yval, vlogit)
                if rec["val_loss"] < best_loss:
                    best_loss = rec["val_loss"]
                    best_snap = self._snapshot()
                    self.best_epoch_ = epoch
                    self.best_val_loss_ = best_loss
                    bad_epochs = 0
                else:
                    bad_epochs += 1
            emit(rec)
            if has_val and patience is not None and bad_epochs >= patience:
                if log and not callable(log):
                    print(f"[{datetime.now().isoformat(timespec='seconds')}] "
                          f"early stop: no val improvement for {patience} "
                          f"epochs; restoring epoch {self.best_epoch_}",
                          flush=True)
                break
        if has_val and best_snap is not None:
            self._restore(best_snap)
        return self

    def predict_logit(self, X, chunk=1024):
        X = self._check_X(X)
        out = np.empty(len(X), dtype=np.float64)
        for s in range(0, len(X), chunk):
            e = min(len(X), s + chunk)
            xb = X[s:e][..., None].astype(self.dtype, copy=False)
            logit, _ = self._forward(xb, training=False)
            out[s:e] = logit
        return out

    def predict_proba(self, X, chunk=1024):
        logit = self.predict_logit(X, chunk=chunk)
        return 1.0 / (1.0 + np.exp(-logit))
