"""Trading / exit test engine for the Vietnam trend-reversal replication
(Luu & Pham Ngo, SSRN 7760838, paper section 4.10 and Table 11).

Independent implementation from the paper text. Author seeds
(vn30_changes.csv, bank_spells.csv, price_limit_schedule.csv,
tick_size_schedule.csv, settlement_cycle.csv) are read as *data* only.
Price-limit bands follow the same construction as scripts/build_rows.py
(limit_features), with one documented deviation: the venue of a bank on a
given day is taken from its bank spell (and VN30 members are HSX), whereas
build_rows.py only repairs PATCH rows and otherwise trusts the CafeF bulk
file label -- which mislabels e.g. LPB's UPCoM days as HSX. See
``venue_mode`` below; ``venue_mode="panel"`` reproduces build_rows.py.

Strategies (long-only, at most one position per stock)
-------------------------------------------------------
model : buy at the open after an up-swing is confirmed; sell at the open
        after the first day the supplied 5-session reversal probability
        exceeds tau, or after the down-reversal is confirmed, first wins.
mech  : same rule with mechanical (M) probabilities.
dc    : same entry; sell at the open after the down-reversal is confirmed.
bh    : hold every stock while it is in the universe (state-based target).

Construction decisions (paper under-specifies; defaults chosen here)
--------------------------------------------------------------------
Calendar      HOSE sessions = local_block.parquet dates union weekday dates
              present in rows.parquet. The union repairs 7 real sessions
              missing from local_block (2018-01-23/24, 2023-01-06..12,
              bulk-archive gaps) and excludes 2023-08-26 (Saturday, HNX
              only). Portfolio returns are forward open-to-open (or
              close-to-close in the close variant): r_i is earned from
              execution price of session i to that of session i+1 and is
              dated i. The final session therefore has no return.
Universe      Point-in-time union of VN30 spells (effective add date to the
              day before effective removal) and bank spells (first to last
              trade date inclusive, so venue-move gaps are out of the
              universe). Denominator each day = that day's universe count,
              including unpriced / <250-session-history members; each slot
              earns the stock return when held, zero otherwise.
Entry         Signal = up-swing confirmation date (swings.parquet, plus
              rows with swing_age_conf == 0 to catch the still-open final
              swing, which swings.parquet omits). Order is placed for the
              next session's open and retried at each subsequent open until
              filled, cancelled if the stock leaves the universe or the
              down-reversal is confirmed first. The stock must be in the
              universe on the execution day (not necessarily on the
              confirmation day). No 250-session history filter is applied
              to entry (``entry_source="row"`` imposes it, via rows).
Exit          Down-reversal confirmation and/or probability > tau on a
              row dated t generate a sell order for session t+1's open,
              retried until filled. Probability exits use up-swing rows
              only. A pending sell is not cancelled by a later up-swing
              confirmation (the position is still being exited; no
              re-entry signal is taken while a sell is pending).
Universe exit A held stock that leaves the universe gets a forced sell
              order at the first non-universe session's open, retried until
              filled (delisting / venue-move gap: retries continue, the
              slot keeps earning the stock return over the current
              universe denominator while the sell is pending). BH is the
              same rule state-based: target position = universe membership
              every day, so a venue-mover whose sell fills only after it
              re-enters is bought again (a transition-only rule would
              strand it empty forever).
Settlement    Shares bought at session b cannot be sold before session
              b + cycle, cycle = 3 for buys up to 2015-12-31, 2 from
              2016-01-04 (test period: all T+2, earliest sell open b+2).
              ``settlement_strict=True`` uses b + cycle + 1 for T+2 (shares
              arrive on the afternoon of b+2, so the first sellable open
              is b+3); the paper does not say which convention it used.
Fills         Buy does not fill if raw execution price >= ceiling, sell
              does not fill if raw execution price <= floor; unfilled
              orders retry at the next session. Bands: reference =
              previous priced adjusted close / today's adjustment factor
              (prev close, divided by the corporate-action ratio on
              ex-dates); HSX +-5% to 2013-01-14 then +-7%, HNX +-7% then
              +-10%, UPCoM and pre-2013-07-30 HNX reference is a VWAP that
              cannot be reconstructed, so the limit is *unknown*: the
              order is assumed to fill and flagged. ``known_only=True``
              forbids trading on unknown-limit days (the Table 11
              sensitivity; for a UPCoM bank this means never trading it
              while it is on UPCoM). Ceiling rounded down / floor up to
              the tick in force. Resumption bands (20/30/40%) are not
              modelled, matching build_rows.py. Missing execution price
              (halt / no raw price): order does not fill, retry. Zero
              volume with a printed price: fill assumed.
Returns       Adjusted execution prices (corporate actions incl. cash
              dividends as adjusted by CafeF); raw prices only for fill
              checks. Missing adjusted prices are forward-filled for
              return marking only (a halted held stock earns 0 while
              halted and the cumulative move on resumption); orders still
              require a real price that day.
Costs         Main round trip 0.40% = buy 0.15% + sell 0.25% (0.15%
              brokerage + 0.10% sales tax) of the slot, deducted from the
              slot return on the trade session. Sensitivity round trips
              (0.20% / 0.80%) scale the two sides proportionally
              (buy = rt*0.15/0.40, sell = rt*0.25/0.40); scaling brokerage
              only instead changes Sharpe by <0.001 in validation.
Annual reset  ``annual_reset="sell_first_open"`` (default for the three
              exit strategies): positions are sold at the first open of
              each calendar year and pending buys cancelled, i.e. each
              test year is simulated starting flat, as a per-year
              walk-forward harness would. This is *inferred*, not stated
              in the paper: it moves DC from Sharpe 0.65 (continuous) to
              0.55, against the paper's 0.53, and matches the paper's
              drawdown and cost-sensitivity columns closely, while the
              continuous version matches none of them. BH defaults to
              continuous (``annual_reset="none"``); resetting BH too is
              available and reported in validation. ``annual_reset=
              "drop"`` clears positions at the year boundary with no sell
              cost. Set ``annual_reset="none"`` for a fully continuous
              simulation.
Floor variant ``floor_block="exec_close"``: a sell does not fill on a day
              whose raw close is at the floor (Table 11 col. 9, "a sell at
              a close on the floor never fills"; interpretation inferred --
              blocking on the *previous* close at the floor moves Sharpe
              the wrong way in validation).
Metrics       Annualised return = mean daily return * 252 (the paper's
              BH 13.9% is far closer to mean*252 than to geometric);
              geometric annualised return is reported alongside. Sharpe =
              mean/std * sqrt(252), rf = 0. Max drawdown on cumulative
              wealth. Turnover = traded slot-weight per year: sum over
              trades of 1/N_trade_day, divided by years (one-way, so a
              round trip in one slot counts 2/N); half of that is also
              reported. n trades counts filled buys + sells in window.

Interface
---------
    data = load_data()                       # matrices + calendar + signals
    probs = probs_from_survival(pred_M, test_idx, data.rows)   # len(rows)
    res = run_strategy(data, "mech", probs=probs, tau={2017: 0.40, ...})
    res.returns          # pd.Series of daily portfolio returns
    res.trades           # DataFrame of filled trades
    res.metrics          # dict
    sched, table = choose_tau_prior_year(data, probs, years=range(2018, 2027))
    paired_block_bootstrap(res_model.returns, res_dc.returns)
    psr(res.returns), dsr(res.returns, n_trials=16, var_sr_trials=...)

``probs`` may be: an array aligned to data.rows (5-session reversal
probabilities, NaN where unavailable), a dict {name: such array} is NOT
accepted (pass one strategy at a time), a [n_sessions x n_tickers] matrix,
or a dict {(ticker, date): prob}. ``tau`` may be a float, a dict
{year: tau}, a pd.Series indexed by year, or a callable year -> tau.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

WORK = Path(os.environ.get("VN_WORK",
                 Path(__file__).resolve().parent.parent / "work"))
WORK.mkdir(parents=True, exist_ok=True)
SEEDS = WORK / "data/author_repo/dbt/seeds"
SAMPLE_END = pd.Timestamp("2026-11-20")
TAU_GRID = np.round(np.arange(0.25, 0.60 + 1e-9, 0.05), 2)


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
@dataclass
class TradingData:
    cal: pd.DatetimeIndex          # HOSE sessions
    tickers: list                  # universe tickers ever (in calendar range)
    universe: np.ndarray           # [sess, tick] bool
    open_adj: np.ndarray
    close_adj: np.ndarray
    open_raw: np.ndarray
    close_raw: np.ndarray
    volume: np.ndarray
    ceiling: np.ndarray            # raw-price band, NaN if unknown
    floor: np.ndarray
    limit_known: np.ndarray        # bool
    up_conf: np.ndarray            # bool, up-swing confirmed at close of sess
    down_conf: np.ndarray
    row_up_conf: np.ndarray        # entry signal restricted to rows
    row_down_conf: np.ndarray
    rows: pd.DataFrame             # landmark rows (prob alignment)
    row_sess: np.ndarray           # session index per row (-1 if none)
    row_tick: np.ndarray           # ticker index per row
    load_seconds: float = 0.0

    @property
    def sess_index(self):
        return {d: i for i, d in enumerate(self.cal)}

    def prob_matrix(self, probs) -> np.ndarray:
        """Convert any accepted probs format to [sess, tick] (up rows only
        are applied at run time; NaN = no signal)."""
        n, m = self.universe.shape
        out = np.full((n, m), np.nan)
        if probs is None:
            return out
        if isinstance(probs, dict):
            tidx = {t: i for i, t in enumerate(self.tickers)}
            sidx = self.sess_index
            for (t, d), p in probs.items():
                d = pd.Timestamp(d)
                if t in tidx and d in sidx:
                    out[sidx[d], tidx[t]] = p
            return out
        a = np.asarray(probs, dtype=float)
        if a.ndim == 2 and a.shape == (n, m):
            return a.copy()
        if a.ndim == 1 and len(a) == len(self.rows):
            ok = (self.row_sess >= 0) & (self.row_tick >= 0) & np.isfinite(a)
            # only up-swing rows can trigger an exit of a long position
            ok &= self.rows.swing_dir.values == 1
            out[self.row_sess[ok], self.row_tick[ok]] = a[ok]
            return out
        raise ValueError(
            f"probs shape {a.shape} not aligned to rows ({len(self.rows)},) "
            f"or sessions x tickers {(n, m)}")


def _universe_intervals(seeds: Path):
    """VN30 + bank spells, same construction as build_rows.universe()."""
    vn30 = pd.read_csv(seeds / "vn30_changes.csv", parse_dates=["effective_date"])
    banks = pd.read_csv(seeds / "bank_spells.csv",
                        parse_dates=["first_trade_date", "last_trade_date"])
    intervals, open_since = [], {}
    for _, r in vn30.sort_values("effective_date").iterrows():
        if r.action in ("initial", "add", "added"):
            open_since[r.ticker] = r.effective_date
        elif r.action in ("remove", "removed"):
            intervals.append((r.ticker, open_since.pop(r.ticker),
                              r.effective_date, "vn30"))
        else:
            raise ValueError(r.action)
    for t, s in open_since.items():
        intervals.append((t, s, SAMPLE_END + pd.Timedelta(days=1), "vn30"))
    for _, r in banks.iterrows():
        end = (r.last_trade_date + pd.Timedelta(days=1)
               if pd.notna(r.last_trade_date)
               else SAMPLE_END + pd.Timedelta(days=1))
        intervals.append((r.ticker, r.first_trade_date, end, "bank"))
    return pd.DataFrame(intervals, columns=["ticker", "start", "end", "kind"]), banks


def load_data(work: Path = WORK, seeds: Path = SEEDS,
              cal_start: str = "2012-01-01", venue_mode: str = "spell") -> TradingData:
    """Load panel/rows/swings/seeds and build session x ticker matrices.

    venue_mode="spell": bank venue from bank_spells, VN30 members HSX
    (default; see module docstring). venue_mode="panel": panel venue with
    PATCH repaired from bank spells, as in build_rows.py.
    """
    t0 = time.time()
    panel = pd.read_parquet(work / "panel_universe.parquet")
    rows = pd.read_parquet(work / "rows.parquet")
    swings = pd.read_parquet(work / "swings.parquet")
    local = pd.read_parquet(work / "local_block.parquet")
    intervals, banks = _universe_intervals(seeds)

    cal = sorted(set(local.date) |
                 {d for d in rows.date if d.day_of_week < 5})
    cal = pd.DatetimeIndex([d for d in cal
                            if pd.Timestamp(cal_start) <= d <= SAMPLE_END])
    sidx = {d: i for i, d in enumerate(cal)}
    tickers_all = sorted(set(intervals.ticker))
    n = len(cal)

    # universe membership
    U_all = {}
    cal_vals = cal.values
    for t in tickers_all:
        u = np.zeros(n, bool)
        for _, r in intervals[intervals.ticker == t].iterrows():
            u |= (cal_vals >= np.datetime64(r.start)) & \
                 (cal_vals < np.datetime64(r.end))
        U_all[t] = u
    tickers = [t for t in tickers_all if U_all[t].any()]
    tidx = {t: i for i, t in enumerate(tickers)}
    m = len(tickers)
    U = np.column_stack([U_all[t] for t in tickers])

    sub = panel[panel.ticker.isin(tickers)]
    _ii = cal.get_indexer(sub.date)
    _jj = sub.ticker.map(tidx).values
    _ok = _ii >= 0
    def mat(col):
        a = np.full((n, m), np.nan)
        a[_ii[_ok], _jj[_ok]] = sub[col].values[_ok].astype(float)
        return a

    OA, CA, OR, CR, VOL = (mat(c) for c in
                           ["open_adj", "close_adj", "open_raw",
                            "close_raw", "volume"])

    # venue per ticker-day (for limit bands), from full panel history
    CEIL = np.full((n, m), np.nan)
    FLOOR = np.full((n, m), np.nan)
    KNOWN = np.zeros((n, m), bool)
    vn30_spells = intervals[intervals.kind == "vn30"]
    panel_by_ticker = {t: g.sort_values("date").reset_index(drop=True)
                       for t, g in panel.groupby("ticker")}
    for t in tickers:
        df = panel_by_ticker.get(t, panel.iloc[0:0])
        if df.empty:
            continue
        dates = df.date.values
        venue = df.venue.fillna("").values.astype(object)
        spells = banks[banks.ticker == t]
        for _, r in spells.iterrows():
            end = r.last_trade_date if pd.notna(r.last_trade_date) else SAMPLE_END
            sel = (dates >= np.datetime64(r.first_trade_date)) & \
                  (dates <= np.datetime64(end))
            if venue_mode == "spell":
                venue[sel] = r.exchange
            else:  # panel: repair PATCH only, as build_rows.venue_for
                venue[sel & (venue == "PATCH")] = r.exchange
        if venue_mode == "spell":
            for _, r in vn30_spells[vn30_spells.ticker == t].iterrows():
                sel = (dates >= np.datetime64(r.start)) & \
                      (dates < np.datetime64(r.end))
                venue[sel] = "HSX"
        venue[venue == "PATCH"] = "HSX"
        # reference price: prev priced adj close / today's adj factor
        factor = (df.close_adj / df.close_raw).values
        ref = np.full(len(df), np.nan)
        ref[1:] = df.close_adj.values[:-1] / factor[1:]
        is_hsx = venue == "HSX"
        is_hnx = venue == "HNX"
        known = (is_hsx | is_hnx) & np.isfinite(ref) & (ref > 0)
        known &= ~(is_hnx & (dates < np.datetime64("2013-07-30")))
        pct = np.where(is_hsx,
                       np.where(dates < np.datetime64("2013-01-15"), 0.05, 0.07),
                       np.where(dates < np.datetime64("2013-01-15"), 0.07, 0.10))
        tick = np.full(len(df), 0.1)
        hsx_new = is_hsx & (dates >= np.datetime64("2016-09-12"))
        tick = np.where(hsx_new, np.where(ref < 10, 0.01,
                                          np.where(ref < 50, 0.05, 0.1)), tick)
        hsx_old = is_hsx & ~hsx_new
        tick = np.where(hsx_old, np.where(ref < 50, 0.1,
                                          np.where(ref < 100, 0.5, 1.0)), tick)
        ceil_ = np.floor(ref * (1 + pct) / tick + 1e-9) * tick
        floor_ = np.ceil(ref * (1 - pct) / tick - 1e-9) * tick
        ii = cal.get_indexer(df.date)
        ok = (ii >= 0) & known
        CEIL[ii[ok], tidx[t]] = ceil_[ok]
        FLOOR[ii[ok], tidx[t]] = floor_[ok]
        KNOWN[ii[ok], tidx[t]] = True

    # swing confirmation signals
    up = np.zeros((n, m), bool)
    down = np.zeros((n, m), bool)
    sw_ii = cal.get_indexer(swings.conf_date)
    sw_jj = swings.ticker.map(tidx).values
    sw_ok = (sw_ii >= 0) & np.isfinite(sw_jj.astype(float))
    for is_up, arr in [(True, up), (False, down)]:
        sel = sw_ok & ((swings.dir.values == 1) == is_up)
        arr[sw_ii[sel], sw_jj[sel].astype(int)] = True
    row_up = np.zeros((n, m), bool)
    row_down = np.zeros((n, m), bool)
    row_sess = cal.get_indexer(rows.date)
    row_tick = rows.ticker.map(tidx).fillna(-1).values.astype(int)
    conf0 = (rows.swing_age_conf.values == 0) & (row_sess >= 0) & (row_tick >= 0)
    for is_up, arr, row_arr in [(True, up, row_up), (False, down, row_down)]:
        sel = conf0 & ((rows.swing_dir.values == 1) == is_up)
        row_arr[row_sess[sel], row_tick[sel]] = True
        arr[row_sess[sel], row_tick[sel]] = True  # still-open final swing

    return TradingData(cal=cal, tickers=tickers, universe=U, open_adj=OA,
                       close_adj=CA, open_raw=OR, close_raw=CR, volume=VOL,
                       ceiling=CEIL, floor=FLOOR, limit_known=KNOWN,
                       up_conf=up, down_conf=down, row_up_conf=row_up,
                       row_down_conf=row_down, rows=rows,
                       row_sess=row_sess, row_tick=row_tick,
                       load_seconds=time.time() - t0)


def probs_from_survival(pred: np.ndarray, idx: np.ndarray,
                        rows: pd.DataFrame, horizon: int = 5) -> np.ndarray:
    """Survival curves [n_pred, 20] for rows[idx] -> 5-session reversal
    probabilities aligned to all rows (NaN elsewhere)."""
    out = np.full(len(rows), np.nan)
    out[np.asarray(idx)] = 1.0 - np.asarray(pred)[:, horizon - 1]
    return out


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------
@dataclass
class TradingConfig:
    start: str = "2017-01-01"        # first return session >= start
    end: str = "2026-11-20"          # last session (no forward return)
    warmup_from: str | None = "2016-01-01"   # simulate from here, report from start
    cost_rt: float = 0.004           # round-trip cost
    buy_cost: float | None = None    # default cost_rt * 0.15/0.40
    sell_cost: float | None = None   # default cost_rt * 0.25/0.40
    exec: str = "open"               # "open" | "close"
    known_only: bool = False         # forbid trades on unknown-limit days
    floor_block: str | None = None   # None | "exec_close" | "prev_close"
    limit_checks: bool = True
    annual_reset: str = "sell_first_open"  # "none"|"sell_first_open"|"drop"
    entry_source: str = "swing"      # "swing" | "row" (250-session filter)
    exit_source: str = "swing"       # down-confirmation source
    require_universe_conf: bool = False
    forced_exit_universe: bool = True
    settlement_strict: bool = False  # T+2 -> earliest sell open buy+3
    return_price_ffill: bool = True

    def costs(self):
        b = self.cost_rt * 0.15 / 0.40 if self.buy_cost is None else self.buy_cost
        s = self.cost_rt * 0.25 / 0.40 if self.sell_cost is None else self.sell_cost
        return b, s


@dataclass
class StrategyResult:
    strategy: str
    returns: pd.Series               # daily portfolio returns, dated session i
    trades: pd.DataFrame             # filled trades in report window
    held_fraction: pd.Series         # positions / universe count
    universe_count: pd.Series
    metrics: dict
    diagnostics: dict
    config: TradingConfig


def _tau_fn(tau):
    if tau is None:
        return lambda year: np.inf     # never exit on probability
    if callable(tau):
        return tau
    if isinstance(tau, (int, float)):
        return lambda year: float(tau)
    if isinstance(tau, pd.Series):
        d = tau.to_dict()
        return lambda year: float(d[year])
    if isinstance(tau, dict):
        # years outside the schedule (e.g. warmup) never exit on probability
        return lambda year: float(tau.get(year, np.inf))
    raise TypeError(f"unsupported tau type {type(tau)}")


def run_strategy(data: TradingData, strategy: str, probs=None, tau=None,
                 config: TradingConfig | None = None) -> StrategyResult:
    """Simulate one strategy. strategy in {"model", "mech", "dc", "bh"};
    model/mech are identical mechanics, differing only in probs/tau passed.
    BH ignores probs/tau and defaults to no annual reset unless the config
    explicitly sets one (see module docstring)."""
    cfg = config or TradingConfig()
    if strategy == "bh" and config is None:
        cfg = replace(cfg, annual_reset="none")
    cal, U = data.cal, data.universe
    n, m = U.shape
    P = data.open_adj if cfg.exec == "open" else data.close_adj
    Praw = data.open_raw if cfg.exec == "open" else data.close_raw
    if cfg.return_price_ffill:
        P_mark = pd.DataFrame(P).ffill().values
    else:
        P_mark = P
    prob = data.prob_matrix(probs) if strategy in ("model", "mech") else None
    tau_of = _tau_fn(tau)
    buy_cost, sell_cost = cfg.costs()
    up_sig = data.up_conf if cfg.entry_source == "swing" else data.row_up_conf
    dn_sig = data.down_conf if cfg.exit_source == "swing" else data.row_down_conf

    i_start = int(np.searchsorted(cal.values, np.datetime64(cfg.start)))
    i_end = int(np.searchsorted(cal.values, np.datetime64(cfg.end),
                                 side="right")) - 1
    i0 = (int(np.searchsorted(cal.values, np.datetime64(cfg.warmup_from)))
          if cfg.warmup_from else i_start)
    i0 = min(i0, i_start)

    pos = np.zeros(m, bool)
    pend_buy = np.zeros(m, bool)
    pend_sell = np.zeros(m, bool)
    buy_day = np.full(m, -10**6)
    settle_lag = np.zeros(m, int)    # earliest sell offset for current holding
    rets, held, ucount, dates = [], [], [], []
    trades = []
    diag = dict(buy_blocked_ceiling=0, sell_blocked_floor=0,
                buy_blocked_unknown=0, sell_blocked_unknown=0,
                buy_blocked_noprice=0, sell_blocked_noprice=0,
                sell_blocked_settlement=0, sell_blocked_floorclose=0,
                fills_unknown_limit=0, entries_cancelled=0)
    years = cal.year.values

    for i in range(i0, i_end):       # return session i -> i+1
        # --- orders determined before execution at session i
        if cfg.annual_reset != "none" and i > i0 and years[i] != years[i - 1]:
            if cfg.annual_reset == "drop":
                pos[:] = False
                pend_sell[:] = False
                pend_buy[:] = False
                if strategy == "bh":
                    pend_buy |= U[i]
            else:                    # sell_first_open
                pend_sell |= pos
                pend_buy[:] = False
                if strategy == "bh":
                    pend_buy |= U[i]
        if strategy == "bh":
            pend_buy |= U[i] & ~pos & ~pend_sell
            if cfg.forced_exit_universe:
                pend_sell |= (~U[i]) & pos
        elif cfg.forced_exit_universe:
            pend_sell |= (~U[i]) & pos
            diag["entries_cancelled"] += int((pend_buy & ~U[i]).sum())
            pend_buy &= U[i]

        # --- execution at P[i]
        cost = np.zeros(m)
        priced = np.isfinite(P[i]) & np.isfinite(Praw[i]) & (P[i] > 0)
        # sells
        want = pend_sell & pos
        if want.any():
            blocked_settle = want & (i - buy_day < settle_lag)
            diag["sell_blocked_settlement"] += int(blocked_settle.sum())
            ok = want & ~blocked_settle
            diag["sell_blocked_noprice"] += int((ok & ~priced).sum())
            ok &= priced
            if cfg.limit_checks:
                blk = ok & data.limit_known[i] & (Praw[i] <= data.floor[i] + 1e-9)
                diag["sell_blocked_floor"] += int(blk.sum())
                ok &= ~blk
            if cfg.known_only:
                blk = ok & ~data.limit_known[i]
                diag["sell_blocked_unknown"] += int(blk.sum())
                ok &= ~blk
            if cfg.floor_block == "exec_close":
                blk = ok & data.limit_known[i] & np.isfinite(data.close_raw[i]) & \
                    (np.abs(data.close_raw[i] - data.floor[i]) < 1e-6)
                diag["sell_blocked_floorclose"] += int(blk.sum())
                ok &= ~blk
            elif cfg.floor_block == "prev_close" and i > 0:
                blk = ok & data.limit_known[i - 1] & \
                    np.isfinite(data.close_raw[i - 1]) & \
                    (np.abs(data.close_raw[i - 1] - data.floor[i - 1]) < 1e-6)
                diag["sell_blocked_floorclose"] += int(blk.sum())
                ok &= ~blk
            if ok.any():
                diag["fills_unknown_limit"] += int(
                    (ok & ~data.limit_known[i]).sum())
                pos[ok] = False
                pend_sell[ok] = False
                cost[ok] += sell_cost
                for j in np.where(ok)[0]:
                    trades.append((cal[i], data.tickers[j], "sell",
                                   int(U[i].sum())))
        # buys
        want = pend_buy & ~pos
        if want.any():
            if strategy != "bh":
                diag["entries_cancelled"] += int((want & ~U[i]).sum())
                pend_buy[want & ~U[i]] = False
                want &= U[i]
            diag["buy_blocked_noprice"] += int((want & ~priced).sum())
            ok = want & priced
            if cfg.limit_checks:
                blk = ok & data.limit_known[i] & \
                    (Praw[i] >= data.ceiling[i] - 1e-9)
                diag["buy_blocked_ceiling"] += int(blk.sum())
                ok &= ~blk
            if cfg.known_only:
                blk = ok & ~data.limit_known[i]
                diag["buy_blocked_unknown"] += int(blk.sum())
                ok &= ~blk
            if ok.any():
                diag["fills_unknown_limit"] += int(
                    (ok & ~data.limit_known[i]).sum())
                pos[ok] = True
                pend_buy[ok] = False
                buy_day[ok] = i
                cycle = 3 if cal[i] <= pd.Timestamp("2015-12-31") else 2
                settle_lag[ok] = cycle + (1 if (cfg.settlement_strict
                                                and cycle == 2) else 0)
                cost[ok] += buy_cost
                for j in np.where(ok)[0]:
                    trades.append((cal[i], data.tickers[j], "buy",
                                   int(U[i].sum())))

        # --- slot returns i -> i+1
        with np.errstate(invalid="ignore", divide="ignore"):
            stock_r = np.where(np.isfinite(P_mark[i]) & np.isfinite(P_mark[i + 1])
                               & (P_mark[i] > 0),
                               P_mark[i + 1] / P_mark[i] - 1.0, 0.0)
        N = int(U[i].sum())
        slot = np.where(pos, stock_r, 0.0) - cost
        if i >= i_start:
            dates.append(cal[i])
            rets.append(slot.sum() / N if N else 0.0)
            held.append(pos.sum() / N if N else 0.0)
            ucount.append(N)

        # --- signals after close of session i -> orders for i+1
        if strategy != "bh":
            new_buy = up_sig[i] & ~pos & ~pend_sell
            if cfg.require_universe_conf:
                new_buy &= U[i]
            pend_buy |= new_buy
            # down-reversal cancels a pending entry, exits a position
            diag["entries_cancelled"] += int((pend_buy & dn_sig[i]).sum())
            pend_buy &= ~dn_sig[i]
            pend_sell |= dn_sig[i] & pos
            if prob is not None:
                pend_sell |= pos & np.isfinite(prob[i]) & \
                    (prob[i] > tau_of(int(years[i])))

    dates = pd.DatetimeIndex(dates)
    returns = pd.Series(rets, index=dates, name=strategy)
    trades_df = pd.DataFrame(trades, columns=["date", "ticker", "side",
                                              "universe_count"])
    if len(trades_df):
        trades_df = trades_df[trades_df.date >= pd.Timestamp(cfg.start)] \
            .reset_index(drop=True)
    diag["open_positions_end"] = int(pos.sum())
    diag["pending_buys_end"] = int(pend_buy.sum())
    diag["pending_sells_end"] = int((pend_sell & pos).sum())
    met = metrics(returns)
    met.update(turnover(trades_df, len(returns)))
    met["n_trades"] = int(len(trades_df))
    met["held_fraction"] = float(np.mean(held)) if held else np.nan
    return StrategyResult(strategy=strategy, returns=returns, trades=trades_df,
                          held_fraction=pd.Series(held, index=dates),
                          universe_count=pd.Series(ucount, index=dates),
                          metrics=met, diagnostics=diag, config=cfg)


# --------------------------------------------------------------------------
# Metrics, tau choice, bootstrap, PSR/DSR
# --------------------------------------------------------------------------
def metrics(returns: pd.Series) -> dict:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return dict(n=0, ann_return=np.nan, ann_return_geo=np.nan,
                    sharpe=np.nan, max_dd=np.nan, vol=np.nan)
    wealth = np.cumprod(1.0 + r)
    dd = wealth / np.maximum.accumulate(wealth) - 1.0
    sd = r.std(ddof=1)
    return dict(
        n=len(r),
        ann_return=float(r.mean() * 252),
        ann_return_geo=float(wealth[-1] ** (252 / len(r)) - 1.0),
        sharpe=float(r.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan,
        max_dd=float(dd.min()),
        vol=float(sd * np.sqrt(252)),
    )


def turnover(trades: pd.DataFrame, n_days: int) -> dict:
    """One-way traded slot-weight per year (round trip in a slot = 2/N)."""
    if not len(trades) or n_days == 0:
        return dict(turnover_oneway_pa=0.0, turnover_half_pa=0.0)
    w = (1.0 / trades.universe_count).sum()
    years = n_days / 252.0
    return dict(turnover_oneway_pa=float(w / years),
                turnover_half_pa=float(w / years / 2.0))


def choose_tau_prior_year(data: TradingData, probs, strategy: str = "mech",
                          years=range(2018, 2027), taus=TAU_GRID,
                          config: TradingConfig | None = None,
                          first_year_tau: float = 0.40):
    """Proxy tau schedule: tau for year y maximises net Sharpe (main cost)
    of a constant-tau simulation *within year y-1*; ties go to the larger
    tau. With annual reset the constant-tau year slices are independent
    year simulations. The first test year has no prior-year predictions in
    the supplied probs (2016 is the paper's inner validation year, whose
    predictions the parent will supply), so tau=first_year_tau (grid
    centre 0.40) is used for it and flagged in the returned table.
    Returns (schedule dict year->tau incl. first year, table DataFrame)."""
    cfg = config or TradingConfig()
    years = list(years)
    first = min(years) - 1
    # report window must cover the first prior year (e.g. 2016 inner year
    # when choosing tau for 2017 from supplied inner-year predictions)
    if pd.Timestamp(cfg.start) > pd.Timestamp(f"{first}-01-01"):
        cfg = replace(cfg, start=f"{first}-01-01")
    table = {}
    for tau in taus:
        res = run_strategy(data, strategy, probs=probs, tau=float(tau),
                           config=cfg)
        table[float(tau)] = {y: metrics(res.returns[res.returns.index.year == y])
                             ["sharpe"] for y in range(first, max(years))}
    tab = pd.DataFrame(table).T          # rows tau, cols year
    schedule = {first: float(first_year_tau)}
    for y in years:
        col = tab[y - 1]
        best = col.max()
        schedule[y] = float(col[col >= best - 1e-12].index.max())  # tie -> larger
    return schedule, tab


def paired_block_bootstrap(r1: pd.Series, r2: pd.Series, block: int = 20,
                           n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired moving-block bootstrap CI for Sharpe(r1) - Sharpe(r2).
    Block length 20 sessions follows the paper's primary-metric bootstrap;
    section 4.10 does not state a block length for the trading test."""
    df = pd.concat([r1, r2], axis=1, join="inner").dropna()
    a, b = df.iloc[:, 0].values, df.iloc[:, 1].values
    n = len(a)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(n_boot, int(np.ceil(n / block))))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) \
        .reshape(n_boot, -1)[:, :n]
    def sharpes(x):
        mu = x.mean(axis=1)
        sd = x.std(axis=1, ddof=1)
        return mu / sd * np.sqrt(252)
    diffs = sharpes(a[idx]) - sharpes(b[idx])
    point = metrics(pd.Series(a))["sharpe"] - metrics(pd.Series(b))["sharpe"]
    return dict(diff=float(point),
                ci_lo=float(np.percentile(diffs, 2.5)),
                ci_hi=float(np.percentile(diffs, 97.5)),
                p_diff_le_0=float((diffs <= 0).mean()),
                block=block, n_boot=n_boot, n=n)


def psr(returns: pd.Series, sr_benchmark_ann: float = 0.0) -> float:
    """Probabilistic Sharpe ratio (Bailey & Lopez de Prado 2012):
    P(true Sharpe > benchmark), skew/kurtosis adjusted."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    sr = r.mean() / r.std(ddof=1)                       # per-session
    sr_b = sr_benchmark_ann / np.sqrt(252)
    skew = stats.skew(r)
    kurt = stats.kurtosis(r, fisher=False)              # non-excess
    denom = np.sqrt(1 - skew * sr + (kurt - 1) / 4.0 * sr**2)
    return float(stats.norm.cdf((sr - sr_b) * np.sqrt(n - 1) / denom))


def dsr(returns: pd.Series, n_trials: int = 16,
        var_sr_trials_ann: float | None = None,
        sr_trials_ann=None) -> dict:
    """Deflated Sharpe ratio (Bailey & Lopez de Prado 2014). The benchmark
    is the expected maximum Sharpe across n_trials independent trials,
    which needs the variance of Sharpe estimates across trials: pass
    var_sr_trials_ann (annualised Sharpe variance) or sr_trials_ann (the
    annualised Sharpes of the configurations actually computed)."""
    if var_sr_trials_ann is None:
        if sr_trials_ann is None:
            raise ValueError("dsr needs var_sr_trials_ann or sr_trials_ann")
        var_sr_trials_ann = float(np.var(np.asarray(sr_trials_ann, dtype=float),
                                         ddof=1))
    gamma = 0.5772156649  # Euler-Mascheroni
    z1 = stats.norm.ppf(1 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1 - 1.0 / (n_trials * np.e))
    sr0_ann = np.sqrt(var_sr_trials_ann) * ((1 - gamma) * z1 + gamma * z2)
    return dict(dsr=psr(returns, sr_benchmark_ann=float(sr0_ann)),
                sr0_ann=float(sr0_ann), n_trials=n_trials,
                var_sr_trials_ann=float(var_sr_trials_ann))


# --------------------------------------------------------------------------
# Validation run: DC + BH (no predictions) and mechanical (pred_M)
# --------------------------------------------------------------------------
PAPER_TABLE11 = {   # ann %pa, Sharpe, DD %, Sharpe@0.2, @0.8, close, known, floor
    "model": (3.5, 0.39, -22.7, 0.52, 0.13, 0.46, 0.42, 0.33),
    "mech": (4.1, 0.43, -23.7, 0.57, 0.17, 0.48, None, None),
    "dc": (5.6, 0.53, -23.7, 0.65, 0.29, 0.61, 0.55, 0.47),
    "bh": (13.9, 0.70, -45.5, 0.70, 0.69, 0.67, 0.67, 0.70),
}


def _variant_configs(base: TradingConfig):
    return {
        "main": base,
        "cost0.2": replace(base, cost_rt=0.002),
        "cost0.8": replace(base, cost_rt=0.008),
        "close": replace(base, exec="close"),
        "known": replace(base, known_only=True),
        "floor": replace(base, floor_block="exec_close"),
    }


def validate(work: Path = WORK, n_boot: int = 2000, seed: int = 0) -> dict:
    t0 = time.time()
    data = load_data(work)
    print(f"loaded {len(data.cal)} sessions x {len(data.tickers)} tickers "
          f"in {data.load_seconds:.1f}s; universe/day 2017+ = "
          f"{data.universe[data.cal.year >= 2017].sum(1).mean():.1f}, "
          f"known-limit share of universe days = "
          f"{data.limit_known[data.universe].mean():.3f}")
    pred_M = np.load(work / "pred_M.npy")
    test_idx = np.load(work / "test_idx.npy")
    probs_M = probs_from_survival(pred_M, test_idx, data.rows)
    sched, tau_tab = choose_tau_prior_year(data, probs_M)
    print("mech tau schedule (prior-year proxy; 2017 = 0.40 default):", sched)
    print("prior-year Sharpe by tau:\n", tau_tab.round(3).to_string())

    bases = {
        "dc": TradingConfig(),
        "mech": TradingConfig(),
        "bh": TradingConfig(annual_reset="none"),
    }
    out = {}
    for strat, base in bases.items():
        kw = dict(probs=probs_M, tau=sched) if strat == "mech" else {}
        out[strat] = {}
        for vname, cfg in _variant_configs(base).items():
            res = run_strategy(data, strat, config=cfg, **kw)
            out[strat][vname] = res
        m = out[strat]["main"].metrics
        p = PAPER_TABLE11[strat]
        print(f"\n{strat}: ann {m['ann_return']*100:.2f}% (paper {p[0]}), "
              f"geo {m['ann_return_geo']*100:.2f}%, Sharpe {m['sharpe']:.3f} "
              f"(paper {p[1]}), DD {m['max_dd']*100:.1f}% (paper {p[2]}), "
              f"vol {m['vol']*100:.1f}%, held {m['held_fraction']:.3f}, "
              f"trades {m['n_trades']}, turnover 1-way "
              f"{m['turnover_oneway_pa']:.2f}/yr")
        for vname, pi in [("cost0.2", 3), ("cost0.8", 4), ("close", 5),
                          ("known", 6), ("floor", 7)]:
            print(f"  {vname:8s} Sharpe "
                  f"{out[strat][vname].metrics['sharpe']:.3f} (paper {p[pi]})")
        print("  diagnostics:", out[strat]["main"].diagnostics)

    # continuous (no annual reset) sensitivity for the exit strategies
    for strat in ["dc", "mech"]:
        kw = dict(probs=probs_M, tau=sched) if strat == "mech" else {}
        res = run_strategy(data, strat,
                           config=TradingConfig(annual_reset="none"), **kw)
        m = res.metrics
        print(f"{strat} continuous: ann {m['ann_return']*100:.2f}%, Sharpe "
              f"{m['sharpe']:.3f}, DD {m['max_dd']*100:.1f}%, "
              f"held {m['held_fraction']:.3f}, trades {m['n_trades']}")
        out[strat]["continuous"] = res
    res = run_strategy(data, "bh", config=TradingConfig())
    print(f"bh annual-reset: ann {res.metrics['ann_return']*100:.2f}%, Sharpe "
          f"{res.metrics['sharpe']:.3f}, DD {res.metrics['max_dd']*100:.1f}%")
    out["bh"]["annual_reset"] = res

    # bootstrap Sharpe differences + PSR/DSR (mech as stand-in for model)
    for a, b in [("mech", "dc"), ("mech", "bh"), ("dc", "bh")]:
        bb = paired_block_bootstrap(out[a]["main"].returns,
                                    out[b]["main"].returns,
                                    n_boot=n_boot, seed=seed)
        print(f"bootstrap Sharpe {a}-{b}: {bb['diff']:+.3f} "
              f"[{bb['ci_lo']:+.3f}, {bb['ci_hi']:+.3f}] "
              f"P(diff<=0)={bb['p_diff_le_0']:.3f}")
    config_sharpes = [out[s][v].metrics["sharpe"]
                      for s in out for v in
                      ["main", "cost0.2", "cost0.8", "close", "known", "floor"]]
    for strat in ["mech", "dc", "bh"]:
        r = out[strat]["main"].returns
        print(f"{strat} PSR {psr(r):.3f}; DSR(N=16, var from "
              f"{len(config_sharpes)} config Sharpes) "
              f"{dsr(r, 16, sr_trials_ann=config_sharpes)}")
    print(f"validate runtime {time.time() - t0:.1f}s")
    return dict(data=data, results=out, tau_schedule=sched, tau_table=tau_tab)


if __name__ == "__main__":
    validate()
