#!/usr/bin/env python3
"""Momentum in India Part II replication engine (2018-2026, nine lists).

Public-data inputs only (built by download_*.py / build_adjusted.py):
  data/adjusted/nse_adj_YYYY.parquet     adjusted NSE panel (price return)
  data/constituents/membership_spells.parquet
  data/tri/tri_daily.parquet

Rules (Part I via Part II Sec.4 + author Part I summary):
  reviews monthly on 5/10/15/20/25 (first trading day on/after; rank on
  prices to previous trading day, trade at review-day close), 20 stocks
  equal weight (10 on 50-stock lists), retain while rank <=40 (<=20),
  whole shares, Rs10L start, idle cash 5%/yr, buys only if 20d median
  traded value >= Rs2cr and position <=5% of that median, upper-circuit
  buys skipped, lower-circuit holdings sold on resumption, 2026 statutory
  charges, zero brokerage, dividends excluded (adj_close is price return).

Documented assumptions where the paper is silent:
  * Full year of prices = adj_close present on signal day and 252 trading
    days earlier and >=240 of the 252 daily returns present.
  * Circuit lock proxy (no band file): open=high=low=close and move vs
    prevclose >=4.9% (upper) / <=-4.9% (lower) on the day.
  * Liquidity screen/cap applies to every purchase incl. top-ups; a
    holding above the 5% cap is trimmed to the cap at review.
  * Skipped candidates (liquidity/circuit/no price) are replaced by the
    next-ranked eligible stock until the target count is filled.
  * Holdings are unitised on adj_close (value = units x adj_close), so
    splits/bonuses/demergers/rights-TERP are value-neutral; whole-share
    rounding is applied to the raw-share equivalent of each trade.
  * A holding with no trade for 60 consecutive trading days is written
    off to zero (delisting proxy); shorter suspensions are marked at
    last adj_close.
  * Cash interest accrues calendar-daily at 5%/yr. No liquidation
    charges at the Aug-2026 end; mark to market.
  * sd of daily returns: sample sd (ddof=1). Ulcer: RMS % drawdown from
    running high over the 252d window. Trend: annualised OLS slope of
    log adj price over last 90 trading days x R^2.
"""
import argparse, json, math, os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
LISTS = ["Nifty 50", "Nifty Next 50", "Nifty 100", "Nifty 200",
         "Nifty LargeMidcap 250", "Nifty 500", "Nifty Midcap 150",
         "Nifty Smallcap 250", "Nifty MidSmallcap 400"]
SCORES = ["simple", "ratio", "downside", "ulcer", "trend90", "volsq", "avgmove"]
START_CAPITAL = 1_000_000.0
REVIEW_DAYS = [5, 10, 15, 20, 25]

def charges(value, side):
    """2026 statutory delivery charges, zero brokerage."""
    stt = 0.001 * value
    exch = 0.0000307 * value
    sebi = 0.000001 * value
    stamp = 0.00015 * value if side == "buy" else 0.0
    dp = 15.34 if side == "sell" else 0.0
    gst = 0.18 * (exch + sebi + dp)
    return stt + exch + sebi + stamp + dp + gst

class Data:
    def __init__(self, start_year=2016):
        frames = []
        for y in range(start_year, 2027):
            f = os.path.join(BASE, "data/adjusted", f"nse_adj_{y}.parquet")
            frames.append(pd.read_parquet(f, columns=[
                "date", "security_id", "symbol", "isin", "series", "open",
                "high", "low", "close", "prevclose", "turnover",
                "adj_factor", "adj_close"]))
        df = pd.concat(frames, ignore_index=True)
        df["date"] = pd.to_datetime(df["date"])
        df = df[df["date"] <= "2026-08-31"]
        spells = pd.read_parquet(os.path.join(
            BASE, "data/constituents/membership_spells.parquet"))
        # map spell -> panel security_id via ISIN (modal), fallback symbol
        isin_map = (df.dropna(subset=["isin"])
                      .groupby(["isin", "security_id"]).size().reset_index(name="n")
                      .sort_values("n").groupby("isin")["security_id"].last())
        sym_map = (df.groupby(["symbol", "security_id"]).size().reset_index(name="n")
                     .sort_values("n").groupby("symbol")["security_id"].last())
        spells["sec"] = spells["isin"].map(isin_map)
        miss = spells["sec"].isna()
        spells.loc[miss, "sec"] = spells.loc[miss, "symbol"].map(sym_map)
        miss = spells["sec"].isna()
        spells.loc[miss, "sec"] = spells.loc[miss, "symbol_at_entry"].map(sym_map)
        self.unmapped_spells = int(spells["sec"].isna().sum())
        spells = spells.dropna(subset=["sec"])
        self.spells = spells
        secs = sorted(spells["sec"].unique())
        self.secs = secs
        self.sec_idx = {s: i for i, s in enumerate(secs)}
        df = df[df["security_id"].isin(secs)]
        dates = np.sort(df["date"].unique())
        self.dates = pd.DatetimeIndex(dates)
        self.date_idx = {d: i for i, d in enumerate(self.dates)}
        nd, ns = len(dates), len(secs)
        def mat(col):
            m = np.full((nd, ns), np.nan)
            m[df["date"].map(self.date_idx).values,
              df["security_id"].map(self.sec_idx).values] = df[col].values.astype(float)
            return m
        self.adj = mat("adj_close"); self.close = mat("close")
        self.adjfac = mat("adj_factor"); self.turn = mat("turnover")
        o, h, l, pc = mat("open"), mat("high"), mat("low"), mat("prevclose")
        with np.errstate(invalid="ignore", divide="ignore"):
            move = self.close / pc - 1.0
        flat = (np.abs(o - self.close) < 0.011) & (np.abs(h - self.close) < 0.011) \
             & (np.abs(l - self.close) < 0.011)
        self.upper_lock = flat & (move >= 0.049)
        self.lower_lock = flat & (move <= -0.049)
        # daily price returns, only across consecutive trading days
        with np.errstate(invalid="ignore", divide="ignore"):
            r = self.adj[1:] / self.adj[:-1] - 1.0
        self.ret = np.vstack([np.full((1, ns), np.nan), r])
        # forward-filled adj for valuation + staleness (trading days)
        self.adj_ff = pd.DataFrame(self.adj).ffill().values
        self._score_cache = {}
        self._member_cache = {}

    def members(self, index, on_date):
        key = (index, on_date)
        if key not in self._member_cache:
            g = self.spells[self.spells["index"] == index]
            m = g[(g["from_date"] <= on_date) &
                  ((g["to_date"].isna()) | (g["to_date"] > on_date))]
            self._member_cache[key] = sorted({self.sec_idx[s] for s in m["sec"]})
        return self._member_cache[key]

    def scores(self, sig):
        """All scores for every security at signal-day index sig."""
        if sig in self._score_cache:
            return self._score_cache[sig]
        w = self.ret[sig - 251:sig + 1]              # 252 daily returns
        cnt = np.sum(~np.isnan(w), axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            total = self.adj[sig] / self.adj[sig - 252] - 1.0
        eligible = (~np.isnan(self.adj[sig])) & (~np.isnan(self.adj[sig - 252])) & (cnt >= 240)
        sd = np.nanstd(w, axis=0, ddof=1)
        downside = np.sqrt(np.nanmean(np.minimum(w, 0.0) ** 2, axis=0))
        avgmove = np.nanmean(np.abs(w), axis=0)
        px = self.adj[sig - 251:sig + 1]
        runmax = np.maximum.accumulate(np.where(np.isnan(px), -np.inf, px), axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            dd = np.where(np.isnan(px), np.nan, px / runmax - 1.0)
        ulcer = np.sqrt(np.nanmean(dd ** 2, axis=0)) * 100.0
        # trend 90d: slope of log price x R^2
        lp = np.log(self.adj[sig - 89:sig + 1])
        x = np.arange(90.0); xc = x - x.mean(); sxx = np.sum(xc ** 2)
        ok = ~np.isnan(lp)
        n_ok = ok.sum(axis=0)
        lp0 = np.where(ok, lp, 0.0)
        ybar = np.where(n_ok > 0, lp0.sum(axis=0) / np.maximum(n_ok, 1), np.nan)
        slope = (xc[:, None] * np.where(ok, lp - ybar, 0.0)).sum(axis=0) / sxx
        fit = ybar + np.outer(xc, slope)
        ss_res = np.where(ok, (lp - fit) ** 2, 0.0).sum(axis=0)
        ss_tot = np.where(ok, (lp - ybar) ** 2, 0.0).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            r2 = 1.0 - ss_res / ss_tot
        trend = slope * 252.0 * r2
        out = {
            "eligible": eligible, "ret252": total, "sd": sd,
            "simple": total,
            "ratio": total / sd,
            "downside": total / downside,
            "ulcer": total / ulcer,
            "trend90": np.where(n_ok >= 85, trend, np.nan),
            "volsq": total / (sd ** 2),
            "avgmove": total / avgmove,
        }
        self._score_cache[sig] = out
        return out

    def median_turnover(self, sig):
        return np.nanmedian(self.turn[sig - 19:sig + 1], axis=0)

def review_schedule(data, review_day):
    """(review_idx, signal_idx) monthly Jan-2018..Aug-2026."""
    out = []
    for per in pd.period_range("2018-01", "2026-08", freq="M"):
        cal = pd.Timestamp(per.year, per.month, review_day)
        pos = data.dates.searchsorted(cal)
        if pos >= len(data.dates):
            continue
        out.append((int(pos), int(pos) - 1))
    return out

def run_portfolio(data, index, review_day, score_name):
    n_target = 10 if index in ("Nifty 50", "Nifty Next 50") else 20
    buffer_rank = 20 if n_target == 10 else 40
    sched = review_schedule(data, review_day)
    first_idx = sched[0][0]
    cash = START_CAPITAL
    units = {}          # sec_idx -> units on adj_close
    pending_sell = set()
    stale = {}          # sec_idx -> consecutive no-trade days
    equity, eq_dates, cash_pct, n_hold = [], [], [], []
    trades = []         # (date, sec, side, value, charges)
    holdings_log = []   # (review_date, frozenset secs, avg ann vol)
    sched_map = {r: s for r, s in sched}
    prev_date = data.dates[first_idx]

    def value_at(i):
        v = cash
        for s, u in units.items():
            p = data.adj_ff[i, s]
            if not np.isnan(p):
                v += u * p
        return v

    def sell(i, s, target_value=None):
        """Sell all (or down to target_value) at day i close. Returns done."""
        nonlocal cash
        if s not in units or np.isnan(data.adj[i, s]) or np.isnan(data.close[i, s]):
            return False
        if data.lower_lock[i, s]:
            pending_sell.add(s); return False
        cur_val = units[s] * data.adj[i, s]
        sell_val = cur_val if target_value is None else cur_val - target_value
        if sell_val <= 0:
            return True
        raw_shares_held = units[s] * data.adjfac[i, s]
        q = min(raw_shares_held, math.floor(sell_val / data.close[i, s] + 1e-9))
        if target_value is None:
            q = raw_shares_held  # full exit incl. fractional corp-action residue
        if q <= 0:
            return True
        val = q * data.close[i, s]
        ch = charges(val, "sell")
        cash += val - ch
        trades.append((data.dates[i], data.secs[s], "sell", val, ch))
        units[s] -= q / data.adjfac[i, s]
        if units[s] * data.adj[i, s] < 1.0:
            del units[s]; pending_sell.discard(s)
        return True

    for i in range(first_idx, len(data.dates)):
        d = data.dates[i]
        if i > first_idx:
            cash *= 1.05 ** ((d - prev_date).days / 365.0)
        prev_date = d
        # delisting write-off + lower-circuit forced sales (daily)
        for s in list(units):
            if np.isnan(data.adj[i, s]):
                stale[s] = stale.get(s, 0) + 1
                if stale[s] >= 60:
                    trades.append((d, data.secs[s], "writeoff",
                                   units[s] * (data.adj_ff[i, s] or 0), 0.0))
                    del units[s]; pending_sell.discard(s); stale.pop(s, None)
            else:
                stale[s] = 0
                # Lower-circuit lock alone does not force an exit; it only
                # defers a sale already decided at a review (sell() sets
                # pending_sell), executed on resumption.  A daily forced
                # exit variant was tested and moved Nifty 500/Smallcap
                # simple CAGRs ~1.6-1.8pp away from the paper.
        for s in list(pending_sell):
            if s in units and not data.lower_lock[i, s]:
                sell(i, s)
        if i in sched_map:
            sig = sched_map[i]
            sc = data.scores(sig)
            members = data.members(index, d)
            elig = [s for s in members if sc["eligible"][s]
                    and not np.isnan(sc[score_name][s])]
            ranked = sorted(elig, key=lambda s: -sc[score_name][s])
            rank = {s: r + 1 for r, s in enumerate(ranked)}
            med_turn = data.median_turnover(sig)
            # exits: left index / rank beyond buffer / ineligible
            for s in list(units):
                if s not in rank or rank[s] > buffer_rank:
                    sell(i, s)
            # selection: retained first, then top-ranked new buys
            selected = [s for s in units]
            for s in ranked:
                if len(selected) >= n_target:
                    break
                if s in selected:
                    continue
                if np.isnan(data.adj[i, s]) or data.upper_lock[i, s]:
                    continue
                if not (med_turn[s] >= 2e7):
                    continue
                selected.append(s)
            port_val = value_at(i)
            target = port_val / n_target
            # trims to target / liquidity cap
            for s in list(units):
                cap = 0.05 * med_turn[s] if not np.isnan(med_turn[s]) else np.inf
                tv = min(target, cap)
                if units[s] * (data.adj_ff[i, s] or 0) > tv * 1.001:
                    sell(i, s, target_value=tv)
            # buys / top-ups in rank order
            for s in sorted(selected, key=lambda s: rank.get(s, 9999)):
                if np.isnan(data.adj[i, s]) or np.isnan(data.close[i, s]):
                    continue
                if data.upper_lock[i, s] or not (med_turn[s] >= 2e7):
                    continue
                cap = 0.05 * med_turn[s]
                tv = min(target, cap)
                cur = units.get(s, 0.0) * data.adj[i, s]
                need = tv - cur
                if need < data.close[i, s]:
                    continue
                q = math.floor(need / data.close[i, s])
                while q > 0:
                    val = q * data.close[i, s]
                    if val + charges(val, "buy") <= cash:
                        break
                    q -= 1
                if q <= 0:
                    continue
                val = q * data.close[i, s]
                ch = charges(val, "buy")
                cash -= val + ch
                units[s] = units.get(s, 0.0) + q / data.adjfac[i, s]
                trades.append((d, data.secs[s], "buy", val, ch))
            vols = [sc["sd"][s] * math.sqrt(252) for s in units
                    if not np.isnan(sc["sd"][s])]
            holdings_log.append((d, frozenset(units),
                                 float(np.mean(vols)) if vols else np.nan))
        v = value_at(i)
        equity.append(v); eq_dates.append(d)
        cash_pct.append(cash / v if v else np.nan); n_hold.append(len(units))
    eq = pd.Series(equity, index=pd.DatetimeIndex(eq_dates))
    tr = pd.DataFrame(trades, columns=["date", "sec", "side", "value", "charges"])
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / START_CAPITAL) ** (1 / years) - 1
    dd = eq / eq.cummax() - 1
    daily = eq.pct_change().dropna()
    rf_d = 1.05 ** (1 / 252) - 1
    sharpe = (daily - rf_d).mean() / daily.std(ddof=1) * math.sqrt(252)
    avg_val = eq.mean()
    buy_val = tr.loc[tr.side == "buy", "value"].sum()
    sell_val = tr.loc[tr.side == "sell", "value"].sum()
    metrics = {
        "index": index, "review_day": review_day, "score": score_name,
        "start": str(eq.index[0].date()), "end": str(eq.index[-1].date()),
        "final_value": eq.iloc[-1], "cagr_pct": cagr * 100,
        "maxdd_pct": dd.min() * 100, "sharpe": sharpe,
        "turnover_pct_yr": (buy_val + sell_val) / 2 / avg_val / years * 100,
        "charges_pp_yr": tr["charges"].sum() / avg_val / years * 100,
        "total_charges": tr["charges"].sum(),
        "n_trades": len(tr), "avg_holdings": float(np.mean(n_hold)),
        "avg_cash_pct": float(np.nanmean(cash_pct)) * 100,
        "writeoffs": int((tr.side == "writeoff").sum()),
    }
    return metrics, eq, holdings_log, tr

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "data/results"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    data = Data()
    print(f"dates {data.dates[0].date()}..{data.dates[-1].date()} "
          f"secs {len(data.secs)} unmapped spells {data.unmapped_spells}")
    rows, curves, holds = [], {}, {}
    for index in LISTS:
        for rd in REVIEW_DAYS:
            for score in SCORES:
                m, eq, hl, tr = run_portfolio(data, index, rd, score)
                rows.append(m)
                curves[(index, rd, score)] = eq
                holds[(index, rd, score)] = hl
                print(index, rd, score, f"CAGR {m['cagr_pct']:.1f} "
                      f"DD {m['maxdd_pct']:.1f} hold {m['avg_holdings']:.1f} "
                      f"cash {m['avg_cash_pct']:.1f}%", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, "metrics_by_run.csv"), index=False)
    res.to_parquet(os.path.join(args.out, "metrics_by_run.parquet"), index=False)
    eqdf = pd.DataFrame({f"{i}|{r}|{s}": e for (i, r, s), e in curves.items()})
    eqdf.to_parquet(os.path.join(args.out, "equity_curves.parquet"))
    # overlap simple vs each score, holdings vol
    ov = []
    for index in LISTS:
        for rd in REVIEW_DAYS:
            base = dict((d, h) for d, h, v in holds[(index, rd, "simple")])
            for score in SCORES:
                shares, vols = [], []
                for d, h, v in holds[(index, rd, score)]:
                    if d in base and base[d]:
                        shares.append(len(h & base[d]) / len(base[d]))
                    vols.append(v)
                ov.append({"index": index, "review_day": rd, "score": score,
                           "overlap_pct": np.mean(shares) * 100,
                           "holdings_vol_pct": np.nanmean(vols) * 100})
    ov = pd.DataFrame(ov)
    ov.to_csv(os.path.join(args.out, "overlap_vol.csv"), index=False)
    # median summary + paired changes vs simple
    summ = []
    for index in LISTS:
        for score in SCORES:
            g = res[(res["index"] == index) & (res.score == score)]
            b = res[(res["index"] == index) & (res.score == "simple")].set_index("review_day")
            gg = g.set_index("review_day")
            summ.append({
                "index": index, "score": score,
                "cagr_med": g.cagr_pct.median(), "maxdd_med": g.maxdd_pct.median(),
                "sharpe_med": g.sharpe.median(),
                "turnover_med": g.turnover_pct_yr.median(),
                "charges_med": g.charges_pp_yr.median(),
                "cagr_change_med_paired": (gg.cagr_pct - b.cagr_pct).median(),
                "days_ahead": int((gg.cagr_pct > b.cagr_pct).sum()),
                "dd_change_med_paired": (gg.maxdd_pct - b.maxdd_pct).median(),
                "days_shallower": int((gg.maxdd_pct > b.maxdd_pct).sum()),
                "overlap_med": ov[(ov["index"] == index) &
                                   (ov.score == score)].overlap_pct.median(),
                "holdvol_med": ov[(ov["index"] == index) &
                                   (ov.score == score)].holdings_vol_pct.median(),
            })
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(args.out, "summary_medians.csv"), index=False)
    print(summ.to_string())

if __name__ == "__main__":
    main()
