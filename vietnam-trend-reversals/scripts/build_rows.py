"""Universe, swings (k=2), landmark rows, blocks A-C. Independent implementation
from the paper; author seeds read as data (MIT, Luu & Pham Ngo)."""
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd

WORK = Path(os.environ.get("VN_WORK",
                 Path(__file__).resolve().parent.parent / "work"))
WORK.mkdir(parents=True, exist_ok=True)
DATA = WORK / "data"
SEEDS = DATA / "author_repo/dbt/seeds"
SAMPLE_START, SAMPLE_END = pd.Timestamp("2012-01-03"), pd.Timestamp("2026-11-20")
K = 2.0

# ---------- sessions (HOSE calendar from bulk HSX breadth) ----------
def sessions(panel_all):
    hsx = panel_all[panel_all.venue == "HSX"]
    cnt = hsx.groupby("date").size()
    sess = cnt[cnt > 50].index
    sess = sess[(sess >= "2011-01-01") & (sess <= SAMPLE_END)]
    return pd.DatetimeIndex(sorted(sess))

# ---------- universe intervals ----------
def universe():
    vn30 = pd.read_csv(SEEDS / "vn30_changes.csv", parse_dates=["effective_date"])
    banks = pd.read_csv(SEEDS / "bank_spells.csv",
                        parse_dates=["first_trade_date", "last_trade_date"])
    intervals = []  # ticker, start, end(exclusive), kind
    open_since = {}
    for _, r in vn30.sort_values("effective_date").iterrows():
        if r.action in ("initial", "add", "added"):
            open_since[r.ticker] = r.effective_date
        elif r.action in ("remove", "removed"):
            intervals.append((r.ticker, open_since.pop(r.ticker), r.effective_date, "vn30"))
        else:
            raise ValueError(r.action)
    for t, s in open_since.items():
        intervals.append((t, s, SAMPLE_END + pd.Timedelta(days=1), "vn30"))
    for _, r in banks.iterrows():
        end = (r.last_trade_date + pd.Timedelta(days=1)) if pd.notna(r.last_trade_date) \
            else SAMPLE_END + pd.Timedelta(days=1)
        intervals.append((r.ticker, r.first_trade_date, end, "bank"))
    return pd.DataFrame(intervals, columns=["ticker", "start", "end", "kind"]), banks

def in_universe(intervals, ticker, dates):
    """returns vn30_bool, bank_bool arrays aligned to dates"""
    v = np.zeros(len(dates), bool); b = np.zeros(len(dates), bool)
    d = dates.values
    for _, r in intervals[intervals.ticker == ticker].iterrows():
        m = (d >= np.datetime64(r.start)) & (d < np.datetime64(r.end))
        if r.kind == "vn30": v |= m
        else: b |= m
    return v, b

# ---------- swing state machine ----------
def swings_for_series(dates, close_adj, high_adj, low_adj):
    """Returns per-session state arrays + list of confirmed reversals.
    State after close t. theta_t uses ATR20(t-1)/P(t-1)."""
    n = len(close_adj)
    tr = np.full(n, np.nan)
    tr[1:] = np.maximum(high_adj[1:], close_adj[:-1]) - np.minimum(low_adj[1:], close_adj[:-1])
    atr = pd.Series(tr).rolling(20).mean().values  # atr[t] over t-19..t
    theta = np.full(n, np.nan)
    theta[1:] = K * atr[:-1] / close_adj[:-1]      # theta[t] from data to t-1
    atr_pct = atr / close_adj

    init = int(np.searchsorted(dates.values, np.datetime64("2011-10-01")))
    if init >= n: init = n - 1
    direction = np.zeros(n, int)          # 0 = not in swing
    age = np.full(n, np.nan); age_conf = np.full(n, np.nan)
    dist = np.full(n, np.nan); move = np.full(n, np.nan)
    swing_id = np.full(n, -1, int)
    swings = []  # dict: dir, start_idx, start_price, conf_idx, end_idx, extreme_idx...
    # pre-confirmation: track both extremes
    max_p, max_i = close_adj[init], init
    min_p, min_i = close_adj[init], init
    cur = None
    for t in range(init, n):
        p = close_adj[t]; th = theta[t]
        if cur is None:
            if p > max_p: max_p, max_i = p, t
            if p < min_p: min_p, min_i = p, t
            if np.isfinite(th):
                down = p <= max_p * (1 - th)
                up = p >= min_p * (1 + th)
                if down and up:
                    down = abs(p / max_p - 1) >= abs(p / min_p - 1); up = not down
                if down:
                    cur = dict(dir=-1, start_idx=max_i, start_price=max_p,
                               extreme=p, extreme_idx=t, conf_idx=t, end_idx=None)
                    swings.append(cur)
                elif up:
                    cur = dict(dir=1, start_idx=min_i, start_price=min_p,
                               extreme=p, extreme_idx=t, conf_idx=t, end_idx=None)
                    swings.append(cur)
        else:
            d = cur["dir"]
            confirmed = np.isfinite(th) and (
                (d == 1 and p <= cur["extreme"] * (1 - th)) or
                (d == -1 and p >= cur["extreme"] * (1 + th)))
            if confirmed:
                cur["end_idx"] = t
                cur = dict(dir=-d, start_idx=cur["extreme_idx"],
                           start_price=cur["extreme"], extreme=p, extreme_idx=t,
                           conf_idx=t, end_idx=None)
                swings.append(cur)
            else:
                if (d == 1 and p > cur["extreme"]) or (d == -1 and p < cur["extreme"]):
                    cur["extreme"], cur["extreme_idx"] = p, t
        if cur is not None:
            direction[t] = cur["dir"]
            age[t] = t - cur["start_idx"]
            age_conf[t] = t - cur["conf_idx"]
            if np.isfinite(th) and th > 0:
                dist[t] = cur["dir"] * (p / cur["extreme"] - 1) / th
                move[t] = cur["dir"] * (cur["extreme"] / cur["start_price"] - 1) / th
            swing_id[t] = len(swings) - 1
    return dict(theta=theta, atr_pct=atr_pct, tr=tr, direction=direction,
                age=age, age_conf=age_conf, dist=dist, move=move,
                swing_id=swing_id, swings=swings)

# ---------- price limits ----------
LIMITS = pd.read_csv(SEEDS / "price_limit_schedule.csv",
                     parse_dates=["valid_from", "valid_to"])
TICKS = pd.read_csv(SEEDS / "tick_size_schedule.csv",
                    parse_dates=["valid_from", "valid_to"])

def limit_features(df, venue_series):
    """df sorted by date for one ticker. Returns known, at_ceiling, at_floor."""
    dates = df.date.values
    close_raw = df.close_raw.values.astype(float)
    factor = (df.close_adj / df.close_raw).values
    ref = np.full(len(df), np.nan)
    ref[1:] = df.close_adj.values[:-1] / factor[1:]   # prev close / CA ratio
    known = np.zeros(len(df), bool)
    at_ceil = np.zeros(len(df), bool); at_floor = np.zeros(len(df), bool)
    for i in range(1, len(df)):
        venue = venue_series[i]
        if venue not in ("HSX", "HNX", "UPCOM") or not np.isfinite(ref[i]):
            continue
        if venue == "UPCOM":
            continue  # VWAP reference: unknown per paper
        if venue == "HNX" and dates[i] < np.datetime64("2013-07-30"):
            continue
        # normal-regime limit % from author seed schedule
        if venue == "HSX":
            pct = 0.05 if dates[i] < np.datetime64("2013-01-15") else 0.07
        else:
            pct = 0.07 if dates[i] < np.datetime64("2013-01-15") else 0.10
        # tick (thousand VND) from author seed schedule
        if venue == "HSX" and dates[i] >= np.datetime64("2016-09-12"):
            tick = 0.01 if ref[i] < 10 else (0.05 if ref[i] < 50 else 0.1)
        elif venue == "HSX":
            tick = 0.1 if ref[i] < 50 else (0.5 if ref[i] < 100 else 1.0)
        else:
            tick = 0.1
        ceil_ = np.floor(ref[i] * (1 + pct) / tick + 1e-9) * tick
        floor_ = np.ceil(ref[i] * (1 - pct) / tick - 1e-9) * tick
        known[i] = True
        at_ceil[i] = abs(close_raw[i] - ceil_) < 1e-6
        at_floor[i] = abs(close_raw[i] - floor_) < 1e-6
    return known, at_ceil, at_floor

VENUE_FALLBACK = {  # patch days: venue before HSX move
    "BCM": "UPCOM", "DGC": "UPCOM", "GVR": "UPCOM", "HVG": "HSX",
    "PVF": "HSX", "VPL": "HSX"}

def venue_for(ticker, df, banks):
    v = df.venue.values.copy()
    spells = banks[banks.ticker == ticker]
    for i, d in enumerate(df.date):
        if v[i] == "PATCH":
            m = spells[(spells.first_trade_date <= d) &
                       ((spells.last_trade_date.isna()) | (spells.last_trade_date >= d))]
            v[i] = m.exchange.iloc[0] if not m.empty else VENUE_FALLBACK.get(ticker, "HSX")
    return v

# ---------- local block C ----------
def local_block(panel_all, sess):
    hsx = panel_all[panel_all.venue == "HSX"].copy()
    hsx = hsx.sort_values(["ticker", "date"])
    hsx["prev_close"] = hsx.groupby("ticker").close_raw.shift(1)
    hsx["chg"] = np.sign(hsx.close_raw - hsx.prev_close)
    g = hsx.groupby("date").chg
    adv = g.apply(lambda s: (s > 0).sum()); dec = g.apply(lambda s: (s < 0).sum())
    advance = adv / (adv + dec)
    out = pd.DataFrame(index=sess)
    out["advance_share"] = advance.reindex(sess)
    for sym, col in [("VNINDEX", "vnindex"), ("VN30INDEX", "vn30")]:
        rows = json.loads((DATA / f"patch/{sym}.json").read_text())
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df.Ngay, format="%d/%m/%Y")
        df = df.sort_values("date").drop_duplicates("date")
        s = df.set_index("date")
        out[col + "_ret"] = np.log(s.GiaDongCua / s.GiaDongCua.shift(1)).reindex(sess)
        if sym == "VNINDEX":
            mv = s.GiaTriKhopLenh.astype(float)
            out["matched_value_rel_20"] = (mv / mv.rolling(20).mean()).reindex(sess)
            # index swing on its own sessions from Oct 2011
            sub = s[s.index <= SAMPLE_END]
            st = swings_for_series(sub.index, sub.GiaDongCua.values.astype(float),
                                   sub.GiaCaoNhat.values.astype(float),
                                   sub.GiaThapNhat.values.astype(float))
            idx = pd.DataFrame({"date": sub.index, "idx_swing_dir": st["direction"],
                                "idx_swing_age": st["age"], "idx_swing_dist": st["dist"]})
            idx = idx.set_index("date").reindex(sess)
            out[["idx_swing_dir", "idx_swing_age", "idx_swing_dist"]] = idx
    return out.reset_index().rename(columns={"index": "date"})

def main():
    panel_all = pd.read_parquet(WORK / "panel_all.parquet")
    panel = pd.read_parquet(WORK / "panel_universe.parquet")
    sess = sessions(panel_all)
    sess_pos = {d: i for i, d in enumerate(sess)}
    print("HOSE sessions 2011-2026:", len(sess), sess.min(), sess.max())
    intervals, banks = universe()
    tickers = sorted(set(intervals.ticker))
    local = local_block(panel_all, sess)
    local.to_parquet(WORK / "local_block.parquet")

    # Table 1 universe stock-days
    sample_sess = sess[(sess >= SAMPLE_START) & (sess <= SAMPLE_END)]
    rows = []
    swing_records = []
    counts = dict(universe=0, priced=0, hist250=0, survival=0,
                  universe_bank=0, universe_vn30=0, priced_bank=0, priced_vn30=0,
                  hist_bank=0, hist_vn30=0, surv_bank=0, surv_vn30=0)
    for ticker in tickers:
        df = panel[panel.ticker == ticker].sort_values("date").reset_index(drop=True)
        df = df[df.date <= SAMPLE_END].reset_index(drop=True)
        v_all, b_all = in_universe(intervals, ticker, sample_sess)
        counts["universe"] += int((v_all | b_all).sum())
        counts["universe_bank"] += int(b_all.sum())
        counts["universe_vn30"] += int(v_all.sum())
        if df.empty:
            print(ticker, "no prices"); continue
        st = swings_for_series(df.date, df.close_adj.values.astype(float),
                               df.high_adj.values.astype(float),
                               df.low_adj.values.astype(float))
        for sw in st["swings"]:
            if sw["end_idx"] is not None:
                swing_records.append(dict(
                    ticker=ticker, dir=sw["dir"],
                    start_date=df.date.iloc[sw["start_idx"]],
                    conf_date=df.date.iloc[sw["conf_idx"]],
                    end_date=df.date.iloc[sw["end_idx"]],
                    length=sw["end_idx"] - sw["start_idx"],
                    lag=sw["end_idx"] - sw["extreme_idx"]))
        venue = venue_for(ticker, df, banks)
        known, at_ceil, at_floor = limit_features(df, venue)
        close = df.close_adj.values.astype(float)
        logret = np.full(len(df), np.nan); logret[1:] = np.log(close[1:] / close[:-1])
        def ret_h(h):
            r = np.full(len(df), np.nan); r[h:] = np.log(close[h:] / close[:-h]); return r
        diffs = np.diff(close, prepend=np.nan)
        gains = pd.Series(np.where(diffs > 0, diffs, 0.0)).rolling(14).mean().values
        losses = pd.Series(np.where(diffs < 0, -diffs, 0.0)).rolling(14).mean().values
        rsi = np.where(losses == 0, np.where(gains > 0, 100.0, 50.0),
                       100 - 100 / (1 + gains / np.where(losses == 0, np.nan, losses)))
        vol = df.volume.values.astype(float)
        vol_rel = vol / pd.Series(vol).rolling(20).mean().values
        def roll5(x): return pd.Series(x.astype(float)).rolling(5).sum().values
        ret5, ret20 = ret_h(5), ret_h(20)
        up5, dn5, kn5 = roll5(at_ceil), roll5(at_floor), roll5(known)
        v_df, b_df = in_universe(intervals, ticker, df.date)
        in_uni = v_df | b_df
        prior = np.arange(len(df))  # priced sessions strictly before t
        sess_idx = np.array([sess_pos.get(d, -1) for d in df.date])
        for i in range(len(df)):
            d = df.date.iloc[i]
            if d < SAMPLE_START or not in_uni[i]:
                continue
            counts["priced"] += 1
            counts["priced_bank"] += int(b_df[i]); counts["priced_vn30"] += int(v_df[i])
            if prior[i] < 250:
                continue
            counts["hist250"] += 1
            counts["hist_bank"] += int(b_df[i]); counts["hist_vn30"] += int(v_df[i])
            if st["direction"][i] == 0:
                continue
            counts["survival"] += 1
            counts["surv_bank"] += int(b_df[i]); counts["surv_vn30"] += int(v_df[i])
            sw = st["swings"][st["swing_id"][i]]
            D = (sw["end_idx"] - i) if sw["end_idx"] is not None else np.inf
            # censoring: consecutive future priced sessions in universe,
            # before >=5-session halt, to sample end
            C = 0; j = i + 1; prev_sess = sess_idx[i]
            while j < len(df) and df.date.iloc[j] <= SAMPLE_END:
                if sess_idx[j] >= 0 and prev_sess >= 0 and sess_idx[j] - prev_sess - 1 >= 5:
                    break
                if not in_uni[j]:
                    break
                C += 1; prev_sess = sess_idx[j]; j += 1
                if C >= D:
                    break
            T = min(D, C); event = int(D <= C)
            rows.append(dict(
                ticker=ticker, date=d, year=d.year, is_bank=bool(b_df[i]),
                is_vn30=bool(v_df[i]), T=T, event=event, D=D if np.isfinite(D) else np.nan,
                swing_end_date=df.date.iloc[sw["end_idx"]] if sw["end_idx"] is not None else pd.NaT,
                swing_dir=st["direction"][i], swing_age=st["age"][i],
                log_age=np.log1p(st["age"][i]), swing_age_conf=st["age_conf"][i],
                swing_move=st["move"][i], swing_dist=st["dist"][i], theta=st["theta"][i],
                ret_1=logret[i], ret_5=ret5[i], ret_20=ret20[i],
                atr_pct=st["atr_pct"][i], rsi_14=rsi[i], vol_rel_20=vol_rel[i],
                limit_up_hits_5=up5[i], limit_down_hits_5=dn5[i],
                limit_known_5=kn5[i] / 5.0,
                close_at_limit=float(at_ceil[i] or at_floor[i]),
                close_adj=close[i], extreme=sw["extreme"],
                tr_hist=tuple(st["tr"][max(0, i-19):i+1]) if i >= 19 else None,
                pool_idx=i))
    rows = pd.DataFrame(rows)
    rows = rows.merge(local, on="date", how="left")
    print(counts)
    print("rows", len(rows), "stocks", rows.ticker.nunique(),
          "dev", (rows.year <= 2016).sum(), "test", (rows.year >= 2017).sum())
    print("censored", (rows.event == 0).mean(), "median D event",
          rows.loc[rows.event == 1, "T"].median())
    sw = pd.DataFrame(swing_records)
    sw_sample = sw[(sw.end_date >= SAMPLE_START) & (sw.end_date <= SAMPLE_END)]
    print("reversals in sample", len(sw_sample), sw_sample.dir.value_counts().to_dict(),
          "median length", sw_sample.length.median())
    rows.to_parquet(WORK / "rows.parquet")
    sw.to_parquet(WORK / "swings.parquet")
    json.dump(counts, open(WORK / "table1_counts.json", "w"), indent=1)
    # per-ticker price series for RW pools
    panel.to_parquet(WORK / "panel_universe.parquet")

if __name__ == "__main__":
    main()
