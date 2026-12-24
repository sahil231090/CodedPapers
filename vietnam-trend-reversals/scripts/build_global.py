"""Build Block D (global overnight, 14 features) for the Vietnam
trend-reversal replication (Luu & Pham Ngo, SSRN 7760838), Phase 2 A.

Reads raw downloads in work/global_raw/ (see
fetch_global.py) and session dates from
work/local_block.parquet union rows.parquet dates;
writes work/global_block.parquet (date + 14
features, one row per session date, capped at sample end 2026-11-20)
and global_validation.json alongside it. The union matters: rows
contains 8 dates absent from local_block (2018-01-23/24, 2023-01-06,
09, 10, 11, 12, 2023-08-26; 262 survival rows; HOSE traded
2023-01-06..12, so local_block has a gap there). Using the union as
the session calendar guarantees every survival row merges and never
looks ahead (decision = 09:00 on the next union date).

Timing (paper Sections 3.4-3.5, Table S3): row date t is a HOSE session;
the decision is 09:00 Asia/Ho_Chi_Minh on the next HOSE session. For each
series, level = last observation public strictly before the decision,
prev level = last observation public strictly before 09:00 VN on t
(the previous row's decision). Returns = log(level/prev), changes =
level-prev, level features = level. When HOSE is closed while other
markets trade, the change cumulates since the last Vietnamese session
automatically. If no new observation became public in the window the
return/change is exactly 0 (level carried forward).

Availability (available_at, market-local close; DST via zoneinfo):
  spx, nasdaq   16:00 America/New_York on obs date
  vix           16:15 America/New_York
  ust10         18:00 America/New_York (Treasury par-yield posting)
  dxy, gold     17:00 America/New_York (futures session break)
  brent         18:00 America/New_York
  hsi           16:10 Asia/Hong_Kong
  sse           15:00 Asia/Shanghai
  usdvnd/usdcny 00:00 Europe/London on obs date + 1 (end of London day;
                Yahoo FX bar timestamp is 00:00 London at the start of
                the dated day, close is that day's last price)
  gpr           Wednesday after the next Monday, 00:00 America/New_York
                (see below)

Yahoo bar dates are the timestamp date in the exchange timezone
(meta.exchangeTimezoneName); close is used (adjclose == close for all
nine series in the fetched vintage). Null closes (e.g. DXY Sunday bars)
are dropped; the as-of join then carries the previous observation.
Yahoo USD/VND also contains scale-error bad ticks (e.g. 2013-07-08
open 21018, close 21.175; 2014-04-30 close 3210 vs open 20863) that
would put +-6.9 log returns into usdvnd_ret. For the two managed FX
series only, a bar is dropped if |log(close/open)| > 0.05 -- a
bar-internal check needing no future data, and impossible for a
band-limited currency in one London day (6 USD/VND bars, 1 USD/CNY bar
in the fetched vintage; dropped dates are recorded in the validation
JSON). No other series is cleaned: their extremes are real (Brent
2020-04-21, HSI 2024-10-08, ...). The remaining USD/VND close noise
(frequent +-1.5-2% one-day reversals in Yahoo's close) is left as the
authors' source presumably had it.

Gold roll windows: GC=F is a continuous front-month series with no
contract identifier, so roll days cannot be read off directly. In the
fetched vintage, pre-2020 volume is only reported at realistic scale
(~50k-390k vs a ~100 median) on exactly two days per roll, five rolls a
year in late Jan/Mar/May/Jul/Nov -- the months before the Feb/Apr/Jun/
Aug/Dec COMEX delivery months (the thin Oct contract is skipped; Dec is
front from Aug to Nov). Those days are exactly the 3rd-last and 2nd-last
GC=F trading days of the roll month: the calendar rule reproduces
82 of 83 pre-2020 volume-spike (>20k) days with no false positives (the
exception is 2011-09-28, vol 21k). Post-2020 Yahoo reports normal volume
every day, so the same calendar rule is extrapolated. gold_ret is set
missing when any roll-window bar became public in the row's window
[09:00 VN on t, decision). This is an approximation of the paper's
"missing in roll windows"; ~10 bars/year, affecting ~2-4% of rows.

GPR availability: the paper (Section 3.5) says the index "is updated
weekly, so a day's value is taken as public only from the Wednesday
after the next Monday". Implemented literally: for a value dated d,
take the first Monday strictly after d, then the Wednesday of that
week, at 00:00 America/New_York. This equals a weekly-batch reading
(Monday update containing values through the preceding Sunday, public
the Wednesday after): lags run 3 days (Sunday values) to 9 days
(Monday values). The GPR file is a single latest vintage; pre-~2021
values are pseudo-real-time (paper Section 3.6 disclosure).

The last HOSE session in local_block is 2026-11-20 (Friday); its next
session is taken as Monday 2026-11-23 for the decision time. Feature
dates are capped at 2026-11-20; raw data fetched beyond that is used
only where it became public before a capped row's decision (the
overnight window of the final row).

GPR .xls is legacy BIFF: parsed via xlrd if available, else converted
with LibreOffice (soffice) to CSV. No author code is executed; series
and availability rules are from the paper and the authors' seed table
read as data.
"""
import csv
import io
import os
import json
import subprocess
import tempfile
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

WORK = Path(os.environ.get("VN_WORK",
                 Path(__file__).resolve().parent.parent / "work"))
WORK.mkdir(parents=True, exist_ok=True)
RAW = WORK / "global_raw"
SAMPLE_END = pd.Timestamp("2026-11-20")
VN = ZoneInfo("Asia/Ho_Chi_Minh")

# series_id -> (available local time, tz, day offset from obs date)
AVAIL = {
    "spx": (time(16, 0), "America/New_York", 0),
    "nasdaq": (time(16, 0), "America/New_York", 0),
    "dxy": (time(17, 0), "America/New_York", 0),
    "gold": (time(17, 0), "America/New_York", 0),
    "brent": (time(18, 0), "America/New_York", 0),
    "hsi": (time(16, 10), "Asia/Hong_Kong", 0),
    "sse": (time(15, 0), "Asia/Shanghai", 0),
    "usdvnd": (time(0, 0), "Europe/London", 1),
    "usdcny": (time(0, 0), "Europe/London", 1),
    "vix": (time(16, 15), "America/New_York", 0),
    "ust10": (time(18, 0), "America/New_York", 0),
    # gpr handled separately
}
YAHOO_IDS = ["spx", "nasdaq", "dxy", "gold", "brent", "hsi", "sse",
             "usdvnd", "usdcny"]
FEATURES = ["spx_ret", "nasdaq_ret", "hsi_ret", "sse_ret", "dxy_ret",
            "usdvnd_ret", "usdcny_ret", "gold_ret", "brent_ret",
            "vix_level", "vix_chg", "ust10_chg", "gpr_level", "gpr_chg"]


DROPPED_FX = {}


def load_yahoo(sid):
    d = json.loads((RAW / f"yahoo_{sid}.json").read_text())
    r = d["chart"]["result"][0]
    tz = ZoneInfo(r["meta"]["exchangeTimezoneName"])
    q = r["indicators"]["quote"][0]
    dates = [datetime.fromtimestamp(ts, tz).date() for ts in r["timestamp"]]
    df = pd.DataFrame({"obs_date": pd.to_datetime(dates),
                       "value": q["close"], "open": q["open"],
                       "volume": q["volume"]})
    df = df.dropna(subset=["value"]).drop_duplicates("obs_date", keep="last")
    if sid in ("usdvnd", "usdcny"):
        bad = (np.log(df["value"] / df["open"]).abs() > 0.05)
        DROPPED_FX[sid] = [str(d.date()) for d in df.loc[bad, "obs_date"]]
        df = df[~bad]
    return df.drop(columns=["open"]) \
             .sort_values("obs_date").reset_index(drop=True)


def load_fred(sid):
    """FRED csv if present, else the official-source fallback raw file
    (CBOE VIX close for vix; Treasury BC_10YEAR XML for ust10 -- see
    fetch_global.py; FRED was unreachable from this VM on 2026-12-24)."""
    fred_path = RAW / f"fred_{sid}.csv"
    if fred_path.exists():
        rows = list(csv.reader(io.StringIO(fred_path.read_text())))
        recs = [(r[0], float(r[1])) for r in rows[1:]
                if len(r) >= 2 and r[1] not in (".", "")]
        df = pd.DataFrame(recs, columns=["obs_date", "value"])
        df["obs_date"] = pd.to_datetime(df["obs_date"])
    elif sid == "vix":
        raw = pd.read_csv(RAW / "cboe_vix.csv")
        df = pd.DataFrame({
            "obs_date": pd.to_datetime(raw["DATE"], format="%m/%d/%Y"),
            "value": pd.to_numeric(raw["CLOSE"], errors="coerce")}).dropna()
    else:
        import re
        recs = []
        for path in sorted(RAW.glob("treasury_ust10_*.xml")):
            text = path.read_text()
            for entry in re.findall(r"<entry>.*?</entry>", text, re.S):
                d = re.search(r"<d:NEW_DATE[^>]*>(\d{4}-\d{2}-\d{2})", entry)
                v = re.search(r"<d:BC_10YEAR[^>]*>([\d.]+)<", entry)
                if d and v:
                    recs.append((d.group(1), float(v.group(1))))
        df = pd.DataFrame(recs, columns=["obs_date", "value"])
        df["obs_date"] = pd.to_datetime(df["obs_date"])
    df["volume"] = np.nan
    return df.drop_duplicates("obs_date", keep="last") \
             .sort_values("obs_date").reset_index(drop=True)


def load_gpr():
    """Daily GPR (GPRD column) from the legacy .xls, via xlrd or soffice."""
    path = RAW / "gpr_daily_recent.xls"
    try:
        import xlrd  # noqa
        raw = pd.read_excel(path, engine="xlrd")
    except ImportError:
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(["soffice", "--headless", "--norestore",
                            "--convert-to", "csv", "--outdir", td,
                            str(path)], check=True, capture_output=True,
                           timeout=300)
            csv_path = next(Path(td).glob("*.csv"))
            raw = pd.read_csv(csv_path)
    cols = {str(c).strip().upper(): c for c in raw.columns}
    date_col = next(c for k, c in cols.items() if "DATE" in k or k == "DAY")
    gpr_col = cols.get("GPRD") or cols.get("GPR")
    if gpr_col is None:
        raise RuntimeError(f"no GPRD column in {list(raw.columns)}")
    # GPR dates are YYYYMMDD integers in the fetched vintage.
    dates = raw[date_col].astype(str).str.strip().str.replace(r"\.0$", "",
                                                                regex=True)
    parsed = pd.to_datetime(dates, format="%Y%m%d", errors="coerce")
    if parsed.isna().mean() > 0.5:
        parsed = pd.to_datetime(dates, errors="coerce")
    df = pd.DataFrame({"obs_date": parsed,
                       "value": pd.to_numeric(raw[gpr_col],
                                              errors="coerce")})
    df = df.dropna().drop_duplicates("obs_date", keep="last")
    # GPRD == 0 is a missing-value code, not a reading (2025-02-09 = 0
    # between 131.9 and 121.0; one other in 1997). Drop those obs; the
    # as-of join then carries the previous day's value for that week.
    df = df[df["value"] != 0]
    df["volume"] = np.nan
    return df.sort_values("obs_date").reset_index(drop=True), \
        [str(c) for c in raw.columns]


def available_at(sid, obs_dates):
    """UTC timestamps at which each observation became public."""
    if sid == "gpr":
        # First Monday strictly after d, then that week's Wednesday,
        # 00:00 America/New_York.
        dow = obs_dates.dt.day_of_week  # Mon=0
        to_next_mon = (7 - dow) % 7
        to_next_mon = to_next_mon.replace(0, 7)  # Monday -> next Monday
        wed = obs_dates + pd.to_timedelta(to_next_mon + 2, unit="D")
        local = [datetime.combine(d.date(), time(0, 0),
                                  tzinfo=ZoneInfo("America/New_York"))
                 for d in wed]
    else:
        t, tzname, offset = AVAIL[sid]
        tz = ZoneInfo(tzname)
        local = [datetime.combine((d + pd.Timedelta(days=offset)).date(),
                                  t, tzinfo=tz) for d in obs_dates]
    return pd.DatetimeIndex([x.astimezone(timezone.utc) for x in local])


def gold_roll_dates(gold):
    """3rd-last and 2nd-last GC=F trading days of Jan/Mar/May/Jul/Nov."""
    roll = set()
    g = gold.copy()
    g["ym"] = g["obs_date"].dt.to_period("M")
    for ym, grp in g.groupby("ym"):
        if ym.month in (1, 3, 5, 7, 11) and len(grp) >= 3:
            roll.update(grp["obs_date"].iloc[-3:-1])
    return roll


def asof_levels(df, avail_utc, decision_utc):
    """Last value (and obs index) with available_at < each decision."""
    idx = np.searchsorted(avail_utc.values, decision_utc.values,
                          side="left") - 1
    vals = np.where(idx >= 0, df["value"].values[np.maximum(idx, 0)], np.nan)
    return vals, idx


def main():
    local = pd.read_parquet(WORK / "local_block.parquet", columns=["date"])
    rows_dates_all = pd.read_parquet(WORK / "rows.parquet",
                                     columns=["date"])["date"].unique()
    sessions = pd.DatetimeIndex(local["date"]).union(
        pd.DatetimeIndex(rows_dates_all)).sort_values()
    sessions = sessions[sessions <= SAMPLE_END]
    # Decision = 09:00 VN next session; last session's next is assumed
    # the next weekday (2026-11-23, Monday; no VN holiday then).
    next_sessions = list(sessions[1:])
    nxt = sessions[-1] + pd.Timedelta(days=1)
    while nxt.day_of_week >= 5:
        nxt += pd.Timedelta(days=1)
    next_sessions.append(nxt)
    next_sessions = pd.DatetimeIndex(next_sessions)

    def to_utc(dates):
        return pd.DatetimeIndex(
            [datetime.combine(d.date(), time(9, 0), tzinfo=VN)
             .astimezone(timezone.utc) for d in dates])

    decision_utc = to_utc(next_sessions)   # for row t
    prev_decision_utc = to_utc(sessions)   # 09:00 VN on t itself

    series = {sid: load_yahoo(sid) for sid in YAHOO_IDS}
    series["vix"] = load_fred("vix")
    series["ust10"] = load_fred("ust10")
    series["gpr"], gpr_cols = load_gpr()

    out = pd.DataFrame({"date": sessions})
    audit = {}   # sid -> (obs_date used at decision, at prev decision)
    roll_dates = gold_roll_dates(series["gold"])

    for sid, df in series.items():
        avail = available_at(sid, df["obs_date"])
        assert avail.is_monotonic_increasing, sid
        lvl, idx = asof_levels(df, avail, decision_utc)
        prev, pidx = asof_levels(df, avail, prev_decision_utc)
        audit[sid] = (df["obs_date"].values[np.maximum(idx, 0)],
                      df["obs_date"].values[np.maximum(pidx, 0)], idx, pidx,
                      avail)
        with np.errstate(divide="ignore", invalid="ignore"):
            ret = np.log(lvl / prev)
        chg = lvl - prev
        if sid in ("vix", "gpr"):
            out[f"{sid}_level"] = lvl
            out[f"{sid}_chg"] = chg
        elif sid == "ust10":
            out["ust10_chg"] = chg
        elif sid == "gold":
            # Missing if a roll-window bar became public in the window.
            is_roll = df["obs_date"].isin(roll_dates).values
            # roll bars with avail in [prev_decision, decision)
            lo = np.searchsorted(avail.values, prev_decision_utc.values,
                                 side="left")
            hi = np.searchsorted(avail.values, decision_utc.values,
                                 side="left")
            roll_cum = np.concatenate([[0], np.cumsum(is_roll)])
            in_window = roll_cum[hi] - roll_cum[lo] > 0
            out["gold_ret"] = np.where(in_window, np.nan, ret)
            audit["gold_roll_in_window"] = in_window
        else:
            out[f"{sid}_ret"] = ret

    out = out[["date"] + FEATURES]
    out.to_parquet(WORK / "global_block.parquet", index=False)

    # ---------------- validation ----------------
    rows = pd.read_parquet(WORK / "rows.parquet", columns=["date"])
    rows_dates = pd.DatetimeIndex(rows["date"].unique()).sort_values()
    sub = out[out["date"].isin(rows_dates)].copy()
    row_counts = rows["date"].value_counts()
    val = {"sessions": len(out), "date_first": str(out.date.min().date()),
           "date_last": str(out.date.max().date()),
           "rows_dates": len(rows_dates),
           "rows_dates_first": str(rows_dates.min().date()),
           "rows_dates_last": str(rows_dates.max().date()),
           "gpr_columns": gpr_cols, "dropped_fx_bad_ticks": DROPPED_FX,
           "series": {}, "features_on_rows_dates": {},
           "spot_checks": {}}
    for sid, df in series.items():
        val["series"][sid] = {
            "obs": len(df),
            "obs_first": str(df.obs_date.min().date()),
            "obs_last": str(df.obs_date.max().date()),
            "value_last": float(df.value.iloc[-1])}
    for f in FEATURES:
        s = sub[f]
        w = row_counts.reindex(sub["date"]).values
        val["features_on_rows_dates"][f] = {
            "missing_dates": int(s.isna().sum()),
            "missing_pct_dates": round(100 * s.isna().mean(), 3),
            "missing_survival_rows": int(w[s.isna().values].sum()),
            "zero_pct": round(100 * (s == 0).mean(), 2),
            "mean": float(s.mean()), "sd": float(s.std()),
            "min": float(s.min()), "max": float(s.max()),
            "p1": float(s.quantile(0.01)), "p99": float(s.quantile(0.99))}

    # No-look-ahead assertions over the whole block: every observation
    # used became public strictly before its decision; the next
    # observation (if any) did not.
    for sid, entry in audit.items():
        if sid == "gold_roll_in_window":
            continue
        od, pod, idx, pidx, avail = entry
        used = idx >= 0
        assert (avail.values[idx[used]] < decision_utc.values[used]).all(), sid
        nxt_ok = idx + 1 < len(avail)
        assert (avail.values[idx[nxt_ok] + 1]
                >= decision_utc.values[nxt_ok]).all(), sid

    # Spot checks: obs dates actually used, for a few known dates.
    def spot(sid, t):
        i = sessions.get_loc(pd.Timestamp(t))
        od, pod, idx, pidx, avail = audit[sid]
        return {"row_t": t, "obs_used": str(pd.Timestamp(od[i]).date()),
                "prev_obs": str(pd.Timestamp(pod[i]).date())}
    for t in ["2020-03-16", "2016-06-24", "2024-10-08", "2025-01-24",
              "2025-11-27", "2026-11-20"]:
        if pd.Timestamp(t) in sessions:
            val["spot_checks"][t] = {
                sid: spot(sid, t)
                for sid in ["spx", "hsi", "sse", "usdvnd", "gpr"]}
            r = out[out.date == t].iloc[0]
            val["spot_checks"][t]["features"] = {
                f: (None if pd.isna(r[f]) else float(r[f]))
                for f in ["spx_ret", "hsi_ret", "sse_ret", "usdvnd_ret",
                          "vix_level", "vix_chg", "gpr_level", "gpr_chg"]}
    val["gold_roll_bars_per_year"] = {
        str(y): int(sum(1 for d in roll_dates if d.year == y))
        for y in range(2012, 2027)}
    val["gold_missing_rows_dates"] = int(sub["gold_ret"].isna().sum())

    (WORK / "global_validation.json").write_text(json.dumps(val, indent=2))
    print(out.shape, out.date.min(), out.date.max())
    print(sub[FEATURES].isna().sum().to_string())
    print(json.dumps(val["spot_checks"], indent=2))


if __name__ == "__main__":
    main()
