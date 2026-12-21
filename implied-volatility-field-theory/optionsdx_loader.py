#!/usr/bin/env python3
"""
Load OptionsDX end-of-day option chains into the format fit_spx_vol_surface.py
expects: one row per option per day with columns
    date, expiry, strike, cp, price, forward, rate, iv

OptionsDX raw files are "wide": one row per (quote date, expiry, strike) with
the call and put side by side, and bracketed, space-padded headers like
    [QUOTE_DATE], [EXPIRE_DATE], [DTE], [UNDERLYING_LAST], [STRIKE],
    [C_BID], [C_ASK], [C_IV], ..., [P_BID], [P_ASK], [P_IV], ...
Downloads arrive as monthly .7z archives (sometimes .zip) of .txt/.csv files.

OptionsDX gives spot (UNDERLYING_LAST) but no forward and no rate, both of
which the fit needs (forward for normalised moneyness, rate for the
variance-swap scale). We recover both per (date, expiry) from put-call parity,
    C_mid - P_mid = exp(-rT) * (F - K),
by robustly regressing (C_mid - P_mid) on K over near-the-money strikes:
slope = -discount factor, intercept = discount * F.

Usage:
    # point it at downloaded files, folders, or archives, any mix
    python optionsdx_loader.py ~/Downloads/spx_2021.7z ~/Downloads/spx_2022.7z \
        -o spx_options.parquet
    python fit_spx_vol_surface.py spx_options.parquet

    # or from Python
    from optionsdx_loader import load_optionsdx
    df = load_optionsdx(["spx_2021/", "spx_2022/", "spx_2023/"])

Notes:
  - .7z support needs py7zr (pip install py7zr); .zip/.csv/.txt work as-is.
    Alternatively extract the archives yourself and pass the folder.
  - If you accidentally feed it an intraday file, only the last snapshot of
    each day is kept, so EOD and intraday files can be mixed safely.
  - iv_source="vendor" (default) keeps OptionsDX's IV. iv_source="mid" drops
    the iv column so the fit code inverts Black-76 from mid prices instead --
    more consistent with the parity forward, but noisier in the wings where
    closing quotes are stale.
"""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# columns we need from the wide raw file (headers normalised before lookup)
_RAW_COLS = ["QUOTE_DATE", "QUOTE_TIME_HOURS", "UNDERLYING_LAST", "EXPIRE_DATE",
             "DTE", "STRIKE",
             "C_BID", "C_ASK", "C_IV", "C_VOLUME",
             "P_BID", "P_ASK", "P_IV", "P_VOLUME"]


# ------------------------------------------------------------------ file IO
def _normalise_header(name: str) -> str:
    return str(name).strip().strip("[]").strip().upper()


def _read_one_csv(source) -> pd.DataFrame:
    """Read one OptionsDX csv/txt (path or file-like), needed columns only."""
    head = pd.read_csv(source, nrows=0, skipinitialspace=True)
    if hasattr(source, "seek"):
        source.seek(0)
    rename = {c: _normalise_header(c) for c in head.columns}
    usecols = [c for c in head.columns if rename[c] in _RAW_COLS]
    df = pd.read_csv(source, usecols=usecols, skipinitialspace=True,
                     low_memory=False)
    return df.rename(columns=rename)


def _iter_frames(path: Path):
    """Yield raw DataFrames from a csv/txt file, a zip/7z archive, or a folder."""
    if path.is_dir():
        for child in sorted(path.rglob("*")):
            if child.is_file() and child.suffix.lower() in (
                    ".csv", ".txt", ".zip", ".7z"):
                yield from _iter_frames(child)
    elif path.suffix.lower() in (".csv", ".txt"):
        yield _read_one_csv(path)
    elif path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            for name in zf.namelist():
                if name.lower().endswith((".csv", ".txt")):
                    yield _read_one_csv(io.BytesIO(zf.read(name)))
    elif path.suffix.lower() == ".7z":
        try:
            import py7zr
        except ImportError as e:
            raise ImportError(
                f"{path.name} is a .7z archive: `pip install py7zr`, or "
                "extract it yourself and pass the folder instead.") from e
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            with py7zr.SevenZipFile(path) as zf:
                zf.extractall(path=tmp)
            for child in sorted(Path(tmp).rglob("*")):
                if child.is_file() and child.suffix.lower() in (".csv", ".txt"):
                    yield _read_one_csv(child)
    else:
        raise ValueError(f"Don't know how to read {path}")


# ------------------------------------------------------------------ parity
def _parity_forward_rate(day_exp: pd.DataFrame) -> tuple[float, float]:
    """
    Recover (forward, rate) for one (date, expiry) from put-call parity:
    C_mid - P_mid = disc * (F - K). Robust line fit over near-ATM strikes.
    Falls back to (spot, 0.0) when there aren't enough clean pairs.
    """
    spot = float(day_exp["spot"].iloc[0])
    T = float(day_exp["T"].iloc[0])
    g = day_exp.dropna(subset=["c_mid", "p_mid"])
    g = g[(g.strike.between(0.9 * spot, 1.1 * spot))
          & (g.c_spread < 0.25 * g.c_mid + 1.0)
          & (g.p_spread < 0.25 * g.p_mid + 1.0)]
    if len(g) < 5 or T <= 0:
        return spot, 0.0
    K, y = g.strike.values, (g.c_mid - g.p_mid).values
    # iteratively reweighted least squares (Huber-ish) -- closing quotes in
    # the wings are stale, so downweight outliers rather than trusting OLS
    w = np.ones(len(K))
    for _ in range(5):
        A = np.vstack([np.ones(len(K)), K]).T
        coef, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
        resid = y - A @ coef
        scale = 1.4826 * np.median(np.abs(resid - np.median(resid))) + 1e-9
        w = 1.0 / np.maximum(1.0, np.abs(resid) / (2.0 * scale))
    intercept, slope = coef
    disc = -slope
    if not (0.85 < disc < 1.02):
        return spot, 0.0
    forward = intercept / disc
    rate = float(np.clip(-np.log(disc) / T, -0.01, 0.12))
    if not (0.8 * spot < forward < 1.25 * spot):
        return spot, 0.0
    return float(forward), rate


# ------------------------------------------------------------------ loader
def load_optionsdx(paths, *, iv_source: str = "vendor",
                   min_dte: float = 10, max_dte: float = 330,
                   moneyness: tuple[float, float] = (0.5, 1.6),
                   max_rel_spread: float = 1.0) -> pd.DataFrame:
    """
    Load OptionsDX EOD chains from files/folders/archives into long format.

    Filters (defaults chosen for the vol-surface fit, which uses 1-9 month
    maturities and |x| <= 0.8): DTE in [10, 330] days, strike/spot in
    [0.5, 1.6], two-sided quotes with (ask-bid)/mid <= max_rel_spread,
    vendor IV in (0.01, 3) when iv_source="vendor".
    """
    frames = [f for p in paths for f in _iter_frames(Path(p).expanduser())]
    if not frames:
        raise ValueError(f"No OptionsDX files found under {paths}")
    raw = pd.concat(frames, ignore_index=True)

    raw["date"] = pd.to_datetime(raw["QUOTE_DATE"])
    raw["expiry"] = pd.to_datetime(raw["EXPIRE_DATE"])
    raw = raw.rename(columns={"UNDERLYING_LAST": "spot", "STRIKE": "strike"})
    for c in ["spot", "strike", "DTE", "C_BID", "C_ASK", "C_IV",
              "P_BID", "P_ASK", "P_IV"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw = raw.dropna(subset=["date", "expiry", "spot", "strike"])
    raw["T"] = (raw.expiry - raw.date).dt.days / 365.25

    # intraday files have several snapshots per day: keep the last one
    if "QUOTE_TIME_HOURS" in raw and raw.groupby(
            ["date", "expiry", "strike"]).size().max() > 1:
        raw["QUOTE_TIME_HOURS"] = pd.to_numeric(
            raw["QUOTE_TIME_HOURS"], errors="coerce").fillna(16.0)
        raw = (raw.sort_values("QUOTE_TIME_HOURS")
                  .drop_duplicates(["date", "expiry", "strike"], keep="last"))

    raw = raw[raw.DTE.between(min_dte, max_dte)
              & (raw.strike / raw.spot).between(*moneyness)].copy()
    raw["c_mid"] = (raw.C_BID + raw.C_ASK) / 2
    raw["p_mid"] = (raw.P_BID + raw.P_ASK) / 2
    raw["c_spread"] = raw.C_ASK - raw.C_BID
    raw["p_spread"] = raw.P_ASK - raw.P_BID

    # forward + rate per (date, expiry) from put-call parity
    parity = (raw.groupby(["date", "expiry"])
                 .apply(lambda g: pd.Series(
                     _parity_forward_rate(g), index=["forward", "rate"])))
    raw = raw.join(parity, on=["date", "expiry"])

    # melt call/put sides into long format
    sides = []
    for cp, pfx in (("C", "C"), ("P", "P")):
        side = pd.DataFrame({
            "date": raw.date, "expiry": raw.expiry, "strike": raw.strike,
            "cp": cp,
            "bid": raw[f"{pfx}_BID"], "ask": raw[f"{pfx}_ASK"],
            "iv": raw[f"{pfx}_IV"],
            "forward": raw.forward, "rate": raw.rate, "spot": raw.spot,
        })
        sides.append(side)
    df = pd.concat(sides, ignore_index=True)
    df["price"] = (df.bid + df.ask) / 2

    ok = ((df.bid >= 0) & (df.ask > df.bid) & (df.price > 0)
          & ((df.ask - df.bid) / df.price <= max_rel_spread))
    if iv_source == "vendor":
        ok &= df.iv.between(0.01, 3.0)
    elif iv_source == "mid":
        df = df.drop(columns=["iv"])     # fit code inverts Black-76 instead
    else:
        raise ValueError('iv_source must be "vendor" or "mid"')
    df = df[ok].drop(columns=["bid", "ask", "spot"])
    return df.sort_values(["date", "expiry", "strike", "cp"]).reset_index(
        drop=True)


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Convert OptionsDX EOD chains to fit-ready long format")
    ap.add_argument("inputs", nargs="+",
                    help="OptionsDX files, folders, or .zip/.7z archives")
    ap.add_argument("-o", "--output", default="spx_options.parquet",
                    help="output .parquet or .csv (default spx_options.parquet)")
    ap.add_argument("--iv-source", choices=["vendor", "mid"], default="vendor")
    args = ap.parse_args()

    df = load_optionsdx(args.inputs, iv_source=args.iv_source)
    if args.output.endswith(".parquet"):
        df.to_parquet(args.output, index=False)
    else:
        df.to_csv(args.output, index=False)
    print(f"{len(df):,} option-days | {df.date.nunique()} trading days "
          f"({df.date.min().date()} to {df.date.max().date()}) | "
          f"{df.expiry.nunique()} expiries -> {args.output}")
    print("next: python fit_spx_vol_surface.py", args.output)


if __name__ == "__main__":
    main()
