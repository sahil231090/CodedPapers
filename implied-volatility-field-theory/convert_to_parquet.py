#!/usr/bin/env python3
"""Convert OptionsDX SPX .7z archives to one Parquet file per quarter.

Long format, one row per option per day, ALL raw fields preserved
(bid/ask/last/size/volume/IV/Greeks), no quote filtering, plus:
  price   = (bid + ask) / 2
  forward, rate = recovered per (date, expiry) from put-call parity
                  (see optionsdx_loader.py)
Columns: date, expiry, dte, spot, strike, cp, bid, ask, price, last,
         size, volume, iv, delta, gamma, vega, theta, rho, forward, rate

Usage: python convert_to_parquet.py data/*.7z -o data/parquet/
Writes spx_eod_2021q1.parquet ... spx_eod_2023q4.parquet (the combined
2021q1_2 archive is split by quote-date quarter).
"""
import argparse
import io
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from optionsdx_loader import _normalise_header, _parity_forward_rate

SIDE_FIELDS = ["BID", "ASK", "LAST", "SIZE", "VOLUME", "IV",
               "DELTA", "GAMMA", "VEGA", "THETA", "RHO"]


def read_all(source) -> pd.DataFrame:
    df = pd.read_csv(source, skipinitialspace=True, low_memory=False)
    return df.rename(columns={c: _normalise_header(c) for c in df.columns})


def iter_raw(path: Path):
    if path.suffix.lower() == ".7z":
        import py7zr
        with tempfile.TemporaryDirectory() as tmp:
            with py7zr.SevenZipFile(path) as zf:
                zf.extractall(path=tmp)
            for child in sorted(Path(tmp).rglob("*")):
                if child.is_file() and child.suffix.lower() in (".csv", ".txt"):
                    yield read_all(child)
    elif path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            for name in zf.namelist():
                if name.lower().endswith((".csv", ".txt")):
                    yield read_all(io.BytesIO(zf.read(name)))
    else:
        yield read_all(path)


def to_long(raw: pd.DataFrame) -> pd.DataFrame:
    raw["date"] = pd.to_datetime(raw["QUOTE_DATE"])
    raw["expiry"] = pd.to_datetime(raw["EXPIRE_DATE"])
    raw = raw.rename(columns={"UNDERLYING_LAST": "spot", "STRIKE": "strike",
                              "DTE": "dte"})
    num = ["spot", "strike", "dte"] + [f"{p}_{f}" for p in "CP"
                                       for f in SIDE_FIELDS]
    for c in num:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw = raw.dropna(subset=["date", "expiry", "spot", "strike"])
    raw["T"] = (raw.expiry - raw.date).dt.days / 365.25
    raw["c_mid"] = (raw.C_BID + raw.C_ASK) / 2
    raw["p_mid"] = (raw.P_BID + raw.P_ASK) / 2
    raw["c_spread"] = raw.C_ASK - raw.C_BID
    raw["p_spread"] = raw.P_ASK - raw.P_BID
    parity = (raw.groupby(["date", "expiry"])
                 .apply(lambda g: pd.Series(_parity_forward_rate(g),
                                            index=["forward", "rate"])))
    raw = raw.join(parity, on=["date", "expiry"])
    sides = []
    for cp in "CP":
        side = pd.DataFrame({
            "date": raw.date, "expiry": raw.expiry, "dte": raw.dte,
            "spot": raw.spot, "strike": raw.strike, "cp": cp,
            "forward": raw.forward, "rate": raw.rate,
            **{f.lower(): raw[f"{cp}_{f}"] for f in SIDE_FIELDS},
        })
        sides.append(side)
    df = pd.concat(sides, ignore_index=True)
    df["price"] = (df.bid + df.ask) / 2
    cols = ["date", "expiry", "dte", "spot", "strike", "cp", "bid", "ask",
            "price", "last", "size", "volume", "iv", "delta", "gamma",
            "vega", "theta", "rho", "forward", "rate"]
    return df[cols].sort_values(
        ["date", "expiry", "strike", "cp"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("-o", "--outdir", default="parquet")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    quarters: dict[str, list[pd.DataFrame]] = {}
    for inp in args.inputs:
        for raw in iter_raw(Path(inp)):
            df = to_long(raw)
            key = df.date.dt.year.astype(str) + "q" + df.date.dt.quarter.astype(str)
            for k, g in df.groupby(key):
                quarters.setdefault(k, []).append(g)
        print("read", inp, flush=True)
    for k in sorted(quarters):
        df = (pd.concat(quarters[k], ignore_index=True)
                .sort_values(["date", "expiry", "strike", "cp"])
                .reset_index(drop=True))
        path = out / f"spx_eod_{k}.parquet"
        df.to_parquet(path, index=False, compression="zstd")
        print(f"{path}  {len(df):,} rows  {df.date.nunique()} days  "
              f"{df.date.min().date()}..{df.date.max().date()}  "
              f"{path.stat().st_size/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
