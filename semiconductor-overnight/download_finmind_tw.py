#!/usr/bin/env python3
"""FinMind (anonymous, free) Taiwan daily prices for delisted constituents
Yahoo no longer serves: 2311 ASE old, 3474 Inotera, 2325 SPIL, 3658 Hermes.
Prices are UNADJUSTED (no adjclose); total-return adjustment from FinMind
dividend/ex-rights datasets is a later step - flagged in manifest.
Output: data/prices_tw_delisted_finmind.parquet (same schema as Yahoo panel,
adjclose = close, source column added)."""
import os, time
import pandas as pd
import requests

BASE = os.path.dirname(os.path.abspath(__file__))
CODES = {"2311": "Advanced Semiconductor Eng (old)", "3474": "Inotera Memories",
         "2325": "Siliconware Precision", "3658": "Hermes Microvision"}

frames = []
for code, name in CODES.items():
    r = requests.get("https://api.finmindtrade.com/api/v4/data", params={
        "dataset": "TaiwanStockPrice", "data_id": code,
        "start_date": "2009-01-01", "end_date": "2025-12-31"}, timeout=60)
    r.raise_for_status()
    data = r.json()["data"]
    df = pd.DataFrame(data)
    out = pd.DataFrame({
        "ticker": f"{code}.TW", "date": pd.to_datetime(df["date"]),
        "open": df["open"].replace(0, pd.NA), "high": df["max"], "low": df["min"],
        "close": df["close"], "volume": df["Trading_Volume"],
        "adjclose": df["close"], "currency": "TWD", "exchange": "TAI/TPEx (FinMind)",
        "long_name": name, "source": "finmind_unadjusted"})
    frames.append(out)
    print(code, name, len(out), out.date.min().date(), out.date.max().date())
    time.sleep(1)
panel = pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"])
panel.to_parquet(os.path.join(BASE, "data", "prices_tw_delisted_finmind.parquet"), index=False)
print("rows", len(panel))
