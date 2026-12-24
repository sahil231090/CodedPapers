"""Build universe price panel from CafeF bulk raw+adjusted + per-ticker patch.

Inputs (work/data/, see DATA.md): bulk zips extracted,
patch/{SYM}.json from fetch_patch.py, author seeds (read as data, MIT).
Output: work/panel_all.parquet + work/panel_universe.parquet.
"""
import os
import json
import numpy as np
from pathlib import Path
import numpy as np
import pandas as pd

DATA = WORK / "data"
WORK = Path(os.environ.get("VN_WORK",
                 Path(__file__).resolve().parent.parent / "work"))
WORK.mkdir(parents=True, exist_ok=True)
SEEDS = DATA / "author_repo/dbt/seeds"

def read_bulk(kind):
    frames = []
    for venue in ["HSX", "HNX", "UPCOM"]:
        if kind == "raw":
            f = DATA / f"raw/CafeF.RAW_{venue}.Upto20.11.2026.csv"
        else:
            f = DATA / f"adj/CafeF.{venue}.Upto20.11.2026.csv"
        df = pd.read_csv(f, encoding="utf-8-sig")
        df.columns = ["ticker", "date", "open", "high", "low", "close", "volume"]
        df["venue"] = venue
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    return df

def main():
    raw = read_bulk("raw").rename(columns={c: c + "_raw" for c in
                                 ["open", "high", "low", "close"]})
    adj = read_bulk("adj").rename(columns={c: c + "_adj" for c in
                                 ["open", "high", "low", "close"]})
    print("raw rows", len(raw), "adj rows", len(adj))
    # dedupe ticker-date within each (venue moves can duplicate): keep venue
    # with max volume
    for df in (raw, adj):
        df.sort_values("volume", inplace=True)
        df.drop_duplicates(["ticker", "date"], keep="last", inplace=True)
    panel = raw.merge(adj.drop(columns=["volume", "venue"]),
                      on=["ticker", "date"], how="outer", indicator=True)
    print(panel["_merge"].value_counts().to_dict())
    panel = panel.drop(columns="_merge")

    # universe tickers
    vn30 = pd.read_csv(SEEDS / "vn30_changes.csv", parse_dates=["effective_date"])
    banks = pd.read_csv(SEEDS / "bank_spells.csv",
                        parse_dates=["first_trade_date", "last_trade_date"])
    uni_tickers = sorted(set(vn30.ticker) | set(banks.ticker))
    print("universe tickers ever", len(uni_tickers))

    # patch rows (per-ticker CafeF history): fill missing ticker-dates only
    patch_frames = []
    for f in sorted((DATA / "patch").glob("*.json")):
        sym = f.stem
        if sym in ("VNINDEX", "VN30INDEX") or sym.endswith("_vci"):
            continue
        rows = json.loads(f.read_text())
        if not rows:
            continue
        df = pd.DataFrame(rows)
        df["ticker"] = sym
        df["date"] = pd.to_datetime(df["Ngay"], format="%d/%m/%Y")
        df = df.rename(columns={"GiaMoCua": "open_raw", "GiaCaoNhat": "high_raw",
                                "GiaThapNhat": "low_raw", "GiaDongCua": "close_raw",
                                "GiaDieuChinh": "close_adj", "GiaThamChieu": "ref_price",
                                "KhoiLuongKhopLenh": "volume",
                                "GiaTriKhopLenh": "matched_value"})
        factor = df["close_adj"] / df["close_raw"]
        for c in ["open", "high", "low"]:
            df[c + "_adj"] = df[c + "_raw"] * factor
        df["venue"] = "PATCH"
        patch_frames.append(df[["ticker", "date", "open_raw", "high_raw",
                                "low_raw", "close_raw", "volume", "venue",
                                "open_adj", "high_adj", "low_adj", "close_adj",
                                "ref_price", "matched_value"]])

    # HVG via VCI (CafeF per-ticker empty for this delisted mover); adjusted
    # prices in VND, raw set = adjusted (factor unknown)
    vci_file = DATA / "patch/HVG_vci.json"
    if vci_file.exists():
        d = json.loads(vci_file.read_text())[0]
        df = pd.DataFrame({"date": pd.to_datetime([int(x) for x in d["t"]], unit="s"),
                           "open_adj": np.array(d["o"]) / 1000, "high_adj": np.array(d["h"]) / 1000,
                           "low_adj": np.array(d["l"]) / 1000, "close_adj": np.array(d["c"]) / 1000,
                           "volume": d["v"]})
        df["ticker"] = "HVG"; df["venue"] = "PATCH"
        for c in ["open", "high", "low", "close"]:
            df[c + "_raw"] = df[c + "_adj"]
        df["ref_price"] = np.nan; df["matched_value"] = np.nan
        patch_frames.append(df[["ticker", "date", "open_raw", "high_raw",
                                "low_raw", "close_raw", "volume", "venue",
                                "open_adj", "high_adj", "low_adj", "close_adj",
                                "ref_price", "matched_value"]])
    if patch_frames:
        patch = pd.concat(patch_frames, ignore_index=True)
        patch = patch[patch.date <= "2026-11-20"]
        before = len(panel)
        panel = pd.concat([panel, patch], ignore_index=True)
        panel.sort_values(["ticker", "date"], inplace=True)
        # bulk wins over patch on duplicate ticker-date
        panel["is_patch"] = (panel.venue == "PATCH").astype(int)
        panel.sort_values(["ticker", "date", "is_patch"], inplace=True)
        panel.drop_duplicates(["ticker", "date"], keep="first", inplace=True)
        print(f"patch rows offered {len(patch)}, panel {before}->{len(panel)}")

    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    panel.to_parquet(WORK / "panel_all.parquet")
    up = panel[panel.ticker.isin(uni_tickers)].copy()
    up.to_parquet(WORK / "panel_universe.parquet")
    print("universe panel rows", len(up), "tickers", up.ticker.nunique())
    print(up.groupby("ticker").date.agg(["min", "max", "count"]).to_string())

if __name__ == "__main__":
    main()
