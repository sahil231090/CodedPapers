"""Regenerate the notebook's small derived extracts in ../data/.

Run this AFTER rebuilding the full panels (see DATA.md): it reads the
landmark rows from $VN_WORK/rows.parquet (default ../work/rows.parquet)
and writes four tiny CSVs that let vietnam_trend_reversals.ipynb execute
end-to-end from a fresh clone, with no market-data download:

  data/distance_bin_rates.csv  test-year (2017-2026) reversal rate by
                               distance-to-threshold bin and horizon
  data/coverage_by_year.csv    landmark rows / stocks / bank & VN30
                               shares by year (+ censored, dev/test)
  data/vcb_example.csv         Vietcombank (VCB) Mar-Apr 2024 worked
                               example: 40 sessions of derived swing
                               state (extreme, theta, distance, age)
  data/km_counts.csv           Kaplan-Meier event/censor counts by
                               duration T and swing direction, plus
                               median T / theta summary rows

These are derived aggregates and one small worked-example slice, not
raw market data: the underlying CafeF/Yahoo/etc. series are not
redistributed (see DATA.md, Licensing). Rebuilding the full panels
from the public sources and re-running this script regenerates the
extracts; small differences are expected if a later CafeF vintage
restates history.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("VN_WORK", HERE.parent / "work"))
OUT = HERE.parent / "data"


def main():
    rows = pd.read_parquet(WORK / "rows.parquet")
    rows["date"] = pd.to_datetime(rows["date"])
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"rows {len(rows):,}  stocks {rows.ticker.nunique()}  "
          f"{rows.date.min().date()} .. {rows.date.max().date()}")

    # 1. distance bins, test years (notebook cell 1b)
    test = rows[rows.year >= 2017].copy()
    test["dist_bin"] = pd.cut(
        test.swing_dist, [-1, -.8, -.6, -.4, -.2, 0],
        labels=["(-1,-.8]", "(-.8,-.6]", "(-.6,-.4]", "(-.4,-.2]", "(-.2,0]"])
    recs = []
    for lab, g in test.groupby("dist_bin", observed=True):
        rec = {"dist_bin": lab, "n_rows": len(g)}
        for h in [1, 5, 10, 20]:
            rec[f"rate_{h}"] = float(((g["T"] <= h) & (g.event == 1)).mean())
        recs.append(rec)
    pd.DataFrame(recs).to_csv(OUT / "distance_bin_rates.csv", index=False)

    # 2. coverage by year (notebook section 2 + assertions)
    cov = rows.groupby("year").agg(
        rows=("ticker", "size"), stocks=("ticker", "nunique"),
        banks=("is_bank", "mean"), vn30=("is_vn30", "mean"),
        censored=("event", lambda s: 1 - s.mean())).reset_index()
    cov["stocks_total"] = rows.ticker.nunique()
    cov.to_csv(OUT / "coverage_by_year.csv", index=False)

    # 3. VCB worked example (notebook section 3)
    ex = rows[(rows.ticker == "VCB") & (rows.date >= "2024-03-01")
              & (rows.date <= "2024-04-30")].sort_values("date")
    ex[["date", "swing_dir", "swing_age", "swing_dist", "theta",
        "close_adj", "extreme", "T"]].to_csv(OUT / "vcb_example.csv",
                                             index=False)

    # 4. Kaplan-Meier counts (notebook section 3b): events and total
    #    exits (events + censored) at each duration, by direction.
    #    The notebook recomputes S(h) from these counts exactly as it
    #    would from the full rows.
    recs = []
    for direction, g in [("all", rows),
                         ("up", rows[rows.swing_dir == 1]),
                         ("down", rows[rows.swing_dir == -1])]:
        counts = g.groupby("T").event.agg(events="sum", exits="count")
        for t, r in counts.iterrows():
            recs.append({"direction": direction, "T": int(t),
                         "events": int(r.events), "exits": int(r.exits),
                         "n_rows": len(g)})
    pd.DataFrame(recs).to_csv(OUT / "km_counts.csv", index=False)

    # 5. one-row summary for printed medians
    pd.DataFrame([{
        "n_rows": len(rows), "n_stocks": rows.ticker.nunique(),
        "dev_rows": int((rows.year < 2017).sum()),
        "test_rows": int((rows.year >= 2017).sum()),
        "censored_share": float(1 - rows.event.mean()),
        "median_T": float(rows["T"].median()),
        "median_theta": float(rows.theta.median()),
        "date_min": rows.date.min().date(), "date_max": rows.date.max().date(),
    }]).to_csv(OUT / "summary.csv", index=False)

    for f in sorted(OUT.glob("*.csv")):
        print(f"wrote data/{f.name}  {f.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
