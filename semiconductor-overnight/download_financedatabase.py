#!/usr/bin/env python3
"""FinanceDatabase (github.com/JerBouma/FinanceDatabase, free) equities
classification per exchange. Current taxonomy only: no PIT/dates/prices,
market_cap is a bucket. industry_group='Semiconductors' ~ GICS 4530.
Outputs data/financedatabase_equities.csv (US+Asia+Europe exchanges) and
data/financedatabase_crosscheck.csv vs our US universe groups."""
import io, os
import pandas as pd
import requests

BASE = os.path.dirname(os.path.abspath(__file__))
EXCHANGES = ["NMS", "NYQ", "ASE", "TAI", "TWO", "JPX", "KSC", "KOE",
             "AMS", "GER", "PAR", "MIL", "EBS", "LSE", "CPH", "STO", "MCE"]
URL = "https://raw.githubusercontent.com/JerBouma/FinanceDatabase/main/database/equities/{}.csv"


def main():
    frames = []
    for ex in EXCHANGES:
        r = requests.get(URL.format(ex), timeout=60)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text), dtype=str)
        df["fd_exchange_file"] = ex
        frames.append(df)
        semi = (df.industry_group == "Semiconductors").sum()
        print(ex, len(df), "semi", semi, "delisted", (df.delisted == "True").sum())
    fd = pd.concat(frames, ignore_index=True)
    fd.to_csv(os.path.join(BASE, "data", "financedatabase_equities.csv"), index=False)

    uni = pd.read_csv(os.path.join(BASE, "data", "us_universe.csv"))
    us = fd[fd.fd_exchange_file.isin(["NMS", "NYQ", "ASE"])].copy()
    m = uni.merge(us[["symbol", "sector", "industry_group", "industry",
                      "market_cap", "delisted", "isin", "cusip"]],
                  left_on="ticker", right_on="symbol", how="left",
                  suffixes=("", "_fd"))
    m.to_csv(os.path.join(BASE, "data", "financedatabase_crosscheck.csv"), index=False)
    print("\nuniverse matched in FD:", m.symbol.notna().sum(), "/", len(m))
    print(pd.crosstab(m.group, m.industry_group.fillna("(unmatched)")).to_string())
    extra_semi = us[(us.industry_group == "Semiconductors") &
                    ~us.symbol.isin(set(uni.ticker))]
    print("\nFD US semi not in universe:", len(extra_semi),
          "delisted:", (extra_semi.delisted == "True").sum())
    print(extra_semi[["symbol", "name", "exchange", "market_cap", "delisted"]]
          .to_string())
    extra_semi.to_csv(os.path.join(BASE, "data", "financedatabase_extra_us_semi.csv"),
                      index=False)


if __name__ == "__main__":
    main()
