#!/usr/bin/env python3
"""Write constituents/classification tables:
data/asia_constituents.csv - one row per constituent-year (paper Table A1
semi) plus fixed non-tech/Europe rows flagged fixed=True.
data/us_classification.csv - universe merged with SEC SIC/incorporation and
download status (run after download_prices.py + download_sec.py).
"""
import os
import pandas as pd
from asia_constituents import ASIA_SEMI, ASIA_NONTECH_FIXED, EUROPE_SEMI_FIXED, EUROPE_NONTECH_FIXED

BASE = os.path.dirname(os.path.abspath(__file__))


def main():
    rows = []
    for country, name, ticker, ranges, note in ASIA_SEMI:
        for a, b in ranges:
            for y in range(a, b + 1):
                rows.append(dict(region="asia", country=country, company=name,
                                 ticker=ticker, group="semi", year=y, fixed=False, note=note))
    for group, lst, region in [("nontech_fixed", ASIA_NONTECH_FIXED, "asia"),
                               ("semi_fixed", EUROPE_SEMI_FIXED, "europe"),
                               ("nontech_fixed", EUROPE_NONTECH_FIXED, "europe")]:
        for country, name, ticker in lst:
            for y in range(2010, 2026):
                rows.append(dict(region=region, country=country, company=name,
                                 ticker=ticker, group=group, year=y, fixed=True, note=""))
    # Samsung in fixed-43 semi per paper Panel B (all years) - flag separately
    for y in range(2010, 2026):
        rows.append(dict(region="asia", country="KR", company="Samsung Electronics",
                         ticker="005930.KS", group="semi_fixed43", year=y, fixed=True,
                         note="fixed-43 Panel B; main portfolio only 2010-2014"))
    df = pd.DataFrame(rows).sort_values(["region", "group", "country", "year", "company"])
    df.to_csv(os.path.join(BASE, "data", "asia_europe_constituents.csv"), index=False)
    print(df.groupby(["region", "group", "country"]).size().to_dict())
    semi = df[(df.region == "asia") & (df.group == "semi")]
    print("asia semi constituent-years per country-year (target 10):")
    print(semi.groupby(["country", "year"]).size().unstack(0).to_string())

    uni_path = os.path.join(BASE, "data", "us_universe.csv")
    if os.path.exists(uni_path):
        uni = pd.read_csv(uni_path)
        sec_path = os.path.join(BASE, "data", "us_sec_classification.csv")
        if os.path.exists(sec_path):
            uni = uni.merge(pd.read_csv(sec_path), on="ticker", how="left",
                            suffixes=("", "_sec"))
        log_path = os.path.join(BASE, "data", "download_log_us.csv")
        if os.path.exists(log_path):
            log = pd.read_csv(log_path)[["ticker", "status", "rows", "first", "last"]]
            uni = uni.merge(log, left_on="yahoo_ticker", right_on="ticker",
                            how="left", suffixes=("", "_dl")).drop(columns=["ticker_dl"])
        uni.to_csv(os.path.join(BASE, "data", "us_classification.csv"), index=False)
        print("us_classification", uni.shape)


if __name__ == "__main__":
    main()
