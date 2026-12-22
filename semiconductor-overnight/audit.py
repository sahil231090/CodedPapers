#!/usr/bin/env python3
"""Coverage audit + manifest numbers (sanity counts only, no regressions).
Writes data/audit_summary.csv and prints tables used in MANIFEST.md:
- US tickers by group/year with prices (prev close >=$5 screen approx applied
  in analysis; here raw availability), semi names per year
- Asia semi constituent coverage per country-year (prices present)
- Tiingo roster delisted tech-ish names missing from Yahoo universe
  (assetType=Stock, endDate in 2010-2025, exchange NASDAQ/NYSE/NYSE MKT;
  full list data/missing_delisted_us.csv - classification unknown, so this
  is an upper-bound survivorship audit, semi subset curated separately)
"""
import os
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(BASE, "data")

# Curated delisted US semi/semi-equip names 2010-2025 absent from Yahoo panel
DELISTED_SEMI_CURATED = [
    ("XLNX", "Xilinx", 2022), ("ALTR", "Altera", 2015), ("BRCM", "Broadcom (old)", 2016),
    ("LLTC", "Linear Technology", 2017), ("MXIM", "Maxim Integrated", 2021),
    ("CY", "Cypress Semiconductor", 2020), ("IDTI", "Integrated Device Tech", 2019),
    ("CAVM", "Cavium", 2018), ("QLGC", "QLogic", 2016), ("EMKR", "EMCORE", 2024),
    ("CREE", "Cree/Wolfspeed old ticker", 2021), ("FSL", "Freescale", 2015),
    ("ATML", "Atmel", 2016), ("ISIL", "Intersil", 2017), ("SMOD", "SMART Modular", 2011),
    ("OVTI", "OmniVision", 2016), ("SPIL-ADR", "n/a", 2018), ("ESIO", "Electro Scientific", 2025),
    ("CCMP", "Cabot Microelectronics/CMC", 2022), ("BRKS", "Brooks Automation/Azenta", 2022),
    ("NVLS", "Novellus", 2012), ("VSEA", "Varian Semiconductor", 2011),
("AMCC", "Applied Micro", 2017),
    ("PMCS", "PMC-Sierra", 2016), ("EXAR", "Exar", 2017), ("MSCC", "Microsemi", 2018),
    ("ZRAN", "Zoran", 2011), ("TRID", "Trident Microsystems", 2012),
    ("SNDK", "SanDisk (old)", 2016), ("OCZ", "OCZ Technology", 2013),
]


def main():
    uni = pd.read_csv(os.path.join(D, "us_universe.csv"))
    us = pd.read_parquet(os.path.join(D, "prices_us.parquet"),
                         columns=["ticker", "date", "close", "open", "adjclose"])
    us["year"] = us.date.dt.year
    m = us.merge(uni[["yahoo_ticker", "group"]], left_on="ticker",
                 right_on="yahoo_ticker", how="left")
    cov = (m[m.year.between(2010, 2025)].groupby(["group", "year"]).ticker.nunique()
           .unstack(0).fillna(0).astype(int))
    print("US tickers with prices by group/year:"); print(cov.to_string())
    cov.to_csv(os.path.join(D, "audit_us_coverage_by_year.csv"))

    asia = pd.read_parquet(os.path.join(D, "prices_asia_europe.parquet"),
                           columns=["ticker", "date", "close"])
    tw = pd.read_parquet(os.path.join(D, "prices_tw_delisted_finmind.parquet"),
                         columns=["ticker", "date", "close"])
    asia = pd.concat([asia, tw], ignore_index=True)
    asia["year"] = asia.date.dt.year
    cons = pd.read_csv(os.path.join(D, "asia_europe_constituents.csv"))
    semi = cons[(cons.region == "asia") & (cons.group == "semi")]
    have = set(zip(asia.ticker, asia.year))
    semi = semi.assign(has_price=[(t, y) in have for t, y in zip(semi.ticker, semi.year)])
    # ASE old/new: 3711 backfilled by Yahoo, 2311 FinMind - both present
    acov = semi.groupby(["country", "year"]).has_price.agg(["sum", "count"]).reset_index()
    print("\nAsia semi constituent coverage (have/target):")
    print(acov.pivot(index="year", columns="country", values="sum").to_string())
    print("missing constituent-years:")
    print(semi[~semi.has_price][["country", "company", "ticker", "year"]].to_string())
    semi.to_csv(os.path.join(D, "audit_asia_semi_coverage.csv"), index=False)

    roster = pd.read_csv(os.path.join(D, "tiingo_roster.csv"))
    roster["endDate"] = pd.to_datetime(roster.endDate, errors="coerce")
    roster["startDate"] = pd.to_datetime(roster.startDate, errors="coerce")
    delisted = roster[(roster.assetType == "Stock") &
                      roster.exchange.isin(["NASDAQ", "NYSE", "NYSE MKT", "AMEX"]) &
                      roster.endDate.between("2010-01-01", "2025-12-31") &
                      (roster.startDate <= "2025-12-31")]
    delisted = delisted[~delisted.ticker.isin(set(uni.ticker))]
    delisted.sort_values("endDate").to_csv(
        os.path.join(D, "missing_delisted_us.csv"), index=False)
    print(f"\nTiingo delisted US stocks 2010-2025 not in universe: {len(delisted)} "
          "(all industries; upper bound)")
    pd.DataFrame(DELISTED_SEMI_CURATED, columns=["ticker", "company", "delisted_year"]) \
        .to_csv(os.path.join(D, "missing_delisted_semi_curated.csv"), index=False)

    for f in sorted(os.listdir(D)):
        p = os.path.join(D, f)
        if os.path.isfile(p):
            print(f, os.path.getsize(p))


if __name__ == "__main__":
    main()
