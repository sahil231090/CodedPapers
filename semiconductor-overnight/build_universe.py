#!/usr/bin/env python3
"""US universe + classification (free sources).

Base: S&P 500/400/600 constituent lists (Wikipedia) with current GICS sector /
sub-industry - a documented cap vs paper's all NYSE/Nasdaq >=$300m universe.
Plus curated US-incorporated semiconductor additions outside S&P 1500.
Groups (paper): semi = GICS 4530 (Semiconductors / Semiconductor Materials
& Equipment sub-industries), hardware = 4520, software = 4510 (sub-industry
mapping below), nontech = sector != Information Technology. Other IT
(4510/4520/4530 excluded, e.g. IT services, comm equipment is 4520) kept as
'other_tech' for completeness.
Also downloads Tiingo supported-tickers roster (PIT incl. delisted) for the
survivorship audit. SEC SIC/incorporation/shares in download_sec.py.
Outputs: data/us_universe.csv, data/tiingo_roster.csv
"""
import io, os, zipfile
import pandas as pd
import requests

BASE = os.path.dirname(os.path.abspath(__file__))
H = {"User-Agent": "Mozilla/5.0 (research; semiconductor-overnight replication)"}

SOFTWARE_SUB = {"Application Software", "Systems Software", "Home Entertainment Software"}
HARDWARE_SUB = {"Communications Equipment", "Consumer Electronics",
                "Electronic Components", "Electronic Equipment & Instruments",
                "Electronic Manufacturing Services", "Technology Distributors",
                "Technology Hardware, Storage & Peripherals"}
SEMI_SUB = {"Semiconductors", "Semiconductor Materials & Equipment"}

# Curated US-incorporated semi/semi-equipment names outside S&P 1500 (current
# GICS 4530 as far as known; foreign-incorporated ADR names excluded per paper:
# no TSM/ASML/ARM/STM/UMC/GFS/CRDO/CAMT/NVMI/HIMX/SIMO/TSEM/ASX/AOSL).
SEMI_ADDITIONS = ["AEHR", "ALAB", "AMKR", "ATOM", "CEVA", "COHU", "DIOD", "ENTG",
                  "ESIO", "FEIM", "FORM", "GSIT", "ICHR", "INTT", "KLIC", "KOPN",
                  "LSCC", "MKSI", "MXL", "NEON", "NVTS", "OLED", "PDFS", "PI",
                  "PLAB", "POWI", "QUIK", "RMBS", "SITM", "SLAB", "SMTC", "SYNA",
                  "TACT", "UCTT", "VECO", "VSH", "WOLF"]
HARDWARE_ADDITIONS = ["ANET", "CIEN", "LITE", "SMCI", "PSTG"]
SOFTWARE_ADDITIONS = ["CRWD", "DDOG", "FTNT", "MDB", "PANW", "SNOW", "ZS"]


def group_of(sector, sub):
    if sub in SEMI_SUB:
        return "semi"
    if sub in SOFTWARE_SUB:
        return "software"
    if sub in HARDWARE_SUB:
        return "hardware"
    if sector == "Information Technology":
        return "other_tech"
    return "nontech"


def wiki_list(url, index_name):
    html = requests.get(url, headers=H, timeout=60).text
    t = pd.read_html(io.StringIO(html))[0]
    out = pd.DataFrame({
        "ticker": t["Symbol"].astype(str).str.strip(),
        "company": t["Security"], "gics_sector": t["GICS Sector"],
        "gics_subindustry": t["GICS Sub-Industry"], "index_membership": index_name,
        "cik": t["CIK"] if "CIK" in t.columns else None})
    return out


def main():
    frames = [
        wiki_list("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", "SP500"),
        wiki_list("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies", "SP400"),
        wiki_list("https://en.wikipedia.org/wiki/List_of_S%26P_600_companies", "SP600"),
    ]
    uni = pd.concat(frames, ignore_index=True)
    uni["group"] = [group_of(s, sub) for s, sub in zip(uni.gics_sector, uni.gics_subindustry)]
    uni["source"] = "wikipedia_sp1500"
    adds = []
    for tickers, grp in [(SEMI_ADDITIONS, "semi"), (HARDWARE_ADDITIONS, "hardware"),
                         (SOFTWARE_ADDITIONS, "software")]:
        for t in tickers:
            if t not in set(uni.ticker):
                adds.append(dict(ticker=t, company="", gics_sector="Information Technology",
                                 gics_subindustry="(curated addition)", index_membership="",
                                 cik=None, group=grp, source="curated_addition"))
    uni = pd.concat([uni, pd.DataFrame(adds)], ignore_index=True)
    uni = uni.drop_duplicates("ticker").sort_values(["group", "ticker"])
    # Yahoo symbol: BRK.B -> BRK-B etc.
    uni["yahoo_ticker"] = uni.ticker.str.replace(".", "-", regex=False)
    os.makedirs(os.path.join(BASE, "data"), exist_ok=True)
    uni.to_csv(os.path.join(BASE, "data", "us_universe.csv"), index=False)
    uni.rename(columns={"yahoo_ticker": "ticker_yahoo"}).assign(
        ticker=uni.yahoo_ticker)[["ticker"]].to_csv(
        os.path.join(BASE, "data", "tickers_us.csv"), index=False)
    print(uni.groupby(["group"]).size().to_dict(), "total", len(uni))
    print(uni[uni.group == "semi"].ticker.tolist())

    # Tiingo roster (free, no key): PIT tickers incl delisted
    r = requests.get("https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip",
                     headers=H, timeout=120)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        name = z.namelist()[0]
        roster = pd.read_csv(z.open(name))
    roster.to_csv(os.path.join(BASE, "data", "tiingo_roster.csv"), index=False)
    print("tiingo roster", roster.shape, list(roster.columns))


if __name__ == "__main__":
    main()
