#!/usr/bin/env python3
"""SEC EDGAR (free official): SIC, state of incorporation, exchanges and
dei shares-outstanding history for US universe CIKs.
CIKs from Wikipedia lists (SP500/SP600); missing CIKs resolved via
sec.gov/files/company_tickers.json. Polite: <=5 req/s, descriptive UA,
cache JSON under data/raw_sec/. Outputs:
  data/us_sec_classification.csv (ticker,cik,sic,sic_description,
    state_of_incorporation,exchanges,entity_type)
  data/us_shares_outstanding.parquet (ticker,cik,end_date,filed_date,shares,form)
Shares are cover-page counts (not split-adjusted); mcap screen must align
with split events from Yahoo raw cache - done in analysis phase.
"""
import json, os, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import requests

BASE = os.path.dirname(os.path.abspath(__file__))
H = {"User-Agent": "semiconductor-overnight replication research@example.com",
     "Accept-Encoding": "gzip, deflate", "Host": None}
CACHE = os.path.join(BASE, "data", "raw_sec")
os.makedirs(CACHE, exist_ok=True)
_lock = threading.Lock()
_next_slot = [0.0]


def get_json(url, cache_name):
    path = os.path.join(CACHE, cache_name)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    with _lock:
        slot = max(time.time(), _next_slot[0])
        _next_slot[0] = slot + 0.14  # ~7 req/s, under SEC 10/s fair-access
    time.sleep(max(0, slot - time.time()))
    for attempt in range(4):
        r = requests.get(url, headers={k: v for k, v in H.items() if v}, timeout=30)
        if r.status_code == 200:
            data = r.json()
            with open(path, "w") as f:
                json.dump(data, f)
            return data
        if r.status_code in (403, 429, 500, 502, 503):
            time.sleep(5 * 2 ** attempt)
            continue
        return None
    return None


def main():
    uni = pd.read_csv(os.path.join(BASE, "data", "us_universe.csv"), dtype={"cik": object})
    # Resolve missing CIKs
    tickers = get_json("https://www.sec.gov/files/company_tickers.json", "company_tickers.json")
    cik_by_ticker = {}
    if tickers:
        for row in tickers.values():
            cik_by_ticker[row["ticker"].upper()] = row["cik_str"]
    rows, share_rows = [], []
    def work(u):
        rows_l, share_l = [], []
        cik = u.cik
        if pd.isna(cik) or str(cik).strip() in ("", "nan"):
            cik = cik_by_ticker.get(str(u.ticker).upper())
        if cik is None or (isinstance(cik, float) and pd.isna(cik)):
            rows_l.append(dict(ticker=u.ticker, cik=None, sic=None, sic_description="",
                             state_of_incorporation="", exchanges="", entity_type="no_cik"))
            return rows_l, share_l
        cik10 = f"{int(float(cik)):010d}"
        sub = get_json(f"https://data.sec.gov/submissions/CIK{cik10}.json", f"sub_{cik10}.json")
        if sub:
            rows_l.append(dict(ticker=u.ticker, cik=int(cik10), sic=sub.get("sic"),
                             sic_description=sub.get("sicDescription", ""),
                             state_of_incorporation=sub.get("stateOfIncorporation", ""),
                             exchanges=";".join(sub.get("exchanges") or []),
                             entity_type=sub.get("entityType", "")))
        shares = get_json(
            f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik10}/dei/"
            "EntityCommonStockSharesOutstanding.json", f"shares_{cik10}.json")
        if shares:
            for unit_rows in (shares.get("units") or {}).values():
                for s in unit_rows:
                    share_l.append(dict(ticker=u.ticker, cik=int(cik10),
                                           end_date=s.get("end"), filed_date=s.get("filed"),
                                           shares=s.get("val"), form=s.get("form")))
        return rows_l, share_l
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(work, u) for u in uni.itertuples()]
        for i, fut in enumerate(as_completed(futs), 1):
            r_l, s_l = fut.result()
            rows += r_l; share_rows += s_l
            if i % 200 == 0:
                print(f"sec {i}/{len(uni)}", flush=True)
    cls = pd.DataFrame(rows)
    cls.to_csv(os.path.join(BASE, "data", "us_sec_classification.csv"), index=False)
    sh = pd.DataFrame(share_rows).drop_duplicates(
        ["ticker", "end_date", "filed_date", "shares"])
    sh["end_date"] = pd.to_datetime(sh.end_date); sh["filed_date"] = pd.to_datetime(sh.filed_date)
    sh.sort_values(["ticker", "filed_date"]).to_parquet(
        os.path.join(BASE, "data", "us_shares_outstanding.parquet"), index=False)
    print("classification", cls.shape, "no_cik", (cls.entity_type == "no_cik").sum())
    print("shares rows", len(sh), "tickers", sh.ticker.nunique(),
          sh.end_date.min(), sh.end_date.max())
    print("foreign incorporation (non-US state codes sample):")
    print(cls.state_of_incorporation.value_counts().head(15).to_dict())


if __name__ == "__main__":
    main()
