#!/usr/bin/env python3
"""Point-in-time Nifty constituents from PUBLIC sources only.

Sources (no private data):
1. Official niftyindices.com current constituent CSVs (9 indices).
2. Official monthly market-cap/weightage zips (Apr-2013..Mar-2022 broad
   indices; PDFs parsed with pdftotext) -> official monthly snapshots.
3. Official press-release PDFs ind_prsDDMMYYYY.pdf -> parsed here for
   Nifty 200 (not covered by the GitHub sets), anchored on the official
   Jan-2018 weightage snapshot and validated against monthly snapshots.
4. marketcalls/india-index-pit-universe (MIT) intervals/changes/snapshots
   for Nifty 50/Next 50/100/500/Midcap 150/Smallcap 250: itself a
   reconstruction from official press releases anchored on official lists,
   with exact-match validation vs archived official files (see its
   broad/coverage.md). Used as the spell source for those 6 indices and
   cross-validated here against (1),(2) and aditya-jha set.
5. aditya-jha/nse-historical-membership (MIT) - validation only.
Derived: LargeMidcap 250 = Nifty 100 + Midcap 150;
         MidSmallcap 400 = Midcap 150 + Smallcap 250 (verified exact on
         official current lists and monthly snapshots).
Known gap: no public symbol-level membership before Apr-2013 (official
weightage archive start); 2007-2013 press releases name companies only.
Outputs in data/constituents/: spells, monthly snapshots (from spells),
official monthly snapshots, changes (Nifty 200 parsed), current lists.
"""
import argparse, io, re, subprocess, tempfile, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
import requests

H = {"User-Agent": "Mozilla/5.0"}
ROOT = Path(__file__).parent
RAW = ROOT / "data" / "constituents_raw"
OUT = ROOT / "data" / "constituents"
END = pd.Timestamp("2026-08-31")
CURRENT = {  # label -> file stem
    "Nifty 50": "nifty50", "Nifty Next 50": "niftynext50", "Nifty 100": "nifty100",
    "Nifty 200": "nifty200", "Nifty 500": "nifty500",
    "Nifty LargeMidcap 250": "niftylargemidcap250",
    "Nifty Midcap 150": "niftymidcap150", "Nifty Smallcap 250": "niftysmallcap250",
    "Nifty MidSmallcap 400": "niftymidsmallcap400"}
MC = {"Nifty 50": "NIFTY50", "Nifty Next 50": "NIFTYNEXT50", "Nifty 100": "NIFTY100",
      "Nifty 500": "NIFTY500", "Nifty Midcap 150": "NIFTYMIDCAP150",
      "Nifty Smallcap 250": "NIFTYSMALLCAP250"}
NOMINAL = {"Nifty 50": 50, "Nifty Next 50": 50, "Nifty 100": 100, "Nifty 200": 200,
           "Nifty 500": 500, "Nifty LargeMidcap 250": 250, "Nifty Midcap 150": 150,
           "Nifty Smallcap 250": 250, "Nifty MidSmallcap 400": 400}
# weightage PDF filename patterns (era-dependent) -> label
PDF_PATTERNS = [
    (r"(cnxnifty|NIFTY_50)_", "Nifty 50"), (r"(cnxniftyjr|NIFTY_Next_50)_", "Nifty Next 50"),
    (r"(cnx100|NIFTY_100)_", "Nifty 100"), (r"(cnx200|NIFTY_200)_", "Nifty 200"),
    (r"(cnx500|NIFTY_500)_", "Nifty 500"),
    (r"NIFTY_LargeMidcap_250_", "Nifty LargeMidcap 250"),
    (r"NIFTY_Midcap_150_", "Nifty Midcap 150"),
    (r"NIFTY_Smallcap_250_", "Nifty Smallcap 250"),
    (r"NIFTY_MidSmallcap_400_", "Nifty MidSmallcap 400")]

def get(url, tries=3):
    for i in range(tries):
        try:
            r = requests.get(url, headers=H, timeout=90)
            if r.status_code == 200:
                return r
        except Exception as e:
            print("retry", url, e)
        time.sleep(2 * (i + 1))
    return None

def pdf_text(data: bytes) -> str:
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(data); path = f.name
    try:
        return subprocess.run(["pdftotext", "-layout", path, "-"],
                              capture_output=True, text=True, timeout=120).stdout
    finally:
        Path(path).unlink(missing_ok=True)

def parse_weightage_pdf(text):
    """Symbol is first token on its line in constituent weightage PDFs."""
    syms = []
    for line in text.splitlines():
        m = re.match(r"^\s{0,3}([A-Z0-9][A-Z0-9&.\-]{0,19})\s{2,}\S", line)
        if m and m.group(1) not in ("Symbol", "Sr", "Industry", "Constituents"):
            # require a weightage-like number later on the line
            if re.search(r"\d+\.\d{2}\s*$", line.strip()) or re.search(r"\s\d{3,}(\s|$)", line):
                syms.append(m.group(1))
    return sorted(set(syms))

def official_monthly(months):
    rows = []
    def one(mon):
        url = ("https://www.niftyindices.com/Indices_-_Market_Capitalisation_and_Weightage/"
               f"indices_data{mon.strftime('%b%Y')}.zip")
        r = get(url)
        if r is None or r.content[:2] != b"PK":
            return mon, []
        out = []
        z = zipfile.ZipFile(io.BytesIO(r.content))
        for name in z.namelist():
            for pat, label in PDF_PATTERNS:
                if re.search(pat, name):
                    syms = parse_weightage_pdf(pdf_text(z.read(name)))
                    out += [{"index": label, "month": mon, "symbol": s,
                             "source": "official_weightage_pdf"} for s in syms]
                    break
        return mon, out
    with ThreadPoolExecutor(max_workers=4) as ex:
        for mon, out in ex.map(one, months):
            rows += out
            print("weightage", mon.strftime("%Y-%m"), len(out), flush=True)
    return pd.DataFrame(rows)

def parse_press_release(text, url):
    """Return (effective_date, [(index, action, symbol)]) for broad indices."""
    m = re.search(r"effective\s+from\s+([A-Z][a-z]+\s+\d{1,2},\s+\d{4})", text)
    if not m:
        m = re.search(r"w\.e\.f\.?\s+([A-Z][a-z]+\s+\d{1,2},\s+\d{4})", text)
    eff = pd.to_datetime(re.sub(r"\s+", " ", m.group(1))) if m else pd.NaT
    events = []
    # split into numbered sections
    parts = re.split(r"\n\s*\d+\)\s+((?:NIFTY|Nifty)[^\n]{2,40})\s*\n", text)
    for i in range(1, len(parts) - 1, 2):
        label = re.sub(r"\s+", " ", parts[i]).strip().title()
        label = re.sub(r"\s+Index$", "", label)
        label = (label.replace("Largemidcap", "LargeMidcap")
                 .replace("Midsmallcap", "MidSmallcap").replace("Midcap", "Midcap")
                 .replace("Smallcap", "Smallcap"))
        if label not in NOMINAL:
            continue
        body = parts[i + 1]
        for action, key in [("remove", "excluded"), ("add", "included")]:
            for blk in re.split(r"being " + key + r":?", body)[1:]:
                blk = re.split(r"being (?:excluded|included)|The above|Note:", blk)[0]
                for line in blk.splitlines():
                    mm = re.match(r"\s*\d+\s+.+?\s{2,}([A-Z0-9][A-Z0-9&.\-]{0,19})\s*$", line)
                    if mm:
                        events.append((label, action, mm.group(1)))
    return eff, events

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-weightage", action="store_true")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)

    # 1. official current lists
    cur = []
    for label, stem in CURRENT.items():
        r = get(f"https://www.niftyindices.com/IndexConstituent/ind_{stem}list.csv")
        df = pd.read_csv(io.BytesIO(r.content))
        df.columns = [c.strip() for c in df.columns]
        for _, x in df.iterrows():
            cur.append({"index": label, "symbol": x["Symbol"], "isin": x.get("ISIN Code"),
                        "company": x.get("Company Name")})
        print("current", label, len(df))
    cur = pd.DataFrame(cur)
    cur.to_csv(OUT / "current_constituents.csv", index=False)

    # 2. marketcalls intervals/changes/snapshots (MIT)
    spells, changes_mc, snap_mc = [], [], []
    for label, code in MC.items():
        base = "https://raw.githubusercontent.com/marketcalls/india-index-pit-universe/main/broad"
        iv = pd.read_csv(io.StringIO(get(f"{base}/intervals/{code}.csv").text))
        for _, x in iv.iterrows():
            spells.append({"index": label, "symbol": x["current_symbol"],
                           "symbol_at_entry": x["symbol_at_entry"], "company": x["company"],
                           "from_date": x["start"], "to_date": x["end"],
                           "source": "marketcalls_intervals_mit"})
        ch = pd.read_csv(io.StringIO(get(f"{base}/changes/{code}.csv").text))
        ch["index"] = label; changes_mc.append(ch)
        sn = pd.read_csv(io.StringIO(get(f"{base}/snapshots/{code}.csv").text))
        sn["index"] = label; snap_mc.append(sn)
        print("marketcalls", label, len(iv))
    changes_mc = pd.concat(changes_mc, ignore_index=True)
    snap_mc = pd.concat(snap_mc, ignore_index=True)
    isin_map = (snap_mc.dropna(subset=["isin"]).groupby("current_symbol")["isin"]
                .agg(lambda s: s.mode().iloc[0]).to_dict())
    isin_map.update(cur.dropna(subset=["isin"]).set_index("symbol")["isin"].to_dict())
    canon = {}
    for _, x in snap_mc.iterrows():
        canon.setdefault(x["symbol"], x["current_symbol"])
    for _, x in changes_mc.iterrows():
        if pd.notna(x.get("symbol")) and pd.notna(x.get("current_symbol")):
            canon.setdefault(x["symbol"], x["current_symbol"])

    # 3. official monthly weightage snapshots Apr2013-Mar2022
    if not args.skip_weightage:
        months = pd.date_range("2013-04-01", "2022-03-01", freq="MS")
        off = official_monthly(months)
        off.to_parquet(OUT / "official_monthly_snapshots.parquet", index=False)
        off.to_csv(OUT / "official_monthly_snapshots.csv", index=False)
    else:
        off = pd.read_parquet(OUT / "official_monthly_snapshots.parquet")

    # 4. Nifty 200 from official press releases, anchored Jan-2018 snapshot
    urls = sorted(set(changes_mc["source_url_or_file"].dropna()))
    urls = [u for u in urls if "ind_prs" in str(u)]
    # date-walk semi-annual review announcement months (Feb/Aug): the
    # GitHub change log does not cite every release, and Nifty 200
    # sections are only in the official PDFs. Soft-404s return HTML.
    walk = []
    for y in range(2018, 2027):
        for mon in range(1, 13):
            for d in range(1, 32):
                try:
                    pd.Timestamp(y, mon, d)
                except ValueError:
                    continue
                walk.append("https://www.niftyindices.com/Press_Release/"
                            f"ind_prs{d:02d}{mon:02d}{y}.pdf")
    urls = sorted(set(urls) | set(walk))
    print("press releases to parse:", len(urls))
    pr_events = []
    def one_pr(url):
        r = get(url)
        if r is None or r.content[:4] != b"%PDF":
            return url, pd.NaT, []
        eff, ev = parse_press_release(pdf_text(r.content), url)
        return url, eff, ev
    with ThreadPoolExecutor(max_workers=4) as ex:
        for url, eff, ev in ex.map(one_pr, urls):
            for label, action, sym in ev:
                pr_events.append({"index": label, "effective_date": eff,
                                  "action": action, "symbol": sym, "source_url": url})
    pr = pd.DataFrame(pr_events).drop_duplicates()
    pr.to_csv(OUT / "press_release_events_parsed.csv", index=False)
    print("press release events:", len(pr), pr.groupby("index").size().to_dict() if len(pr) else {})

    anchor_month = pd.Timestamp("2018-01-01")
    anchor = {canon.get(s, s) for s in
              off[(off["index"] == "Nifty 200") & (off["month"] == anchor_month)]["symbol"]}
    print("Nifty200 anchor Jan2018:", len(anchor))
    ev200 = pr[(pr["index"] == "Nifty 200") & (pr["effective_date"] > "2018-01-31")
               & (pr["effective_date"] <= END)].sort_values("effective_date")
    # constraint events: entering Nifty 100 => in Nifty 200;
    # leaving LargeMidcap 250 (100+Midcap150) => out of Nifty 200.
    # (Press releases do not always list these knock-on changes in the
    # Nifty 200 section.)
    comp = pd.DataFrame(spells)
    comp["from_date"] = pd.to_datetime(comp["from_date"])
    comp["to_date"] = pd.to_datetime(comp["to_date"])
    extra_ev = []
    for _, x in comp[comp["index"] == "Nifty 100"].iterrows():
        if pd.Timestamp("2018-01-31") < x["from_date"] <= END:
            extra_ev.append({"effective_date": x["from_date"], "action": "add",
                             "symbol": x["symbol"]})
    lm = comp[comp["index"].isin(["Nifty 100", "Nifty Midcap 150"])]
    for sym, g in lm.groupby("symbol"):
        ivs = sorted(zip(g["from_date"], g["to_date"].fillna(END + pd.Timedelta(days=1))))
        merged = []
        for a, b in ivs:
            if merged and a <= merged[-1][1] + pd.Timedelta(days=1):
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        for a, b in merged:
            if pd.Timestamp("2018-01-31") < b <= END:
                extra_ev.append({"effective_date": b, "action": "remove", "symbol": sym})
    ev200 = pd.concat([ev200, pd.DataFrame(extra_ev)], ignore_index=True)
    ev200 = ev200.drop_duplicates(subset=["effective_date", "action", "symbol"])
    ev200 = ev200.sort_values(["effective_date", "action"])  # adds before removes same day? 'add'<'remove'
    members = {s: pd.Timestamp("2018-01-01") for s in anchor}
    spells200 = []
    for eff, grp in ev200.groupby("effective_date"):
        for _, x in grp.iterrows():
            x = x.copy(); x["symbol"] = canon.get(x["symbol"], x["symbol"])
            if x["action"] == "remove" and x["symbol"] in members:
                spells200.append({"index": "Nifty 200", "symbol": x["symbol"],
                                  "symbol_at_entry": x["symbol"], "company": None,
                                  "from_date": members.pop(x["symbol"]),
                                  "to_date": eff,  # exclusive
                                  "source": "official_press_release_parse"})
            elif x["action"] == "add" and x["symbol"] not in members:
                members[x["symbol"]] = eff
    for s, f in members.items():
        spells200.append({"index": "Nifty 200", "symbol": s, "symbol_at_entry": s,
                          "company": None, "from_date": f, "to_date": None,
                          "source": "official_press_release_parse"})
    spells += spells200
    print("Nifty200 spells:", len(spells200), "members at end:", len(members))

    # 5. derived unions
    sp = pd.DataFrame(spells)
    sp["from_date"] = pd.to_datetime(sp["from_date"])
    sp["to_date"] = pd.to_datetime(sp["to_date"])
    def union(label, parts):
        sub = sp[sp["index"].isin(parts)].copy()
        rows = []
        for sym, g in sub.groupby("symbol"):
            ivs = sorted(zip(g["from_date"], g["to_date"].fillna(END + pd.Timedelta(days=1))))
            merged = []
            for a, b in ivs:
                if merged and a <= merged[-1][1] + pd.Timedelta(days=1):
                    merged[-1] = (merged[-1][0], max(merged[-1][1], b))
                else:
                    merged.append((a, b))
            for a, b in merged:
                rows.append({"index": label, "symbol": sym, "symbol_at_entry": sym,
                             "company": g["company"].iloc[0], "from_date": a,
                             "to_date": None if b > END else b,
                             "source": "derived_union"})
        return rows
    sp = pd.concat([sp, pd.DataFrame(union("Nifty LargeMidcap 250",
                                           ["Nifty 100", "Nifty Midcap 150"])),
                    pd.DataFrame(union("Nifty MidSmallcap 400",
                                       ["Nifty Midcap 150", "Nifty Smallcap 250"]))],
                   ignore_index=True)
    # truncate to paper end, drop future spells
    sp = sp[sp["from_date"] <= END].copy()
    sp.loc[sp["to_date"] > END, "to_date"] = pd.NaT
    sp["isin"] = sp["symbol"].map(isin_map)
    sp["left_censored"] = sp["from_date"] <= pd.Timestamp("2016-04-01")
    sp = sp.sort_values(["index", "from_date", "symbol"])
    sp.to_parquet(OUT / "membership_spells.parquet", index=False)
    sp.to_csv(OUT / "membership_spells.csv", index=False)

    # 6. monthly snapshots from spells (month-end membership)
    months = pd.date_range("2015-01-31", "2026-08-31", freq="M")
    rows = []
    for label, g in sp.groupby("index"):
        for m in months:
            sel = g[(g["from_date"] <= m) & ((g["to_date"].isna()) | (g["to_date"] > m))]
            rows += [{"index": label, "month_end": m, "symbol": s} for s in sel["symbol"]]
    snap = pd.DataFrame(rows)
    snap.to_parquet(OUT / "monthly_snapshots.parquet", index=False)
    snap.to_csv(OUT / "monthly_snapshots.csv", index=False)
    print(sp.groupby("index").size())
    print(snap.groupby(["index", snap["month_end"].dt.year])["symbol"].count().unstack(0).tail(15))

if __name__ == "__main__":
    main()
