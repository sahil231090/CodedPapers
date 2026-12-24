#!/usr/bin/env python3
"""Download all data for the factor-zoo replication from public sources and
build the analysis panels. No other data access is needed.

Sources (see DATA.md for provenance, traps and licensing):
- Kozak portfolio sorts + Feb-2018 managed portfolios:
  https://serhiykozak.com/data/<filename>  (.7z archives; needs py7zr)
- Ken French decile/double-sort portfolios + FF factors:
  https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/<filename>

Raw files are cached under FACTOR_ZOO_CACHE (default ./factor_zoo_cache,
or /content/factor_zoo_cache in Colab) and are NOT redistributed with this
code. Panels are monthly excess returns in %/month, index = YYYYMM int.

The French sample is pinned to end Oct 2026 (FRENCH_END) so the published
numbers reproduce exactly; the French library extends the files monthly and
occasionally revises history, so removing the pin changes §5 results.

Usage:
    python fetch_data.py                 # fetch + build + validate, print shapes
    python fetch_data.py --out panels/   # also write panels as parquet (or CSV)
    from fetch_data import build_panels; panels = build_panels()
"""
import argparse, io, os, re, sys, urllib.request, zipfile
import numpy as np
import pandas as pd

KOZAK_BASE = "https://serhiykozak.com/data/"
FRENCH_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_END = 202610  # pinned sample end for the French bonus panel (see above)

KOZAK_SORTS = "FT_portfolio_sorts-monthly-05FEB2020.7z"      # VW deciles, 55 anomalies
KOZAK_MANAGED = "SCS-anom-monthly-Feb18.7z"                  # managed portfolios, 50 anomalies

# Lettau-Pelger's 37 anomalies (their list; ivol/indmomrev/indrrevlv start
# Aug 1963, hence the Nov 1963 start, T=650). Order as in the notebook.
LP37 = ("indrrevlv indmomrev indrrev season valprof mom12 valmomprof inv ciss "
        "igrowth sp ep accruals value prof aturnover valmom cfp momrev growth "
        "lrrev indmom ivol valuem strev size mom roaa lev divp noa invcap roea "
        "sgrowth gmargins price shvol").split()
# Sensitivity set: the 37 anomalies complete from Jul 1963 in the 2020 vintage
# (betaarb/divg/dur in, ivol/indmomrev/indrrevlv out). Does NOT match LP Table 1.
COMPLETE37 = ("accruals aturnover betaarb cfp ciss divg divp dur ep gmargins "
              "growth igrowth indmom indrrev inv invcap lev lrrev mom mom12 "
              "momrev noa price prof roaa roea season sgrowth shvol size sp "
              "strev valmom valmomprof valprof value valuem").split()
assert len(LP37) == 37 and len(COMPLETE37) == 37

FRENCH_SINGLE = {  # label -> zip file (15 single-sort decile sets)
    "ME": "Portfolios_Formed_on_ME_CSV.zip",
    "BEME": "Portfolios_Formed_on_BE-ME_CSV.zip",
    "OP": "Portfolios_Formed_on_OP_CSV.zip",
    "INV": "Portfolios_Formed_on_INV_CSV.zip",
    "MOM": "10_Portfolios_Prior_12_2_CSV.zip",
    "STREV": "10_Portfolios_Prior_1_0_CSV.zip",
    "LTREV": "10_Portfolios_Prior_60_13_CSV.zip",
    "AC": "Portfolios_Formed_on_AC_CSV.zip",
    "BETA": "Portfolios_Formed_on_BETA_CSV.zip",
    "VAR": "Portfolios_Formed_on_VAR_CSV.zip",
    "RESVAR": "Portfolios_Formed_on_RESVAR_CSV.zip",
    "NI": "Portfolios_Formed_on_NI_CSV.zip",
    "DP": "Portfolios_Formed_on_D-P_CSV.zip",
    "EP": "Portfolios_Formed_on_E-P_CSV.zip",
    "CFP": "Portfolios_Formed_on_CF-P_CSV.zip",
}
FRENCH_DOUBLE = {  # held-out 5x5 test assets
    "ME_BEME": "25_Portfolios_5x5_CSV.zip",
    "ME_OP": "25_Portfolios_ME_OP_5x5_CSV.zip",
    "ME_INV": "25_Portfolios_ME_INV_5x5_CSV.zip",
    "ME_MOM": "25_Portfolios_ME_Prior_12_2_CSV.zip",
}
FRENCH_FACTORS = {
    "FF3": "F-F_Research_Data_Factors_CSV.zip",
    "FF5": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "MOMF": "F-F_Momentum_Factor_CSV.zip",
}


def default_cache():
    if os.environ.get("FACTOR_ZOO_CACHE"):
        return os.environ["FACTOR_ZOO_CACHE"]
    return "/content/factor_zoo_cache" if os.path.isdir("/content") else "factor_zoo_cache"


def download(url, dest):
    """Download url to dest (cached: existing non-empty file is reused)."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research replication)"})
    tmp = dest + ".part"
    with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dest)
    print(f"downloaded {url} -> {dest} ({os.path.getsize(dest):,} bytes)")
    return dest


def _py7zr():
    try:
        import py7zr
        return py7zr
    except ImportError:
        import subprocess
        print("installing py7zr (needed to read Kozak's .7z archives) ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "py7zr"])
        import py7zr
        return py7zr


def _extract_7z(archive, cache, targets):
    """Extract `targets` (archive-internal paths) into cache/extracted/ if missing."""
    out_dir = os.path.join(cache, "extracted")
    missing = [t for t in targets if not os.path.exists(os.path.join(out_dir, t))]
    if missing:
        py7zr = _py7zr()
        os.makedirs(out_dir, exist_ok=True)
        with py7zr.SevenZipFile(archive) as z:
            z.extract(path=out_dir, targets=missing)
    return out_dir


def _ym(series):
    return pd.to_datetime(series, format="%m/%Y").dt.strftime("%Y%m").astype(int)


# ---------------- Kozak panels ----------------
def kozak_panels(cache, fac):
    """370/74/extended/complete37 decile panels + managed portfolios.

    Sorts are RAW value-weighted decile returns in decimal (p1 = short end,
    p10 = long end; size p1 = largest). Excess = raw*100 - French RF (%/mo).
    Managed portfolios are already excess returns in decimal.
    """
    sorts_arc = download(KOZAK_BASE + KOZAK_SORTS, os.path.join(cache, "raw", KOZAK_SORTS))
    man_arc = download(KOZAK_BASE + KOZAK_MANAGED, os.path.join(cache, "raw", KOZAK_MANAGED))
    anoms = sorted(set(LP37) | set(COMPLETE37))
    ext = _extract_7z(sorts_arc, cache, [f"monthly/ret10_{a}.csv" for a in anoms])
    _extract_7z(man_arc, cache, ["SCS-anom-monthly-Feb18/managed_portfolios_anom_50.csv"])

    def load_sort(anom):
        d = pd.read_csv(os.path.join(ext, "monthly", f"ret10_{anom}.csv"))
        d["ym"] = _ym(d.date)
        return d.set_index("ym")[[f"p{i}" for i in range(1, 11)]].rename(
            columns={f"p{i}": f"{anom}_{i}" for i in range(1, 11)})

    def build(anom_list, start, end, extreme=False):
        P = pd.concat([load_sort(a) for a in anom_list], axis=1).sort_index().loc[start:end]
        if extreme:
            P = P[[c for c in P.columns if c.rsplit("_", 1)[1] in ("1", "10")]]
        P = P * 100.0 - fac.loc[P.index, "RF"].values[:, None]
        assert not P.isna().any().any(), (anom_list[:3], start, end, P.shape)
        return P

    m = pd.read_csv(os.path.join(ext, "SCS-anom-monthly-Feb18",
                                 "managed_portfolios_anom_50.csv"))
    m["ym"] = _ym(m.date)
    m = m.set_index("ym")
    cols = [c for c in m.columns if c.startswith("r_") and c != "re_ew"]
    managed_full = m[cols].loc[196311:201712] * 100.0
    managed = managed_full.dropna(axis=1, how="any")  # complete-case 41 of 50

    panels = {
        "lp370": build(LP37, 196311, 201712),
        "lp74": build(LP37, 196311, 201712, extreme=True),
        "lp370_ext2019": build(LP37, 196311, 201912),
        "complete37_370": build(COMPLETE37, 196307, 201712),
        "managed_complete": managed,
        "managed50_full": managed_full,
    }
    assert panels["lp370"].shape == (650, 370) and panels["lp74"].shape == (650, 74)
    assert panels["lp370_ext2019"].shape == (674, 370)
    assert panels["managed_complete"].shape == (650, 41)
    return panels


# ---------------- French panels ----------------
def _french_text(cache, fname):
    path = download(FRENCH_BASE + fname, os.path.join(cache, "raw", fname))
    with zipfile.ZipFile(path) as z:
        name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        return z.read(name).decode("latin1")


def _parse_monthly_sections(text):
    """{'VW': df, 'EW': df} of monthly % returns from a French portfolio file.

    Header spelling and decile labels vary across files; missing codes
    -99.99/-999 become NaN. Annual sections are ignored.
    """
    lines, out, i = text.splitlines(), {}, 0
    while i < len(lines):
        m = re.search(r"(?:Average )?(Value|Equal) Weight\w* Returns -- Monthly", lines[i])
        if not m:
            i += 1
            continue
        kind = "VW" if m.group(1) == "Value" else "EW"
        cols = [c.strip() for c in lines[i + 1].split(",")[1:]]
        rows, dates, j = [], [], i + 2
        while j < len(lines):
            parts = lines[j].split(",")
            if not re.fullmatch(r"\d{6}", parts[0].strip()):
                break
            vals = [float(p) if p.strip() else np.nan for p in parts[1:1 + len(cols)]]
            rows.append(vals + [np.nan] * (len(cols) - len(vals)))
            dates.append(int(parts[0])); j += 1
        df = pd.DataFrame(rows, index=dates, columns=cols).replace([-99.99, -999.0], np.nan)
        out.setdefault(kind, df)  # first monthly section of each kind wins
        i = j
    return out


def _parse_factors(text):
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(",") and ("Mkt-RF" in line or "Mom" in line):
            cols = [c.strip() for c in line.split(",")[1:] if c.strip()]
            rows, dates, j = [], [], i + 1
            while j < len(lines):
                parts = lines[j].split(",")
                if not re.fullmatch(r"\d{6}", parts[0].strip()):
                    break
                rows.append([float(p) for p in parts[1:1 + len(cols)]])
                dates.append(int(parts[0])); j += 1
            return pd.DataFrame(rows, index=dates, columns=cols)
    raise ValueError("factor header not found")


def french_panels(cache):
    """FF factors + single/double-sort excess panels (VW/EW), pinned to FRENCH_END."""
    fac = {k: _parse_factors(_french_text(cache, f)) for k, f in FRENCH_FACTORS.items()}
    factors = fac["FF5"].join(fac["MOMF"], how="outer")
    factors["RF"] = factors["RF"].fillna(fac["FF3"]["RF"])  # FF3 RF reaches back to 1926
    factors = factors.join(fac["FF3"][["Mkt-RF", "SMB", "HML"]].add_suffix("_FF3"), how="outer")
    factors = factors.loc[:FRENCH_END]
    rf = factors["RF"]

    def build(sort_dict, deciles_only):
        panels = {"VW": {}, "EW": {}}
        for label, fname in sort_dict.items():
            secs = _parse_monthly_sections(_french_text(cache, fname))
            for kind in ("VW", "EW"):
                df = secs[kind]
                if deciles_only:
                    pat = re.compile(r"^(Lo 10|Hi 10|\d-Dec|Dec \d|Lo PRIOR|Hi PRIOR|PRIOR \d)$")
                    dec = [c for c in df.columns if pat.match(c)]
                    assert len(dec) == 10, (label, kind, dec)
                    df = df[dec].copy()
                    df.columns = [f"{label}_{d}" for d in range(1, 11)]
                else:
                    df = df.copy()
                    df.columns = [f"{label}_{c.strip().replace(' ', '_')}" for c in df.columns]
                panels[kind][label] = df.loc[:FRENCH_END]
        return {kind: pd.concat(d.values(), axis=1).sort_index()
                for kind, d in panels.items()}

    single, double = build(FRENCH_SINGLE, True), build(FRENCH_DOUBLE, False)
    out = {"factors": factors}
    for kind in ("VW", "EW"):
        for name, panels in (("single", single), ("double", double)):
            raw = panels[kind]
            out[f"{name}_{kind.lower()}_excess"] = raw.sub(rf.reindex(raw.index), axis=0)
    return out


def build_panels(cache=None):
    """Fetch (cached) and build every panel the notebook/scripts use."""
    cache = cache or default_cache()
    os.makedirs(cache, exist_ok=True)
    panels = french_panels(cache)          # factors first: Kozak excess needs RF
    panels.update(kozak_panels(cache, panels["factors"]))
    return panels


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default=None, help="download cache dir (default: FACTOR_ZOO_CACHE or ./factor_zoo_cache)")
    ap.add_argument("--out", default=None, help="also write built panels here (parquet if pyarrow available, else CSV)")
    args = ap.parse_args()
    panels = build_panels(args.cache)
    for name, df in sorted(panels.items()):
        print(f"{name:24s} {str(df.shape):12s} {int(df.index.min())}-{int(df.index.max())}")
    # headline shape checks (full numeric validation lives in the notebook §4-§5)
    vw = panels["single_vw_excess"].dropna()
    assert vw.shape == (760, 150) and int(vw.index.min()) == 196307 and int(vw.index.max()) == FRENCH_END
    print("validation: panel shapes OK (French balanced sample Jul 1963-Oct 2026, 760x150)")
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        for name, df in panels.items():
            try:
                df.to_parquet(os.path.join(args.out, name + ".parquet"))
            except Exception:
                df.to_csv(os.path.join(args.out, name + ".csv"))
        print(f"panels written to {args.out}/ (derived data for local use; do not redistribute raw inputs)")


if __name__ == "__main__":
    main()
