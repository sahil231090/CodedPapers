# Data — What Triggers Stock Market Jumps?

## Sources (both public, fetched by `fetch_data.py` into `data/`)

1. **Authors' posted US jump codings.** Baker, Bloom, Davis & Sammon post
   jump-level Wall Street Journal codings for US jumps 1900–2022 (1,179 jumps;
   no US jumps in 2023) as a public Google Sheet, linked as "View Our Data"
   from https://sites.google.com/view/stock-market-jumps/home and from
   https://stockmarketjumps.com/research/ ("Jumps Data"). Columns: date,
   jump-day return, Ease of Coding, Journalist Confidence, Clarity Index,
   number of coders, and the 17 category shares (primary 0.75 / secondary
   0.25 weighting, averaged over reads) plus a policy aggregate.
   Attribution: Baker, Bloom, Davis & Sammon. We use it as sourced data and
   implement all analysis independently; the raw sheet is **not**
   redistributed in this folder — `fetch_data.py` downloads it.
2. **Ken French daily factors** (F-F Research Data Factors, daily):
   market return = Mkt-RF + RF, from 1926-07-01. Used for all-days and
   post-jump-volatility regressions. The paper uses CRSP value-weighted
   returns from 1900, so those regressions start in 1926 here and levels
   differ slightly; specifications are otherwise the paper's.

## Not available / not replicated

- The 18 non-US markets' codings (UK 1930–2020, 17 others 1980–2020) and
  US bond jumps are not in the posted sheet, so Table 1's UK/ROTW/bond
  columns, the 38% US-news share, and pooled Table 4 Panel B are context only.
- Geographic origin, pairwise coder agreement, and article text are not
  posted; clarity components beyond Ease/Confidence are not reconstructable
  (the posted Clarity Index itself is used).
- Intraday concentration (Table 5, TickWrite/CRSP intraday) and firm-level
  return dispersion (Table 6 cols 4–6, CRSP firm panel) need paywalled data.

## Traps

- Category shares are fractional (multiple reads, primary/secondary), not
  0/1 — means over jumps give Table 1 directly.
- `policy` in the sheet is the paper's policy aggregate; check it equals
  the sum of policy categories before reusing.
- French daily file has a 4-line header and a copyright footer; parse
  numeric index rows only. Returns are in percent.
- Jump dates are trading days; merging codings onto the French calendar
  drops pre-1926 jumps (193 of 1,179) from return-based regressions only.

## Extension 2023+ (our codings, labelled)

Authors' codings end in 2022. Jump days 2023+ are identified from French
daily returns at the same |ret| ≥ 2.5% threshold (14 jumps to 2026-10-30,
none in 2023; 17 near-jumps at 2–2.5%). Each jump, plus 21 validation
jumps from 2019–2022, is coded primary 0.75 / secondary 0.25 into the
17 categories from **WSJ archive-page headlines** for the jump day and
next day — the authors' source. The 68 archive pages (70 jump/next-day
pairs, 2 dates shared) were collected locally by the repo owner from
`wsj.com/news/archive/YYYY/MM/DD` and parsed from the embedded
`newsArchiveArticles` JSON: 7,496 headlines, median 120/day (weekends
19–47). Headlines are **not redistributed** here — only codings and
short attributed evidence notes; readers with their own WSJ access can
fetch the same archive dates. No fetch script is provided: WSJ's
robots.txt disallows automated collection, and archive pages bot-wall
(401) datacenter IPs, which is why collection was local/manual.

Validation: WSJ-headline coding of the 21 known jumps (authors' shares
not used in coding) matches the authors' primary category 57% (12/21),
mean share overlap 0.57; our policy share 52% vs authors 37%, unknown
4% vs 13% — single-coder policy-leaning attribution, hence levels are
indicative. Ease/confidence means 2.79/2.79 vs authors' 2010s
2.63/2.59; no Clarity Index is constructed for the extension.

Robustness (earlier version): coding from free Hugging Face news —
SelmaNajih001/FinancialNewsAndSummary (CNBC-heavy text to 2025-04-22,
provenance dubious, code-fetch only), Pugnola/finance-news-sentiment-35k
(Telegram squawks, CC BY-NC, dense 2025–26), 2 Reuters/AP web-search
wraps; gated Brianferrell787 multisource corpus (401) and FNSPID
(ends 2023, firm-tagged) not used — gave validation 43%/0.42 and
extension trade policy 42.9%, policy 69.6%: same headline finding.
Those codings are kept in `extension.py` as `CNBC_CODINGS`.

## Rebuild

```
python3 fetch_data.py   # downloads both sources into data/
python3 analysis.py     # writes results/*.csv + results/summary.json
python3 extension.py    # 2023+ codings + validation + vs-history shares
```
