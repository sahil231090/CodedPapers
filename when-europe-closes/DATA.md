# Data — When Europe Closes (Tan, SSRN 7807782)

Paper: Polygon.io one-minute aggregate bars (consolidated U.S. venues, not
split-adjusted, bar labelled by start of minute), 280 U.S.-listed securities
listed by group in its Appendix B, main sample 2 Jan 2020–13 Nov 2026:
99 mismatch days in 14 spells, 496 control days (normal days within 28
calendar days of a spell), dropping FOMC/ECB/quadruple-witching/half days and
European exchange holidays (Appendix Table A13). No author replication
package was found (searched 28 Dec 2026); the raw bars are vendor data and
are not redistributed by the author.

Here: labelled free-data analogue, same 280 tickers and same design,
2020–2025 (12 spells). The free minute source ends in March 2026, so 2026 —
a year the paper flags as having an unusually large ADR spike (headline
3.137pp full sample, 2.93pp excluding 2026) — is excluded; compare our ADR
estimate with 2.93pp first.

## Source

HuggingFace `mito0o852/OHLCV-1m`, monthly Parquet
`data/ohlcv_YYYY-MM.parquet`, 1992-01 → 2026-03:
https://huggingface.co/datasets/mito0o852/OHLCV-1m
Columns: `timestamp` (UTC), open/high/low/close/volume, `ticker`.
Code-fetch only; do not redistribute raw files. The card claims Finnhub
provenance, which is not credible for 1992 minute data, and carries no
licence — treat provenance/licence as dubious, freeze the derived panel
privately.

## Vetting (tested 25 Dec 2026, re-checked on 2024-03 for this build)

- Delisted names present and trade to near death (LEH 2008, TWTR to
  2022-10-27, SIVB/FRC/BBBY 2023): survivorship-passing, unlike Yahoo-style
  survivors-only pricing. The paper's own list is a 2026 convenience sample
  of still-trading securities, so survivorship describes the population in
  both; identification compares nearby days of the same security.
- Raw, unadjusted prices (splits visible as overnight jumps). Irrelevant
  here: every outcome is a within-day share or within-day return.
- No permanent ID; ticker reuse exists in the wider file (SHLD 2024 ≠ Sears)
  and renames occur. We map FB→META and ANTM→ELV (2022 renames; the paper's
  Polygon histories for META/ELV start only at the rename, so our panel is
  slightly more complete there) and BF.B→BF-B. Dedupe on ticker+timestamp.
- Extended-hours bars included (~04:00–20:00 ET); we keep 09:30–15:59
  New York time, positive volume and close, as the paper does.
- Sanity: in March 2024 the 19 European ADRs' average one-minute volume
  share peaks at 11:34 New York time on normal days and 12:34 on mismatch
  days — the paper's Table 5 peak minutes. 279 of the 280 tickers are
  present that month (BF-B under its BF.B form).

## Build

`python fetch_data.py` downloads only the months containing spells and
their control windows (Feb/Mar/Apr/Oct/Nov, 2020–2025; 30 files,
~9.5 GB) into `$WEC_CACHE` (default `./cache`), four at a time, with resume/retry and Parquet-footer verification, with
timestamped progress in `cache/fetch.log`. Each month is derived once into
`derived_YYYY-MM.parquet` (5-minute bins: volume, dollar volume, realized
variance, |returns|, return, bar count) plus `minutes_YYYY-MM.parquet`
(one-minute volume 10:00–13:59 for the 19 ADRs + VGK); re-runs resume from
cache. Needs pandas + pyarrow.

`python analysis.py` then builds the sample exactly as the paper's
Appendix C describes (mismatch = London four hours ahead of New York at
noon; control = normal trading day within 28 calendar days of a mismatch
day; dropped days from Appendix Table A13; security-day needs ≥60 of 78
bins with trades; security needs data on ≥half the sample days) and writes
`results/*.csv`.

## Known non-comparabilities vs the paper

1. Sample ends Dec 2025 (12 spells) vs Nov 2026 (14 spells); 2026 excluded.
2. Vendor differs (free HF bars vs Polygon consolidated aggregates);
   bar-level volume can differ slightly, and the closing auction print
   treatment may differ — both samples exclude the 16:00 bar.
3. META/ELV histories include pre-rename bars (FB/ANTM); paper starts them
   at the rename. COIN/MSTR/RIOT/CLSK histories start at listing here.
4. September/December months are not downloaded: they hold only the
   outermost control tails of autumn spells, so autumn control windows are
   truncated at the October/November boundary (~3–5 fewer control days per
   autumn spell than the paper; spring windows are complete).
5. VWAP exercise: calendar-aware profile estimated from earlier spells in
   our 2020–2025 sample (expanding), not from 2011 long-history securities
   as in the paper, so early-spell forecasts are noisier.
