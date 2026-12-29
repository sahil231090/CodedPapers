# Results — When Europe Closes (Tan, SSRN 7807782)

Labelled free-data analogue: same 280 tickers/design as the paper,
2020–2025 (12 spells, 84 mismatch + 425 control days, 278 securities pass
the coverage screen; AZO and MTD fail it), HF minute bars vs paper Polygon 2020–2026
(14 spells, 99 + 496 days). See DATA.md for non-comparabilities; compare
ADR headline with the paper's excluding-2026 estimate.

## Headline (two-clock regression, volume share, pp)

| Group | N | Close bin | Close window | SE | Europe open/bin | Base 11:30 share | Paper close window |
|---|---:|---:|---:|---:|---:|---:|---:|
| European ADRs | 19 | 1.781 | **3.013** | 0.109 | 0.272 | 2.76 | 3.137 (2.93 excl. 2026) |
| Europe ETF (VGK) | 1 | 1.249 | 2.904 | 0.335 | 0.126 | 2.46 | 2.781 |
| U.S. stocks | 218 | 0.076 | **0.184** | 0.022 | 0.025 | 1.08 | 0.193 |
| U.S. equity ETFs | 13 | 0.053 | 0.119 | 0.070 | 0.007 | 1.11 | 0.166 |
| Other ETFs | 12 | 0.124 | 0.323 | 0.091 | 0.059 | 1.32 | 0.338 |
| Asian ADRs | 10 | 0.134 | 0.294 | 0.066 | 0.037 | 1.13 | 0.293 |
| Asia ETFs | 5 | 0.227 | 0.653 | 0.103 | 0.067 | 1.31 | 0.617 |

Paper close-bin/base: ADRs 1.852/2.84, U.S. stocks 0.079/1.08.
Europe-open: ADRs 0.264, U.S. stocks 0.030 (paper).

## Secondary outcomes

- Realized-variance share close window: ADRs 2.41pp (paper 2.28),
  U.S. stocks 0.17pp (paper 0.189), VGK 1.57 (paper 1.51).
- Log |return| per dollar traded, close bin: ADRs −0.59 (paper −0.64),
  U.S. stocks −0.031 (paper ≈−0.033).

## Minute-level (Table 5 analogue)

18 of 19 ADRs peak exactly one hour later on mismatch days (11:34 → 12:34
New York for the 16 London/Xetra/Euronext names; NVO 10:59 → 11:59,
EQNR 10:24 → 11:24, NVS 11:29 → 12:29). Sanofi peaks 11:34 → 12:37.
Close window at own home close: NVO 2.88 (paper 2.73), EQNR 2.58 (2.64),
NVS 3.75 (3.91); at main 16:30 London close NVO 0.94 (0.86), EQNR 0.30 (0.23).
Largest: NGG 6.46 (paper 6.37), DEO 4.75 (4.33), SAP 4.40 (4.09).

## Robustness

- Spell-by-spell: ADR close window positive in 12/12 spells
  (2.46–3.36pp); U.S. stocks positive in 11/12 (2020 autumn −0.005).
  Paper: 14/14 both.
- Spring ADR 3.05 / autumn 2.89; U.S. spring 0.209 / autumn 0.138.
- Excluding 2020: ADR 3.04, U.S. 0.180.
- Placebos (mismatch dates shifted ±35 days): ADR −0.024 / +0.035pp;
  U.S. −0.091 / −0.038pp. Paper: close to zero.

## VWAP curves (Table 11 analogue)

| Group | Sec-days | Misallocated static → aware (%) | \|Tracking error\| static → aware (bp) |
|---|---:|---:|---:|
| European ADRs | 1,330 | 24.65 → 23.85 (−0.80) | 5.13 → 4.88 (−0.25) |
| VGK | 70 | 29.64 → 29.34 (−0.30) | 3.05 → 2.97 (−0.08) |
| U.S. stocks | 15,134 | 17.60 → 17.61 (+0.01) | 7.55 → 7.50 (−0.04) |
| U.S. equity ETFs | 898 | 20.54 → 20.58 (+0.04) | 5.40 → 5.39 (−0.01) |

Paper: ADRs 23.82 → 22.89 (−0.93), 5.33 → 5.02bp (−0.30). Our aware
profile is estimated from earlier spells in 2020–2025 (paper: from 2011),
and bin prices are forward-filled where a bin has no trades.

## Verdict

Replicates. The European close is a large, sharply timed volume event in
New York for European ADRs (3.01pp vs 2.93pp paper excl. 2026) and a small
precise one for U.S. stocks (0.184 vs 0.193pp), moving exactly one hour
with the DST mismatch and peaking at each home exchange's closing call.
Not a tradable signal: it is a volume-pattern fact; the paper's return
reversals are weak and not shown profitable after costs. Practical use is
execution — a calendar-aware VWAP curve misallocates ~0.8pp less ADR
volume and cuts tracking error ~0.25bp on mismatch days. Caveats: the
design identifies the European clock as a bundle (cash close, auctions,
futures settlement, working day end); traders unidentified; universe is
the paper's 2026 convenience sample.
