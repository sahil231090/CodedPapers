# Crypto prices and the weekend reopening of the FX market

Replication of Eze & Mirdala, SSRN 7803958, on free data.

The interbank FX market closes Friday 17:00 New York and reopens Sunday 17:00, but crypto venues quote implied FX all weekend (BTC in EUR ÷ BTC in USDT ≈ EUR/USD). Does the weekend crypto move predict where FX reopens? Yes, but weakly: only about a tenth of the weekend crypto move reaches the reopening quote in 2021–2026, about a fifth in held-out 2020. A 1% weekend crypto move foreshadows a ~0.1% reopening move (median response ~0.03).

**[View the executed notebook with all outputs](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/crypto-weekend-fx-reopening/crypto_weekend_fx.html)** — paper explainer, panel construction, scatter, by-currency betas, Table 2 comparison, Monday-fix test.

## Result (eq. 3, weekend reopening)

| Specification | Ours | Paper |
|---|---|---|
| Main 2021–26 LS (283 weekends) | **0.092** (0.042), CI [0.026, 0.187] | 0.11 (0.05), [0.02, 0.21] |
| Median | 0.024 | 0.03 |
| Quote-age 30 / 60 min | 0.447 / 0.411 | 0.43 / 0.39 |
| Excl. Turkey 22 Mar 2021 | 0.102 | 0.11 |
| Excl. tariff weekend 1 Feb 2025 | 0.053 | 0.05 |
| Hold-out 2020 | 0.220 | 0.20 |
| Sign agreement main / hold-out | 56% / 68% | 56% / 68% |
| Monday-fix endpoint eq. (1) | 0.195 (0.105) | 0.20 (0.10) |

By currency: EUR 0.129, AUD 0.130, MXN 0.315, PLN 0.071, JPY 0.278 — matching the paper's text; GBP/ZAR/TRY not significant.

## Three honest differences

1. **β 0.092 vs 0.11 is sample composition, not specification.** Weekend counts match exactly (283 main, 49 hold-out); we are ~70 route-weekends short because Binance's public *archive* has gaps (BTCZAR/USDTZAR missing months that actually traded, PLN routes start late, GBP/AUD delisted 2023). The paper presumably pulled Binance API history, which fills archive gaps.
2. **2020 hold-out N=287 vs their 225** — the archive includes GBP/AUD/ZAR routes in 2020 that their frozen coverage excludes. Estimates still match (0.22 vs 0.20); our hold-out forecast CI excludes zero, theirs doesn't.
3. **Expanding-window forecast sign differs** (+0.037 vs −0.018 loss reduction) — their exact forecast design isn't fully specified in the text; flagged, not resolved.

## Data — all free, not included in this repo

Raw data (~0.5GB) is recreated by the downloaders:

- `download_binance.py` — Binance hourly spot klines, 26 pairs, from data.binance.vision (free, no key) → `data/binance/`
- `download_histdata.py` — HistData.com 1-minute FX bid bars, 8 pairs (`pip install histdata`; timestamps fixed EST, converted +5h to UTC) → `data/histdata/`
- `download_controlled.py` — controlled-economy benchmarks from free public APIs: NBU official USD/UAH, BCRA A3500, Bank of Russia official, MOEX USD000UTSTOM hourly/daily, tgju Tehran dollar, Nobitex BTC-IRT daily → `data/controlled/`
- ECB reference rates: eurofxref history zip from ecb.europa.eu → `data/fixes/eurofxref-hist.csv`. Fed H.10 noon rates and argentinadatos blue/MEP/CCL history are also free (see caveats).

Then `python weekend_tests.py` builds the panel and runs the full Table 2 / eq. (1) suite. The derived weekend panel (`weekend_panel.csv`, 3,860 route-weekends) *is* included, so the notebook reruns without the raw download.

## Contents

- `crypto_weekend_fx.ipynb` / `.html` — executed notebook (outputs saved).
- `weekend_tests.py` — panel construction (endpoint rule, quote-age limits) + full test suite: LS/median, weekend & moving-block bootstrap, exclusions, hold-out forecast + Clark–West, sign/permutation, Monday-fix eq. (1).
- `weekend_panel.csv` — derived route-weekend panel.
- `download_binance.py`, `download_histdata.py`, `download_controlled.py` — data downloaders.

## Caveats

- Binance archive gaps (ZAR/PLN especially) — API history would fill them.
- MOEX USD trading halted June 2024 under sanctions: no 2025 rows, resumes 2026 — verify before use in the controlled-economy leg.
- The Fed H.10 series used in exploration came via a GitHub mirror because FRED blocks scripted downloads — verify against FRED before publishing numbers from it.
- HistData Nov 2026 ends 13 Nov (their lag); quote-age filtering handles the rest.
