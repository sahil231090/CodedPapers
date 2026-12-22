# Momentum in India, Part II — volatility-adjusted momentum

Replication of Dushyant Thakker, *Momentum in India, Part II:
Volatility-Adjusted Momentum* (SSRN 7807058): does ranking stocks by
12-month return ÷ volatility, instead of 12-month return alone, improve a
momentum portfolio? Nine Nifty universes, monthly reviews on five staggered
days, Jan 2018 – Aug 2026, 315 portfolios (9 lists × 5 review days × 7 scores),
built entirely from public data.

**Start here:** [`momentum_india.ipynb`](momentum_india.ipynb) — the paper
explained, momentum construction taught with a worked example on a real review
date, then results and validation against the paper. Rendered version:
[momentum_india.html](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/momentum-india/momentum_india.html).
The notebook pulls its datasets from Google Drive and displays them as they load.

**Data:** [`DATA.md`](DATA.md) is the separate, complete recipe — where to
download everything (NSE/BSE bhavcopy, corporate-action APIs, NSE Indices
constituents and TRI), how to build the adjusted panel and point-in-time
membership, how to validate each stage, and the traps (unadjusted `prevclose`,
survivorship bias, the pre-2013 membership gap). No proprietary data anywhere;
raw exchange data is not redistributed here, only code and results.

## Headline result

The paper's conclusion reproduces: **volatility adjustment reliably shallows
drawdowns and lifts Sharpe a little; it does not reliably raise return.**
Ratio drawdowns are shallower on all nine lists (paired improvement
+1.2 to +10.3pp; paper +0.7 to +9.5), Sharpe higher on most, return change
mixed (ahead at the median on 5 of 9 lists; paper 6 of 9). Holdings overlap
74–86%, exactly the paper's range; turnover and charges within ~10%.

| List | Simple CAGR ours/paper | Ratio CAGR ours/paper | Paired Δ ours/paper | Ratio maxDD ours/paper |
|---|---|---|---|---|
| Nifty 50 | 7.0/7.7 | 6.9/7.3 | −0.3/−0.4 | −37.5/−36.4 |
| Next 50 | 11.1/11.0 | 10.8/12.1 | −0.1/+1.6 | −35.9/−36.0 |
| Nifty 100 | 9.1/10.3 | 10.3/10.5 | +1.0/+0.2 | −35.8/−35.3 |
| Nifty 200 | 16.2/17.8 | 17.2/18.5 | +1.1/+0.8 | −38.5/−38.1 |
| LargeMidcap 250 | 18.7/18.2 | 19.0/20.7 | +1.2/+2.9 | −36.6/−36.0 |
| Nifty 500 | 22.8/24.4 | 21.8/23.4 | −1.1/−1.0 | −38.0/−38.4 |
| Midcap 150 | 24.4/24.3 | 24.7/24.9 | +0.7/0.0 | −37.0/−37.7 |
| Smallcap 250 | 21.2/21.9 | 21.7/23.7 | +0.9/+2.0 | −39.1/−38.5 |
| Mid-Small 400 | 25.5/24.9 | 25.1/25.2 | −0.6/+1.0 | −36.0/−36.8 |

Medians over five review days. Discrepancies concentrate in broad/small lists
(membership reconstruction, demerger/delisting adjustment, circuit-lock proxy);
paired differences — the paper's actual claim — are much closer than levels.
Not yet replicated: the four 2007-start universes (no clean public
symbol-level membership before 2013; see DATA.md §5.3).

## Contents

- `momentum_india.ipynb` / `.html` — analytics notebook, executed, outputs saved
- `DATA.md` — download / build / validate recipe for every dataset
- `download_bhavcopy.py`, `consolidate_bhavcopy.py` — NSE+BSE daily prices 2006–2026
- `download_corp_actions.py`, `build_adjusted.py` — corporate actions, adjusted panels
- `download_constituents.py`, `download_tri.py` — point-in-time membership, TRI levels
- `momentum_engine.py` — portfolio engine (rules + stated assumptions in docstring)
- `summary_medians.csv`, `metrics_by_run.csv`, `overlap_vol.csv` — results tables
