# Semiconductor returns around the clock

Replication of Yu-Shiang Liao, *Semiconductor returns around the clock:
Asian trading hours and the overnight returns of U.S. chip stocks*
(SSRN 7812919), on free data, 2010–2025.

The Asian trading session falls inside the U.S. overnight period. Net
of non-technology returns in both regions, how closely do U.S.
semiconductor overnight returns move with the same-day Asian
(Taiwan/Japan/Korea) semiconductor return — and has that changed?
The paper's answer: a 1pp higher Asian semi return is associated with
a U.S. semi overnight return higher by **2bp in 2010–2016 and 17bp in
2017–2025** (β = 0.021 → 0.171, Δ = 0.150, t = 8.65); partial
correlation 0.10 → 0.28; the rise is over twice that of hardware and
software stocks and came after supply-chain links with Asia were
already common.

## Replication result

On free data (Yahoo prices, Table A1 Asian constituents, SEC shares
for the screens — full recipe in [DATA.md](DATA.md)):

**β = 0.031 (2010–16) → 0.198 (2017–25), Δ = 0.167 (t = 9.20)**,
N = 3,428 common trading days vs the paper's 3,451. The rise, its
timing (yearly β ≤0.035 through 2015, ≥0.102 from 2017, 2022 dip,
2025 peak), the industry gradient (semi/equipment Δ ≈ 0.16–0.18 vs
hardware 0.069, software 0.093), per-country pattern, Europe control
and Asia intraday split all reproduce. Our β runs ~0.01–0.03 higher
in both periods — mainly the smaller, larger-cap survivor U.S. semi
portfolio (delisted names like XLNX are absent from free price
sources) plus fixed-list Asian non-tech; sensitivities and the full
variant table are in the notebook and `variants_vs_paper.csv`.

## Contents

- [`semiconductor_overnight.ipynb`](semiconductor_overnight.ipynb) —
  analytics notebook: paper step by step, trading-hours timeline,
  worked example, live regressions from the daily portfolio panel,
  graphs, and diff-vs-paper tables. Rendered:
  [`semiconductor_overnight.html`](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/semiconductor-overnight/semiconductor_overnight.html).
- [`DATA.md`](DATA.md) — where to download everything, how to build
  and validate it, traps (survivorship, split-adjusted screens,
  current-only GICS), licensing.
- Scripts: `build_universe.py`, `download_financedatabase.py`,
  `download_sec.py`, `build_constituents.py`, `asia_constituents.py`,
  `download_prices.py`, `download_finmind_tw.py`, `audit.py`,
  `run_regressions.py` (publicly reproducible, resume-safe).
- Result tables: `variants_vs_paper.csv`, `headline_coefficients.csv`,
  `yearly_beta.csv`, `asia_intraday_2018.csv`,
  `partial_corr_residual_share.csv`, `us_portfolio_counts_by_year.csv`,
  `asia_constituent_counts_by_year.csv`.

Raw price panels are not redistributed (see DATA.md §7); rebuild them
with the scripts, or run the notebook against a Drive folder laid out
as in DATA.md §8.
