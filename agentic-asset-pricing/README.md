# Agentic Asset Pricing — Ding, Giesecke, Pan & Pelger (SSRN 7831418)

**Verdict first.** The certification protocol works in worlds where the
truth is known, and standard in-sample practice fails exactly as the
paper claims. In our score-level simulation (2,000 worlds each, best 20
of 2,000 searched formulas registered, 542-day confirmation, α=0.10):
with no signal, hurdle t>3 declares a discovery in **97.3%** of worlds
(paper 96.8%), in-sample BH/BY/shrinkage in **100%**, while the protocol
discovery list false-certifies in **1.3%** (paper 1.9%) and the strict
list read daily in 3.6% (paper 6.6%). With five true signals, discovery
power is **83.6%** (paper 82.2%), falling to 56.3% when the edge halves
(paper 58.3%) — essentially the fresh-window BY ablation's power, with
anytime validity the ablation does not have. Conditional on a fixed
search, the protocol's error rate is flat across backtest-quality
quartiles (1.5–1.9%); the in-sample hurdle's rises to 90–100%.

**Empirical arm is a labelled analogue, not a replication.** The paper's
GPT-4o agent registers 50 machine-generated predictors at the Oct 2023
training cutoff and certifies 46 (discovery) / 18 (strict) on 542 fresh
days. That platform, its candidates and CRSP panel are not public, so we
run the identical protocol machinery on the top 50 of 153 JKP US factors
selected pre-boundary: **0 certified** by any list, median account
0.002, confirmation t median 0.12 (max 2.86) vs the paper family's
IR≈2. Even deliberate selection leakage certifies nothing. The gap is
signal strength, not procedure — known factors selected on 2010–2023
largely did not repeat in 2023–2025, and the deadline betting rule
overbets Sharpe≈0.5–0.8 signals by design (it is built for IR≈2).

**Reading.** A certificate states a registered score predicted on data
the search could not have seen; it is not novelty, persistence, or
profit after costs. The fresh window does most of the work — classical
tests read once at the end keep their level too — the e-accounts buy
exact conditional validity, arbitrary dependence, and daily reading
(BH read daily false-certifies 40% in the paper's real-returns worlds).
Descriptive/methodological result; nothing here is a tradable strategy.

## Contents
- `DATA.md` — sources, design, deviations (read first)
- `RESULTS.md` — full numbers vs paper
- `simulation.py` — Table 1 worlds + conditional check (cached)
- `empirical.py` — JKP analogue (downloads data itself)
- `agentic_asset_pricing.ipynb` / `.html` — teaching notebook
- `results/`, `figures/` — tables and charts

Run: `python3 simulation.py && python3 empirical.py && python3 build_notebook.py`

Notebook: [Colab](https://colab.research.google.com/drive/14n4BXFsjx4S2GFMMquszekxL_jsZAdP1) · [HTML](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/agentic-asset-pricing/agentic_asset_pricing.html)
