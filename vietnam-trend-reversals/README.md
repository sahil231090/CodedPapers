# Predictable but mostly mechanical — survival forecasts of trend reversals in Vietnamese stocks

Replication of Thai Hung Luu & Nhat Hao Pham Ngo, *Predictable but Mostly
Mechanical: Survival Forecasts of Trend Reversals in Vietnamese Stocks*
(SSRN 7760838). When will a Vietnamese stock's current price trend end —
and how much of that forecastability is real information, rather than
arithmetic implied by how a "trend" is defined? Trends are
directional-change swings (reversal confirmed when price moves
θ = 2 × ATR20/price against the running extreme); every open swing on
every session is a landmark survival row (140,538 rows, 88 stocks:
point-in-time VN30 members plus every listed bank, 2012–2026), scored
walk-forward 2017–2026 by Uno's C-index and integrated Brier score.

**Start here:** [`vietnam_trend_reversals.ipynb`](vietnam_trend_reversals.ipynb)
— §1 the paper explained (dummy swing, why distance-to-threshold is
mechanical), §2–3 data, coverage and a real VCB worked example with
Kaplan–Meier, §4 mechanical baselines, §5 feature blocks, §6 nonlinear
families and Holm, §7 trading/upgrade/subsamples, §8 verdict with
assertions on every headline number. Rendered version:
[vietnam_trend_reversals.html](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/vietnam-trend-reversals/vietnam_trend_reversals.html).
The notebook runs end-to-end from a fresh clone with no download: cheap
teaching computations run live on the small derived extracts in
[`data/`](data/), and the heavy walk-forward model fits are loaded as
clearly labelled cached Phase 1/2 results (also in [`results/`](results/)).

**Data:** [`DATA.md`](DATA.md) is the separate, complete recipe — exact
public sources (CafeF bulk archives + per-ticker patch, Vietcap for one
name, the authors' MIT seed tables, Yahoo/CBOE/Treasury/GPR for the
overnight global block), how to download, build and validate every
panel, and the traps (venue-movers truncated in bulk, back-adjustment,
09:00 point-in-time alignment, gold rolls, CafeF's rolling snapshot).
Raw market data is **not redistributed** here — only code, results and
derived aggregates; you fetch the series yourself under the providers'
terms (CafeF's included).

## Headline result

Reversal timing is predictable out of sample, and **~87% of the gain is
mechanical** (paper ~88%): knowing only the distance to the reversal
threshold already gets most of the way from Kaplan–Meier to the main
model (walk-forward test 2017–2026, Uno C, τ = 20):

| Model | C ours | C paper |
|---|---:|---:|
| Kaplan–Meier (KM) | 0.500 | 0.500 |
| Random-walk null (RW) | 0.589 | 0.588 |
| Distance only (DIST) | 0.601 | 0.601 |
| Age + distance (M) | 0.602 | 0.602 |
| + stock/local features (ABCx, pre-registered) | 0.620 | 0.619 |
| + overnight global (ABCDx, main model) | 0.616 | 0.616 |

- **Beyond mechanics?** ABCx − flexible mechanical: ΔC = **+0.021**
  [0.011, 0.031] (paper +0.020), but the ΔIBS interval includes zero, so
  the pre-registered test **fails** — better ranking, not better
  probabilities, exactly as in the paper.
- **Global adds nothing.** ABCDx − ABCx: ΔC = **−0.004**
  [−0.008, −0.001] — overnight global markets slightly *hurt*, in every
  model family computed. Note ABCx (0.620) already beats the paper's
  ABCDx headline (0.616) in this build too.
- **No trading value.** Forecast-based exit Sharpe **0.56 vs paper 0.39**
  (very threshold-sensitive; inner-year details unspecified),
  buy-and-hold **0.67 vs 0.70**, simple DC exit 0.56 vs 0.53. The
  conclusion replicates: the model exit beats neither DC exit nor
  buy-and-hold after costs, though exits halve drawdown.
- **Nonlinear post-hoc:** GBM-ABC and static-NN improve both metrics
  unadjusted, **0 of 4 computed comparisons survive Holm** (paper: 4/7
  unadjusted, 1/7 after Holm — the GRU). Honest compute note: both
  random survival forests and GRU-ABCD were stopped for compute (hours
  per spec; per-fold checkpoints cached and resumable), and our GRU-ABC
  is the weakest match (0.609 vs 0.617) — which is exactly the paper's
  Holm survivor, so that single claim is **not confirmed** here. Block E
  (bank NPL ratios + news counts, null in the paper) is likewise not
  replicated; see DATA.md.

Full numbers: [`RESULTS_phase1.md`](RESULTS_phase1.md) (blocks A–C,
mechanical baselines, ABCx), [`RESULTS_phase2.md`](RESULTS_phase2.md)
(global block, nonlinear, trading, upgrade, subsamples), tables in
[`results/`](results/). Known deviations that matter: IBS levels run
~0.004 below the paper for every model including KM (a Brier-formula
variant; all ΔIBS comparisons match), rows +0.9% vs the paper (fuller
patch pre-history passes the 250-session filter earlier), modal
hyperparameters instead of inner-year tuning, CafeF adjusted prices
instead of the authors' own adjustment.

## How to run

Notebook only (no download): open
[`vietnam_trend_reversals.ipynb`](vietnam_trend_reversals.ipynb) and Run
All — it reads `data/*.csv` relative to this folder (or the repo root)
and needs only numpy, pandas and matplotlib.

Full rebuild from public sources: follow [`DATA.md`](DATA.md) — fetch
CafeF bulk + patch, the authors' seeds and the global series, then run
the scripts in order (`fetch_patch.py`, `build_panel.py`,
`build_rows.py`, `fetch_global.py`, `build_global.py`, `run_phase1.py`,
`rw_null.py`, `bootstrap.py`, `run_linear_phase2.py`,
`run_nonlinear_phase2.py`, `bootstrap_phase2.py`,
`run_trading_phase2.py`, `subsamples.py`, `upgrade.py`, and finally
`make_notebook_extracts.py` to regenerate `data/`). Scripts write
intermediates to `./work/` (override with the `VN_WORK` environment
variable) and scores to `./results/`; model runs cache per-model
predictions and per-fold checkpoints, so re-running resumes instead of
refitting. Long steps log progress per fold/model; if a step produces
no progress output for ~20 minutes, kill it, diagnose, and restart from
cache rather than letting it grind silently.

## Attribution and licensing

Independent implementation from the paper; no author code was executed.
Point-in-time VN30 membership, bank listing spells and market-rule
schedules are read as data from the authors' replication package
(GitHub `HungLuuSB/vn-trend-reversals`, Zenodo doi:10.5281/zenodo.24589608),
© 2026 Thai Hung Luu and Nhat Hao Pham Ngo, released under the MIT
licence. Prices and global series come from CafeF, Vietcap (VCI), Yahoo
Finance, CBOE, the US Treasury and the Caldara–Iacoviello GPR index;
none of that market data is redistributed here, and the derived panels
you build locally should be treated as provider data for sharing
purposes — rebuild rather than redistribute (see DATA.md, Licensing).
