# Phase 2 results — Vietnam trend reversals (Luu & Pham Ngo, SSRN 7760838)

Built 2026-12-24. Phase 1 (blocks A–C, mechanical baselines, ABCx) is in
`RESULTS_phase1.md`; this phase adds Block D global, nonlinear families,
the trading test, the upgrade test and subsamples. Independent
implementation; author seeds read as data (MIT), no author code executed.
Modal Table S1 hyperparameters fixed per model (no inner tuning), as
Phase 1. IBS levels run ~0.004 below the paper for every model including
KM (Brier-formula variant, Phase 1); ΔIBS matches, decisions unaffected.

**Compute note (explicit skips):** three of the paper's seven post-hoc
nonlinear models were **not completed** and are excluded below —
`rsf_ABC`, `rsf_ABCD` (random survival forest, 100 trees; smoke test
extrapolated to hours per spec on the build machine) and `nn_seq_ABCD` (GRU;
1 of 10 folds done, ~1h remaining when stopped). Completed folds/models
are cached as `pred_<model>.npy` with per-fold checkpoints
(`pred_<model>_partial.npy` + done-list), so resuming never refits a
completed fold. Everything else in Phase 2 scope is complete.

## Block D global + ABCDx (main model)

14 features / 12 series (Yahoo ^GSPC, ^IXIC, DX-Y.NYB, GC=F, BZ=F, ^HSI,
000001.SS, VND=X, CNY=X; VIX; US 10y; GPR daily), point-in-time
alignment per §3.5: last value public before 09:00 VN next session,
returns/changes since previous VN session (cumulative over HOSE
holidays), US close 16:00 NY, Treasury 18:00 NY, FX London day-end,
GPR from Wednesday after next Monday, gold return missing on inferred
roll days (calendar rule reproducing 82/83 pre-2020 volume-spike days;
145 dates / 3.9% of rows missing, all other features complete).
**FRED was unreachable from the build network**; VIX is CBOE's own history
(VIXCLS source) and UST10 is Treasury daily par yield XML (DGS10
source) — same underlying series, latest vintage.

| Model | C ours | C paper | IBS ours | IBS paper |
|---|---:|---:|---:|---:|
| ABCx (Phase 1) | 0.620 | 0.619 | 0.1931 | 0.1974 |
| **ABCDx (main)** | **0.616** | **0.616** | 0.1938 | 0.1980 |
| ABCD (no δx) | 0.620 | 0.618 | 0.1930 | 0.1978 |
| MBCDx | 0.617 | 0.616 | 0.1936 | 0.1979 |
| ABCDx_bank | 0.616 | 0.616 | 0.1938 | 0.1980 |

Paired moving-block bootstrap, 1,000 resamples (paper Table 6/8):

- **H1 ABCDx − KM:** ΔC [0.106, 0.126], ΔIBS [−0.0134, −0.0091] —
  supported (paper [0.105, 0.126] / [−0.0139, −0.0094]). ABCDx per-year
  C 0.598–0.638 (paper 0.599–0.632).
- **H2 ABCDx − ABCx:** ΔC −0.004 [−0.008, −0.001], ΔIBS +0.0007
  [0.0000, 0.0014] — **global block adds nothing, slightly hurts**
  (paper ΔC [−0.008, 0.001], ΔIBS [−0.0003, 0.0018]; not supported).
  Same in every family computed: ABCD−ABC ΔC [−0.002, 0.000];
  MBCDx−MBCx [−0.007, −0.000]; Cox [−0.012, −0.001];
  GBM [−0.024, −0.008], ΔIBS [0.0030, 0.0071] (paper [−0.024, −0.009] /
  [0.0024, 0.0055] — near-exact). Bank interactions: ΔC [−0.001, 0.001],
  joint Wald p = 0.68 (paper p = 0.453) — nothing.
- Distance-only share of ABCDx gain: 0.101/0.116 = **87%** (paper ~88%).

Global signs (full-sample ABCDx_bank, light ridge, clustered SEs):
S&P×δ −0.023 (paper −0.016), Nasdaq×δ −0.034 (paper −0.042),
VIX-chg×δ +0.015 (paper +0.015) — all predicted signs, none significant
(one-sided p 0.24 / 0.13 / 0.18; Holm 0.37 / 0.37 / 0.37; paper Holm
0.37 / 0.25 / 0.37).

## Nonlinear families vs M_flex (post-hoc, Table 12 design)

| Model | C ours/paper | IBS ours/paper | ΔC vs M_flex [CI] | ΔIBS [CI] | p | Holm p* | Improves |
|---|---|---|---|---|---:|---:|---|
| cox_ABCx | 0.618/0.619 | 0.1938/0.1974 | — | — | — | — | — |
| cox_ABCDx | 0.613/0.614 | 0.1948/0.1984 | — | — | — | — | — |
| gbm_ABC | 0.612/0.612 | 0.1914/0.1957 | [0.001, 0.025] | [−0.0036, −0.0005] | 0.019 | 0.068 | Yes |
| gbm_ABCD | 0.596/0.597 | 0.1961/0.1995 | [−0.016, 0.010] | [0.0004, 0.0054] | 0.988 | 0.988 | No |
| nn_static_ABCD | 0.612/0.614 | 0.1913/0.1955 | [0.001, 0.025] | [−0.0039, −0.0003] | 0.017 | 0.068 | Yes |
| nn_seq_ABC (GRU) | 0.609/0.617 | 0.1906/0.1943 | [−0.001, 0.021] | [−0.0050, −0.0010] | 0.044 | 0.088 | No |
| rsf_ABC / rsf_ABCD / nn_seq_ABCD | skipped (compute) | 0.611/0.605/0.614 paper | — | — | — | — | — |

\* Holm over the 4 nonlinear comparisons computed (paper: over 7).
Paper: 4/7 improve unadjusted, 1/7 after Holm (nn_seq_ABC).
Ours: **2/4 improve unadjusted (gbm_ABC, nn_static_ABCD), 0 after
Holm.** The GRU is our weakest C match (−0.008 vs paper; architecture
details — lr/batch/activation — are unspecified in the paper, so this
is the main replication risk, and it is exactly the paper's Holm
survivor). Directionally the same story: flexible models improve
probabilities (ΔIBS < 0 for ABC/static/seq) by a few thousandths;
global block hurts trees.

## Trading test (§4.10, Table 11)

Long-only, equal-weight universe slots, open execution, T+2 settlement,
price-limit fill rules on raw prices, τ chosen each year on the inner
validation year (inner-model predictions), annual-reset convention
inferred (continuous simulation is far from the paper on every
strategy; reset matches mech/DC/B&H Sharpe/DD/cost slopes — see
`results/trading_validation.md`).

| Strategy | Ann % ours/paper | Sharpe ours/paper | MaxDD % ours/paper | Sh 0.2% | Sh 0.8% | Sh close | Sh known-limits | Sh floor |
|---|---|---|---|---|---|---|---|---|
| Model exit (ABCDx) | 5.4 / 3.5 | **0.56 / 0.39** | −22.0 / −22.7 | 0.71 | 0.28 | 0.63 | 0.48 | 0.50 |
| Mechanical exit (M) | 4.2 / 4.1 | 0.47 / 0.43 | −22.8 / −23.7 | 0.62 | 0.16 | 0.56 | 0.41 | 0.40 |
| DC exit | 6.3 / 5.6 | 0.56 / 0.53 | −24.0 / −23.7 | 0.68 | 0.32 | 0.66 | 0.51 | 0.50 |
| Buy-and-hold | 14.8 / 13.9 | 0.67 / 0.70 | −46.8 / −45.5 | 0.67 | 0.67 | 0.70 | 0.65 | 0.67 |

τ schedule (model): 2017–18 0.50, 2019 0.25, 2020–21 0.60, 2022 0.25,
2023 0.60, 2024 0.55, 2025 0.30, 2026 0.35. Sharpe is very
τ-sensitive (constant τ: 0.09 at 0.25 → 0.56 at 0.60); our model-exit
level is above the paper's mainly through high chosen τ in
2017/2020/2021/2023 (inner-year simulation details are unspecified).
**Conclusion replicates:** model exit does not beat DC exit
(ΔSharpe +0.01 [−0.23, +0.22]; paper [−0.36, +0.09]) or buy-and-hold
(−0.11 [−0.55, +0.33]; paper [−0.64, +0.16]) — **H5 not supported**.
PSR 0.96; DSR(N=16) 0.82 with trial-variance from our 24
strategy×variant Sharpes (paper 0.58; trial set/variance unspecified,
not comparable). Exit strategies halve drawdown vs B&H, as paper.

## Market-upgrade test (H4, exploratory, in-sample)

λ̂ on post-announcement × global index η_D: **negative (wrong sign for
H4)**, inside the placebo distribution (placebo λ̂ −1.86…+0.61 at
7 Oct 2016–2023; ours −0.99 on our η_D scale — paper −0.058 on theirs;
scale of η_D is not pinned by the paper). Joint Wald on 10
post-announcement global interactions p = 0.94 (paper 0.733).
**No change detected, low power — as paper.** Date-clustered SEs are
far too small vs placebo dispersion (paper's own warning).

## Subsamples (Table 14, point estimates)

ABCDx C by slice: 2017–19 0.611 (paper 0.618), 2020–21 0.617 (0.627),
2022 0.605 (0.599, below M's 0.621 — the exception year, as paper),
2023–26 0.622 (0.615), banks 0.625 (0.620), VN30 non-banks 0.605
(0.609), ex-UPCoM-only banks 0.615 (0.615), known-limits/no-limit-close
0.612 (0.616). Row counts within ~30 of paper per slice. k = 1.5/3
robustness not run (row rebuild + refits; deferred, not cheap).

## Verdict

Phase 2 replicates the paper's conclusions: reversal timing is
predictable vs KM (H1 yes), ~87% mechanical, **overnight global
information adds nothing in any family (H2 no)**, signs as predicted
but insignificant, no upgrade sensitivity change (H4 no), **no trading
value after costs (H5 no)**, flexible models improve probabilities by
thousandths post-hoc with nothing surviving Holm in our computed set.
Open items: RSF ×2 + nn_seq_ABCD (compute-skipped, resumable from
cache), k robustness, Block E (out of scope, author snapshot route).
Notebook-ready: predictions for 17 models cached, results CSVs in
`results/`.
