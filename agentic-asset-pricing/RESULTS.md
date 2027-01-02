# Results — Agentic Asset Pricing

## Simulation arm (score-level Gaussian abstraction)

Synthetic worlds as in the paper's Table 1, implemented as a disclosed score-level Gaussian abstraction (`simulation.py`, 2,000 reps/world, same order as the paper's 2,000): 2,000 formulas in 30 characteristic groups, best 20 registered, 542-day confirmation, alpha = 0.10, daily score sd sigma = 0.05, search period 2,000 days. Each characteristic has 4 carrier formulas with loading w ~ U[0.5, 0.85] inheriting the characteristic signal (mu = w x signal; non-carriers mu = 0), so in world B about 15.2 of the 20 registered formulas are truly non-null. Formula noise has a common factor (rho = 0.002) plus a carrier-weighted group factor (rho_c = 0.3; two carriers of one characteristic correlate ~0.13); search t-statistics carry a 1.03x noise inflation (naive t under weak score autocorrelation). Betting payoff u = clip(score/(5 sigma), -1, 1); the deadline fraction (eq. 10 approximation) is the larger of the Kelly fraction u_hat/v_hat and the deadline fraction log(target/E)/((T-day) u_hat), with prior weight 4 on the search-implied prior, eps = 0.0001, cap 0.9, target M/(alpha(k+1)) by search rank k, and continuing accounts scaled by min(1, sqrt(target/E)) after reaching target. Discovery = closed e-BH (exact O(M^3) mean-consistency check, validated against brute-force subset closure); strict = e-Holm at the end and as the union over daily reads. World A column = probability of any false discovery (= FDR in the global null); worlds B/C = power, the mean fraction of registered true signals discovered. Monte Carlo SEs are in `results/table1_simulation.csv`.

| Procedure | A false (paper) | B power (paper) | C power (paper) |
|---|---|---|---|
| Protocol discovery (closed e-BH, end) | 0.013 (0.019) | 0.836 (0.822) | 0.563 (0.583) |
| Protocol strict (e-Holm, end) | 0.013 (0.019) | 0.705 (0.686) | 0.411 (0.463) |
| Protocol strict (e-Holm, union over daily reads) | 0.035 (0.066) | 0.719 (0.741) | 0.429 (0.510) |
| Ablation fresh-window t, BH | 0.097 (0.095) | 0.900 (0.894) | 0.699 (0.690) |
| Ablation fresh-window t, BY | 0.021 (0.031) | 0.832 (0.817) | 0.566 (0.585) |
| Ablation fresh-window t, Holm | 0.096 (0.089) | 0.813 (0.808) | 0.534 (0.574) |
| Current practice in-sample hurdle t>3 | 0.973 (0.968) | 0.981 (0.997) | 0.981 (0.998) |
| Current practice in-sample hurdle t>3.79 | 0.195 (0.193) | 0.887 (—) | 0.884 (—) |
| Current practice in-sample BH (registered) | 1.000 (1.000) | 1.000 (—) | 1.000 (—) |
| Current practice in-sample BY (registered) | 1.000 (1.000) | 1.000 (—) | 1.000 (—) |
| Current practice in-sample shrinkage approx. | 1.000 (1.000) | 1.000 (—) | 1.000 (—) |
| Boundary violation: discovery (closed e-BH, end) | 0.320 (0.125) | — | — |
| Boundary violation: strict (e-Holm, union daily) | 0.374 (0.337) | — | — |

**Conditional on search** (`results/conditional.csv`, synthetic analogue of the paper's Table 2): 200 realised null searches held fixed, confirmation redrawn 100 times each, grouped by backtest-quality quartile (mean search t of the registered 20). The protocol's conditional any-false rate is essentially flat across quartiles — discovery 0.015–0.019, strict union 0.033–0.041 — as conditional validity requires, while the in-sample hurdle t>3 declares a (false) discovery in 0.900–1.000 of searches, rising with backtest quality. The paper's real-returns Table 2 reports the same flat protocol profile against a hurdle error rate of 0.556 in the top-100 backtests; the levels are not comparable (real returns with leakage/dependence vs this Gaussian abstraction, where even the fresh-window BH ablation is conditionally flat at 0.092–0.102 because confirmation is independent of search by construction).

**Deviations / honest gaps.** (i) The protocol is more conservative at the end of the window than in the paper (discovery/strict-end false rates below the paper's 0.019, union-daily below 0.066): with Gaussian scores the betting wealth of null accounts tends to peak mid-window and decay by day 542, whereas the paper's panel-based scores presumably keep more wealth alive to the end. Error control itself is never violated. (ii) Fresh-window BY is more conservative than the paper's 0.031, the usual independence price of the BY correction. (iii) The boundary-violation variant is full-sample leakage (selection on search+confirmation); it inflates the strict-union false rate to roughly the paper's level but overshoots on end-of-window discovery, so the paper's violation is probably partial rather than full-sample. (iv) In-sample BH/BY/shrinkage are applied to the registered 20 only (selection-unadjusted), which is the reading under which the paper's 1.000 arises; shrinkage is a James-Stein approximation, not the paper's exact estimator. (v) Power is measured per registered true formula; if the paper measures it per true characteristic, levels shift slightly but the ordering across procedures and worlds is the same. (vi) The exact eq. 10 betting formula is approximated from its stated ingredients (cap, prior weight, eps, target, continuing accounts); the wealth-protection scaling after reaching target is our addition and is disclosed in the code.

**Verdict.** The simulation reproduces the paper's qualitative Table 1: standard in-sample practice declares discoveries almost always when nothing is predictable (hurdle t>3 false rate ~0.95, in-sample BH/BY/shrinkage ~1.00), the protocol keeps its false rate well under alpha = 0.10 in the null world and under daily peeking, and it retains most of the fresh-window ablation's power when signals are real, including when the edge halves in confirmation. Nothing here is tradable evidence by itself; it is a check that the certification logic behaves as claimed in worlds where the truth is known.


# Empirical arm — labelled JKP analogue (fragment)

**Not the paper's empirical study.** Paper: GPT-4o agent registers 50 machine-generated predictors at the 31 Oct 2023 boundary, scored by daily rank correlation over 542 days to 30 Dec 2025. Analogue: top 50 of the 153 JKP US EW long-short factors by signed in-sample t over 2010-01-01..2023-10-31 (3481 trading days; published sign kept, no flipping), scored by the daily factor return itself over 2023-11-01..2025-12-31 (543 trading days; paper ends one day earlier). Same eq. (10) betting rule (cap 0.9, prior weight 4, eps 1e-4, target M/(0.1(k+1)), continuing accounts), closed e-BH / e-Holm lists at alpha=0.10, five-sigma scale primary, natural scale second. Script: `empirical.py` (downloads JKP itself); tables in `results/empirical_*.csv`; figure `figures/empirical_accounts.png`.

## Headline vs paper (alpha = 0.10, five-sigma scale unless stated)

| quantity | paper (of 50) | analogue honest50 |
|---|---:|---:|
| discovery list, end (closed e-BH) | 46 | 0 |
| strict list, end (e-Holm) | 18 | 0 |
| strict list, union over days | 33 | 0 |
| discovery / strict, natural scale | 49 / 16 | 0 / 0 |
| strict union, natural scale | 21 | 0 |
| discovery / strict at 5% | 43 / 11 | 0 / 0 |
| discovery / strict at 1% | 18 / 4 | 0 / 0 |
| read at 30 Dec 2025 (542d, as paper) discovery / strict | 46 / 18 | 0 / 0 |
| in-sample min t of registered 50 | 4.9 | 1.88 (max 5.14) |
| in-sample hurdle t>3 / t>3.79 | 50 / 50 | 21 / 9 |
| in-sample BH / BY / Holm | 50 / 50 / 50 | 50 / 45 / 29 |
| ablation fresh t BH / BY / Holm | 47 / 41 / 36-38 (RW 44, not run) | 0 / 0 / 0 |
| median end account; accounts > 10 | 47; 35 | 0.00209; 1 |
| positive confirmation mean | — | 26/50 |
| confirmation t median / max | — | 0.12 / 2.86 |
| mean pairwise score corr. (confirm) | 0.50 | 0.10 (returns) |

Strict list (honest50, five-sigma): empty. Discovery list: empty. e-Holm bar at end: 488 (paper eq. 9; 1/alpha=10 plus shortfalls). Largest end accounts: fnl_gr1a 30.7 (confirm t 2.86), nncoa_gr1a 6.83 (confirm t 2.63), mispricing_mgmt 1.94 (confirm t 2.26), debt_gr3 0.918 (confirm t -0.70), lnoa_gr1a 0.64 (confirm t 2.13).

## Leakage analogue (deliberate boundary violation)

Register instead the top 50 by confirmation-period t (t range 0.54..3.07; 19/50 overlap with the honest list), keeping scale and prior pre-boundary so only selection leaks. Five-sigma lists: discovery 0/50, strict 0/50 (0% vs honest 0%), strict union 0/50. Paper: leaked prompts raise the strict share from 48% (size-matched random subfamilies of its main run; its headline strict share is 18/50=36%) to 71%. Classical ablation on the leaked list (for scale): BH 3, BY 0, Holm 1 of 50.

## All-153 family sensitivity (M=153)

Registering all 153 JKP factors (no selection): five-sigma discovery 0/153, strict 0/153, strict union 0/153; natural discovery 0/153, strict 0/153. Classical fresh-t on all 153: BH 0, BY 0, Holm 0; in-sample (search) BH 50, BY 26, hurdle t>3 21 of 153. (Daily closed-e-BH counts are not tabulated for M=153; end-of-window discovery and daily strict/union are.)

## Reading / caveats

- The analogue certifies far less than the paper, and the gap is in the signals, not the procedure: the honest top-50's confirmation t has median 0.12 and max 2.86 over 543 days, only 26/50 keep a positive mean, and their search t (max 5.14, min 1.88) is already far below the paper's registered family (min 4.9). Known published factors selected on 2010-2023 largely did not repeat in 2023-2025; the paper's candidates, by contrast, kept an annualised IR around 2.
- Eq. (10) stakes are large relative to these signals: median mean stake 0.57 (aiming at the 500 target), versus a Kelly stake of roughly 0.24 at the median search Sharpe (0.76 annualised; scaled sd 0.2). Variance drag therefore drives the median account to 0.00209 even though 26/50 means stay positive, and the sign gate freezes losers once their estimated mean turns negative. The rule is built for IR~2 scores; on Sharpe~0.5-0.8 factors it overbets by design. Even the leaked family certifies nothing: its best confirmation t is only 3.07 and the e-Holm bar sits near 478 because almost every account is far below 10.
- Natural scale is not comparable: the paper's natural score is a rank correlation (daily sd ~6%), ours is a return (daily sd a few bp), so even at the 0.9 stake cap the natural accounts move by ~0.9 x return per day and can certify almost nothing by construction. Five-sigma is the comparable scale.
- JKP factors are known/published, not agent-generated; returns are not rank-correlation scores; EW long-short returns are gross (costs ignored, and a certificate is not a trading claim); the boundary is a calendar date, not an LLM cutoff for these factors -- the only thing kept pre-boundary is this selection rule, its scale and its prior. The leaked run shows what selection on the confirmation window alone does to the same machinery.
- Five-sigma clipping binds on 0.1% of confirmation factor-days (paper: <0.01% for its scores).



## Theory checks

- Null e-account (20,000 paths, adaptive stake): mean E_T 0.915 ≤ 1, P(sup E ≥ 10) 0.077 ≤ 0.10, P(sup ≥ 200) 0.0026 — Ville bound holds.
- Paper's numerical example (mean 0.01, sd 0.06, rescaled sd 0.2, stake 0.8): log growth 0.0137/day (paper ~0.0135), doubling ~51 days, account ~1,645 after 542 days (paper ~1,500).
- Power targets: first certification M/α = 200/500/2,000 for M=20/50/200; required annualised IR over 2 years ≈ 2.30/2.49/2.76 by ½IR²·years = log target. Monthly ceiling: (1+0.9·0.03)^25 = 1.95, P(reach 200) ≤ 0.0097 — daily scoring is essential, as paper states.

## Verdict

Simulation/protocol arm replicates qualitatively and near-quantitatively: in-sample corrections declare discoveries almost always under the null after adaptive search; protocol keeps error well under α including daily reading and conditional on search; power retained when edge persists or halves. Empirical 46/18 certification is not replicable free (platform/candidates/CRSP not public); JKP analogue certifies 0/50, showing the protocol does not manufacture evidence for weak known factors and the betting rule overbets low-Sharpe signals. Certificate ≠ novelty/profit; fresh window is the main ingredient, e-accounts add anytime/conditional validity. Not tradable as stated.
