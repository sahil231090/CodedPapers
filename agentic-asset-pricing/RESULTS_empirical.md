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

