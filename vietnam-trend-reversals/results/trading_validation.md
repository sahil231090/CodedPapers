# Trading engine validation (Phase 2)

Engine: `scripts/trading.py` (see its module docstring for interface and
every construction decision). Validation run 2026-12-24:
`python scripts/trading.py`
(load ~10s wall under CPU contention; whole validate ~12s user time,
~30 simulations + 3x2000 block bootstraps; single strategy run <1s user).

Defaults: annual reset (sell at first open of each year) for exit
strategies, continuous BH, entry on swing confirmation (no 250-session
filter), T+2 earliest sell open = buy+2, adjusted open-to-open returns
(forward-filled marks on missing opens), raw-price limit fill checks,
unknown limit (UPCoM) fills, costs buy 0.15% / sell 0.25% of slot.
Mechanical tau: prior-year proxy (tau_y maximises constant-tau net Sharpe
within year y-1 using pred_M, ties to larger tau); 2017 tau = 0.40 default
(no 2016 predictions supplied). Schedule: 2017 .40, 2018 .40, 2019 .25,
2020 .60, 2021 .40, 2022 .30, 2023 .60, 2024 .35, 2025 .30, 2026 .35.

## Results vs paper Table 11 (2017-2026, main cost 0.40%)

| Strategy | Ann %pa (paper) | Sharpe (paper) | MaxDD % (paper) | Sharpe 0.2% | Sharpe 0.8% | Sharpe close | Sharpe known | Sharpe floor |
|---|---|---|---|---|---|---|---|---|
| Mechanical (M) | 3.85 (4.1) | 0.438 (0.43) | -22.7 (-23.7) | 0.594 (0.57) | 0.127 (0.17) | 0.518 (0.48) | 0.382 (n/a) | 0.371 (n/a) |
| DC exit | 6.35 (5.6) | 0.558 (0.53) | -24.0 (-23.7) | 0.678 (0.65) | 0.318 (0.29) | 0.656 (0.61) | 0.514 (0.55) | 0.502 (0.47) |
| Buy-and-hold | 14.81 (13.9) | 0.672 (0.70) | -46.8 (-45.5) | 0.673 (0.70) | 0.670 (0.69) | 0.702 (0.67) | 0.651 (0.67) | 0.672 (0.70) |

Annualised return = mean daily x 252 (geometric: mech 3.52, DC 5.87,
BH 13.16). Held fraction: mech 0.327, DC 0.500, BH 1.001.
Trades (filled buys+sells): mech 5681, DC 5671, BH 99.
Turnover one-way traded slot-weight: mech 13.65/yr, DC 13.63/yr, BH 0.25/yr.
Vol: mech 8.8%, DC 11.4%, BH 22.0%.

Paired block bootstrap (block 20, 2000 resamples) Sharpe differences:
mech-DC -0.120 [-0.395, +0.153]; mech-BH -0.234 [-0.678, +0.202];
DC-BH -0.114 [-0.492, +0.254]. (Paper model-DC [-0.36, 0.09],
model-BH [-0.64, 0.16].)
PSR: mech 0.911, DC 0.957, BH 0.981. DSR(N=16) with trial-Sharpe variance
estimated from the 18 strategy x variant Sharpes above (var 0.0253,
SR0 0.286): mech 0.680, DC 0.799, BH 0.884. Paper model DSR 0.58 (N=16),
0.38 all-configs; the trial set/variance behind theirs is not stated, so
DSR is not directly comparable without the paper's trial set.

## Key evidence / sensitivities

- Annual reset is inferred, not stated: continuous simulation gives
  DC Sharpe 0.671 / ann 8.05% and mech 0.526 / 4.81%, far from Table 11;
  annual reset matches Sharpe, drawdown and both cost columns for DC and
  mech within ~0.03-0.04. BH annual-reset Sharpe 0.654 vs continuous
  0.672 (paper 0.70); BH defaults to continuous.
- Tau 2017 matters a lot: mech Sharpe 0.278 (tau .25) to 0.466 (tau .50+)
  holding the rest of the schedule fixed. Proper inner-year (2016) tau
  from a full inner-year run may move mech materially.
- Entry restricted to rows (250-session filter): DC ann 5.65 / Sharpe
  0.523 / DD -21.7 (ann/Sharpe closer, DD farther); mech 3.11 / 0.379
  (farther). Default is swing-confirmation entry for all exit strategies.
- Settlement strict (earliest sell open buy+3): DC Sharpe 0.548, mech
  0.421 (both slightly closer to paper; ann farther for mech). Default
  buy+2.
- No forward-fill of missing opens: DC 6.19 / 0.547 / -23.6, mech
  3.79 / 0.434, BH 14.47 / 0.658. Mixed; default forward-fills marks.
- Venue from bank spells vs panel label: main results identical;
  known-limits variant differs by <=0.004 Sharpe.
- Known-limits variant is the main mismatch: paper DC Sharpe rises
  0.53 -> 0.55 when unknown-limit trades are forbidden, ours falls
  0.558 -> 0.514 (UPCoM banks never traded). BH known 0.651 vs paper 0.67.
- Fill frictions bind rarely at the open: DC buys blocked at ceiling 15,
  sells at floor 32, settlement-blocked sell-days 47 (mech 164);
  663/5671 DC fills on unknown-limit days.
- Remaining gaps (DC ann +0.75pp, BH ann +0.9pp, BH Sharpe -0.03) are
  consistent with Phase-1 data differences (rows 140,538 vs paper
  139,241; CafeF adjusted prices vs author-computed adjustments) rather
  than engine mechanics: cost-sensitivity slopes match the paper closely
  at every cost level.
