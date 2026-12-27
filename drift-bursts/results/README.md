# Results (derived tables only)

`scripts/build_sample.py` and `scripts/backtest.py` write these
files here; the notebook reads them (locally, or from
GitHub raw when run in Colab). No raw Binance ticks are stored in this
repo (CC BY-NC-SA, code-fetch only — see ../DATA.md).

Expected files once the build has run:

| File | Contents |
|---|---|
| `daily_summary.csv` | One row per symbol-day: ticks, daily max \|T\|, T sd, share of evaluations \|T\|>4 / >6, day return |
| `cluster_events.csv` | One row per cluster-peak event at each threshold c (4, 6, calibrated): t*, T, r_pre, r_post5, r_post60 (%), ticks, activity ratio, duration |
| `reversal_summary.csv` | Per symbol × c × sign: n, clusters/day, signed returns, 5m/60m reversal slopes with day-block bootstrap CIs, median activity |
| `year_summary.csv` | c = 4 reversal summary split by calendar year |
| `calibration.json` | Per symbol: `c90_daily` (10%-of-days cutoff), `c_1cluster` (≤1 cluster/day cutoff) |
| `example_day.csv` | 5-second T/price evaluation series for one representative BTC day (derived, for the notebook's example figure) |
| `backtest_summary_configs.csv` | Fade-backtest configs: fee/maker/fixed-c sensitivities |
| `backtest_summary_extra.csv` | Fixed-c grid, horizon variants, gross-only |
| `backtest_grid_latency_horizon.csv` | Latency x horizon gross/net grid |
| `backtest_trades_main_wf.csv` | Main-config trade-level table (835 trades) |
| `backtest_wf_thresholds.json` | Walk-forward thresholds by symbol x test year |
