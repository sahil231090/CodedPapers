# Results — Charting the Close (Schmerling, SSRN 7755459)

Labelled free-data analogue: AlphaPilot daily panel 2016–2025
(delisted-included, unadjusted), train 2016–2019 / validate 2020 /
test 2021–2025, universe close ≥ $1 + 20d dollar volume ≥ $50k
(~5.5–9k/day). Scores: logistic proxy on chart-window features and
close-location sort; scaled CNN on 2025 (below). Pseudo-midquote
decomposition on 33 seasonal months of HF minute bars. See DATA.md
for non-comparabilities; compare with the paper's 2021–2025 yearly
spreads (56–118bp) and fixed-split 2020–2025 tables, not the 25-year
131bp headline.

## Headline (EW long–short overnight, trade price, 2021–2025)

| Sample | Proxy bp (t) | Close-location bp (t) | Paper |
|---|---:|---:|---|
| All EW | 46.5 (35.5) | 38.4 (41.6) | 130.6 (2001–25); 84–118/yr 2021–25 |
| Price ≥ $5 EW | 30.7 (24.2) | 25.7 (27.9) | 55.2 |
| Illiquid (dvol20 < $250k) EW | 102.2 (65.1) | 64.4 (50.4) | — |
| Liquid (dvol20 ≥ $1m) EW | 19.1 (10.7) | 17.6 (15.7) | — |
| Size bottom 30% EW | 95.2 (46.1) | 104.5 (78.9) | 251.1 |
| Size top 30% EW | 10.7 (7.0) | 10.6 (10.4) | 19.0 |
| Size top 30% VW | 11.7 (5.1) | 10.0 (3.7) | 19.4 trade; 7.2 exec alpha 2004–25 |
| All VW | 29.0 (9.4) | 18.2 (7.2) | 30.8 |

FF6 alpha, all EW proxy: 46.7bp (t=34.4); large-cap VW proxy 12.3bp
(t=5.3). Yearly proxy LS 2021–2025: 47, 45, 48, 50, 43bp — stable,
positive every year, roughly half the paper's CNN level (weaker
model, broader universe, later sample).

Deciles (proxy): overnight −18.2bp (D1) → +28.2bp (D10), monotone;
close location 0.86 → 0.22; close vs daily VWAP +78bp → −90bp;
range widest in extreme deciles. Paper: −52 → +78bp, close 45bp
above / 44bp below midquote.

Close-to-close LS (proxy, all EW) 25.9bp and next-day open-to-close
−19.0bp: much of the overnight move reverses intraday, as in the
paper (mid-mid 3bp, open-to-mid −37bp; ours are trade-price based,
so levels differ).

## Pseudo-midquote decomposition (minute bars, 33 months)

Entry at last-30-min VWAP instead of closing trade: LS overnight
18.7bp (t=5.6) → **−7.1bp** (t=−2.2); pseudo-mid-to-pseudo-mid
−26.3bp. Top decile closes 12.1bp below pseudo-mid, bottom decile
13.5bp above (paper: −44/+45bp vs quoted mid; pseudo-mid averages
half an hour of trades, so the gap is mechanically smaller). Sign
pattern matches the paper's bounce decomposition; levels are not
comparable.

## Executable / break-even

No quotes, so break-even entry half-spread per leg (= LS/2):
all EW proxy 23.3bp vs paper extreme-decile quoted half-spread
~66bp → loses money paying the spread, as in the paper (−93bp).
Large-cap VW proxy break-even 5.8bp vs paper large-cap half-spread
~2.6bp (2004+) → survives paper-sized spreads before impact/fees,
consistent with the paper's 7.2bp executable alpha. Long-only top
decile (all EW) 28.3bp trade, break-even half-spread 28.3bp.

## Simulation

Roll-style bounce simulation calibrated to paper Table 2: score =
noisy read of close-vs-mid gives trade LS ~123bp, mid-open ~39bp,
mid-mid ~0bp, executable ~−63bp (paper 131/41/3/−93). The pattern
needs no true alpha.

## Verdict

Mechanism replicates: a one-number close-location sort earns most
of the proxy, predictability concentrates in illiquid/small stocks,
top-decile names close near their lows and below pseudo-mid, and
the all-stock portfolio cannot pay realistic spreads. Levels are
smaller than the paper's (model capacity, universe, sample), so
this supports the bid–ask-bounce interpretation rather than
re-estimating 131bp. The large-cap overnight residual appears too
(VW ~12bp trade/alpha) and survives paper-sized spreads on
break-even arithmetic; capacity small, intraday reversal present.
Headline not tradable; large-cap tilt possibly, at tens of
millions at most.

## Scaled CNN

Pure-NumPy CNN, paper image encoding/architecture at 8/16/32 filters
(13,729 params vs 647,425; parameter count pins same-padding geometry
exactly). Synthetic bounce world: AUC 0.733, decile spread +121bp,
corr(score, close-location) −0.875 — it learns the mechanism.
Real data: trained 157k sampled images 2016–2019, 3 epochs,
validation AUC 0.518 (2020); 2025 Jan–May monthly AUCs 0.48–0.52,
full-year scoring capped for compute. The scaled/undertrained CNN
does not recover the paper's signal on real data; the logistic
proxy and close-location sort carry the analogue. CNN itself is
therefore not replicated at paper scale — stated plainly.
