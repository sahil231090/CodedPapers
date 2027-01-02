# Data and design — Agentic Asset Pricing replication

No private data. Simulation is synthetic; empirical analogue downloads
public JKP factor data by script (`data/` gitignored, raw data not
redistributed).

## Paper design (what we target)
- Boundary = LLM training cutoff (GPT-4o, Oct 2023); unrestricted
  adaptive search before, M candidates registered with formula, sign,
  universe, score, betting rule fixed.
- Score: daily signed Spearman rank correlation of signal vs next-day
  market-neutral returns; five-sigma scale clip(score/(5·sd_pre),−1,1)
  primary, natural scale second.
- Evidence account E←E(1+λX), deadline betting rule eq. (10):
  target h=M/(α(k+1)), α=0.10, stake
  1{μ̂>0}·min(0.9, sqrt(2[log h−log E]+/(n_t(q̂+10^-4)))),
  prior weight 4, continuing growth stake after target.
- Lists: closed e-BH (discovery, FDR) and e-Holm eq. (9) (strict,
  FWER), end of window + union of daily strict lists.
- Simulation Table 1: synthetic panel 1,500 stocks × 30 characteristics,
  search emulator 2,000 formulas → best 20, 542-day confirmation,
  worlds A (null) / B (5 true, daily rank corr 0.003–0.03) / C (edge
  halves), 2,000 reps.
- Empirical: M=50 agent formulas, 542 days 1 Nov 2023–30 Dec 2025,
  discovery 46, strict 18, union 33; in-sample all pass, min t 4.9;
  ablation BH 47 BY 41 Holm 36–38; leakage strict share 48%→71%.

## Our simulation (score-level abstraction, disclosed)
Gaussian formula scores directly (no stock panel): 2,000 formulas in
30 groups, 4 carriers/group inheriting signal w~U[0.5,0.85], daily
score sd 0.05, search 2,000 days, group/common factor correlation,
search-t noise inflation 1.03×. ~15.2/20 registered true in world B
(paper ~16). Betting rule approximated from eq. (10) ingredients
(empirical arm implements eq. (10) exactly); shrinkage is James–Stein
approximation. Boundary violation = full-sample selection leakage
(paper's is probably partial; ours overshoots discovery 0.320 vs 0.125).

## Empirical analogue (labelled, not replication)
JKP (Jensen–Kelly–Pedersen, jkpfactors.com, CC BY-NC) 153 US EW
long-short daily factors. Search 2010-01-01–2023-10-31 (3,481 days,
same count as paper pre-boundary), register top 50 by signed t,
published sign kept. Confirmation 2023-11-01–2025-12-31 (543 days;
30-Dec 542-day reading also reported). Score = daily factor return,
five-sigma clip(ret/(5·sd_pre)) primary. Exact eq. (10), closed e-BH,
e-Holm, α=0.10 (1%/5% tabulated), in-sample hurdles/BH/BY/Holm,
fresh-t ablation, leakage analogue (top 50 by confirmation t),
all-153 sensitivity.
Caveats: known published factors ≠ agent candidates; return ≠ rank
correlation (natural scale non-comparable, sd a few bp); calendar
boundary ≠ LLM cutoff; gross EW returns, costs ignored; deterministic
selection ≠ adaptive agent search.
