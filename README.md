# CodedPapers

Papers, explained and replicated in code. Each folder takes one paper, walks through it, and reproduces its headline results on real data where possible.

## Papers

- [Field theory and intrinsic metric of the implied volatility surface](implied-volatility-field-theory/) — Le Coz, Ioselevich & Bouchaud (arXiv:2612.25552). Five parameters describe how the whole implied-volatility surface moves together; replicated on SPX options 2021–2023.
- [Crypto prices and the weekend reopening of the FX market](crypto-weekend-fx-reopening/) — Eze & Mirdala (SSRN 7803958). Weekend crypto-implied FX weakly predicts the Sunday reopening (~0.1 pass-through); replicated on free Binance/HistData data, 2020–2026.
- [Momentum in India, Part II: volatility-adjusted momentum](momentum-india/) — Thakker (SSRN 7807058). Ranking by 12-month return ÷ volatility shallows drawdowns on all nine Nifty universes without reliably raising return; replicated 2018–2026 from public NSE/BSE data, with a separate [DATA.md](momentum-india/DATA.md) build recipe.
- [Semiconductor returns around the clock](semiconductor-overnight/) — Liao (SSRN 7812919). U.S. chip overnight returns move with same-day Asian semiconductor returns far more in 2017–2025 than 2010–2016 (β 0.021 → 0.171 in the paper; 0.031 → 0.198 replicated on free data), with a separate [DATA.md](semiconductor-overnight/DATA.md) build recipe.
- [Market making and informed trading: leakage of information](market-making-leakage/) — Cartea, Mathieu & Sánchez-Betancourt (SSRN 7808482). A market maker who pays for the informed trader's signal leaks it through her quote skew; inventory skew substitutes for information, and perfect information can be worth exactly zero. Theory paper — explained and simulated, clean case and Table 2 leakage grid replicated.
- [A zoo of factors or a zoo of choices?](factor-zoo/) — Lettau & Pelger (draft Oct 2026, *Annual Review of Financial Economics*). A "factor" is the output of four choices; the review's core cited test is run on the exact 370 decile portfolios (37 anomalies, Nov 1963–Dec 2017): Lettau–Pelger (2020) Table 1 replicates to rounding and RP-PCA beats PCA 2.65× out of sample under their rolling design, with a separate [DATA.md](factor-zoo/DATA.md) public-fetch recipe and Fama–French bonus validation.
