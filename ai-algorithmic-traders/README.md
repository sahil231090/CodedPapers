# Do AI-Algorithmic Traders Lead to Market Instability? — Fan, Pelger & Yu (SSRN 7830758)

> **Status: needs refinement.** The mechanism replicates but the levels
> overshoot: standard-market price gap 27.9% vs the paper's filtered
> 20.0%, pump-and-dump census 32.4% vs 5.3%. This build uses 8
> unfiltered seeds vs the paper's 32 NashConv-filtered seeds, a
> shortened NashConv screen, and GAE/bootstrap deviations from the
> stated training protocol (see DATA.md). Refinement means full
> NashConv filtering over 32 seeds and a closer training protocol to
> close the level gap; until then treat headline levels as
> unfiltered-ensemble values, not equilibrium estimates.

One informed AI trader (capacity 2 of 16) against M uninformed AI
traders with noisy signals, all learning by multi-agent PPO in a
linear-impact market with periodic fundamental revelation. Independent
reimplementation from the paper text; no external data (simulated
market). Grid M ∈ {1,2,4,6} × information gap {0,50,100}%, 8 seeds
per config, unfiltered (paper: 32 seeds, NashConv-filtered).

The mechanism replicates, the levels overshoot: terminal price gap
rises with the information gap at every M and humps at M=2 (standard
market 27.9% vs paper filtered 20.0%; all-informed 6.9% vs 7.0%),
informed profit at the standard market 910/game vs 893, uninformed
profit collapses to negative at the 100% gap, under-correction in
26% of standard-market games vs 22%, and the counterfactual reaction
value 7.2/step vs the paper's 7.3. But unfiltered markets run hotter
than the paper's filtered ones — gaps far higher at the 100% gap
(M=2 56.9% vs 43.6% unfiltered), pump-and-dump census 32% vs 5.3%,
informed corrective share 0.80 vs ~0.89 — and a shortened NashConv
screen does not close the level gap. Width-64 extension (ours) does
worse (gap 32.6%). Simulation of learned behaviour, not a tradable
strategy.

- Notebook: [ai_algorithmic_traders.ipynb](ai_algorithmic_traders.ipynb) ([Colab](https://colab.research.google.com/drive/1IGbl3iBsZX5fhtxw-Fm0bgm6tkCjw6FG), executed locally, 0 errors, Colab Run-all unconfirmed; rendered [HTML](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/ai-algorithmic-traders/ai_algorithmic_traders.html))
- Data/config recipe and deviations: DATA.md; results in RESULTS.md and results/; figures generated into figures/ by analyse.py and embedded in the notebook
- Code: ai_traders.py (environment + PPO), train_grid.py, analyse.py, nashconv.py, test_env.py, build_notebook.py
