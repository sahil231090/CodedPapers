# Charting the Close — Schmerling (SSRN 7755459)

A chart-image CNN trained to predict overnight returns earns 131bp/night
in the paper — mostly bid–ask bounce (midquote-to-midquote 3bp, paying
the spread −93bp), with a surviving large-cap component (7bp/night
executable alpha). Our free-data analogue (2016–2025 daily panel,
test 2021–2025, no closing quotes): a logistic proxy on chart-window
features earns **46.5bp/night EW long–short** (FF6 alpha 46.7bp,
t=34), close-location alone 38.4bp; the effect concentrates in
illiquid/small stocks (95–102bp) vs large-cap VW 11.7bp, top-decile
names close near their lows and below a last-30-min-VWAP
pseudo-midquote, and entry at the pseudo-mid removes the spread in
the minute-bar subsample. Break-even half-spread: all-stock 23bp
(paper actual ~66bp → loses), large-cap VW 5.8bp (paper actual
~2.6bp → survives before impact/fees). Mechanism replicates;
headline not tradable, large-cap tilt possibly at small capacity.

- Notebook: [charting_the_close.ipynb](charting_the_close.ipynb) ([Colab](https://colab.research.google.com/drive/1KIBeLIaZrut7e2zajYBAz9YuoK3alWqP), executed locally, Run-all in Colab unconfirmed; rendered [HTML](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/charting-the-close/charting_the_close.html))
- Data recipe: DATA.md; results in results/ and RESULTS.md; fetch_data.py, build_panel.py, train_proxy.py, analysis.py, run_analysis.py, minute_decomp.py, simulation.py, cnn.py, train_cnn.py
