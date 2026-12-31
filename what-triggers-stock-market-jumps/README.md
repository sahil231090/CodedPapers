# What Triggers Stock Market Jumps? — Baker, Bloom, Davis & Sammon (SSRN 3821973)

Next-day newspaper accounts of 1,179 US daily jumps (|return| ≥ 2.5%,
1900–2023), human-coded into 17 reasons. From the authors' posted WSJ
codings, Table 1's US columns replicate exactly (max diff 0.005pp):
macro news 23.6%, corporate 11.2%, monetary policy 7.7%, government
spending 6.5%, unknown 17.4% (10.5% since 1980), policy in aggregate
36.2%. Monetary + government-spending jumps are upward 2.3× as often as
downward and much more likely after a crash (put slope −0.24 jump-days /
−0.16 all-days on French 1926+ returns vs paper −0.29/−0.14 on CRSP
1900+); clarity about jump reasons rose over the century and monetary
jumps foreshadow lower volatility. Descriptive measurement of perceived
causes, not a tradable signal. Non-US markets, bond jumps, intraday
concentration and firm dispersion are not replicated (data not posted /
paywalled) — see DATA.md.

**Extension 2023+ (ours, labelled).** Authors' codings end in 2022.
We code the 14 US jumps since 2023 (none in 2023; French returns to
2026-10-30) from WSJ archive-page headlines for each jump day + next
day (the authors' source; headlines collected locally, not
redistributed). Trade policy is 42.9% of attribution vs 1.4% in
1980–2022, policy aggregate 71.4%, unknown 0%; validation against
authors on 21 known 2019–2022 jumps gives 57% primary-category match
(overlap 0.57; earlier CNBC/squawk version 43%/0.42, same trade-policy
share), so levels are indicative, direction robust. See RESULTS.md /
DATA.md.

- Notebook: [what_triggers_stock_market_jumps.ipynb](what_triggers_stock_market_jumps.ipynb) ([Colab](https://colab.research.google.com/drive/1BZqcRISSFzA2ODblWr_cBOrc2VRKFj4G), executed locally, Run-all in Colab unconfirmed; rendered [HTML](https://htmlpreview.github.io/?https://github.com/sahil231090/CodedPapers/blob/main/what-triggers-stock-market-jumps/what_triggers_stock_market_jumps.html))
- Data recipe: DATA.md; results in results/ and RESULTS.md; fetch_data.py, analysis.py, extension.py, build_notebook.py
- Jump codings: Baker, Bloom, Davis & Sammon, posted at
  https://sites.google.com/view/stock-market-jumps/home — fetched by
  script, not redistributed here.
