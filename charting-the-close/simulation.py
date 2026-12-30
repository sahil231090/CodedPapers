"""Bid-ask bounce simulation: how a chart model can 'earn' 131bp/night.

Roll (1984) world: midquote is a random walk with (almost) no overnight
drift; the closing trade print sits inside the spread, often at bid or ask.
A score that reads where the close sits in the spread (what the paper's CNN
largely learns from the last chart bar) sorts stocks whose trade-price
overnight return mechanically reverses the closing bounce. Measured from
the midquote the effect mostly vanishes; paying the spread to enter loses
money. Parameters are calibrated to the paper's Table 2 magnitudes
(extreme-decile quoted spread ~132bp, top decile closes 44bp below mid)
so the pattern, not an exact fit, is the point.
"""
import numpy as np
import pandas as pd


def simulate(n_stocks=3600, n_days=500, seed=7, score_noise_bp=95.0,
             large_cap_alpha_bp=4.0):
    rng = np.random.default_rng(seed)
    liq = rng.random(n_stocks)                      # 1 = most liquid
    h_med = np.exp(np.log(120) - liq * np.log(120 / 1.5))   # half-spread bp
    h = rng.lognormal(np.log(h_med), 0.55)          # per-stock half-spread
    u = rng.random((n_days, n_stocks))
    x = np.where(u < 0.42, -1.0, np.where(u < 0.84, 1.0,
                                          rng.uniform(-1, 1, (n_days, n_stocks))))
    cm = x * h                                      # close vs midquote, bp
    # true overnight midquote move: noise + small large-cap component that
    # the close position genuinely predicts (paper's surviving ~7bp exec)
    true = np.where(liq > 0.7, -x * large_cap_alpha_bp, 0.0) \
        + rng.normal(0, 150, (n_days, n_stocks))
    # opening print partly mirrors closing position (auction imbalance)
    open_bounce = (-x * 0.45 + rng.choice([-1, 1], (n_days, n_stocks)) * 0.35) * h
    r_trd = true - cm + open_bounce                 # close trade -> open trade
    r_mid = true + open_bounce                      # close mid -> open trade
    r_midmid = true * 0.1 + rng.normal(0, 150, (n_days, n_stocks)) * 0.1
    # executable: long pays ask (cost h - cm vs trade price), short sells bid
    score = -cm + rng.normal(0, score_noise_bp, (n_days, n_stocks))
    dec = np.argsort(np.argsort(score, axis=1), axis=1) * 10 // n_stocks
    rows = []
    for d in range(10):
        m = dec == d
        rows.append(dict(
            decile=d + 1,
            r_trd=np.where(m, r_trd, np.nan).mean() if False else np.nanmean(np.where(m, r_trd, np.nan)),
            r_mid=np.nanmean(np.where(m, r_mid, np.nan)),
            r_midmid=np.nanmean(np.where(m, r_midmid, np.nan)),
            cm=np.nanmean(np.where(m, cm, np.nan)),
            spread=np.nanmean(np.where(m, 2 * h, np.nan)),
        ))
    tab = pd.DataFrame(rows)
    top, bot = dec == 9, dec == 0
    exec_ls = (np.nanmean(np.where(top, r_trd - (h - cm), np.nan))
               - np.nanmean(np.where(bot, r_trd + (h + cm), np.nan)))
    summary = dict(
        trade_ls=tab.r_trd.iloc[9] - tab.r_trd.iloc[0],
        mid_ls=tab.r_mid.iloc[9] - tab.r_mid.iloc[0],
        midmid_ls=tab.r_midmid.iloc[9] - tab.r_midmid.iloc[0],
        exec_ls=exec_ls,
        cm_top=tab.cm.iloc[9], cm_bot=tab.cm.iloc[0],
        spread_top=tab.spread.iloc[9],
    )
    return tab, summary


if __name__ == "__main__":
    tab, s = simulate()
    print(tab.round(1).to_string(index=False))
    print({k: round(v, 1) for k, v in s.items()})
    print("paper: trade 131, mid-open 41, mid-mid 3, exec -93, "
          "C/m top -44 bot +45, spread top 132")
