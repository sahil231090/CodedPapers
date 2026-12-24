# Lettau–Pelger (2020) — empirical design & Table 1 targets

## 0. Which paper is which (important)

There are **two** Lettau–Pelger 2020 papers, and the spec conflates them:

1. **"Estimating Latent Asset-Pricing Factors"**, *Journal of Econometrics* 2020, 218(1), 1–31
   (NBER WP 24618, May 2018, rev. June 2018). Theory paper; empirical §7 is short,
   uses **N = 370** (all deciles), and its **Table 1** contains exactly the spec's numbers.
2. **"Factors That Fit the Time Series and Cross-Section of Stock Returns"**,
   *Review of Financial Studies* 2020, 33(5), 2274–2325 (NBER WP 24858, July 2018).
   The "companion paper" cited in (1). Empirical paper; headline cross-section is
   **N = 74** (extreme deciles), with N = 370 and N = 98 in the Supplemental Appendix
   (draft 29 Jan 2020, publicly accessible via OUP). Its numbers differ slightly from (1).

Sources used: NBER WP 24618 PDF; Nov 26 2018 draft of (1) via AEA (near-final JoE text);
RFS Supplemental Appendix for (2); Pelger's research page / EconPapers for publication details.
The RFS main text itself is paywalled; where only the supplement/slides support a claim, that is flagged.

URLs:
- https://www.nber.org/system/files/working_papers/w24618/w24618.pdf
- https://www.aeaweb.org/conference/2019/preliminary/paper/856bBz58 (Nov 2018 draft of JoE paper)
- https://www.nber.org/papers/w24858 (companion WP landing page)
- RFS supplement: OUP CDN, `hhaa020_supplementary_data.pdf` (signed link; search the filename)

## 1. Data

- **Universe / source**: U.S. firms in CRSP; anomaly characteristics per Novy-Marx & Velikov (2016),
  McLean & Pontiff (2016), Kogan & Tian (2015); portfolio data are **the Kozak–Nagel–Santosh (KNS)
  dataset, shared by its authors** (JoE §7, fn 22–23).
- **37 vs 50 anomalies**: KNS constructed **50** anomalies; 13 are available only for a significantly
  shorter horizon, so LP keep the **37 available for the full sample** (JoE §7 fn 23).
  RFS robustness uses **49** anomalies from 11/1973 (N = 98 extreme deciles, T = 530; Supp. §SA.1).
- **Portfolios**: single-sorted **deciles** per anomaly → **N = 370** = 37×10 (JoE headline).
  **Extreme deciles** (decile 1 + decile 10 only) → **N = 74** = 37×2 (RFS headline; Supp. §SA.1:
  "main text focuses on … 37 extreme deciles … N = 74"; all-decile N = 370 is robustness there).
- **Sample / T**: **T = 650 months** everywhere. But the dates are inconsistent in the JoE paper:
  §7 text and Table 1 say **07/1963–12/2017 (T = 650)** and Figs. 8–9 say 07/1963–12/2016 (T = 650);
  neither span is 650 months (Jul 1963–Dec 2017 = 654; Jul 1963–Dec 2016 = 642).
  The RFS supplement consistently says **November 1963–December 2017, T = 650** (Supp. §SA.1,
  Tables SA.I/SA.III notes), which *is* 650 months. **Use Nov 1963–Dec 2017**; treat "07/1963"
  in the JoE WP/draft as an error carried through revisions (unchanged in the Nov 2018 draft).
- **Excess returns**: portfolio return minus risk-free rate **from Kenneth French's website** (JoE §7).
- **Weighting / breakpoints / rebalancing**: LP themselves only say "yearly rebalanced decile
  portfolios" (JoE §7). The inherited KNS construction (per KNS/Haddad–Kozak–Santosh and later
  users of the identical dataset) is: NYSE/AMEX/NASDAQ stocks, **value-weighted** portfolios,
  **NYSE breakpoints**; annual characteristics rebalanced yearly, monthly characteristics
  (e.g. momentum, reversals) updated monthly. Flag: VW/NYSE-breakpoint detail is *not* stated
  in LP JoE §7 — it comes from the KNS data construction.
- **The 37 anomalies** (abbreviations as in LP slides/SDF figures; full names in Supp. Table SA.V
  for the 49-anomaly extended set):
  indrrevlv, indmomrev, indrrev, season, valprof, mom12, valmomprof, inv (investment/assets),
  ciss, igrowth, sp, ep, accrual, value, prof (gross profitability), aturnover, valmom, cfp,
  momrev, growth (asset growth), lrrev, indmom, ivol, valuem, strev, size, mom (6m), roaa,
  lev, divp, noa, invcap, roea, sgrowth, gmargins, price, shvol.
  The 12 extra in the 49 set (Supp. Table SA.V) include rome, nissa, nissm, sue, roe, roa,
  repurch, fscore, shortint, betarb, age, … (see SA.V for the full 49 with long–short means/SDs).

## 2. Estimator (RP-PCA)

- Model: X_ti = F_t'Λ_i + e_ti, APT: E[X_i] = Λ_i'E[F] (JoE §2, eqs. in §2–3).
- **Objective** (JoE §3): minimise over Λ, F
  (1/NT)Σ_ti (X̃_ti − F̃_t'Λ_i)² + ((1+γ)/N)Σ_i (X̄_i − F̄'Λ_i)²
  i.e. unexplained (demeaned) variation + pricing-error penalty. (June 2018 WP writes the
  penalty weight as γ; Nov 2018 draft as 1+γ — same estimator, see eigen-form below.)
- **Eigen-form**: Λ̂ ∝ top-K eigenvectors of **(1/T)X'X + γ·X̄X̄'**
  = Cov̂(X) + (1+γ)X̄X̄'. **γ = −1 ⇒ ordinary PCA** on the covariance matrix; γ = 0 ⇒ PCA on
  undemeaned second moment. ⚠️ Parameterisation trap: code that forms Cov̂ + γX̄X̄' needs
  γ_code = 1 + γ_LP = **11** to match LP's γ = 10.
- **Weighting**: JoE §3 introduces cross-sectional weighting Q and states "in our empirical
  application we only consider Q = inverse diagonal matrix of return standard deviations"
  (i.e. correlation-type PCA: normalise each portfolio by its SD, apply inverse weighting to
  eigenvectors afterwards). ⚠️ But RFS Supp. Table SA.IV ("normalized by SD") reproduces
  Table SA.III numbers *exactly*, suggesting either the RFS main results already use the
  normalised version or SA.IV is a copy error. A replication should try both and report which
  matches Table 1 (see §5).
- **Factor construction / scaling**: Λ̂ = √N × (top-K eigenvectors); F̂ = (1/N)·X·Λ̂
  (= XΛ̂(Λ̂'Λ̂)⁻¹Λ̂' in general). Factors identified only up to invertible rotation; sign of each
  factor is arbitrary and does not affect SR/RMS α. No sign convention is imposed in the paper.
- **γ headline = 10** (JoE Table 1 caption; RFS throughout). Sensitivity: Fig. 8 (JoE) plots
  SR/RMS α/idio. var. vs γ ∈ [0, 20] for K = 1…6 — the 5th factor "seems to require γ > 5 to
  be detected"; 6th factor adds little ⇒ **K = 5** chosen. Supp. §SA.1/Fig. SA.7 (N = 74):
  "five factors and γ around 10 yield close to optimal in- and out-of-sample results."
  (Earlier slides/double-sort work used γ = 100; not the headline single-sort design.)
- **K values tabulated**: K = 3 and K = 5 (Table 1 / SA.III); K = 1…10 in sensitivity figures
  and Supp. Table SA.I (individual-factor means/variances/SRs).

## 3. Evaluation

- **In-sample**: full T = 650 months, factors/loadings estimated on the whole sample.
- **Out-of-sample**: **rolling window of 20 years (240 months)**, re-estimated as the window
  moves (loadings using data up to t are used at t+1 — i.e. monthly re-estimation; JoE §7).
  No single split date; with Nov 1963 start the first OOS month is ≈ Nov 1983, giving
  ≈ 410 OOS months (inferred arithmetic, not stated). RFS also reports **cross-validation**:
  sample split into 3 equal subsamples, estimate on one, evaluate on the other two, average
  (Supp. §SA.1, §SA.3).
- **Sharpe ratio**: **maximum (tangency) SR of the K factors**, weights Σ_F⁻¹μ_F (JoE §7).
  **Monthly, NOT annualised** — e.g. FF5 tangency SR = 0.32 and first-factor SR = 0.13
  (Supp. Table SA.I) are monthly magnitudes (×√12 ⇒ ≈1.1 and ≈0.45 annual).
  OOS SR = mean/SD of the OOS return series formed with tangency weights estimated in each
  rolling window and applied to next month's factors (JoE §7).
- **Pricing error**: **RMS α** = √((1/N)Σ_i α_i²), α_i = intercept from time-series regression
  of asset i's excess return on the factors (JoE §7). Units **%/month** (returns in %).
  OOS α: cross-sectional projection of X_{t+1} on loadings estimated through t; the mean OOS
  error vector gives α, its variance gives idiosyncratic variation (JoE §7; Supp. §SA.3(a)).
  Test assets = the same portfolios used for estimation (N = 370 JoE / N = 74 RFS headline).
- **Idiosyncratic variation**: average residual variance after regressing out factors, in
  **(%/month)²** (values ≈10.8 ⇒ residual SD ≈3.3%/month; JoE Table 1 prints "%", Supp.
  labels the column σ_e but values are variances).
- **Cross-sectional R²**: **not tabulated** in JoE Table 1 or Supp. Table SA.III (only
  SR / RMS α / idio. var.). Where R² appears (RFS/Supp. §SA.3, Figs. SA.2/SA.5–SA.6) it is the
  uncentred KNS-style measure **R² = 1 − α'α / μ'μ**, μ = vector of mean excess returns
  (eq. for R²_OOS / R²_XV,1 in Supp. §SA.3). Any R² "target" must be computed, not quoted.

## 4. Table 1 targets — spec verified, with provenance

**Spec claim is exactly JoE (NBER WP 24618) Table 1: N = 370, γ = 10, K = 5.**
RP-PCA SR 0.53 in / 0.45 out vs PCA 0.24 / 0.17; RMS α 0.14 / 0.12. ✔

JoE Table 1 (N = 370, γ = 10; SR monthly, RMS α %/mo, idio. var. (%/mo)²):

| Model | SR in | RMSα in | Idio in | SR out | RMSα out | Idio out |
|---|---|---|---|---|---|---|
| RP-PCA K=3 | 0.23 | 0.17 | 12.75 | 0.18 | 0.15 | 14.57 |
| PCA K=3    | 0.17 | 0.17 | 12.68 | 0.14 | 0.15 | 14.66 |
| RP-PCA K=5 | **0.53** | **0.14** | 10.76 | **0.45** | **0.12** | 12.70 |
| PCA K=5    | **0.24** | 0.14 | 10.66 | **0.17** | 0.14 | 12.56 |

RFS Supplemental Appendix Table SA.III (γ = 10; same units; Nov 1963–Dec 2017) — **updated numbers**:

| Cross-section | Model | SR in | RMSα in | Idio in | SR out | RMSα out | Idio out | SR XV | RMSα XV |
|---|---|---|---|---|---|---|---|---|---|
| N=74  | RP-PCA K=3 | 0.37 | 0.24 | 13.85 | 0.31 | 0.22 | 15.33 | 0.33 | 0.28 |
| N=74  | PCA K=3    | 0.23 | 0.26 | 13.72 | 0.10 | 0.26 | 15.82 | 0.21 | 0.31 |
| N=74  | RP-PCA K=5 | 0.59 | 0.16 | 10.40 | 0.50 | 0.15 | 12.04 | 0.50 | 0.21 |
| N=74  | PCA K=5    | 0.31 | 0.22 | 10.27 | 0.24 | 0.19 | 11.95 | 0.38 | 0.22 |
| N=74  | FF5        | 0.32 | 0.26 | 15.96 | 0.30 | 0.19 | 13.68 | 0.21 | 0.41 |
| N=370 | RP-PCA K=3 | 0.24 | 0.17 | 12.75 | 0.20 | 0.15 | 14.38 | 0.23 | 0.20 |
| N=370 | PCA K=3    | 0.17 | 0.17 | 12.66 | 0.13 | 0.15 | 14.46 | 0.19 | 0.18 |
| N=370 | RP-PCA K=5 | 0.57 | 0.13 | 10.80 | 0.47 | 0.12 | 12.69 | 0.46 | 0.15 |
| N=370 | PCA K=5    | 0.25 | 0.14 | 10.67 | 0.17 | 0.14 | 12.56 | 0.28 | 0.15 |
| N=370 | FF5        | 0.32 | 0.16 | 13.56 | 0.30 | 0.13 | 13.66 | 0.21 | 0.28 |
| N=98  | RP-PCA K=5 | 0.55 | 0.17 | 10.35 | 0.42 | 0.15 | 13.01 | 0.41 | 0.22 |
| N=98  | PCA K=5    | 0.33 | 0.20 | 10.24 | 0.22 | 0.19 | 12.85 | 0.33 | 0.23 |

Note the N = 370 K = 5 RP-PCA SR moves 0.53/0.45 (JoE) → 0.57/0.47 (RFS supplement);
RMS α 0.14 → 0.13 in-sample. A replication landing near either pair is consistent;
state which vintage is being targeted. (SMV-selected-factor rows also in SA.III, omitted here.)

## 5. Intermediate benchmarks

- **Variance signal / weak factors** (JoE Table 2, N = 370): eigenvalues of ΛΣ_FΛ' normalised
  by average idiosyncratic variance (residuals from 6 PCA factors):
  PCA: 8.05, 0.27, 0.21, 0.14, 0.05, 0.03; RP-PCA (γ=10): 8.05, 0.27, 0.21, 0.14, 0.05, 0.04;
  FF5: 8.00, 0.21, 0.17, 0.03, 0.02, 0.00. Text: 5th factor signal ≈0.05 ⇒ weak factor;
  4th/5th factor is weak with high SR, picked up only by RP-PCA (JoE §7).
  Fig. 9: normalised eigenvalues of (1/(NT))X'(I + γ11'/T)X separate from PCA for weaker
  factors; γ = 10 "sufficient for strengthening the signal", incl. 6th factor.
- **Individual factors** (Supp. Table SA.I, N = 370): incremental-factor SRs RP-PCA vs PCA —
  F1 0.13/0.13, F2 0.18/0.10, F3 0.09/0.04, F4 0.21/0.15, F5 **0.47**/0.11, F6 0.26/0.08.
  The 5th RP-PCA factor is the high-SR weak factor. (Mean/variance columns are for the
  unrotated factors; SR is for the incremental uncorrelated component.)
- **Factor interpretation / correlations**: JoE §2: first factor "always very strongly
  correlated with an equally-weighted market factor"; first eigenvalue ≈10× rest of spectrum,
  2nd/3rd ≈2–3× residual spectrum. RFS (editor's summary): five factors with economic meaning
  — one is the market, two high-SR factors matter for time-series variation and the SDF, two
  others for the cross-section. Supp. Table SA.VII: generalised correlations of latent factors
  with proxy factors (top-10% loadings, N = 370) RP-PCA: 1.00, 0.99, 0.98, 0.96, 0.87; with
  37 long–short anomaly factors: 0.99, 0.99, 0.98, 0.93, **0.64** (5th factor not spanned by
  long–short factors). No tabulated correlations with FF/momentum factor-by-factor in the
  accessible texts — do not invent; FF5 enters only as a benchmark model (tables above).
- **Proxy factors** (Supp. Table SA.VI, N = 370, K = 5): proxy RP-PCA SR 0.51 in / 0.41 out,
  RMS α 0.12/0.12; proxy PCA 0.28/0.23, RMS α 0.14/0.13.

## 6. Version differences

- JoE WP (June 2018) → Nov 2018 draft → JoE 2020: empirical §7/Table 1 numbers **unchanged**
  (incl. the 07/1963 date inconsistency); objective penalty written γ → 1+γ (notation only);
  JEL adds C58. Published JoE text is paywalled (ScienceDirect); no evidence of changed empirics.
- JoE vs RFS companion: same estimator/γ = 10/K = 5, but RFS headline is N = 74, adds
  double-sorted portfolios, SMV/KNS comparisons, cross-validation, proxy factors, individual
  stocks; sample stated correctly as Nov 1963–Dec 2017; N = 370 numbers revised slightly
  (Table SA.III vs JoE Table 1, §4 above). Earlier (2017–early 2018) slides used
  Jul 1963–Dec 2016, T = 638, K = 6, γ = 100 — superseded; do not target those.

## 7. Replication checklist (design decisions to lock)

1. Target vintage: JoE Table 1 (0.53/0.45) or RFS SA.III N=370 (0.57/0.47) / N=74 (0.59/0.50).
2. Sample Nov 1963–Dec 2017, T = 650 (not Jul 1963).
3. γ = 10 in (1/T)X'X + γX̄X̄' form (= 11 on X̄X̄' added to covariance); PCA = γ = −1.
4. Try SD-normalised (Q) vs raw covariance; report which matches.
5. SR = monthly tangency SR of K factors; OOS = 240-month rolling, monthly re-estimation,
   weights from window applied to t+1.
6. RMS α in %/month on the estimation cross-section; idio. var. in (%/mo)².
7. R², if reported, = 1 − α'α/μ'μ (uncentred) — computed, no published target.
