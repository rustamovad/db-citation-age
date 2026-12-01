# 4. Regression models M1–M5 and the literature-growth adjustment

Written 2026-11-30. Scripts: `code/s03_regression_table.py`, `code/s07_growth_check.py`. Outputs: `outputs/regression/`. The paper's regression numbers were **re-fitted from the final tables and reproduce the stored results to 1e-13** (152 terms, `check_vs_stored.csv`); R² and every quoted coefficient in the text were checked (`outputs/consistency/claims_check.csv`).

## 1. The single table

Files: `outputs/regression/regression_table_maoc.{tex,md,csv}` (outcome: paper-level mean age of citation, years) and `regression_table_old.{tex,md,csv}` (outcome: share of references ≥10 years old, percentage points); long format with every coefficient, SE, 95% CI, p in `regression_long.csv`; fit statistics in `regression_fit.csv`. The LaTeX versions are `table*` floats with booktabs, ready to paste (they use `\footnotesize`; 5 columns).

**Specification (as in `src/analysis.py`, lines 327–358).** Unit: paper (n = 21,781: main track, ≥5 dated references, 1990–2025).
y = β₀ + β₁·t + β₂·t₁₅ + β₃·t₂₀ [+ venue dummies] [+ ML-title flag] [+ log(number of dated references)] [+ source dummies] + ε
with t = (year − 1990)/10, t₁₅ = max(year − 2015, 0)/10, t₂₀ = max(year − 2020, 0)/10 (piecewise-linear trend with knots at 2015 and 2020; *decade slopes* are β₁, β₁+β₂, β₁+β₂+β₃); references: VLDB (venue) and OpenAlex (source); ML flag = regular expression on the DBLP title (`deep|neural|learn(ing|ed)?|transformer|bert|gpt|llm|language model|embedding|reinforcement|gan|attention|convolution|representation`). M1 trend · M2 + venue · M3 + ML · M4 + list length · M5 + source. OLS, unweighted; **SEs clustered by publication year (36 clusters)**; 95% CIs = estimate ± 1.96 SE (normal approximation; with 36 clusters a t(35) critical value is 2.03, so intervals are ~3.5% wider than shown).

**Goodness of fit** (`regression_fit.csv`)

| | M1 | M2 | M3 | M4 | M5 |
|---|---|---|---|---|---|
| R², mean age | 0.107 | 0.173 | 0.186 | 0.196 | **0.199** |
| adj. R² | 0.107 | 0.173 | 0.186 | 0.195 | 0.198 |
| residual SD (years) | 3.524 | 3.391 | 3.364 | 3.345 | 3.339 |
| AIC | 116,682 | 115,014 | 114,677 | 114,421 | 114,351 |
| R², old share | 0.079 | 0.136 | 0.151 | 0.159 | 0.162 |
| residual SD (pp) | 17.67 | 17.12 | 16.97 | 16.89 | 16.86 |

Key M5 estimates (mean age; SE clustered by year; 95% CI): ML word in title **−1.83** (0.18; −2.18, −1.48); doubling of the list **+0.42** years (0.60·ln 2); decade slopes **+1.37** (0.09; 1.19, 1.55) in 1990–2014, **+2.34** (0.34; 1.68, 3.00) in 2015–19, **−0.35** (0.34; −1.02, 0.33) in 2020–25; change at 2020 −2.69 (0.57). Old share (pp): post-2020 slope **−4.96** pp per decade (SE 1.64, p = 0.003).

**Inference beyond clustered SEs** (stored `e3`, `e9`, rerun-checked 2026-11-23; `wild_bootstrap_p_stored_e3.csv`): wild-cluster bootstrap p for the post-2020 slope M4 0.118 (year clusters) / 0.203 (venue×year cells); M5 0.354 / 0.579; change in slope at 2020 M4 0.002 / 0.003, M5 0.017 / 0.002; old-share post-2020 slope M5 0.026 / 0.069; Webb weights with 9 venue clusters (sensitivity only) change at 2020 p = 0.084, post-2020 slope p = 0.73.

## 2. Things to decide / fix for the paper
1. **Table in the paper**: put the mean-age table (`tab:reg-maoc`) in the appendix (one page, `table*`) and cite it from Section 5; the old-share table only if space allows. The main text only needs the three quantities already quoted (ML −1.83, list doubling +0.42, post-2020 slope −0.35 with p).
2. **R² wording**: "the model explains 20% of the variance of mAoC" is M5 (0.199); M1–M4 are 0.107, 0.173, 0.186, 0.196. Do not mix with the venue/year R² of Table "variance" (fixed effects on separate samples).
3. **Mean-age vs share outcome**: the paper gives "−0.35 years per decade" (mean age) but "−5.0 points" (share); both are M5, different outcomes.
4. **Weighting**: paper-level means weight a 5-reference paper like a 200-reference paper; a reference-level or precision-weighted version is a robustness check not yet run.
5. The R² for the *without-ML* and *OpenAlex-only* variants quoted in the text (−0.55/−1.00; −0.85) come from `reg_extra`/`oa_only_post2020.py`, not from this table.

## 3. The literature-growth adjustment, documented separately

Purpose: the raw mean age mixes (i) how fast an individual work stops being cited and (ii) the *supply* of works of each age. If the literature doubles every decade, a field that cites every available work equally often would still show a falling mean age. We estimate a **per-work ageing rate λ** with the supply divided out.

**Model.** For references made in citing year y to works of age a:
count_y(a) ~ Poisson( S(y−a) · exp(α_y − λ_y · a) ), a = 0…A.
S(y−a) is the number of works published in year y−a (exposure/offset), λ_y > 0 means a single work's chance of being cited declines with age. λ_y is the Poisson maximum-likelihood estimate (a quasi-Poisson fit gives the same point estimates); intervals come from resampling papers within each citing year (B = 200, seed 20261028) because counts by age are overdispersed.

**Three supplies** (`e4`, `e6`): (a) *own field*: DBLP main-track papers of the nine venues per year (primary; used for citing years ≥ 2005 and ages ≤ 15, so that y−a ≥ 1990); (b) OpenAlex computer-science works per year (ages ≤ 30, citing years ≥ 1990); (c) all OpenAlex works per year. NLP uses the ACL papers of Singh et al. as its own-field supply.

**Assumptions (explicit).**
1. Authors can cite any work in the supply with equal baseline probability, up to an exponential age decay common to all works of a citing year. *The supply is not observed*: database papers cite outside the nine venues (69% of old reference–work pairs point outside the nine venues; 31.0% inside), and all-OpenAlex counts include fields no one cites.
2. The decay is exponential in age within a citing year (ages 0–15 or 0–30), the same in all years except for λ_y.
3. Citing years are independent (yearly λ_y are plotted unsmoothed; slopes of λ_y over time ignore autocorrelation).
4. The age window (≤15 or ≤30) hides the old tail; the 100-year cap of the main analysis is not used here.
5. A **wrong supply** with exponential misspecification (S_analyst = S_true·e^{δt}) shifts λ by −δ exactly; a simulation (`e5`, 300 replications, constant true λ = 0.06) shows that using the wrong supply for one or both fields can create a spurious *change of slope* of up to about **0.008 per year**.

**Results** (own-field supply, point estimates recomputed here from the final tables, `outputs/regression/growth_lambda_recomputed.csv`, identical to the stored `e4` values to 6·10⁻⁵):

| citing year | 2005 | 2010 | 2015 | 2018 | 2021 | 2023 | 2025 |
|---|---|---|---|---|---|---|---|
| λ, databases | 0.092 | 0.033 | 0.041 | 0.055 | 0.063 | 0.056 | 0.049 |
| λ, ACL (stored) | 0.046 | 0.005 | 0.024 | 0.081 | 0.102 | – | – |

* Change of slope of λ after 2017: **0.011 per year** for databases (bootstrap 0.009–0.013; recomputed 0.0109), **0.021** for ACL (0.020–0.022); the ACL-minus-database difference of the slope change is positive under all three supplies (0.010 own-field; 0.015 and 0.016 for the two OpenAlex supplies); note that `extended_appendix.tex` says "databases minus NLP is positive", which has the sign the wrong way round. Against the simulated spurious band (≤0.008), NLP is far outside, databases only just: **the database result is "suggestive, not conclusive"** (as the paper says).
* **New observation from this audit (not yet in the paper):** the database λ_y *peaks in 2021 (0.063) and then falls* to 0.049 by 2025 (2022: 0.062, 2023: 0.056, 2024: 0.050). The stored analysis stops at 2021 because the ACL data end there, which makes the database "rise after 2017" look continuing. Over 2017–2025 the database λ rises and then partly reverses, consistent with "rose, then levelled off". If the growth model is kept, the text should show 2005–2025 for databases.
* The paper's statement "the number of main-track records per year rose faster after 2017 (7.0% a year) than before (3.4%)" is why the supply is the weak point: the acceleration of supply starts in the same year as the rise of λ.

**How much of it belongs in the paper** (recommendation for the authors to decide): the conclusion of the paper (*no sustained amnesia in databases*) does not rest on the growth model. Keep a short paragraph in Section 4 (model in two lines), one panel (λ by year, databases vs ACL, with the grey simulation band) and the "suggestive" sentence; move the toy example, the three supplies and the simulation table to the appendix; do not claim a rise in the ageing rate for databases without the 2022–25 values.

**Open items.** (i) `e4_growth_norm.py` docstring still says "8 venues" (9 are used); (ii) the OpenAlex supply file `data/openalex_supply.json` is fetched from the API and must be archived with the release (counts change over time); (iii) no goodness-of-fit measure is reported for the Poisson fits (dispersion, deviance) — add the quasi-Poisson dispersion per year if the model stays in the main text.
