"""S07: independent point-estimate recomputation of the growth-adjusted ageing rate lambda_y (own-field supply) and comparison with the stored values (e4/e6).
Model for citing year y: count_y(a) ~ Poisson( S(y-a) * exp(alpha_y - lambda_y * a) ), a = 0..15, S = number of DBLP main-track papers of the nine venues published in year y-a (all, not only those in the dataset).
Citing years from 2005 (so that y-a >= 1990). Output: outputs/regression/growth_lambda_recomputed.csv"""
import sys, os
import numpy as np, pandas as pd, statsmodels.api as sm
sys.path.insert(0, os.path.dirname(__file__)); import common as c
P, C = c.load_final(); D = c.load_dblp(main_only=True)
S = D.groupby("year").size().to_dict()
rows = []
for y in range(2005, 2026):
    ages = C[C.citing_year == y].aoc.values if "citing_year" in C else C[C.cy == y].aoc.values
    cnt = np.bincount(ages[ages <= 15], minlength=16).astype(float); a = np.arange(16); s = np.array([S[y - k] for k in a], float)
    m = sm.GLM(cnt, sm.add_constant(-a.astype(float)), family=sm.families.Poisson(), offset=np.log(s)).fit()
    rows.append(dict(year=y, lam=float(m.params[1]), refs_age_le15=int(cnt.sum())))
L = pd.DataFrame(rows)
st = pd.read_csv(c.R2 / "results" / "e4_growth_normalised.csv"); st = st[(st.supply == "field") & (st.field == "DB")][["year", "lam"]].rename(columns={"lam": "lam_stored"})
L = L.merge(st, on="year", how="left"); L["diff"] = L.lam - L.lam_stored
L.to_csv(c.OUT / "regression" / "growth_lambda_recomputed.csv", index=False)
print(L.round(4).to_string(index=False)); print("max abs diff vs stored:", L["diff"].abs().max())
# slope change after 2017 (OLS of lambda_y on year and (year-2017)+, years 2005-2021 as in e5)
d = L[L.year <= 2021].copy(); X = sm.add_constant(pd.DataFrame({"t": d.year - 2005, "t17": np.maximum(d.year - 2017, 0)}))
f = sm.OLS(d.lam.values, X).fit(); print("slope change after 2017 (lambda per year):", round(f.params["t17"], 4), "SE (naive, yearly lambdas)", round(f.bse["t17"], 4))
