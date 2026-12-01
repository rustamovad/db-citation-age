#!/usr/bin/env python3
"""Generate the database-side tables of the paper (LaTeX + CSV) from the released tables only.
    python make_paper_tables.py [release/data] [out_dir]
Tables: yearly (papers, mean age, old share for selected years), rq3 (papers, refs/paper, mean age, CAD by period), variance (R2 of venue/year fixed effects), destinations (old references by citing community, final groups).
The NLP (ACL) columns of the paper tables come from Singh et al.'s data, which is not redistributed; they are left out here.
"""
import sys, os
import numpy as np, pandas as pd
import statsmodels.api as sm
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables"); os.makedirs(OUT, exist_ok=True)
P = pd.read_csv(os.path.join(D, "papers.csv")); R = pd.read_csv(os.path.join(D, "references.csv.gz")); O = pd.read_csv(os.path.join(D, "old_reference_pairs.csv.gz"))
P = P[P.in_dataset].copy(); R = R.merge(P[["dblp_key", "year", "period", "venue"]].rename(columns={"dblp_key": "citing_dblp_key", "year": "cy"}), on="citing_dblp_key")
# ---- yearly
yrs = [1990, 2000, 2010, 2014, 2015, 2018, 2019, 2020, 2021, 2023, 2025]
Y = pd.DataFrame({"papers": P.groupby("year").size(), "mean_age": P.groupby("year").mean_age_of_citation.mean(), "old_share_pct": 100 * R.groupby("cy").is_old.mean()}).loc[yrs]
Y.round(2).to_csv(os.path.join(OUT, "tab_yearly_db.csv"))
# ---- rq3 with CAD (Singh et al.: 1 - Gini of the 20 age shares, ages 0-19, ages <= 20)
def gini(x):
    x = np.asarray(x, float); tot = sum(np.abs(xi - x[i:]).sum() for i, xi in enumerate(x[:-1], 1)); return tot / (len(x) ** 2 * x.mean())
def cad(a):
    a = np.asarray(a); s = a[a <= 20]; return 1 - gini([(s == i).mean() for i in range(20)])
rq = P.groupby("period").agg(papers=("dblp_key", "size"), refs_per_paper=("n_refs_kept", "mean"), mean_age=("mean_age_of_citation", "mean"))
rq["cad"] = [cad(R[R.period == pl].age.values) for pl in rq.index]; rq.round(3).to_csv(os.path.join(OUT, "tab_rq3_db.csv"))
# ---- variance
def r2(d, yv, cols):
    X = pd.concat([pd.get_dummies(d[x].astype(str), drop_first=True) for x in cols], axis=1).astype(float); X.insert(0, "c", 1.0); return sm.OLS(d[yv].values, X.values).fit().rsquared
P["old_pct"] = 100 * P.old_share
rows = []
for yv, lab in (("mean_age_of_citation", "mean age"), ("old_pct", "old share")):
    for name, d in (("2015", P[P.year >= 2015]), ("1990", P)):
        v, y_, b = r2(d, yv, ["venue"]), r2(d, yv, ["year"]), r2(d, yv, ["venue", "year"]); rows.append(dict(measure=lab, papers_from=name, papers=len(d), venue_pct=100 * v, year_pct=100 * y_, both_pct=100 * b))
pd.DataFrame(rows).round(1).to_csv(os.path.join(OUT, "tab_variance.csv"), index=False)
# ---- destinations (final groups)
def dest(v, g):
    if isinstance(v, str): return "Theory venues" if v in ("PODS", "ICDT") else "Journals (TODS, VLDB J.)" if v in ("TODS", "VLDB Journal") else "Systems venues"
    return {"In database": "Other DB venues", "Neighbouring fields": "Neighbouring fields", "Theory CS, statistics, maths": "Theory CS, stats, maths", "Other outside": "Other outside DB", "Placed by topic only": "Placed by topic only"}.get(g, "Unresolved")
O["dest"] = [dest(v, g) for v, g in zip(O.venue9, O.group_final)]
parts = []
for pl in ["1990-99", "2000-09", "2010-19", "2020-25"]:
    t = pd.crosstab(O[O.period == pl].dest, O[O.period == pl].citing_community_label, normalize="columns") * 100; t.columns = pd.MultiIndex.from_product([[pl], t.columns]); parts.append(t)
pd.concat(parts, axis=1).round(1).to_csv(os.path.join(OUT, "tab_destinations_final.csv"))
print(Y.round(2).to_string()); print(rq.round(3).to_string()); print(pd.DataFrame(rows).round(1).to_string(index=False))
