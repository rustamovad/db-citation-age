"""Table for RQ3: references per paper, mean age and age diversity (CAD) by period, databases vs ACL. Reuses the loading code of analysis.py (up to Q1)."""
src = open("src/analysis.py").read().split("# ------------------------------------------------------------------ Q1")[0]
exec(compile(src, "analysis_head", "exec"))
import pandas as pd
rows = []
for per in ["1990-99", "2000-09", "2010-19", "2020-25"]:
    r = {"period": per}
    for nm, D, ref in (("DB", P, db_ages), ("ACL", A, aclref)):
        d = D[D.period == per]
        ages = np.concatenate([ref[p] for p in d.pid])
        r[f"{nm}_papers"] = len(d); r[f"{nm}_refs_per_paper"] = len(ages) / len(d)
        r[f"{nm}_maoc"] = d.maoc.mean(); r[f"{nm}_cad"] = cad_theirs(ages)
    rows.append(r)
T = pd.DataFrame(rows); T.to_csv("results/rq3_period_table.csv", index=False); print(T.round(3).to_string())
