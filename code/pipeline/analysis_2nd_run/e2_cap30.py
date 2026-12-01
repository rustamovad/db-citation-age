"""E2: 30-year-cap headline next to the main (<=100) rule, DB and ACL, yearly. The cap is Singh et al.'s: references older than 30 years are dropped before averaging."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "2nd_run_of_improving/src")
import common as c

rows = []
for cap in (30, 100):
    P, C = c.load_db(cap); A, ab, _ = c.load_acl(cap)
    for name, df in (("DB", P), ("ACL", A)):
        for y, d in df.groupby("year"):
            rows.append(dict(field=name, cap=cap, year=y, papers=len(d), maoc=d.maoc.mean(), old_paper=d.old.mean()))
T = pd.DataFrame(rows); T.to_csv(c.OUT + "results/e2_cap30_yearly.csv", index=False)
w = T.pivot_table(index="year", columns=["field", "cap"], values="maoc")
w.columns = [f"{a}_cap{b}" for a, b in w.columns]; w.to_csv(c.OUT + "results/e2_cap30_wide.csv")
H = {}
for cap in (30, 100):
    P, C = c.load_db(cap); A, ab, _ = c.load_acl(cap)
    H[f"cap{cap}"] = dict(db_papers=len(P), acl_papers=len(A), db_paper_mean=float(P.maoc.mean()), acl_paper_mean=float(A.maoc.mean()),
                          db_pooled=float(C.aoc.mean()), acl_pooled=float(np.concatenate(list(ab.values())).mean()),
                          db_old=float(C.old.mean()), acl_old=float((np.concatenate(list(ab.values())) >= 10).mean()))
    for f, df in (("db", P), ("acl", A)):
        H[f"cap{cap}"][f"{f}_peak_year"] = int(df.groupby("year").maoc.mean().idxmax())
        H[f"cap{cap}"][f"{f}_peak"] = float(df.groupby("year").maoc.mean().max())
import json; json.dump(H, open(c.OUT + "results/e2_cap30_headline.json", "w"), indent=1)
print(json.dumps(H, indent=1))
