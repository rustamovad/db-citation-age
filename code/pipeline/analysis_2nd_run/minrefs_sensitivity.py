"""Headline mAoC trend under two paper-inclusion rules: >=1 dated reference (Singh's code) vs >=5 (our rule). Nothing on disk is overwritten.
Databases: src/clean.py rebuilt in memory with MIN_REFS=1. ACL: Singh's released data (negatives dropped, age cap 100 = our main rule)."""
import sys, csv, json
sys.path.insert(0, "src")
import numpy as np, pandas as pd
import clean as C
dblp, srcs = C.load()
papers, refs = C.merge_sources(dblp, srcs, suspect=C.identical_list_pids(srcs["oa"][1]))
rows = []
db = {}
for mr in (1, 5):
    C.MIN_REFS = mr
    p, c, _ = C.clean(dblp, papers, refs)
    p = p[(p.track == "main")]
    c = c[c.citing_pid.isin(p.dblp_key)]
    m = c.groupby("citing_pid").aoc.mean().rename("maoc")
    old = c.assign(o=c.aoc >= 10).groupby("citing_pid").o.mean().rename("old")
    d = p.set_index("dblp_key")[["year", "venue"]].join(m).join(old).dropna(subset=["maoc"])
    db[mr] = d
D = "external/CitationalAmnesia/dataset/"
csv.field_size_limit(10 ** 9)
p2r = {r[0]: r[1:] for r in csv.reader(open(D + "s2_paper_keys_for_references.csv"))}
det = json.load(open(D + "s2_paper_keys_to_paper_details.json"))
yr = {k: int(v["year"]) for k, v in det.items() if v.get("year") not in (None, "None", "")}
acl = {1: [], 5: []}
for pid, rs in p2r.items():
    if pid not in yr: continue
    a = np.array([yr[pid] - yr[r] for r in rs if r in det and r in yr]); a = a[(a >= 0) & (a <= 100)]
    for mr in (1, 5):
        if len(a) >= mr: acl[mr].append((yr[pid], a.mean(), (a >= 10).mean()))
A = {mr: pd.DataFrame(v, columns=["year", "maoc", "old"]) for mr, v in acl.items()}
yrs = [1990, 1995, 2000, 2005, 2010, 2014, 2019, 2021]
out = []
for mr in (1, 5):
    d, a = db[mr], A[mr]
    dy, ay = d.groupby("year").maoc.mean(), a.groupby("year").maoc.mean()
    do, ao = d.groupby("year").old.mean(), a.groupby("year").old.mean()
    out.append(dict(rule=f">={mr}", db_papers=len(d), acl_papers=len(a), db_mean_mAoC=d.maoc.mean(), acl_mean_mAoC=a.maoc.mean(),
                    db_old_share=d.old.mean(), acl_old_share=a.old.mean(),
                    **{f"db_{y}": dy.get(y) for y in yrs}, **{f"acl_{y}": ay.get(y) for y in yrs if y >= 1990 and y in ay.index},
                    db_n_1990_2025_cells_le30=int((d.groupby(["venue", "year"]).size() <= 30).sum())))
o = pd.DataFrame(out).set_index("rule").T
o.to_csv("2nd_run_of_improving/results/minrefs_1_vs_5.csv")
print(o.round(3).to_string())
x = pd.concat([db[1].groupby("year").maoc.mean(), db[5].groupby("year").maoc.mean(), db[1].groupby("year").size(), db[5].groupby("year").size()], axis=1)
x.columns = ["db_mAoC_ge1", "db_mAoC_ge5", "n_ge1", "n_ge5"]; x["diff"] = x.db_mAoC_ge1 - x.db_mAoC_ge5
x.to_csv("2nd_run_of_improving/results/minrefs_1_vs_5_by_year.csv"); print(x.round(2).to_string())
print("max abs yearly diff", x["diff"].abs().max().round(3), "corr of yearly series", x.db_mAoC_ge1.corr(x.db_mAoC_ge5).round(4))
