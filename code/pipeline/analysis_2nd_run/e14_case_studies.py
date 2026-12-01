"""E14: trajectories of selected persistent old works: old citations per 1,000 citing papers, by citing period and community.
Reads the work table written by e12 (keys) and recomputes pair counts."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "2nd_run_of_improving/src"); import common as c
R = c.OUT + "results/"
P, C = c.load_db(); P = P[P.venue != "CIDR"]
M = pd.read_parquet("data/clean/cited_work_map.parquet").drop_duplicates("cited_id").set_index("cited_id").work_key
C = C.merge(P[["pid", "venue"]], left_on="citing_pid", right_on="pid"); C["wk"] = C.cited_id.map(M).fillna(C.cited_id)
C["comm"] = np.where(C.venue.isin(["PODS", "ICDT"]), "theory", np.where(C.venue.isin(["SIGMOD", "VLDB", "ICDE", "EDBT"]), "systems", "journal"))
C["period"] = pd.cut(C.citing_year, [1989, 1999, 2009, 2019, 2025], labels=["1990-99", "2000-09", "2010-19", "2020-25"])
P["period"] = pd.cut(P.year, [1989, 1999, 2009, 2019, 2025], labels=["1990-99", "2000-09", "2010-19", "2020-25"])
P["comm"] = np.where(P.venue.isin(["PODS", "ICDT"]), "theory", np.where(P.venue.isin(["SIGMOD", "VLDB", "ICDE", "EDBT"]), "systems", "journal"))
den = P.groupby(["comm", "period"], observed=True).size()
W = pd.read_csv(R + "e12_top300_old_works.csv")
pick = {"R-trees": "R-trees", "Access path selection": "Access path selection", "Bloom filter (Space/time trade-offs)": "Space/time trade-offs in hash coding",
        "LSM-tree": "log-structured merge-tree", "Relational model (Codd)": "A Relational Model of Data", "B-tree (Ubiquitous)": "Ubiquitous B-Tree",
        "Data cube": "Data cube: a relational aggregation", "Foundations of Databases": "Foundations of Databases", "Skyline operator": "The skyline operator",
        "Count-min sketch": "count-min sketch", "Provenance semirings": "Provenance semirings", "Consistent query answers": "Consistent Query Answers",
        "Optimistic concurrency control": "On Optimistic Methods", "Computers and Intractability": "Computers and Intractability", "Incomplete information": "Incomplete information in relational"}
rows = []
for name, pat in pick.items():
    m = W[W.title.fillna("").str.contains(pat, case=False, regex=False)]
    if m.empty: print("not found", name); continue
    key = m.iloc[0].wk; d = C[(C.wk == key) & C.old].drop_duplicates(["citing_pid"])
    for (cm, per), n in d.groupby(["comm", "period"], observed=True).size().items():
        rows.append(dict(work=name, year=int(m.iloc[0].year), comm=cm, period=per, cites=n, per_1000_papers=1000 * n / den[(cm, per)]))
T = pd.DataFrame(rows); T.to_csv(R + "e14_case_trajectories.csv", index=False)
pv = T.pivot_table(index=["work", "year"], columns=["comm", "period"], values="per_1000_papers", fill_value=0).round(0)
print(pv.to_string())
