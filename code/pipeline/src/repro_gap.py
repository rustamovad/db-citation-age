"""Why does Singh et al. report mean mAoC 6.01 while our rules give 6.99-7.12 on their data?  Answer: (1) the number in the paper is the mean age with ages > 30 dropped (their
notebook cell 'Mean mAoC for ALL the papers'), (2) that same cell prints 7.02 because of a bug (`total += 1` per reference before `total += age`).
This script recomputes the variants on THEIR data and the same variants on OUR database data, so the two fields can be compared under their cap too.
Writes results/singh_gap.csv. Usage: python src/repro_gap.py"""
import csv, json
import numpy as np, pandas as pd
D = "external/CitationalAmnesia/dataset/"
csv.field_size_limit(10 ** 9)
p2r = {r[0]: r[1:] for r in csv.reader(open(D + "s2_paper_keys_for_references.csv"))}
det = json.load(open(D + "s2_paper_keys_to_paper_details.json"))
year = {k: int(v["year"]) for k, v in det.items() if v.get("year") not in (None, "None", "")}
acl = {}
bug_total = pooled = cnt = 0
for pid, refs in p2r.items():
    if pid not in year:
        continue
    a = np.array([year[pid] - year[r] for r in refs if r in det and r in year])
    acl[pid] = (year[pid], a)
    for x in a:
        bug_total += 1
        x = max(x, 0)
        if x > 30:
            continue
        bug_total += x; pooled += x; cnt += 1
rows = [dict(data="ACL (Singh)", variant="notebook as run (bug: +1 per reference)", value=bug_total / cnt),
        dict(data="ACL (Singh)", variant="pooled mean AoC, negatives -> 0, ages > 30 dropped  [= paper's 6.01]", value=pooled / cnt)]
def per_paper(items, clamp, cap, min_refs):
    out = []
    for y, a in items:
        a = np.maximum(a, 0) if clamp else a[a >= 0]
        a = a[a <= cap] if cap else a
        if len(a) >= min_refs:
            out.append(a.mean())
    return np.mean(out)
for clamp, cap, mr, lab in ((True, 30, 1, "clamp, cap 30, >=1 ref"), (False, 30, 5, "drop negatives, cap 30, >=5 refs (ours + cap)"), (False, 100, 5, "drop negatives, cap 100, >=5 refs (our main rule)")):
    rows.append(dict(data="ACL (Singh)", variant="mean of per-paper mAoC: " + lab, value=per_paper(acl.values(), clamp, cap, mr)))
P = pd.read_parquet("data/clean/papers.parquet", columns=["dblp_key", "track", "venue", "year"])
C = pd.read_parquet("data/clean/citations.parquet", columns=["citing_pid", "aoc"])
P = P[(P.track == "main") & (P.venue != "CIDR")]
C = C[C.citing_pid.isin(P.dblp_key)]
for cap, lab in ((30, "cap 30"), (100, "cap 100 (our main rule)")):
    c = C[C.aoc <= cap]; g = c.groupby("citing_pid").aoc.agg(["mean", "size"])
    rows.append(dict(data="Databases (8 venues, main tracks)", variant="mean of per-paper mAoC, " + lab + ", >=5 refs", value=g[g["size"] >= 5]["mean"].mean()))
    rows.append(dict(data="Databases (8 venues, main tracks)", variant="pooled mean AoC, " + lab, value=c.aoc.mean()))
# yearly comparison under the 30-year cap (peak year, 2021, share of change)
cc = C[C.aoc <= 30].merge(P[["dblp_key", "year"]], left_on="citing_pid", right_on="dblp_key")
g = cc.groupby(["year", "citing_pid"]).aoc.mean().groupby("year").mean()
a = pd.Series({y: np.mean([np.minimum(np.maximum(v, 0), 30).mean() for yy, v in acl.values() if yy == y and len(v) >= 5]) for y in range(1990, 2022)})
rows.append(dict(data="Databases", variant="yearly mAoC cap 30: 1990 / 2014 / 2019 / 2021 / 2025", value=None, note=" / ".join(f"{g[y]:.2f}" for y in (1990, 2014, 2019, 2021, 2025))))
rows.append(dict(data="ACL", variant="yearly mAoC cap 30: 1990 / 2014 / 2019 / 2021", value=None, note=" / ".join(f"{a[y]:.2f}" for y in (1990, 2014, 2019, 2021))))
out = pd.DataFrame(rows); out.to_csv("results/singh_gap.csv", index=False); print(out.to_string())
