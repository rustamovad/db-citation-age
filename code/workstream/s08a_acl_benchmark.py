"""ACL Anthology benchmark (Singh et al. 2023 data; third-party, not redistributed) -> small derived tables that the paper's DB-vs-NLP figures and tables need.
Rules identical to the database side: age = citing year - cited year, kept if 0..100, paper needs >= 5 such references, citing year 1990..2025 (data end at 2021).
Input : <ROOT>/external/CitationalAmnesia/dataset/{s2_paper_keys_for_references.csv, s2_paper_keys_to_paper_details.json}   (download the dataset of Singh et al. into that folder)
Output: release/data/benchmark_acl_yearly.csv        one row per citing year: papers, refs, mean paper-level mAoC (+95% CI half width), pooled share >= 10, paper-mean share >= 10, CAD
        release/data/benchmark_acl_age_counts.csv.gz citing year x age (0..100) counts of reference rows (enough to recompute pooled shares, CAD, mean age by any period)
Checks: 61,228 papers; yearly values equal the stored project results (results/q2_acl_yearly.csv)."""
import csv, json, sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); import common as c
D = c.ROOT / "external" / "CitationalAmnesia" / "dataset"
OUT = c.WS / "release" / "data"
def gini(x):
    x = np.asarray(x, float); tot = sum(np.abs(xi - x[i:]).sum() for i, xi in enumerate(x[:-1], 1)); return tot / (len(x) ** 2 * x.mean())
def cad(ages):
    ages = np.asarray(ages); sub = ages[ages <= 20]
    return 1 - gini([(sub == i).mean() for i in range(20)]) if len(sub) else np.nan
csv.field_size_limit(10 ** 9)
p2r = {r[0]: r[1:] for r in csv.reader(open(D / "s2_paper_keys_for_references.csv"))}
det = json.load(open(D / "s2_paper_keys_to_paper_details.json"))
yr = {k: int(v["year"]) for k, v in det.items() if v.get("year") not in (None, "None", "")}
rows, ages_by = [], {}
for pid, refs in p2r.items():
    if pid not in yr or not (c.YMIN <= yr[pid] <= c.YMAX): continue
    a = np.array([yr[pid] - yr[r] for r in refs if r in yr]); a = a[(a >= 0) & (a <= 100)]
    if len(a) >= 5: rows.append((pid, yr[pid], len(a), a.mean(), (a >= 10).mean())); ages_by[pid] = a
A = pd.DataFrame(rows, columns=["pid", "year", "n", "maoc", "old"])
assert len(A) == 61228, len(A)
def ci(x): x = np.asarray(x, float); return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
out, cnt = [], []
for y, d in A.groupby("year"):
    al = np.concatenate([ages_by[p] for p in d.pid])
    out.append(dict(citing_year=y, papers=len(d), refs=int(d.n.sum()), mean_maoc=d.maoc.mean(), mean_maoc_ci95=ci(d.maoc), old_share_pooled=(al >= 10).mean(), old_share_paper_mean=d.old.mean(), cad=cad(al)))
    h = np.bincount(al, minlength=101); cnt += [dict(citing_year=y, age=a_, n_refs=int(h[a_])) for a_ in range(101) if h[a_]]
Y = pd.DataFrame(out); Y.to_csv(OUT / "benchmark_acl_yearly.csv", index=False); pd.DataFrame(cnt).to_csv(OUT / "benchmark_acl_age_counts.csv.gz", index=False)
S = pd.read_csv(c.ROOT / "results" / "q2_acl_yearly.csv").set_index("year")
for a, b in [("mean_maoc", "maoc"), ("mean_maoc_ci95", "maoc_ci"), ("old_share_pooled", "old_pooled"), ("old_share_paper_mean", "old_paper"), ("cad", "cad"), ("refs", "refs"), ("papers", "papers")]:
    d = np.abs(Y.set_index("citing_year")[a] - S[b]).max(); print(f"{a:22s} max |diff| to stored project result: {d:.2e}"); assert d < 1e-9, a
print("ACL papers", len(A), "refs", int(Y.refs.sum()), "years", Y.citing_year.min(), Y.citing_year.max(), "| 2021 mean age", round(Y.mean_maoc.iloc[-1], 3))
