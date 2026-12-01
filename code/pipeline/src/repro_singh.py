"""Gate test: recompute Singh et al.'s ACL numbers from their released data, under their exact rules
(read from their notebook) and under our section 7 rules. Usage: python src/repro_singh.py"""
import csv, json
import numpy as np
D = "external/CitationalAmnesia/dataset/"
csv.field_size_limit(10**9)
p2r = {r[0]: r[1:] for r in csv.reader(open(D + "s2_paper_keys_for_references.csv"))}
det = json.load(open(D + "s2_paper_keys_to_paper_details.json"))
year = {k: int(v["year"]) for k, v in det.items() if v.get("year") not in (None, "None", "")}


def per_paper(rule):
    """rule 'theirs': negative ages clamped to 0 (notebook cell 8). rule 'ours': negative ages dropped."""
    out = {}
    for pid, refs in p2r.items():
        if pid not in year:
            continue
        ages = [year[pid] - year[r] for r in refs if r in year]
        ages = [max(a, 0) for a in ages] if rule == "theirs" else [a for a in ages if a >= 0]
        if ages:
            out[pid] = (year[pid], np.array(ages))
    return out


def gini(x):  # their cell 12
    return sum(np.abs(xi - x[i:]).sum() for i, xi in enumerate(x[:-1], 1)) / (len(x) ** 2 * x.mean())


def report(rule):
    pp = per_paper(rule)
    by = {}
    for y, a in pp.values():
        by.setdefault(y, []).append(a)
    print(f"\n== rule: {rule} ==")
    print("year  %old   meanAoC  mean_mAoC  CAD_eq3(mAoC)  CAD_theirs(1-gini of age shares)")
    for y in (1990, 2000, 2010, 2014, 2018, 2021):
        arrs = by[y]
        allages = np.concatenate(arrs)
        old = 100 * (allages >= 10).mean()
        m = np.array([a.mean() for a in arrs])
        cad = 1 - np.abs(m[:, None] - m[None, :]).sum() / (2 * len(m) ** 2 * m.mean())
        sub = allages[allages <= 20]
        frac = np.array([(sub == i).mean() for i in range(20)])
        print(f"{y}  {old:5.2f}  {allages.mean():6.2f}  {m.mean():8.2f}  {cad:12.3f}  {1 - gini(frac):12.3f}")
    allm = np.concatenate([[a.mean() for a in v] for v in by.values()])
    print(f"overall mean mAoC (all years) = {allm.mean():.2f}; 1990-2021 only = "
          f"{np.mean([a.mean() for y, v in by.items() if 1990 <= y <= 2021 for a in v]):.2f}")


for r in ("theirs", "ours"):
    report(r)
