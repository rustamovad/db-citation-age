"""Compare OpenAlex vs Singh et al.'s S2 data on the same ACL papers (paired).
Reports: match rate; reference-count agreement (completeness); cited-year agreement on title-matched references;
and the headline metrics (% old, mean mAoC) computed from each source on the paired papers."""
import csv, json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from openalex import norm_title
D = "external/CitationalAmnesia/dataset/"
csv.field_size_limit(10**9)
p2r = {r[0]: r[1:] for r in csv.reader(open(D + "s2_paper_keys_for_references.csv"))}
det = json.load(open(D + "s2_paper_keys_to_paper_details.json"))
oa = json.load(open("data/raw/acl_oa_sample.json"))

rows, yr_pairs = [], []
for pid, rec in oa.items():
    y = int(det[pid]["year"])
    s2 = [(r, det[r]) for r in p2r[pid] if r in det and det[r].get("year") not in (None, "None")]
    s2_by_title = {norm_title(d["title"]): int(d["year"]) for _, d in s2 if d.get("title")}
    row = dict(pid=pid, year=y, matched=rec["matched"], s2_n=len(s2))
    if rec["matched"]:
        oar = [r for r in rec["oa_refs"] if r["year"] is not None]
        oa_by_title = {norm_title(r["title"]): r["year"] for r in oar if r["title"]}
        common = set(s2_by_title) & set(oa_by_title)
        row.update(oa_n=len(oar), n_common=len(common),
                   s2_in_oa=len(common) / max(len(s2_by_title), 1), oa_in_s2=len(common) / max(len(oa_by_title), 1),
                   s2_ages=[max(y - a, 0) for a in s2_by_title.values()], oa_ages=[max(y - r["year"], 0) for r in oar])
        yr_pairs += [(s2_by_title[t], oa_by_title[t]) for t in common]
    rows.append(row)
df = pd.DataFrame(rows)
m = df[df.matched & (df.oa_n > 0)]
print(f"sampled {len(df)}; matched in OpenAlex {df.matched.mean():.1%}; matched with refs {len(m)/len(df):.1%}")
print(df.groupby(df.year // 5 * 5).matched.mean().round(2).to_dict())
print(f"\nRef counts (paired, {len(m)} papers): median S2 {m.s2_n.median():.0f}, median OA {m.oa_n.median():.0f}; "
      f"OA/S2 ratio median {(m.oa_n/m.s2_n).median():.2f}")
print(f"share of S2 refs also in OA (by title): median {m.s2_in_oa.median():.2f}, mean {m.s2_in_oa.mean():.2f}")
print(f"share of OA refs also in S2 (by title): median {m.oa_in_s2.median():.2f}, mean {m.oa_in_s2.mean():.2f}")
d = np.array([b - a for a, b in yr_pairs])
print(f"\nCited-year agreement on {len(d)} title-matched references: equal {np.mean(d==0):.1%}, "
      f"within 1 year {np.mean(abs(d)<=1):.1%}, off by >5 {np.mean(abs(d)>5):.2%}")
for name, col in (("S2 (Singh)", "s2_ages"), ("OpenAlex", "oa_ages")):
    allages = np.concatenate(m[col].values)
    mm = np.array([np.mean(a) for a in m[col] if len(a)])
    print(f"{name:11s}: %old {100*np.mean(allages>=10):.1f}  mean AoC {allages.mean():.2f}  mean mAoC {mm.mean():.2f}  (n refs {len(allages)})")
print("\nPer-period % old (S2 vs OA):")
m = m.assign(period=m.year // 5 * 5)
for p, g in m.groupby("period"):
    a, b = np.concatenate(g.s2_ages.values), np.concatenate(g.oa_ages.values)
    print(f"  {p}: {100*np.mean(a>=10):5.1f} vs {100*np.mean(b>=10):5.1f}   (n={len(g)})")
