"""S05b: regenerate Table 'Destination of old references by citing community' from the FINAL group labels (old_reference_pairs_final_groups.csv.gz).
The table printed in the appendix (source: e57_destinations_neighbouring.csv, 23 Nov) distributes the topic-only pairs by an older title-label rule (so 'Other DB venues' is 11-19%),
the final groups of Section 3.5 keep them as a separate row. Variant B allocates topic-only pairs judged database-related to 'Other DB (by topic)'.
Outputs outputs/consistency/table_origin_regenerated_{A,B}.csv"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); import common as c
O = pd.read_csv(c.OUT / "consistency" / "old_reference_pairs_final_groups.csv.gz")
def dest(v, g, dbrel, variant):
    if isinstance(v, str): return "Theory venues" if v in ("PODS", "ICDT") else "Journals (TODS, VLDB J.)" if v in ("TODS", "VLDB Journal") else "Systems venues"
    if g == "Placed by topic only": return ("Other DB (by topic)" if (variant == "B" and dbrel == "yes") else "Placed by topic only" if variant == "A" else "Topic: not database")
    return {"In database": "Other DB venues", "Neighbouring fields": "Neighbouring fields", "Theory CS, statistics, maths": "Theory CS, stats, maths", "Other outside": "Other outside DB", "Unclear": "Unresolved", "Unknown venue": "Unresolved"}[g]
order = ["Theory venues", "Systems venues", "Journals (TODS, VLDB J.)", "Other DB venues", "Other DB (by topic)", "Neighbouring fields", "Theory CS, stats, maths", "Other outside DB", "Placed by topic only", "Topic: not database", "Unresolved"]
for var in "AB":
    O["dest"] = [dest(v, g, d, var) for v, g, d in zip(O.venue9, O.group_final, O.topic_db_related)]
    parts = []
    for pl in ["1990-99", "2000-09", "2010-19", "2020-25"]:
        t = pd.crosstab(O[O.period == pl].dest, O[O.period == pl].citing_community_label if "citing_community_label" in O else O[O.period == pl].comm, normalize="columns") * 100
        t.columns = pd.MultiIndex.from_product([[pl], t.columns]); parts.append(t)
    T = pd.concat(parts, axis=1).reindex([x for x in order if x in set(O.dest)]).round(1).fillna(0); T.to_csv(c.OUT / "consistency" / f"table_origin_regenerated_{var}.csv"); print("variant", var); print(T[["1990-99", "2020-25"]].to_string())
