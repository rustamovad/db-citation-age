"""Build release/data_open_only/: the same three tables WITHOUT the lists whose upstream terms are not clearly open (reference_source in {s2t, agent3}; release_tier == 'restricted').
Papers stay in papers.csv (so the DBLP frame is complete) but are marked in_dataset=False, exclusion_reason='list_source_restricted' and their statistics are blanked.
Also writes release/results/open_tier_effect.csv: headline numbers of the full tier vs the open-only tier (so the effect of dropping the restricted lists is documented)."""
import os, re, sys, subprocess, pandas as pd, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); import common as c
SRC, DST = c.WS / "release" / "data", c.WS / "release" / "data_open_only"; DST.mkdir(exist_ok=True)
P = pd.read_csv(SRC / "papers.csv"); R = pd.read_csv(SRC / "references.csv.gz"); O = pd.read_csv(SRC / "old_reference_pairs.csv.gz")
drop = set(P[P.release_tier == "restricted"].dblp_key)
m = P.dblp_key.isin(drop)
for col in ["reference_source", "n_refs_kept", "mean_age_of_citation", "old_share", "refs_s2_ratio", "incomplete_flag"]: P.loc[m, col] = np.nan
P.loc[m, "release_tier"] = ""; P.loc[m, "in_dataset"] = False; P.loc[m, "exclusion_reason"] = "list_source_restricted"
# refs_s2_ratio and incomplete_flag (ratio < 0.8) are computed from Semantic Scholar reference counts (API data, terms unclear): blank them for every paper in the open tier
P["refs_s2_ratio"] = np.nan; P["incomplete_flag"] = np.nan
P.to_csv(DST / "papers.csv", index=False)
R[~R.citing_dblp_key.isin(drop)].to_csv(DST / "references.csv.gz", index=False); O[~O.citing_dblp_key.isin(drop)].to_csv(DST / "old_reference_pairs.csv.gz", index=False)
print("papers dropped", len(drop), "rows dropped", int(R.citing_dblp_key.isin(drop).sum()), "pairs dropped", int(O.citing_dblp_key.isin(drop).sum()))
def run(d):
    out = subprocess.run([sys.executable, str(c.WS / "release" / "code" / "reproduce_from_release.py"), str(d)], capture_output=True, text=True).stdout
    return {re.sub(r"\s+", " ", l[6:l.index(" got ")]).strip(): float(l.split(" got ")[1].split()[0]) for l in out.splitlines() if " got " in l}
a, b = run(SRC), run(DST)
E=pd.DataFrame({"full_tier": a, "open_only_tier": b}); E["difference"] = E.open_only_tier - E.full_tier; E.to_csv(c.WS / "release" / "results" / "open_tier_effect.csv"); print(E.round(3).to_string())
