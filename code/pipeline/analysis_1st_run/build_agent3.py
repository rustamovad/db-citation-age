"""Turn the user's agent deliverables (data/raw/new_manual_pdf/out_deliverables: status2 OCR lists + status3 OpenAlex/OpenCitations/IEEE lists) into a clean source 'agent3'.
Keeps only papers with >= 5 dated refs (year 1940..citing year+1), not already usable, and drops lists identical to another paper's list. Writes data/clean/agent3_{papers,refs}.parquet."""
import glob, os, re
import pandas as pd
OS = ["data/raw/agent_out_v2/", "data/raw/agent_out_v3/out/"]   # newest zip last; per paper the longer dated list wins
dp = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key").set_index("dblp_key")
C = pd.read_parquet("data/clean/citations.parquet"); C = C[C.source != "agent3"]; n = C[C.cited_year.notna()].groupby("citing_pid").cited_id.nunique(); usable = set(n[n >= 5].index)
norm = lambda t: re.sub(r"[^a-z0-9]+", " ", str(t).lower()).strip()
P, R, log = [], [], []
CAND = {}
for O in OS:
  for grp, summ in (("status2", "status2_summary.csv"), ("status3", "status3_summary.csv"), ("status4", "status4_summary.csv")):
    if not os.path.exists(O + summ): continue
    for key in pd.read_csv(O + summ).dblp_key:
        f = O + grp + "/" + key.replace("/", "_") + ".csv"
        if not os.path.exists(f): continue
        CAND.setdefault(key, []).append((grp, f))
# v4: remaining-393 deliverable (2026-11-16): one CSV per paper listed in summary.csv (refs_csv); same columns
O4 = "data/raw/agent_out_v4/remaining393/"
if os.path.exists(O4 + "summary.csv"):
    for _, rw in pd.read_csv(O4 + "summary.csv").iterrows():
        f = O4 + str(rw.refs_csv)
        if str(rw.dblp_key).startswith("(not in dblp") or not os.path.exists(f): continue
        CAND.setdefault(rw.dblp_key, []).append(("v4_remaining393", f))
for key, fl in CAND.items():
    best = None
    for grp, f in fl:
        r = pd.read_csv(f)
        if key not in dp.index: continue
        cy = int(dp.loc[key, "year"]); cyr = pd.to_numeric(r.cited_year, errors="coerce")
        k = int(((cyr >= 1940) & (cyr <= cy + 1)).sum())
        if best is None or k > best[0]: best = (k, grp, f)
    if True:
        if best is None: log.append((key, fl[0][0], "not in dblp")); continue
        grp, f = best[1], best[2]
        if key in usable: log.append((key, grp, "already usable")); continue
        r = pd.read_csv(f); cy = int(dp.loc[key, "year"])
        r["cited_year"] = pd.to_numeric(r.cited_year, errors="coerce")
        r = r[(r.cited_year >= 1940) & (r.cited_year <= cy + 1)]
        t = r.cited_title.fillna("").astype(str); r["cited_title"] = t.where(t.str.len() > 3, r.raw_text.astype(str).str[:150])
        r = r.drop_duplicates(["cited_title", "cited_year"])
        if len(r) < 5: log.append((key, grp, f"only {len(r)} dated refs")); continue
        r = r.reset_index(drop=True)
        R.append(pd.DataFrame(dict(citing_doi="dblp:" + key, cited_id=[f"dblp:{key}#{i}" for i in range(len(r))], cited_fetched=True, cited_title=r.cited_title, cited_year=r.cited_year, cited_venue=None)))
        P.append(dict(doi="dblp:" + key, found=True, source="agent3", src_id=None, src_year=cy, citation_count=None, reference_count=len(r), n_refs_returned=len(r), grp=grp))
Pd, Rd = pd.DataFrame(P), pd.concat(R, ignore_index=True)
sig = Rd.groupby("citing_doi").apply(lambda g: hash(tuple(sorted(zip(g.cited_title.map(norm), g.cited_year)))), include_groups=False)
dup = sig[sig.duplicated(keep=False)].index; print("identical lists dropped:", len(dup), list(dup)[:6])
for d in dup: log.append((d[5:], "all", "identical list to another paper"))
Pd, Rd = Pd[~Pd.doi.isin(dup)], Rd[~Rd.citing_doi.isin(dup)]
Pd.drop(columns="grp").to_parquet("data/clean/agent3_papers.parquet"); Rd.to_parquet("data/clean/agent3_refs.parquet")
pd.DataFrame(log, columns=["dblp_key", "group", "reason"]).to_csv("1st_run_of_improving/results/venue_counts/agent3_not_used.csv", index=False)
print(len(Pd), "papers,", len(Rd), "refs;", Pd.grp.value_counts().to_dict()); print(pd.DataFrame(log, columns=["k", "g", "reason"]).assign(reason=lambda d: d.reason.str.replace(r"only \d+ dated refs", "<5 dated refs", regex=True)).groupby(["g", "reason"]).size())
print(Pd.assign(v=Pd.doi.str.split("/").str[1]).v.value_counts().to_dict())
