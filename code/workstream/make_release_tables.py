"""Build the public data tables of the release from the final dataset (single source of truth: common.load_final).
Writes release/data/{papers.csv, references.csv.gz, old_reference_pairs.csv.gz} + release/data/SCHEMA.json (column list with types). No cited titles, abstracts, authors or raw reference strings are written.
Cited-work identifiers are salted-free SHA-1 prefixes of the normalised work key, so the key text (which contains the title) never leaves the project.
"""
import sys, os, re, json, hashlib
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); import common as c
OUT = c.WS / "release" / "data"; OUT.mkdir(parents=True, exist_ok=True)
P, C = c.load_final()
D = c.load_dblp()
av = pd.read_csv(c.OUT / "pipeline" / "paper_source_availability.csv.gz").set_index("dblp_key")
def npg(s):
    if not isinstance(s, str): return np.nan
    m = re.match(r"^(?:\d+:)?(\d+)\s*-\s*(?:\d+:)?(\d+)$", s.strip())
    if m:
        a, b = int(m[1]), int(m[2]); return b - a + 1 if b >= a else np.nan
    return 1 if re.match(r"^\d+$", s.strip()) else np.nan
MLT = re.compile(r"\b(deep|neural|learn(ing|ed)?|transformer|bert|gpt|llm|language model|embedding|reinforcement|gan|attention|convolution|representation)\b", re.I)
# ---------------------------------------------------------------- papers
T = D.rename(columns={"type": "dblp_type"})[["dblp_key", "venue", "year", "dblp_type", "track", "pages", "doi", "title"]].copy()
T["n_pages"] = T.pages.map(npg)
T = T.merge(P[["dblp_key", "source", "n", "maoc", "old", "refs_s2_ratio", "incomplete", "community"]].rename(columns={"source": "reference_source", "n": "n_refs_kept", "maoc": "mean_age_of_citation", "old": "old_share"}), on="dblp_key", how="left")
T["in_dataset"] = T.reference_source.notna()
any_list = av.drop(columns=["chosen", "in_final", "final_refs"]).sum(axis=1) > 0
T["exclusion_reason"] = np.where(T.in_dataset, "", np.where(T.track != "main", "not_main_track", np.where(T.dblp_key.map(any_list).fillna(False), "fewer_than_5_dated_references", "no_reference_list_found")))
T["community"] = T.community.fillna(T.venue.map(c.COMMUNITY)); T["period"] = c.period_of(T.year).astype(str)
T["incomplete_flag"] = T.incomplete.where(T.in_dataset); T["ml_title_flag"] = T.title.fillna("").map(lambda t: bool(MLT.search(t)))
# redistribution tier of the list source (see release/LICENSES_AND_PROVENANCE.md): 'open' = upstream data is CC0/facts or only facts extracted from open-access PDFs; 'restricted' = upstream terms need author/owner clearance
T["release_tier"] = np.where(T.reference_source.isin(["s2t", "agent3"]), "restricted", np.where(T.reference_source.notna(), "open", ""))
cols = ["dblp_key", "venue", "year", "period", "community", "dblp_type", "track", "n_pages", "doi", "title", "in_dataset", "exclusion_reason", "reference_source", "release_tier", "n_refs_kept", "mean_age_of_citation", "old_share", "refs_s2_ratio", "incomplete_flag", "ml_title_flag"]
T = T[cols].sort_values(["venue", "year", "dblp_key"]); T.to_csv(OUT / "papers.csv", index=False)
# ---------------------------------------------------------------- work ids for old references
W = pd.read_parquet(c.R2 / "data" / "cited_work_map_v2.parquet")
print("work map", W.shape, W.columns.tolist())
wk_col = "work_key"
W["cited_work_id"] = W[wk_col].map(lambda s: "W" + hashlib.sha1(str(s).encode()).hexdigest()[:12])
wmap = W.drop_duplicates(["citing_pid", "cited_id"]).set_index(["citing_pid", "cited_id"]).cited_work_id
# ---------------------------------------------------------------- references
a2 = pd.read_parquet(c.CLEAN / "venue_from_agents.parquet")[["k", "outlet"]]; a3 = pd.read_parquet(c.CLEAN / "venue_from_agents_rawstrings.parquet")[["k", "outlet"]]
ag = pd.concat([a2, a3]).drop_duplicates("k").set_index("k").outlet
C["k"] = C.citing_pid + "|" + C.cited_id
R = pd.DataFrame({"citing_dblp_key": C.citing_pid, "cited_record_id": C.cited_id, "cited_year": C.cited_year.astype(int), "age": C.aoc, "reference_source": C.source,
                  "cited_venue_as_given": C.cited_venue_orig.where(C.cited_venue_orig.astype(str).str.strip() != ""), "cited_venue_recovered": C.cited_venue_best, "venue_recovery_method": C.venue_method_best,
                  "cited_venue_llm_outlet": C.k.map(ag)})
R["cited_venue_final"] = R.cited_venue_recovered.where(R.cited_venue_recovered.notna(), R.cited_venue_llm_outlet)
R["venue_method_final"] = np.where(R.cited_venue_recovered.notna(), R.venue_recovery_method, np.where(R.cited_venue_llm_outlet.notna(), "llm_outlet_identification", ""))
R["has_cited_title"] = (C.cited_title.notna() & (C.cited_title.astype(str).str.strip().str.len() >= 10)).values
R["has_cited_doi"] = (C.cited_id.astype(str).str.startswith("10.") | C.cited_doi_found.notna()).values
R["is_old"] = (R.age >= 10).values
R["cited_work_id"] = [wmap.get((a, b)) if o else None for a, b, o in zip(R.citing_dblp_key, R.cited_record_id, R.is_old)]
R.to_csv(OUT / "references.csv.gz", index=False)
print("old rows with work id:", R[R.is_old].cited_work_id.notna().mean(), "distinct works", R.cited_work_id.nunique())
# ---------------------------------------------------------------- old pairs with final group
G = pd.read_csv(c.OUT / "consistency" / "old_reference_pairs_final_groups.csv.gz")
G["cited_work_id"] = G.cited_work_key.map(lambda s: "W" + hashlib.sha1(str(s).encode()).hexdigest()[:12])
Gp = G.rename(columns={"citing_pid": "citing_dblp_key", "comm": "citing_community_label", "citing_year": "citing_year", "cited_venue": "cited_venue_string"}).drop(columns=["cited_work_key"])
Gp = Gp[["citing_dblp_key", "cited_work_id", "citing_community_label", "period", "citing_year", "cited_year", "aoc", "cited_venue_string", "venue9", "group_before_resolution", "group_final", "topic_label", "topic_db_related", "venue_subfield"]]
Gp.to_csv(OUT / "old_reference_pairs.csv.gz", index=False)
sch = {f.replace(".csv.gz", "").replace(".csv", ""): {c_: str(t) for c_, t in df.dtypes.items()} for f, df in (("papers.csv", T), ("references.csv.gz", R), ("old_reference_pairs.csv.gz", Gp))}
json.dump(sch, open(OUT / "SCHEMA.json", "w"), indent=1)
print({f: (os.path.getsize(OUT / f) // 1024) for f in os.listdir(OUT)}); print(len(T), len(R), len(Gp), T.in_dataset.sum(), T[T.track == "main"].in_dataset.sum())
print(T.exclusion_reason.value_counts().to_dict())
