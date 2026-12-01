"""S01: how much each pipeline stage contributes to the final dataset.

Part A re-runs the merge + cleaning rules of src/clean.py IN MEMORY (nothing is written to data/clean) and checks that they
reproduce the stored papers.parquet / citations.parquet. Part B derives, per stage, papers and reference rows.
Outputs: outputs/pipeline/*.csv and a JSON with all numbers used by the figure and the text.
"""
import sys, json, os, importlib.util
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import common as c

OUTD = c.OUT / "pipeline"; OUTD.mkdir(parents=True, exist_ok=True)
N = {}   # all numbers

# ---------------------------------------------------------------- load the project's own cleaning code (unchanged)
os.chdir(c.ROOT)
spec = importlib.util.spec_from_file_location("clean_mod", c.ROOT / "src" / "clean.py"); cm = importlib.util.module_from_spec(spec); spec.loader.exec_module(cm)

dblp, srcs = cm.load()                                  # DBLP records (+track) and per-source (papers, refs) tables, keyed by pid
suspect = cm.identical_list_pids(srcs["oa"][1])
papers_m, refs_m = cm.merge_sources(dblp, srcs, suspect=suspect)
p_new, c_new, rep = cm.clean(dblp, papers_m, refs_m)
P_old = pd.read_parquet(c.CLEAN / "papers.parquet"); C_old = pd.read_parquet(c.CLEAN / "citations.parquet")
same_papers = set(p_new.dblp_key) == set(P_old.dblp_key)
src_agree = (p_new.set_index("dblp_key").source.reindex(P_old.dblp_key).values == P_old.source.values).mean()
N["rerun_papers"] = len(p_new); N["stored_papers"] = len(P_old); N["rerun_same_paper_set"] = bool(same_papers); N["rerun_source_agreement"] = float(src_agree)
N["rerun_refs"] = len(c_new); N["stored_refs"] = len(C_old)
N["rerun_clean_report"] = {k: v for k, v in rep.items() if not isinstance(v, dict)}
print("rerun:", N["rerun_papers"], "papers vs stored", N["stored_papers"], "same set:", same_papers, "source agreement:", src_agree)
print("rerun refs", len(c_new), "stored", len(C_old))

# ---------------------------------------------------------------- Part B1: DBLP frame
D = c.load_dblp()
N["dblp_records"] = len(D)
N["dblp_by_track"] = D.track.value_counts().to_dict()
Dm = D[D.track == "main"]
N["dblp_main"] = len(Dm); N["dblp_main_1990_2025"] = int(Dm.year.between(1990, 2025).sum())
N["dblp_main_with_doi"] = int(Dm.doi.notna().sum())
P, C = c.load_final()
final_keys = set(P.dblp_key)
Dm = Dm.assign(final=Dm.dblp_key.isin(final_keys))
N["final_papers"] = len(P); N["final_refs"] = len(C)

# ---------------------------------------------------------------- Part B2: per-source availability for each main-track DBLP paper
def n_by_source(name):
    p, r = srcs[name]
    return p.set_index("pid").n_refs_returned.fillna(0)
avail = pd.DataFrame(index=Dm.dblp_key)
for nm in ["agent3", "oa", "grobid", "crossref", "s2t"]:
    if nm in srcs:
        avail[nm] = n_by_source(nm).reindex(avail.index).fillna(0)
avail["chosen"] = P.set_index("dblp_key").source.reindex(avail.index)
avail["in_final"] = avail.index.isin(final_keys)
# stage-wise: cumulative usable papers if sources were applied in the order of the paper text
# (OpenAlex -> Semantic Scholar -> GROBID -> Crossref -> agents); 'usable' = at least 5 dated references AFTER cleaning, approximated here by
# membership of the final table for the paper's chosen source, and by >= 5 returned references for the hypothetical single sources.
ref_cnt = C.groupby("citing_pid").size()
avail["final_refs"] = ref_cnt.reindex(avail.index).fillna(0)

stage = []
chosen_counts = avail[avail.in_final].chosen.value_counts()
for nm, label in [("oa", "OpenAlex (by DOI)"), ("s2t", "Semantic Scholar (title match)"), ("grobid", "GROBID on open-access PDFs"), ("crossref", "Crossref (publisher-deposited lists)"), ("agent3", "Agent-collected lists")]:
    sub = avail[avail.chosen == nm]
    refs = int(sub.final_refs.sum())
    # papers for which this source REPLACED a shorter OpenAlex list (repair) vs papers without any OpenAlex list (rescue)
    if nm in ("grobid", "crossref"):
        oa_n = sub.oa
        repaired = int(((oa_n > 0) & sub.in_final).sum()); rescued = int(((oa_n == 0) & sub.in_final).sum())
    else:
        repaired = 0; rescued = len(sub)
    stage.append(dict(source=nm, label=label, papers_final=len(sub), refs_final=refs, papers_replacing_shorter_OA_list=repaired, papers_without_OA_list=rescued,
                      median_refs_per_paper=float(sub.final_refs.median()) if len(sub) else np.nan))
stage = pd.DataFrame(stage)
stage["share_papers_pct"] = (100 * stage.papers_final / len(P)).round(1); stage["share_refs_pct"] = (100 * stage.refs_final / len(C)).round(1)
stage.to_csv(OUTD / "stage_by_source.csv", index=False)
print(stage.to_string())

# availability by source (any list >= 1 returned) for main-track papers
av = {}
for nm in ["oa", "s2t", "grobid", "crossref", "agent3"]:
    if nm in avail:
        av[nm] = int((avail[nm] > 0).sum())
N["main_papers_with_any_list_by_source"] = av
N["main_papers_with_any_list"] = int((avail[[x for x in ["oa", "s2t", "grobid", "crossref", "agent3"] if x in avail]].sum(axis=1) > 0).sum())

# cumulative coverage when sources are added in the sequence of the paper text
seq = ["oa", "s2t", "grobid", "crossref", "agent3"]
cum, covered = [], pd.Series(False, index=avail.index)
for nm in seq:
    new = (avail[nm] > 0) & ~covered
    covered |= avail[nm] > 0
    cum.append(dict(stage_added=nm, papers_with_list_cum=int(covered.sum()), new_papers=int(new.sum()), cum_share_of_main_dblp_pct=round(100 * covered.mean(), 1)))
pd.DataFrame(cum).to_csv(OUTD / "cumulative_coverage_by_source_order.csv", index=False)

# ---------------------------------------------------------------- Part B3: cleaning waterfall (chosen source, all tracks, as in clean_report.json) and then main-track final
wf = [
    ("DBLP records (nine venues, 1990-2025 and all tracks)", rep["dblp_rows"]),
    ("  duplicate records removed (DOI, title+year)", -rep["duplicates_removed"]),
    ("reference rows of chosen sources (raw)", rep["refs_raw"]),
    ("  exact duplicates inside a paper (rule 6)", None),
    ("  same title + year twice in one paper (rule 10)", -rep["refs_same_title_dup_removed"]),
    ("reference rows after de-duplication", rep["refs_unique"]),
    ("  without cited year (%)", rep["refs_no_year_pct"]),
    ("  negative age (%)", rep["refs_negative_age_pct"]),
    ("  age > 100 years", -rep["refs_age_over_100"]),
    ("papers with fewer than 5 dated references dropped", -rep["papers_lt_min_refs_dropped"]),
    ("papers kept, all tracks", rep["papers_final"]),
]
pd.DataFrame(wf, columns=["step", "value"]).to_csv(OUTD / "cleaning_waterfall_all_tracks.csv", index=False)
N["clean_waterfall"] = {k: v for k, v in wf}

# exact dedup count (rule 6) is not stored in the report: recompute from the merged table
r0 = refs_m.merge(dblp.drop_duplicates("dblp_key")[["dblp_key", "year"]].rename(columns={"dblp_key": "citing_pid", "year": "citing_year"}), on="citing_pid")
n_raw = len(r0); r1 = r0.dropna(subset=["cited_id"]); n_nid = len(r1); r2 = r1.drop_duplicates(["citing_pid", "cited_id"])
N["refs_raw_chosen"] = n_raw; N["refs_without_id"] = n_raw - n_nid; N["refs_exact_dup"] = n_nid - len(r2)

# main-track reference rows: dated rows in final papers and the rows lost in each filter
main_keys = set(Dm.dblp_key)
r_all = C_old[C_old.citing_pid.isin(main_keys)]
N["main_rows_after_cleaning_in_kept_papers"] = len(r_all)
N["main_rows_final_after_papers_filter"] = len(C)

# ---------------------------------------------------------------- Part B4: reference metadata recovery stages (year, title, venue)
Cr = pd.read_parquet(c.CLEAN / "citations_recovered.parquet")
Cr = Cr[Cr.citing_pid.isin(final_keys)]
Cr = Cr[Cr.aoc.between(0, 100) & Cr.cited_year.notna()]
assert len(Cr) == len(C)
v_orig = Cr.cited_venue.notna() & (Cr.cited_venue.astype(str).str.strip() != "")
v_best = Cr.cited_venue_best.notna() & (Cr.cited_venue_best.astype(str).str.strip() != "")
old = Cr.aoc >= 10
N["venue_known_as_given_all_pct"] = round(100 * v_orig.mean(), 1); N["venue_known_after_recovery_all_pct"] = round(100 * v_best.mean(), 1)
N["venue_known_as_given_old_pct"] = round(100 * v_orig[old].mean(), 1); N["venue_known_after_recovery_old_pct"] = round(100 * v_best[old].mean(), 1)
vm = Cr.assign(v_orig=v_orig, v_best=v_best)
steps = vm[vm.v_best & ~vm.v_orig].venue_method_best.fillna("(unspecified)").value_counts()
steps_old = vm[vm.v_best & ~vm.v_orig & old].venue_method_best.fillna("(unspecified)").value_counts()
pd.DataFrame({"rows_recovered_all": steps, "rows_recovered_old": steps_old}).fillna(0).astype(int).to_csv(OUTD / "venue_recovery_by_method.csv")
print(pd.DataFrame({"all": steps, "old": steps_old}).fillna(0).astype(int))
# title / doi / year presence
N["title_present_pct"] = round(100 * (Cr.cited_title.notna() & (Cr.cited_title.astype(str).str.strip() != "")).mean(), 1)
N["doi_present_pct"] = round(100 * (Cr.cited_doi_found.notna() | Cr.cited_id.astype(str).str.contains("10\\.", regex=True)).mean(), 1)

# cited year recovery (E43): applied to the dataset?
y = pd.read_parquet(c.CLEAN / "cited_year_recovered.parquet")
yk = y[y.new_year.notna()]
N["year_rows_without_year"] = len(y); N["year_rows_recoverable"] = len(yk)
N["year_recovery_by_method"] = yk.method.value_counts().to_dict()
N["year_recovery_reason_unrecovered"] = y[y.new_year.isna()].reason.value_counts().to_dict()
# are the recovered years in the final reference table? (merge on pid + cited_id)
m = yk.merge(C[["citing_pid", "cited_id"]], left_on=["pid", "cited_id"], right_on=["citing_pid", "cited_id"], how="inner")
N["year_recovered_rows_present_in_final_table"] = len(m)

# entity resolution of old references
ER = pd.read_csv(c.R2 / "results" / "e17_er_comparison_v2.csv"); ER.to_csv(OUTD / "entity_resolution_steps.csv", index=False)
print(ER.to_string())

json.dump(N, open(OUTD / "pipeline_numbers.json", "w"), indent=1, default=str)
avail.reset_index().to_csv(OUTD / "paper_source_availability.csv.gz", index=False)
print(json.dumps({k: v for k, v in N.items() if not isinstance(v, (dict, list))}, indent=1, default=str))
