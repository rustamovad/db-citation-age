"""S06: figure of the data-construction pipeline with the contribution of each stage (numbers read from the outputs of s01, s01b, s02, s05)."""
import sys, os, json
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
sys.path.insert(0, os.path.dirname(__file__)); import common as c

N = json.load(open(c.OUT / "pipeline" / "pipeline_numbers.json")); R = json.load(open(c.OUT / "pipeline" / "repair_effect_numbers.json")); S = json.load(open(c.OUT / "summary" / "summary_numbers.json"))
st = pd.read_csv(c.OUT / "pipeline" / "stage_by_source.csv").set_index("source"); M = pd.read_csv(c.OUT / "summary" / "summary_metadata.csv").set_index("subset")
G = pd.read_csv(c.OUT / "consistency" / "group_shares_versions.csv", index_col=0).iloc[:, 0]
f = lambda x: f"{int(x):,}"
N_TOPIC = int((pd.read_csv(c.OUT / "consistency" / "old_reference_pairs_final_groups.csv.gz", usecols=["group_final"]).group_final == "Placed by topic only").sum())
fig, ax = plt.subplots(figsize=(14.5, 8.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")
NAVY, TEAL, GREY, ORG, RED = "#1f4e79", "#2a7f7f", "#f2f2f2", "#d9822b", "#b03a2e"
def box(x, y, w, h, title, lines, fc="#ffffff", ec=NAVY, tfs=9.3, lfs=7.4, tag=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h - 1.0, title, ha="center", va="top", fontsize=tfs, fontweight="bold", color=ec)
    ax.text(x + 0.9, y + h - 3.4, "\n".join(lines), ha="left", va="top", fontsize=lfs, color="#222", linespacing=1.38)
    if tag: ax.text(x + w - 0.6, y + 0.7, tag, ha="right", va="bottom", fontsize=7, color="white", bbox=dict(boxstyle="round,pad=0.25", fc=ORG, ec="none"))
def arrow(x0, y0, x1, y1, col="#555"): ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, lw=1.3, color=col))
ax.text(1, 60.3, "Data construction: from the DBLP paper list to the analysis tables (counts are computed from the final tables)", fontsize=12, fontweight="bold", color="#222")
# column 1: papers
box(1, 38, 17, 19.5, "1  Papers", [f"DBLP XML dump, 9 venues,\n1990-2025: {f(N['dblp_records'])} records", f"main track only: {f(N['dblp_main'])}", f"(workshop {f(N['dblp_by_track']['workshop'])},\ncompanion {f(N['dblp_by_track']['companion'])} excluded;\nrule: DBLP proceedings key)", f"with DOI: {f(N['dblp_main_with_doi'])}"])
# column 2: reference sources
yy = 54.5
box(21, 33, 24, 24.5, "2  Reference lists (priority)", [], ec=TEAL)
rows = [("oa", "OpenAlex, by DOI"), ("s2t", "Semantic Scholar, by title"), ("grobid", "GROBID on open-access PDFs"), ("crossref", "Crossref (publisher lists)"), ("agent3", "Browser agent (LLM), pages/OCR")]
for i, (k, lab) in enumerate(rows):
    y0 = 49.9 - i * 3.95
    ax.text(22, y0, lab, fontsize=7.7, va="center", color="#222")
    ax.text(44.4, y0, f"{f(st.loc[k, 'papers_final'])}", fontsize=8, va="center", ha="right", fontweight="bold", color=TEAL)
    ax.text(44.4, y0 - 1.5, f"{st.loc[k, 'share_papers_pct']:.1f}% of papers", fontsize=6.6, va="center", ha="right", color="#666")
ax.text(22, 53.3, "number of papers whose final list comes from the source", fontsize=6.6, color="#666", style="italic")
ax.text(43.6, 53.4, "LLM", fontsize=6.4, color="white", bbox=dict(boxstyle="round,pad=0.2", fc=ORG, ec="none")) if False else None
ax.text(38.2, 49.9 - 4 * 3.95, "LLM", fontsize=6.4, color="white", va="center", bbox=dict(boxstyle="round,pad=0.2", fc=ORG, ec="none"))
# column 3: reconcile + clean
box(48, 24, 23, 33.5, "3  Reconcile and clean", [f"repair: OpenAlex list replaced by\nGROBID/Crossref list if < 0.8 x as long:\n  {f(R['repaired_papers'])} papers ({R['repaired_share_of_dataset_pct']}% of dataset),\n  +{f(R['final_rows_of_repaired'] - R['openalex_dated_rows_of_repaired'])} rows; mAoC {R['maoc_openalex_list']} -> {R['maoc_final_list']}", f"identical lists in two papers:\n  14 papers repaired or dropped", f"drop: same title+year twice\n  ({f(N['clean_waterfall']['  same title + year twice in one paper (rule 10)'] * -1)} rows), no cited year,\nage outside 0-100, papers with\n< 5 dated references", f"result (main track):\n{f(S['papers'])} papers = {S['coverage_pct']}% of DBLP\n{f(S['refs'])} reference rows"], ec=NAVY)
# column 4: cited metadata
box(74, 33, 25, 24.5, "4  Cited-work metadata", [f"year: present in all kept rows;\n{f(N['year_rows_without_year'])} rows lack it, {f(N['year_rows_recoverable'])}\nrecoverable (DOI / string rule),\nnot applied to the dataset", f"venue known (all rows / old rows):\n  as given         {M.loc['All references','venue_as_given_pct']:.1f}% / {M.loc['Old references (age >= 10)','venue_as_given_pct']:.1f}%\n  + OpenAlex, Crossref, DBLP title\n                         {M.loc['All references','venue_after_metadata_recovery_pct']:.1f}% / {M.loc['Old references (age >= 10)','venue_after_metadata_recovery_pct']:.1f}%\n  + LLM identification of outlet\n                         {M.loc['All references','venue_after_llm_identification_pct']:.1f}% / {M.loc['Old references (age >= 10)','venue_after_llm_identification_pct']:.1f}%"], ec=TEAL, tag="LLM: outlet from title / string")
# column 5: ER
box(48, 3, 23, 18.5, "5  Link cited works (old refs)", [f"{f(S['old_records'])} cited records\n -> DOI, else normalised title,\n    else record id, then fuzzy\n    (similarity >= 93, years within 3)\n-> {f(S['old_works'])} works\n({f(S['old_refs'])} old rows,\n195,961 paper-work pairs)"], ec=NAVY)
# column 6: groups
box(74, 3, 25, 27, "6  Label old references", [f"venue of cited work -> group\n(database / neighbouring / theory CS\n/ other outside), keyword rules", f"venue names no field (books, series):\ncrossref + web search, then\ntopic label by a local LLM\n(Gemma) from title (+ abstract):\n  {f(N_TOPIC)} pairs ({G['Placed by topic only']:.1f}%)", f"final: in database {G['In database']:.1f}%, neighbouring\n{G['Neighbouring fields']:.1f}%, theory CS/stats {G['Theory CS, statistics, maths']:.1f}%,\nother outside {G['Other outside']:.1f}%, by topic only\n{G['Placed by topic only']:.1f}%, unclear/unknown\n{G['Unclear (reports, preprints, unsure, no title)']+G['Unknown venue']:.1f}%"], ec=TEAL, tag="LLM: topic label, 300 hand-checked")
# final box
box(1, 3, 43, 24, "Final dataset", [f"{f(S['papers'])} papers (1990-2025, 9 venues)\n{f(S['refs'])} reference rows\n{f(S['distinct_cited_ids_all'])} distinct cited records\n{f(S['old_works'])} old cited works ({f(S['old_refs'])} old rows)", "Validated separately: coverage against DBLP, completeness and\ncorrectness against PDF reference sections, metadata against\nDBLP / Crossref / OpenAlex, LLM labels against hand-labelled samples."], fc="#eef5fb", ec=NAVY)
arrow(18.2, 47, 20.8, 47); arrow(45.2, 45, 47.8, 45); arrow(71.2, 45, 73.8, 45); arrow(86, 32.8, 86, 30.3); arrow(73.8, 12, 71.3, 12); arrow(47.8, 12, 44.3, 12); arrow(59.5, 23.8, 59.5, 21.8)
ax.annotate("", xy=(86, 32.8), xytext=(71.2, 38), arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.2, connectionstyle="arc3,rad=0.0")) if False else None
fig.savefig(c.OUT / "pipeline" / "fig_pipeline.pdf", bbox_inches="tight"); fig.savefig(c.OUT / "pipeline" / "fig_pipeline.png", dpi=170, bbox_inches="tight"); print("saved")
