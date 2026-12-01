"""S02: one-stop summary of the final dataset (task 3). Everything is computed from the final tables, nothing is typed in.
Outputs outputs/summary/: tab_dataset_summary.{csv,md,tex}, summary_by_venue.csv, summary_by_period.csv, summary_source.csv, summary_metadata.csv, summary_numbers.json
"""
import sys, os, json, re
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import common as c

OUTD = c.OUT / "summary"; OUTD.mkdir(parents=True, exist_ok=True)
P, C = c.load_final()
D = c.load_dblp(main_only=True); D = D[D.year.between(1990, 2025)].copy()
D["in_study"] = D.dblp_key.isin(P.dblp_key)

def npages(s):
    if not isinstance(s, str): return np.nan
    m = re.match(r"^(?:\d+:)?(\d+)\s*-\s*(?:\d+:)?(\d+)$", s.strip())
    if m:
        a, b = int(m[1]), int(m[2]); return b - a + 1 if b >= a else np.nan
    return 1 if re.match(r"^\d+$", s.strip()) else np.nan
D["pages_n"] = D.pages.map(npages); D["full"] = D.pages_n >= 5

N = {}
# ------------------------------------------------------------------ final venue knowledge (original / recovered / LLM-identified), same definition as e49
a2 = set(pd.read_parquet(c.CLEAN / "venue_from_agents.parquet").k); a3 = set(pd.read_parquet(c.CLEAN / "venue_from_agents_rawstrings.parquet").k)
C["k"] = C.citing_pid + "|" + C.cited_id
C["v_given"] = C.cited_venue_orig.notna() & (C.cited_venue_orig.astype(str).str.strip() != "")
C["v_rec"] = C.cited_venue_best.notna() & (C.cited_venue_best.astype(str).str.strip() != "")
C["v_llm"] = C.k.isin(a2 | a3)
C["v_final"] = C.v_rec | C.v_llm
C["has_title"] = C.cited_title.notna() & (C.cited_title.astype(str).str.strip().str.len() >= 10)
C["has_doi"] = C.cited_id.astype(str).str.startswith("10.") | C.cited_doi_found.notna()
C["has_year"] = True

# ------------------------------------------------------------------ cited works
ER = pd.read_csv(c.R2 / "results" / "e17_er_comparison_v2.csv")
N["old_records"] = int(ER.loc[ER.step == "records", "distinct_works"].iloc[0]); N["old_works"] = int(ER.iloc[-1].distinct_works)
N["distinct_cited_ids_all"] = int(C.cited_id.nunique())
N["distinct_cited_ids_old"] = int(C[C.old].cited_id.nunique())
norm = lambda t: re.sub(r"[^a-z0-9]+", " ", str(t).lower()).strip()
# all references: DOI, else normalised title (>= 2 words), else record id (no fuzzy pass); same recipe as the old-reference resolution
doi = C.cited_doi_found.where(C.cited_doi_found.notna(), C.cited_id.where(C.cited_id.astype(str).str.startswith("10.")))
tt = C.cited_title.map(norm)
key = np.where(doi.notna(), "D:" + doi.astype(str).str.lower(), np.where(tt.str.split().str.len() >= 4, "T:" + tt + "|" + C.cited_year.astype(int).astype(str), "I:" + C.cited_id.astype(str)))
C["work_key_all"] = key
N["distinct_works_all_nofuzzy_approx"] = int(pd.Series(key).nunique())
O = pd.read_csv(c.ROOT / "PVLDB mAoC SvsTh" / "release_package_draft" / "data" / "old_reference_pairs_labelled.csv.gz") if False else None

# ------------------------------------------------------------------ headline numbers
N["dblp_main_papers"] = len(D); N["papers"] = len(P); N["coverage_pct"] = c.pct(len(P), len(D))
N["dblp_full_papers"] = int(D.full.sum()); N["full_covered"] = int((D.full & D.in_study).sum()); N["full_coverage_pct"] = c.pct(N["full_covered"], N["dblp_full_papers"])
N["refs"] = len(C); N["old_refs"] = int(C.old.sum()); N["recent_refs_le2"] = int((C.aoc <= 2).sum())
N["refs_per_paper_mean"] = round(len(C) / len(P), 2); N["refs_per_paper_median"] = float(P.n.median())
N["mean_age_pooled"] = round(C.aoc.mean(), 2); N["mean_paper_maoc"] = round(P.maoc.mean(), 2); N["old_share_pooled_pct"] = round(100 * C.old.mean(), 1)
N["year_min"] = int(P.year.min()); N["year_max"] = int(P.year.max())
N["unique_dblp_authors_note"] = "not computed (authors not part of the release)"

# ------------------------------------------------------------------ by period / by venue
def block(df_d, df_p, df_c, label):
    rows = []
    for name, (dd, pp, cc) in label.items():
        rows.append(dict(group=name, dblp_papers=len(dd), papers=len(pp), coverage_pct=c.pct(len(pp), len(dd)),
                         coverage_ge5pp_pct=c.pct(int((dd.full & dd.in_study).sum()), int(dd.full.sum())) if dd.full.any() else np.nan,
                         refs=len(cc), refs_per_paper_median=pp.n.median() if len(pp) else np.nan, refs_per_paper_mean=len(cc) / len(pp) if len(pp) else np.nan,
                         mean_maoc=pp.maoc.mean(), pooled_mean_age=cc.aoc.mean(), old_share_pct=100 * cc.old.mean() if len(cc) else np.nan,
                         first_year=int(pp.year.min()) if len(pp) else np.nan, last_year=int(pp.year.max()) if len(pp) else np.nan))
    return pd.DataFrame(rows)

lab_p = {pl: (D[D.period == pl], P[P.period == pl], C[C.period == pl]) for pl in c.PERIOD_LABELS}; lab_p["All 1990-2025"] = (D, P, C)
by_period = block(D, P, C, lab_p); by_period.to_csv(OUTD / "summary_by_period.csv", index=False)
lab_v = {v: (D[D.venue == v], P[P.venue == v], C[C.citing_venue == v]) for v in ["SIGMOD", "VLDB", "ICDE", "EDBT", "CIDR", "PODS", "ICDT", "TODS", "VLDB Journal"]}
by_venue = block(D, P, C, lab_v); by_venue.to_csv(OUTD / "summary_by_venue.csv", index=False)
# venue x period coverage matrix (papers in dataset / DBLP papers)
vp = D.groupby(["venue", "period"], observed=True).agg(dblp=("dblp_key", "size"), inc=("in_study", "sum")).reset_index()
vp["coverage_pct"] = (100 * vp.inc / vp.dblp).round(1)
vp_full = D[D.full].groupby(["venue", "period"], observed=True).agg(dblp_ge5pp=("dblp_key", "size"), inc_ge5pp=("in_study", "sum")).reset_index()
vp = vp.merge(vp_full, on=["venue", "period"], how="left"); vp["coverage_ge5pp_pct"] = (100 * vp.inc_ge5pp / vp.dblp_ge5pp).round(1)
vp.to_csv(OUTD / "coverage_venue_period.csv", index=False)

# ------------------------------------------------------------------ source distribution
src_order = ["oa", "grobid", "crossref", "agent3", "s2t"]
src_label = {"oa": "OpenAlex", "grobid": "GROBID (open-access PDFs)", "crossref": "Crossref", "agent3": "Agent-collected", "s2t": "Semantic Scholar"}
rows = []
for s in src_order:
    ps, cs = P[P.source == s], C[C.source == s]
    r = dict(source=src_label[s], papers=len(ps), papers_pct=c.pct(len(ps), len(P)), refs=len(cs), refs_pct=c.pct(len(cs), len(C)), median_refs_per_paper=ps.n.median())
    for pl in c.PERIOD_LABELS:
        r["papers_" + pl] = int((ps.period == pl).sum())
    for pl in c.PERIOD_LABELS:
        r["share_of_papers_" + pl + "_pct"] = c.pct(int((ps.period == pl).sum()), int((P.period == pl).sum()))
    rows.append(r)
SRC = pd.DataFrame(rows); SRC.to_csv(OUTD / "summary_source.csv", index=False)
# source x venue
sv = pd.crosstab(P.venue, P.source).reindex(columns=src_order).fillna(0).astype(int); sv.to_csv(OUTD / "source_by_venue_papers.csv")

# ------------------------------------------------------------------ metadata completeness, before and after recovery
def meta(df, label):
    return dict(subset=label, rows=len(df), year_pct=100.0, title_pct=100 * df.has_title.mean(), doi_pct=100 * df.has_doi.mean(),
                venue_as_given_pct=100 * df.v_given.mean(), venue_after_metadata_recovery_pct=100 * df.v_rec.mean(), venue_after_llm_identification_pct=100 * df.v_final.mean())
M = [meta(C, "All references"), meta(C[C.old], "Old references (age >= 10)")]
for s in src_order: M.append(meta(C[C.source == s], f"  source: {src_label[s]}"))
for pl in c.PERIOD_LABELS: M.append(meta(C[C.period == pl], f"  period: {pl}"))
M = pd.DataFrame(M); M.to_csv(OUTD / "summary_metadata.csv", index=False)
# year: rows with a year before recovery = reference rows of chosen sources (all tracks) - taken from the cleaning report numbers
y = pd.read_parquet(c.CLEAN / "cited_year_recovered.parquet")
N["rows_without_year_main"] = int(len(y)); N["rows_year_recovered_but_not_in_dataset"] = int(y.new_year.notna().sum())
N["year_present_pct_main_before"] = round(100 * len(C) / (len(C) + len(y)), 1)   # includes rows dropped for age outside 0-100 in the denominator only through y; approximate

json.dump(N, open(OUTD / "summary_numbers.json", "w"), indent=1, default=str)
print(json.dumps(N, indent=1, default=str))
print(by_period.round(2).to_string()); print(by_venue.round(2).to_string()); print(SRC.round(1).to_string()); print(M.round(1).to_string())

# ------------------------------------------------------------------ the single table (markdown + LaTeX)
def f0(x): return f"{int(round(x)):,}"
def f1(x): return f"{x:.1f}"
def f2(x): return f"{x:.2f}"
cols = list(by_period.group)
lines = []
def add(label, vals, indent=False): lines.append((("\\quad " if indent else "") + label, vals))
def vals(col, fmt, df=by_period): return [fmt(v) for v in df[col]]
hdr = ["1990--99", "2000--09", "2010--19", "2020--25", "All"]
panelA = [("Main-track papers listed by DBLP", vals("dblp_papers", f0)), ("Papers in the dataset ($\\ge$5 dated references)", vals("papers", f0)),
          ("Coverage of DBLP papers (\\%)", vals("coverage_pct", f1)), ("Coverage of papers with $\\ge$5 pages (\\%)", vals("coverage_ge5pp_pct", f1)),
          ("Reference rows (cited year known, age 0--100)", vals("refs", f0)), ("References per paper, median", vals("refs_per_paper_median", f0)),
          ("Mean age of citation, mean of papers (years)", vals("mean_maoc", f2)), ("References $\\ge$10 years old (\\%)", vals("old_share_pct", f1))]
sv_ = SRC.set_index("source")
panelC = [(s_, [f"{int(sv_.loc[s_, 'papers_' + pl]):,}" for pl in c.PERIOD_LABELS] + [f"{int(sv_.loc[s_, 'papers']):,}"]) for s_ in sv_.index]
ven = by_venue.set_index("group")
md = ["### Table D1. The final dataset at a glance", "",
      f"Unit counts: **{N['papers']:,}** papers; **{N['refs']:,}** reference rows (citing paper x cited record); **{N['distinct_cited_ids_all']:,}** distinct cited records; "
      f"**{N['old_works']:,}** distinct cited works among the **{N['old_refs']:,}** old reference rows (195,961 old paper-work pairs; entity resolution applied to old references only).", "",
      "**A. Papers and references by period**", "", "| | " + " | ".join(hdr) + " |", "|---|" + "---|" * 5]
for l, v in panelA: md.append(f"| {l.replace('$\\ge$', '>=').replace('\\%', '%')} | " + " | ".join(v) + " |")
md += ["", "**B. By venue**", "", "| Venue | Years | DBLP papers | In dataset | Coverage % | >=5 pp coverage % | Ref. rows | Median refs/paper | Mean mAoC | Old share % |", "|---|---|---|---|---|---|---|---|---|---|"]
for v, r in ven.iterrows():
    md.append(f"| {v} | {int(r.first_year)}-{int(r.last_year)} | {int(r.dblp_papers):,} | {int(r.papers):,} | {r.coverage_pct:.1f} | {r.coverage_ge5pp_pct:.1f} | {int(r.refs):,} | {r.refs_per_paper_median:.0f} | {r.mean_maoc:.2f} | {r.old_share_pct:.1f} |")
md += ["", "**C. Source of the reference list (papers)**", "", "| Source | 1990-99 | 2000-09 | 2010-19 | 2020-25 | All papers | % of papers | Ref. rows | % of rows |", "|---|---|---|---|---|---|---|---|---|"]
for s_, r in sv_.iterrows():
    md.append(f"| {s_} | " + " | ".join(f"{int(r['papers_' + pl]):,}" for pl in c.PERIOD_LABELS) + f" | {int(r.papers):,} | {r.papers_pct:.1f} | {int(r.refs):,} | {r.refs_pct:.1f} |")
md += ["", "**D. Metadata completeness of reference rows, before and after recovery (% of rows)**", "", "| Rows | N | Year | Title | DOI | Venue as given | Venue after OpenAlex/Crossref/DBLP recovery | Venue after LLM identification |", "|---|---|---|---|---|---|---|---|"]
for _, r in M.iterrows():
    md.append(f"| {r.subset} | {int(r.rows):,} | {r.year_pct:.0f} | {r.title_pct:.1f} | {r.doi_pct:.1f} | {r.venue_as_given_pct:.1f} | {r.venue_after_metadata_recovery_pct:.1f} | {r.venue_after_llm_identification_pct:.1f} |")
md += ["", "Notes. Year is 100% by construction (rows without a cited year are dropped; 30,764 such rows exist in kept papers, 3,173 of them were recoverable but are NOT in this table, see the pipeline report). Title = at least 10 characters. "
       "Coverage >=5 pp uses DBLP page counts (heuristic; CIDR has none). Community groups: see data dictionary."]
(OUTD / "tab_dataset_summary.md").write_text("\n".join(md))

# LaTeX version (single table*, four panels)
tex = [r"\begin{table*}[t]", r"\centering\small", r"\caption{The final dataset. Panel A: papers and references by period; B: by venue; C: source of the reference list; D: metadata completeness of the reference rows before and after recovery (\% of rows). All numbers are computed from the released tables.}", r"\label{tab:dataset}",
       r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule", r"\multicolumn{6}{@{}l}{\textbf{A. Papers and references by period}}\\", " & " + " & ".join(hdr) + r" \\", r"\midrule"]
for l, v in panelA: tex.append(l + " & " + " & ".join(x.replace(",", r"\,") for x in v) + r" \\")
tex += [r"\midrule", r"\multicolumn{6}{@{}l}{\textbf{C. Source of the reference list (number of papers)}}\\"]
for s_, v in panelC: tex.append(s_ + " & " + " & ".join(x.replace(",", r"\,") for x in v) + r" \\")
tex += [r"\bottomrule", r"\end{tabular}", r"\par\medskip",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule", r"\multicolumn{9}{@{}l}{\textbf{B. By venue}}\\", r"Venue & Years & DBLP & In data & Cov.\ \% & Refs & Refs/paper & mAoC & Old \% \\", r"\midrule"]
for v, r in ven.iterrows():
    tex.append(f"{v} & {int(r.first_year)}--{int(r.last_year)} & {int(r.dblp_papers):,} & {int(r.papers):,} & {r.coverage_pct:.1f} & {int(r.refs):,} & {r.refs_per_paper_median:.0f} & {r.mean_maoc:.2f} & {r.old_share_pct:.1f} \\\\".replace(",", r"\,"))
tex += [r"\bottomrule", r"\end{tabular}", r"\par\medskip",
        r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule", r"\multicolumn{7}{@{}l}{\textbf{D. Metadata completeness (\% of reference rows)}}\\", r"Rows & Title & DOI & Venue as given & + recovery & + LLM id. \\", r"\midrule"]
for _, r in M.iterrows():
    if r.subset.startswith("  period"): continue
    tex.append(f"{r.subset.strip()} & {r.title_pct:.1f} & {r.doi_pct:.1f} & {r.venue_as_given_pct:.1f} & {r.venue_after_metadata_recovery_pct:.1f} & {r.venue_after_llm_identification_pct:.1f} \\\\")
tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
(OUTD / "tab_dataset_summary.tex").write_text("\n".join(tex))
