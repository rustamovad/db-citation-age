"""S04d: build the sheet for the HUMAN part of the validation (a person compares our list with the PDF) and the scorer for the filled sheet.
Sampling: 72 papers, 3 blocks x 4 periods x 6 papers
  block 1: systems venues (SIGMOD, VLDB, ICDE, EDBT, CIDR), block 2: theory and journals (PODS, ICDT, TODS, VLDB Journal), block 3: agent-collected or Semantic Scholar lists
within a block each period is filled from the frame (all final papers with a PDF available locally OR located as a free copy in s04a, else the PDF must be obtained by the reviewer)
Why a human at all: the automatic audit (s04b) cannot read scanned or font-garbled PDFs (all 1990-99 VLDB/CIDR/ICDE scans) and cannot see references that are in the PDF but dropped by our list when the list has no titles.
Usage: python s04d_human_audit_sheet.py         -> outputs/validation/human_audit_sheet.csv + HUMAN_AUDIT_INSTRUCTIONS.md
       python s04d_human_audit_sheet.py --score FILLED.csv  -> prints and saves the scored summary
"""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); import common as c
OUTD = c.OUT / "validation"

def build():
    P, C = c.load_final()
    S = pd.read_csv(OUTD / "validation_sample.csv"); Rr = pd.read_csv(OUTD / "pdf_audit_by_paper.csv")[["pid", "n_pdf", "seg_method", "reliable"]]
    rng = np.random.default_rng(2026)
    local = set(os.listdir(c.RAW / "pdf")) | set(os.listdir(c.RAW / "new_manual_pdf"))
    P["fn"] = P.dblp_key.str.replace("/", "_") + ".pdf"; P["local_pdf"] = P.fn.isin(local)
    P = P.merge(S[["pid", "pdf_url", "subframe"]], on="pid", how="left")
    P["block"] = np.where(P.source.isin(["agent3", "s2t"]), "3 agent/S2 lists", np.where(P.community == "theory+journals", "2 theory+journals", "1 systems"))
    parts = []
    for (b, pl), d in P.groupby(["block", "period"], observed=True):
        d = d.assign(pri=(d.local_pdf | d.pdf_url.notna()).astype(int))
        d = d.sample(frac=1, random_state=int(rng.integers(1e6))).sort_values("pri", ascending=False, kind="stable")
        parts.append(d.head(6))
    H = pd.concat(parts)
    H = H.merge(Rr, on="pid", how="left")
    H["pdf_where"] = np.where(H.local_pdf, "data/raw/pdf (local)", np.where(H.pdf_url.notna(), H.pdf_url, "OBTAIN FROM PUBLISHER / AUTHOR"))
    H = H.rename(columns={"n": "our_n_refs"})[["pid", "block", "period", "venue", "year", "source", "title", "our_n_refs", "n_pdf", "pdf_where"]]
    H["our_list_file"] = H.pid.map(lambda p: f"our_lists/{p.replace('/', '_')}.csv")
    for col in ["true_n_refs", "n_missing", "missing_years_semicolon_list", "n_spurious", "wrong_year_n_of_15_checked", "reviewer", "notes"]:
        H[col] = ""
    H.to_csv(OUTD / "human_audit_sheet.csv", index=False)
    os.makedirs(OUTD / "our_lists", exist_ok=True)
    for p in H.pid:
        C[C.citing_pid == p][["cited_id", "cited_year", "aoc", "cited_title", "cited_venue", "source"]].to_csv(OUTD / "our_lists" / f"{p.replace('/', '_')}.csv", index=False)
    (OUTD / "HUMAN_AUDIT_INSTRUCTIONS.md").write_text("""# Human audit of reference lists (72 papers)
For each row of human_audit_sheet.csv open the PDF (column pdf_where) and our list (our_list_file; one row per reference we kept, with cited year).
1. true_n_refs: number of DISTINCT entries in the PDF's reference list (count each once; ignore footnotes that are not references).
2. n_missing: entries of the PDF that have no counterpart in our list. missing_years_semicolon_list: their years, e.g. `1999;2004;2004;2017` (year printed in the entry; leave blank if none).
3. n_spurious: entries of OUR list that are not references of this paper (text fragments, duplicates, wrong paper).
4. wrong_year_n_of_15_checked: take 15 of our entries spread evenly through the list that you can find in the PDF; count those whose year differs from the PDF.
5. notes: scanned/garbled PDF, truncated list, appendix references, etc. Do not use outside knowledge to decide whether a reference exists.
Two people should do at least 12 papers independently (columns reviewer, true_n_refs) so that agreement can be reported.
Then run: python code/s04d_human_audit_sheet.py --score outputs/validation/human_audit_sheet_filled.csv
""")
    print(H.groupby(["block", "period"], observed=True).size().unstack(), "\npdf available locally:", int(P.loc[P.pid.isin(H.pid), 'local_pdf'].sum()), "free copy located:", int(H.pdf_where.str.startswith('http').sum()), "to obtain:", int((H.pdf_where == 'OBTAIN FROM PUBLISHER / AUTHOR').sum()))

def score(path):
    H = pd.read_csv(path); H = H[pd.to_numeric(H.true_n_refs, errors="coerce").notna()].copy()
    for col in ["true_n_refs", "n_missing", "n_spurious", "our_n_refs", "wrong_year_n_of_15_checked"]: H[col] = pd.to_numeric(H[col], errors="coerce")
    H["recall"] = 1 - H.n_missing / H.true_n_refs
    out = dict(papers=len(H), recall_pooled=float(1 - H.n_missing.sum() / H.true_n_refs.sum()), recall_mean=float(H.recall.mean()), spurious_share=float(H.n_spurious.sum() / H.our_n_refs.sum()),
               wrong_year_share=float(H.wrong_year_n_of_15_checked.sum() / (15 * H.wrong_year_n_of_15_checked.notna().sum())))
    ys = [int(y) for s in H.missing_years_semicolon_list.dropna().astype(str) for y in s.split(";") if y.strip().isdigit()]
    if ys:
        ages = []
        for _, r in H.iterrows():
            for y in str(r.missing_years_semicolon_list).split(";"):
                if y.strip().isdigit(): ages.append(int(r.year) - int(y))
        out.update(n_missing_with_year=len(ages), mean_age_missing=float(np.mean(ages)), old_share_missing=float(np.mean(np.array(ages) >= 10)))
    out["by_block_period"] = H.groupby(["block", "period"]).apply(lambda d: 1 - d.n_missing.sum() / d.true_n_refs.sum(), include_groups=False).round(3).to_dict()
    json.dump(out, open(OUTD / "human_audit_scored.json", "w"), indent=1, default=str); print(json.dumps(out, indent=1, default=str))

if __name__ == "__main__":
    if "--score" in sys.argv: score(sys.argv[sys.argv.index("--score") + 1])
    else: build()
