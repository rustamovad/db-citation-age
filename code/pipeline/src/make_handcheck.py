"""Validation 2/3: build the 20-paper hand-check sheet. For each sampled DB paper, list the references OpenAlex stores
(year + title) so a person can compare with the PDF's reference list. Usage: python src/make_handcheck.py"""
import sys, json
import pandas as pd
sys.path.insert(0, "src")
import openalex as oa

s = pd.read_parquet("data/raw/pilot_compare.parquet")
s = s[s.oa_has & (s.oa > 0)].copy()
s["dec"] = s.year // 10 * 10
pv = s[s.doi.str.startswith("10.14778") | (s.venue == "VLDB")].sample(8, random_state=3)   # mostly open-access PDFs
rest = s[~s.doi.isin(pv.doi)]
oth = pd.concat([g.sample(min(len(g), 2), random_state=3) for _, g in rest.groupby("venue")]).sample(12, random_state=3)
pick = pd.concat([pv, oth])
meta = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("doi").set_index("doi")
out, rows = [], []
for _, r in pick.iterrows():
    w = oa.work_by_doi(r.doi)
    refs = oa.works_by_ids(w["referenced_works"])
    lst = [((refs.get(i) or {}).get("publication_year"), (refs.get(i) or {}).get("title")) for i in w["referenced_works"]]
    rows.append(dict(doi=r.doi, venue=r.venue, year=r.year, title=meta.loc[r.doi, "title"], oa_n_refs=len(lst), pdf_n_refs="", n_years_wrong="", notes=""))
    out.append(f"## {len(rows)}. {r.venue} {r.year} - {meta.loc[r.doi,'title']}\nDOI: https://doi.org/{r.doi}  |  OpenAlex stored **{len(lst)}** references\n")
    out += [f"{k+1}. ({y}) {t}" for k, (y, t) in enumerate(lst)]
    out.append("")
pd.DataFrame(rows).to_csv("data/clean/handcheck.csv", index=False)
open("notes/handcheck_sheet.md", "w").write("# Hand-check sheet\n\nFor each paper: open the PDF, count the references in its bibliography (pdf_n_refs), "
    "and check each stored (year) against the PDF. Record in data/clean/handcheck.csv: pdf_n_refs, n_years_wrong, notes.\n\n" + "\n".join(out))
print(pd.DataFrame(rows)[["venue","year","oa_n_refs","title"]].to_string())
