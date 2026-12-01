"""Section 7 cleaning rules. Reads dblp_papers, s2_papers, s2_refs; writes papers.parquet, citations.parquet
and notes/clean_report.json (every count that goes in the paper's dataset section).
Usage: python src/clean.py   (run from project root)"""
import json
from pathlib import Path
import pandas as pd

MIN_REFS, MAX_AGE, MIN_GROUP, COVERAGE_FLAG = 5, 100, 30, 0.80


def coverage(dblp, s2):
    """Per venue x year: share of DBLP papers found in S2, and share with a non-empty reference list."""
    m = dblp.merge(s2[["doi", "found", "n_refs_returned"]], on="doi", how="left")
    m["found"] = m.found.fillna(False).astype(bool)
    m["has_refs"] = m.found & (m.n_refs_returned.fillna(0) > 0)
    return m.groupby(["venue", "year"]).agg(n=("dblp_key", "size"), found=("found", "mean"), has_refs=("has_refs", "mean")).reset_index()


def clean(dblp, s2, refs):
    rep = {}
    # rule 1: duplicates (DOI, then lower-cased title + year)
    rep["dblp_rows"] = len(dblp)
    d = dblp.drop_duplicates("dblp_key")
    has_doi = d.doi.notna()
    d = pd.concat([d[has_doi].drop_duplicates("doi"), d[~has_doi]])
    d = d.assign(_t=d.title.str.lower().str.strip()).drop_duplicates(["_t", "year"]).drop(columns="_t")
    rep["duplicates_removed"] = rep["dblp_rows"] - len(d)

    # rules 3-6: reference-level
    refs = refs.merge(d[["doi", "year"]].rename(columns={"doi": "citing_doi", "year": "citing_year"}), on="citing_doi")
    rep["refs_raw"] = len(refs)
    refs = refs.dropna(subset=["cited_id"])  # untraceable reference; cannot dedupe or field-label
    refs = refs.drop_duplicates(["citing_doi", "cited_id"])  # rule 6
    rep["refs_unique"] = len(refs)
    noyear = refs.cited_year.isna()
    rep["refs_no_year_pct"] = round(100 * noyear.mean(), 2) if len(refs) else None
    refs = refs[~noyear].copy()  # rule 3
    refs["aoc"] = refs.citing_year - refs.cited_year.astype(int)
    neg = refs.aoc < 0
    rep["refs_negative_age_pct"] = round(100 * neg.mean(), 2) if len(refs) else None
    rep["refs_age_over_100"] = int((refs.aoc > MAX_AGE).sum())  # rule 5: inspect sample by hand
    refs = refs[(refs.aoc >= 0) & (refs.aoc <= MAX_AGE)]  # rule 4; rule 5 pending manual inspection -> see log

    # rule 2: need >= MIN_REFS usable references
    n = refs.groupby("citing_doi").size().rename("n_refs")
    p = d.merge(s2[["doi", "found", "src_year", "citation_count"]], on="doi").merge(n, left_on="doi", right_index=True)
    rep["papers_lt_min_refs_dropped"] = int((p.n_refs < MIN_REFS).sum())
    p = p[p.n_refs >= MIN_REFS]
    rep["src_year_disagrees_pct"] = round(100 * (p.src_year != p.year).mean(), 2) if len(p) else None  # rule 7: DBLP year used
    refs = refs[refs.citing_doi.isin(p.doi)]

    # rule 9: suppress small cells (venue x year)
    cell = p.groupby(["venue", "year"]).size()
    rep["cells_total"], rep["cells_suppressed_le30"] = len(cell), int((cell <= MIN_GROUP).sum())
    return p, refs, rep


def main(source="oa"):
    dblp = pd.read_parquet("data/clean/dblp_papers.parquet")
    dblp = dblp.assign(doi=dblp.doi.str.lower())
    s2 = pd.read_parquet(f"data/clean/{source}_papers.parquet")
    refs = pd.read_parquet(f"data/clean/{source}_refs.parquet")
    cov = coverage(dblp, s2)
    cov.to_parquet("data/clean/coverage.parquet")
    p, c, rep = clean(dblp, s2, refs)
    p.to_parquet("data/clean/papers.parquet")
    c.to_parquet("data/clean/citations.parquet")
    rep["low_coverage_cells"] = int((cov.has_refs < COVERAGE_FLAG).sum())
    Path("notes/clean_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "oa")
