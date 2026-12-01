"""Section 7 cleaning rules over MERGED sources. Reads dblp_papers + per-source tables, writes papers.parquet,
citations.parquet, coverage.parquet and notes/clean_report.json. Usage: python src/clean.py   (project root)
Sources in priority order (first one with >= 1 reference wins per paper): oa (DOI pull), oa_title, grobid, crossref, s2t;
GROBID/Crossref also REPAIR OpenAlex lists that are < 80% as long (see merge_sources).
Every table is keyed by pid = dblp_key; each paper/ref row carries `source` so effects of mixing sources can be tested."""
import json, re
from pathlib import Path
import pandas as pd

MIN_REFS, MAX_AGE, MIN_GROUP, COVERAGE_FLAG = 5, 100, 30, 0.80
PRIORITY = ["agent3", "oa", "oa_title", "grobid", "crossref", "s2t"]
REPAIR_SOURCES = ["grobid", "crossref"]
REPAIR_RATIO = 0.8   # use GROBID instead of OpenAlex when OpenAlex holds < 80% of GROBID's references (hand check + VLDB sample, notes/log.md)
PROC = re.compile(r"(?i)^\s*(in\s+)?proceedings\b|^\s*proc\.")
norm = lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip() if isinstance(t, str) else ""


def identical_list_pids(refs, min_n=5):
    """Papers whose reference list (set of cited ids) is IDENTICAL to another paper's: OpenAlex attached one list to two works (notes/BUGS_AND_CHECKS.md #14).
    Synthetic ids (dblp:<key>#n) are unique per paper, so only genuinely shared ids can match."""
    g = refs.groupby("citing_pid").cited_id.agg(lambda x: hash(tuple(sorted(set(x)))))
    n = refs.groupby("citing_pid").cited_id.nunique()
    g = g[n[g.index] >= min_n]
    return set(g[g.duplicated(keep=False)].index)


def merge_sources(dblp, srcs, repair_ratio=REPAIR_RATIO, suspect=frozenset()):
    """srcs: {name: (papers, refs)} with ids already pids. One source per paper: first in PRIORITY with >= 1 reference,
    except that OpenAlex is replaced by GROBID when OpenAlex has fewer than repair_ratio x GROBID's references (OpenAlex truncates some lists)."""
    chosen = {}
    for name in PRIORITY:
        if name not in srcs:
            continue
        p, _ = srcs[name]
        ok = p[(p.found.fillna(False)) & (p.n_refs_returned.fillna(0) > 0)].pid
        for pid in ok:
            chosen.setdefault(pid, name)
    if repair_ratio and "oa" in srcs:
        n_oa = srcs["oa"][0].set_index("pid").n_refs_returned
        alts = {nm: srcs[nm][0].set_index("pid").n_refs_returned for nm in REPAIR_SOURCES if nm in srcs}
        for pid, s in list(chosen.items()):
            if s != "oa":
                continue
            best = max(((nm, a[pid]) for nm, a in alts.items() if pid in a.index and a[pid] > 0), key=lambda x: x[1], default=None)
            if best and n_oa[pid] < repair_ratio * best[1]:
                chosen[pid] = best[0]
    # papers whose OpenAlex list is shared with another paper: take the longest alternative list (GROBID/Crossref) if there is one, else drop the paper
    for pid in suspect:
        if chosen.get(pid) != "oa":
            continue
        alts = {nm: srcs[nm][0].set_index("pid").n_refs_returned for nm in REPAIR_SOURCES if nm in srcs}
        best = max(((nm, a[pid]) for nm, a in alts.items() if pid in a.index and a[pid] > 0), key=lambda x: x[1], default=None)
        if best:
            chosen[pid] = best[0]
        else:
            del chosen[pid]
    P, R = [], []
    for name, (p, r) in srcs.items():
        keep = {pid for pid, s in chosen.items() if s == name}
        P.append(p[p.pid.isin(keep)].assign(source=name))
        R.append(r[r.citing_pid.isin(keep)].assign(source=name))
    return pd.concat(P, ignore_index=True), pd.concat(R, ignore_index=True)


def coverage(dblp, papers):
    m = dblp[["dblp_key", "venue", "year"]].merge(papers[["pid", "n_refs_returned"]], left_on="dblp_key", right_on="pid", how="left")
    m["has_refs"] = m.n_refs_returned.fillna(0) > 0
    return m.groupby(["venue", "year"]).agg(n=("dblp_key", "size"), has_refs=("has_refs", "mean")).reset_index()


def clean(dblp, papers, refs):
    rep = {}
    # rule 1: duplicate papers (DOI, then lower-cased title + year). The copy that is KEPT is deterministic: the one with a reference list,
    # then the journal version, then the one with a DOI, then the smaller DBLP key (was: arbitrary, notes/BUGS_AND_CHECKS.md #12)
    rep["dblp_rows"] = len(dblp)
    d = dblp.drop_duplicates("dblp_key")
    if "track" not in d:
        d = d.assign(track="main")
    d = d.assign(_noref=~d.dblp_key.isin(papers.pid), _ws=d.track != "main", _conf=d.type != "journal", _nodoi=d.doi.isna()).sort_values(["_noref", "_ws", "_conf", "_nodoi", "dblp_key"]).drop(columns=["_noref", "_ws", "_conf", "_nodoi"])
    has_doi = d.doi.notna()
    d = pd.concat([d[has_doi].drop_duplicates("doi"), d[~has_doi]])
    grp = d.assign(_t=d.title.map(norm))
    rep["dup_title_groups_across_venues"] = int((grp[grp.duplicated(["_t", "year"], keep=False)].groupby(["_t", "year"]).venue.nunique() > 1).sum())
    d = grp.drop_duplicates(["_t", "year"]).drop(columns="_t")
    rep["duplicates_removed"] = rep["dblp_rows"] - len(d)

    refs = refs.merge(d[["dblp_key", "year"]].rename(columns={"dblp_key": "citing_pid", "year": "citing_year"}), on="citing_pid")
    rep["refs_raw"] = len(refs)
    refs = refs.dropna(subset=["cited_id"])
    refs = refs.drop_duplicates(["citing_pid", "cited_id"])  # rule 6
    # rule 10 (new): same title + year twice in one paper counts once (hand check: duplicates found in 5 of 12 papers)
    refs = refs.assign(_t=refs.cited_title.map(norm))
    dup = (refs._t != "") & refs.duplicated(["citing_pid", "_t", "cited_year"])
    rep["refs_same_title_dup_removed"] = int(dup.sum())
    refs = refs[~dup].drop(columns="_t")
    rep["refs_unique"] = len(refs)
    noyear = refs.cited_year.isna()
    rep["refs_no_year_pct"] = round(100 * noyear.mean(), 2) if len(refs) else None
    refs = refs[~noyear].copy()  # rule 3
    refs["aoc"] = refs.citing_year - refs.cited_year.astype(int)
    neg = refs.aoc < 0
    rep["refs_negative_age_pct"] = round(100 * neg.mean(), 2) if len(refs) else None
    rep["refs_age_over_100"] = int((refs.aoc > MAX_AGE).sum())
    refs = refs[(refs.aoc >= 0) & (refs.aoc <= MAX_AGE)]  # rules 4, 5
    refs["is_proceedings"] = refs.cited_title.fillna("").map(lambda t: bool(PROC.match(t)))  # kept; flag only (hand check: mostly legitimate)

    n = refs.groupby("citing_pid").size().rename("n_refs")
    p = d.merge(papers[["pid", "source", "src_year", "citation_count", "n_refs_returned"]], left_on="dblp_key", right_on="pid").merge(n, left_on="dblp_key", right_index=True)
    rep["papers_lt_min_refs_dropped"] = int((p.n_refs < MIN_REFS).sum())
    p = p[p.n_refs >= MIN_REFS]
    rep["src_year_disagrees_pct"] = round(100 * (p.src_year != p.year).mean(), 2) if len(p) else None  # rule 7: DBLP year used
    refs = refs[refs.citing_pid.isin(p.dblp_key)]
    rep["papers_final"], rep["papers_by_source"] = len(p), p.source.value_counts().to_dict()
    cell = p.groupby(["venue", "year"]).size()
    rep["cells_total"], rep["cells_suppressed_le30"] = len(cell), int((cell <= MIN_GROUP).sum())
    return p, refs, rep


def load():
    dblp = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key")
    dblp["doi"] = dblp.doi.str.lower()
    tf = Path("data/clean/dblp_tracks.parquet")   # main / workshop / companion (src/tracks.py)
    dblp = dblp.merge(pd.read_parquet(tf), on="dblp_key", how="left") if tf.exists() else dblp.assign(track="main")
    dblp["track"] = dblp.track.fillna("main")
    doi2key = dblp.dropna(subset=["doi"]).drop_duplicates("doi").set_index("doi").dblp_key.to_dict()
    srcs = {}
    for name, ids in (("agent3", "dblp"), ("oa", "doi"), ("oa_title", "dblp"), ("grobid", "dblp"), ("crossref", "dblp"), ("crossref2", "dblp"), ("s2t", "dblp")):
        pf, rf = Path(f"data/clean/{name}_papers.parquet"), Path(f"data/clean/{name}_refs.parquet")
        if not (pf.exists() and rf.exists()):
            print("skip source (not built):", name); continue
        p, r = pd.read_parquet(pf), pd.read_parquet(rf)
        f = (lambda x: doi2key.get(x)) if ids == "doi" else (lambda x: x.replace("dblp:", "", 1))
        p["pid"], r["citing_pid"] = p.doi.map(f), r.citing_doi.map(f)
        srcs[name] = (p.dropna(subset=["pid"]).drop_duplicates("pid"), r.dropna(subset=["citing_pid"]))
    if "crossref2" in srcs:  # second Crossref run (non-VLDB before 2015): same source, one table
        (p1, r1), (p2, r2) = srcs.get("crossref", (None, None)), srcs.pop("crossref2")
        srcs["crossref"] = (pd.concat([p1, p2]).drop_duplicates("pid"), pd.concat([r1, r2]).drop_duplicates(["citing_pid", "cited_id"])) if p1 is not None else (p2, r2)
    return dblp, srcs


def main():
    dblp, srcs = load()
    suspect = identical_list_pids(srcs["oa"][1])
    papers, refs = merge_sources(dblp, srcs, suspect=suspect)
    cov = coverage(dblp[dblp.track == "main"].drop_duplicates("dblp_key"), papers)   # coverage of the MAIN tracks (workshops/companion: Appendix B)
    cov.to_parquet("data/clean/coverage.parquet")
    p, c, rep = clean(dblp, papers, refs)
    rep["identical_list_papers"] = len(suspect)
    rep["identical_list_papers_repaired_by_other_source"] = int(len(suspect & set(papers[papers.source != "oa"].pid)))
    # completeness of the list we actually KEEP, against Semantic Scholar's reference count (S2 count >= 10 only; repaired papers are judged on their repaired list)
    sp = Path("data/clean/s2_counts.parquet")
    if sp.exists():
        s2c = pd.read_parquet(sp).set_index("doi").s2_refcount
        cnt = p.doi.str.lower().map(s2c)
        p["refs_s2_ratio"] = (p.n_refs_returned / cnt).where(cnt >= 10)
        p["incomplete"] = p.refs_s2_ratio < 0.6
        rep["papers_flagged_incomplete"] = int(p.incomplete.sum())
        rep["flagged_by_source"] = p[p.incomplete].source.value_counts().to_dict()
    p.to_parquet("data/clean/papers.parquet")
    assert {"citing_pid", "cited_id", "aoc"} <= set(c.columns), "citations table lost its columns"
    c.to_parquet("data/clean/citations.parquet")
    rep["low_coverage_cells"] = int((cov.has_refs < COVERAGE_FLAG).sum())
    rep["coverage_overall"] = round(float((cov.n * cov.has_refs).sum() / cov.n.sum()), 4)
    Path("notes/clean_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
