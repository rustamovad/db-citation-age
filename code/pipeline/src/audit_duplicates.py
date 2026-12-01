"""Duplicate audit: (A) DBLP paper records, (B) repeated references inside one paper's list per source and venue, (C) overlap between sources, (D) what survives in the final tables.
Usage: python src/audit_duplicates.py   (writes data/clean/duplicates_by_source_venue.csv)"""
import re, sys
from collections import Counter
import numpy as np, pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
norm = lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip() if isinstance(t, str) else ""
D = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key").copy(); D["doi"] = D.doi.str.lower(); D["nt"] = D.title.map(norm)
venue_of = dict(zip(D.dblp_key, D.venue)); key_of_doi = D.dropna(subset=["doi"]).drop_duplicates("doi").set_index("doi").dblp_key.to_dict()

print("=" * 90, "\nA. DBLP PAPER RECORDS")
w = D[D.duplicated(["venue", "nt", "year"], keep=False)]
x = D[D.duplicated(["nt", "year"], keep=False)].groupby(["nt", "year"]).venue.nunique()
print(f"records: {len(D)} | duplicate DBLP keys: {int(pd.read_parquet('data/clean/dblp_papers.parquet').dblp_key.duplicated().sum())} | keys sharing a DOI: {int(D.doi.dropna().duplicated().sum())}")
print(f"same title+year WITHIN a venue: {w.groupby(['venue','nt','year']).ngroups} groups, {len(w)} records | by venue: {w.groupby('venue').size().to_dict()}")
print(f"same title+year ACROSS venues: {int((x > 1).sum())} groups (same paper listed under two venues, e.g. a journal paper also presented at a conference)")
# what rule 1 of clean.py removes
d1 = D.copy(); has = d1.doi.notna(); d1 = pd.concat([d1[has].drop_duplicates("doi"), d1[~has]]); keep = d1.drop_duplicates(["nt", "year"])
rem = D[~D.dblp_key.isin(keep.dblp_key)]
print(f"rule 1 removes {len(rem)} records; by venue (the record removed): {rem.venue.value_counts().to_dict()}")
kept_other = keep.set_index(["nt", "year"]).venue; xv = sum(1 for r in rem.itertuples() if kept_other.get((r.nt, r.year)) != r.venue)
print(f"  of which kept copy sits in ANOTHER venue (venue count shifts): {xv}")

print("=" * 90, "\nB. REPEATED REFERENCES INSIDE ONE PAPER'S LIST, per source and venue")
def stats(name, R, cid_col, to_key):
    R = R.assign(key=R[cid_col].map(to_key)); R = R.dropna(subset=["key"]); R["venue"] = R.key.map(venue_of); R["nt"] = R.cited_title.map(norm)
    out = []
    for v, g in R.groupby("venue"):
        n = len(g); ids = int(g.duplicated(["key", "cited_id"]).sum())
        t = g[g.nt != ""]; td = int(t.duplicated(["key", "nt", "cited_year"]).sum())
        out.append(dict(source=name, venue=v, rows=n, papers=g.key.nunique(), exact_id_dups=ids, title_year_dups=td, no_title=int((g.nt == "").sum()),
                        id_dup_pct=round(100 * ids / n, 2), title_dup_pct=round(100 * td / max(len(t), 1), 2), no_title_pct=round(100 * (g.nt == "").mean(), 1)))
    return pd.DataFrame(out)
oa = pd.read_parquet("data/clean/oa_refs.parquet"); cr = pd.read_parquet("data/clean/crossref_refs.parquet"); gr = pd.read_parquet("data/clean/grobid_refs.parquet"); s2 = pd.read_parquet("data/clean/s2t_refs.parquet")
dk = lambda x: x.replace("dblp:", "", 1)
tab = pd.concat([stats("openalex", oa, "citing_doi", lambda x: key_of_doi.get(x)), stats("crossref", cr, "citing_doi", dk), stats("grobid", gr, "citing_doi", dk), stats("s2_title", s2, "citing_doi", dk)])
tab.to_csv("data/clean/duplicates_by_source_venue.csv", index=False)
print("(exact_id = same cited id twice in one paper; title_year = same normalised title+year twice, only where a title exists; no_title = rows that cannot be title-checked)")
print(tab.pivot(index="venue", columns="source", values="title_dup_pct").round(2).to_string()); print("-- title+year duplicate %, by venue x source")
print(tab.pivot(index="venue", columns="source", values="id_dup_pct").round(2).to_string()); print("-- exact-id duplicate %")
print(tab.pivot(index="venue", columns="source", values="no_title_pct").to_string()); print("-- % of rows with no title (duplicates there are invisible to the title rule)")
print("totals:", tab.groupby("source")[["rows", "exact_id_dups", "title_year_dups"]].sum().to_dict("index"))
# Crossref: duplicate DOIs and duplicate free-text strings
cr2 = cr.assign(key=cr.citing_doi.map(dk)); c_doi = cr2[~cr2.cited_id.str.startswith("dblp:")]
print(f"crossref refs with a DOI: {len(c_doi)} | duplicate DOI inside a paper: {int(c_doi.duplicated(['key','cited_id']).sum())}")

print("=" * 90, "\nC. THE SAME PAPER IN SEVERAL SOURCES")
def pids(R, to_key): return set(R.citing_doi.map(to_key).dropna())
S = {"openalex": pids(oa, lambda x: key_of_doi.get(x)), "crossref": pids(cr, dk), "grobid": pids(gr, dk), "s2_title": pids(s2, dk)}
for a in S:
    for b in S:
        if a < b: print(f"  papers with references in both {a:9s} and {b:9s}: {len(S[a] & S[b]):6d}   (by venue: {Counter(venue_of[k] for k in S[a] & S[b]).most_common(5)})")
P = pd.read_parquet("data/clean/papers.parquet"); print(f"final papers table: {len(P)} rows, unique keys {P.dblp_key.nunique()}, one source per paper -> {P.source.value_counts().to_dict()}")
# list overlap for papers present in two sources: multiset of cited years (works for sources without titles)
def years(R, to_key):
    R = R.dropna(subset=["cited_year"]); R = R.assign(key=R.citing_doi.map(to_key)).dropna(subset=["key"])
    return {k: Counter(g.astype(int)) for k, g in R.groupby("key").cited_year}


ya, yg, yc = years(oa, lambda x: key_of_doi.get(x)), years(gr, dk), years(cr, dk)
def overlap(A, B):
    out = []
    for k in set(A) & set(B):
        a, b = A[k], B[k]; m = sum(min(a[y], b[y]) for y in a); out.append((venue_of[k], m / max(min(sum(a.values()), sum(b.values())), 1), sum(a.values()) / max(sum(b.values()), 1)))
    return pd.DataFrame(out, columns=["venue", "overlap", "size_ratio_first_over_second"])
for nm, A, B in (("OpenAlex vs GROBID", ya, yg), ("OpenAlex vs Crossref", ya, yc)):
    o = overlap(A, B); print(f"\n  {nm}: {len(o)} papers in both | cited-YEAR multiset overlap (1.0 = same years, in same counts): median {o.overlap.median():.2f}; list-size ratio median {o.size_ratio_first_over_second.median():.2f}")
    print("   by venue (n, median overlap):", {v: (len(g), round(g.overlap.median(), 2)) for v, g in o.groupby("venue")})
# alias DOIs: OpenAlex returned a work whose DOI is not the one we asked for
op = pd.read_parquet("data/clean/oa_papers.parquet"); asked = set(D.doi.dropna()); ret = set(op[op.found].doi); miss = asked - ret; orphan = ret - asked
print(f"\n  OpenAlex DOI lookups: asked {len(asked)}, returned {len(ret)}; asked-but-not-returned {len(miss)}; returned-but-not-asked {len(orphan)} (possible alias DOIs: a DBLP paper whose OpenAlex record carries a different DOI)")

# Crossref repeats that have no DOI and no title: compare the free-text string (needs the raw files)
import json, glob
dupt = tot = 0; per_venue = Counter(); n_venue = Counter()
for f in glob.glob("data/raw/crossref/works_*.json"):
    b = json.load(open(f))
    for doi, rs in zip(b["dois"], b["refs"]):
        v = venue_of.get(key_of_doi.get(doi)); seen = set()
        for x in rs or []:
            u = norm(x.get("unstructured")) 
            if len(u) > 25:
                tot += 1; n_venue[v] += 1
                if u in seen: dupt += 1; per_venue[v] += 1
                seen.add(u)
print(f"  crossref free-text references repeated verbatim inside one paper: {dupt} of {tot} ({100*dupt/max(tot,1):.2f}%) | by venue %:", {v: round(100 * per_venue[v] / n_venue[v], 2) for v in n_venue if n_venue[v]})
# GROBID near-duplicates (same year, titles >= 90% similar) on a sample of 300 papers
from difflib import SequenceMatcher
gg = gr.assign(key=gr.citing_doi.map(dk)); gg["nt"] = gg.cited_title.map(norm); keys = pd.Series(gg.key.unique()).sample(300, random_state=1); near = exact = n = 0
for k, g in gg[gg.key.isin(keys)].groupby("key"):
    r = [(t, y) for t, y in zip(g.nt, g.cited_year) if t]
    for i in range(len(r)):
        for j in range(i + 1, len(r)):
            if r[i][1] == r[j][1]:
                q = 1.0 if r[i][0] == r[j][0] else SequenceMatcher(None, r[i][0], r[j][0]).ratio()
                if q == 1.0: exact += 1
                elif q >= 0.9: near += 1
    n += len(r)
print(f"  GROBID sample of 300 papers ({n} titled refs): exact title+year duplicates {exact}, NEAR duplicates (>=90% similar, same year) {near} -> near-duplicates are {near/max(n,1):.2%} of refs and are NOT removed by the exact rule")

print("=" * 90, "\nD. DUPLICATES LEFT IN THE FINAL TABLES")
C = pd.read_parquet("data/clean/citations.parquet"); C = C.merge(P[["dblp_key", "venue"]], left_on="citing_pid", right_on="dblp_key"); C["nt"] = C.cited_title.map(norm)
t = C[C.nt != ""]; print(f"final refs {len(C)} | repeated cited_id in a paper: {int(C.duplicated(['citing_pid','cited_id']).sum())} | repeated title+year in a paper (titles exist for {len(t)/len(C):.0%}): {int(t.duplicated(['citing_pid','nt','cited_year']).sum())}")
nt_ = C[C.nt == ""]; print(f"  rows with no title (untestable for duplicates): {len(nt_)} ({len(nt_)/len(C):.0%}); by source: {nt_.source.value_counts().to_dict()}")
sig = C.groupby("citing_pid").cited_id.apply(lambda s: hash(tuple(sorted(s)))); dsig = sig[sig.duplicated(keep=False)]
print(f"  papers whose complete reference list is IDENTICAL to another paper's: {len(dsig)} ({dsig.nunique()} distinct lists) -> examples:")
for h in list(dsig.unique())[:5]:
    ks = dsig[dsig == h].index.tolist(); print("    ", [(k, venue_of[k], int(D.set_index('dblp_key').year[k])) for k in ks][:4])
