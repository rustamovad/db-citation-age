"""Invariant checks for the final tables, grouped by the BUG CLASS each one guards against (see notes/BUGS_AND_CHECKS.md).
Usage: python src/audit_checks.py     -> prints PASS / WARN / FAIL per check, exit code 1 if any FAIL."""
import glob, os, re, sys
import numpy as np, pandas as pd

res = []
def chk(cls, name, ok, detail="", warn=False):
    res.append(("PASS" if ok else ("WARN" if warn else "FAIL"), cls, name, detail))

P = pd.read_parquet("data/clean/papers.parquet"); C = pd.read_parquet("data/clean/citations.parquet")
D = pd.read_parquet("data/clean/dblp_papers.parquet")
dd = D.drop_duplicates("dblp_key")

# --- class 1: output overwritten / wrong schema (variable-name clash: citations table lost its columns)
chk("schema", "citations columns", {"citing_pid", "cited_id", "cited_year", "aoc", "citing_year", "source"} <= set(C.columns), str(list(C.columns)))
chk("schema", "papers columns", {"dblp_key", "venue", "year", "source", "n_refs", "incomplete", "refs_s2_ratio", "doi"} <= set(P.columns), str(list(P.columns)))
for f, cols in (("oa_refs", {"citing_doi", "cited_year"}), ("crossref_refs", {"citing_doi", "cited_year"}), ("grobid_refs", {"citing_doi", "cited_year"}), ("s2t_refs", {"citing_doi", "cited_year"})):
    t = pd.read_parquet(f"data/clean/{f}.parquet", columns=list(cols)); chk("schema", f"{f} non-empty with expected columns", len(t) > 0 and cols <= set(t.columns))

# --- class 2: keys / joins / uniqueness
chk("keys", "papers.dblp_key unique", P.dblp_key.is_unique)
chk("keys", "every citation's citing_pid is in papers", C.citing_pid.isin(P.dblp_key).all(), f"orphans={(~C.citing_pid.isin(P.dblp_key)).sum()}")
chk("keys", "every paper has >= 5 citations (rule 2)", (C.groupby("citing_pid").size().reindex(P.dblp_key).fillna(0) >= 5).all())
chk("keys", "no duplicate (citing, cited_id) pair", not C.duplicated(["citing_pid", "cited_id"]).any(), f"dups={C.duplicated(['citing_pid','cited_id']).sum()}")
chk("keys", "papers.n_refs equals number of citation rows", (C.groupby("citing_pid").size().reindex(P.dblp_key).values == P.n_refs.values).all())

# --- class 3: ages and years
chk("years", "aoc = citing_year - cited_year", (C.aoc == C.citing_year - C.cited_year).all())
chk("years", "0 <= aoc <= 100", C.aoc.between(0, 100).all())
chk("years", "citing_year equals DBLP year of the paper", (C.merge(P[["dblp_key", "year"]], left_on="citing_pid", right_on="dblp_key").eval("citing_year == year")).all())
chk("years", "years within 1990-2025", P.year.between(1990, 2025).all())
chk("years", "cited_year plausible (>= 1800, <= 2026)", C.cited_year.between(1800, 2026).all(), f"min={C.cited_year.min()} max={C.cited_year.max()}")

# --- class 4: stale derived columns
r = (P.n_refs_returned / P.doi.str.lower().map(pd.read_parquet("data/clean/s2_counts.parquet").set_index("doi").s2_refcount.pipe(lambda s: s[~s.index.duplicated()]))).where(lambda x: P.doi.notna())
cnt = P.doi.str.lower().map(pd.read_parquet("data/clean/s2_counts.parquet").drop_duplicates("doi").set_index("doi").s2_refcount)
exp = (P.n_refs_returned / cnt).where(cnt >= 10)
chk("stale", "incomplete flag recomputes from stored list vs S2 count", ((exp < 0.6).fillna(False) == P.incomplete.fillna(False)).all(), f"flagged={int(P.incomplete.sum())}")
cov = pd.read_parquet("data/clean/coverage.parquet"); tr = pd.read_parquet("data/clean/dblp_tracks.parquet"); n_main = int((dd.merge(tr, on="dblp_key", how="left").track.fillna("main") == "main").sum())
chk("stale", "coverage.parquet covers all main-track DBLP papers", int(cov.n.sum()) == n_main, f"{int(cov.n.sum())} vs {n_main}")
ts = lambda f: os.path.getmtime(f)
inputs = [ts(f) for f in glob.glob("data/clean/*_papers.parquet") + glob.glob("data/clean/*_refs.parquet") + ["data/clean/s2_counts.parquet"]]
chk("stale", "final tables newer than every source table", min(ts("data/clean/papers.parquet"), ts("data/clean/citations.parquet")) >= max(inputs), "re-run src/clean.py if this fails")
chk("stale", "figures newer than coverage.parquet", ts("figures/f00_coverage.png") >= ts("data/clean/coverage.parquet") - 5, "re-run src/figures/*.py", warn=True)

# --- class 5: count vs list (using a count as a proxy for the list)
for name, key in (("oa", "oa"), ("crossref", "crossref"), ("grobid", "grobid")):
    sp = pd.read_parquet(f"data/clean/{name}_papers.parquet"); sr = pd.read_parquet(f"data/clean/{name}_refs.parquet", columns=["citing_doi"])
    n = sr.groupby("citing_doi").size(); s = sp.drop_duplicates("doi").set_index("doi").n_refs_returned.fillna(0)
    m = s[s > 0]; ok = (n.reindex(m.index).fillna(0) == m).mean()
    chk("count-vs-list", f"{name}: n_refs_returned equals number of reference rows", ok > 0.999, f"{ok:.4f} of papers", warn=True)

# --- class 6: silent drops
ref_oa = pd.read_parquet("data/clean/oa_refs.parquet", columns=["cited_fetched", "cited_year"])
chk("silent-drop", "OpenAlex cited works not fetched (<= 6%)", (~ref_oa.cited_fetched).mean() <= 0.06, f"{(~ref_oa.cited_fetched).mean():.3%}; no year {ref_oa.cited_year.isna().mean():.3%}", warn=True)
d_doi = dd.dropna(subset=["doi"]).assign(d=lambda x: x.doi.str.lower()); multi = d_doi.groupby("d").dblp_key.nunique(); chk("silent-drop", "DOIs shared by several DBLP keys (only first key gets OpenAlex data)", (multi > 1).sum() == 0, f"{int((multi>1).sum())} DOIs, {int(multi[multi>1].sum())} keys", warn=True)
fn = dd.dblp_key.str.replace("/", "_"); chk("silent-drop", "TEI/PDF filenames unique per DBLP key", fn.is_unique, f"collisions={int(fn.duplicated().sum())}")
chk("silent-drop", "usable share of DBLP papers >= 80%", len(P) / len(dd) >= 0.80, f"{len(P)}/{len(dd)} = {len(P)/len(dd):.3f}", warn=True)

# --- class 7: case / identifiers
chk("ids", "DOIs in papers are lower-case", (P.doi.dropna() == P.doi.dropna().str.lower()).all(), f"mixed={int((P.doi.dropna() != P.doi.dropna().str.lower()).sum())}", warn=True)
chk("ids", "source values known", set(P.source) <= {"oa", "grobid", "crossref", "s2t", "oa_title"}, str(P.source.unique()))

# --- class 8: NaN-unsafe string code (lower()/re on possible NaN)
bad = []
for f in glob.glob("src/*.py"):
    for i, line in enumerate(open(f), 1):
        if re.search(r"\(\s*\w+\s+or\s+\"\"\s*\)\.lower\(\)", line): bad.append(f"{f}:{i}")
chk("nan-string", "no `(x or \"\").lower()` patterns (fail on float NaN)", not bad, ", ".join(bad))


# --- class 8: rules added after the first audit (deterministic duplicates, identical lists, PACMMOD split)
norm_t = lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip() if isinstance(t, str) else ""
chk("dup-rule", "no two final papers share title + year", not P.assign(t=P.title.map(norm_t)).duplicated(["t", "year"]).any(), f"groups={int(P.assign(t=P.title.map(norm_t)).duplicated(['t','year']).sum())}")
sig = C.groupby("citing_pid").cited_id.agg(lambda x: hash(tuple(sorted(set(x)))))
shared = P[P.dblp_key.isin(sig[sig.duplicated(keep=False)].index)].assign(sig=lambda x: x.dblp_key.map(sig), t=lambda x: x.title.map(norm_t))
bad = shared.groupby("sig").t.nunique().gt(1).sum()   # same list under DIFFERENT titles = conflation; same title = journal version of a conference paper (legitimate)
chk("dup-rule", "no two papers with different titles have an identical reference list", bad == 0, f"conflated groups={int(bad)}; same-title pairs (journal + conference version) kept={int(len(shared))}")
pm = pd.read_csv("data/clean/pacmmod_issues.csv"); pm_pods = set(pm[[(int(v), int(n)) in {(2, 2), (2, 5), (3, 2), (3, 5), (4, 2)} for v, n in zip(pm.vol, pm.num)]].key)
x = dd[dd.dblp_key.str.startswith("journals/pacmmod/")]
chk("dup-rule", "PACMMOD PODS issues labelled PODS, other issues SIGMOD", ((x.venue == "PODS") == x.dblp_key.isin(pm_pods)).all(), f"PODS={int((x.venue=='PODS').sum())}")

fails = [r for r in res if r[0] == "FAIL"]
for s, c, n, d in res: print(f"{s:4s} [{c}] {n}" + (f"  -> {d}" if d else ""))
print(f"\n{sum(r[0]=='PASS' for r in res)} pass, {sum(r[0]=='WARN' for r in res)} warn, {len(fails)} fail")
sys.exit(1 if fails else 0)
