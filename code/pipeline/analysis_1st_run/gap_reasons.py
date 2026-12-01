"""Classify every site item that has no match in our data: why is it not covered?"""
import pandas as pd, re, difflib
R = "results/venue_counts/"
norm = lambda t: re.sub(r"[^a-z0-9]", "", re.sub(r"\([^)]*abstract[^)]*\)", "", str(t or ""), flags=re.I).lower())
src = []
def add(f, venue=None, yearcap=2025, kindcol="kind"):
    d = pd.read_csv(R + f); d["title"] = d.title.fillna("")
    if venue and "venue" not in d: d["venue"] = venue
    d = d[(d.year <= yearcap) & ~d.matched]
    if kindcol not in d: d[kindcol] = ""
    d["list"] = f.replace("_site_vs_ours.csv", "").replace(".csv", "")
    src.append(d[["venue", "year", "title", "kind", "list"]])
for f, v in [("pvldb_site_vs_ours.csv", "VLDB"), ("vldb_old_site_vs_ours.csv", "VLDB"), ("icdt_site_vs_ours.csv", "ICDT"),
             ("edbt_site_vs_ours.csv", "EDBT"), ("cidr_site_vs_ours.csv", "CIDR")]: add(f, v)
t = pd.read_csv(R + "toc_items_all.csv"); t["title"] = t.title.fillna("")
t = t[(~t.matched) & (t.kind != "front_back")].assign(list="saved page"); src.append(t[["venue", "year", "title", "kind", "list"]])
cr = pd.read_csv(R + "crossref_items_all.csv"); cr["title"] = cr.title.fillna("")
cr = cr[cr.venue.isin(["TODS", "VLDB Journal"]) & ~(cr.by_doi | cr.by_title) & (cr.year <= 2025)]
cr = cr.assign(kind=cr.type, list="crossref"); src.append(cr[["venue", "year", "title", "kind", "list"]])
g = pd.concat(src, ignore_index=True)
g = g[g.title != ""].copy()
FRONT = re.compile(r"^(front\s*matter|letter\s+from|preface|foreword|proceedings\b|.{0,25}(committee|index|table of contents|organi[sz]ers)|editor|erratum|errata|corrigendum|book\s+review|obituary|in\s+memoriam|message|welcome|menu|sponsors?|reviewers?|call\s+for|introduction\s+to\s+(the\s+)?special)", re.I)
NONRES = re.compile(r"\b(panel|tutorial|keynote|invited|talk|demo|demonstration|abstract|poster|gong|award|session|plenary|workshop|lecture|perspective|exhibit)\b", re.I)
al = pd.read_parquet("../data/clean/dblp_papers.parquet"); al["tn"] = al.title.map(norm)
byt = {}
for r in al.itertuples(): byt.setdefault(r.tn, []).append(r)
def elsewhere(t):
    n = norm(t)
    if n in byt: r = byt[n][0]; return f"{r.venue} {r.year} (exact title)"
    if len(n) < 15: return ""
    best, bs = None, 0
    for r in al.itertuples():
        if abs(len(r.tn) - len(n)) > 0.15 * len(n): continue
        s = difflib.SequenceMatcher(None, n, r.tn).ratio()
        if s > bs: best, bs = r, s
    return f"{best.venue} {best.year} (similar title {bs:.2f})" if best is not None and bs >= 0.85 else ""
rs = []
for r in g.itertuples():
    k = str(r.kind).lower()
    if FRONT.search(r.title) or k in ("front_back", "editorial", "other") and FRONT.search(r.title): why = "front/back matter"
    elif NONRES.search(r.title) or k in ("keynote", "panel", "tutorial", "invited", "invited-talk", "demo", "abstract", "industrial", "demonstration"): why = "non-research item (panel/tutorial/keynote/demo/abstract)"
    else: why = ""
    e = "" if why else elsewhere(r.title)
    if not why: why = "in our data under another venue/year" if e else "NOT in our data (check)"
    rs.append((why, e))
g["reason"], g["found_as"] = zip(*rs)
g.to_csv(R + "gap_reasons_all.csv", index=False)
print(g.groupby(["venue", "reason"]).size().unstack(fill_value=0))
print(g.reason.value_counts())
