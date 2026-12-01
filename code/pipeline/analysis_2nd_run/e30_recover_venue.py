"""E30: recover missing publication-venue metadata of cited works from bibliographic identifiers. Run from project root: python 2nd_run_of_improving/src/e30_recover_venue.py [A|B|C|build]
Universe: every distinct cited_id in data/clean/citations.parquet whose cited_venue is empty (about 143k of 390k).
 A  OpenAlex record ids (W...): fetch primary_location / locations -> source name, type, DOI, publisher
 B  DOIs (own DOI ids, plus DOIs found in A that gave no venue): OpenAlex doi filter, then Crossref container-title for those still empty
 C  records with only a parsed title+year (GROBID / Crossref unstructured / agent): OpenAlex title search, accepted only on exact normalised title and year within 1
 build  merge everything into data/clean/citations_recovered.parquet (original columns untouched + cited_venue_filled, venue_method, cited_doi_found, cited_type)
All stages are resumable (caches in 2nd_run_of_improving/data/venue_recovery/)."""
import sys, re, json, time, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests
sys.path.insert(0, "src"); import openalex as oa
D = Path("2nd_run_of_improving/data/venue_recovery"); D.mkdir(exist_ok=True, parents=True)
UA = {"User-Agent": "citation-venue-recovery/1.0"}
def oaget(path, params=None, retries=8):
    """thread-safe replacement for openalex._get (no shared session; gzip only)"""
    params = dict(params or {})
    if oa.API_KEY: params["api_key"] = oa.API_KEY
    for a in range(retries):
        try: r = requests.get(oa.BASE + path, params=params, timeout=60, headers={"Accept-Encoding": "gzip", **UA})
        except requests.RequestException: time.sleep(2 ** a); continue
        if r.status_code == 429 and "rate limit" not in r.text.lower() and "budget" in r.text.lower(): raise oa.BudgetExhausted(r.text[:200])
        if r.status_code in (429, 500, 502, 503, 504): time.sleep(2 ** a); continue
        if r.status_code == 404: return None
        r.raise_for_status(); return r.json()
    raise RuntimeError("OpenAlex failed " + path)
def load(n): p = D / n; return json.loads(p.read_text()) if p.exists() else {}
def dump(n, o): (D / n).write_text(json.dumps(o))
C = pd.read_parquet("data/clean/citations.parquet", columns=["cited_id", "cited_title", "cited_year", "cited_venue", "aoc", "source"])
C["miss"] = C.cited_venue.isna() | (C.cited_venue.astype(str).str.strip() == "")
U = C[C.miss].groupby("cited_id").agg(title=("cited_title", "first"), year=("cited_year", "first"), old=("aoc", lambda s: (s >= 10).any()), source=("source", "first")).reset_index()
isoa = U.cited_id.str.startswith("https://openalex.org/W"); isdoi = U.cited_id.str.startswith("10.")
normt = lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip() if isinstance(t, str) else ""
def summarise(w):
    pl = w.get("primary_location") or {}; s = pl.get("source") or {}
    alts = [(l.get("source") or {}) for l in w.get("locations", []) if (l.get("source") or {}).get("display_name")]
    if not s.get("display_name") and alts: s = alts[0]
    return dict(venue=s.get("display_name"), vtype=s.get("type"), issn=s.get("issn_l"), host=s.get("host_organization_name"), type=w.get("type"), doi=(w.get("doi") or "").replace("https://doi.org/", "").lower() or None, year=w.get("publication_year"))

def stageA():
    cache = load("A_oa.json"); todo = [i for i in U[isoa].cited_id if i not in cache]; print("A todo", len(todo), flush=True)
    def job(part):
        j = oaget("/works", {"filter": "openalex_id:" + "|".join(i.rsplit("/", 1)[-1] for i in part), "per-page": 100, "select": "id,doi,type,primary_location,locations,publication_year"})
        got = {w["id"]: w for w in (j or {}).get("results", [])}
        return {i: summarise(got[i]) if i in got else None for i in part}
    parts = [todo[k:k + 100] for k in range(0, len(todo), 100)]
    with ThreadPoolExecutor(6) as ex:
        for n, r in enumerate(ex.map(job, parts)):
            cache.update(r)
            if n % 20 == 0: dump("A_oa.json", cache); print("A", n, len(parts), flush=True)
    dump("A_oa.json", cache)

def stageB():
    A = load("A_oa.json"); dois = set(U[isdoi].cited_id.str.lower()) | {v["doi"] for v in A.values() if v and v["doi"] and not v["venue"]}
    cache = load("B_doi.json"); todo = sorted(d for d in dois if d not in cache); print("B todo", len(todo), flush=True)
    def oa_job(part):
        out = {}
        j = oaget("/works", {"filter": "doi:" + "|".join("https://doi.org/" + d for d in part), "per-page": 100, "select": "id,doi,type,primary_location,locations,publication_year"})
        for w in (j or {}).get("results", []): s = summarise(w); out[s["doi"]] = dict(s, method="openalex_doi")
        return {d: out.get(d) for d in part}
    parts = [todo[k:k + 50] for k in range(0, len(todo), 50)]
    with ThreadPoolExecutor(6) as ex:
        for n, r in enumerate(ex.map(oa_job, parts)):
            cache.update(r)
            if n % 20 == 0: dump("B_doi.json", cache); print("B-oa", n, len(parts), flush=True)
    dump("B_doi.json", cache)
    # Crossref for DOIs still without a venue
    need = [d for d in dois if not (cache.get(d) or {}).get("venue")]; cr = load("B_crossref.json"); need = [d for d in need if d not in cr]; print("B crossref todo", len(need), flush=True)
    def cr_job(part):
        for a in range(6):
            r = requests.get("https://api.crossref.org/works", params={"filter": ",".join("doi:" + d for d in part), "rows": 100, "select": "DOI,container-title,short-container-title,publisher,type,ISSN,event"}, headers={"Accept-Encoding": "gzip", **UA}, timeout=60)
            if r.status_code == 200: break
            time.sleep(2 ** a)
        else: return {}
        out = {}
        for w in r.json()["message"]["items"]:
            ct = (w.get("container-title") or [None])[0] or (w.get("event") or {}).get("name") or None; out[w["DOI"].lower()] = dict(venue=ct, type=w.get("type"), publisher=w.get("publisher"), method="crossref_doi")
        return {d: out.get(d, {"venue": None}) for d in part}
    parts = [need[k:k + 50] for k in range(0, len(need), 50)]
    with ThreadPoolExecutor(4) as ex:
        for n, r in enumerate(ex.map(cr_job, parts)):
            cr.update(r)
            if n % 20 == 0: dump("B_crossref.json", cr); print("B-cr", n, len(parts), flush=True)
    dump("B_crossref.json", cr)

def stageC():
    """title + year -> Crossref (free): query.title, accept only an exact normalised title match with year within 1. Raw reference strings ('[AB95] ... pages 1-10') are skipped (stage D)."""
    R = U[~isoa & ~isdoi & U.title.notna() & U.year.notna()].copy(); R = R[R.title.str.len().between(15, 250)]
    R = R[~R.title.str.match(r"^\[|^\(?\d+\)?\.?\s") & ~R.title.str.contains(r"\bpp?\.? ?\d+|pages \d+", regex=True)]
    R = R.sort_values("old", ascending=False); cache = load("C_title.json"); Eh = load("E_dblp.json"); todo = R[~R.cited_id.isin(cache) & ~R.cited_id.isin(Eh)]; print("C todo", len(todo), "of", len(R), flush=True)
    def job(row):
        t, y = row.title, int(row.year)
        for a in range(5):
            try:
                r = requests.get("https://api.crossref.org/works", params={"query.title": t[:250], "rows": 3, "select": "DOI,title,container-title,issued,type,publisher,event", "filter": f"from-pub-date:{y-1},until-pub-date:{y+1}"}, headers={"Accept-Encoding": "gzip", **UA}, timeout=60)
            except requests.RequestException: time.sleep(2 ** a); continue
            if r.status_code == 200: break
            if r.status_code in (429, 500, 502, 503, 504): time.sleep(5 * 2 ** a); continue
            return row.cited_id, "ERR"
        else: return row.cited_id, "ERR"
        for w in r.json()["message"]["items"]:
            if normt((w.get("title") or [""])[0]) == normt(t):
                ct = (w.get("container-title") or [None])[0] or (w.get("event") or {}).get("name")
                return row.cited_id, dict(venue=ct, type=w.get("type"), doi=w["DOI"].lower(), method="crossref_title")
        return row.cited_id, None
    rows = list(todo.itertuples()); done = 0
    with ThreadPoolExecutor(3) as ex:
        for cid, r in ex.map(job, rows):
            if r != "ERR": cache[cid] = r
            done += 1
            if done % 500 == 0: dump("C_title.json", cache); print("C", done, len(rows), flush=True)
    dump("C_title.json", cache)

CANON = {"conf/sigmod/": "ACM SIGMOD International Conference on Management of Data", "journals/pacmmod/": "Proceedings of the ACM on Management of Data (SIGMOD)", "conf/vldb/": "VLDB International Conference on Very Large Data Bases",
         "journals/pvldb/": "Proceedings of the VLDB Endowment", "conf/icde/": "IEEE International Conference on Data Engineering (ICDE)", "conf/edbt/": "International Conference on Extending Database Technology",
         "conf/cidr/": "Conference on Innovative Data Systems Research", "conf/pods/": "ACM Symposium on Principles of Database Systems", "conf/icdt/": "International Conference on Database Theory",
         "journals/tods/": "ACM Transactions on Database Systems", "journals/vldb/": "The VLDB Journal"}
def dblp_match(R):
    """R: frame with cited_id, title, year. returns {cited_id: dict(venue, method, dblp_key, ambiguous)}"""
    import gzip; from lxml import etree
    R = R.copy(); R["k"] = R.title.map(normt); R = R[(R.k.str.len() >= 25) & (R.k.str.split().str.len() >= 4)]
    want = {}; [want.setdefault(k, []).append(i) for k, i in zip(R.k, R.cited_id)]; print("DBLP titles wanted", len(want), flush=True)
    yr = dict(zip(R.cited_id, R.year)); idx = {}; n = 0
    ctx = etree.iterparse(gzip.open("data/raw/dblp.xml.gz"), events=("end",), tag=("article", "inproceedings", "incollection", "book", "phdthesis", "mastersthesis"), load_dtd=True, resolve_entities=True, huge_tree=True)
    for _, el in ctx:
        n += 1; t = el.find("title")
        if t is not None:
            k = normt("".join(t.itertext()))
            if k in want:
                key = el.get("key", ""); v = next((c for p_, c in CANON.items() if key.startswith(p_)), None) or el.findtext("booktitle") or el.findtext("journal") or el.findtext("school")
                try: y = int(el.findtext("year") or 0)
                except ValueError: y = 0
                if v: idx.setdefault(k, []).append((y, v, key))
        el.clear()
        while el.getprevious() is not None: del el.getparent()[0]
        if n % 2000000 == 0: print("parsed", n, "matched titles", len(idx), flush=True)
    out = {}
    for k, ids in want.items():
        for i in ids:
            hits = [h for h in idx.get(k, []) if abs(h[0] - yr[i]) <= 1]
            if hits:
                vs = pd.Series([h[1] for h in hits]).value_counts(); out[i] = dict(venue=vs.index[0], method="dblp_title", dblp_key=[h[2] for h in hits if h[1] == vs.index[0]][0], ambiguous=bool(len(vs) > 1))
    return out

def stageE():
    """local DBLP dump: exact normalised title (>= 4 words and >= 25 characters) and year within 1 -> venue (booktitle or journal)."""
    out = dblp_match(U[U.title.notna() & U.year.notna()][["cited_id", "title", "year"]]); dump("E_dblp.json", out); print("E recovered", len(out), "of", len(U))

def stageF():
    """DBLP title match for ALL cited records with a title (not only the missing ones): gives a second venue field (cited_venue_dblp) to check and normalise the original venue strings."""
    out = dblp_match(C.drop_duplicates("cited_id").rename(columns={"cited_title": "title", "cited_year": "year"}).dropna(subset=["title", "year"])[["cited_id", "title", "year"]]); dump("F_dblp_all.json", out); print("F matched", len(out))

def stageV():
    """validation: records that already have a venue; does the DBLP-title route reproduce it? (compares category and nine-venue label)"""
    import catdefs as K
    S = C[~C.miss & C.cited_title.notna() & C.cited_year.notna() & ~C.cited_id.str.startswith("10.") & ~C.cited_id.str.startswith("https://openalex")].drop_duplicates("cited_id")
    S = S.sample(min(6000, len(S)), random_state=5).rename(columns={"cited_title": "title", "cited_year": "year"})
    out = dblp_match(S[["cited_id", "title", "year"]]); rows = []
    ov = dict(zip(S.cited_id, S.cited_venue))
    for i, r in out.items(): rows.append(dict(cited_id=i, original=ov[i], dblp=r["venue"], cat_o=K.cat(ov[i]), cat_d=K.cat(r["venue"]), v9_o=K.venue9(ov[i]), v9_d=K.venue9(r["venue"])))
    V = pd.DataFrame(rows); V.to_csv(D / "validation_dblp_vs_original.csv", index=False)
    print("sampled", len(S), "matched", len(V), "same category", (V.cat_o == V.cat_d).mean().round(3), "same nine-venue label (when either)", (V.v9_o.fillna("-") == V.v9_d.fillna("-"))[(V.v9_o.notna()) | (V.v9_d.notna())].mean().round(3))

FRAG = re.compile(r"(proceedings of[^.;]{5,120}|(?:[A-Z][\w&'-]*\s){1,8}(?:Conference|Symposium|Workshop|Journal|Transactions|Letters|Review|Magazine)(?:\s(?:on|of|in|for)\s[\w&',\s-]{3,60})?|arxiv[^.;]{0,30}|\b(?:VLDB|SIGMOD|PODS|ICDE|EDBT|ICDT|CIDR|TODS|KDD|WWW|SIGIR|STOC|FOCS|SODA|ICML|NeurIPS|NIPS|AAAI|IJCAI|ICLR|OSDI|SOSP|NSDI)\b)", re.I)
def from_string(t):
    """stage D: venue-like fragment inside a reference string / title; only used when no identifier route worked. Lower reliability, flagged in venue_method."""
    if not isinstance(t, str): return None
    m = FRAG.search(t)
    return m.group(0).strip(" ,.;") if m else None

def build():
    U_title = dict(zip(U.cited_id, U.title))
    A, B, X, T, E = load("A_oa.json"), load("B_doi.json"), load("B_crossref.json"), load("C_title.json"), load("E_dblp.json")
    rec = {}
    def pick(d, method):
        return (d["venue"], method, d.get("vtype"), d.get("type"), d.get("doi")) if d and d.get("venue") else None
    for cid in U.cited_id:
        r = None; doi = None
        if cid in A and A[cid]:
            doi = A[cid].get("doi"); r = pick(A[cid], "openalex_id")
            if not r and doi: r = pick(B.get(doi), "openalex_doi") or pick(X.get(doi), "crossref_doi")
        elif cid.startswith("10."):
            doi = cid.lower(); r = pick(B.get(doi), "openalex_doi") or pick(X.get(doi), "crossref_doi")
        elif cid in T and T[cid]: r = pick(T[cid], "crossref_title")
        if not r and cid in E: r = pick(E[cid], "dblp_title")
        if not r:
            frag = from_string(U_title.get(cid))
            if frag: r = (frag, "reference_string", None, None, None)
        if r: rec[cid] = r
    R = pd.DataFrame([(k, *v) for k, v in rec.items()], columns=["cited_id", "venue_recovered", "venue_method", "venue_source_type", "cited_type", "cited_doi_found"])
    R.to_parquet(D / "venue_recovered_by_id.parquet")
    full = pd.read_parquet("data/clean/citations.parquet"); full = full.merge(R, on="cited_id", how="left")
    ok = full.cited_venue.notna() & (full.cited_venue.astype(str).str.strip() != "")
    full["cited_venue_filled"] = np.where(ok, full.cited_venue, full.venue_recovered); full["venue_method"] = np.where(ok, "original", full.venue_method)
    import catdefs as K
    F = load("F_dblp_all.json"); full["cited_venue_dblp"] = full.cited_id.map(lambda i: (F.get(i) or {}).get("venue"))
    best = full.cited_venue_filled.copy(); meth = full.venue_method.copy()
    bad = best.map(lambda v: K.venue9(v) is None and K.cat(v) in ("Other", "Unknown")) & full.cited_venue_dblp.notna()
    best[bad] = full.cited_venue_dblp[bad]; meth[bad] = np.where(ok[bad], "dblp_override", meth[bad])
    nine = best.map(K.venue9).isna() & full.cited_venue_dblp.map(K.venue9).notna()   # DBLP says it is one of the nine venues, the original string does not
    best[nine] = full.cited_venue_dblp[nine]; meth[nine] = "dblp_override_nine"
    full["cited_venue_best"] = best; full["venue_method_best"] = meth
    full.to_parquet("data/clean/citations_recovered.parquet")
    print("best known", full.cited_venue_best.notna().mean().round(3)); print(full.venue_method_best.value_counts(dropna=False))
    print("rows", len(full), "venue known before", ok.mean().round(3), "after", full.cited_venue_filled.notna().mean().round(3)); print(full.venue_method.value_counts(dropna=False))
if __name__ == "__main__":
    {"A": stageA, "B": stageB, "C": stageC, "E": stageE, "V": stageV, "F": stageF, "build": build}[sys.argv[1]]()
