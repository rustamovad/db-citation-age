"""Match a first-party item list (title[,doi]) to our DBLP data for one venue; DOI first, title, then fuzzy."""
import re, difflib, pandas as pd
norm = lambda t: re.sub(r"[^a-z0-9]", "", re.sub(r"\([^)]*abstract[^)]*\)", "", str(t or ""), flags=re.I).lower())
def match(items, venue, year_col="year", tol=1):
    p = pd.read_parquet("../data/clean/dblp_papers.parquet"); p = p[p.venue == venue].copy()
    p["tn"] = p.title.map(norm); p["doi_l"] = p.doi.str.lower()
    by_t = {}; 
    for r in p.itertuples(): by_t.setdefault(r.tn, []).append(r)
    used, res = set(), []
    for it in items.itertuples():
        hit, how = None, None
        d = str(getattr(it, "doi", "") or "").lower()
        if d and d != "nan":
            c = p[p.doi_l == d]
            if len(c): hit, how = next(c.itertuples()), "doi"
        if hit is None:
            c = [r for r in by_t.get(norm(it.title), []) if r.dblp_key not in used] or by_t.get(norm(it.title), [])
            if c: hit, how = min(c, key=lambda r: abs(r.year - getattr(it, year_col))), "title"
        if hit is None:
            nt = norm(it.title)
            if len(nt) > 12:
                best, bs = None, 0
                for r in p.itertuples():
                    if r.dblp_key in used or abs(r.year - getattr(it, year_col)) > tol: continue
                    if abs(len(r.tn) - len(nt)) > 0.2 * len(nt): continue
                    sc = difflib.SequenceMatcher(None, nt, r.tn).ratio()
                    if sc > bs: best, bs = r, sc
                if best is not None and bs >= 0.88: hit, how = best, "fuzzy"
        if hit is not None: used.add(hit.dblp_key)
        res.append((hit.dblp_key if hit else None, hit.year if hit else None, how))
    items = items.copy()
    items["our_key"], items["our_year"], items["how"] = zip(*res) if res else ([], [], [])
    items["matched"] = items.our_key.notna()
    return items
