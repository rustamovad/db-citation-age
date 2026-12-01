"""Parse saved proceedings TOC pages (data/pages) and check them against our DBLP metadata.

IEEE CSDL pages (ICDE): item = <a href=*proceedings-article*>; no DOI on the page -> match by title.
ACM DL pages (SIGMOD, PODS): item = .issue-item with heading type and DOI -> match by DOI, then title.
Outputs (results/venue_counts/):
  toc_items_all.csv        every web item with kind, file, matched? , our key
  toc_vs_ours.csv          per venue-year: web items, web content items, matched, missing, extra
  toc_missing_in_ours.csv  web content items with no match in our data
"""
import re, os, glob, collections
import difflib
import pandas as pd
from bs4 import BeautifulSoup

PAGES = "../data/pages"
OUT = "results/venue_counts"
FRONT_BACK = re.compile(
    r"^(front\s*cover|back\s*cover|title\s*page|half\s*title|copyright|table\s*of\s*contents|contents\b|"
    r"foreword|preface|message\s+from|messages?\s+from|welcome|organizing\s+committee|organization\b|"
    r"program\s+committee|committees?\b|conference\s+organization|reviewers?|external\s+reviewers|"
    r"additional\s+reviewers|sponsors?|supporters?|author\s+index|index\s+of\s+authors|subject\s+index|"
    r"keyword\s+index|publisher'?s?\s+information|cip\s+data|acknowledg|steering\s+committee|"
    r"conference\s+committee|list\s+of\s+(reviewers|authors)|authors?\s+index|proceedings\s+of\s+the|"
    r"\[|breaker\s+page|hub\s+page|menu\b|about\s?cp|frequently\s+asked|the\s+end\s+of\s+indexes|.{0,30}(session\s+list|author\s+index|table\s+of\s+contents)|icde.{0,12}organizers|\d{4}\s+ieee.{0,60}conference\s+on\s+data|proceedings.{0,60}cat\.?\s+no|external\s+review|usb\b|in\s+memoriam|.{0,40}chair'?s?\s+message|general\s+chair|program\s+chair|external\s+referees|referees|session\s+details|front\s+matter|back\s+matter|cover\s+page|blank\s+page|errata)", re.I)
ACM_NONCONTENT = {"section", "toc", "front-matter", "back-matter", "frontmatter", "backmatter", "index", "list-of-authors"}

def norm(t):
    t = re.sub(r"\([^)]*abstract[^)]*\)", "", t or "", flags=re.I)
    return re.sub(r"[^a-z0-9]", "", t.lower())

def items_ieee(soup):
    seen, out = set(), []
    for a in soup.find_all("a", href=re.compile(r"/csdl/proceedings-article/")):
        h = a["href"]
        if h in seen: continue
        seen.add(h)
        t = a.get_text(" ", strip=True)
        blk = a.parent.parent.get_text(" ", strip=True)
        m = re.search(r"pp\.\s*(\d+)", blk)
        by = re.search(r"\bby\s+(.*)$", blk)
        low = t.lower()
        kind = "front_back" if FRONT_BACK.search(t) else (
            "abstract" if "extended abstract" in low else
            "tutorial" if "tutorial" in low else
            "keynote" if "keynote" in low else "paper")
        out.append(dict(title=t, doi=None, start_page=m.group(1) if m else None,
                        authors=by.group(1) if by else "", kind=kind))
    return out

def items_acm(soup):
    out, seen_doi = [], set()
    for it in soup.select(".issue-item"):
        a = it.select_one(".issue-item__title a")
        if not a: continue
        t = a.get_text(" ", strip=True)
        d = re.search(r"(10\.\d{4,}/[^\s?#]+)", a.get("href", ""))
        hd = it.select_one(".issue-heading")
        typ = hd.get_text(strip=True).lower() if hd else ""
        au = "; ".join(x.get_text(strip=True) for x in it.select('ul[aria-label="authors"] li span'))
        pg = re.search(r"Page\s*(\d+)|(\d+)\s*[-–]\s*\d+", " ".join(s.get_text(" ", strip=True) for s in it.select(".issue-item__detail span")))
        if typ in ACM_NONCONTENT or FRONT_BACK.search(t): kind = "front_back"
        else: kind = typ or "paper"
        doi = d.group(1).rstrip(".").lower() if d else None
        if doi and doi in seen_doi: continue
        seen_doi.add(doi)
        out.append(dict(title=t, doi=doi,
                        start_page=(pg.group(1) or pg.group(2)) if pg else None, authors=au, kind=kind))
    return out

def parse_file(f):
    soup = BeautifulSoup(open(f, encoding="utf-8", errors="ignore").read(), "html.parser")
    it = items_ieee(soup)
    return ("ieee", it) if it else ("acm", items_acm(soup))

def main():
    os.makedirs(OUT, exist_ok=True)
    best = {}                       # (venue,year) -> (n_items, file, src, items)
    for f in sorted(glob.glob(f"{PAGES}/*.html")):
        m = re.match(r"(ICDE|SIGMOD|PODS)_(\d{4})(.*)\.html", os.path.basename(f))
        if not m: continue
        v, y, suf = m.group(1), int(m.group(2)), m.group(3)
        src, items = parse_file(f)
        tag = "companion" if "companion" in suf else "main"
        k = (v, y, tag)
        if k not in best or len(items) > best[k][0]:
            best[k] = (len(items), os.path.basename(f), src, items)
    p = pd.read_parquet("../data/clean/dblp_papers.parquet")
    p = p[p.venue.isin(["ICDE", "SIGMOD", "PODS"])].copy()
    p["tn"] = p.title.map(norm)
    p["doi_l"] = p.doi.str.lower()
    by_doi = {r.doi_l: r for r in p[p.doi_l.notna()].itertuples()}
    by_title = collections.defaultdict(list)
    for r in p.itertuples(): by_title[(r.venue, r.tn)].append(r)
    p_by_venue = {v: list(g.itertuples()) for v, g in p.groupby("venue")}
    used = set()
    rows = []
    for (v, y, tag), (n, fn, src, items) in sorted(best.items()):
        for it in items:
            hit = by_doi.get(it["doi"]) if it["doi"] else None
            how = "doi" if hit else None
            if hit is None:
                c = by_title.get((v, norm(it["title"])), [])
                if c:
                    near = [r for r in c if abs(r.year - y) <= 1] or c
                    hit, how = near[0], "title"
                else:
                    nt = norm(it["title"])
                    cand = [r for r in p_by_venue[v] if abs(r.year - y) <= 1 and r.dblp_key not in used]
                    best_r, best_s = None, 0
                    for r in cand:
                        sc = difflib.SequenceMatcher(None, nt, r.tn).ratio()
                        if sc > best_s: best_r, best_s = r, sc
                    if best_r is not None and best_s >= 0.88:
                        hit, how = best_r, "fuzzy"
                if hit is not None: used.add(hit.dblp_key)
            rows.append(dict(venue=v, year=y, volume=tag, file=fn, source=src, **it,
                             matched=hit is not None, how=how,
                             our_key=hit.dblp_key if hit else None, our_year=hit.year if hit else None))
    d = pd.DataFrame(rows)
    d.to_csv(f"{OUT}/toc_items_all.csv", index=False)
    c = d[d.kind != "front_back"]
    g = d.groupby(["venue", "year", "volume", "file", "source"]).agg(web_entries=("title", "size"),
        front_back=("kind", lambda s: (s == "front_back").sum())).reset_index()
    cc = c.groupby(["venue", "year", "volume"]).agg(web_content=("title", "size"), matched=("matched", "sum")).reset_index()
    g = g.merge(cc, how="left")
    g["missing_in_ours"] = g.web_content - g.matched
    ours = p.groupby(["venue", "year"]).size().rename("ours_all").reset_index()
    g = g.merge(ours, how="left")
    tr = pd.read_parquet("../data/clean/dblp_tracks.parquet")
    p = p.merge(tr[["dblp_key", "track"]], on="dblp_key", how="left")
    hit_keys = set(d.our_key.dropna())
    p["on_web"] = p.dblp_key.isin(hit_keys)
    ex = p.groupby(["venue", "year"]).agg(ours_main=("track", lambda s: (s == "main").sum()),
        ours_not_on_web=("on_web", lambda s: (~s).sum())).reset_index()
    g = g.merge(ex, how="left")
    p[~p.on_web & p.year.isin(g.year)].to_csv(f"{OUT}/ours_not_on_web.csv", index=False)
    g.to_csv(f"{OUT}/toc_vs_ours.csv", index=False)
    c[~c.matched].to_csv(f"{OUT}/toc_missing_in_ours.csv", index=False)
    return d, g

if __name__ == "__main__":
    d, g = main()
    pd.set_option("display.width", 200, "display.max_rows", 300)
    print(g.drop(columns=["file"]).to_string(index=False))
