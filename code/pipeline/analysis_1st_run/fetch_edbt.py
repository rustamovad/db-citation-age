"""Publisher-side list of EDBT proceedings items 1990-2025 (rerunnable; caches raw responses in data/venue_sites/edbt/).
Sources: OpenProceedings TOC pages https://openproceedings.org/html/pages/YYYY_edbt.html (2013-2025; the /YYYY/conf/edbt/ index returns 403, not attempted again),
Crossref REST API (Springer LNCS 1990-2006 by ISBN; ACM ICPS 2008-2012 by container title). No DBLP, no e-mail in requests.
Run from project root: python3 1st_run_of_improving/src/fetch_edbt.py   (or from inside 1st_run_of_improving)"""
import os, re, json, time, csv, html, urllib.parse
import requests
from bs4 import BeautifulSoup

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CACHE = os.path.join(BASE, "data/venue_sites/edbt")
OUT = os.path.join(BASE, "results/venue_counts/site_lists/EDBT_site_items.csv")
os.makedirs(CACHE, exist_ok=True); os.makedirs(os.path.dirname(OUT), exist_ok=True)
S = requests.Session(); S.headers["User-Agent"] = "CitationAmnesia-research (academic replication study)"
YMIN, YMAX = 1990, 2025
UNREACHABLE = {}

def get(url, cache, wait, params=None):
    p = os.path.join(CACHE, cache)
    if os.path.exists(p):
        return open(p, encoding="utf-8").read()
    time.sleep(wait)
    r = S.get(url, params=params, timeout=60)
    if r.status_code != 200:
        UNREACHABLE[url] = r.status_code; return None
    open(p, "w", encoding="utf-8").write(r.text); return r.text

FRONT = re.compile(r"^(front matter|back matter|preface|foreword|author index|index|table of contents|title pages?|organization|committees?|sponsors?|cover|prefaces?|message from.*|erratum.*|errata.*)\b", re.I)
def kind_from_title(t):
    if FRONT.search(t.strip()): return "front_back"
    if re.search(r"\b(keynote)\b", t, re.I): return "keynote"
    if re.search(r"\btutorial\b", t, re.I): return "other"
    return "paper"

def kind_from_section(sec, title):
    s = (sec or "").lower()
    if "front" in s: return "front_back"
    if "keynote" in s: return "keynote"
    if "demo" in s: return "demo"
    if "industr" in s: return "industrial"
    if any(k in s for k in ("research", "short", "poster", "visionary", "vision", "experiment", "invited")): return "paper" if "invited" not in s else "keynote"
    return "other"  # tutorial, awards, errata, ...

rows = []
# ---- OpenProceedings 2013-2025
for y in range(2013, YMAX + 1):
    url = f"https://openproceedings.org/html/pages/{y}_edbt.html"
    t = get(url, f"op_{y}.html", 3)
    if not t: continue
    soup = BeautifulSoup(t, "html.parser"); sec = None
    for e in soup.find_all(["h4", "div"]):
        if e.name == "h4": sec = e.get_text(strip=True); continue
        if "paper" not in (e.get("class") or []): continue
        b = e.find("b"); title = b.get_text(" ", strip=True) if b else ""
        a = e.find("a", href=re.compile(r"doi\.org"))
        doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", a["href"]) if a else ""
        d = [x for x in e.find_all("div", recursive=False)]
        txt = d[0].get_text(" ", strip=True) if d else ""
        authors = re.sub(r"\s*pp\.\s*.*$", "", txt).strip()
        authors = "; ".join(x.strip() for x in authors.split(",") if x.strip())
        rows.append(dict(venue="EDBT", year=y, title=title, doi=doi, authors=authors,
                         kind=kind_from_section(sec, title), source="openproceedings", source_url=url + f"#{sec}"))

# ---- Crossref
CR = "https://api.crossref.org/works"
def crossref(params, cache):
    p = os.path.join(CACHE, cache)
    if os.path.exists(p): return json.load(open(p))
    items, cursor = [], "*"
    while True:
        q = dict(params, rows=1000, cursor=cursor)
        time.sleep(1.5)
        r = S.get(CR, params=q, timeout=90)
        if r.status_code != 200:
            UNREACHABLE[r.url] = r.status_code; return items
        m = r.json()["message"]; got = m["items"]
        if not got: break
        items += got; cursor = m["next-cursor"]
        if len(got) < 1000: break
    json.dump(items, open(p, "w")); return items

def authors_of(i):
    return "; ".join(" ".join(x for x in (a.get("given"), a.get("family") or a.get("name")) if x) for a in i.get("author", []))

SPRINGER = {1990: ["3540522913", "9783540522911"], 1992: ["3540552707", "9783540552703"], 1994: ["9783540578185"],
            1996: ["9783540610571"], 1998: ["9783540642640"], 2000: ["9783540672272"], 2002: ["9783540433248"],
            2004: ["9783540212003"], 2006: ["9783540329602"]}
SEL = "DOI,title,author,page,type,container-title,ISBN,issued,URL"
for y, isbns in SPRINGER.items():
    seen = {}
    for isbn in isbns:
        for i in crossref({"filter": f"isbn:{isbn},type:book-chapter", "select": SEL}, f"cr_{y}_{isbn}.json"):
            seen[i["DOI"]] = i
    for d, i in seen.items():
        t = html.unescape(re.sub(r"<[^>]+>", "", (i.get("title") or [""])[0])).strip()
        rows.append(dict(venue="EDBT", year=y, title=t, doi=d, authors=authors_of(i), kind=kind_from_title(t),
                         source="crossref", source_url=f"https://api.crossref.org/works?filter=isbn:{isbns[0]}"))

ACM = {2008: ["Proceedings of the 11th international conference on Extending database technology: Advances in database technology",
              "Proceedings of the 11th international conference on Extending database technology Advances in database technology - EDBT '08"],
       2009: ["Proceedings of the 12th International Conference on Extending Database Technology: Advances in Database Technology"],
       2010: ["Proceedings of the 13th International Conference on Extending Database Technology"],
       2011: ["Proceedings of the 14th International Conference on Extending Database Technology"],
       2012: ["Proceedings of the 15th International Conference on Extending Database Technology"]}
for y, cts in ACM.items():
    seen = {}
    for k, ct in enumerate(cts):
        items = crossref({"query.container-title": ct, "filter": f"type:proceedings-article,prefix:10.1145,from-pub-date:{y},until-pub-date:{y}",
                          "select": SEL}, f"cr_{y}_{k}.json")
        for i in items:
            if (i.get("container-title") or [""])[0] == ct: seen[i["DOI"]] = i
    bytitle = {}
    for d, i in seen.items():  # dedupe the two ACM DOI series of 2008 by normalised title
        t = html.unescape(re.sub(r"<[^>]+>", "", (i.get("title") or [""])[0])).strip()
        bytitle.setdefault(re.sub(r"\W+", "", t.lower()), (d, t, i))
    for d, t, i in bytitle.values():
        rows.append(dict(venue="EDBT", year=y, title=t, doi=d, authors=authors_of(i), kind=kind_from_title(t),
                         source="crossref", source_url=f"https://api.crossref.org/works?query.container-title={urllib.parse.quote(cts[0])}"))

rows = [r for r in rows if YMIN <= r["year"] <= YMAX]
rows.sort(key=lambda r: (r["year"], r["source"], r["doi"]))
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames="venue year title doi authors kind source source_url".split())
    w.writeheader(); w.writerows(rows)
print(len(rows), "rows ->", OUT)
if UNREACHABLE: print("unreachable:", UNREACHABLE)
