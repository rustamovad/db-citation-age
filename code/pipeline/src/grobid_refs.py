"""Extract reference lists from OPEN-ACCESS PDFs with a local GROBID service (localhost:8070) for papers the APIs could not cover.
Downloads are slow (>= 2 s per host) and identify themselves honestly; nothing is stored outside data/raw/pdf + data/raw/grobid.
Stage 1 (default): download PDF -> GROBID processReferences -> data/raw/grobid/<key>.tei.xml (resumable)
Stage 2 (--parse): data/clean/grobid_papers.parquet + grobid_refs.parquet (ids 'dblp:<key>', source='grobid')
Usage: python src/grobid_refs.py [--limit N] [--workers W] | --parse"""
import re, sys, time, threading, collections
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree as ET
import pandas as pd
import requests

PDF, TEI = Path("data/raw/pdf"), Path("data/raw/grobid")
UA = "Mozilla/5.0 (compatible; citation-age-research/0.1; academic bibliometrics, low-rate)"
HOSTOK = ("www.vldb.org", "vldb.org", "cidrdb.org", "ceur-ws.org", "openproceedings.org", "drops.dagstuhl.de")
G = "http://localhost:8070/api/processReferences"
_last, _lock = collections.defaultdict(float), threading.Lock()


def pdf_url(ees):
    for u in ees:
        h = re.sub(r"^https?://([^/]+)/?.*", r"\1", u)
        if h in HOSTOK and u.lower().split("?")[0].endswith(".pdf"):
            return u
    return None


def polite(host, gap=2.0):
    with _lock:
        now = time.time()
        t = max(now, _last[host] + gap)
        _last[host] = t
    if t > now:
        time.sleep(t - now)


def work(row):
    key, url = row
    out = TEI / (key.replace("/", "_") + ".tei.xml")
    if out.exists():
        return key, "cached"
    f = PDF / (key.replace("/", "_") + ".pdf")
    try:
        if not f.exists():
            polite(re.sub(r"^https?://([^/]+)/?.*", r"\1", url))
            r = requests.get(url, headers={"User-Agent": UA}, timeout=90)
            for wait in (30, 90, 240):   # polite back-off when the host answers 429 (openproceedings.org does under parallel load)
                if r.status_code != 429:
                    break
                time.sleep(wait); r = requests.get(url, headers={"User-Agent": UA}, timeout=90)
            if r.status_code != 200 or not r.content.startswith(b"%PDF"):
                return key, f"download {r.status_code}"
            f.write_bytes(r.content)
        with open(f, "rb") as fh:
            g = requests.post(G, files={"input": fh}, data={"consolidateCitations": "0"}, timeout=300)
        if g.status_code == 204:  # GROBID found no bibliography (abstract, talk, bad scan): record so it is not retried
            out.write_text("<TEI xmlns=\"http://www.tei-c.org/ns/1.0\"/>")
            return key, "no_refs"
        if g.status_code != 200:
            return key, f"grobid {g.status_code} {g.text[:60]!r}"
        out.write_text(g.text)
        return key, "ok"
    except Exception as e:
        return key, "error " + repr(e)[:60]


def tag(el, name):
    return [e for e in el.iter() if e.tag.endswith("}" + name)]


def parse_tei(path):
    refs = []
    root = ET.fromstring(path.read_text())
    for b in tag(root, "biblStruct"):
        a = [t for t in tag(b, "title") if t.get("level") == "a"] or tag(b, "title")
        title = re.sub(r"\s+", " ", "".join(a[0].itertext())).strip() if a else None
        d = tag(b, "date")
        y = re.match(r"\d{4}", d[0].get("when", "")) if d else None
        m = [t for t in tag(b, "title") if t.get("level") == "m"]
        refs.append(dict(cited_title=title, cited_year=int(y.group()) if y else None,
                         cited_venue=re.sub(r"\s+", " ", "".join(m[0].itertext())).strip() if m else None))
    return refs


def main():
    g = pd.read_parquet("data/clean/gap_papers.parquet")
    g["url"] = g.ee.map(pdf_url)
    todo = g.dropna(subset=["url"])
    lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    if lim:
        todo = todo.sample(lim, random_state=1)
    W = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
    PDF.mkdir(parents=True, exist_ok=True); TEI.mkdir(parents=True, exist_ok=True)
    print(len(g), "gap papers;", len(todo), "with a direct open PDF link", flush=True)
    stats = collections.Counter()
    with ThreadPoolExecutor(W) as ex:
        for k, (key, st) in enumerate(ex.map(work, zip(todo.dblp_key, todo.url))):
            stats[st.split()[0] if st.startswith(("download", "grobid")) else st] += 1
            if k % 25 == 0:
                print(k, len(todo), dict(stats), flush=True)
    print("done", dict(stats))


def parse():
    allp = pd.read_parquet("data/clean/dblp_papers_ee.parquet").drop_duplicates("dblp_key")
    year = dict(zip(allp.dblp_key, allp.year))
    fname = {k.replace("/", "_"): k for k in allp.dblp_key}
    papers, refs = [], []
    for f in sorted(TEI.glob("*.tei.xml")):
        key = fname.get(f.name[:-8])
        if key is None:
            continue
        r = parse_tei(f)
        pid = "dblp:" + key
        papers.append(dict(doi=pid, found=True, source="grobid", src_id=None, src_year=int(year[key]), citation_count=None,
                           reference_count=len(r), n_refs_returned=len(r)))
        refs += [dict(citing_doi=pid, cited_id=f"{pid}#{i}", cited_fetched=True, **x) for i, x in enumerate(r)]
    pd.DataFrame(papers).to_parquet("data/clean/grobid_papers.parquet"); pd.DataFrame(refs).to_parquet("data/clean/grobid_refs.parquet")
    P = pd.DataFrame(papers)
    print(len(P), "papers; ref rows", len(refs), "; median refs", P.n_refs_returned.median(), "; with year", pd.DataFrame(refs).cited_year.notna().mean().round(3))


if __name__ == "__main__":
    parse() if "--parse" in sys.argv else main()
