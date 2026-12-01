"""GROBID for EDBT / ICDT papers whose DOIs are DataCite DOIs (10.48786 EDBT via openproceedings.org, 10.4230 ICDT via Dagstuhl LIPIcs).
EDBT: doi.org redirects straight to the open PDF. ICDT: the landing page carries <meta name="citation_pdf_url">.
Covers every EDBT/ICDT paper from --from (default 2015) so OpenAlex lists can also be repaired. Reuses grobid_refs.work (polite 2 s/host, honest UA, resumable).
Usage: python src/grobid_datacite.py [--from 2015] [--workers 8]   then python src/grobid_refs.py --parse"""
import re, sys, collections
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, requests
sys.path.insert(0, "src")
import grobid_refs as G
_p = G.polite
G.polite = lambda host, gap=10.0: _p(host, gap)   # openproceedings.org answered 429 at 2-4 s/host: 10 s now

y0 = int(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else 2015
W = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
d = pd.read_parquet("data/clean/dblp_papers_ee.parquet").drop_duplicates("dblp_key")
t = d[d.venue.isin(["EDBT", "ICDT"]) & (d.year >= y0)].copy()
done = {f.name[:-8] for f in G.TEI.glob("*.tei.xml")}
t = t[~t.dblp_key.str.replace("/", "_").isin(done)]
t["doi_url"] = t.ee.map(lambda ees: next((e for e in ees if "doi.org/10." in e), None))
t = t.dropna(subset=["doi_url"])
print(len(t), "EDBT/ICDT papers to resolve", flush=True)


def resolve(row):
    key, venue, u = row
    if "10.48786" in u or "10.5441" in u:
        return key, u  # redirect leads to the PDF; work() checks the %PDF magic bytes
    G.polite("drops.dagstuhl.de")
    try:
        r = requests.get(u, headers={"User-Agent": G.UA}, timeout=60)
        m = re.search(r'name="citation_pdf_url"\s+content="([^"]+)"', r.text)
        return key, m.group(1) if m else None
    except Exception:
        return key, None


with ThreadPoolExecutor(W) as ex:
    urls = list(ex.map(resolve, zip(t.dblp_key, t.venue, t.doi_url)))
urls = [(k, u) for k, u in urls if u]
print(len(urls), "with a PDF url", flush=True)
stats = collections.Counter()
G.PDF.mkdir(parents=True, exist_ok=True); G.TEI.mkdir(parents=True, exist_ok=True)
with ThreadPoolExecutor(W) as ex:
    for k, (key, st) in enumerate(ex.map(G.work, urls)):
        stats[st.split()[0] if st.startswith(("download", "grobid")) else st] += 1
        if k % 50 == 0:
            print(k, len(urls), dict(stats), flush=True)
print("done", dict(stats))
