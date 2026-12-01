"""GROBID for the papers that still have no usable reference list after OpenAlex/Crossref (gap list in /tmp/gap.pkl).
Sources of OPEN pdfs only: vldb.org (old + PVLDB), cidrdb.org, EDBT/ICDT OpenProceedings + Dagstuhl (DOI redirect). SIGMOD/ICDE/PODS/TODS/VLDBJ have no open PDFs -> not attempted.
Reuses grobid_refs.work (honest UA, polite per-host gap, resumable). Usage: python src/grobid_gap.py [--workers 6]  then python src/grobid_refs.py --parse"""
import re, sys, collections
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, requests
sys.path.insert(0, "src")
import grobid_refs as G
_p = G.polite
import os
EDBT_GAP = float(os.environ.get("EDBT_GAP", "10"))
G.polite = lambda host, gap=None: _p(host, EDBT_GAP if ("openproceedings" in host or "doi.org" in host) else 2.5)
W = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6
R = "1st_run_of_improving/results/venue_counts/"
gap = pd.read_pickle("/tmp/gap.pkl")
gk = set(gap.dblp_key)
venue = gap.set_index("dblp_key").venue
urls = {}
for f, kc, uc in (("cidr_site_vs_ours", "our_key", "pdf_url"), ("vldb_old_site_vs_ours", "our_key", "pdf_url"), ("pvldb_site_vs_ours", "our_key", "pdf")):
    d = pd.read_csv(R + f + ".csv").dropna(subset=[kc, uc])
    for k, u in zip(d[kc], d[uc]):
        if k in gk:
            urls[k] = u if u.startswith("http") else "https://www.vldb.org" + (u if u.startswith("/") else "/" + u)
ee = pd.read_parquet("data/clean/dblp_papers_ee.parquet").drop_duplicates("dblp_key").set_index("dblp_key")
todo = []
for k in gk:
    if k in urls or k not in ee.index or venue[k] not in ("EDBT", "ICDT"):
        continue
    u = next((e for e in ee.loc[k, "ee"] if re.search(r"doi\.org/10\.(48786|5441|4230)", e)), None)
    if u:
        todo.append((k, u))


def resolve(row):
    k, u = row
    if "10.4230" not in u:
        return k, u          # openproceedings DOI redirects straight to the PDF
    G.polite("drops.dagstuhl.de")
    try:
        m = re.search(r'name="citation_pdf_url"\s+content="([^"]+)"', requests.get(u, headers={"User-Agent": G.UA}, timeout=60).text)
        return k, m.group(1) if m else None
    except Exception:
        return k, None


with ThreadPoolExecutor(W) as ex:
    for k, u in ex.map(resolve, todo):
        if u:
            urls[k] = u
if "--skip-edbt" in sys.argv:
    urls = {k: u for k, u in urls.items() if not re.search(r"10\.(48786|5441)|openproceedings", u)}
print(len(gk), "gap papers;", len(urls), "with an open PDF url", flush=True)
G.PDF.mkdir(parents=True, exist_ok=True); G.TEI.mkdir(parents=True, exist_ok=True)
st = collections.Counter()
run429 = 0
with ThreadPoolExecutor(W) as ex:
    for i, (k, s) in enumerate(ex.map(G.work, list(urls.items()))):
        st[s.split()[0] if s.startswith(("download", "grobid")) else s] += 1
        run429 = run429 + 1 if s == "download 429" else 0
        if run429 >= 5:
            print("5 consecutive HTTP 429: stopping, will not hammer the host", flush=True); os._exit(0)
        if i % 50 == 0:
            print(i, len(urls), dict(st), flush=True)
print("done", dict(st))
