"""Run GROBID on EVERY VLDB paper from 2018 on that has a direct open PDF link (not only OpenAlex gaps), so OpenAlex lists can be repaired.
Reuses src/grobid_refs.py work() (polite 2 s/host, honest User-Agent, resumable). Usage: python src/grobid_recent_vldb.py [--from 2018] [--workers 12]"""
import sys
from concurrent.futures import ThreadPoolExecutor
import collections
import pandas as pd
sys.path.insert(0, "src")
import grobid_refs as G

y0 = int(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else 2018
W = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 12
d = pd.read_parquet("data/clean/dblp_papers_ee.parquet")
d["url"] = d.ee.map(G.pdf_url)
t = d[(d.venue == "VLDB") & (d.year >= y0)].dropna(subset=["url"])
G.PDF.mkdir(parents=True, exist_ok=True); G.TEI.mkdir(parents=True, exist_ok=True)
done = {f.name[:-8] for f in G.TEI.glob("*.tei.xml")}
todo = t[~t.dblp_key.str.replace("/", "_").isin(done)]
print(f"VLDB >= {y0}: {len(d[(d.venue=='VLDB')&(d.year>=y0)])} papers, {len(t)} with a direct PDF link, {len(todo)} still to process", flush=True)
stats = collections.Counter()
with ThreadPoolExecutor(W) as ex:
    for k, (key, st) in enumerate(ex.map(G.work, zip(todo.dblp_key, todo.url))):
        stats[st.split()[0] if st.startswith(("download", "grobid")) else st] += 1
        if k % 50 == 0:
            print(k, len(todo), dict(stats), flush=True)
print("done", dict(stats))
