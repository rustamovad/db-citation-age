"""Slow, polite Semantic Scholar retry for publisher-only papers (status 3) that S2 says have >= 5 references (s2_counts.parquet).
One batch request per 200 DOIs, 20 s apart, stops at the first 429/403. Raw JSON is saved to data/raw/s2_status3/ before parsing. Key is read from .s2key, never printed."""
import json, sys, time, re
from pathlib import Path
import pandas as pd, requests
URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
F = "paperId,externalIds,year,referenceCount,references.paperId,references.year,references.title,references.venue"
OUT = Path("data/raw/s2_status3"); OUT.mkdir(parents=True, exist_ok=True)
a = pd.read_csv("1st_run_of_improving/results/venue_counts/FINAL_accounting_papers.csv")
dp = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key").set_index("dblp_key")
c = pd.read_parquet("data/clean/s2_counts.parquet").assign(doi=lambda d: d.doi.str.lower()).drop_duplicates("doi").set_index("doi").s2_refcount
r = a[a.cat.str.startswith("3")].assign(doi=lambda d: d.dblp_key.map(dp.doi.str.lower())).dropna(subset=["doi"])
r = r[r.doi.map(c).fillna(0) >= 5]
print(len(r), "papers with S2 count >= 5", flush=True)
s = requests.Session(); s.headers.update({"User-Agent": "citation-amnesia-research/1.0 (academic replication; polite rate)"})
k = Path(".s2key"); 
if k.exists(): s.headers["x-api-key"] = k.read_text().strip()
dois = list(r.doi)
for i in range(0, len(dois), 200):
    p = OUT / f"batch_{i // 200:03d}.json"
    if p.exists(): continue
    resp = s.post(URL, params={"fields": F}, json={"ids": [f"DOI:{d}" for d in dois[i:i + 200]]}, timeout=120)
    print("HTTP", resp.status_code, flush=True)
    if resp.status_code != 200: print("stopping (no retry)"); sys.exit(0)
    p.write_text(json.dumps({"dois": dois[i:i + 200], "pulled": time.strftime("%Y-%m-%d"), "data": resp.json()}))
    time.sleep(20)
