"""E21: fetch abstracts (OpenAlex abstract_inverted_index) for main-track papers by DOI -> data/e21_abstracts.json (resumable).
Run from project root: python 2nd_run_of_improving/src/e21_fetch_abstracts.py"""
import sys, json, time
from pathlib import Path
import pandas as pd
sys.path.insert(0, "src"); import openalex as oa
OUT = Path("2nd_run_of_improving/data/e21_abstracts.json")
p = pd.read_parquet("data/clean/papers.parquet", columns=["pid", "doi", "track"]); p = p[(p.track == "main") & p.doi.notna()]
doi = {str(d).lower().replace("https://doi.org/", ""): pid for pid, d in zip(p.pid, p.doi)}
cache = json.loads(OUT.read_text()) if OUT.exists() else {}
todo = [d for d in doi if d not in cache]; print(len(doi), "dois;", len(todo), "to fetch", flush=True)
def rebuild(ix):
    if not ix: return None
    w = {}
    for word, pos in ix.items():
        for i in pos: w[i] = word
    return " ".join(w[i] for i in sorted(w))
for k in range(0, len(todo), 40):
    part = todo[k:k + 40]
    j = None
    for att in range(6):
        try:
            j = oa._get("/works", {"filter": "doi:" + "|".join(part), "per-page": 100, "select": "doi,abstract_inverted_index"}); break
        except Exception as e:
            print("retry", att, type(e).__name__, flush=True); time.sleep(3 * (att + 1))
    else:
        continue   # give up on this batch for now; it stays in the todo list for the next run
    got = {}
    for w in (j or {}).get("results", []):
        got[(w.get("doi") or "").replace("https://doi.org/", "").lower()] = rebuild(w.get("abstract_inverted_index"))
    for d in part: cache[d] = got.get(d)
    if (k // 40) % 10 == 0: OUT.write_text(json.dumps(cache)); print(k, len(todo), flush=True)
OUT.write_text(json.dumps(cache)); print("done", sum(v is not None for v in cache.values()), "with abstract")
