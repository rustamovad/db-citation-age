"""Refetch cited works that the batch lookup dropped (data/clean/oa_refs.parquet cited_fetched == False), one by one.
Single-work GETs are not charged against the daily budget. Output: data/raw/oa/refetch.json {openalex_id: [year,title,venue] | null} (resumable).
Usage: python src/oa_refetch.py [--workers N]"""
import json, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
sys.path.insert(0, "src")
import openalex as oa

OUT = Path("data/raw/oa/refetch.json")
done = json.loads(OUT.read_text()) if OUT.exists() else {}
lock = threading.Lock()


def one(i):
    if i in done:
        return
    w = oa._get("/works/" + i.rsplit("/", 1)[-1], {"select": "id,title,publication_year,primary_location"})
    v = None if w is None else [w.get("publication_year"), w.get("title"), ((w.get("primary_location") or {}).get("source") or {}).get("display_name")]
    with lock:
        done[i] = v
        if len(done) % 500 == 0:
            OUT.write_text(json.dumps(done)); print(len(done), flush=True)


if __name__ == "__main__":
    ids = pd.read_parquet("data/clean/oa_refs.parquet").query("not cited_fetched").cited_id.drop_duplicates().tolist()
    W = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
    try:
        with ThreadPoolExecutor(W) as ex:
            list(ex.map(one, ids))
    except oa.BudgetExhausted as e:
        print("STOP budget", e)
    OUT.write_text(json.dumps(done))
    print("done", len(done), "found", sum(v is not None for v in done.values()))
