"""Fetch Semantic Scholar referenceCount (the number of references S2 parsed, even when it withholds the list) for every DOI paper.
Used only as a completeness detector for OpenAlex reference lists. Output: data/raw/s2_counts/batch_NNNNN.json, data/clean/s2_counts.parquet
Usage: python src/s2_counts.py | --parse"""
import json, sys, time
from pathlib import Path
import pandas as pd
import requests

RAW = Path("data/raw/s2_counts"); RAW.mkdir(parents=True, exist_ok=True)
URL = "https://api.semanticscholar.org/graph/v1/paper/batch"


def main():
    H = {"x-api-key": Path(".s2key").read_text().strip()}
    d = pd.read_parquet("data/clean/dblp_papers.parquet")
    dois = sorted({x.lower() for x in d.doi.dropna()})
    for i in range(0, len(dois), 500):
        p = RAW / f"batch_{i // 500:05d}.json"
        if p.exists():
            continue
        for a in range(8):
            r = requests.post(URL, params={"fields": "paperId,externalIds,referenceCount,year"}, headers=H, json={"ids": [f"DOI:{x}" for x in dois[i:i + 500]]}, timeout=180)
            if r.status_code != 429:
                break
            time.sleep(5 * (a + 1))
        r.raise_for_status()
        p.write_text(json.dumps({"dois": dois[i:i + 500], "pulled": time.strftime("%Y-%m-%d"), "data": r.json()}))
        print(p.name, flush=True); time.sleep(1.1)


def parse():
    rows = []
    for f in sorted(RAW.glob("batch_*.json")):
        b = json.loads(f.read_text())
        for doi, x in zip(b["dois"], b["data"]):
            rows.append(dict(doi=doi, s2_found=x is not None, s2_refcount=(x or {}).get("referenceCount")))
    df = pd.DataFrame(rows); df.to_parquet("data/clean/s2_counts.parquet")
    print(len(df), "found", df.s2_found.mean().round(3), "count>0", (df.s2_refcount.fillna(0) > 0).mean().round(3))


if __name__ == "__main__":
    parse() if "--parse" in sys.argv else main()
