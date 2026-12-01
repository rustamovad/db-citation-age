"""Step 2: fetch references + years from Semantic Scholar for papers in dblp_papers.parquet.
Usage: python src/s2_fetch.py [--limit N]   (key in .s2key; raw JSON saved to data/raw/s2/ before parsing)
Resumable: chunks already on disk are skipped. Endpoint/fields per plan - verify against the S2 API docs."""
import json, sys, time
from pathlib import Path
import pandas as pd
import requests

URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
FIELDS = ("paperId,externalIds,year,publicationDate,citationCount,referenceCount,"
          "references.paperId,references.year,references.title,references.venue")
CHUNK = 500
OUT = Path("data/raw/s2")


def fetch(session, dois, out_path, retries=5):
    for attempt in range(retries):
        r = session.post(URL, params={"fields": FIELDS}, json={"ids": [f"DOI:{d}" for d in dois]}, timeout=120)
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** attempt * 2)
            continue
        r.raise_for_status()
        out_path.write_text(json.dumps({"dois": list(dois), "pulled": time.strftime("%Y-%m-%d"), "data": r.json()}))
        return
    raise RuntimeError(f"gave up on {out_path}")


def main(limit=None):
    OUT.mkdir(parents=True, exist_ok=True)
    key = Path(".s2key").read_text().strip()
    df = pd.read_parquet("data/clean/dblp_papers.parquet")
    dois = sorted(df.doi.dropna().unique())[:limit]
    s = requests.Session()
    s.headers["x-api-key"] = key
    for i in range(0, len(dois), CHUNK):
        path = OUT / f"batch_{i // CHUNK:05d}.json"
        if path.exists():
            continue
        fetch(s, dois[i:i + CHUNK], path)
        print(f"{path.name}: {min(i + CHUNK, len(dois))}/{len(dois)}", flush=True)
        time.sleep(1.1)  # 1 request/second limit


def parse():
    """Flatten raw batches into papers_s2 and refs tables (not yet filtered; see section 7 for cleaning rules)."""
    papers, refs = [], []
    for f in sorted(OUT.glob("batch_*.json")):
        blob = json.loads(f.read_text())
        for doi, rec in zip(blob["dois"], blob["data"]):
            if rec is None:
                papers.append(dict(doi=doi, found=False))
                continue
            papers.append(dict(doi=doi, found=True, s2_id=rec["paperId"], src_year=rec.get("year"),
                               citation_count=rec.get("citationCount"), reference_count=rec.get("referenceCount"),
                               n_refs_returned=len(rec.get("references") or []), pulled=blob["pulled"]))
            for ref in rec.get("references") or []:
                refs.append(dict(citing_doi=doi, cited_id=ref.get("paperId"), cited_year=ref.get("year"),
                                 cited_title=ref.get("title"), cited_venue=ref.get("venue")))
    pd.DataFrame(papers).to_parquet("data/clean/s2_papers.parquet")
    pd.DataFrame(refs).to_parquet("data/clean/s2_refs.parquet")
    print(f"{len(papers)} papers, {len(refs)} reference rows")


if __name__ == "__main__":
    if "--parse" in sys.argv:
        parse()
    else:
        main(int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None)
