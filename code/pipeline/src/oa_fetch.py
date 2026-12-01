"""Main reference pull from OpenAlex (replaces s2_fetch.py as primary source; see notes/log.md 2026-10-20).
Stage A: citing papers by DOI, 100 per call  -> data/raw/oa/works_NNNNN.json
Stage B: unique cited works by OpenAlex id, 100 per call -> data/raw/oa/cited_NNNNN.json
Stage C (--parse): flatten into data/clean/oa_papers.parquet + oa_refs.parquet (same schema clean.py reads).
Resumable; DOIs are shuffled (fixed seed) so a partial run is a representative sample, and it stops cleanly when the
daily budget runs out (re-run next day). Usage: python src/oa_fetch.py [--limit N] | --parse"""
import json, sys, time
from pathlib import Path
import pandas as pd
sys.path.insert(0, "src")
import openalex as oa

RAW = Path("data/raw/oa")
CITING = "id,doi,title,publication_year,cited_by_count,referenced_works,referenced_works_count,type"
CITED = "id,title,publication_year,primary_location"
N = 100


def chunks(xs, n=N):
    for i in range(0, len(xs), n):
        yield i // n, xs[i:i + n]


def dois_shuffled(limit=None):
    d = pd.read_parquet("data/clean/dblp_papers.parquet")
    dois = sorted({x.lower() for x in d.doi.dropna()})
    dois = pd.Series(dois).sample(frac=1, random_state=42).tolist()
    return dois[:limit] if limit else dois


def stage_a(dois):
    for k, part in chunks(dois):
        path = RAW / f"works_{k:05d}.json"
        if path.exists():
            continue
        j = oa._get("/works", {"filter": "doi:" + "|".join(part), "per-page": N, "select": CITING})
        path.write_text(json.dumps({"dois": part, "pulled": time.strftime("%Y-%m-%d"), "results": j["results"]}))
        print(f"A {path.name} found {len(j['results'])}/{len(part)}", flush=True)


def cited_ids(dois):
    ids = set()
    for k, _ in chunks(dois):
        p = RAW / f"works_{k:05d}.json"
        if p.exists():
            for w in json.loads(p.read_text())["results"]:
                ids.update(w.get("referenced_works") or [])
    return sorted(ids)


def stage_b(ids):
    print(f"B: {len(ids)} unique cited works -> {-(-len(ids)//N)} calls", flush=True)
    for k, part in chunks(ids):
        path = RAW / f"cited_{k:05d}.json"
        if path.exists():
            continue
        j = oa._get("/works", {"filter": "openalex_id:" + "|".join(i.rsplit("/", 1)[-1] for i in part), "per-page": N, "select": CITED})
        path.write_text(json.dumps({"ids": part, "pulled": time.strftime("%Y-%m-%d"), "results": j["results"]}))
        if k % 20 == 0:
            print(f"B {path.name}", flush=True)


def parse(dois):
    cited = {}
    for p in sorted(RAW.glob("cited_*.json")):
        for w in json.loads(p.read_text())["results"]:
            src = (w.get("primary_location") or {}).get("source") or {}
            cited[w["id"]] = (w.get("publication_year"), w.get("title"), src.get("display_name"))
    rf = RAW / "refetch.json"  # cited works the batch lookup dropped, fetched one by one (src/oa_refetch.py)
    if rf.exists():
        for i, v in json.loads(rf.read_text()).items():
            if v is not None:
                cited[i] = tuple(v)
    papers, refs, seen, asked = [], [], set(), []
    for p in sorted(RAW.glob("works_*.json")):
        blob = json.loads(p.read_text())
        for w in blob["results"]:
            doi = (w.get("doi") or "").replace("https://doi.org/", "").lower()
            seen.add(doi)
            rw = w.get("referenced_works") or []
            papers.append(dict(doi=doi, found=True, src_id=w["id"], src_year=w.get("publication_year"),
                               citation_count=w.get("cited_by_count"), reference_count=w.get("referenced_works_count"),
                               n_refs_returned=len(rw), pulled=blob["pulled"]))
            for r in rw:
                y, t, v = cited.get(r, (None, None, None))
                refs.append(dict(citing_doi=doi, cited_id=r, cited_year=y, cited_title=t, cited_venue=v, cited_fetched=r in cited))
        asked += blob["dois"]
    papers += [dict(doi=d, found=False) for d in asked if d not in seen]
    pd.DataFrame(papers).drop_duplicates("doi").to_parquet("data/clean/oa_papers.parquet")
    pd.DataFrame(refs).drop_duplicates(["citing_doi", "cited_id"]).to_parquet("data/clean/oa_refs.parquet")   # the same work can be returned twice (40 papers)
    print(f"{len(papers)} papers, {len(refs)} reference rows, cited works fetched: {len(cited)}")


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    dois = dois_shuffled(lim)
    if "--parse" in sys.argv:
        parse(dois)
    else:
        try:
            stage_a(dois)
            stage_b(cited_ids(dois))
        except oa.BudgetExhausted as e:
            print("STOP: budget exhausted - re-run after midnight UTC.", e)
