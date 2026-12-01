"""Title-match fallback for DBLP papers that the DOI pull could not cover: papers with no DOI, and DOIs OpenAlex did not return.
Accepts a hit only if normalised titles are equal and the year is within 1 (plan, section 6 step 2).
Stage 1: search -> data/raw/oa_title/matches.json (resumable). Stage 2: fetch cited works not yet on disk -> cited2_NNNNN.json.
Stage 3 (--parse): data/clean/oa_title_papers.parquet + oa_title_refs.parquet; ids are 'dblp:<dblp_key>' in the doi column.
Usage: python src/oa_title_fallback.py | --parse"""
import json, sys, time
from pathlib import Path
import pandas as pd
sys.path.insert(0, "src")
import openalex as oa
from oa_fetch import CITING, CITED, N, chunks

RAW = Path("data/raw/oa_title"); RAW.mkdir(parents=True, exist_ok=True)
MATCHES = RAW / "matches.json"


def targets():
    d = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key")
    d["doi"] = d.doi.str.lower()
    p = pd.read_parquet("data/clean/oa_papers.parquet")
    have = set(p[p.found].doi)
    return d[d.doi.isna() | ~d.doi.isin(have)]


def stage1(t):
    done = json.loads(MATCHES.read_text()) if MATCHES.exists() else {}
    for k, r in enumerate(t.itertuples()):
        if r.dblp_key in done:
            continue
        try:
            w = oa.work_by_title(r.title, int(r.year), select=CITING)
        except oa.BudgetExhausted:
            MATCHES.write_text(json.dumps(done)); raise
        except Exception as e:
            print("skip", r.dblp_key, repr(e)[:60], flush=True); continue
        done[r.dblp_key] = None if w is None else {k_: w.get(k_) for k_ in ("id", "doi", "title", "publication_year", "cited_by_count", "referenced_works", "referenced_works_count")}
        if k % 50 == 0:
            MATCHES.write_text(json.dumps(done)); print(f"1: {k}/{len(t)} matched {sum(v is not None for v in done.values())}", flush=True)
        time.sleep(0.05)
    MATCHES.write_text(json.dumps(done))
    print("stage 1 done; matched", sum(v is not None for v in done.values()), "of", len(done))


def stage2():
    have = set()
    for p in Path("data/raw/oa").glob("cited_*.json"):
        have.update(w["id"] for w in json.loads(p.read_text())["results"])
    need = sorted({r for v in json.loads(MATCHES.read_text()).values() if v for r in v["referenced_works"] or []} - have)
    print(f"2: {len(need)} new cited works -> {-(-len(need)//N)} calls", flush=True)
    for k, part in chunks(need):
        path = RAW / f"cited2_{k:05d}.json"
        if path.exists():
            continue
        j = oa._get("/works", {"filter": "openalex_id:" + "|".join(i.rsplit("/", 1)[-1] for i in part), "per-page": N, "select": CITED})
        path.write_text(json.dumps({"ids": part, "results": j["results"]}))


def parse(t):
    cited = {}
    for p in list(Path("data/raw/oa").glob("cited_*.json")) + list(RAW.glob("cited2_*.json")):
        for w in json.loads(p.read_text())["results"]:
            s = (w.get("primary_location") or {}).get("source") or {}
            cited[w["id"]] = (w.get("publication_year"), w.get("title"), s.get("display_name"))
    m = json.loads(MATCHES.read_text()); papers, refs = [], []
    for r in t.itertuples():
        pid, w = "dblp:" + r.dblp_key, m.get(r.dblp_key)
        if not w:
            papers.append(dict(doi=pid, found=False)); continue
        rw = w["referenced_works"] or []
        papers.append(dict(doi=pid, found=True, src_id=w["id"], src_year=w["publication_year"], citation_count=w["cited_by_count"],
                           reference_count=w["referenced_works_count"], n_refs_returned=len(rw), pulled=time.strftime("%Y-%m-%d")))
        for c in rw:
            y, ti, v = cited.get(c, (None, None, None))
            refs.append(dict(citing_doi=pid, cited_id=c, cited_year=y, cited_title=ti, cited_venue=v, cited_fetched=c in cited))
    pd.DataFrame(papers).to_parquet("data/clean/oa_title_papers.parquet"); pd.DataFrame(refs).to_parquet("data/clean/oa_title_refs.parquet")
    print(f"{len(papers)} targets, matched {sum(p['found'] for p in papers)}, with refs {sum(p.get('n_refs_returned',0)>0 for p in papers)}, ref rows {len(refs)}")


if __name__ == "__main__":
    t = targets()
    try:
        if "--parse" in sys.argv:
            parse(t)
        else:
            print(len(t), "targets", flush=True); stage1(t); stage2()
    except oa.BudgetExhausted as e:
        print("STOP: budget exhausted - re-run after midnight UTC.", e)
