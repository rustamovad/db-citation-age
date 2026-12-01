"""Semantic Scholar fallback for papers OpenAlex's DOI pull could not cover and OpenAlex title search did not resolve.
Works because these are mostly open-access PDFs that S2 parses itself (pilot: CIDR 90%, EDBT 90%, VLDB 60-73% with refs).
Stage 1: /paper/search/match per title (1 req/s) -> data/raw/s2_title/matches.json (resumable)
Stage 2: /paper/batch for matched paperIds (500/req) -> batch_NNNNN.json
Stage 3 (--parse): data/clean/s2t_papers.parquet + s2t_refs.parquet, ids 'dblp:<dblp_key>', column source='s2'.
Usage: python src/s2_title_fallback.py | --parse"""
import json, sys, time
from pathlib import Path
import pandas as pd
import requests
sys.path.insert(0, "src")
from openalex import norm_title

RAW = Path("data/raw/s2_title"); RAW.mkdir(parents=True, exist_ok=True)
MATCHES = RAW / "matches.json"
H = {"x-api-key": Path(".s2key").read_text().strip()}
BASE = "https://api.semanticscholar.org/graph/v1"
FIELDS = "paperId,year,citationCount,referenceCount,references.paperId,references.year,references.title,references.venue"


def targets():
    d = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key")
    d["doi"] = d.doi.str.lower()
    have = set(pd.read_parquet("data/clean/oa_papers.parquet").query("found and n_refs_returned > 0").doi)
    t = d[d.doi.isna() | ~d.doi.isin(have)]
    m = Path("data/raw/oa_title/matches.json")
    if m.exists():
        ok = {k for k, v in json.loads(m.read_text()).items() if v and v.get("referenced_works")}
        t = t[~t.dblp_key.isin(ok)]
    return t


def get(url, **kw):
    for a in range(6):
        r = requests.get(url, headers=H, timeout=60, **kw)
        if r.status_code == 429:
            time.sleep(3 * (a + 1)); continue
        return r
    return r


def stage1(t):
    done = json.loads(MATCHES.read_text()) if MATCHES.exists() else {}
    for k, r in enumerate(t.itertuples()):
        if r.dblp_key in done:
            continue
        x = get(f"{BASE}/paper/search/match", params={"query": r.title.rstrip(".")[:300], "fields": "title,year"})
        hit = None
        if x.status_code == 200:
            h = (x.json().get("data") or [None])[0]
            if h and norm_title(h["title"]) == norm_title(r.title) and abs((h.get("year") or 0) - int(r.year)) <= 1:
                hit = h["paperId"]
        if x.status_code in (200, 404):
            done[r.dblp_key] = hit
        if k % 50 == 0:
            MATCHES.write_text(json.dumps(done)); print(f"1: {k}/{len(t)} matched {sum(v is not None for v in done.values())}", flush=True)
        time.sleep(1.05)
    MATCHES.write_text(json.dumps(done))


def stage2():
    ids = sorted({v for v in json.loads(MATCHES.read_text()).values() if v})
    for i in range(0, len(ids), 500):
        path = RAW / f"batch_{i // 500:05d}.json"
        if path.exists():
            continue
        for a in range(6):
            r = requests.post(f"{BASE}/paper/batch", params={"fields": FIELDS}, headers=H, json={"ids": ids[i:i + 500]}, timeout=180)
            if r.status_code != 429:
                break
            time.sleep(5 * (a + 1))
        r.raise_for_status()
        path.write_text(json.dumps({"ids": ids[i:i + 500], "pulled": time.strftime("%Y-%m-%d"), "data": r.json()}))
        time.sleep(1.1)
        print(f"2: batch {i//500} of {-(-len(ids)//500)}", flush=True)


def parse(t):
    rec = {}
    for p in sorted(RAW.glob("batch_*.json")):
        b = json.loads(p.read_text())
        for pid, x in zip(b["ids"], b["data"]):
            if x:
                rec[pid] = (x, b["pulled"])
    m = json.loads(MATCHES.read_text()); papers, refs = [], []
    for r in t.itertuples():
        pid, s2id = "dblp:" + r.dblp_key, m.get(r.dblp_key)
        if not s2id or s2id not in rec:
            papers.append(dict(doi=pid, found=False, source="s2")); continue
        x, pulled = rec[s2id]; rl = x.get("references") or []
        papers.append(dict(doi=pid, found=True, source="s2", src_id=s2id, src_year=x.get("year"), citation_count=x.get("citationCount"),
                           reference_count=x.get("referenceCount"), n_refs_returned=len(rl), pulled=pulled))
        for c in rl:
            if c.get("paperId"):
                refs.append(dict(citing_doi=pid, cited_id=c["paperId"], cited_year=c.get("year"), cited_title=c.get("title"),
                                 cited_venue=c.get("venue") or None, cited_fetched=True))
    pd.DataFrame(papers).to_parquet("data/clean/s2t_papers.parquet"); pd.DataFrame(refs).to_parquet("data/clean/s2t_refs.parquet")
    P = pd.DataFrame(papers)
    print(f"{len(P)} targets; matched {P.found.sum()}; with refs {(P.get('n_refs_returned', pd.Series(dtype=float)).fillna(0) > 0).sum()}; ref rows {len(refs)}")


if __name__ == "__main__":
    t = targets()
    if "--parse" in sys.argv:
        parse(t)
    else:
        print(len(t), "targets", flush=True); stage1(t); stage2()
