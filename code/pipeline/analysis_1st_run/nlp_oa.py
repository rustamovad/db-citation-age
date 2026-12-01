"""NLP same-pipeline rebuild, step 2: OpenAlex reference lists for the sample (same client and rules as src/oa_fetch.py).
A: DOI batch (Anthology DOI field, else constructed 10.18653/v1/<id> for ids from 2016 on); papers still missing -> title search (equal normalised title, year +-1).
B: cited works by OpenAlex id (year needed for age). --parse writes data/nlp/oa_papers.parquet and oa_refs.parquet (pid = Anthology id).
Resumable (json per batch under data/nlp/oa/). Usage: python 1st_run_of_improving/src/nlp_oa.py | --parse"""
import json, sys, time
from pathlib import Path
import pandas as pd
sys.path.insert(0, "src")
import openalex as oa

OUT = Path("1st_run_of_improving/data/nlp"); RAW = OUT / "oa"; RAW.mkdir(exist_ok=True)
CITING = "id,doi,title,publication_year,cited_by_count,referenced_works,referenced_works_count,type"
N = 100
S = pd.read_parquet(OUT / "sample.parquet")
S["qdoi"] = S.doi.where(S.doi.notna(), None).str.replace(r"^(https?://(dx\.)?doi\.org/|doi:)", "", regex=True)
m = S.qdoi.isna() & (S.year >= 2016)
S.loc[m, "qdoi"] = "10.18653/v1/" + S.loc[m, "aid"].str.lower()


def stage_a():
    q = S.dropna(subset=["qdoi"]); dois = list(dict.fromkeys(q.qdoi.str.lower()))
    for k in range(0, len(dois), N):
        p = RAW / f"works_{k // N:04d}.json"
        if p.exists():
            continue
        part = dois[k:k + N]
        j = oa._get("/works", {"filter": "doi:" + "|".join(part), "per-page": N, "select": CITING})
        p.write_text(json.dumps({"dois": part, "results": j["results"]})); print("A", p.name, len(j["results"]), "/", len(part), flush=True)
    found = set()
    for p in RAW.glob("works_*.json"):
        found |= {(w.get("doi") or "").replace("https://doi.org/", "").lower() for w in json.loads(p.read_text())["results"]}
    miss = S[~S.qdoi.fillna("").str.lower().isin(found)]
    stage_url(miss)
    got = {a for a, w in json.loads((RAW / "url_hits.json").read_text()).items() if w} if (RAW / "url_hits.json").exists() else set()
    miss = miss[~miss.aid.isin(got)]
    tp = RAW / "title_hits.json"; hits = json.loads(tp.read_text()) if tp.exists() else {}
    print("title search for", len(miss), "papers", flush=True)
    for i, r in enumerate(miss.itertuples()):
        if r.aid in hits:
            continue
        try:
            w = oa.work_by_title(r.title, int(r.year), select=CITING)
        except oa.BudgetExhausted:
            raise
        except Exception as e:  # e.g. 400 on an odd title; the error text holds the api key, so keep only the status
            w = None; print("title search failed for", r.aid, getattr(getattr(e, "response", None), "status_code", type(e).__name__), flush=True)
        hits[r.aid] = w
        if i % 100 == 0:
            tp.write_text(json.dumps(hits)); print("T", i, len(miss), flush=True)
    tp.write_text(json.dumps(hits))


def stage_url(miss, n=50):
    """Cheap lookup (list call, $0.0001 per call instead of $0.001 for a title search): OpenAlex works whose landing page is the Anthology page.
    A hit counts only if the year is within 1 and the normalised titles agree on their first 40 characters."""
    up = RAW / "url_hits.json"; hits = json.loads(up.read_text()) if up.exists() else {}
    todo = [r for r in miss.itertuples() if r.aid not in hits]
    nt = lambda t: oa.norm_title(t)[:40]
    for k in range(0, len(todo), n):
        part = todo[k:k + n]
        urls = [f"https://aclanthology.org/{r.aid}" for r in part] + [f"https://aclanthology.org/{r.aid}/" for r in part]
        try:
            j = oa._get("/works", {"filter": "locations.landing_page_url:" + "|".join(urls), "per-page": 100, "select": CITING + ",locations"})
        except oa.BudgetExhausted:
            raise
        except Exception as e:
            print("url lookup failed", getattr(getattr(e, "response", None), "status_code", type(e).__name__), flush=True); return
        by = {}
        for w in (j or {}).get("results", []):
            for loc in w.get("locations") or []:
                u = (loc.get("landing_page_url") or "").rstrip("/").replace("https://aclanthology.org/", "")
                if u:
                    by[u] = w
        for r in part:
            w = by.get(r.aid)
            if w and abs((w.get("publication_year") or 0) - int(r.year)) <= 1 and nt(w.get("title")) == nt(r.title):
                w = {k2: v for k2, v in w.items() if k2 != "locations"}; hits[r.aid] = w
        for r in part:
            hits.setdefault(r.aid, None)
        up.write_text(json.dumps(hits)); print("U", k, len(todo), "matched so far", sum(1 for v in hits.values() if v), flush=True)


def works():
    out = {}
    byd = S.assign(d=S.qdoi.fillna("").str.lower()).set_index("d").aid.to_dict()
    for p in RAW.glob("works_*.json"):
        for w in json.loads(p.read_text())["results"]:
            d = (w.get("doi") or "").replace("https://doi.org/", "").lower()
            if d in byd:
                out[byd[d]] = w
    for fn in ("url_hits.json", "title_hits.json"):
        tp = RAW / fn
        if tp.exists():
            for aid, w in json.loads(tp.read_text()).items():
                if w and aid not in out:
                    out[aid] = w
    return out


def stage_b():
    ids = sorted({r for w in works().values() for r in (w.get("referenced_works") or [])})
    print("B:", len(ids), "cited works", flush=True)
    for k in range(0, len(ids), N):
        p = RAW / f"cited_{k // N:05d}.json"
        if p.exists():
            continue
        j = oa._get("/works", {"filter": "openalex_id:" + "|".join(i.rsplit("/", 1)[-1] for i in ids[k:k + N]), "per-page": N, "select": "id,title,publication_year"})
        p.write_text(json.dumps({"ids": ids[k:k + N], "results": j["results"]}))
        if (k // N) % 20 == 0:
            print("B", p.name, flush=True)


def parse():
    cit = {}
    for p in RAW.glob("cited_*.json"):
        for w in json.loads(p.read_text())["results"]:
            cit[w["id"]] = (w.get("publication_year"), w.get("title"))
    W = works(); papers, refs = [], []
    for aid, w in W.items():
        rl = w.get("referenced_works") or []
        papers.append(dict(pid=aid, found=True, source="oa", oa_year=w.get("publication_year"), citation_count=w.get("cited_by_count"), n_refs_returned=len(rl)))
        refs += [dict(citing_pid=aid, cited_id=i, cited_year=cit.get(i, (None, None))[0], cited_title=cit.get(i, (None, None))[1]) for i in rl]
    pd.DataFrame(papers).to_parquet(OUT / "oa_papers.parquet"); pd.DataFrame(refs).to_parquet(OUT / "oa_refs.parquet")
    P = pd.DataFrame(papers)
    print(len(S), "sampled;", len(P), "found in OpenAlex;", (P.n_refs_returned > 0).sum(), "with references;", len(refs), "reference rows; year known", pd.DataFrame(refs).cited_year.notna().mean().round(3))


if __name__ == "__main__":
    if "--parse" in sys.argv:
        parse()
    else:
        try:
            stage_a(); stage_b(); parse()
        except oa.BudgetExhausted as e:
            print("OpenAlex budget exhausted:", e)
        except Exception as e:  # the requests error text contains the URL incl. the api key: print the type only
            print("failed:", type(e).__name__, str(getattr(getattr(e, 'response', None), 'status_code', '')))
            raise SystemExit(1)
