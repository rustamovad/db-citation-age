"""Crossref reference lists for OpenAlex-sourced non-VLDB papers from 2015 on (repair source; see notes/log.md 2026-10-24).
Stage A: GET /works/{doi} -> data/raw/crossref/works_NNNNN.json (100 papers per file, resumable)
Stage B: resolve the years of cited DOIs through OpenAlex (filter=doi:..., 100 per call) -> data/raw/crossref/doi_years.json
Stage C (--parse): data/clean/crossref_papers.parquet + crossref_refs.parquet (ids 'dblp:<key>', source='crossref')
Usage: python src/crossref_fetch.py | --parse"""
import json, re, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
import requests
sys.path.insert(0, "src")
import openalex as oa

PRE = "--pre2015" in sys.argv   # second run: non-VLDB papers before 2015 (and uncovered ones), own raw dir + output tables crossref2_*
RAW = Path("data/raw/crossref_pre2015" if PRE else "data/raw/crossref"); RAW.mkdir(parents=True, exist_ok=True)
YEARS = Path("data/raw/crossref/doi_years.json")   # DOI -> year cache shared by both runs
OUT = "crossref2" if PRE else "crossref"
S = requests.Session()
UA = {"User-Agent": "citation-age-research/0.1 (academic bibliometrics; low rate)"}


def targets():
    if PRE:  # every non-VLDB paper before 2015 that has a Crossref-registered DOI (DataCite prefixes 10.5441 / 10.4230 / 10.48786 have no Crossref lists)
        d = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key")
        t = d[(d.venue != "VLDB") & (d.year < 2015) & d.doi.notna() & ~d.doi.str.startswith(("10.5441", "10.4230", "10.48786"))][["dblp_key", "doi", "year", "venue"]].copy()
        t["doi"] = t.doi.str.lower()
        return t.sort_values("dblp_key").reset_index(drop=True)
    p = pd.read_parquet("data/clean/papers.parquet")
    t = p[(p.source == "oa") & (p.venue != "VLDB") & (p.year >= 2015) & p.doi.notna()][["dblp_key", "doi", "year", "venue"]].copy()
    t["doi"] = t.doi.str.lower()
    return t.sort_values("dblp_key").reset_index(drop=True)


def fetch_one(doi):
    for a in range(7):
        r = S.get(f"https://api.crossref.org/works/{doi}", headers=UA, timeout=60)
        if r.status_code == 429:
            time.sleep(2 ** a); continue
        if r.status_code == 200:
            return r.json()["message"].get("reference", [])
        return None if r.status_code == 404 else None
    return None


def stage_a(t):
    for k in range(0, len(t), 100):
        path = RAW / f"works_{k // 100:05d}.json"
        if path.exists():
            continue
        part = t.iloc[k:k + 100]
        with ThreadPoolExecutor(6) as ex:
            res = list(ex.map(fetch_one, part.doi))
        path.write_text(json.dumps({"dois": part.doi.tolist(), "refs": res, "pulled": time.strftime("%Y-%m-%d")}))
        print("A", path.name, flush=True)


def ref_dois(t):
    ds = set()
    for f in RAW.glob("works_*.json"):
        for rs in json.loads(f.read_text())["refs"]:
            for x in rs or []:
                if x.get("DOI") and not str(x.get("year", "")).isdigit():
                    ds.add(x["DOI"].lower())
    return sorted(ds)


def stage_b(dois):
    f = YEARS
    ym = json.loads(f.read_text()) if f.exists() else {}
    todo = [d for d in dois if d not in ym and not re.search(r"[,|<>\s]", d)]
    print(f"B: {len(todo)} DOIs to resolve ({len(todo)//100+1} calls)", flush=True)
    for i in range(0, len(todo), 100):
        part = todo[i:i + 100]
        j = oa._get("/works", {"filter": "doi:" + "|".join(part), "per-page": 100, "select": "doi,publication_year"})
        got = {w["doi"].replace("https://doi.org/", "").lower(): w["publication_year"] for w in (j or {}).get("results", [])}
        for d in part:
            ym[d] = got.get(d)
        if (i // 100) % 20 == 0:
            f.write_text(json.dumps(ym)); print("B", i, len(todo), flush=True)
    f.write_text(json.dumps(ym))


def parse(t):
    ym = json.loads(YEARS.read_text()) if YEARS.exists() else {}
    key = dict(zip(t.doi, t.dblp_key)); yr = dict(zip(t.doi, t.year))
    papers, refs = [], []
    for f in sorted(RAW.glob("works_*.json")):
        b = json.loads(f.read_text())
        for doi, rs in zip(b["dois"], b["refs"]):
            pid = "dblp:" + key[doi]
            if not rs:
                papers.append(dict(doi=pid, found=rs is not None, source="crossref", n_refs_returned=0)); continue
            papers.append(dict(doi=pid, found=True, source="crossref", src_year=int(yr[doi]), citation_count=None, reference_count=len(rs), n_refs_returned=len(rs), pulled=b["pulled"]))
            for i, x in enumerate(rs):
                y = int(x["year"]) if str(x.get("year", "")).isdigit() else ym.get((x.get("DOI") or "").lower())
                if y is None:
                    cand = [int(v) for v in re.findall(r"\b(19[5-9]\d|20[0-2]\d)\b", x.get("unstructured") or "") if int(v) <= int(yr[doi]) + 1]
                    y = cand[-1] if cand else None
                refs.append(dict(citing_doi=pid, cited_id=(x.get("DOI") or f"{pid}#{i}").lower(), cited_year=y,
                                 cited_title=x.get("article-title") or x.get("volume-title"), cited_venue=x.get("journal-title") or x.get("series-title"), cited_fetched=True))
    P, R = pd.DataFrame(papers), pd.DataFrame(refs)
    P.to_parquet(f"data/clean/{OUT}_papers.parquet"); R.to_parquet(f"data/clean/{OUT}_refs.parquet")
    print(len(P), "papers; with refs", int((P.n_refs_returned > 0).sum()), "; ref rows", len(R), "; year coverage", round(R.cited_year.notna().mean(), 3))


if __name__ == "__main__":
    t = targets()
    try:
        if "--parse" in sys.argv:
            parse(t)
        else:
            print(len(t), "target papers", flush=True)
            stage_a(t)
            stage_b(ref_dois(t))
    except oa.BudgetExhausted as e:
        print("STOP budget exhausted - re-run after midnight UTC.", e)
