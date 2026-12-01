"""NLP rebuild, extra source that does not use the OpenAlex budget: Semantic Scholar batch API by ACL Anthology id ('ACL:<id>'), references with year and title.
Key in .s2key (never printed). 100 papers per call, >= 1.1 s between calls, resumable (raw json per batch in data/nlp/s2/).
Usage: python 1st_run_of_improving/src/nlp_s2.py | --parse  (parse -> data/nlp/s2_papers.parquet, s2_refs.parquet)"""
import json, sys, time
from pathlib import Path
import pandas as pd
import requests

OUT = Path("1st_run_of_improving/data/nlp"); RAW = OUT / "s2"; RAW.mkdir(exist_ok=True)
URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
FIELDS = "year,title,referenceCount,references.year,references.title"
S = pd.read_parquet(OUT / "sample.parquet").sample(frac=1, random_state=11)


def fetch():
    key = Path(".s2key").read_text().strip(); H = {"x-api-key": key, "User-Agent": "citation-age-research/0.1 (academic bibliometrics, low-rate)"}
    aids = S.aid.tolist()
    for k in range(0, len(aids), 100):
        p = RAW / f"batch_{k // 100:04d}.json"
        if p.exists():
            continue
        part = aids[k:k + 100]
        for wait in (0, 10, 30, 90, 240):
            time.sleep(wait or 1.1)
            try:
                r = requests.post(URL, params={"fields": FIELDS}, json={"ids": ["ACL:" + a for a in part]}, headers=H, timeout=120)
            except Exception as e:
                print("error", type(e).__name__, flush=True); continue
            if r.status_code == 200:
                p.write_text(json.dumps({"aids": part, "results": r.json()})); break
            print("status", r.status_code, flush=True)
        else:
            print("giving up on batch", k // 100, flush=True); return
        if (k // 100) % 10 == 0:
            print("batch", k // 100, "of", -(-len(aids) // 100), flush=True)


def parse():
    papers, refs = [], []
    for p in sorted(RAW.glob("batch_*.json")):
        j = json.loads(p.read_text())
        for aid, w in zip(j["aids"], j["results"]):
            if not w:
                continue
            rl = w.get("references") or []
            papers.append(dict(pid=aid, found=True, source="s2", s2_year=w.get("year"), ref_count_s2=w.get("referenceCount"), n_refs_returned=len(rl)))
            refs += [dict(citing_pid=aid, cited_id=f"s2:{x.get('paperId') or aid + '#' + str(i)}", cited_year=x.get("year"), cited_title=x.get("title")) for i, x in enumerate(rl)]
    P, R = pd.DataFrame(papers), pd.DataFrame(refs)
    P.to_parquet(OUT / "s2_papers.parquet"); R.to_parquet(OUT / "s2_refs.parquet")
    print(len(S), "sampled;", len(P), "found in S2;", (P.n_refs_returned > 0).sum(), "with references;", len(R), "reference rows; year known", R.cited_year.notna().mean().round(3))


if __name__ == "__main__":
    parse() if "--parse" in sys.argv else fetch()
