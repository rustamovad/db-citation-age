"""NLP same-pipeline rebuild, step 3: GROBID reference lists for the sample (all Anthology PDFs are open). Same extractor as src/grobid_refs.py
(local GROBID, processReferences, consolidateCitations=0), same politeness (>= 2 s between requests to aclanthology.org, honest User-Agent, 429 back-off).
Order is shuffled with a fixed seed so a partial run is a representative sample. Resumable (TEI files under data/nlp/grobid).
Stage 1 (default): download + GROBID.  --parse: data/nlp/grobid_papers.parquet + grobid_refs.parquet.
Usage: python 1st_run_of_improving/src/nlp_grobid.py [--workers W] [--limit N] | --parse"""
import collections, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
sys.path.insert(0, "src")
import grobid_refs as G

OUT = Path("1st_run_of_improving/data/nlp")
G.PDF, G.TEI = OUT / "pdf", OUT / "grobid"
G.PDF.mkdir(exist_ok=True); G.TEI.mkdir(exist_ok=True)
G.HOSTOK = G.HOSTOK + ("aclanthology.org",)
S = pd.read_parquet(OUT / "sample.parquet").sample(frac=1, random_state=11)


def parse():
    papers, refs = [], []
    for r in S.itertuples():
        f = G.TEI / (r.aid.replace("/", "_") + ".tei.xml")
        if not f.exists():
            continue
        x = G.parse_tei(f)
        papers.append(dict(pid=r.aid, found=True, source="grobid", n_refs_returned=len(x)))
        refs += [dict(citing_pid=r.aid, cited_id=f"grobid:{r.aid}#{i}", **y) for i, y in enumerate(x)]
    pd.DataFrame(papers).to_parquet(OUT / "grobid_papers.parquet"); R = pd.DataFrame(refs); R.to_parquet(OUT / "grobid_refs.parquet")
    P = pd.DataFrame(papers)
    print(len(P), "papers with a TEI;", (P.n_refs_returned > 0).sum(), "with references; median", P.n_refs_returned.median(), "; year parsed", R.cited_year.notna().mean().round(3))


def main():
    todo = S[["aid", "pdf"]]
    if "--limit" in sys.argv:
        todo = todo.head(int(sys.argv[sys.argv.index("--limit") + 1]))
    W = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
    st = collections.Counter()
    with ThreadPoolExecutor(W) as ex:
        for k, (key, s) in enumerate(ex.map(G.work, zip(todo.aid, todo.pdf))):
            st[s.split()[0] if s.startswith(("download", "grobid")) else s] += 1
            if k % 50 == 0:
                print(k, len(todo), dict(st), flush=True)
    print("done", dict(st))


if __name__ == "__main__":
    parse() if "--parse" in sys.argv else main()
