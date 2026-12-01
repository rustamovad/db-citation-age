"""Split PACMMOD (Proc. ACM Manag. Data) between SIGMOD and PODS. DBLP files both under journals/pacmmod/ and the table labelled all of them SIGMOD.
PODS joined PACMMOD in vol 2 (2024): the PODS papers are in issues 2 and 5 of vols 2 and 3 and issue 2 of vol 4 (all other issues = SIGMOD; vol 1 issues 1-4 = SIGMOD
research papers, PODS 2023 still appeared in its own conf/pods proceedings). Evidence: issue titles are theory/algorithms papers (chase termination, lower bounds, sketching),
sizes 30-40 papers matching PODS acceptance counts; see data/clean/pacmmod_issues.csv (volume/number/title per DBLP key). Idempotent. Usage: python src/pacmmod_split.py"""
import gzip
import pandas as pd
from pathlib import Path
from lxml import etree

CSV = Path("data/clean/pacmmod_issues.csv")
PODS_ISSUES = {(2, 2), (2, 5), (3, 2), (3, 5), (4, 2)}
if not CSV.exists():
    rows = []
    for _, el in etree.iterparse(gzip.open("data/raw/dblp.xml.gz"), events=("end",), tag=("article",), load_dtd=True, resolve_entities=True, huge_tree=True):
        k = el.get("key", "")
        if k.startswith("journals/pacmmod/"):
            rows.append(dict(key=k, year=int(el.findtext("year")), vol=el.findtext("volume"), num=el.findtext("number"), title=el.findtext("title"), pages=el.findtext("pages")))
        el.clear()
        while el.getprevious() is not None:
            del el.getparent()[0]
    pd.DataFrame(rows).to_csv(CSV, index=False)
iss = pd.read_csv(CSV)
pods = set(iss[[(int(v), int(n)) in PODS_ISSUES for v, n in zip(iss.vol, iss.num)]].key)
for f in ("data/clean/dblp_papers.parquet", "data/clean/dblp_papers_ee.parquet"):
    d = pd.read_parquet(f)
    m = d.dblp_key.isin(pods)
    d.loc[m, ["venue", "group"]] = ["PODS", "theory"]
    d.to_parquet(f)
    print(f, "PACMMOD papers now labelled PODS:", int(m.sum()), "| still SIGMOD:", int((d.dblp_key.str.startswith("journals/pacmmod/") & ~m).sum()))
