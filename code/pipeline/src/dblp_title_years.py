"""Index of (normalised title -> publication years) over ALL of DBLP, used as an independent check on cited-paper years.
Usage: python src/dblp_title_years.py data/raw/dblp.xml.gz data/clean/dblp_title_years.parquet"""
import gzip, re, sys
import pandas as pd
from lxml import etree

norm = lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip() if isinstance(t, str) else ""
TAGS = ("article", "inproceedings", "incollection", "book", "proceedings", "phdthesis", "mastersthesis")


def main(src, dst):
    rows = []
    ctx = etree.iterparse(gzip.open(src), events=("end",), tag=TAGS, load_dtd=True, resolve_entities=True, huge_tree=True)
    for _, el in ctx:
        t, y = el.find("title"), el.findtext("year")
        if t is not None and y and y.isdigit():
            nt = norm("".join(t.itertext()))
            if len(nt) > 15:
                rows.append((nt, int(y)))
        el.clear()
        while el.getprevious() is not None:
            del el.getparent()[0]
    df = pd.DataFrame(rows, columns=["nt", "year"]).drop_duplicates()
    df.to_parquet(dst)
    print(len(df), "title-year pairs;", df.nt.nunique(), "distinct titles")


if __name__ == "__main__":
    main(*sys.argv[1:3])
