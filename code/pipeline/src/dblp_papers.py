"""Step 1: stream the DBLP XML dump and keep papers from the target venues, 1990-2025.
Usage: python src/dblp_papers.py data/raw/dblp.xml.gz data/clean/dblp_papers.parquet
Venue keys are UNVERIFIED (plan, section 4): check each on dblp.org before trusting output."""
import gzip, sys
import pandas as pd
from lxml import etree

VENUES = {  # key prefix -> (venue, type, N2 group)
    "conf/sigmod/": ("SIGMOD", "conference", "core"),
    "journals/pacmmod/": ("SIGMOD", "conference", "core"),  # SIGMOD research papers from 2023; also holds PODS - see note
    "conf/vldb/": ("VLDB", "conference", "core"),
    "journals/pvldb/": ("VLDB", "conference", "core"),
    "conf/icde/": ("ICDE", "conference", "core"),
    "conf/edbt/": ("EDBT", "conference", "core"),
    "conf/cidr/": ("CIDR", "conference", "core"),
    "conf/pods/": ("PODS", "conference", "theory"),
    "conf/icdt/": ("ICDT", "conference", "theory"),
    "journals/tods/": ("TODS", "journal", "journal"),
    "journals/vldb/": ("VLDB Journal", "journal", "journal"),
}
SKIP_WORDS = ("proceedings", "keynote", "panel", "tutorial", "front matter", "editorial")


def main(src, dst):
    rows = []
    ctx = etree.iterparse(gzip.open(src), events=("end",), tag=("article", "inproceedings"),
                          load_dtd=True, resolve_entities=True, huge_tree=True)
    for _, el in ctx:
        key = el.get("key", "")
        for prefix, (venue, typ, group) in VENUES.items():
            if key.startswith(prefix):
                year = int(el.findtext("year") or 0)
                title = "".join(el.find("title").itertext()) if el.find("title") is not None else ""
                if 1990 <= year <= 2025 and not any(w in title.lower() for w in SKIP_WORDS):
                    doi = next((e.text.split("doi.org/")[1] for e in el.findall("ee")
                                if e.text and "doi.org/" in e.text), None)
                    rows.append(dict(dblp_key=key, title=title, year=year, venue=venue, type=typ,
                                     group=group, pages=el.findtext("pages"), doi=doi, ee=[e.text for e in el.findall("ee") if e.text],
                                     authors=[a.text for a in el.findall("author")]))
                break
        el.clear()
        while el.getprevious() is not None:
            del el.getparent()[0]
    df = pd.DataFrame(rows)
    df.to_parquet(dst)
    print(f"{len(df)} papers; with DOI: {df.doi.notna().mean():.1%}")
    print(df.pivot_table(index="venue", columns=(df.year // 5 * 5), values="dblp_key", aggfunc="count"))


if __name__ == "__main__":
    main(*sys.argv[1:3])
