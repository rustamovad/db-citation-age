"""How much does the repair (GROBID / Crossref replacing truncated OpenAlex lists) change each venue's trend?
Usage: python src/repair_effect.py   (prints papers switched and per-venue yearly refs/paper, %old, mAoC before vs after)"""
import sys
sys.path.insert(0, "src")
import pandas as pd
import clean as C

dblp, srcs = C.load()
base = {k: v for k, v in srcs.items() if k not in ("grobid", "crossref")}
runs = {"OpenAlex only": (base, None), "+ GROBID/Crossref repair": (srcs, C.REPAIR_RATIO)}
res = {}
for name, (S, ratio) in runs.items():
    P, R = C.merge_sources(dblp, S, repair_ratio=ratio)
    p, c, rep = C.clean(dblp, P, R)
    res[name] = (p, c); print(f"{name:28s} usable {rep['papers_final']} {rep['papers_by_source']}")
pa, ca = res["OpenAlex only"]; pb, cb = res["+ GROBID/Crossref repair"]
sw = pb[pb.source.isin(["grobid", "crossref"]) & pb.dblp_key.isin(pa[pa.source == "oa"].dblp_key)]
print("\nOpenAlex lists replaced:", len(sw), sw.groupby(["venue", "source"]).size().to_dict())
print("replaced by year:", sw.year.value_counts().sort_index().to_dict())


def trend(p, c, venues, y0=2010):
    x = c.merge(p[["dblp_key", "venue", "year"]], left_on="citing_pid", right_on="dblp_key")
    x = x[x.venue.isin(venues) & (x.year >= y0)]
    pp = x.groupby(["year", "citing_pid"]).agg(n=("aoc", "size"), old=("aoc", lambda a: (a >= 10).mean()), m=("aoc", "mean")).reset_index()
    return pp.groupby("year").agg(papers=("n", "size"), refs=("n", "mean"), old=("old", "mean"), mAoC=("m", "mean"))


for grp in (["VLDB"], ["SIGMOD"], ["ICDE"], ["PODS", "TODS"], ["EDBT", "ICDT", "VLDB Journal"]):
    a, b = trend(pa, ca, grp), trend(pb, cb, grp)
    t = pd.DataFrame({"papers": b.papers, "refs_OA": a.refs, "refs_rep": b.refs, "old_OA": a.old * 100, "old_rep": b.old * 100, "mAoC_OA": a.mAoC, "mAoC_rep": b.mAoC}).round(2)
    print("\n", "+".join(grp)); print(t.to_string())
pb.to_parquet("data/clean/papers_repaired.parquet"); cb.to_parquet("data/clean/citations_repaired.parquet")
