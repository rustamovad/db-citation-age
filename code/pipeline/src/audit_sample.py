"""Spot-check helper: print random papers from the FINAL dataset with every reference we store, so you can compare with the real paper.
Usage: python src/audit_sample.py [-n 5] [--venue VLDB] [--source grobid] [--from 2020] [--to 2025] [--seed 1] [--paper conf/vldb/Foo20]
Writes notes/audit_sample.md as well. Columns per reference: index, cited year, age of citation, title (if stored), id (DOI / OpenAlex id / GROBID index) to look it up."""
import argparse
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("-n", type=int, default=5); ap.add_argument("--venue"); ap.add_argument("--source")
ap.add_argument("--from", dest="y0", type=int, default=1990); ap.add_argument("--to", dest="y1", type=int, default=2025)
ap.add_argument("--seed", type=int, default=1); ap.add_argument("--paper"); ap.add_argument("--incomplete", action="store_true")
a = ap.parse_args()
p = pd.read_parquet("data/clean/papers.parquet"); c = pd.read_parquet("data/clean/citations.parquet")
s2 = pd.read_parquet("data/clean/s2_counts.parquet").set_index("doi").s2_refcount
if a.paper:
    sel = p[p.dblp_key == a.paper]
else:
    q = p[(p.year >= a.y0) & (p.year <= a.y1)]
    if a.venue: q = q[q.venue == a.venue]
    if a.source: q = q[q.source == a.source]
    if a.incomplete: q = q[q.incomplete == True]
    sel = q.sample(min(a.n, len(q)), random_state=a.seed)
out = []
for r in sel.itertuples():
    refs = c[c.citing_pid == r.dblp_key].reset_index(drop=True)
    link = f"https://doi.org/{r.doi}" if isinstance(r.doi, str) else "(no DOI: search the title on dblp.org)"
    out.append(f"## {r.venue} {r.year} | {r.title}\nkey: {r.dblp_key} | source: {r.source} | stored refs after cleaning: {len(refs)} | "
               f"Semantic Scholar count: {s2.get(r.doi, 'n/a')} | stored/S2 ratio: {getattr(r, 'refs_s2_ratio', float('nan')):.2f} | flagged incomplete: {getattr(r, 'incomplete', None)}\n"
               f"open: {link} | dblp: https://dblp.org/rec/{r.dblp_key}\n")
    out += [f"{i+1:3d}. ({int(x.cited_year)}) AoC={int(x.aoc):2d}  {str(x.cited_title)[:80] if isinstance(x.cited_title, str) else '(no title stored)'}  | id: {str(x.cited_id)[:45]}" for i, x in refs.iterrows()]
    out.append("")
txt = "\n".join(out); print(txt); open("notes/audit_sample.md", "w").write(txt)
