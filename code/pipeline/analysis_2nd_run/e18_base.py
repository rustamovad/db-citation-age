"""E18 base: one table of OLD citation pairs on the rebuilt identity map (v2, CIDR included), plus the matching of cited works to the nine database venues.
Pair = (citing paper, cited work), one per pair. Communities: Theory (PODS, ICDT), Systems (SIGMOD, VLDB, ICDE, EDBT, CIDR), Journals (TODS, VLDB Journal).
Writes 2nd_run_of_improving/data/e18_pairs.parquet. Run from the project root."""
import re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "2nd_run_of_improving/src"); import common as c
P, C = c.load_db()
COMM = {"PODS": "Theory", "ICDT": "Theory", "SIGMOD": "Systems", "VLDB": "Systems", "ICDE": "Systems", "EDBT": "Systems", "CIDR": "Systems", "TODS": "Journals", "VLDB Journal": "Journals"}
PER = [1989, 1999, 2009, 2019, 2025]; PL = ["1990-99", "2000-09", "2010-19", "2020-25"]
M = pd.read_parquet("2nd_run_of_improving/data/cited_work_map_v2.parquet").drop_duplicates("cited_id").set_index("cited_id").work_key
O = C[C.old].copy(); O["wk"] = O.cited_id.map(M).fillna(O.cited_id)
O = O.merge(P[["pid", "venue", "title"]].rename(columns={"title": "citing_title"}), left_on="citing_pid", right_on="pid")
from catdefs import normt
# index of our own papers (main track, nine venues): normalised title -> list of (year, venue)
AP = pd.read_parquet("data/clean/papers.parquet"); AP = AP[AP.track == "main"]
idx = {}
for t, y, v in zip(AP.title, AP.year, AP.venue):
    k = normt(t)
    if len(k) >= 25 and len(k.split()) >= 4: idx.setdefault(k, []).append((y, v))
from catdefs import venue9, cat, normt   # single copy of the venue / category rules (abbreviations and DBLP short names handled there)
O["cv"] = O.cited_venue.map(venue9); O["cc"] = O.cited_venue.map(cat)
def tmatch(t, y):
    k = normt(t); h = idx.get(k)
    if not h or not isinstance(y, (int, float)) or y != y: return None
    for yy, v in h:
        if abs(yy - y) <= 1: return v
O["tv"] = [tmatch(t, y) for t, y in zip(O.cited_title, O.cited_year)]
# work-level: venue from title match first, else from venue string; category likewise
W = O.groupby("wk").agg(tv=("tv", lambda s: s.dropna().mode().iloc[0] if s.notna().any() else None), cv=("cv", lambda s: s.dropna().mode().iloc[0] if s.notna().any() else None),
                         cc=("cc", lambda s: (s[s != "Unknown"].mode().iloc[0] if (s != "Unknown").any() else "Unknown")), year=("cited_year", lambda s: int(s.mode().iloc[0])),
                         title=("cited_title", lambda s: s.dropna().mode().iloc[0] if s.notna().any() else None))
W["venue9"] = W.tv.fillna(W.cv); W["category"] = np.where(W.venue9.notna(), "Nine database venues", W.cc)
O = O.merge(W[["venue9", "category", "year", "title"]].rename(columns={"year": "w_year", "title": "w_title"}), left_on="wk", right_index=True)
O = O.drop_duplicates(["citing_pid", "wk"])
O["comm"] = O.venue.map(COMM); O["period"] = pd.cut(O.citing_year, PER, labels=PL).astype(str)
O[["citing_pid", "wk", "venue", "comm", "period", "citing_year", "aoc", "source", "cited_year", "w_year", "w_title", "venue9", "category", "cited_venue", "cited_title"]].to_parquet("2nd_run_of_improving/data/e18_pairs.parquet")
print("old pairs", len(O), "works", O.wk.nunique(), "papers", O.citing_pid.nunique())
print("title-matched to nine venues (works):", int(W.tv.notna().sum()), " via venue string:", int((W.tv.isna() & W.cv.notna()).sum()), " share of pairs in nine venues:", round(O.venue9.notna().mean(), 3))
print(O.category.value_counts(normalize=True).round(3).to_string())
print("unknown venue share by source:", O.groupby("source").category.apply(lambda s: (s == "Unknown").mean()).round(3).to_dict())
