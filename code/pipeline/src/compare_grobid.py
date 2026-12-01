"""Sample test: GROBID (from the PDF) vs OpenAlex reference lists for papers both can cover.
Sample = VLDB papers with a direct vldb.org PDF link and OpenAlex refs, stratified by decade, plus the hand-checked VLDB papers (true counts known).
Usage: python src/compare_grobid.py [--per-decade N]   -> data/clean/grobid_vs_oa.csv, prints summary"""
import json, sys, re
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
import numpy as np, pandas as pd
sys.path.insert(0, "src")
import grobid_refs as G
from openalex import norm_title

N = int(sys.argv[sys.argv.index("--per-decade") + 1]) if "--per-decade" in sys.argv else 25
ee = pd.read_parquet("data/clean/dblp_papers_ee.parquet"); ee["doi"] = ee.doi.str.lower()
ee["url"] = ee.ee.map(G.pdf_url)
pap = pd.read_parquet("data/clean/papers.parquet")
oa_refs = pd.read_parquet("data/clean/oa_refs.parquet"); oa_refs["doi"] = oa_refs.citing_doi
cand = ee.merge(pap[pap.source == "oa"][["dblp_key"]], on="dblp_key").dropna(subset=["url", "doi"])
cand = cand[(cand.venue == "VLDB") & cand.url.str.contains("vldb.org")]
samp = pd.concat([g.sample(min(N, len(g)), random_state=2) for _, g in cand.groupby(cand.year // 10 * 10)])
hc = json.load(open("data/clean/handcheck_papers.json"))
hcdoi = {p["doi"]: p["id"] for p in hc if p["venue"] == "VLDB"}
extra = ee[ee.doi.isin(hcdoi) & ee.url.notna()]
samp = pd.concat([samp, extra]).drop_duplicates("dblp_key")
print(len(samp), "papers in sample (", len(extra), "hand-checked )", flush=True)
with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(G.work, zip(samp.dblp_key, samp.url)))
print(pd.Series([r[1].split()[0] for r in res]).value_counts().to_dict(), flush=True)


def match(g, o):
    """greedy title match; returns list of (g_idx, o_idx)"""
    used, pairs = set(), []
    for i, gt in enumerate(g):
        best, bj = 0, None
        for j, ot in enumerate(o):
            if j in used or not gt or not ot:
                continue
            r = 1.0 if gt == ot else SequenceMatcher(None, gt, ot).ratio()
            if r > best:
                best, bj = r, j
        if bj is not None and best >= 0.85:
            used.add(bj); pairs.append((i, bj))
    return pairs


truth = pd.read_csv("data/clean/handcheck_results.csv").set_index("id")
rows = []
for r in samp.itertuples():
    f = G.TEI / (r.dblp_key.replace("/", "_") + ".tei.xml")
    if not f.exists():
        continue
    g = [x for x in G.parse_tei(f)]
    o = oa_refs[oa_refs.doi == r.doi].drop_duplicates("cited_id")
    gt = [norm_title(x["cited_title"]) for x in g]; ot = [norm_title(t) for t in o.cited_title]
    pairs = match(gt, ot)
    yd = [g[i]["cited_year"] - int(o.cited_year.iloc[j]) for i, j in pairs if g[i]["cited_year"] and pd.notna(o.cited_year.iloc[j])]
    row = dict(key=r.dblp_key, year=r.year, n_g=len(g), n_oa=len(o), matched=len(pairs), g_only=len(g) - len(pairs), oa_only=len(o) - len(pairs),
               g_no_title=sum(1 for x in g if not x["cited_title"]), g_no_year=sum(1 for x in g if not x["cited_year"]),
               oa_no_year=int(o.cited_year.isna().sum()), year_eq=int(sum(d == 0 for d in yd)), year_n=len(yd), year_within1=int(sum(abs(d) <= 1 for d in yd)))
    pid = hcdoi.get(r.doi)
    if pid and pid in truth.index:
        row.update(hand_id=pid, pdf_true=truth.loc[pid, "pdf"], oa_genuine=truth.loc[pid, "genuine"])
    rows.append(row)
df = pd.DataFrame(rows); df.to_csv("data/clean/grobid_vs_oa.csv", index=False)
print("\n== papers compared:", len(df))
print(f"median refs  GROBID {df.n_g.median():.0f} | OpenAlex {df.n_oa.median():.0f}")
print(f"GROBID has more refs than OA in {np.mean(df.n_g > df.n_oa):.0%} of papers; fewer in {np.mean(df.n_g < df.n_oa):.0%}")
print(f"title-matched pairs: {df.matched.sum()} | of GROBID refs {df.matched.sum()/df.n_g.sum():.0%} matched | of OA refs {df.matched.sum()/df.n_oa.sum():.0%} matched")
print(f"GROBID-only {df.g_only.sum()} refs, OA-only {df.oa_only.sum()} refs")
print(f"missing year: GROBID {df.g_no_year.sum()/df.n_g.sum():.1%} | OA {df.oa_no_year.sum()/df.n_oa.sum():.1%}; GROBID missing title {df.g_no_title.sum()/df.n_g.sum():.1%}")
print(f"year agreement on matched pairs: equal {df.year_eq.sum()/df.year_n.sum():.1%}, within 1 yr {df.year_within1.sum()/df.year_n.sum():.1%} (n={df.year_n.sum()})")
print("by decade (median n_g / n_oa / matched share of OA):")
print(df.groupby(df.year // 10 * 10).apply(lambda x: pd.Series(dict(n=len(x), g=x.n_g.median(), oa=x.n_oa.median(), oa_in_g=x.matched.sum() / x.n_oa.sum(), g_in_oa=x.matched.sum() / x.n_g.sum()))).round(2).to_string())
h = df.dropna(subset=["hand_id"]) if "hand_id" in df else pd.DataFrame()
if len(h):
    print("\n== hand-checked papers (true PDF bibliography size known):")
    print(h[["hand_id", "year", "pdf_true", "n_g", "n_oa", "oa_genuine"]].to_string(index=False))
    print(f"mean |error| vs PDF count: GROBID {np.mean(abs(h.n_g - h.pdf_true)):.1f} | OpenAlex {np.mean(abs(h.n_oa - h.pdf_true)):.1f}")
