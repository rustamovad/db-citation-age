"""Validate the pre-2015 Crossref lists (crossref2_*) against OpenAlex on papers that have both, and measure what they add where OpenAlex has nothing.
Writes results/crossref_pre2015_check.csv and prints a summary. Usage: python src/compare_crossref_pre2015.py"""
import numpy as np, pandas as pd
d = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key").set_index("dblp_key")
oa_p, oa_r = pd.read_parquet("data/clean/oa_papers.parquet"), pd.read_parquet("data/clean/oa_refs.parquet")
cr_p, cr_r = pd.read_parquet("data/clean/crossref2_papers.parquet"), pd.read_parquet("data/clean/crossref2_refs.parquet")
doi2key = {v.lower(): k for k, v in d.doi.dropna().items()}
oa_p["pid"] = oa_p.doi.str.lower().map(doi2key); oa_r["pid"] = oa_r.citing_doi.str.lower().map(doi2key)
cr_p["pid"] = cr_p.doi.str.replace("dblp:", "", regex=False); cr_r["pid"] = cr_r.citing_doi.str.replace("dblp:", "", regex=False)
rows = []
for pid, g in cr_r.groupby("pid"):
    pass
oa_n = oa_r.dropna(subset=["pid"]).groupby("pid").size(); cr_n = cr_r.groupby("pid").size()
oa_y = oa_r.dropna(subset=["pid"]).assign(y=lambda x: x.cited_year).groupby("pid").y.apply(lambda s: s.notna().mean())
cr_y = cr_r.groupby("pid").cited_year.apply(lambda s: s.notna().mean())
age = lambda r: (r.assign(cy=r.pid.map(d.year)).assign(a=lambda x: x.cy - x.cited_year).query("a >= 0 and a <= 100").groupby("pid").a.mean())
oa_m, cr_m = age(oa_r.dropna(subset=["pid"])), age(cr_r)
t = pd.DataFrame({"oa_n": oa_n, "cr_n": cr_n, "oa_yearshare": oa_y, "cr_yearshare": cr_y, "oa_maoc": oa_m, "cr_maoc": cr_m}).join(d[["venue", "year"]])
t["decade"] = t.year // 10 * 10
both = t.dropna(subset=["oa_n", "cr_n"])
print(f"Crossref pre-2015 lists: {len(cr_n)} papers; papers with both OpenAlex and Crossref: {len(both)}")
s = both.groupby("decade").agg(papers=("cr_n", "size"), oa_refs=("oa_n", "median"), cr_refs=("cr_n", "median"), oa_year=("oa_yearshare", "mean"), cr_year=("cr_yearshare", "mean"), oa_maoc=("oa_maoc", "mean"), cr_maoc=("cr_maoc", "mean"))
s["maoc_diff"] = s.cr_maoc - s.oa_maoc; s["cr_shorter_share"] = both.assign(sh=both.cr_n < 0.8 * both.oa_n).groupby("decade").sh.mean()
print(s.round(2))
s.to_csv("results/crossref_pre2015_check.csv")
sim = both[(both.cr_n.between(0.9 * both.oa_n, 1.1 * both.oa_n))]
print(f"similar length (0.9-1.1): {len(sim)} papers, mAoC Crossref - OpenAlex = {(sim.cr_maoc - sim.oa_maoc).mean():.2f} +/- {(sim.cr_maoc - sim.oa_maoc).std() / np.sqrt(len(sim)):.2f}")
new = t[t.oa_n.isna() & t.cr_n.notna()]
print(f"papers with a Crossref list and NO OpenAlex list: {len(new)}; by venue {new.venue.value_counts().to_dict()}; with >=5 dated refs: {(new.cr_n * new.cr_yearshare >= 5).sum()}")
