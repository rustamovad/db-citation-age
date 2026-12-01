"""NLP same-pipeline rebuild, step 4: yearly age curves for the Anthology sample under the SAME rules as the DB pipeline (clean.py / analysis.py):
refs with a year, age 0..100 (cap-30 variant too), >= 5 such refs per paper, duplicate title+year inside a paper counted once.
Variants: oa (OpenAlex only), grobid (GROBID only), repair (DB rule: OpenAlex unless it has < 0.8 x GROBID's references, then GROBID), union (OpenAlex U GROBID,
deduplicated by normalised title + year), s2 (Singh et al.'s Semantic Scholar list for the SAME papers, matched by title + year, <= 2021).
Writes results/nlp_*.csv and figures/nlp_rebuild.png. Runs on whatever has been collected so far."""
import json, re, sys, csv
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "1st_run_of_improving/src")
import common as c

N = c.OUT + "data/nlp/"
norm = lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip() if isinstance(t, str) else ""
S = pd.read_parquet(N + "sample.parquet")[["aid", "year", "venue", "title"]].rename(columns={"aid": "pid"})
oa_p, oa_r = pd.read_parquet(N + "oa_papers.parquet"), pd.read_parquet(N + "oa_refs.parquet")
g_p, g_r = pd.read_parquet(N + "grobid_papers.parquet"), pd.read_parquet(N + "grobid_refs.parquet")
yr = S.set_index("pid").year


def prep(r):
    r = r.assign(citing_year=r.citing_pid.map(yr)).dropna(subset=["cited_year", "citing_year"])
    r = r.assign(aoc=(r.citing_year - r.cited_year).astype(int), t=r.cited_title.map(norm))
    r = r.drop_duplicates(["citing_pid", "cited_id"])
    r = r[~((r.t != "") & r.duplicated(["citing_pid", "t", "cited_year"]))]
    return r[(r.aoc >= 0) & (r.aoc <= 100)]


oa_r, g_r = prep(oa_r), prep(g_r)
n_oa = oa_p.set_index("pid").n_refs_returned; n_g = g_p.set_index("pid").n_refs_returned
# repair rule (clean.py): GROBID when OpenAlex holds < 0.8 x GROBID's references (raw counts, as in the DB pipeline)
use_g = {p for p in g_p.pid if n_g[p] > 0 and (p not in n_oa.index or n_oa[p] == 0 or n_oa[p] < 0.8 * n_g[p])}
rep = pd.concat([oa_r[~oa_r.citing_pid.isin(use_g)], g_r[g_r.citing_pid.isin(use_g)]])
# union by normalised title + year (references without a title keep their own id)
u = pd.concat([oa_r.assign(k=np.where(oa_r.t != "", oa_r.t + "|" + oa_r.cited_year.astype(int).astype(str), oa_r.cited_id)), g_r.assign(k=np.where(g_r.t != "", g_r.t + "|" + g_r.cited_year.astype(int).astype(str), g_r.cited_id))])
uni = u.drop_duplicates(["citing_pid", "k"])
# Singh et al.'s S2 lists for the same papers
csv.field_size_limit(10 ** 9)
p2r = {r[0]: r[1:] for r in csv.reader(open(c.D + "s2_paper_keys_for_references.csv"))}
det = json.load(open(c.D + "s2_paper_keys_to_paper_details.json"))
byt = {}
for k, v in det.items():
    if v.get("acl") and v.get("year") not in (None, "None", ""):
        byt.setdefault((norm(v.get("title")), int(v["year"])), k)
rows = []
for r in S[S.year <= 2021].itertuples():
    k = byt.get((norm(r.title), r.year))
    if k and k in p2r:
        for ref in p2r[k]:
            d = det.get(ref)
            if d and d.get("year") not in (None, "None", ""):
                rows.append(dict(citing_pid=r.pid, cited_id=ref, cited_year=int(d["year"]), cited_title=d.get("title"), aoc=r.year - int(d["year"])))
s2 = pd.DataFrame(rows); s2 = s2[(s2.aoc >= 0) & (s2.aoc <= 100)]
V = {"oa": oa_r, "grobid": g_r, "repair": rep, "union": uni, "s2": s2}


def per_paper(r, cap=100):
    r = r[r.aoc <= cap]; g = r.groupby("citing_pid")
    d = pd.DataFrame({"n": g.size(), "maoc": g.aoc.mean(), "old": g.aoc.apply(lambda a: (a >= 10).mean())})
    d = d[d.n >= 5]; d["year"] = d.index.map(yr); return d


out = []
for cap in (100, 30):
    for name, r in V.items():
        d = per_paper(r, cap)
        for y, x in d.groupby("year"):
            out.append(dict(variant=name, cap=cap, year=y, papers=len(x), maoc=x.maoc.mean(), old=x.old.mean(), refs_per_paper=x.n.mean()))
T = pd.DataFrame(out); T.to_csv(c.OUT + "results/nlp_rebuild_yearly.csv", index=False)
cov = S.groupby("year").size().rename("sampled").to_frame()
cov["oa_found"] = oa_p.groupby(oa_p.pid.map(yr)).size(); cov["oa_with_refs"] = oa_p[oa_p.n_refs_returned > 0].groupby(oa_p.pid.map(yr)).size()
cov["grobid_with_refs"] = g_p[g_p.n_refs_returned > 0].groupby(g_p.pid.map(yr)).size(); cov["repaired_by_grobid"] = pd.Series(list(use_g)).map(yr).value_counts()
cov["s2_matched"] = pd.Series(s2.citing_pid.unique()).map(yr).value_counts()
cov.fillna(0).astype(int).to_csv(c.OUT + "results/nlp_rebuild_coverage.csv")
pd.set_option("display.width", 200)
print(cov.fillna(0).astype(int).loc[[2000, 2005, 2010, 2014, 2017, 2019, 2021, 2023, 2025]].to_string())
w = T[T.cap == 100].pivot(index="year", columns="variant", values="maoc"); print(w.loc[[y for y in (2000, 2005, 2010, 2014, 2016, 2018, 2020, 2021, 2022, 2023, 2024, 2025) if y in w.index]].round(2).to_string())
# paired differences on papers present in BOTH sources
both = per_paper(oa_r).join(per_paper(g_r), lsuffix="_oa", rsuffix="_g", how="inner")
both["d"] = both.maoc_g - both.maoc_oa
print("paired GROBID - OpenAlex mAoC:", both.d.mean().round(3), "+-", (1.96 * both.d.std() / np.sqrt(len(both))).round(3), "n =", len(both))
both.groupby("year").d.agg(["mean", "size"]).to_csv(c.OUT + "results/nlp_rebuild_paired_grobid_minus_oa.csv")
# figure
DBy = pd.read_csv("results/q2_db_yearly.csv"); ACy = pd.read_csv("results/q2_acl_yearly.csv")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for a, cap in zip(ax, (100, 30)):
    if cap == 100:
        a.plot(DBy.year, DBy.maoc, color="#1f77b4", lw=2, label="databases (full set)")
    a.plot(ACy.year, ACy.maoc if cap == 100 else ACy.year * np.nan, color="#d95f02", lw=1.4, ls="--", label="NLP, Singh et al. (all Anthology)") if cap == 100 else None
    for name, col, lab in (("oa", "#d95f02", "NLP rebuild: OpenAlex"), ("repair", "#7b3294", "NLP rebuild: OpenAlex + GROBID repair (DB rule)"), ("grobid", "#2ca02c", "NLP rebuild: GROBID only")):
        d = T[(T.variant == name) & (T.cap == cap)]
        a.plot(d.year, d.maoc, color=col, lw=1.6, label=lab if cap == 100 else None)
    if cap == 30:
        P30, _ = c.load_db(30); a.plot(sorted(P30.year.unique()), P30.groupby("year").maoc.mean(), color="#1f77b4", lw=2)
    a.set_title("main rule (ages ≤ 100)" if cap == 100 else "Singh cap (ages ≤ 30)"); a.set_xlabel("Citing year"); a.set_ylabel("Mean age of references (years)"); a.spines[["top", "right"]].set_visible(False)
ax[0].legend(fontsize=7.5, frameon=False)
fig.tight_layout(); fig.savefig(c.OUT + "figures/nlp_rebuild.png", dpi=160)
