"""Main analysis: Q1-Q7 (Singh et al. 2023 design) for database venues, N1-N4 (DB vs NLP, venues, post-2023, AI/ML share).
Writes tables to results/*.csv, figures to figures/*.png|pdf and headline numbers to results/headline.json.
Rules (project plan section 7): negative ages dropped, age <= 100, papers with >= 5 refs with a year; CAD = 1 - Gini of 20 age shares (Singh's code).
Usage: python src/analysis.py"""
import csv, json, re, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)
H = {}  # headline numbers
YMIN, YMAX = 1990, 2025
D = "external/CitationalAmnesia/dataset/"


def gini(x):  # Singh's cell 12
    x = np.asarray(x, float)
    tot = sum(np.abs(xi - x[i:]).sum() for i, xi in enumerate(x[:-1], 1))
    return tot / (len(x) ** 2 * x.mean())


def cad_theirs(ages):
    ages = np.asarray(ages)
    sub = ages[ages <= 20]
    if len(sub) == 0:
        return np.nan
    return 1 - gini([(sub == i).mean() for i in range(20)])


def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


# ------------------------------------------------------------------ load DB
P = pd.read_parquet("data/clean/papers.parquet")
C = pd.read_parquet("data/clean/citations.parquet")
C = C[C.aoc.between(0, 100) & C.cited_year.notna()].copy()
C["old"] = C.aoc >= 10
g = C.groupby("citing_pid")
pp = pd.DataFrame({"n": g.size(), "maoc": g.aoc.mean(), "old": g.old.mean(), "sd": g.aoc.std()})
pp["iqr"] = g.aoc.apply(lambda a: np.subtract(*np.percentile(a, [75, 25])))
P = P.merge(pp, left_on="pid", right_index=True)
P = P[(P.n >= 5) & P.year.between(YMIN, YMAX)].copy()
# Workshops and companion tracks (DBLP files them under the same key prefixes as the main conference): Appendix B, kept out of every main-text number
WS = P[P.track != "main"].copy(); P_alltracks = P.copy()
P = P[P.track == "main"].copy()
# CIDR is INCLUDED in the main sample (9 venues) since 5 Nov 2026 (488 usable papers, 91% of its realistic ceiling); P_nocidr keeps the old 8-venue sample for comparison (Appendix A)
CIDR = P[P.venue == "CIDR"].copy(); C_cidr = C[C.citing_pid.isin(CIDR.pid)].copy()
P_with_cidr = P.copy()
P_nocidr = P[P.venue != "CIDR"].copy()
C = C[C.citing_pid.isin(P.pid)]
P["incomplete"] = P.incomplete.fillna(False).astype(bool)
P["period"] = pd.cut(P.year, [1989, 1999, 2009, 2019, 2025], labels=["1990-99", "2000-09", "2010-19", "2020-25"])
C = C.merge(P[["pid", "venue", "group", "source", "incomplete"]].rename(columns={"pid": "citing_pid", "source": "psource"}), on="citing_pid")
H["db_papers"] = len(P); H["db_refs"] = len(C)
print("DB papers", len(P), "refs", len(C))

# ------------------------------------------------------------------ load ACL (Singh's data, same rules)
csv.field_size_limit(10 ** 9)
p2r = {r[0]: r[1:] for r in csv.reader(open(D + "s2_paper_keys_for_references.csv"))}
det = json.load(open(D + "s2_paper_keys_to_paper_details.json"))
cnt = json.load(open(D + "paperid_citationcount.json"))
yr = {k: int(v["year"]) for k, v in det.items() if v.get("year") not in (None, "None", "")}
rows, aclref = [], {}
for pid, refs in p2r.items():
    if pid not in yr or not (YMIN <= yr[pid] <= YMAX):
        continue
    ages = np.array([yr[pid] - yr[r] for r in refs if r in yr])
    ages = ages[(ages >= 0) & (ages <= 100)]
    if len(ages) >= 5:
        rows.append(dict(pid=pid, year=yr[pid], n=len(ages), maoc=ages.mean(), old=(ages >= 10).mean(), cc=cnt.get(pid)))
        aclref[pid] = ages
A = pd.DataFrame(rows)
H["acl_papers"] = len(A); H["acl_refs"] = int(sum(len(v) for v in aclref.values()))
print("ACL papers", len(A))
A["period"] = pd.cut(A.year, [1989, 1999, 2009, 2019, 2025], labels=["1990-99", "2000-09", "2010-19", "2020-25"])


def yearly(df, refs_by_paper, key="year"):
    out = []
    for y, d in df.groupby(key):
        allages = np.concatenate([refs_by_paper[p] for p in d.pid]) if refs_by_paper is not None else None
        out.append(dict(year=y, papers=len(d), refs=d.n.sum(), refs_per_paper=d.n.mean(), maoc=d.maoc.mean(), maoc_ci=ci(d.maoc),
                        median_maoc=d.maoc.median(), old_pooled=(allages >= 10).mean() if allages is not None else np.nan,
                        old_paper=d.old.mean(), old_ci=ci(d.old)))
    return pd.DataFrame(out)


db_ages = {k: v.values for k, v in C.groupby("citing_pid").aoc}
db_y = yearly(P, db_ages)
acl_y = yearly(A, aclref)
db_y["cad"] = [cad_theirs(np.concatenate([db_ages[p] for p in P[P.year == y].pid])) for y in db_y.year]
acl_y["cad"] = [cad_theirs(np.concatenate([aclref[p] for p in A[A.year == y].pid])) for y in acl_y.year]
db_y.to_csv("results/q2_db_yearly.csv", index=False); acl_y.to_csv("results/q2_acl_yearly.csv", index=False)

# ------------------------------------------------------------------ Q1 AoC distribution
def dist(ages, mx=30):
    ages = np.asarray(ages); return np.array([(ages == a).mean() for a in range(mx + 1)]) * 100


q1 = {}
for per in ["1990-99", "2000-09", "2010-19", "2020-25"]:
    a = C[C.citing_pid.isin(P[P.period == per].pid)].aoc.values
    q1[f"DB {per}"] = dist(a)
    q1[f"ACL {per}"] = dist(np.concatenate([aclref[p] for p in A[A.period == per].pid]))
q1["DB all"] = dist(C.aoc.values); q1["ACL all"] = dist(np.concatenate(list(aclref.values())))
q1 = pd.DataFrame(q1); q1.index.name = "age"; q1.to_csv("results/q1_aoc_distribution.csv")
for k in ["DB all", "ACL all"]:
    d = q1[k].values; pk = int(d.argmax()); hl = next((a for a in range(pk, 31) if d[a] <= d[pk] / 2), None)
    H[f"q1_{k}_peak"] = pk; H[f"q1_{k}_half_life"] = hl
H["q1_db_mean_aoc"] = float(C.aoc.mean()); H["q1_db_median_aoc"] = float(C.aoc.median()); H["q1_db_mode_aoc"] = int(C.aoc.mode()[0])
allacl = np.concatenate(list(aclref.values()))
H["q1_acl_mean_aoc"] = float(allacl.mean()); H["q1_acl_median_aoc"] = float(np.median(allacl))
H["q1_db_share_age_ge20"] = float((C.aoc >= 20).mean()); H["q1_acl_share_age_ge20"] = float((allacl >= 20).mean())

# ------------------------------------------------------------------ Q2 trend, sensitivity
def trend(df, col):
    d = df.dropna(subset=[col])
    rho, p = spearmanr(d.year, d[col]); tau, pt = kendalltau(d.year, d[col])
    slope = np.polyfit(d.year, d[col], 1)[0]
    return dict(spearman=rho, p=p, kendall=tau, slope_per_year=slope)


H["q2_db_maoc_trend"] = trend(db_y, "maoc"); H["q2_db_old_trend"] = trend(db_y, "old_pooled")
H["q2_acl_maoc_trend"] = trend(acl_y, "maoc"); H["q2_acl_old_trend"] = trend(acl_y, "old_pooled")
H["q2_db_maoc_trend_to2015"] = trend(db_y[db_y.year <= 2015], "maoc")
H["q2_db_maoc_trend_from2015"] = trend(db_y[db_y.year >= 2015], "maoc")
H["q2_db_old_overall_pooled"] = float(C.old.mean()); H["q2_acl_old_overall_pooled"] = float((allacl >= 10).mean())
H["q2_db_mean_maoc"] = float(P.maoc.mean()); H["q2_acl_mean_maoc"] = float(A.maoc.mean())

sens = {}
sens["all"] = P
sens["complete only"] = P[~P.incomplete]
sens["OpenAlex-sourced"] = P[P.source == "oa"]
sens["repaired (GROBID/Crossref)"] = P[P.source.isin(["grobid", "crossref"])]
sens["refs >= 15"] = P[P.n >= 15]
sens_rows = []
for k, d in sens.items():
    for y, dd in d.groupby("year"):
        sens_rows.append(dict(series=k, year=y, papers=len(dd), maoc=dd.maoc.mean(), old=dd.old.mean(), n_refs=dd.n.mean()))
sens = pd.DataFrame(sens_rows); sens.to_csv("results/q2_sensitivity.csv", index=False)

# source comparison inside the same venue-period (no source switch effect confounded with time)
sc = P[P.year >= 2018].groupby(["venue", "source"]).agg(papers=("pid", "size"), maoc=("maoc", "mean"), old=("old", "mean"), refs=("n", "mean")).reset_index()
sc.to_csv("results/q2_source_by_venue_2018plus.csv", index=False)

# ------------------------------------------------------------------ Q3 which old papers are cited
old = C[C.old]
cn = old.groupby("cited_id").size().sort_values(ascending=False)
H["q3_old_refs"] = int(len(old)); H["q3_distinct_old_works"] = int(len(cn))
H["q3_top1pct_share"] = float(cn.head(max(1, len(cn) // 100)).sum() / cn.sum())
H["q3_top10pct_share"] = float(cn.head(len(cn) // 10).sum() / cn.sum())
H["q3_old_works_cited_once"] = float((cn == 1).mean())
H["q3_gini_old_works"] = float(gini(cn.sort_values().values[: 20000]) if len(cn) < 20000 else np.nan)
meta = old.drop_duplicates("cited_id").set_index("cited_id")[["cited_title", "cited_year", "cited_venue"]]
top = pd.DataFrame({"citations": cn.head(40)}).join(meta)
top.to_csv("results/q3_top_old_cited.csv")
# concentration over time: share of old refs going to the 100 most cited old works of that period
rows = []
for per, d in old.merge(P[["pid", "period"]], left_on="citing_pid", right_on="pid").groupby("period", observed=True):
    c = d.groupby("cited_id").size().sort_values(ascending=False)
    rows.append(dict(period=per, old_refs=len(d), distinct=len(c), top100_share=c.head(100).sum() / c.sum(), top1pct_share=c.head(max(1, len(c) // 100)).sum() / c.sum()))
pd.DataFrame(rows).to_csv("results/q3_concentration_by_period.csv", index=False)
# how old: citing year decade vs the cited-year decade (matrix of shares)
mat = pd.crosstab(pd.cut(old.citing_year, [1989, 1999, 2009, 2019, 2025]), pd.cut(old.cited_year, [0, 1969, 1979, 1989, 1999, 2009, 2019, 2025]), normalize="index")
mat.to_csv("results/q3_old_cited_decade.csv")

# ------------------------------------------------------------------ Q4 references per paper, reference-year profile
H["q4_db_refs_per_paper_by_period"] = P.groupby("period", observed=True).n.mean().round(1).to_dict()
H["q4_acl_refs_per_paper_by_period"] = A.groupby("period", observed=True).n.mean().round(1).to_dict()
# corr between refs/paper and mAoC across papers within year (controls time)
P["z_n"] = P.groupby("year").n.transform(lambda s: (np.log(s) - np.log(s).mean()) / np.log(s).std())
P["z_m"] = P.groupby("year").maoc.transform(lambda s: (s - s.mean()) / s.std())
H["q4_corr_logrefs_maoc_within_year"] = float(P.z_n.corr(P.z_m))

# ------------------------------------------------------------------ Q5 CAD
# also paper-level Gini of per-paper mAoC (Singh Eq.3) for reference
def cad_eq3(m):
    m = np.asarray(m); return 1 - np.abs(m[:, None] - m[None, :]).sum() / (2 * len(m) ** 2 * m.mean())


db_y["cad_eq3"] = [cad_eq3(P[P.year == y].maoc.values[:3000]) for y in db_y.year]
acl_y["cad_eq3"] = [cad_eq3(A[A.year == y].maoc.values[:3000]) for y in acl_y.year]
db_y.to_csv("results/q2_db_yearly.csv", index=False); acl_y.to_csv("results/q2_acl_yearly.csv", index=False)
H["q5_db_cad_trend"] = trend(db_y, "cad"); H["q5_acl_cad_trend"] = trend(acl_y, "cad")
H["q5_db_cad_by_period"] = {per: float(cad_theirs(C[C.citing_pid.isin(P[P.period == per].pid)].aoc.values)) for per in ["1990-99", "2000-09", "2010-19", "2020-25"]}

# ------------------------------------------------------------------ Q6 venue
ven = P.groupby("venue").agg(papers=("pid", "size"), refs_per_paper=("n", "mean"), maoc=("maoc", "mean"), maoc_ci=("maoc", ci), old=("old", "mean")).round(3)
ven.to_csv("results/q6_venue.csv"); print(ven)
vp = P.groupby(["venue", "period"], observed=True).agg(papers=("pid", "size"), maoc=("maoc", "mean"), old=("old", "mean"), refs=("n", "mean")).reset_index()
vp.to_csv("results/q6_venue_period.csv", index=False)
cj = P.groupby(["type", "period"], observed=True).agg(papers=("pid", "size"), maoc=("maoc", "mean"), old=("old", "mean")).reset_index(); cj.to_csv("results/q6_conf_vs_journal.csv", index=False)
# controlling for period + refs: OLS of maoc on venue dummies + year (fixed effects)
import numpy.linalg as la
X = pd.get_dummies(P.venue, drop_first=False).astype(float)
X = X.drop(columns=["VLDB"]); X = pd.concat([X, pd.get_dummies(P.year, prefix="y", drop_first=True).astype(float)], axis=1); X.insert(0, "c", 1.0)
b, *_ = la.lstsq(X.values, P.maoc.values, rcond=None)
res = P.maoc.values - X.values @ b; s2 = res.var(ddof=X.shape[1]); cov = s2 * la.inv(X.values.T @ X.values)
fe = pd.DataFrame({"coef_vs_VLDB": b, "se": np.sqrt(np.diag(cov))}, index=X.columns).loc[[c for c in X.columns if not c.startswith("y_") and c != "c"]]
fe.round(3).to_csv("results/q6_venue_effect_year_fe.csv"); print(fe.round(2))
# pages as short/long proxy
def npages(s):
    m = re.match(r"(\d+)-(\d+)$", str(s)); return int(m.group(2)) - int(m.group(1)) + 1 if m else np.nan
P["pgs"] = P.pages.map(npages)
P["length"] = pd.cut(P.pgs, [0, 4, 8, 12, 1000], labels=["<=4", "5-8", "9-12", ">12"])
ln = P.groupby("length", observed=True).agg(papers=("pid", "size"), maoc=("maoc", "mean"), old=("old", "mean"), refs=("n", "mean")).round(3); ln.to_csv("results/q6_length.csv"); print(ln)

# ------------------------------------------------------------------ Q7 citation-count buckets
bins = [-1, 0, 9, 49, 99, 499, 999, 1999, 10 ** 6]; labs = ["0", "1-9", "10-49", "50-99", "100-499", "500-999", "1000-1999", "2000+"]
rows = []
for name, df, ref in (("DB", P.dropna(subset=["citation_count"]).assign(cc=lambda d: d.citation_count), db_ages), ("ACL", A.dropna(subset=["cc"]), aclref)):
    df = df.copy(); df["bucket"] = pd.cut(df.cc, bins, labels=labs)
    for b_, d in df.groupby("bucket", observed=True):
        rows.append(dict(field=name, bucket=b_, papers=len(d), maoc=d.maoc.mean(), old=d.old.mean(), cad=cad_theirs(np.concatenate([ref[p] for p in d.pid])) if len(d) > 5 else np.nan))
q7 = pd.DataFrame(rows); q7.to_csv("results/q7_citation_buckets.csv", index=False); print(q7.round(3))
# within-year-and-venue partial association: rank of citation_count vs maoc (z within year)
d = P.dropna(subset=["citation_count"]).copy()
d["cc_rank"] = d.groupby("year").citation_count.rank(pct=True)
H["q7_db_spearman_cc_maoc_within_year"] = float(spearmanr(d.cc_rank, d.z_m)[0])
H["q7_db_spearman_cc_old_within_year"] = float(spearmanr(d.cc_rank, d.groupby("year").old.rank(pct=True))[0])
d2 = d[d.year.between(2005, 2019)]
H["q7_db_spearman_cc_maoc_2005_2019"] = float(spearmanr(d2.cc_rank, d2.z_m)[0])

# ------------------------------------------------------------------ N3 post-2023
n3 = P[P.year >= 2018].groupby(["year", "source"]).agg(papers=("pid", "size"), maoc=("maoc", "mean"), old=("old", "mean"), refs=("n", "mean")).reset_index()
n3.to_csv("results/n3_recent_by_source.csv", index=False)
H["n3_share_incomplete_2023_25"] = float(P[P.year >= 2023].incomplete.mean())
H["n3_maoc_2018_22_vs_2023_25"] = [float(P[P.year.between(2018, 2022)].maoc.mean()), float(P[P.year >= 2023].maoc.mean())]
H["n3_old_2018_22_vs_2023_25"] = [float(P[P.year.between(2018, 2022)].old.mean()), float(P[P.year >= 2023].old.mean())]
H["n3_refs_2018_22_vs_2023_25"] = [float(P[P.year.between(2018, 2022)].n.mean()), float(P[P.year >= 2023].n.mean())]

# ------------------------------------------------------------------ N4 AI/ML share
DBV = r"sigmod|very large data|vldb|international conference on data engineering|extending database|innovative data systems|principles of database|database theory|transactions on database|data management|sigmod record|knowledge and data engineering|database systems|dasfaa|database|data engineering"
MLV = r"neural information|icml|machine learning|learning representations|iclr|aaai|ijcai|artificial intelligence|cvpr|computer vision|\bacl\b|emnlp|naacl|computational linguistics|natural language|pattern recognition|neurips|nips"
DMV = r"knowledge discovery|kdd|data mining|icdm|world wide web|www|wsdm|cikm|sigir|information retrieval|recommender"
SYSV = r"osdi|sosp|eurosys|usenix|sigcomm|nsdi|asplos|isca|socc|operating systems|computer systems|networking|architecture|distributed|cloud computing|supercomputing"
THV = r"stoc|focs|soda|icalp|journal of the acm|siam|theoretical computer|algorithms|automata|logic|mathematical"
def vgroup(v):
    if not isinstance(v, str) or not v.strip(): return "unknown"
    s = v.lower()
    if "arxiv" in s: return "arXiv"
    if re.search(DBV, s): return "database"
    if re.search(MLV, s): return "AI/ML/NLP/CV"
    if re.search(DMV, s): return "data mining/web/IR"
    if re.search(SYSV, s): return "systems"
    if re.search(THV, s): return "theory"
    if re.search(r"lecture notes|springer|elsevier|ebooks|book|press|chapter", s): return "book/LNCS"
    return "other"
vg = C.cited_venue.map(vgroup)
C["vgroup"] = vg
C = C.merge(P[["pid", "year"]].rename(columns={"pid": "citing_pid", "year": "cy2"}), on="citing_pid")
tab = pd.crosstab(C.cy2, C.vgroup, normalize="index") * 100
tab.to_csv("results/n4_cited_venue_group_share_all_refs.csv")
known = C[C.vgroup != "unknown"]
tabk = pd.crosstab(known.cy2, known.vgroup, normalize="index") * 100; tabk.to_csv("results/n4_cited_venue_group_share_known.csv")
H["n4_unknown_venue_share"] = float((C.vgroup == "unknown").mean())
H["n4_share_ml_known_by_period"] = {per: float((known[known.cy2.between(a, b)].vgroup == "AI/ML/NLP/CV").mean() * 100) for per, a, b in [("1990-99", 1990, 1999), ("2000-09", 2000, 2009), ("2010-19", 2010, 2019), ("2020-25", 2020, 2025)]}
H["n4_share_arxiv_by_period"] = {per: float((C[C.cy2.between(a, b)].vgroup == "arXiv").mean() * 100) for per, a, b in [("2010-19", 2010, 2019), ("2020-25", 2020, 2025)]}
# title-based ML proxy (independent of venue): cited titles
MLT = re.compile(r"\b(deep|neural|learn(ing|ed)?|transformer|bert|gpt|llm|language model|embedding|reinforcement|gan|attention|convolution|representation)\b", re.I)
ct = C.dropna(subset=["cited_title"]); ct = ct[ct.cited_title.str.len() > 5]
ct = ct.assign(ml=ct.cited_title.map(lambda t: bool(MLT.search(t))))
mt = ct.groupby("cy2").ml.mean() * 100; mt.to_csv("results/n4_cited_title_ml_share.csv")
H["n4_title_ml_share_by_period"] = {per: float(ct[ct.cy2.between(a, b)].ml.mean() * 100) for per, a, b in [("1990-99", 1990, 1999), ("2000-09", 2000, 2009), ("2010-19", 2010, 2019), ("2020-25", 2020, 2025)]}
# citing paper title ML flag
P["ml_title"] = P.title.fillna("").map(lambda t: bool(MLT.search(t)))
ml_share = P.groupby("year").ml_title.mean() * 100; ml_share.to_csv("results/n4_ml_titled_papers_share.csv")
H["n4_ml_titled_papers_share_by_period"] = P.groupby("period", observed=True).ml_title.mean().mul(100).round(1).to_dict()
mlg = P[P.year >= 2015].groupby(["ml_title"]).agg(papers=("pid", "size"), maoc=("maoc", "mean"), old=("old", "mean"), refs=("n", "mean")); mlg.to_csv("results/n4_ml_vs_nonml_papers_2015plus.csv"); print(mlg)
mly = P[P.year >= 2010].groupby(["year", "ml_title"]).agg(papers=("pid", "size"), maoc=("maoc", "mean"), old=("old", "mean")).reset_index(); mly.to_csv("results/n4_ml_vs_nonml_by_year.csv", index=False)
# decomposition of 2010 -> 2025 change in %old into within-group and mix effects (ML-titled vs not)
def decomp(y0, y1):
    a, b = P[P.year == y0], P[P.year == y1]
    sh0, sh1 = a.ml_title.mean(), b.ml_title.mean()
    o0 = a.groupby("ml_title").old.mean(); o1 = b.groupby("ml_title").old.mean()
    tot = b.old.mean() - a.old.mean()
    mix = (sh1 - sh0) * (o0.get(True, 0) - o0.get(False, 0))
    return dict(y0=y0, y1=y1, total=tot, mix=mix, within=tot - mix, ml_share0=sh0, ml_share1=sh1)
H["n4_decomp_old_2015_2025"] = decomp(2015, 2025); H["n4_decomp_old_2010_2020"] = decomp(2010, 2020)
# ML-flagged topic overall effect size at same year/venue (fixed-effect regression)
X = pd.get_dummies(P.venue, drop_first=True).astype(float); X = pd.concat([X, pd.get_dummies(P.year, prefix="y", drop_first=True).astype(float)], axis=1); X.insert(0, "ml", P.ml_title.astype(float)); X.insert(0, "c", 1.0)
b, *_ = la.lstsq(X.values, P.maoc.values, rcond=None); res = P.maoc.values - X.values @ b; cov = res.var(ddof=X.shape[1]) * la.inv(X.values.T @ X.values)
H["n4_ml_title_effect_on_maoc_years"] = [float(b[1]), float(np.sqrt(cov[1, 1]))]

# ------------------------------------------------------------------ N1: DB vs ACL
m = db_y.merge(acl_y, on="year", suffixes=("_db", "_acl"))
m.to_csv("results/n1_db_vs_acl_yearly.csv", index=False)
H["n1_mean_gap_maoc_db_minus_acl"] = float((m.maoc_db - m.maoc_acl).mean())
H["n1_gap_old_points"] = float(((m.old_pooled_db - m.old_pooled_acl) * 100).mean())
H["n1_gap_maoc_by_period"] = {per: float((m[m.year.between(a, b)].maoc_db - m[m.year.between(a, b)].maoc_acl).mean()) for per, a, b in [("1990-99", 1990, 1999), ("2000-09", 2000, 2009), ("2010-19", 2010, 2019), ("2020-25", 2020, 2025)]}
H["n1_year_corr_maoc"] = float(m.maoc_db.corr(m.maoc_acl))
H["n1_acl_old_by_period"] = {per: float((np.concatenate([aclref[p] for p in A[A.period == per].pid]) >= 10).mean() * 100) for per in ["1990-99", "2000-09", "2010-19", "2020-25"]}
H["n1_db_old_by_period"] = {per: float(C[C.citing_pid.isin(P[P.period == per].pid)].old.mean() * 100) for per in ["1990-99", "2000-09", "2010-19", "2020-25"]}


# ------------------------------------------------------------------ Q3b entity resolution of cited works
GENERIC = {"introduction", "preface", "foreword", "editorial", "keynote", "panel", "tutorial", "abstract", "references", "index", "untitled", "erratum", "errata", "book review", "bibliography", "discussion", "comments", "invited talk"}
normt = lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip() if isinstance(t, str) else ""
def work_key(row_title, cid):
    t = normt(row_title)
    if t and t not in GENERIC and (len(t.split()) >= 2 or len(t) >= 8) and len(t) >= 6:
        return "T:" + t
    return cid
old = C[C.old].copy()
_wm = pd.read_parquet("data/clean/cited_work_map.parquet").drop_duplicates("cited_id").set_index("cited_id").work_key   # src/entity_resolution.py: DOI, else title, plus fuzzy title pass
old["wk"] = old.cited_id.map(_wm).fillna(old.cited_id)
# several records of one work cite the same paper once; count each citing paper once per work
old = old.drop_duplicates(["citing_pid", "wk"])
cn2 = old.groupby("wk").size().sort_values(ascending=False)
H["q3er_old_refs_after_merge"] = int(len(old)); H["q3er_distinct_before"] = int(len(cn)); H["q3er_distinct_after"] = int(len(cn2))
H["q3er_cited_once_after"] = float((cn2 == 1).mean()); H["q3er_top1pct_share_after"] = float(cn2.head(max(1, len(cn2) // 100)).sum() / cn2.sum()); H["q3er_top10pct_share_after"] = float(cn2.head(len(cn2) // 10).sum() / cn2.sum())
H["q3er_titleless_old_refs_share"] = float(old.cited_title.isna().mean())
meta2 = old.sort_values("cited_year").groupby("wk").agg(title=("cited_title", "first"), year_modal=("cited_year", lambda y: int(y.mode().iloc[0])), year_min=("cited_year", "min"), year_max=("cited_year", "max"), ids=("cited_id", "nunique"))
top2 = pd.DataFrame({"citing_papers": cn2.head(40)}).join(meta2); top2.to_csv("results/q3_top_old_cited_resolved.csv")
merged_groups = meta2[meta2.ids > 1]
H["q3er_works_with_several_records"] = int(len(merged_groups)); H["q3er_year_conflicts_gt3"] = int((merged_groups.year_max - merged_groups.year_min > 3).sum())
rows = []
for per, d in old.merge(P[["pid", "period"]], left_on="citing_pid", right_on="pid").groupby("period", observed=True):
    c = d.groupby("wk").size().sort_values(ascending=False)
    rows.append(dict(period=per, old_refs=len(d), distinct_works=len(c), top100_share=c.head(100).sum() / c.sum(), top1pct_share=c.head(max(1, len(c) // 100)).sum() / c.sum()))
pd.DataFrame(rows).to_csv("results/q3_concentration_by_period_resolved.csv", index=False)

# ------------------------------------------------------------------ Regression: mAoC ~ year + venue + ML + list length (+ source), cluster-robust by year
import statsmodels.formula.api as smf
R = P.copy()
R["t"] = (R.year - 1990) / 10.0                 # decades since 1990
R["t15"] = np.maximum(R.year - 2015, 0) / 10.0   # slope change at 2015
R["t20"] = np.maximum(R.year - 2020, 0) / 10.0   # slope change at 2020 (DB mAoC peaks in 2020)
R["ml"] = R.ml_title.astype(int) if "ml_title" in R else 0
R["loglen"] = np.log(R.n)
R["journal"] = (R.type == "journal").astype(int)
# dummies built by hand (the name C is our citations table, so patsy's C() is unavailable); reference levels VLDB and oa
VD = pd.get_dummies(R.venue).drop(columns="VLDB").astype(int); VD.columns = ["venue_" + c.replace(" ", "_") for c in VD.columns]
SD = pd.get_dummies(R.source).drop(columns="oa").astype(int); SD.columns = ["source_" + c for c in SD.columns]
R = pd.concat([R, VD, SD], axis=1); vt = " + ".join(VD.columns); st = " + ".join(SD.columns)
forms = {
    "M1 year": "t + t15 + t20",
    "M2 + venue": f"t + t15 + t20 + {vt}",
    "M3 + ML title": f"t + t15 + t20 + {vt} + ml",
    "M4 + list length": f"t + t15 + t20 + {vt} + ml + loglen",
    "M5 + source": f"t + t15 + t20 + {vt} + ml + loglen + {st}",
}
reg_rows = []
for dep in ("maoc", "old"):
    for name, rhs in forms.items():
        m = smf.ols(f"{dep} ~ {rhs}", data=R).fit(cov_type="cluster", cov_kwds={"groups": R.year})
        for term, b in m.params.items():
            reg_rows.append(dict(dep=dep, model=name, term=term, coef=b, se=m.bse[term], p=m.pvalues[term], n=int(m.nobs), r2=m.rsquared))
        for lab, expr in (("slope per decade 1990-2014", "t = 0"), ("slope per decade 2015-2019", "t + t15 = 0"), ("slope per decade 2020-2025", "t + t15 + t20 = 0")):
            pv = m.t_test(expr)
            reg_rows.append(dict(dep=dep, model=name, term=lab, coef=float(pv.effect[0]), se=float(pv.sd[0][0]), p=float(pv.pvalue), n=int(m.nobs), r2=m.rsquared))
reg = pd.DataFrame(reg_rows); reg.to_csv("results/regression_maoc_old.csv", index=False)
H["reg_m5_maoc"] = {r.term: [round(r.coef, 3), round(r.se, 3), round(r.p, 4)] for r in reg[(reg.dep == "maoc") & (reg.model == "M5 + source")].itertuples()}
H["reg_m5_old"] = {r.term: [round(r.coef, 4), round(r.se, 4), round(r.p, 4)] for r in reg[(reg.dep == "old") & (reg.model == "M5 + source")].itertuples()}
H["reg_r2"] = {f"{d}|{m}": round(v, 3) for (d, m), v in reg[reg.term == "t"].groupby(["dep", "model"]).r2.first().items()}
H["reg_slopes_maoc"] = {f"{r.model} | {r.term}": [round(r.coef, 3), round(r.se, 3), round(r.p, 4)] for r in reg[(reg.dep == "maoc") & reg.term.str.startswith("slope")].itertuples()}
H["reg_slopes_old"] = {f"{r.model} | {r.term}": [round(r.coef, 4), round(r.se, 4), round(r.p, 4)] for r in reg[(reg.dep == "old") & reg.term.str.startswith("slope")].itertuples()}

# ------------------------------------------------------------------ Subfields by title keyword (Singh et al.: keyword search in titles)
SUB = {
    "Query processing/optimization": r"query optimi|query process|\bjoins?\b|query plan|cardinality|query evaluation|selectivity",
    "Transactions/concurrency": r"transaction|concurren|isolation|serializab|\block|recovery|consensus|replicat",
    "Indexing/storage": r"\bindex|b-tree|b\+-tree|storage|\blsm|buffer|caching|\bcache|compression|columnar",
    "Data mining": r"\bmining|clustering|outlier|frequent|association rule|classification|\bpattern",
    "Machine learning/AI": MLT.pattern,
    "Graphs/RDF": r"\bgraphs?\b|subgraph|\brdf\b|sparql|knowledge graph|reachability|shortest path",
    "Streams/time series": r"\bstreams?\b|streaming|time series|continuous quer|sliding window",
    "Privacy/security": r"privacy|differential|secur|encrypt|trusted|oblivious",
    "Data integration/cleaning": r"integration|entity resolution|record linkage|data cleaning|data quality|schema matching|deduplicat|wrangling",
    "XML/semistructured": r"\bxml\b|xpath|xquery|semistructured|semi-structured|\bjson\b",
    "Spatial/temporal": r"spatial|trajector|moving object|geograph|temporal|location",
    "Crowdsourcing/HCI": r"crowd|human|interactive|visuali",
    "Theory/logic": r"datalog|first-order|complexity|conjunctive quer|constraint|dependenc|\bchase\b|containment|\blogic|expressiv|decidab|tractab",
    "Distributed/cloud": r"distributed|\bcloud|parallel|serverless|mapreduce|hadoop|\bspark\b|disaggregat",
    "LLM/foundation models": r"language model|\bllms?\b|\bgpt|foundation model|text-to-sql|prompt|large language",
}
sub_rows = []
tit = P.title.fillna("").str.lower()
for name, rx in SUB.items():
    m_ = tit.str.contains(rx, regex=True, flags=re.I)
    for per, d in P[m_].groupby("period", observed=True):
        sub_rows.append(dict(subfield=name, period=per, papers=len(d), maoc=d.maoc.mean(), old=d.old.mean(), refs=d.n.mean()))
    sub_rows.append(dict(subfield=name, period="all", papers=int(m_.sum()), maoc=P[m_].maoc.mean(), old=P[m_].old.mean(), refs=P[m_].n.mean()))
sub = pd.DataFrame(sub_rows); sub.to_csv("results/q_subfield_by_period.csv", index=False)
# adjusted effect of each subfield: mAoC ~ year FE + venue FE + subfield flag
YD = pd.get_dummies(R.year, prefix="yr", drop_first=True).astype(int); R = pd.concat([R, YD], axis=1)
sub_eff = []
for name, rx in SUB.items():
    R["sf"] = tit.str.contains(rx, regex=True, flags=re.I).astype(int).values
    m = smf.ols(f"maoc ~ sf + {vt} + " + " + ".join(YD.columns), data=R).fit(cov_type="HC1")
    sub_eff.append(dict(subfield=name, papers=int(R.sf.sum()), effect_years=m.params["sf"], se=m.bse["sf"]))
sub_eff = pd.DataFrame(sub_eff).sort_values("effect_years"); sub_eff.to_csv("results/q_subfield_adjusted_effect.csv", index=False); print(sub_eff.round(2))

# ------------------------------------------------------------------ Appendix A: CIDR
cd = pd.read_parquet("data/clean/dblp_papers.parquet"); cd = cd[cd.venue == "CIDR"]
cp = CIDR.assign(period=pd.cut(CIDR.year, [1989, 1999, 2009, 2019, 2025], labels=["1990-99", "2000-09", "2010-19", "2020-25"]))
ap = cd.assign(period=pd.cut(cd.year, [1989, 1999, 2009, 2019, 2025], labels=["1990-99", "2000-09", "2010-19", "2020-25"])).groupby("period", observed=True).size().rename("dblp_papers").to_frame().join(
    cp.groupby("period", observed=True).agg(usable=("pid", "size"), maoc=("maoc", "mean"), old=("old", "mean"), refs=("n", "mean"))); ap["coverage"] = ap.usable / ap.dblp_papers
ap.to_csv("results/appendixA_cidr.csv"); print(ap.round(3))
H["cidr_dblp_papers"] = int(len(cd)); H["cidr_usable"] = int(len(CIDR)); H["cidr_mean_maoc"] = float(CIDR.maoc.mean()); H["cidr_old"] = float(CIDR.old.mean())
yw = P.groupby("year").maoc.mean() - P_nocidr.groupby("year").maoc.mean()
H["cidr_effect_on_yearly_maoc_max_abs"] = float(yw.abs().max()); H["cidr_effect_on_overall_mean_maoc"] = float(P.maoc.mean() - P_nocidr.maoc.mean())
# ------------------------------------------------------------------ Appendix B: workshop / companion tracks
dall = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key").merge(pd.read_parquet("data/clean/dblp_tracks.parquet"), on="dblp_key")
tcount = dall.groupby(["venue", "track"]).size().unstack(fill_value=0); tcount.to_csv("results/appendixB_tracks_dblp_counts.csv")
WS["period"] = pd.cut(WS.year, [1989, 1999, 2009, 2019, 2025], labels=["1990-99", "2000-09", "2010-19", "2020-25"])
wsum = WS.groupby(["track", "period"], observed=True).agg(papers=("pid", "size"), maoc=("maoc", "mean"), old=("old", "mean"), refs=("n", "mean")).reset_index()
wmain = P.groupby("period", observed=True).agg(maoc_main=("maoc", "mean"), old_main=("old", "mean"), refs_main=("n", "mean")).reset_index()
wsum = wsum.merge(wmain, on="period"); wsum.to_csv("results/appendixB_tracks.csv", index=False); print(wsum.round(2))
wv = WS.groupby(["venue", "track"]).agg(papers=("pid", "size"), maoc=("maoc", "mean"), old=("old", "mean")).reset_index(); wv.to_csv("results/appendixB_tracks_by_venue.csv", index=False)
H["wsB_dblp_by_track"] = dall.track.value_counts().to_dict(); H["wsB_usable_by_track"] = P_alltracks.track.value_counts().to_dict()
H["wsB_mean_maoc"] = {"main": float(P.maoc.mean()), "workshop": float(WS[WS.track == "workshop"].maoc.mean()), "companion": float(WS[WS.track == "companion"].maoc.mean())}
H["wsB_old"] = {"main": float(P.old.mean()), "workshop": float(WS[WS.track == "workshop"].old.mean()), "companion": float(WS[WS.track == "companion"].old.mean())}
H["wsB_effect_overall_mean_maoc_if_included"] = float(P_alltracks.maoc.mean() - P.maoc.mean())
yw2 = P_alltracks.groupby("year").maoc.mean() - P.groupby("year").maoc.mean(); H["wsB_effect_yearly_max_abs"] = float(yw2.abs().max())
# regression: adding a workshop flag on all tracks (main-track coefficients stay comparable)
RW = P_alltracks.copy(); RW["t"] = (RW.year - 1990) / 10.0; RW["ws"] = (RW.track != "main").astype(int); RW["loglen"] = np.log(RW.n)
mw = smf.ols("maoc ~ t + ws + loglen", data=RW).fit(cov_type="cluster", cov_kwds={"groups": RW.year}); H["wsB_regression_ws_effect"] = [float(mw.params["ws"]), float(mw.bse["ws"])]

# ------------------------------------------------------------------ Coverage by paper length (why SIGMOD 1998-2002 looks "dark")
_d = dall[(dall.track == "main")].copy()
_d["usable"] = _d.dblp_key.isin(P.pid)
def _npg(s):
    m = re.match(r"(\d+)-(\d+)$", str(s)); return int(m.group(2)) - int(m.group(1)) + 1 if m else (1 if re.match(r"^\d+$", str(s)) else np.nan)
_d["pg"] = _d.pages.map(_npg); _d["short"] = _d.pg <= 4
_d["p5"] = _d.year // 5 * 5
cl = _d.groupby(["short"]).usable.agg(["mean", "size"]).rename(columns={"mean": "usable_share", "size": "papers"}); cl.to_csv("results/coverage_by_length.csv")
cv = _d[~_d.short].groupby(["venue", "p5"]).usable.mean().unstack().round(3); cv.to_csv("results/coverage_by_venue_period_papers_over4pages.csv")
sg = _d[(_d.venue == "SIGMOD") & _d.year.between(1998, 2002)]; sg = sg.assign(b=pd.cut(sg.pg, [0, 3, 6, 1000], labels=["1-3 pages", "4-6", ">6"]))
sgt = sg.groupby("b", observed=True).usable.agg(["mean", "size"]); sgt.to_csv("results/coverage_sigmod_1998_2002_by_length.csv")
H["cov_short_share_of_unusable"] = float(_d[~_d.usable].short.mean()); H["cov_usable_short"] = float(cl.loc[True, "usable_share"]); H["cov_usable_long"] = float(cl.loc[False, "usable_share"])
H["cov_sigmod_98_02"] = {str(k): [round(float(v["mean"]), 3), int(v["size"])] for k, v in sgt.iterrows()}
H["cov_over4_by_venue"] = {v: round(float(_d[(_d.venue == v) & ~_d.short].usable.mean()), 3) for v in _d.venue.unique()}
cidr_years = CIDR.groupby("year").size().to_dict(); H["cidr_usable_by_year"] = cidr_years

# ------------------------------------------------------------------ figures
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COL = {"DB": "#1f77b4", "ACL": "#d62728"}


def save(fig, name):
    fig.tight_layout(); fig.savefig(f"figures/{name}.png", dpi=170); fig.savefig(f"figures/{name}.pdf"); plt.close(fig)


# F1
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for k, c in (("DB all", COL["DB"]), ("ACL all", COL["ACL"])):
    ax[0].plot(q1.index, q1[k], color=c, label=k.split()[0], lw=2)
ax[0].set_xlabel("Age of citation (years)"); ax[0].set_ylabel("% of citations"); ax[0].legend(); ax[0].set_title("Q1: AoC distribution 1990-2025")
for per, ls in zip(["1990-99", "2000-09", "2010-19", "2020-25"], [":", "--", "-.", "-"]):
    ax[1].plot(q1.index, q1[f"DB {per}"], ls=ls, color=COL["DB"], label=per)
ax[1].set_xlabel("Age of citation (years)"); ax[1].legend(); ax[1].set_title("Database venues by period")
save(fig, "f01_aoc_distribution")
# F2 / F3
for col, cc, yl, name, ttl in (("maoc", "maoc_ci", "Mean mAoC (years)", "f02_maoc_trend", "Q2: mean age of citation"), ("old_pooled", None, "Share of citations >= 10 years old", "f03_old_trend", "Q2: share of old citations")):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for lab, d, c in (("Databases (9 venues)", db_y, COL["DB"]), ("NLP / ACL (Singh et al.)", acl_y, COL["ACL"])):
        ax.plot(d.year, d[col], marker="o", ms=3, color=c, label=lab)
        if cc: ax.fill_between(d.year, d[col] - d[cc], d[col] + d[cc], color=c, alpha=.15)
    ax.set_xlabel("Year of citing paper"); ax.set_ylabel(yl); ax.set_title(ttl); ax.legend()
    save(fig, name)
# F4 sensitivity
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for k, d in sens.groupby("series"):
    d = d[d.papers >= 30]
    ax[0].plot(d.year, d.maoc, label=k, lw=1.6); ax[1].plot(d.year, d.old * 100, label=k, lw=1.6)
ax[0].set_ylabel("Mean mAoC"); ax[1].set_ylabel("% old (mean of paper shares)"); ax[0].legend(fontsize=7); ax[0].set_title("Q2 sensitivity: subsets of papers"); ax[1].set_title("same, share old")
for a in ax: a.set_xlabel("Year")
save(fig, "f04_sensitivity")
# F5 refs per paper
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(db_y.year, db_y.refs_per_paper, color=COL["DB"], label="DB (all sources)"); ax.plot(acl_y.year, acl_y.refs_per_paper, color=COL["ACL"], label="ACL (S2 lists)")
for s, d in P.groupby("source"):
    t = d.groupby("year").n.mean(); ax.plot(t.index, t.values, lw=.8, ls="--", label=f"DB source: {s}")
ax.set_xlabel("Year"); ax.set_ylabel("References with a year per paper"); ax.legend(fontsize=7); ax.set_title("Q4: reference list length")
save(fig, "f05_refs_per_paper")
# F6 CAD
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(db_y.year, db_y.cad, color=COL["DB"], marker="o", ms=3, label="DB"); ax.plot(acl_y.year, acl_y.cad, color=COL["ACL"], marker="o", ms=3, label="ACL")
ax.set_xlabel("Year"); ax.set_ylabel("CAD = 1 - Gini of age shares (Singh code)"); ax.legend(); ax.set_title("Q5: citation age diversity")
save(fig, "f06_cad")
# F7 venues
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for v, d in P.groupby("venue"):
    t = d.groupby("year").agg(m=("maoc", "mean"), n=("pid", "size")); t = t[t.n >= 15]
    t5 = t.m.rolling(3, center=True, min_periods=1).mean()
    ax[0].plot(t5.index, t5.values, label=v, lw=1.4)
ax[0].legend(fontsize=6, ncol=2); ax[0].set_ylabel("mAoC (3-year smoothed)"); ax[0].set_title("Q6: venues over time")
vv = ven.sort_values("maoc"); ax[1].barh(vv.index, vv.maoc, xerr=vv.maoc_ci, color=COL["DB"]); ax[1].set_xlabel("Mean mAoC 1990-2025"); ax[1].set_title("Venue means (95% CI)")
save(fig, "f07_venues")
# F8 citation buckets
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for f, d in q7.groupby("field"):
    ax[0].plot(d.bucket.astype(str), d.maoc, marker="o", color=COL[f], label=f); ax[1].plot(d.bucket.astype(str), d.cad, marker="s", color=COL[f], label=f)
for a in ax: a.tick_params(axis="x", rotation=40); a.set_xlabel("Citations received by the paper")
ax[0].set_ylabel("Mean mAoC"); ax[1].set_ylabel("CAD"); ax[0].legend(); ax[0].set_title("Q7: highly cited papers"); ax[1].set_title("diversity")
save(fig, "f08_citation_buckets")
# F9 concentration of old citations
fig, ax = plt.subplots(figsize=(5, 3.8))
cs = np.sort(cn.values)[::-1].cumsum() / cn.sum(); x = np.arange(1, len(cs) + 1) / len(cs)
ax.plot(x * 100, cs * 100); ax.set_xscale("log"); ax.set_xlabel("Top x% of old cited works (log)"); ax.set_ylabel("% of old citations"); ax.set_title("Q3: concentration")
save(fig, "f09_old_concentration")
# F10 N4
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
tk = tabk[["database", "AI/ML/NLP/CV", "data mining/web/IR", "systems", "theory", "arXiv", "book/LNCS", "other"]]
ax[0].stackplot(tk.index, tk.T.values, labels=tk.columns); ax[0].legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4); ax[0].set_ylabel("% of references (venue known)"); ax[0].set_title("N4: venue group of cited work")
ax[1].plot(ml_share.index, ml_share.values, color="#9467bd", label="% DB papers with ML words in title"); ax[1].plot(mt.index, mt.values, color="#2ca02c", label="% cited titles with ML words"); ax[1].legend(fontsize=7); ax[1].set_title("N4: ML-related content, title proxy")
for a in ax: a.set_xlabel("Citing year")
save(fig, "f10_ai_ml_share")
# F11 ML vs non-ML papers
fig, ax = plt.subplots(figsize=(6, 3.6))
for flag, d in mly.groupby("ml_title"):
    ax.plot(d.year, d.maoc, marker="o", ms=3, label="ML-titled" if flag else "other");
ax.set_xlabel("Year"); ax.set_ylabel("Mean mAoC"); ax.legend(); ax.set_title("N4: ML-titled vs other DB papers")
save(fig, "f11_ml_vs_other")
# F12 recent
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for s, d in n3.groupby("source"):
    ax[0].plot(d.year, d.maoc, marker="o", ms=3, label=s); ax[1].plot(d.year, d["old"] * 100, marker="o", ms=3, label=s)
ax[0].set_ylabel("mAoC"); ax[1].set_ylabel("% old"); ax[0].legend(); ax[0].set_title("N3: 2018-2025 by reference source")
save(fig, "f12_recent_by_source")

# F13 subfield heat map
hp = sub[sub.period != "all"].pivot(index="subfield", columns="period", values="maoc"); hn = sub[sub.period != "all"].pivot(index="subfield", columns="period", values="papers")
hp = hp.where(hn >= 30); order = sub[sub.period == "all"].set_index("subfield").maoc.sort_values().index
hp = hp.loc[order]; hn = hn.loc[order]
fig, ax = plt.subplots(figsize=(7.5, 5))
im = ax.imshow(hp.values, aspect="auto", cmap="viridis"); ax.set_xticks(range(hp.shape[1]), hp.columns); ax.set_yticks(range(len(hp)), hp.index)
for i in range(hp.shape[0]):
    for j in range(hp.shape[1]):
        if not np.isnan(hp.values[i, j]): ax.text(j, i, f"{hp.values[i, j]:.1f}\n(n={int(hn.values[i, j])})", ha="center", va="center", fontsize=6, color="white" if hp.values[i, j] < np.nanmean(hp.values) else "black")
fig.colorbar(im, label="Mean mAoC (years)"); ax.set_title("Subfields by title keyword: mean mAoC (cells with >= 30 papers)")
save(fig, "f13_subfields")
# F14 regression coefficients (model M5, mAoC)
r5 = reg[(reg.dep == "maoc") & (reg.model == "M5 + source")].copy()
terms = [t for t in r5.term if t not in ("Intercept",)]
r5 = r5[r5.term.isin(terms)].copy(); r5["label"] = r5.term.str.replace("venue_", "venue: ").str.replace("source_", "source: ").str.replace("_", " ").replace({"ml": "ML word in title", "loglen": "log list length"})
r5 = r5[~r5.term.isin(["t", "t15", "t20"])].iloc[::-1]
fig, ax = plt.subplots(figsize=(7, 4.6)); ax.errorbar(r5.coef, range(len(r5)), xerr=1.96 * r5.se, fmt="o", ms=4, color=COL["DB"], capsize=2); ax.axvline(0, color="grey", lw=.8)
ax.set_yticks(range(len(r5)), r5.label); ax.set_xlabel("Effect on paper mAoC (years), 95% CI, SE clustered by year"); ax.set_title("Regression M5 on mAoC (reference: VLDB, OpenAlex)", fontsize=9)
save(fig, "f14_regression")
# F15 CIDR appendix
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].bar(ap.index.astype(str), ap.dblp_papers, color="#cccccc", label="in DBLP"); ax[0].bar(ap.index.astype(str), ap.usable, color=COL["DB"], label="usable"); ax[0].legend(); ax[0].set_title("CIDR coverage")
mp = P[P.venue != "CIDR"].groupby("period", observed=True).maoc.mean()
ax[1].plot(mp.index.astype(str), mp.values, marker="o", label="other 8 venues"); ax[1].plot(ap.index.astype(str), ap.maoc.values, marker="s", label="CIDR (usable papers only)"); ax[1].legend(); ax[1].set_ylabel("Mean mAoC"); ax[1].set_title("CIDR versus main sample")
save(fig, "f15_cidr_appendix")

def conv(o):
    if isinstance(o, dict): return {str(k): conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [conv(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if np.isnan(o) else round(float(o), 4)
    if isinstance(o, (np.integer,)): return int(o)
    return o


json.dump(conv(H), open("results/headline.json", "w"), indent=1)
print(json.dumps(conv(H), indent=1))
