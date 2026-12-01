#!/usr/bin/env python3
"""Recompute the headline results of the paper from the three released tables only (no network, no keys).
    python reproduce_from_release.py [path/to/release/data]
Needs: python >= 3.9, pandas, numpy, statsmodels.  Runtime: < 1 minute.
Prints each quantity next to the value reported in the paper and finishes with PASS/FAIL per line. Tolerance: the last printed digit.
Definitions (see DATA_DICTIONARY.md): dataset = papers with in_dataset == True (main track, >= 5 dated references, 1990-2025); age = citing year - cited year (0..100);
old = age >= 10; mean age of a year = mean over papers of the paper-level mean age (paper-level, as in Table 'yearly'); 'pooled' = over reference rows.
"""
import sys, os, re, json
import numpy as np, pandas as pd
import statsmodels.api as sm

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
P = pd.read_csv(os.path.join(D, "papers.csv")); R = pd.read_csv(os.path.join(D, "references.csv.gz")); O = pd.read_csv(os.path.join(D, "old_reference_pairs.csv.gz"))
OPEN = (P.exclusion_reason == "list_source_restricted").any()   # open-only tier: 363 papers with restricted list sources are absent
REF = {}
if OPEN:
    _e = pd.read_csv(os.path.join(D, "..", "results", "open_tier_effect.csv"), index_col=0); REF = _e.open_only_tier.to_dict()
    print("OPEN-ONLY TIER: values differ slightly from the paper (363 papers absent); a line passes if it equals the value expected for this tier (results/open_tier_effect.csv).\n")
dblp_main = P[(P.track == "main") & P.year.between(1990, 2025)]
P = P[P.in_dataset].copy()
P["old_pp"] = 100 * P.old_share
res = []
def check(name, got, want, nd):
    exp = REF.get(re.sub(r"\s+", " ", name).strip(), want) if OPEN else want
    ok = round(float(got), nd) == round(float(exp), nd)
    res.append((name, got, want, ok)); print(f"{'PASS' if ok else 'FAIL'}  {name:62s} got {float(got):>12.{nd}f}   paper {float(want):>12.{nd}f}" + (f"   open-tier expected {float(exp):>12.{nd}f}" if OPEN else ""))

check("papers in dataset", len(P), 21781, 0); check("reference rows", len(R), 686072, 0); check("DBLP main-track papers", len(dblp_main), 23832, 0)
check("coverage of DBLP main-track papers (%)", 100 * len(P) / len(dblp_main), 91.4, 1)
check("old reference rows", int(R.is_old.sum()), 196869, 0); check("distinct old cited works", R[R.is_old].cited_work_id.nunique(), 64167, 0); check("old paper-work pairs", len(O), 195961, 0)
y = P.groupby("year").mean_age_of_citation.mean(); yo = R.groupby(R.citing_dblp_key.map(P.set_index("dblp_key").year)).is_old.mean() * 100
for yr, m, o in [(1990, 5.40, 15.8), (2019, 9.17, 34.6), (2021, 8.82, 31.4), (2025, 8.94, 29.5)]:
    check(f"mean age {yr} (paper-level mean)", y[yr], m, 2); check(f"old share {yr} (pooled, %)", yo[yr], o, 1)
comm = P.assign(g=P.venue.map(lambda v: "theory" if v in ("PODS", "ICDT") else "journal" if v in ("TODS", "VLDB Journal") else "systems")).groupby(["period", "g"]).mean_age_of_citation.mean().unstack()
for pl, gap in [("1990-99", 0.8), ("2000-09", 1.9), ("2010-19", 2.7), ("2020-25", 5.4)]:
    check(f"theory minus systems gap {pl} (CIDR counted as systems)", comm.theory[pl] - comm.systems[pl], gap, 1)
vm = P.groupby("venue").mean_age_of_citation.mean()
for v, x in {"TODS": 9.9, "PODS": 9.6, "SIGMOD": 7.8, "VLDB": 7.4, "CIDR": 7.3}.items(): check(f"venue mean {v}", vm[v], x, 1)
def r2(d, yv, cols):
    X = pd.concat([pd.get_dummies(d[x].astype(str), drop_first=True) for x in cols], axis=1).astype(float); X.insert(0, "c", 1.0); return sm.OLS(d[yv].values, X.values).fit().rsquared
q = P[P.year >= 2015]
check("R2 venue, mean age, since 2015 (%)", 100 * r2(q, "mean_age_of_citation", ["venue"]), 9.8, 1); check("R2 year, mean age, all years (%)", 100 * r2(P, "mean_age_of_citation", ["year"]), 11.4, 1)
# regression M5 (paper-level mean age; SE clustered by year)
X = pd.DataFrame({"t": (P.year - 1990) / 10, "t15": np.maximum(P.year - 2015, 0) / 10, "t20": np.maximum(P.year - 2020, 0) / 10})
X = pd.concat([X, pd.get_dummies(P.venue).drop(columns="VLDB").astype(float), P.ml_title_flag.astype(float).rename("ml"), np.log(P.n_refs_kept).rename("loglen"), pd.get_dummies(P.reference_source).drop(columns="oa").astype(float)], axis=1)
X.insert(0, "const", 1.0)
m = sm.OLS(P.mean_age_of_citation.values, X.values).fit(cov_type="cluster", cov_kwds={"groups": P.year.values}); b = pd.Series(m.params, X.columns)
check("M5 R2", m.rsquared, 0.20, 2); check("M5 ML word in title", b["ml"], -1.83, 2); check("M5 doubling of list length", b["loglen"] * np.log(2), 0.42, 2)
check("M5 slope 1990-2014 per decade", b["t"], 1.37, 2); check("M5 slope 2015-19", b["t"] + b["t15"], 2.34, 2); check("M5 slope 2020-25", b["t"] + b["t15"] + b["t20"], -0.35, 2)
g = O.group_final.value_counts(normalize=True) * 100
for k, v in [("In database", 36.5), ("Neighbouring fields", 12.1), ("Theory CS, statistics, maths", 15.7), ("Other outside", 18.6), ("Placed by topic only", 14.1)]: check(f"old pairs: {k} (%)", g[k], v, 1)
# NLP/ACL benchmark (derived from Singh et al.'s dataset by s08a_acl_benchmark.py; shipped as benchmark_acl_yearly.csv)
Y = pd.read_csv(os.path.join(D, "benchmark_acl_yearly.csv")).set_index("citing_year")
check("ACL benchmark papers", Y.papers.sum(), 61228, 0); check("ACL benchmark reference rows", Y.refs.sum(), 1409444, 0)
check("ACL mean age 1990 (paper-level mean)", Y.mean_maoc[1990], 5.43, 2); check("ACL mean age 2021 (paper-level mean)", Y.mean_maoc[2021], 6.14, 2); check("ACL old share 2021 (pooled, %)", 100 * Y.old_share_pooled[2021], 17.3, 1)
# Figure 2 (Section 5.1): the citation-age distributions peak at two years (databases) and one year (NLP)
_acl = pd.read_csv(os.path.join(D, "benchmark_acl_age_counts.csv.gz")).groupby("age").n_refs.sum()
check("Fig 2 peak age of the database distribution (years)", R.age.value_counts().idxmax(), 2, 0); check("Fig 2 peak age of the ACL distribution (years)", _acl.idxmax(), 1, 0)
# Sections 6-7 and Figure 6: venues, journal ratio R_j, destinations (Tables 5-6), concentration of older works
SYS = ["SIGMOD", "VLDB", "ICDE", "EDBT", "CIDR"]
RV = R.merge(P[["dblp_key", "venue", "year", "period"]], left_on="citing_dblp_key", right_on="dblp_key")
for per, th, sy, jn in [("1990-99", 4.7, 2.7, 3.6), ("2020-25", 23.9, 10.2, 13.9)]:       # Figure 6 labels: pooled share of references that are >= 20 years old
    x = RV[RV.period == per]
    check(f"Fig 6 pooled share >= 20 years, theory venues {per} (%)", 100 * (x[x.venue.isin(["PODS", "ICDT"])].age >= 20).mean(), th, 1)
    check(f"Fig 6 pooled share >= 20 years, systems venues excl. CIDR {per} (%)", 100 * (x[x.venue.isin(SYS[:4])].age >= 20).mean(), sy, 1)
    check(f"Fig 6 pooled share >= 20 years, journals {per} (%)", 100 * (x[x.venue.isin(["TODS", "VLDB Journal"])].age >= 20).mean(), jn, 1)
def rj(j, end):                                      # centred five-year window (truncated at 2025), mean of paper-level mean ages
    d = P[P.year.between(end - 2, end + 2)]; th = d[d.venue.isin(["PODS", "ICDT"])].mean_age_of_citation.mean(); sy = d[d.venue.isin(SYS)].mean_age_of_citation.mean()
    return (d[d.venue == j].mean_age_of_citation.mean() - sy) / (th - sy)
for j, end, v in [("TODS", 2005, 0.98), ("TODS", 2015, 1.18), ("TODS", 2025, 0.78), ("VLDB Journal", 2005, 0.68), ("VLDB Journal", 2010, 0.68), ("VLDB Journal", 2015, 0.62), ("VLDB Journal", 2020, 0.42), ("VLDB Journal", 2025, 0.40)]: check(f"R_j {j} window centered on {end}", rj(j, end), v, 2)
for v, nref, nold, mage in [("SIGMOD", None, 19.1, 9.4), ("PODS", None, 17.1, 14.3)]:       # Section 6.4: 2025 endpoint of the centred 3-year average = 2024-2025
    d = P[(P.venue == v) & P.year.between(2024, 2025)]; r_ = RV[(RV.venue == v) & RV.year.between(2024, 2025)]
    check(f"old references per paper, {v}, 2025 endpoint", r_.is_old.sum() / len(d), nold, 1); check(f"mean age, {v}, 2025 endpoint", d.mean_age_of_citation.mean(), mage, 1)
s_ = P[(P.venue == "SIGMOD") & P.year.between(2022, 2025)]
check("SIGMOD 2022-25 mean list length", s_.n_refs_kept.mean(), 56.9, 1); check("SIGMOD 2022-25 mean list length, OpenAlex lists only", s_[s_.reference_source == "oa"].n_refs_kept.mean(), 48.0, 1)
cw = O.groupby("cited_work_id").size().sort_values(ascending=False); nw = len(cw)           # Section 7.3
check("top 1% of older works: share of pairs (%)", 100 * cw.head(int(round(nw * 0.01))).sum() / cw.sum(), 22, 0); check("top 10% of older works: share of pairs (%)", 100 * cw.head(int(round(nw * 0.10))).sum() / cw.sum(), 56, 0)
check("older works cited once (%)", 100 * (cw == 1).mean(), 65, 0)
vc = O.venue9.value_counts()                                                                    # Table 5
check("Table 5 systems conferences (pairs)", sum(vc.get(v, 0) for v in SYS), 46233, 0); check("Table 5 theory conferences (pairs)", sum(vc.get(v, 0) for v in ["PODS", "ICDT"]), 6211, 0); check("Table 5 database journals (pairs)", sum(vc.get(v, 0) for v in ["TODS", "VLDB Journal"]), 8261, 0)
check("Table 5 geospatial data management (pairs)", int((O.venue_subfield == "Spatial / GIS").sum()), 496, 0)
def dest(r):                                                                                    # Table 6 categories
    g, v = r.group_final, r.venue9
    if g == "In database": return "theory conf" if v in ("PODS", "ICDT") else "systems conf" if v in SYS else "db journals" if v in ("TODS", "VLDB Journal") else "other db"
    return {"Neighbouring fields": "neighboring", "Other outside": "other", "Placed by topic only": "topic", "Unclear": "unresolved", "Unknown venue": "unresolved"}.get(g, "theory cs")
O["dest"] = [dest(r) for r in O[["group_final", "venue9"]].itertuples(index=False)]
for grp, per, cat, v in [("Theory", "2020-25", "theory conf", 10.0), ("Systems", "2020-25", "systems conf", 24.1), ("Systems", "2020-25", "neighboring", 15.7), ("Systems", "1990-99", "neighboring", 3.5), ("Theory", "1990-99", "theory cs", 41.3), ("Systems", "2020-25", "theory cs", 11.6)]:
    x = O[(O.citing_community_label == grp) & (O.period == per)]; check(f"Table 6 {grp} citing {per}: {cat} (%)", 100 * (x.dest == cat).mean(), v, 1)
bad = [r for r in res if not r[3]]
print(f"\n{len(res) - len(bad)} of {len(res)} checks pass"); sys.exit(1 if bad else 0)
