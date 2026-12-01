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
bad = [r for r in res if not r[3]]
print(f"\n{len(res) - len(bad)} of {len(res)} checks pass"); sys.exit(1 if bad else 0)
