"""E24: venue-by-venue look at the Q6/RQ5 figure (mean age of citation, theory vs systems). Run from project root."""
import sys, re, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, statsmodels.formula.api as smf
sys.path.insert(0, "2nd_run_of_improving/src"); import common as c
R = c.OUT + "results/"; pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
src = open("2nd_run_of_improving/src/e18_base.py").read(); i = src.index("VR = ["); j = src.index("O[\"cv\"]"); exec(src[i:j])   # venue9(), cat()
P, CC = c.load_db(); P = P.reset_index(drop=True); P["t"] = P.title.fillna("").str.lower()
COMM = {"PODS": "Theory", "ICDT": "Theory", "SIGMOD": "Systems", "VLDB": "Systems", "ICDE": "Systems", "EDBT": "Systems", "CIDR": "Systems", "TODS": "Journals", "VLDB Journal": "Journals"}
P["comm"] = P.venue.map(COMM); P["per"] = pd.cut(P.year, [1989, 1999, 2009, 2019, 2025], labels=["1990-99", "2000-09", "2010-19", "2020-25"])
# A. the lines of the figure
S = {}
for v, d in P.groupby("venue"):
    t = d.groupby("year").agg(m=("maoc", "mean"), n=("pid", "size")); t = t[t.n >= 15]; S[v] = t.m.rolling(3, center=True, min_periods=1).mean()
S = pd.DataFrame(S); S.to_csv(R + "e24_figure_lines.csv"); print("A. smoothed mean age by venue, selected years"); print(S.loc[[1990, 1995, 1997, 2000, 2001, 2003, 2005, 2007, 2008, 2010, 2013, 2015, 2018, 2020, 2022, 2025]].round(1).to_string())
g = pd.DataFrame({"PODS-SIGMOD": S.PODS - S.SIGMOD, "ICDT-SIGMOD": S.ICDT - S.SIGMOD, "VLDBJ-SIGMOD": S["VLDB Journal"] - S.SIGMOD, "VLDBJ-PODS": S["VLDB Journal"] - S.PODS, "SIGMOD-VLDB": S.SIGMOD - S.VLDB, "SIGMOD-ICDE": S.SIGMOD - S.ICDE})
print("\ngaps (years):"); print(g.loc[[1990, 1995, 2000, 2003, 2005, 2007, 2009, 2011, 2013, 2015, 2018, 2020, 2023, 2025]].round(1).to_string())
print("years PODS-SIGMOD >1:", [y for y in g.index if g.loc[y, "PODS-SIGMOD"] > 1][:3], " >2:", [y for y in g.index if g.loc[y, "PODS-SIGMOD"] > 2][:3], " >3:", [y for y in g.index if g.loc[y, "PODS-SIGMOD"] > 3][:3])
# B. share of references by age band, per venue/period (paper-weighted pooled over references)
cc = CC.merge(P[["pid", "venue", "comm", "per", "year"]], left_on="citing_pid", right_on="pid"); cc["band"] = pd.cut(cc.aoc, [-1, 2, 9, 200], labels=["recent 0-2", "middle 3-9", "old 10+"])
b = cc.groupby(["venue", "per", "band"], observed=True).size().unstack(); b = b.div(b.sum(axis=1), axis=0) * 100
print("\nB. age bands (% of references), 1990-99 and 2020-25:"); print(b.round(0).loc[(slice(None), ["1990-99", "2020-25"]), :].to_string()); b.to_csv(R + "e24_age_bands_venue_period.csv")
# C. same-field vs other-field references
cc["cat"] = cc.cited_venue.map(cat); cc["is_db"] = (cc.cat == "Nine database venues")
k = cc[cc.cat != "Unknown"]
print("\nC1. share of references (venue known) going to the nine database venues, by community x period"); print((k.groupby(["comm", "per"], observed=True).is_db.mean().unstack() * 100).round(0).to_string())
print("C2. mean age of references: to the nine database venues vs elsewhere (venue known)"); print(k.groupby(["comm", "per", "is_db"], observed=True).aoc.mean().unstack().round(1).to_string())
print("C3. mean age by cited category, 2010-25, theory vs systems:"); print(k[k.year >= 2010].groupby(["cat", "comm"]).aoc.agg(["mean", "size"]).unstack().round(1).to_string())
# D. venue effects before and after topic controls
SUB = {"theory": r"datalog|first-order|complexity|conjunctive quer|constraint|dependenc|\bchase\b|containment|\blogic|expressiv|decidab|tractab", "qp": r"query optimi|query process|\bjoins?\b|query plan|cardinality|query evaluation|selectivity", "idx": r"\bindex|b-tree|storage|\blsm|buffer|caching|\bcache|compression|columnar",
       "txn": r"transaction|concurren|isolation|serializab|\block|recovery|consensus|replicat", "ml": r"\b(deep|neural|learn(ing|ed)?|transformer|bert|gpt|llm|language model|embedding|reinforcement|attention|representation)\b", "graph": r"\bgraphs?\b|subgraph|\brdf\b|sparql|reachability|shortest path", "stream": r"\bstreams?\b|streaming|time series", "priv": r"privacy|differential|secur|encrypt", "xml": r"\bxml\b|xpath|xquery|semistructured|semi-structured|\bjson\b", "mining": r"\bmining|clustering|outlier|frequent|association rule"}
for k_, rx in SUB.items(): P[k_] = P.t.str.contains(rx).astype(int)
P["loglen"] = np.log(P.n); P["vy"] = P.venue + P.year.astype(str)
topics = " + ".join(SUB); rows = []
for lab, sub in [("1990-2004", P[P.year <= 2004]), ("2010-2025", P[P.year >= 2010])]:
    for spec, f in [("year only", "maoc ~ C(venue, Treatment('VLDB')) + C(year)"), ("year + topics + log length", f"maoc ~ C(venue, Treatment('VLDB')) + C(year) + {topics} + loglen")]:
        m = smf.ols(f, sub).fit(cov_type="cluster", cov_kwds={"groups": sub.vy.factorize()[0]})
        for v in ["PODS", "ICDT", "SIGMOD", "TODS", "VLDB Journal", "EDBT", "ICDE", "CIDR"]:
            key = f"C(venue, Treatment('VLDB'))[T.{v}]"
            if key in m.params: rows.append(dict(period=lab, spec=spec, venue=v, gap_vs_VLDB=m.params[key], lo=m.conf_int().loc[key, 0], hi=m.conf_int().loc[key, 1]))
D = pd.DataFrame(rows); D.to_csv(R + "e24_venue_gap_topic_adjusted.csv", index=False)
print("\nD. gap in mean age vs VLDB (years), without and with topic and length controls"); print(D.pivot_table(index="venue", columns=["period", "spec"], values="gap_vs_VLDB").round(2).to_string())
# E. topic mix by venue and period
print("\nE. % of papers with title keywords, 2010-25, by venue"); print((P[P.year >= 2010].groupby("venue")[["theory", "qp", "idx", "txn", "ml", "graph", "priv"]].mean() * 100).round(0).to_string())
print("   same, 1990-2004"); print((P[P.year <= 2004].groupby("venue")[["theory", "qp", "idx", "txn", "ml", "graph", "priv"]].mean() * 100).round(0).to_string())
# F. VLDB Journal by year
VJ = P[P.venue == "VLDB Journal"].copy(); VJ["surv"] = VJ.t.str.contains(r"survey|overview|tutorial|state of the art|review|taxonom").astype(int); VJ["ext"] = VJ.t.str.contains(r"extended|special issue|invited|journal version").astype(int)
f = VJ.groupby("year").agg(n=("pid", "size"), maoc=("maoc", "mean"), refs=("n", "mean"), surv=("surv", "mean"), ext=("ext", "mean"), old=("old", "mean")); print("\nF. VLDB Journal by year"); print(f.loc[1993:2013].round(2).to_string())
print("VLDBJ mean age with and without survey-titled papers, 1990-99 / 2000-09 / 2010-19 / 2020-25:")
print(VJ.groupby("per", observed=True).apply(lambda d: pd.Series(dict(all=d.maoc.mean(), no_surv=d[d.surv == 0].maoc.mean(), n_surv=int(d.surv.sum())))).round(1).to_string())
