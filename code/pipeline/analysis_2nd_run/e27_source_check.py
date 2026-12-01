"""E27: is the recent-reference rise (and the fall in 'same venue' citing) a data-source artefact? Reference lists come from different sources (OpenAlex, GROBID of the PDF, Crossref);
SIGMOD/VLDB papers move from ~95% OpenAlex (2012-17) to ~10-20% (2022-25). Run from project root after e26 (same loader)."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.path.insert(0, "2nd_run_of_improving/src"); import common as c, catdefs as K
R = c.OUT + "results/"
P, CC = c.load_db(); P = P.reset_index(drop=True)
g = CC.assign(rec=CC.aoc <= 2, old=CC.aoc >= 10, vk=CC.cited_venue.notna(), v9=CC.cited_venue.map(K.venue9).notna()).groupby("citing_pid").agg(rec_n=("rec", "sum"), old_n=("old", "sum"), vk=("vk", "mean"), v9=("v9", "sum"))
P = P.merge(g, left_on="pid", right_index=True)
pd.set_option("display.width", 200)
S = P[P.venue.isin(["SIGMOD", "VLDB"])].copy(); S["grp"] = np.where(S.source == "oa", "OpenAlex", "GROBID/Crossref/other"); S["yr3"] = pd.cut(S.year, [2011, 2014, 2017, 2020, 2022, 2025], labels=["2012-14", "2015-17", "2018-20", "2021-22", "2023-25"])
t = S.groupby(["grp", "yr3"], observed=True).agg(papers=("pid", "size"), refs=("n", "mean"), recent=("rec_n", "mean"), old=("old_n", "mean"), venue_known=("vk", "mean")).round(2)
t.to_csv(R + "e27_sigmod_vldb_by_source_year.csv"); print("SIGMOD+VLDB by source and period\n", t.to_string())
# same-source regression-free comparison: same year, different source
y = S[S.year.between(2019, 2022)].groupby(["year", "grp"]).agg(papers=("pid", "size"), refs=("n", "mean"), recent=("rec_n", "mean"), old=("old_n", "mean"), venue_known=("vk", "mean")).round(2); print("same years, different source\n", y.to_string())
# same comparison by community and period, OpenAlex-sourced papers only (consistent source over time)
O_ = P[P.source == "oa"].copy(); O_["per"] = pd.cut(O_.year, [1989, 1999, 2009, 2019, 2025], labels=["1990-99", "2000-09", "2010-19", "2020-25"]); O_["comm"] = O_.venue.map({"PODS": "Theory", "ICDT": "Theory", "SIGMOD": "Systems", "VLDB": "Systems", "ICDE": "Systems", "EDBT": "Systems", "CIDR": "Systems", "TODS": "Journals", "VLDB Journal": "Journals"})
to = O_.groupby(["comm", "per"], observed=True).agg(papers=("pid", "size"), refs=("n", "mean"), recent=("rec_n", "mean"), old=("old_n", "mean"), maoc=("maoc", "mean")).round(2); to.to_csv(R + "e27_oa_only_bands_comm_period.csv"); print("OpenAlex-sourced papers only\n", to.to_string())
# closedness among references with a known venue string only
CC = CC.merge(P[["pid", "venue", "year"]], left_on="citing_pid", right_on="pid"); CC["v9"] = CC.cited_venue.map(K.venue9)
CM = {"PODS": "Theory", "ICDT": "Theory", "SIGMOD": "Systems", "VLDB": "Systems", "ICDE": "Systems", "EDBT": "Systems", "CIDR": "Systems", "TODS": "Journals", "VLDB Journal": "Journals"}
K_ = CC[CC.cited_venue.notna()].copy(); K_["per"] = pd.cut(K_.year, [1989, 1999, 2009, 2019, 2025], labels=["1990-99", "2000-09", "2010-19", "2020-25"])
K_["to_theory"] = K_.v9.isin(["PODS", "ICDT"]); K_["to_systems"] = K_.v9.isin(["SIGMOD", "VLDB", "ICDE", "EDBT", "CIDR"]); K_["same_venue"] = K_.v9 == K_.venue
K_["comm"] = K_.venue.map(CM)
t6 = K_.groupby(["venue", "per"], observed=True).agg(refs_with_venue=("pid", "size"), nine=("v9", lambda s: s.notna().mean()), same_venue=("same_venue", "mean"), to_theory=("to_theory", "mean"), to_systems=("to_systems", "mean")).round(3)
t6.to_csv(R + "e27_closedness_known_venue.csv"); print(t6.to_string())
