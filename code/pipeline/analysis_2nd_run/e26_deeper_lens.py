"""E26: four checks on the venue story. Run from project root.
(1) references per paper by age band for every venue and period (counts, not only mean age/old share)
(2) the recent-reference rise in systems since ~2018: what is cited, and is it a data-source artefact
(4) author overlap between theory (PODS, ICDT) and systems venues: do the same authors cite differently in each?
(6) same-venue / same-community citing and self-citation (cited work matched to our own papers by title; authors known only for those)"""
import sys, re, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.path.insert(0, "2nd_run_of_improving/src"); import common as c
R = c.OUT + "results/"; rng = np.random.default_rng(26)
PER = [1989, 1999, 2009, 2019, 2025]; PL = ["1990-99", "2000-09", "2010-19", "2020-25"]
COMM = {"PODS": "Theory", "ICDT": "Theory", "SIGMOD": "Systems", "VLDB": "Systems", "ICDE": "Systems", "EDBT": "Systems", "CIDR": "Systems", "TODS": "Journals", "VLDB Journal": "Journals"}
P, CC = c.load_db(); P = P.reset_index(drop=True)
P["period"] = pd.cut(P.year, PER, labels=PL).astype(str); P["comm"] = P.venue.map(COMM)
CC["band"] = np.where(CC.aoc <= 2, "recent", np.where(CC.aoc <= 9, "middle", "old"))
B = CC.groupby(["citing_pid", "band"]).size().unstack(fill_value=0).rename(columns={"old": "old_n", "recent": "rec_n", "middle": "mid_n"})
P = P.merge(B, left_on="pid", right_index=True, how="left").fillna({"rec_n": 0, "mid_n": 0, "old_n": 0})
pd.set_option("display.width", 220)
# ---------- (1)
t1 = P.groupby(["venue", "period"]).agg(papers=("pid", "size"), refs=("n", "mean"), recent=("rec_n", "mean"), middle=("mid_n", "mean"), old=("old_n", "mean"), maoc=("maoc", "mean"), old_share=("old", "mean")).round(2).reset_index()
t1.to_csv(R + "e26_bands_venue_period.csv", index=False)
t1c = P.groupby(["comm", "period"]).agg(papers=("pid", "size"), refs=("n", "mean"), recent=("rec_n", "mean"), middle=("mid_n", "mean"), old=("old_n", "mean"), maoc=("maoc", "mean"), old_share=("old", "mean")).round(2).reset_index()
t1c.to_csv(R + "e26_bands_comm_period.csv", index=False); print("(1) by community and period\n", t1c.to_string(index=False))
# ratio-vs-count: how much of the fall in old SHARE is due to recent growth? counterfactual share if recent+middle stayed at the 1990s level
base = P[P.period == "1990-99"].groupby("comm")[["rec_n", "mid_n", "old_n"]].mean()
rows = []
for (cm, pe), d in P.groupby(["comm", "period"]):
    b = base.loc[cm]; o, m, r = d.old_n.mean(), d.mid_n.mean(), d.rec_n.mean()
    rows.append(dict(comm=cm, period=pe, old_share_actual=o / (o + m + r), old_share_if_young_refs_fixed_at_1990s=o / (o + b.mid_n + b.rec_n), old_share_1990s=b.old_n / b.sum()))
t1d = pd.DataFrame(rows).round(3); t1d.to_csv(R + "e26_counterfactual_old_share.csv", index=False); print(t1d.to_string(index=False))
# ---------- (2)
import catdefs as K
# ---------- (2) recent references (0-2 years) per paper, by year, for the five systems/theory venues; composition and source check
CC["cat"] = CC.cited_venue.map(K.cat); CC["arx"] = CC.cited_venue.fillna("").str.contains("arxiv|corr", case=False)
CC = CC.merge(P[["pid", "venue", "year", "source"]].rename(columns={"source": "psrc"}), left_on="citing_pid", right_on="pid")
rec = CC[CC.aoc <= 2]
yr = []
for v in ["SIGMOD", "VLDB", "ICDE", "EDBT", "PODS", "ICDT"]:
    for per, (a, b) in {"2013-17": (2013, 2017), "2021-25": (2021, 2025)}.items():
        d = rec[(rec.venue == v) & rec.year.between(a, b)]; npap = P[(P.venue == v) & P.year.between(a, b)].shape[0]
        comp = d.cat.value_counts() / npap
        yr.append(dict(venue=v, period=per, papers=npap, recent_per_paper=len(d) / npap, **{k: comp.get(k, 0) for k in ["Nine database venues", "Machine learning, AI, NLP, vision", "Data mining, web and IR", "Theory, algorithms, logic, math", "Systems, networks, architecture", "General CS venues, books and preprints", "Other database/data management", "Statistics, operations research, natural science", "Other", "Unknown"]}, arxiv=d.arx.sum() / npap))
t2 = pd.DataFrame(yr).round(2); t2.to_csv(R + "e26_recent_refs_composition.csv", index=False); print("(2) recent references per paper, by cited category\n", t2.T.to_string())
# source check: which data source gave the reference lists of the papers, by year, for SIGMOD and VLDB
sc = P[P.venue.isin(["SIGMOD", "VLDB"]) & (P.year >= 2012)].groupby(["year", "source"]).size().unstack(fill_value=0); sc = sc.div(sc.sum(axis=1), axis=0).round(2); sc.to_csv(R + "e26_source_by_year_sigmod_vldb.csv"); print(sc.to_string())
rs = P[P.venue.isin(["SIGMOD", "VLDB"]) & (P.year >= 2012)].groupby(["source", P.year >= 2019]).agg(papers=("pid", "size"), refs=("n", "mean"), recent=("rec_n", "mean"), old=("old_n", "mean")).round(2); rs.to_csv(R + "e26_source_check.csv"); print(rs.to_string())
# reference list length vs recent: does the recent count grow because lists grow? share of list that is recent
P["rec_share"] = P.rec_n / P.n
P["ep"] = np.where(P.year.between(2013, 2017), "2013-17", np.where(P.year >= 2021, "2021-25", "other"))
lst = P[P.venue.isin(["SIGMOD", "VLDB", "ICDE", "PODS", "ICDT"]) & (P.ep != "other")].groupby(["venue", "ep"]).agg(refs=("n", "mean"), rec_share=("rec_share", "mean")).round(3); print(lst.to_string()); lst.to_csv(R + "e26_list_length_recent_share.csv")
# ---------- (4) author overlap
A = P[["pid", "venue", "comm", "period", "year", "n", "maoc", "old", "old_n", "rec_n", "authors"]].explode("authors").rename(columns={"authors": "au"}).dropna(subset=["au"])
active = A.groupby("au").comm.agg(lambda s: set(s))
both = {a for a, s in active.items() if "Theory" in s and "Systems" in s}
print("(4) authors", len(active), "theory-active", sum("Theory" in s for s in active), "systems-active", sum("Systems" in s for s in active), "both", len(both))
P["has_both_author"] = P.pid.isin(A[A.au.isin(both)].pid)
t4 = P[P.comm.isin(["Theory", "Systems"])].groupby(["comm", "period", "has_both_author"]).agg(papers=("pid", "size"), maoc=("maoc", "mean"), old_n=("old_n", "mean"), rec_n=("rec_n", "mean")).round(2).reset_index()
t4.to_csv(R + "e26_authors_both_flag.csv", index=False); print(t4.to_string(index=False))
# within-author: author x period means in theory and in systems venues; paired differences (systems - theory), bootstrap over authors
Ab = A[A.au.isin(both) & A.comm.isin(["Theory", "Systems"])]
g = Ab.groupby(["au", "period", "comm"]).agg(maoc=("maoc", "mean"), old_n=("old_n", "mean"), rec_n=("rec_n", "mean"), k=("pid", "size")).reset_index()
w = g.pivot_table(index=["au", "period"], columns="comm", values=["maoc", "old_n", "rec_n"]).dropna()
rows = []
for f in ["maoc", "old_n", "rec_n"]:
    d = (w[(f, "Theory")] - w[(f, "Systems")]).rename("diff").reset_index()
    for scope, dd in [("all periods", d)] + [(p_, d[d.period == p_]) for p_ in PL]:
        if len(dd) < 15: continue
        per_au = dd.groupby("au")["diff"].mean(); bs = [per_au.sample(len(per_au), replace=True, random_state=int(rng.integers(1e9))).mean() for _ in range(500)]
        rows.append(dict(measure=f, scope=scope, author_period_pairs=len(dd), authors=len(per_au), theory_minus_systems=per_au.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
t4b = pd.DataFrame(rows).round(2); t4b.to_csv(R + "e26_within_author_gap.csv", index=False); print("within-author gap (same author, same period, theory minus systems venue)\n", t4b.to_string(index=False))
# the pooled gap, same periods, for comparison
pooled = P[P.comm.isin(["Theory", "Systems"])].groupby(["period", "comm"])[["maoc", "old_n", "rec_n"]].mean().round(2); print("pooled\n", pooled.to_string())
# ---------- (6) same-venue / same-community citing and self-citation
CC["v9"] = CC.cited_venue.map(K.venue9)
CC["same_venue"] = CC.v9 == CC.venue
CC["same_comm"] = CC.v9.map(COMM) == CC.comm_x if "comm_x" in CC else CC.v9.map(COMM) == CC.venue.map(COMM)
CC["period"] = pd.cut(CC.year, PER, labels=PL).astype(str)
t6 = CC.groupby(["venue", "period"]).agg(refs=("pid", "size"), in_nine_venues=("v9", lambda s: s.notna().mean()), same_venue=("same_venue", "mean"), same_community=("same_comm", "mean"), venue_known=("cited_venue", lambda s: s.notna().mean())).round(3).reset_index()
t6.to_csv(R + "e26_closedness_venue_period.csv", index=False); print("(6) closedness\n", t6.to_string(index=False))
# self-citation: match cited title+year to our papers, compare authors
normt = K.normt; idx = {}
AP = pd.read_parquet("data/clean/papers.parquet"); AP = AP[AP.track == "main"]
for t, y, au in zip(AP.title, AP.year, AP.authors):
    k = normt(t)
    if len(k) >= 25 and len(k.split()) >= 4: idx.setdefault(k, []).append((y, frozenset(au)))
pa = dict(zip(P.pid, P.authors.map(frozenset)))
def selfc(pid, t, y):
    h = idx.get(normt(t))
    if not h or y != y: return np.nan
    for yy, au in h:
        if abs(yy - y) <= 1: return float(len(au & pa[pid]) > 0)
    return np.nan
CC["self"] = [selfc(a, b, d) for a, b, d in zip(CC.citing_pid, CC.cited_title, CC.cited_year)]
CC["matched"] = CC["self"].notna()
t6b = CC.groupby(["venue", "period"]).agg(refs=("pid", "size"), matched_to_our_papers=("matched", "mean"), self_cite_of_matched=("self", "mean")).round(3).reset_index()
t6b["self_cite_of_all_refs_lower_bound"] = (t6b.matched_to_our_papers * t6b.self_cite_of_matched).round(3)
t6b.to_csv(R + "e26_selfcite_venue_period.csv", index=False); print("self-citation among references to our own papers\n", t6b.to_string(index=False))
old = CC[CC.old]; t6c = old.groupby(["comm" if "comm" in old else old.venue.map(COMM).rename("comm"), "period"]).agg(old_refs=("pid", "size"), matched=("matched", "mean"), self_of_matched=("self", "mean")).round(3)
print("old references only\n", t6c.to_string()); t6c.to_csv(R + "e26_selfcite_old_comm_period.csv")
