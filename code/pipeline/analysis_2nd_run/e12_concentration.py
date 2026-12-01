"""E12: concentration of OLD citations (cited work >= 10 years old at citing time), by period, venue and community.
Unit: (citing paper, cited work) pair, each work counted once per citing paper. Work identity: data/clean/cited_work_map.parquet
(DOI, else normalised title, + fuzzy pass; built by src/entity_resolution.py for main-track papers of 8 venues, CIDR excluded).
Volume control: every metric is computed on a fixed number N of pairs drawn without replacement (200 draws; mean and 2.5/97.5 percentiles).
Run from the project root: python 2nd_run_of_improving/src/e12_concentration.py"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "2nd_run_of_improving/src"); import common as c
OUT = c.OUT + "results/"
rng = np.random.default_rng(12)
P, C = c.load_db()
P = P[P.venue != "CIDR"].copy()
M = pd.read_parquet("data/clean/cited_work_map.parquet").drop_duplicates("cited_id").set_index("cited_id").work_key
O = C[(C.old) & C.citing_pid.isin(P.pid)].copy()
O["wk"] = O.cited_id.map(M)
O["resolved_kind"] = np.where(O.wk.isna(), "none", O.wk.str[:2])   # D: doi, T: title, else record id (mapped without key type)
O["wk"] = O.wk.fillna(O.cited_id)
O = O.merge(P[["pid", "venue", "type"]], left_on="citing_pid", right_on="pid")
O["period"] = pd.cut(O.citing_year, [1989, 1999, 2009, 2019, 2025], labels=["1990-99", "2000-09", "2010-19", "2020-25"])
O["comm"] = O.venue.map({"PODS": "Theory (PODS, ICDT)", "ICDT": "Theory (PODS, ICDT)", "SIGMOD": "Systems (SIGMOD, VLDB, ICDE, EDBT)", "VLDB": "Systems (SIGMOD, VLDB, ICDE, EDBT)",
                         "ICDE": "Systems (SIGMOD, VLDB, ICDE, EDBT)", "EDBT": "Systems (SIGMOD, VLDB, ICDE, EDBT)", "TODS": "Journals (TODS, VLDB Journal)", "VLDB Journal": "Journals (TODS, VLDB Journal)"})
O = O.drop_duplicates(["citing_pid", "wk"])   # one count per citing paper and work
print("old pairs", len(O), "distinct works", O.wk.nunique())

# ---- (1) identity check: how are old citation records resolved, by source and period
chk = O.groupby(["source", "period"], observed=True).apply(lambda d: pd.Series(dict(pairs=len(d), doi_key=(d.resolved_kind == "D:").mean(), title_key=(d.resolved_kind == "T:").mean(),
                                                                                  other_key=((d.resolved_kind != "D:") & (d.resolved_kind != "T:")).mean(), no_title=d.cited_title.isna().mean()))).reset_index()
chk.to_csv(OUT + "e12_identity_check.csv", index=False)
print(chk.round(3).to_string(index=False))


def metrics(wks):
    cnt = np.sort(np.unique(wks, return_counts=True)[1])[::-1]; n = cnt.sum(); p = cnt / n
    asc = cnt[::-1]; k = np.arange(1, len(asc) + 1)
    gini = (2 * (k * asc).sum() / (len(asc) * asc.sum())) - (len(asc) + 1) / len(asc)
    return dict(distinct_per_1000=1000 * len(cnt) / n, top10=cnt[:10].sum() / n, top100=cnt[:100].sum() / n, top1pct=cnt[:max(1, len(cnt) // 100)].sum() / n,
                gini=gini, eff_works_per_1000=1000 * (1 / (p ** 2).sum()) / n, cited_once=(cnt == 1).mean())


def rarefy(d, N, B=200):
    if len(d) < N:
        return None
    w = d.wk.values; res = [metrics(w[rng.choice(len(w), N, replace=False)]) for _ in range(B)]
    R = pd.DataFrame(res); return R.mean(), R.quantile(.025), R.quantile(.975)


def table(keys, N, label):
    rows = []
    for k, d in O.groupby(keys, observed=True):
        k = k if isinstance(k, tuple) else (k,)
        r = rarefy(d, N)
        base = dict(zip(keys, k), citing_papers=d.citing_pid.nunique(), old_pairs=len(d), N=N)
        if r is None:
            rows.append(dict(base, note="below N")); continue
        m, lo, hi = r
        rows.append(dict(base, **{f: m[f] for f in m.index}, **{f + "_lo": lo[f] for f in m.index}, **{f + "_hi": hi[f] for f in m.index}))
    T = pd.DataFrame(rows); T.to_csv(OUT + f"e12_{label}.csv", index=False); return T


cols = ["distinct_per_1000", "top10", "top100", "top1pct", "gini", "eff_works_per_1000", "cited_once"]
pd.set_option("display.width", 250)
T1 = table(["period"], 9000, "all_by_period"); print(T1[["period", "citing_papers", "old_pairs"] + cols].round(3).to_string(index=False))
T2 = table(["comm", "period"], 2000, "community_by_period"); print(T2[["comm", "period", "citing_papers", "old_pairs"] + [x for x in cols if x in T2]].round(3).to_string(index=False))
T3 = table(["venue", "period"], 450, "venue_by_period"); print(T3[["venue", "period", "citing_papers", "old_pairs"] + [x for x in cols if x in T3]].round(3).to_string(index=False))

# ---- (2) sensitivity: OpenAlex-sourced citing papers only; cited age window 10-30
N_S = 9000
OA = O[O.source == "oa"]
rows = []
for k, d in OA.groupby("period", observed=True):
    r = rarefy(d, N_S)
    if r: rows.append(dict(period=k, variant="OpenAlex-sourced citing papers only", N=N_S, **{f: r[0][f] for f in cols}))
O30 = O[O.aoc <= 30]
for k, d in O30.groupby("period", observed=True):
    r = rarefy(d, N_S)
    if r: rows.append(dict(period=k, variant="cited age 10-30 only", N=N_S, **{f: r[0][f] for f in cols}))
for k, d in O.groupby("period", observed=True):
    r = rarefy(d, N_S)
    if r: rows.append(dict(period=k, variant="all, N=N_S", N=N_S, **{f: r[0][f] for f in cols}))
O99 = O[O.cited_year <= 1999]   # fixed pool of works: published up to 1999, cited 10+ years later
for k, d in O99.groupby("period", observed=True):
    r = rarefy(d, 4000)
    if r: rows.append(dict(period=k, variant="cited work published <=1999 only (N=4000)", N=4000, **{f: r[0][f] for f in cols}))
S = pd.DataFrame(rows).sort_values(["variant", "period"]); S.to_csv(OUT + "e12_sensitivity.csv", index=False); print(S.round(3).to_string(index=False))

# ---- (3) persistence: overlap of the top-100 works between periods, and between venues within a period (full data, Jaccard)
def top(d, k=100):
    return set(d.groupby("wk").size().sort_values(ascending=False).head(k).index)
rows = []
per = ["1990-99", "2000-09", "2010-19", "2020-25"]
for grp, d in [("all", O)] + [(g, x) for g, x in O.groupby("comm")]:
    for a, b in zip(per[:-1], per[1:]):
        A, B = top(d[d.period == a]), top(d[d.period == b])
        rows.append(dict(group=grp, from_period=a, to_period=b, jaccard=len(A & B) / len(A | B), shared=len(A & B)))
J = pd.DataFrame(rows); J.to_csv(OUT + "e12_top100_persistence.csv", index=False); print(J.round(3).to_string(index=False))
vs = ["SIGMOD", "VLDB", "ICDE", "EDBT", "PODS", "ICDT"]; rows = []
for p_ in per:
    tops = {v: top(O[(O.period == p_) & (O.venue == v)], 50) for v in vs}
    for i, a in enumerate(vs):
        for b in vs[i + 1:]:
            rows.append(dict(period=p_, venue_a=a, venue_b=b, jaccard_top50=len(tops[a] & tops[b]) / len(tops[a] | tops[b])))
V = pd.DataFrame(rows); V.to_csv(OUT + "e12_venue_overlap_top50.csv", index=False)
print(V.pivot_table(index=["venue_a", "venue_b"], columns="period", values="jaccard_top50").round(2).to_string())

# ---- (4) persistent works: cited in all 4 periods, cited by both communities; save table with titles
cnt = O.groupby(["wk", "period"], observed=True).size().unstack(fill_value=0)
cc = O[O.comm.isin(["Theory (PODS, ICDT)", "Systems (SIGMOD, VLDB, ICDE, EDBT)"])].groupby(["wk", "comm"]).size().unstack(fill_value=0)
meta = O.sort_values("cited_year").groupby("wk").agg(title=("cited_title", lambda s: s.dropna().iloc[0] if s.notna().any() else None), year=("cited_year", lambda y: int(y.mode().iloc[0])))
W = cnt.join(cc, how="left").join(meta); W["total"] = cnt.sum(axis=1); W["periods_cited"] = (cnt >= 3).sum(axis=1)
W = W.sort_values("total", ascending=False); W.head(300).to_csv(OUT + "e12_top300_old_works.csv")
print(W.head(40)[["title", "year", "total", "periods_cited"]].to_string())
W[W.periods_cited == 4].head(100).to_csv(OUT + "e12_persistent_all_periods.csv")
print("works cited >=3 times in all 4 periods:", int((W.periods_cited == 4).sum()))
