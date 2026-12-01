"""E19: studies 1 (field boundary), 2 (venue flow), 3 (lifetimes of classics), 4 (cohorts), 5 (memory windows), 9 (canon turnover). Uses e18_pairs.parquet."""
import sys, re, numpy as np, pandas as pd
sys.path.insert(0, "2nd_run_of_improving/src"); import common as c
R = c.OUT + "results/"; PL = ["1990-99", "2000-09", "2010-19", "2020-25"]; CM = ["Theory", "Systems", "Journals"]
O = pd.read_parquet("2nd_run_of_improving/data/e18_pairs.parquet"); P, C = c.load_db()
COMM = {"PODS": "Theory", "ICDT": "Theory", "SIGMOD": "Systems", "VLDB": "Systems", "ICDE": "Systems", "EDBT": "Systems", "CIDR": "Systems", "TODS": "Journals", "VLDB Journal": "Journals"}
P["comm"] = P.venue.map(COMM); P["period"] = pd.cut(P.year, [1989, 1999, 2009, 2019, 2025], labels=PL).astype(str)
den_cp = P.groupby(["comm", "period"]).size(); den_p = P.groupby("period").size(); den_y = P.groupby("year").size()
SERIES = re.compile(r"conference|proceedings|symposium|workshop|lecture notes|advances in|annual meeting|^theory of|international", re.I)

# ---- Study 1: where do old citations point
S1 = O.groupby(["comm", "period", "category"]).size().unstack(fill_value=0); S1 = S1.div(S1.sum(axis=1), axis=0)
S1.to_csv(R + "e19_s1_category_share.csv"); print("S1 share of old pairs, by community and period (rows sum to 1)"); print((100 * S1).round(1).to_string())
known = O[O.category != "Unknown"]; K = known.groupby(["comm", "period", "category"]).size().unstack(fill_value=0); K = K.div(K.sum(axis=1), axis=0); K.to_csv(R + "e19_s1_category_share_known.csv")
cov = O.groupby(["period"]).apply(lambda d: pd.Series(dict(pairs=len(d), venue_known=(d.category != "Unknown").mean(), in_nine=(d.category == "Nine database venues").mean()))); cov.to_csv(R + "e19_s1_coverage.csv"); print(cov.round(3))
oa = O[O.source == "oa"].groupby(["comm", "period", "category"]).size().unstack(fill_value=0); oa = oa.div(oa.sum(axis=1), axis=0); oa.to_csv(R + "e19_s1_category_share_oa_only.csv")
print("OA-only share in nine venues:", (100 * oa["Nine database venues"]).round(1).unstack().to_string())

# ---- Study 2: citing venue x cited venue (works matched to one of the nine venues)
N9 = O[O.venue9.notna()]; V = ["SIGMOD", "VLDB", "ICDE", "EDBT", "CIDR", "PODS", "ICDT", "TODS", "VLDB Journal"]
for lab, d in [("all_periods", N9), ("2010_2025", N9[N9.citing_year >= 2010])]:
    m = pd.crosstab(d.venue, d.venue9).reindex(index=V, columns=V, fill_value=0); (m.div(m.sum(axis=1), axis=0)).to_csv(R + f"e19_s2_venue_flow_{lab}.csv"); m.to_csv(R + f"e19_s2_venue_flow_counts_{lab}.csv")
    if lab == "2010_2025": print("S2 row-normalised flow 2010-25 (%)"); print((100 * m.div(m.sum(axis=1), axis=0)).round(0).to_string())
cm = {"PODS": "Theory", "ICDT": "Theory", "SIGMOD": "Systems", "VLDB": "Systems", "ICDE": "Systems", "EDBT": "Systems", "CIDR": "Systems", "TODS": "Journals", "VLDB Journal": "Journals"}
N9 = N9.assign(cc=N9.venue9.map(cm)); fl = pd.crosstab([N9.period, N9.comm], N9.cc); fl = fl.div(fl.sum(axis=1), axis=0); fl.to_csv(R + "e19_s2_community_flow_by_period.csv"); print("S2 community flow by period"); print((100 * fl).round(0).to_string())

# ---- Study 4: cohorts of cited works
O["cohort"] = (O.w_year // 10 * 10).astype(int); O = O[O.cohort.between(1950, 2010)]
S4 = O.groupby(["cohort", "period"]).size().unstack(fill_value=0)[PL]; S4r = 1000 * S4.div(den_p[PL], axis=1); S4r.to_csv(R + "e19_s4_cohort_per1000_papers.csv"); print("S4 old citations per 1,000 citing papers by cited-work decade"); print(S4r.round(0).to_string())
S4s = S4.div(S4.sum(axis=0), axis=1); S4s.to_csv(R + "e19_s4_cohort_share.csv")

# ---- Study 5: memory windows (all citations of each paper)
a = C[C.citing_pid.isin(P.pid)].merge(P[["pid", "comm", "period"]], left_on="citing_pid", right_on="pid")
a["band"] = pd.cut(a.aoc, [-1, 9, 19, 29, 100], labels=["0-9", "10-19", "20-29", "30+"])
pp = a.groupby(["citing_pid", "band"], observed=False).size().unstack(fill_value=0); pp = pp.div(pp.sum(axis=1), axis=0).join(P.set_index("pid")[["comm", "period"]])
rows = []
for (cmn, per), d in pp.groupby(["comm", "period"]):
    for b in ["0-9", "10-19", "20-29", "30+"]:
        x = d[b]; rows.append(dict(comm=cmn, period=per, band=b, share=100 * x.mean(), lo=100 * (x.mean() - 1.96 * x.std() / np.sqrt(len(x))), hi=100 * (x.mean() + 1.96 * x.std() / np.sqrt(len(x))), papers=len(x)))
S5 = pd.DataFrame(rows); S5.to_csv(R + "e19_s5_memory_windows.csv", index=False); print("S5 mean share of a paper's references by age band (%)"); print(S5.pivot_table(index=["comm", "period"], columns="band", values="share").round(1).to_string())

# ---- Study 3 (works from 1980-1995 only: ages 10-19 are observable only if the work is from 1980 or later, since our data start in 1990): lifetimes of classics (works published 1970-1995, >=60 old citations): rate per 1,000 citing papers at ages 10-19 vs 20-29
w = O[O.w_year.between(1980, 1995)].copy(); w["age_win"] = np.where(w.aoc.between(10, 19), "a10_19", np.where(w.aoc.between(20, 29), "a20_29", "other"))
top = w.groupby("wk").size(); top = top[top >= 60].index; w = w[w.wk.isin(top) & (w.age_win != "other")]
rows = []
for wk, d in w.groupby("wk"):
    y0 = int(d.w_year.iloc[0]); r = {}
    for win, (lo, hi) in {"a10_19": (10, 19), "a20_29": (20, 29)}.items():
        yrs = range(y0 + lo, min(y0 + hi, 2025) + 1); dn = sum(den_y.get(y, 0) for y in yrs)
        r[win] = 1000 * (d.age_win == win).sum() / dn if dn else np.nan
    rows.append(dict(wk=wk, title=d.w_title.iloc[0], year=y0, total=len(d), rate_10_19=r["a10_19"], rate_20_29=r["a20_29"]))
L = pd.DataFrame(rows); L["ratio"] = L.rate_20_29 / L.rate_10_19
L = L.dropna(subset=["ratio"]); L["pattern"] = np.select([L.ratio < 0.5, L.ratio > 1.5], ["fading", "rising"], "steady")
L = L[~L.title.fillna("").str.contains(SERIES)]; L = L.sort_values("total", ascending=False); L.to_csv(R + "e19_s3_lifetimes.csv", index=False)
print("S3 works", len(L)); print(L["pattern"].value_counts().to_string()); print(L.groupby("pattern").total.sum() / L.total.sum())
for sh in ["rising", "fading", "steady"]: print(sh); print(L[L["pattern"] == sh].head(6)[["title", "year", "total", "rate_10_19", "rate_20_29"]].round(1).to_string(index=False))

# ---- Study 9: canon turnover (top-100 by period; entrants and leavers)
rows = []; titles = O.drop_duplicates("wk").set_index("wk").w_title
for grp in ["All", "Theory", "Systems"]:
    d0 = O if grp == "All" else O[O.comm == grp]
    tops = {p: d0[d0.period == p].groupby("wk").size().sort_values(ascending=False).head(100).index for p in PL}
    for a_, b_ in zip(PL[:-1], PL[1:]):
        A, B = set(tops[a_]), set(tops[b_])
        for k in B - A: rows.append(dict(group=grp, transition=f"{a_}->{b_}", status="enters", wk=k, title=titles.get(k)))
        for k in A - B: rows.append(dict(group=grp, transition=f"{a_}->{b_}", status="leaves", wk=k, title=titles.get(k)))
T = pd.DataFrame(rows); T["series_record"] = T.title.fillna("").str.contains(SERIES); T.to_csv(R + "e19_s9_canon_turnover.csv", index=False)
print("S9 sample entrants 2010-19 -> 2020-25 (All):"); print(T[(T.group == "All") & (T.transition == "2010-19->2020-25") & (T.status == "enters") & ~T.series_record].head(12).title.to_string(index=False))
print("S9 sample leavers 2000-09 -> 2010-19 (All):"); print(T[(T.group == "All") & (T.transition == "2000-09->2010-19") & (T.status == "leaves") & ~T.series_record].head(10).title.to_string(index=False))
