"""E9: checks raised in the Method review. (a) venue-clustered wild bootstrap, Webb weights, M5 post-2020 slope; (b) journal citing-year shift;
(c) conference-only venue comparison; (d) median vs mean; (e) alternative old/recent windows (Singh: recent<=5, old>10)."""
import re, sys
import numpy as np, pandas as pd, statsmodels.formula.api as smf
sys.path.insert(0, "2nd_run_of_improving/src")
import common as c
OUT = c.OUT + "results/"
P, CC = c.load_db()
rng = np.random.default_rng(20261117)
# (a) Webb wild cluster bootstrap by venue (null: post-2020 slope term = 0 and change at 2020 = 0)
MLT = re.compile(r"\b(deep|neural|learn(ing|ed)?|transformer|bert|gpt|llm|language model|embedding|reinforcement|gan|attention|convolution|representation)\b", re.I)
P["ml"] = P.title.fillna("").map(lambda t: int(bool(MLT.search(t))))
P["t"] = (P.year - 1990) / 10; P["t15"] = np.maximum(P.year - 2015, 0) / 10; P["t20"] = np.maximum(P.year - 2020, 0) / 10; P["loglen"] = np.log(P.n)
V = pd.get_dummies(P.venue).drop(columns="VLDB").astype(float); S = pd.get_dummies(P.source).drop(columns="oa").astype(float)
P = P.reset_index(drop=True); X = np.column_stack([np.ones(len(P)), P[["t", "t15", "t20", "ml", "loglen"]].values, V.values, S.values]); y = P.maoc.values
names = ["c", "t", "t15", "t20", "ml", "loglen"]; p = X.shape[1]
cl = pd.factorize(P.venue)[0]; G = cl.max() + 1
XtXi = np.linalg.inv(X.T @ X)
def cr(Xm, u):
    sc = np.array([Xm[cl == g].T @ u[cl == g] for g in range(G)]); return XtXi @ (sc.T @ sc) @ XtXi * G / (G - 1) * (len(y) - 1) / (len(y) - p)
def tstat(r, yy):
    b = XtXi @ X.T @ yy; u = yy - X @ b; return (r @ b) / np.sqrt(r @ cr(X, u) @ r), r @ b
rows = []
webb = np.array([-np.sqrt(1.5), -1, -np.sqrt(.5), np.sqrt(.5), 1, np.sqrt(1.5)])
for lab, r in {"change at 2020": np.eye(p)[3], "slope 2020-25": np.eye(p)[1] + np.eye(p)[2] + np.eye(p)[3]}.items():
    t0, est = tstat(r, y); bt = XtXi @ X.T @ y; bt = bt - XtXi @ r * (r @ bt) / (r @ XtXi @ r); fit0 = X @ bt; u0 = y - fit0
    for wname, draw in (("rademacher", lambda: rng.choice([-1., 1.], G)), ("webb", lambda: rng.choice(webb, G))):
        ts = []
        for _ in range(4999):
            e = draw()[cl]; ts.append(tstat(r, fit0 + e * u0)[0])
        rows.append(dict(term=lab, weights=wname, G=G, coef=est, t=t0, p_wild=float((np.abs(ts) >= abs(t0)).mean())))
A = pd.DataFrame(rows); A.to_csv(OUT + "e9_wild_by_venue.csv", index=False); print(A.round(4).to_string(index=False))

# (b) journal year shift
J = ["TODS", "VLDB Journal"]; TH = ["ICDT", "PODS", "TODS", "VLDB Journal"]; SY = ["SIGMOD", "VLDB", "ICDE", "EDBT"]
Cx = CC.merge(P[["pid", "venue", "year"]], left_on="citing_pid", right_on="pid")
rows = []
for shift in (0, 1, 2):
    d = Cx.copy(); d["aoc2"] = d.aoc - np.where(d.venue.isin(J), shift, 0); d = d[d.aoc2 >= 0]
    g = d.groupby("citing_pid").agg(maoc=("aoc2", "mean"), n=("aoc2", "size"), old=("aoc2", lambda a: (a >= 10).mean()))
    Q = P[["pid", "venue", "year"]].merge(g, left_on="pid", right_index=True); Q = Q[(Q.n >= 5) & (Q.year >= 2015)]
    th = Q[Q.venue.isin(TH)].maoc.mean(); sy = Q[Q.venue.isin(SY)].maoc.mean()
    thc = Q[Q.venue.isin(["ICDT", "PODS"])].maoc.mean()
    oldth = Q[Q.venue.isin(TH)].old.mean(); oldsy = Q[Q.venue.isin(SY)].old.mean()
    tj = Q[Q.venue.isin(J)].maoc.mean(); r2v = smf.ols("maoc ~ C(venue)", Q).fit().rsquared; r2y = smf.ols("maoc ~ C(year)", Q).fit().rsquared
    rows.append(dict(journal_year_shift=shift, theory_journals=th, systems=sy, gap=th - sy, journals_only=tj, icdt_pods=thc, old_theory=oldth, old_systems=oldsy, r2_venue=r2v, r2_year=r2y))
B_ = pd.DataFrame(rows); B_.to_csv(OUT + "e9_journal_shift.csv", index=False); print(B_.round(3).to_string(index=False))

# (c) conference-only (drop TODS, VLDB Journal)
Q = P[(P.year >= 2015) & ~P.venue.isin(J)]
r2 = dict(r2_venue=smf.ols("maoc ~ C(venue)", Q).fit().rsquared, r2_year=smf.ols("maoc ~ C(year)", Q).fit().rsquared)
Qj = P[(P.year >= 2015)]
conf = dict(papers=len(Q), theory_conf=Q[Q.venue.isin(["ICDT", "PODS"])].maoc.mean(), systems=Q[Q.venue.isin(SY)].maoc.mean(), **r2)
Q2 = P[~P.venue.isin(J)]; conf.update(whole_r2_venue=smf.ols("maoc ~ C(venue)", Q2).fit().rsquared, whole_r2_year=smf.ols("maoc ~ C(year)", Q2).fit().rsquared)
pd.Series(conf).to_csv(OUT + "e9_conference_only.csv"); print(pd.Series(conf).round(3).to_string())

# (d) medians; (e) Singh windows
Cy = CC.merge(P[["pid", "year"]], left_on="citing_pid", right_on="pid", suffixes=("", "_p"))
def per(df, lab):
    pp = df.groupby("pid").agg(year=("year", "first"), mean=("aoc", "mean"), median=("aoc", "median"), n=("aoc", "size"), rec5=("aoc", lambda a: (a <= 5).mean()), rec2=("aoc", lambda a: (a <= 2).mean()),
                               o10=("aoc", lambda a: (a >= 10).mean()), o11=("aoc", lambda a: (a > 10).mean()))
    pp["field"] = lab; return pp
db = per(Cy.rename(columns={"citing_pid": "pid_"}).assign(pid=lambda d: d.pid_), "DB")
acl, ages_by, _ = c.load_acl()
ar = pd.DataFrame([dict(pid=k, year=int(acl.set_index("pid").loc[k, "year"]), mean=a.mean(), median=np.median(a), n=len(a), rec5=(a <= 5).mean(), rec2=(a <= 2).mean(), o10=(a >= 10).mean(), o11=(a > 10).mean()) for k, a in ages_by.items()]).set_index("pid"); ar["field"] = "ACL"
Z = pd.concat([db, ar])
Z["period"] = pd.cut(Z.year, [1989, 1999, 2009, 2014, 2019, 2025], labels=["1990-99", "2000-09", "2010-14", "2015-19", "2020-25"])
M = Z.groupby(["field", "period"], observed=True).agg(papers=("n", "size"), mean_of_means=("mean", "mean"), median_of_papers_medians=("median", "mean"), median_of_means=("mean", "median"),
                                                       recent_le2=("rec2", "mean"), recent_le5=("rec5", "mean"), old_ge10=("o10", "mean"), old_gt10=("o11", "mean")).reset_index()
M.to_csv(OUT + "e9_median_windows.csv", index=False); print(M.round(3).to_string(index=False))
