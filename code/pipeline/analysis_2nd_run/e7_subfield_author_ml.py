"""E7: three robustness additions.
 A  Benjamini-Hochberg over the 15 title-keyword subfields. Family 1: adjusted subfield effect on mAoC (year + venue FE; SE clustered by venue x year).
    Family 2: change of that effect after 2019 (subfield flag x post-2019, same FE). BH q-values within each family.
 B  Author fixed-effects decomposition of the era differences in mAoC: paper-author rows weighted 1/#authors; period dummies (ref. 2010-19) with venue FE,
    with and without author FE (within-author estimator, authors with >= 2 papers). Composition part = pooled minus within coefficient.
    Also: mAoC of papers by first-time authors (no earlier paper in the 8 venues) vs returning authors, per period.
 C  ML flag agreement. Title keyword flag (the report's flag) vs a reference-profile flag (>= 20% of references with a known venue are AI/ML/NLP/CV, >= 3 such refs)
    vs a TF-IDF logistic classifier trained on the reference-profile flag (5-fold out-of-fold predictions). Cohen's kappa, precision/recall, and the ML coefficient
    on mAoC (2015+, year + venue FE) under each flag.
Authors in DBLP carry disambiguation suffixes (e.g. 'Jun Yang 0001'), which we keep as the author id."""
import ast, re, sys
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
sys.path.insert(0, "2nd_run_of_improving/src")
import common as c

# --- reuse definitions from the main analysis script (single source of truth)
tree = ast.parse(open("src/analysis.py").read()); ns = {"re": re}
for node in tree.body:
    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("MLT", "DBV", "MLV", "DMV", "SYSV", "THV", "SUB"):
        exec(compile(ast.Module([node], []), "analysis", "exec"), ns)
    if isinstance(node, ast.FunctionDef) and node.name == "vgroup":
        exec(compile(ast.Module([node], []), "analysis", "exec"), ns)
MLT, SUB, vgroup = ns["MLT"], ns["SUB"], ns["vgroup"]
SUB["Machine learning/AI"] = MLT.pattern

P, C = c.load_db(100)
P = P.reset_index(drop=True); P["tit"] = P.title.fillna("").str.lower()
P["cl"] = P.venue + P.year.astype(str)
P["period"] = pd.cut(P.year, [1989, 1999, 2009, 2019, 2025], labels=["1990s", "2000s", "2010s", "2020s"])


def ols_cl(y, X, cl, w=None):
    """(W)LS with CR1 cluster-robust SE; X includes constant."""
    w = np.ones(len(y)) if w is None else w
    Xw = X * np.sqrt(w)[:, None]; yw = y * np.sqrt(w)
    b = np.linalg.lstsq(Xw, yw, rcond=None)[0]; e = yw - Xw @ b
    XtXi = np.linalg.pinv(Xw.T @ Xw); codes, uq = pd.factorize(cl); G = len(uq)
    sc = np.zeros((G, X.shape[1])); np.add.at(sc, codes, Xw * e[:, None])
    V = XtXi @ (sc.T @ sc) @ XtXi * G / (G - 1) * (len(y) - 1) / (len(y) - X.shape[1])
    return b, np.sqrt(np.diag(V)), G


def bh(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); q = np.empty(m)
    q[o] = np.minimum.accumulate((p[o] * m / (np.arange(m) + 1))[::-1])[::-1]
    return np.minimum(q, 1)


# ---------------------------------------------------------------- A: subfields
FE = pd.concat([pd.get_dummies(P.year, prefix="y", drop_first=True), pd.get_dummies(P.venue, prefix="v", drop_first=True)], axis=1).astype(float).values
post = (P.year >= 2020).values.astype(float); rows = []
for name, rx in SUB.items():
    sf = P.tit.str.contains(rx, regex=True, flags=re.I).values.astype(float)
    X1 = np.column_stack([np.ones(len(P)), sf, FE]); b1, s1, G = ols_cl(P.maoc.values, X1, P.cl.values)
    X2 = np.column_stack([np.ones(len(P)), sf, sf * post, FE]); b2, s2, _ = ols_cl(P.maoc.values, X2, P.cl.values)
    rows.append(dict(subfield=name, papers=int(sf.sum()), effect=b1[1], se=s1[1], p=2 * stats.t.sf(abs(b1[1] / s1[1]), G - 1),
                     change_after_2019=b2[2], se_change=s2[2], p_change=2 * stats.t.sf(abs(b2[2] / s2[2]), G - 1)))
A = pd.DataFrame(rows); A["q"] = bh(A.p); A["q_change"] = bh(A.p_change)
A["sig_effect_BH05"] = A.q < .05; A["sig_change_BH05"] = A.q_change < .05
A.sort_values("effect").to_csv(c.OUT + "results/e7_subfield_bh.csv", index=False)
print(A.sort_values("effect").round(3).to_string(index=False))

# ---------------------------------------------------------------- B: authors
L = P[["pid", "year", "venue", "period", "maoc", "authors"]].explode("authors").dropna(subset=["authors"]).rename(columns={"authors": "aid"})
L["w"] = 1 / L.groupby("pid").aid.transform("size"); L["cl"] = L.venue + L.year.astype(str)
first = L.groupby("aid").year.transform("min"); L["entrant"] = L.year == first
D = pd.get_dummies(L.period, drop_first=False).astype(float)[["1990s", "2000s", "2020s"]]
V = pd.get_dummies(L.venue, drop_first=True).astype(float)
X = np.column_stack([np.ones(len(L)), D.values, V.values]); y = L.maoc.values; w = L.w.values
b0, s0, _ = ols_cl(y, X, L.cl.values, w)
keep = L.groupby("aid").pid.transform("nunique") >= 2
Lk = L[keep]; Xk = X[keep.values][:, 1:]; yk = y[keep.values]; wk = w[keep.values]
codes = pd.factorize(Lk.aid)[0]; sw = np.bincount(codes, wk)
dm = lambda v: v - (np.bincount(codes, wk * v) / sw)[codes]
Xd = np.column_stack([dm(Xk[:, j]) for j in range(Xk.shape[1])]); yd = dm(yk)
bw, sw_, G = ols_cl(yd, Xd, Lk.cl.values, wk)
b0k, s0k, _ = ols_cl(yk, np.column_stack([np.ones(len(yk)), Xk]), Lk.cl.values, wk)
names = ["1990s", "2000s", "2020s"]
B = pd.DataFrame([dict(period=n, pooled_all=b0[1 + i], pooled_multi_author_sample=b0k[1 + i], within_author=bw[i], se_within=sw_[i],
                       composition_part=b0k[1 + i] - bw[i]) for i, n in enumerate(names)])
B.to_csv(c.OUT + "results/e7_author_fe.csv", index=False); print(B.round(3).to_string(index=False)); print("authors with >=2 papers:", codes.max() + 1, "rows", len(Lk))
ent = L.groupby(["period", "entrant"], observed=True).apply(lambda g: pd.Series(dict(rows=len(g), maoc=np.average(g.maoc, weights=g.w))), include_groups=False).reset_index()
ent.to_csv(c.OUT + "results/e7_entrants.csv", index=False); print(ent.round(2).to_string(index=False))

# ---------------------------------------------------------------- C: ML flag
C["vg"] = C.cited_venue.map(vgroup); known = C[C.vg != "unknown"]
g = known.groupby("citing_pid").vg.agg(n_known="size", n_ml=lambda s: (s == "AI/ML/NLP/CV").sum())
P = P.merge(g, left_on="pid", right_index=True, how="left"); P["ref_ml"] = ((P.n_ml >= 3) & (P.n_ml / P.n_known >= .2)).astype(int)
P["title_ml"] = P.tit.map(lambda t: bool(MLT.search(t))).astype(int)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import cohen_kappa_score, roc_auc_score
Q = P[P.n_known >= 5].copy()
Xt = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit_transform(Q.tit)
pr = cross_val_predict(LogisticRegression(C=4, max_iter=2000, class_weight="balanced"), Xt, Q.ref_ml, cv=StratifiedKFold(5, shuffle=True, random_state=1), method="predict_proba")[:, 1]
Q["clf_ml"] = (pr > .5).astype(int); Q["clf_p"] = pr
rows = []
for era, qq in (("all", Q), ("2015+", Q[Q.year >= 2015]), ("pre-2015", Q[Q.year < 2015])):
    for a, b in (("title_ml", "ref_ml"), ("clf_ml", "ref_ml"), ("title_ml", "clf_ml")):
        rows.append(dict(sample=era, flag_a=a, flag_b=b, n=len(qq), kappa=cohen_kappa_score(qq[a], qq[b]), agree=(qq[a] == qq[b]).mean(),
                         share_a=qq[a].mean(), share_b=qq[b].mean()))
rows.append(dict(sample="all", flag_a="clf_p", flag_b="ref_ml", n=len(Q), kappa=np.nan, agree=roc_auc_score(Q.ref_ml, Q.clf_p), share_a=np.nan, share_b=Q.ref_ml.mean()))
K = pd.DataFrame(rows); K.to_csv(c.OUT + "results/e7_ml_agreement.csv", index=False); print(K.round(3).to_string(index=False))
R = Q[Q.year >= 2015]; FE2 = pd.concat([pd.get_dummies(R.year, prefix="y", drop_first=True), pd.get_dummies(R.venue, prefix="v", drop_first=True)], axis=1).astype(float).values
rows = []
for f in ("title_ml", "ref_ml", "clf_ml"):
    b, s, _ = ols_cl(R.maoc.values, np.column_stack([np.ones(len(R)), R[f].values.astype(float), FE2]), R.cl.values)
    rows.append(dict(flag=f, share=R[f].mean(), effect_on_maoc=b[1], se=s[1]))
pd.DataFrame(rows).to_csv(c.OUT + "results/e7_ml_effect.csv", index=False); print(pd.DataFrame(rows).round(3).to_string(index=False))
# hand-label sheet for the ML flag (to compute true precision/recall): 100 flagged + 100 unflagged by the title regex, 2010+
H = pd.concat([P[(P.year >= 2010) & (P.title_ml == 1)].sample(100, random_state=3), P[(P.year >= 2010) & (P.title_ml == 0)].sample(100, random_state=3)])
H[["pid", "year", "venue", "title", "title_ml", "ref_ml"]].assign(is_ml_by_hand="").to_csv(c.OUT + "data/ml_label_sheet.csv", index=False)
