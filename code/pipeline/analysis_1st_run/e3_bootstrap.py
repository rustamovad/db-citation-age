"""E3: inference that respects clustering. Paper-level OLS (same models M4/M5 as reports/PROJECT_REPORT.md, kinks at 2015 and 2020) with
 (a) cluster-robust SE by year (the earlier report), (b) wild cluster bootstrap-t (Rademacher, null imposed, B=1999) by year and by venue x year cell,
 (c) pairs cluster bootstrap CI (resample whole years / whole venue-year cells), B=1999.
All bootstraps use per-cluster sufficient statistics, so they are exact and fast."""
import re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "1st_run_of_improving/src")
import common as c

rng = np.random.default_rng(20261028)
B = 1999
MLT = re.compile(r"\b(deep|neural|learn(ing|ed)?|transformer|bert|gpt|llm|language model|embedding|reinforcement|gan|attention|convolution|representation)\b", re.I)
P, C = c.load_db()
P["ml"] = P.title.fillna("").map(lambda t: int(bool(MLT.search(t))))
P["t"] = (P.year - 1990) / 10; P["t15"] = np.maximum(P.year - 2015, 0) / 10; P["t20"] = np.maximum(P.year - 2020, 0) / 10; P["loglen"] = np.log(P.n)
V = pd.get_dummies(P.venue).drop(columns="VLDB").astype(float); V.columns = ["venue_" + x.replace(" ", "_") for x in V.columns]
S = pd.get_dummies(P.source).drop(columns="oa").astype(float); S.columns = ["source_" + x for x in S.columns]
P = pd.concat([P.reset_index(drop=True), V.reset_index(drop=True), S.reset_index(drop=True)], axis=1)
P["cell"] = P.venue + P.year.astype(str)


def cr_se(XtXi, scores):  # CR1 sandwich from per-cluster scores (G x p)
    G, p = scores.shape; n = len(P)
    meat = scores.T @ scores
    return XtXi @ meat @ XtXi * G / (G - 1) * (n - 1) / (n - p)


def run(dep, cols, cluster, contrasts):
    X = np.column_stack([np.ones(len(P))] + [P[k].values for k in cols]); y = P[dep].values
    names = ["const"] + cols; p = X.shape[1]
    cl = pd.factorize(P[cluster])[0]; G = cl.max() + 1
    XtX = X.T @ X; XtXi = np.linalg.inv(XtX); beta = XtXi @ X.T @ y
    XtXg = np.zeros((G, p, p)); Xtyg = np.zeros((G, p))
    for g in range(G):
        m = cl == g; XtXg[g] = X[m].T @ X[m]; Xtyg[g] = X[m].T @ y[m]
    scores = Xtyg - np.einsum("gij,j->gi", XtXg, beta)
    cov = cr_se(XtXi, scores)
    out = []
    # pairs cluster bootstrap
    pb = np.empty((B, p))
    for b in range(B):
        while True:  # redraw if a resample drops a whole category (singular design)
            idx = rng.integers(0, G, G)
            A_ = XtXg[idx].sum(0)
            if np.linalg.matrix_rank(A_) == p:
                break
        pb[b] = np.linalg.solve(A_, Xtyg[idx].sum(0))
    for lab, r in contrasts.items():
        r = np.array([r.get(k, 0.0) for k in names]); est = r @ beta; se = np.sqrt(r @ cov @ r)
        t0 = est / se
        # wild cluster bootstrap-t, null r'b = 0 imposed
        bt = beta - XtXi @ r * (r @ beta) / (r @ XtXi @ r)
        ut_scores = Xtyg - np.einsum("gij,j->gi", XtXg, bt)       # X_g' u~_g
        ts = np.empty(B)
        for b in range(B):
            e = rng.choice([-1.0, 1.0], G)
            xty_star = np.einsum("gij,j->i", XtXg, bt) + e @ ut_scores
            bs = XtXi @ xty_star
            sc = e[:, None] * ut_scores - np.einsum("gij,j->gi", XtXg, bs - bt)
            se_s = np.sqrt(r @ cr_se(XtXi, sc) @ r)
            ts[b] = (r @ bs) / se_s
        pw = float((np.abs(ts) >= abs(t0)).mean())
        lo, hi = np.percentile(pb @ r, [2.5, 97.5])
        out.append(dict(dep=dep, cluster=cluster, G=G, term=lab, coef=est, se_cluster=se, p_analytic=2 * (1 - __import__("scipy.stats").stats.norm.cdf(abs(t0))),
                        p_wild=pw, pairs_lo=lo, pairs_hi=hi))
    return out


base = ["t", "t15", "t20"] + list(V.columns) + ["ml", "loglen"]
models = {"M4": base, "M5": base + list(S.columns)}
contrasts = {"slope/decade 1990-2014": {"t": 1}, "slope/decade 2015-2019": {"t": 1, "t15": 1}, "slope/decade 2020-2025": {"t": 1, "t15": 1, "t20": 1},
             "change in slope at 2020": {"t20": 1}, "ML word in title": {"ml": 1}, "log list length": {"loglen": 1},
             **{k.replace("_", ": ", 1): {k: 1} for k in V.columns}}
rows = []
for mname, cols in models.items():
    for dep in ("maoc", "old"):
        for cluster in ("year", "cell"):
            for r in run(dep, cols, cluster, contrasts):
                rows.append(dict(model=mname, **r))
T = pd.DataFrame(rows); T.to_csv(c.OUT + "results/e3_bootstrap_inference.csv", index=False)
pd.set_option("display.width", 220)
print(T[(T.model == "M5") & (T.dep == "maoc")].round(4).to_string(index=False))
