"""E1: segmented (joinpoint) regression with ESTIMATED breakpoints on yearly mean mAoC and old share, DB vs ACL.
Weighted least squares on year means (weight = papers per year); k = 0..3 breakpoints on integer years, >= 3 years between them and from the ends; k chosen by BIC.
CIs: paper-level bootstrap stratified by year (resample papers within each year, rebuild the yearly means, refit with the same k), B=500."""
import itertools, sys
import numpy as np, pandas as pd
sys.path.insert(0, "1st_run_of_improving/src")
import common as c

rng = np.random.default_rng(20261028)
B, GAP = 500, 3


def design(t, bps):
    return np.column_stack([np.ones_like(t), t] + [np.maximum(t - b, 0) for b in bps])


def fit(t, y, w, bps):
    X = design(t, bps); sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    rss = float((w * (y - X @ beta) ** 2).sum())
    return beta, rss


def best(t, y, w, k):
    yrs = t[GAP: len(t) - GAP]
    if k == 0:
        beta, rss = fit(t, y, w, [])
        return [], beta, rss
    out = None
    for bps in itertools.combinations(yrs, k):
        if any(b2 - b1 < GAP for b1, b2 in zip(bps, bps[1:])):
            continue
        beta, rss = fit(t, y, w, bps)
        if out is None or rss < out[2]:
            out = (list(bps), beta, rss)
    return out


def bic(rss, n, k):
    p = 2 + k  # intercept, slope, k kinks (+ k breakpoint locations)
    return n * np.log(rss / n) + (p + k) * np.log(n)


def slopes(beta):
    return np.cumsum(beta[1:])  # slope of each segment


def run(name, df, col, ycol="year"):
    g = {y: d[col].values for y, d in df.groupby(ycol)}
    yrs = np.array(sorted(g)); w = np.array([len(g[y]) for y in yrs], float)
    y = np.array([g[yy].mean() for yy in yrs])
    res = {k: best(yrs.astype(float), y, w, k) for k in range(4)}
    bics = {k: bic(res[k][2], len(yrs), k) for k in res}
    kb = min(bics, key=bics.get)
    bps, beta, rss = res[kb]
    rows = [dict(series=name, metric=col, k=k, breakpoints=",".join(f"{b:.0f}" for b in res[k][0]), bic=bics[k], chosen=(k == kb)) for k in res]
    # bootstrap with the chosen k (and with k=2 for comparison)
    boots = {kk: [] for kk in {kb, 2}}
    for _ in range(B):
        yb = np.array([rng.choice(g[yy], len(g[yy])).mean() for yy in yrs])
        for kk in boots:
            b2, be2, _ = best(yrs.astype(float), yb, w, kk)
            boots[kk].append(list(b2) + list(slopes(be2)))
    summ = []
    for kk, arr in boots.items():
        arr = np.array(arr)
        pt = res[kk]
        for j in range(kk):
            lo, hi = np.percentile(arr[:, j], [2.5, 97.5])
            summ.append(dict(series=name, metric=col, k=kk, chosen=(kk == kb), what=f"breakpoint {j+1}", est=pt[0][j], lo=lo, hi=hi))
        for j in range(kk + 1):
            lo, hi = np.percentile(arr[:, kk + j], [2.5, 97.5])
            summ.append(dict(series=name, metric=col, k=kk, chosen=(kk == kb), what=f"slope per year, segment {j+1}", est=slopes(pt[1])[j], lo=lo, hi=hi))
    fitted = pd.DataFrame(dict(series=name, metric=col, year=yrs, mean=y, fit=design(yrs.astype(float), bps) @ beta))
    return pd.DataFrame(rows), pd.DataFrame(summ), fitted


P, C = c.load_db(); A, ab, _ = c.load_acl()
allr, alls, allf = [], [], []
for name, df in (("DB", P), ("ACL", A[A.year <= 2021])):
    for col in ("maoc", "old"):
        r, s, f = run(name, df, col)
        allr.append(r); alls.append(s); allf.append(f)
pd.concat(allr).to_csv(c.OUT + "results/e1_bic.csv", index=False)
S = pd.concat(alls); S.to_csv(c.OUT + "results/e1_breakpoints_ci.csv", index=False)
pd.concat(allf).to_csv(c.OUT + "results/e1_fitted.csv", index=False)
pd.set_option("display.width", 200)
print(pd.concat(allr)[lambda d: d.chosen].to_string(index=False))
print(S[S.chosen].round(4).to_string(index=False))
