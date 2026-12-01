"""E6: all three supplies in one table, same age window for each (ages 0..15, citing years 2005..2021).
Primary supply = own field (DBLP main-track papers of the 9 venues / ACL papers); sensitivity = OpenAlex computer science, OpenAlex all works.
Per field and supply: lam at 2005/2010/2015/2018/2021 with paper-bootstrap 95% CI (B=500, resampling papers within citing year),
the post-2017 slope change of lam (WLS-free OLS on yearly lam: lam ~ 1 + t + max(year-2017, 0)), with bootstrap CI, and the NLP-minus-DB gap in the slope change.
Output: results/e6_three_supplies.csv (long), results/e6_three_supplies_table.md"""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "1st_run_of_improving/src")
import common as c

rng = np.random.default_rng(20261029)
B, AMAX = 500, 15
YEARS = np.arange(2005, 2022)
sup = json.load(open(c.OUT + "data/openalex_supply.json")); S = {k: {int(y): float(v) for y, v in d.items()} for k, d in sup.items()}
P, C = c.load_db(30); A, ab, nall = c.load_acl(30)
dbl = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key").merge(pd.read_parquet("data/clean/dblp_tracks.parquet"), on="dblp_key", how="left")
dbl = dbl[(dbl.track.fillna("main") == "main")]
FIELD = {"DB": dbl.groupby("year").size().to_dict(), "ACL": nall.to_dict()}
db_by = {pid: v.values for pid, v in C.groupby("citing_pid").aoc}
src = {"DB": (P.set_index("pid").year, db_by), "ACL": (A.set_index("pid").year, ab)}
X = np.column_stack([np.ones(len(YEARS)), YEARS - 2005, np.where(YEARS >= 2018, YEARS - 2017, 0.0)])
supply = lambda kind, fld, y: np.array([float((FIELD[fld] if kind == "field" else S[kind]).get(y - k, 0)) or 1.0 for k in range(AMAX + 1)])
SUPS = ("field", "cs", "all")
M = {}
for fld, (yr, by) in src.items():
    for y in YEARS:
        pids = [p for p in yr.index[yr.values == y] if p in by]
        M[fld, y] = np.array([np.bincount(by[p][by[p] <= AMAX], minlength=AMAX + 1) for p in pids], float)


def lams(fld, kind, draws):
    out = []
    for i, y in enumerate(YEARS):
        m = M[fld, y]; n = (m[draws[i]] if draws is not None else m).sum(0)
        out.append(c.lam_hat(n, supply(kind, fld, y)))
    return np.array(out)


rows = []
for fld in ("DB", "ACL"):
    for kind in SUPS:
        pt = lams(fld, kind, None); sl = np.linalg.lstsq(X, pt, rcond=None)[0][2]
        bl, bs = [], []
        for _ in range(B):
            d = [rng.integers(0, len(M[fld, y]), len(M[fld, y])) for y in YEARS]
            l = lams(fld, kind, d); bl.append(l); bs.append(np.linalg.lstsq(X, l, rcond=None)[0][2])
        bl = np.array(bl)
        for y in (2005, 2010, 2015, 2018, 2021):
            i = list(YEARS).index(y)
            rows.append(dict(field=fld, supply=kind, what=f"lam_{y}", est=pt[i], lo=np.percentile(bl[:, i], 2.5), hi=np.percentile(bl[:, i], 97.5)))
        rows.append(dict(field=fld, supply=kind, what="slope_change_after_2017", est=sl, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
        rows.append(dict(field=fld, supply=kind, what="rise_2013_16_to_2019_21", est=pt[YEARS >= 2019].mean() - pt[(YEARS >= 2013) & (YEARS <= 2016)].mean(),
                         lo=np.nan, hi=np.nan))
        globals().setdefault("BS", {})[fld, kind] = np.array(bs)
for kind in SUPS:
    g = BS["ACL", kind] - BS["DB", kind]
    pa = [r for r in rows if r["field"] == "ACL" and r["supply"] == kind and r["what"] == "slope_change_after_2017"][0]["est"]
    pd_ = [r for r in rows if r["field"] == "DB" and r["supply"] == kind and r["what"] == "slope_change_after_2017"][0]["est"]
    rows.append(dict(field="ACL-DB", supply=kind, what="slope_change_after_2017", est=pa - pd_, lo=np.percentile(g, 2.5), hi=np.percentile(g, 97.5)))
T = pd.DataFrame(rows); T.to_csv(c.OUT + "results/e6_three_supplies.csv", index=False)
f = lambda r: f"{r.est:.3f} [{r.lo:.3f}, {r.hi:.3f}]" if not np.isnan(r.lo) else f"{r.est:.3f}"
T["cell"] = T.apply(f, axis=1)
W = T.pivot_table(index=["what", "field"], columns="supply", values="cell", aggfunc="first")[list(SUPS)]
W.columns = ["own field (primary)", "OpenAlex CS (sens.)", "OpenAlex all (sens.)"]
md = ["| quantity | field | " + " | ".join(W.columns) + " |", "|---|---|---|---|---|"]
md += [f"| {w} | {fl} | " + " | ".join(str(v) for v in r.values) + " |" for (w, fl), r in W.iterrows()]
open(c.OUT + "results/e6_three_supplies_table.md", "w").write("\n".join(md))
print(W.to_string())
