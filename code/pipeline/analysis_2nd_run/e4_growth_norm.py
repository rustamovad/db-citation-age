"""E4: growth-normalised citation age. Question: is DB-vs-NLP (and the rise in mAoC) just literature GROWTH?
Null model: a reference made in citing year y falls at age a with probability proportional to the SUPPLY of works published in year y-a, S(y-a), a = 0..30.
Observed share f_y(a) vs null share q_y(a). Outputs per citing year and field:
  null_mean_age      expected mean age under the null (young when the literature grows fast)
  age_ratio          observed mean age (<=30) / null mean age
  old_obs, old_null  share of references aged >= 10, observed and under the null; old_ratio = obs / null
  lam, half_life     Poisson fit count_y(a) ~ S(y-a) * exp(alpha_y - lam_y * a): per-work ageing rate of citation (growth removed); half-life = ln2/lam
  price5_obs/null    Price-style recency: share of references aged <= 5
Supplies: 'cs' (OpenAlex computer-science works per year), 'all' (all OpenAlex works), 'field' (own field: DBLP main-track papers of the 8 venues / ACL papers in Singh's data; only ages with cited year >= 1990, so citing years >= 2005, ages <= 15).
Paper-level bootstrap (stratified by year, B=200) gives CIs for lam and old_ratio."""
import json, sys
import numpy as np, pandas as pd
import statsmodels.api as sm
sys.path.insert(0, "2nd_run_of_improving/src")
import common as c

rng = np.random.default_rng(20261028)
B, CAP = 200, 30
sup = json.load(open(c.OUT + "data/openalex_supply.json"))
S = {k: {int(y): v for y, v in d.items()} for k, d in sup.items()}
P, C = c.load_db(CAP); A, ab, nall = c.load_acl(CAP)
dbl = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key").merge(pd.read_parquet("data/clean/dblp_tracks.parquet"), on="dblp_key", how="left")
dbl = dbl[(dbl.track.fillna("main") == "main")]
S["field_DB"] = dbl.groupby("year").size().to_dict()
S["field_ACL"] = nall.to_dict()
db_by = {pid: v.values for pid, v in C.groupby("citing_pid").aoc}
paper_year = {"DB": P.set_index("pid").year, "ACL": A.set_index("pid").year}
ages_by = {"DB": db_by, "ACL": ab}


def summarise(counts, y, sup_fn, amax):
    """counts: array len amax+1 of observed reference counts by age for citing year y."""
    a = np.arange(amax + 1); s = np.array([sup_fn(y - k) for k in a], float)
    if counts.sum() == 0 or (s <= 0).any():
        return None
    f = counts / counts.sum(); q = s / s.sum()
    old = a >= 10
    X = sm.add_constant(-a.astype(float)); mu_ok = counts > 0
    try:
        m = sm.GLM(counts, X, family=sm.families.Poisson(), offset=np.log(s)).fit()
        lam = float(m.params[1])
    except Exception:
        lam = np.nan
    return dict(obs_mean_age=float((f * a).sum()), null_mean_age=float((q * a).sum()), age_ratio=float((f * a).sum() / (q * a).sum()),
                old_obs=float(f[old].sum()), old_null=float(q[old].sum()), old_ratio=float(f[old].sum() / q[old].sum()),
                price5_obs=float(f[a <= 5].sum()), price5_null=float(q[a <= 5].sum()), lam=lam, half_life=float(np.log(2) / lam) if lam > 0 else np.nan)


rows = []
specs = [("cs", lambda f: (lambda yy: S["cs"].get(yy, 0)), 1990, CAP), ("all", lambda f: (lambda yy: S["all"].get(yy, 0)), 1990, CAP),
         ("field", lambda f: (lambda yy: S["field_" + f].get(yy, 0)), 2005, 15)]
for fld in ("DB", "ACL"):
    pyr = paper_year[fld]; yrs = sorted(set(pyr.values))
    for y in yrs:
        pids = pyr.index[pyr.values == y]
        arrs = [ages_by[fld][p] for p in pids if p in ages_by[fld]]
        if not arrs:
            continue
        allages = np.concatenate(arrs)
        for sname, mk, ymin, amax in specs:
            if y < ymin or (fld == "ACL" and y > 2021):
                continue
            counts = np.bincount(allages[allages <= amax], minlength=amax + 1).astype(float)
            r = summarise(counts, y, mk(fld), amax)
            if r is None:
                continue
            # bootstrap over papers
            bl, bo = [], []
            for _ in range(B):
                pick = rng.integers(0, len(arrs), len(arrs))
                cb = np.bincount(np.concatenate([arrs[i] for i in pick]).clip(max=amax + 1), minlength=amax + 2)[:amax + 1].astype(float)
                rb = summarise(cb, y, mk(fld), amax)
                if rb: bl.append(rb["lam"]); bo.append(rb["old_ratio"])
            r.update(field=fld, supply=sname, year=y, papers=len(arrs), lam_lo=np.nanpercentile(bl, 2.5), lam_hi=np.nanpercentile(bl, 97.5),
                     old_ratio_lo=np.percentile(bo, 2.5), old_ratio_hi=np.percentile(bo, 97.5))
            rows.append(r)
T = pd.DataFrame(rows); T.to_csv(c.OUT + "results/e4_growth_normalised.csv", index=False)
pd.set_option("display.width", 220)
for sname in ("cs", "all", "field"):
    w = T[T.supply == sname].pivot(index="year", columns="field", values=["obs_mean_age", "null_mean_age", "old_ratio", "lam"])
    print(sname); print(w.loc[[y for y in (1990, 1995, 2000, 2005, 2010, 2014, 2017, 2019, 2021, 2023, 2025) if y in w.index]].round(3).to_string())
