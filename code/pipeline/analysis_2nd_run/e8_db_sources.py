"""E8: database papers with more than one independent reference list (OpenAlex, Crossref (v1+v2), GROBID from the open PDF).
Per paper and source: mean age of reference (cited year known, 0 <= age <= CAP), old share, count.
Union lists WITHOUT fuzzy reference matching, as bounds on the year histogram of the paper's references:
  union_lo = per-year MAX of the source histograms (assumes the sources overlap as much as possible)
  union_hi = per-year SUM (assumes no overlap)
Paired differences (source minus OpenAlex) are averaged over papers; CI = bootstrap over venue x year clusters (B=1000).
Output: results/e8_paired_sources.csv, e8_union_bounds.csv, e8_sources_by_era.csv"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "2nd_run_of_improving/src")
import common as c

CAP, B = 30, 1000
rng = np.random.default_rng(20261029)
P = pd.read_parquet("data/clean/papers.parquet")
P = P[(P.track == "main") & P.year.between(1990, 2025)].copy()
P["doi"] = P.doi.str.lower()
key_by_doi = dict(zip(P.doi.dropna(), P.dblp_key)); year_by_key = dict(zip(P.dblp_key, P.year))


def hist(d, kcol):
    d = d.copy(); d["k"] = d.citing_doi.map(lambda s: s[5:] if s.startswith("dblp:") else key_by_doi.get(s))
    d = d.dropna(subset=["k", "cited_year"]); d["age"] = d.k.map(year_by_key) - d.cited_year
    d = d[d.age.between(0, CAP)]
    return {k: np.bincount(g.age.astype(int).values, minlength=CAP + 1) for k, g in d.groupby("k")}


H = {"oa": hist(pd.read_parquet("data/clean/oa_refs.parquet"), "doi"),
     "crossref": hist(pd.concat([pd.read_parquet("data/clean/crossref_refs.parquet"), pd.read_parquet("data/clean/crossref2_refs.parquet")]), "doi"),
     "grobid": hist(pd.read_parquet("data/clean/grobid_refs.parquet"), "doi")}
print({k: len(v) for k, v in H.items()})
a = np.arange(CAP + 1)
stat = lambda h: (float((a * h).sum() / h.sum()), float(h[10:].sum() / h.sum()), int(h.sum()))
rows = []
for k in set().union(*[set(v) for v in H.values()]):
    r = dict(key=k, year=year_by_key[k])
    for s in H:
        if k in H[s] and H[s][k].sum() >= 5:
            r[s + "_maoc"], r[s + "_old"], r[s + "_n"] = stat(H[s][k])
    have = [H[s][k] for s in H if k in H[s] and H[s][k].sum() >= 5]
    if len(have) >= 2:
        r["union_lo_maoc"], r["union_lo_old"], r["union_lo_n"] = stat(np.max(have, axis=0))
        r["union_hi_maoc"], r["union_hi_old"], r["union_hi_n"] = stat(np.sum(have, axis=0))
    rows.append(r)
T = pd.DataFrame(rows).merge(P[["dblp_key", "venue"]], left_on="key", right_on="dblp_key"); T["cl"] = T.venue + T.year.astype(str)
T["era"] = pd.cut(T.year, [1989, 1999, 2009, 2019, 2025], labels=["1990s", "2000s", "2010s", "2020s"])
T.to_parquet(c.OUT + "data/db_multisource.parquet")


def boot_diff(d, col):
    cl = pd.factorize(d.cl)[0]; G = cl.max() + 1; s = np.bincount(cl, d[col].values, G); n = np.bincount(cl, minlength=G)
    est = d[col].mean(); bs = []
    for _ in range(B):
        i = rng.integers(0, G, G); bs.append(s[i].sum() / n[i].sum())
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(d)


out = []
for other, ref in (("crossref", "oa"), ("grobid", "oa"), ("grobid", "crossref")):
    for m in ("maoc", "old", "n"):
        d = T.dropna(subset=[f"{other}_{m}", f"{ref}_{m}"]).copy()
        if len(d) < 30: continue
        d["diff"] = d[f"{other}_{m}"] - d[f"{ref}_{m}"] if m != "n" else np.log(d[f"{other}_n"] / d[f"{ref}_n"])
        e = boot_diff(d, "diff"); out.append(dict(pair=f"{other} - {ref}", metric=m if m != "n" else "log n_refs ratio", est=e[0], lo=e[1], hi=e[2], papers=e[3], mean_ref=d[f"{ref}_{m}"].mean() if m != "n" else np.nan))
for u in ("union_lo", "union_hi"):
    for m in ("maoc", "old"):
        d = T.dropna(subset=[f"{u}_{m}", f"oa_{m}"]).copy()
        if len(d) < 30: continue
        d["diff"] = d[f"{u}_{m}"] - d[f"oa_{m}"]; e = boot_diff(d, "diff")
        out.append(dict(pair=f"{u} - oa", metric=m, est=e[0], lo=e[1], hi=e[2], papers=e[3], mean_ref=d[f"oa_{m}"].mean()))
O = pd.DataFrame(out); O.to_csv(c.OUT + "results/e8_paired_sources.csv", index=False)
pd.set_option("display.width", 200); print(O.round(3).to_string(index=False))
# by era for the OA pair sets
rows = []
for era, g in T.groupby("era", observed=True):
    for other in ("crossref", "grobid"):
        d = g.dropna(subset=[f"{other}_maoc", "oa_maoc"])
        if len(d) >= 30:
            e = boot_diff(d.assign(diff=d[f"{other}_maoc"] - d.oa_maoc), "diff"); rows.append(dict(era=era, pair=f"{other} - oa", est=e[0], lo=e[1], hi=e[2], papers=e[3]))
pd.DataFrame(rows).to_csv(c.OUT + "results/e8_sources_by_era.csv", index=False); print(pd.DataFrame(rows).round(3).to_string(index=False))
