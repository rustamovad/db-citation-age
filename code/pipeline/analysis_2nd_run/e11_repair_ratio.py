"""E11: sensitivity of yearly mean maoc to the repair ratio (GROBID/Crossref replace an OpenAlex list that holds < ratio x as many references). Does not overwrite any data."""
import sys
sys.path.insert(0, "src")
import numpy as np, pandas as pd
import clean as CL
dblp, srcs = CL.load()
out = {}
for ratio in (0.6, 0.7, 0.8, 0.9):
    P, R = CL.merge_sources(dblp, srcs, repair_ratio=ratio)
    p, c, rep = CL.clean(dblp, P, R)
    c = c[c.aoc.between(0, 100) & c.cited_year.notna()]
    g = c.groupby("citing_pid").aoc.agg(["mean", "size"]); p = p.merge(g, left_on="dblp_key", right_index=True)
    if "track" in p: p = p[p.track == "main"]
    p = p[(p["size"] >= 5) & p.year.between(1990, 2025)]
    y = p.groupby("year")["mean"].mean(); out[ratio] = y
    print(ratio, "papers", len(p), "replaced-by-source", p.source.value_counts().to_dict(), "overall mean", round(p["mean"].mean(), 3), flush=True)
T = pd.DataFrame(out); T.to_csv("2nd_run_of_improving/results/e11_repair_ratio_yearly.csv")
d = T.sub(T[0.8], axis=0)
print("max abs yearly difference vs 0.8:", d.abs().max().round(3).to_dict())
print("after-2017 max abs diff vs 0.8:", d.loc[2017:].abs().max().round(3).to_dict())

# post-2020 slope of maoc under each ratio (venue, ML flag, log length, source dummies; clustered by year)
import re, statsmodels.formula.api as smf
MLT = re.compile(r"\b(deep|neural|learn(ing|ed)?|transformer|bert|gpt|llm|language model|embedding|reinforcement|gan|attention|convolution|representation)\b", re.I)
rows = []
for ratio in (0.6, 0.7, 0.8, 0.9):
    P, R = CL.merge_sources(dblp, srcs, repair_ratio=ratio); p, c, rep = CL.clean(dblp, P, R)
    c = c[c.aoc.between(0, 100) & c.cited_year.notna()]
    g = c.groupby("citing_pid").aoc.agg(["mean", "size"]); p = p.merge(g, left_on="dblp_key", right_index=True)
    if "track" in p: p = p[p.track == "main"]
    p = p[(p["size"] >= 5) & p.year.between(1990, 2025)].copy()
    p["ml"] = p.title.fillna("").map(lambda t: int(bool(MLT.search(t)))); p["t"] = (p.year - 1990) / 10; p["t15"] = np.maximum(p.year - 2015, 0) / 10; p["t20"] = np.maximum(p.year - 2020, 0) / 10; p["loglen"] = np.log(p["size"])
    for lab, f in (("with source", "mean ~ t+t15+t20+C(venue)+ml+loglen+C(source)"), ("no source", "mean ~ t+t15+t20+C(venue)+ml+loglen")):
        m = smf.ols(f, p).fit(cov_type="cluster", cov_kwds={"groups": p.year}); b = m.params; V = m.cov_params(); r = np.zeros(len(b))
        for k in ("t", "t15", "t20"): r[list(b.index).index(k)] = 1
        rows.append(dict(ratio=ratio, spec=lab, post2020_slope=float(r @ b.values), se=float(np.sqrt(r @ V.values @ r))))
S = pd.DataFrame(rows); S.to_csv("2nd_run_of_improving/results/e11_repair_ratio_slope.csv", index=False); print(S.round(3).to_string(index=False))
