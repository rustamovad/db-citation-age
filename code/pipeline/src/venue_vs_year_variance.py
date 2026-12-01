"""Share of the variance of paper-level mean age of citation (and old share) explained by venue, by year, and by both. Main track, >=5 dated refs, ages 0-100."""
import pandas as pd, numpy as np
import statsmodels.formula.api as smf
P = pd.read_parquet("data/clean/papers.parquet"); CC = pd.read_parquet("data/clean/citations.parquet")
CC = CC[CC.aoc.between(0, 100) & CC.cited_year.notna()].assign(old=lambda d: d.aoc >= 10)
m = CC.groupby("citing_pid").agg(maoc=("aoc", "mean"), n=("aoc", "size"), old=("old", "mean"))
P = P.merge(m, left_on="pid", right_index=True); P = P[(P.n >= 5) & (P.track == "main") & P.year.between(1990, 2025)]
rows = []
for y in ["maoc", "old"]:
    for lab, d in [("since 2015", P[P.year >= 2015]), ("1990-2025", P)]:
        v = smf.ols(f"{y} ~ C(venue)", d).fit().rsquared; yr = smf.ols(f"{y} ~ C(year)", d).fit().rsquared; full = smf.ols(f"{y} ~ C(venue) + C(year)", d).fit().rsquared
        rows.append(dict(measure=y, period=lab, papers=len(d), r2_venue=v, r2_year=yr, r2_both=full, venue_beyond_year=full - yr, year_beyond_venue=full - v))
T = pd.DataFrame(rows); T.to_csv("results/venue_vs_year_variance.csv", index=False); print(T.round(3).to_string(index=False))
q = P[P.year >= 2015]
th = q[q.venue.isin(["ICDT", "PODS", "TODS", "VLDB Journal"])].maoc.mean(); sy = q[q.venue.isin(["SIGMOD", "VLDB", "ICDE", "EDBT"])].maoc.mean()
print("since 2015: theory+journals", round(th, 2), "systems", round(sy, 2), "gap", round(th - sy, 2), "| CIDR", round(q[q.venue == "CIDR"].maoc.mean(), 2))
print(q.groupby("venue").maoc.agg(["mean", "size"]).round(2).to_string())

# cut-off sensitivity and within-cell variation
rows = []
for cut in (2013, 2014, 2015, 2016, 2017, 2018):
    d = P[P.year >= cut]
    v = smf.ols("maoc ~ C(venue)", d).fit().rsquared; yr = smf.ols("maoc ~ C(year)", d).fit().rsquared
    cell = smf.ols("maoc ~ C(venue):C(year)", d).fit().rsquared
    rows.append(dict(from_year=cut, papers=len(d), r2_venue=v, r2_year=yr, r2_venue_x_year_cells=cell))
S = pd.DataFrame(rows); S.to_csv("results/venue_vs_year_variance_cutoffs.csv", index=False); print(S.round(3).to_string(index=False))
