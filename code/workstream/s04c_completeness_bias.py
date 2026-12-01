"""S04c: completeness and bias evidence that does not need new PDFs (task 2).
  (1) the earlier LLM pre-screen (299 papers with local PDFs): recall, spurious entries and wrong years by source x era;
  (2) Semantic Scholar reference counts for all papers that have one (S2 count >= 10): how long is our list relative to S2's, by source, period and community;
  (3) bias of incomplete lists: within venue x year cells, are papers whose list is short relative to S2's older or younger than complete ones?
      (fixed-effects comparison; a short list that lacks young references shows up as a positive difference);
  (4) coverage: which DBLP papers are absent, by venue x period, and how many of them could have reference lists (>= 5 pages).
Outputs outputs/validation/completeness_*.csv
"""
import sys, os, re, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); import common as c
OUTD = c.OUT / "validation"
P, C = c.load_final()
rng = np.random.default_rng(11)

# (1) pre-screen
M = pd.read_csv(c.R2 / "prescreen" / "prescreen_merged.csv")
M = M[M.verdict != "cannot_judge"].copy()
M["recall"] = 1 - M.n_missing / M.true_n_refs
M["spurious_share"] = M.n_spurious / M.our_n
M["year_wrong_share"] = M.year_wrong / M.year_checked
t1 = M.groupby(["source", "era"], observed=True).agg(papers=("key", "size"), true_refs=("true_n_refs", "sum"), recall_mean=("recall", "mean"), recall_pooled=("n_missing", lambda s: 1 - s.sum() / M.loc[s.index, "true_n_refs"].sum()),
                                                     spurious_share=("spurious_share", "mean"), year_wrong_share=("year_wrong", lambda s: s.sum() / M.loc[s.index, "year_checked"].sum()), verdict_ok=("verdict", lambda s: (s == "ok").mean()))
t1.round(3).to_csv(OUTD / "completeness_prescreen_by_source_era.csv"); print(t1.round(3).to_string())
tt = M.agg(dict(true_n_refs="sum", n_missing="sum", n_spurious="sum", our_n="sum", year_wrong="sum", year_checked="sum"))
json.dump(dict(papers=len(M), recall_pooled=1 - tt.n_missing / tt.true_n_refs, spurious_share=tt.n_spurious / tt.our_n, year_wrong_share=tt.year_wrong / tt.year_checked), open(OUTD / "completeness_prescreen_overall.json", "w"), indent=1)

# (2) S2 ratio
Q = P[P.refs_s2_ratio.notna()].copy()
Q["bin"] = pd.cut(Q.refs_s2_ratio, [0, 0.6, 0.8, 1.0, 100], labels=["<0.6", "0.6-0.8", "0.8-1.0", ">=1.0"], right=False)
t2 = pd.concat([Q.groupby("source").agg(papers=("pid", "size"), ratio_median=("refs_s2_ratio", "median"), share_lt06=("refs_s2_ratio", lambda s: (s < 0.6).mean()), share_lt08=("refs_s2_ratio", lambda s: (s < 0.8).mean())).assign(by="source"),
                Q.groupby("period", observed=True).agg(papers=("pid", "size"), ratio_median=("refs_s2_ratio", "median"), share_lt06=("refs_s2_ratio", lambda s: (s < 0.6).mean()), share_lt08=("refs_s2_ratio", lambda s: (s < 0.8).mean())).assign(by="period"),
                Q.groupby("community").agg(papers=("pid", "size"), ratio_median=("refs_s2_ratio", "median"), share_lt06=("refs_s2_ratio", lambda s: (s < 0.6).mean()), share_lt08=("refs_s2_ratio", lambda s: (s < 0.8).mean())).assign(by="community"),
                Q.groupby("venue").agg(papers=("pid", "size"), ratio_median=("refs_s2_ratio", "median"), share_lt06=("refs_s2_ratio", lambda s: (s < 0.6).mean()), share_lt08=("refs_s2_ratio", lambda s: (s < 0.8).mean())).assign(by="venue")])
t2.round(3).to_csv(OUTD / "completeness_s2_ratio_by_stratum.csv"); print(t2.round(3).to_string()); N = dict(papers_with_s2_count=len(Q), share_of_dataset=len(Q) / len(P))

# (3) bias of short lists, within venue x year cells
Q["cell"] = Q.venue + "|" + Q.year.astype(str)
def fe_diff(d, grp_col, base, other):
    d = d[d[grp_col].isin([base, other])].copy(); d["x"] = (d[grp_col] == other).astype(float)
    for v in ("maoc", "old", "x"): d[v + "_d"] = d[v] - d.groupby("cell")[v].transform("mean")
    d = d[d.groupby("cell").pid.transform("size") >= 2]
    X = d.x_d.values;
    if (X ** 2).sum() == 0: return (np.nan, np.nan, np.nan, np.nan, len(d))
    out = []
    for v in ("maoc_d", "old_d"):
        b = (X * d[v].values).sum() / (X ** 2).sum(); res = d[v].values - b * X
        # cluster-robust by cell
        sc = pd.Series(X * res).groupby(d.cell.values).sum(); se = np.sqrt((sc ** 2).sum()) / (X ** 2).sum(); out += [b, se]
    return (*out, len(d))
rows = []
for lab, mask in [("all", np.ones(len(Q), bool))] + [(pl, (Q.period == pl).values) for pl in c.PERIOD_LABELS] + [(f"community: {cm}", (Q.community == cm).values) for cm in ["systems", "theory+journals"]]:
    d = Q[mask]
    for base, other in [(">=1.0", "<0.6"), ("0.8-1.0", "0.6-0.8"), ("0.8-1.0", "<0.6")]:
        d2 = d.assign(g=d.bin.astype(str)); b, se, bo, seo, n = fe_diff(d2, "g", base, other)
        rows.append(dict(subset=lab, comparison=f"{other} vs {base}", d_maoc_years=b, se=se, d_old_share_pp=100 * bo, se_old_pp=100 * seo, papers=n, n_other=int((d2.g == other).sum())))
B = pd.DataFrame(rows); B.to_csv(OUTD / "completeness_bias_short_lists_fe.csv", index=False); print(B.round(3).to_string())

# (4) coverage: missing papers by venue x period
D = c.load_dblp(main_only=True); D = D[D.year.between(1990, 2025)].copy(); D["in_study"] = D.dblp_key.isin(P.dblp_key)
def npg(s):
    if not isinstance(s, str): return np.nan
    m = re.match(r"^(?:\d+:)?(\d+)\s*-\s*(?:\d+:)?(\d+)$", s.strip())
    if m:
        a, b = int(m[1]), int(m[2]); return b - a + 1 if b >= a else np.nan
    return 1 if re.match(r"^\d+$", s.strip()) else np.nan
D["pn"] = D.pages.map(npg)
cv = D.groupby(["venue", "period"], observed=True).agg(dblp=("dblp_key", "size"), in_study=("in_study", "sum"), missing=("in_study", lambda s: int((~s).sum())), missing_ge5pp=("pn", lambda s: 0)).reset_index()
cv["missing_ge5pp"] = [int(((D.venue == r.venue) & (D.period == r.period) & ~D.in_study & (D.pn >= 5)).sum()) for r in cv.itertuples()]
cv["coverage_pct"] = (100 * cv.in_study / cv.dblp).round(1); cv.to_csv(OUTD / "coverage_missing_by_venue_period.csv", index=False)
print(cv.pivot(index="venue", columns="period", values="coverage_pct").to_string()); print(cv.pivot(index="venue", columns="period", values="missing_ge5pp").to_string())
json.dump(N, open(OUTD / "completeness_numbers.json", "w"), indent=1)
