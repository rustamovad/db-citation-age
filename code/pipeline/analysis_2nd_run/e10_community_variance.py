"""E10: (a) mean age by community and rolling-window venue/year R2 (figure), (b) old-share post-2020 slope with/without ML term and in non-ML papers,
(c) period differences DB-ACL by averaging yearly means vs paper-level means."""
import re, sys
import numpy as np, pandas as pd, statsmodels.formula.api as smf
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "2nd_run_of_improving/src"); import common as c
OUT = c.OUT + "results/"
P, CC = c.load_db(); P = P.reset_index(drop=True)
TH = ["ICDT", "PODS", "TODS", "VLDB Journal"]; SY = ["SIGMOD", "VLDB", "ICDE", "EDBT"]
P["comm"] = np.where(P.venue.isin(TH), "Theory venues and journals", np.where(P.venue.isin(SY), "Systems venues", "CIDR"))
# (a) rolling windows (10-year), paper level, venue and year R2
rows = []
for y0 in range(1990, 2017):
    d = P[P.year.between(y0, y0 + 9)]
    rows.append(dict(start=y0, end=y0 + 9, papers=len(d), r2_venue=smf.ols("maoc ~ C(venue)", d).fit().rsquared, r2_year=smf.ols("maoc ~ C(year)", d).fit().rsquared))
R = pd.DataFrame(rows); R.to_csv(OUT + "e10_rolling_variance.csv", index=False); print(R.round(3).to_string(index=False))
G = P.groupby(["comm", "year"]).maoc.agg(["mean", "std", "size"]).reset_index(); G["se"] = G["std"] / np.sqrt(G["size"]); G.to_csv(OUT + "e10_community_means.csv", index=False)
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
col = {"Theory venues and journals": "#1b6ca8", "Systems venues": "#c4551d", "CIDR": "#6a6a6a"}
for k, d in G.groupby("comm"):
    d = d[d["size"] >= 5] if k != "CIDR" else d[d["size"] >= 5]
    ax[0].plot(d.year, d["mean"], color=col[k], lw=1.4, label=k); ax[0].fill_between(d.year, d["mean"] - 1.96 * d.se, d["mean"] + 1.96 * d.se, color=col[k], alpha=.15, lw=0)
ax[0].set_xlabel("Publication year"); ax[0].set_ylabel("Mean age of citation (years)"); ax[0].legend(frameon=False, fontsize=6.5); ax[0].set_title("(a) By community", fontsize=7.5, loc="left")
mid = R.start + 4.5
ax[1].plot(mid, 100 * R.r2_venue, color="#1b6ca8", lw=1.4, label="Venue"); ax[1].plot(mid, 100 * R.r2_year, color="#c4551d", lw=1.4, label="Publication year")
ax[1].set_xlabel("Centre of ten-year window"); ax[1].set_ylabel("Share of variance of paper-level age (%)"); ax[1].legend(frameon=False, fontsize=6.5); ax[1].set_title("(b) Variance explained, ten-year windows", fontsize=7.5, loc="left")
plt.tight_layout(); plt.savefig("Paper/figures/f_community_variance.pdf", bbox_inches="tight")
# (b) old share post-2020, M5-like without cluster bootstrap: OLS cluster by year
MLT = re.compile(r"\b(deep|neural|learn(ing|ed)?|transformer|bert|gpt|llm|language model|embedding|reinforcement|gan|attention|convolution|representation)\b", re.I)
P["ml"] = P.title.fillna("").map(lambda t: int(bool(MLT.search(t))))
P["t"] = (P.year - 1990) / 10; P["t15"] = np.maximum(P.year - 2015, 0) / 10; P["t20"] = np.maximum(P.year - 2020, 0) / 10; P["loglen"] = np.log(P.n); P["old100"] = 100 * P.old
rows = []
for lab, d, f in [("all, with ML", P, "old100 ~ t+t15+t20+C(venue)+ml+loglen+C(source)"), ("all, without ML", P, "old100 ~ t+t15+t20+C(venue)+loglen+C(source)"), ("non-ML papers only", P[P.ml == 0], "old100 ~ t+t15+t20+C(venue)+loglen+C(source)"),
                  ("all, with ML, no source", P, "old100 ~ t+t15+t20+C(venue)+ml+loglen")]:
    m = smf.ols(f, d).fit(cov_type="cluster", cov_kwds={"groups": d.year}); b = m.params; V = m.cov_params(); r = np.zeros(len(b)); 
    for k in ("t", "t15", "t20"): r[list(b.index).index(k)] = 1
    est = r @ b.values; se = np.sqrt(r @ V.values @ r); rows.append(dict(spec=lab, papers=len(d), post2020_slope_old_share_points_per_decade=est, se=se, ml_coef=b.get("ml", np.nan)))
O = pd.DataFrame(rows); O.to_csv(OUT + "e10_old_share_post2020.csv", index=False); print(O.round(3).to_string(index=False))
# same for maoc without source (for the record)
for lab, f in [("maoc no source", "maoc ~ t+t15+t20+C(venue)+ml+loglen"), ("maoc with source", "maoc ~ t+t15+t20+C(venue)+ml+loglen+C(source)")]:
    m = smf.ols(f, P).fit(cov_type="cluster", cov_kwds={"groups": P.year}); b = m.params; V = m.cov_params(); r = np.zeros(len(b))
    for k in ("t", "t15", "t20"): r[list(b.index).index(k)] = 1
    print(lab, round(r @ b.values, 3), round(float(np.sqrt(r @ V.values @ r)), 3))
# (c) period differences
acl, ab, _ = c.load_acl(); ya = acl.groupby("year").maoc.mean(); yd = P.groupby("year").maoc.mean()
for lo, hi in [(1990, 1999), (2000, 2009), (2010, 2019), (2020, 2021)]:
    print(lo, hi, "yearly-mean diff", round(yd[lo:hi].mean() - ya[lo:hi].mean(), 2), "paper-level diff", round(P[P.year.between(lo, hi)].maoc.mean() - acl[acl.year.between(lo, hi)].maoc.mean(), 2))
print("old share DB 2018,2025; ACL 2014,2021:", P[P.year == 2018].old.mean(), P[P.year == 2025].old.mean())
