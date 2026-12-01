"""Source confound on the post-2020 claim: yearly mean age and the post-2020 slope using only papers whose list comes from OpenAlex (and, for contrast, all papers).
Same regression as analysis.py (decades since 1990, slope changes at 2015 and 2020, venue dummies, ML-in-title flag, log list length), year-clustered SEs; no source dummies."""
import re
src = open("src/analysis.py").read().split("# ------------------------------------------------------------------ Q1")[0]
exec(compile(src, "analysis_head", "exec"))
import numpy as np, pandas as pd, statsmodels.formula.api as smf
MLT = re.compile(r"\b(deep|neural|learn(ing|ed)?|transformer|bert|gpt|llm|language model|embedding|reinforcement|gan|attention|convolution|representation)\b", re.I)
P = P.copy(); P["ml"] = P.title.fillna("").map(lambda t: int(bool(MLT.search(t))))
P["t"] = (P.year - 1990) / 10.0; P["t15"] = np.maximum(P.year - 2015, 0) / 10.0; P["t20"] = np.maximum(P.year - 2020, 0) / 10.0; P["loglen"] = np.log(P.n)
VD = pd.get_dummies(P.venue).drop(columns="VLDB").astype(int); VD.columns = ["venue_" + c.replace(" ", "_") for c in VD.columns]
P = pd.concat([P, VD], axis=1); rhs = "t + t15 + t20 + " + " + ".join(VD.columns) + " + ml + loglen"
rows = []
for lab, d in (("all papers", P), ("OpenAlex lists only", P[P.source == "oa"])):
    for dep in ("maoc", "old"):
        m = smf.ols(f"{dep} ~ {rhs}", data=d).fit(cov_type="cluster", cov_kwds={"groups": d.year})
        sl = m.t_test("t + t15 + t20 = 0")
        rows.append(dict(sample=lab, measure=dep, papers=len(d), post2020_slope_per_decade=float(np.squeeze(sl.effect)), se=float(np.squeeze(sl.sd)), p=float(np.squeeze(sl.pvalue)),
                         change_in_slope_at_2020=m.params["t20"], se_change=m.bse["t20"], p_change=m.pvalues["t20"]))
    y = d.groupby("year").maoc.mean(); rows.append(dict(sample=lab, measure="yearly mean maoc", papers=len(d), y2019=y[2019], y2021=y[2021], y2023=y[2023], y2025=y[2025]))
    n = d.groupby("year").size(); rows[-1].update(n2019=int(n[2019]), n2025=int(n[2025]))
T = pd.DataFrame(rows); T.to_csv("results/oa_only_post2020.csv", index=False); print(T.round(3).to_string(index=False))
print("share of papers by source, 2023-25:", P[P.year >= 2023].source.value_counts(normalize=True).round(3).to_dict(), "| 2019:", P[P.year == 2019].source.value_counts(normalize=True).round(3).to_dict())
