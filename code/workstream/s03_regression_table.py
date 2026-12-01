"""S03: one table for the regression models M1-M5 (task 4).
Re-fits the exact specification of src/analysis.py (lines 327-358) on the final dataset:
  y = b0 + b1 t + b2 t15 + b3 t20 [+ venue dummies (ref VLDB)] [+ ML-title flag] [+ log(#dated refs)] [+ source dummies (ref OpenAlex)]
  t = (year-1990)/10, t15 = max(year-2015,0)/10, t20 = max(year-2020,0)/10; OLS on 21,781 papers; SEs clustered by publication year (36 clusters).
Outcomes: paper-level mAoC (years) and old share (percentage points = 100 x share).
Adds: 95% CIs, R2, adj. R2, RMSE, AIC/BIC (OLS likelihood), derived decade slopes, wild-cluster-bootstrap p-values (stored e3 results) and a check against the stored regression_maoc_old.csv.
Outputs outputs/regression/: regression_long.csv, regression_table_{maoc,old}.{csv,md,tex}, regression_fit.csv, check_vs_stored.csv
"""
import sys, os, re, json
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
sys.path.insert(0, os.path.dirname(__file__))
import common as c

OUTD = c.OUT / "regression"; OUTD.mkdir(parents=True, exist_ok=True)
P, C = c.load_final()
R = P.copy()
MLT = re.compile(r"\b(deep|neural|learn(ing|ed)?|transformer|bert|gpt|llm|language model|embedding|reinforcement|gan|attention|convolution|representation)\b", re.I)
R["ml"] = R.title.fillna("").map(lambda t: int(bool(MLT.search(t))))
R["t"] = (R.year - 1990) / 10.0; R["t15"] = np.maximum(R.year - 2015, 0) / 10.0; R["t20"] = np.maximum(R.year - 2020, 0) / 10.0
R["loglen"] = np.log(R.n)
R["old_pp"] = 100 * R["old"]               # percentage points; stored results use the share (x100 here)
VD = pd.get_dummies(R.venue).drop(columns="VLDB").astype(int); VD.columns = ["venue_" + x.replace(" ", "_") for x in VD.columns]
SD = pd.get_dummies(R.source).drop(columns="oa").astype(int); SD.columns = ["source_" + x for x in SD.columns]
R = pd.concat([R, VD, SD], axis=1); vt = " + ".join(VD.columns); st = " + ".join(SD.columns)
forms = {"M1": "t + t15 + t20", "M2": f"t + t15 + t20 + {vt}", "M3": f"t + t15 + t20 + {vt} + ml", "M4": f"t + t15 + t20 + {vt} + ml + loglen", "M5": f"t + t15 + t20 + {vt} + ml + loglen + {st}"}
desc = {"M1": "year trend", "M2": "+ venue", "M3": "+ ML in title", "M4": "+ list length", "M5": "+ source"}
LABEL = {"Intercept": "Intercept", "t": "Slope 1990-2014 (per decade)", "t15": "Slope change at 2015", "t20": "Slope change at 2020",
         "venue_CIDR": "CIDR", "venue_EDBT": "EDBT", "venue_ICDE": "ICDE", "venue_ICDT": "ICDT", "venue_PODS": "PODS", "venue_SIGMOD": "SIGMOD", "venue_TODS": "TODS", "venue_VLDB_Journal": "VLDB Journal",
         "ml": "ML word in title", "loglen": "log(# dated references)", "source_agent3": "Source: agent-collected", "source_crossref": "Source: Crossref", "source_grobid": "Source: GROBID", "source_s2t": "Source: Semantic Scholar"}
DER = [("slope per decade 1990-2014", "t = 0"), ("slope per decade 2015-2019", "t + t15 = 0"), ("slope per decade 2020-2025", "t + t15 + t20 = 0")]
rows, fit = [], []
for dep, dcol in (("maoc", "maoc"), ("old", "old_pp")):
    for mname, rhs in forms.items():
        m = smf.ols(f"{dcol} ~ {rhs}", data=R).fit(cov_type="cluster", cov_kwds={"groups": R.year})
        ci = m.conf_int()
        for term in m.params.index:
            rows.append(dict(dep=dep, model=mname, term=term, label=LABEL.get(term, term), coef=m.params[term], se=m.bse[term], ci_lo=ci.loc[term, 0], ci_hi=ci.loc[term, 1], p=m.pvalues[term]))
        for lab, expr in DER:
            tt = m.t_test(expr); b = float(tt.effect[0]); se = float(tt.sd[0][0])
            rows.append(dict(dep=dep, model=mname, term=lab, label="Decade slope " + lab[-9:], coef=b, se=se, ci_lo=b - 1.96 * se, ci_hi=b + 1.96 * se, p=float(tt.pvalue)))
        k = int(m.df_model) + 1
        fit.append(dict(dep=dep, model=mname, spec=desc[mname], n=int(m.nobs), clusters=R.year.nunique(), k=k, r2=m.rsquared, adj_r2=m.rsquared_adj, rmse=float(np.sqrt(m.scale)), aic=m.aic, bic=m.bic))
L = pd.DataFrame(rows); F = pd.DataFrame(fit)
L.to_csv(OUTD / "regression_long.csv", index=False); F.to_csv(OUTD / "regression_fit.csv", index=False)

# ---- check against the stored results used in the paper (src/analysis.py output)
S = pd.read_csv(c.ROOT / "results" / "regression_maoc_old.csv")
S2 = S.assign(coef_new=np.nan, se_new=np.nan, r2_new=np.nan)
chk = []
for _, r in S.iterrows():
    mn = r.model.split()[0]
    q = L[(L.dep == r.dep) & (L.model == mn) & (L.term == r.term)]
    scale = 100 if r.dep == "old" else 1
    if len(q):
        chk.append(dict(dep=r.dep, model=mn, term=r.term, coef_stored=r.coef * scale, coef_new=q.coef.iloc[0], se_stored=r.se * scale, se_new=q.se.iloc[0],
                        r2_stored=r.r2, r2_new=F[(F.dep == r.dep) & (F.model == mn)].r2.iloc[0]))
chk = pd.DataFrame(chk); chk["max_abs_diff"] = np.maximum((chk.coef_stored - chk.coef_new).abs(), (chk.se_stored - chk.se_new).abs())
chk.to_csv(OUTD / "check_vs_stored.csv", index=False)
print("terms compared:", len(chk), " max abs diff coef/se:", chk.max_abs_diff.max(), " max R2 diff:", (chk.r2_stored - chk.r2_new).abs().max())

# ---- wild bootstrap p-values (stored e3; rerun-checked 2026-11-23)
W = pd.read_csv(c.R2 / "results" / "e3_bootstrap_inference.csv")
W.to_csv(OUTD / "wild_bootstrap_p_stored_e3.csv", index=False)

# ---- formatted tables
def stars(p): return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
order = ["Intercept", "t", "t15", "t20", "venue_CIDR", "venue_EDBT", "venue_ICDE", "venue_ICDT", "venue_PODS", "venue_SIGMOD", "venue_TODS", "venue_VLDB_Journal", "ml", "loglen",
         "source_agent3", "source_crossref", "source_grobid", "source_s2t"]
der_order = [d[0] for d in DER]
def wide(dep, nd=2):
    rows_ = []
    for term in order + der_order:
        r = dict(term=LABEL.get(term, term.replace("slope per decade", "Decade slope")))
        for mn in forms:
            q = L[(L.dep == dep) & (L.model == mn) & (L.term == term)]
            r[mn] = ("" if q.empty else (f"{q.coef.iloc[0]:.{nd}f}{stars(q.p.iloc[0])}", f"({q.se.iloc[0]:.{nd}f})", f"[{q.ci_lo.iloc[0]:.{nd}f}, {q.ci_hi.iloc[0]:.{nd}f}]"))
        rows_.append(r)
    return rows_
for dep, title, nd in (("maoc", "Paper-level mean age of citation (years)", 2), ("old", "Paper-level share of references >= 10 years old (percentage points)", 1)):
    rw = wide(dep, nd); f = F[F.dep == dep].set_index("model")
    # csv: one row per term x statistic
    flat = []
    for r in rw:
        if all(r[m] == "" for m in forms): continue
        for i, stat in enumerate(["coef", "se", "ci95"]):
            flat.append({"term": r["term"] if i == 0 else "", "stat": stat, **{m: ("" if r[m] == "" else r[m][i]) for m in forms}})
    for lab, col, fm in (("Observations", "n", "{:,}"), ("Clusters (publication years)", "clusters", "{}"), ("Parameters", "k", "{}"), ("R2", "r2", "{:.3f}"), ("Adjusted R2", "adj_r2", "{:.3f}"), ("Residual SD", "rmse", "{:.3f}"), ("AIC", "aic", "{:,.0f}"), ("BIC", "bic", "{:,.0f}")):
        flat.append({"term": lab, "stat": "", **{m: fm.format(f.loc[m, col]) for m in forms}})
    pd.DataFrame(flat).to_csv(OUTD / f"regression_table_{dep}.csv", index=False)
    md = [f"### Regression table, outcome: {title}", "", "OLS, SEs clustered by publication year (36 clusters), 95% CIs from the normal approximation. Stars: * p<0.05, ** p<0.01, *** p<0.001 (analytic cluster-robust p).", "",
          "| | " + " | ".join(f"{m} {desc[m]}" for m in forms) + " |", "|---|" + "---|" * 5]
    for r in rw:
        if all(r[m] == "" for m in forms): continue
        md.append(f"| {r['term']} | " + " | ".join("" if r[m] == "" else f"{r[m][0]}<br>{r[m][1]}<br>{r[m][2]}" for m in forms) + " |")
    for lab, col, fm in (("Observations", "n", "{:,}"), ("Clusters", "clusters", "{}"), ("R2", "r2", "{:.3f}"), ("Adj. R2", "adj_r2", "{:.3f}"), ("Residual SD", "rmse", "{:.3f}"), ("AIC", "aic", "{:,.0f}")):
        md.append(f"| {lab} | " + " | ".join(fm.format(f.loc[m, col]) for m in forms) + " |")
    (OUTD / f"regression_table_{dep}.md").write_text("\n".join(md))
    tex = [r"\begin{table*}[t]", r"\centering\footnotesize", rf"\caption{{Regression models M1--M5. Outcome: {title.replace('>=', '$\\ge$')}. Coefficient, cluster-robust standard error (by publication year, 36 clusters) in parentheses, 95\% confidence interval in brackets. $^{{*}}p<0.05$, $^{{**}}p<0.01$, $^{{***}}p<0.001$. Reference categories: VLDB, OpenAlex. Decade slopes are linear combinations of $t$, $t_{{15}}$, $t_{{20}}$.}}",
           rf"\label{{tab:reg-{dep}}}", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}l" + "c" * 5 + r"@{}}", r"\toprule", " & " + " & ".join(f"{m}" for m in forms) + r" \\", " & " + " & ".join(desc[m] for m in forms) + r" \\", r"\midrule"]
    for r in rw:
        if all(r[m] == "" for m in forms): continue
        if r["term"].startswith("Decade slope"):
            if r["term"].endswith("1990-2014"): tex.append(r"\midrule")
        for i in range(3):
            cells = []
            for m in forms:
                v = r[m]
                if v == "": cells.append("")
                else:
                    s = v[i]
                    if i == 0:
                        st_ = re.search(r"\*+$", s); base = s.rstrip("*"); s = base + (r"$^{" + st_.group(0) + "}$" if st_ else "")
                    cells.append(s)
            tex.append((r["term"] if i == 0 else "") + " & " + " & ".join(cells) + r" \\")
    tex.append(r"\midrule")
    for lab, col, fm in (("Observations", "n", "{:,}"), ("Clusters", "clusters", "{}"), ("$R^2$", "r2", "{:.3f}"), ("Adj.\\ $R^2$", "adj_r2", "{:.3f}"), ("Residual SD", "rmse", "{:.2f}"), ("AIC", "aic", "{:,.0f}")):
        tex.append(f"{lab} & " + " & ".join(fm.format(f.loc[m, col]).replace(",", r"\,") for m in forms) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUTD / f"regression_table_{dep}.tex").write_text("\n".join(tex))

# ---- key quantities quoted in the text, recomputed
M5 = L[(L.dep == "maoc") & (L.model == "M5")].set_index("term"); M4 = L[(L.dep == "maoc") & (L.model == "M4")].set_index("term"); O5 = L[(L.dep == "old") & (L.model == "M5")].set_index("term")
K = {"M5_ml": [M5.loc["ml", "coef"], M5.loc["ml", "se"]], "M5_loglen": [M5.loc["loglen", "coef"], M5.loc["loglen", "se"]], "M5_doubling_effect": M5.loc["loglen", "coef"] * np.log(2), "M4_doubling_effect": M4.loc["loglen", "coef"] * np.log(2),
     "M5_slopes": [[M5.loc[t_, "coef"], M5.loc[t_, "se"]] for t_ in der_order], "M5_R2": F[(F.dep == "maoc") & (F.model == "M5")].r2.iloc[0],
     "M5_old_post2020_pp": [O5.loc["slope per decade 2020-2025", "coef"], O5.loc["slope per decade 2020-2025", "se"], O5.loc["slope per decade 2020-2025", "p"]],
     "R2_by_model_maoc": F[F.dep == "maoc"].set_index("model").r2.round(3).to_dict(), "R2_by_model_old": F[F.dep == "old"].set_index("model").r2.round(3).to_dict()}
json.dump(K, open(OUTD / "key_quantities.json", "w"), indent=1, default=float)
print(json.dumps(K, indent=1, default=float)); print(F.round(3).to_string())
