"""Figure for improvement run 2: (a) recovery of lambda for 3x3 truth/analyst supplies, (b) rise of lambda 2013-16 -> 2019-21 recovered under each analyst supply,
(c) post-2017 slope change of lambda under the three supplies with bootstrap CI, (d) database paired differences (source - OpenAlex) and union bounds."""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "2nd_run_of_improving/src")
import common as c

DB, AC = "#1f77b4", "#d95f02"
R = c.OUT + "results/"
s1, s3 = pd.read_csv(R + "e5_recovery_s1_grid.csv"), pd.read_csv(R + "e5_recovery_s3_gap.csv")
e6, e8 = pd.read_csv(R + "e6_three_supplies.csv"), pd.read_csv(R + "e8_paired_sources.csv")
fig, ax = plt.subplots(2, 2, figsize=(12, 8.2))
a = ax[0, 0]; names = ["own field", "CS", "all"]; code = ["field", "cs", "all"]
for k, (f, col) in enumerate((("DB", DB), ("ACL", AC))):
    for i, t in enumerate(code):
        for j, an in enumerate(code):
            r = s1[(s1.field == f) & (s1.truth == t) & (s1.analyst == an)].iloc[0]
            a.bar(i * 4 + j + (0.0 if k == 0 else 0.0) + k * 13, r.bias, color=col, width=.8, alpha=.85)
            a.text(i * 4 + j + k * 13, r.bias + (0.002 if r.bias >= 0 else -0.005), an[0].upper(), ha="center", fontsize=7)
a.axhline(0, color="k", lw=.6); a.set_xticks([1, 5, 9, 14, 18, 22]); a.set_xticklabels([f"truth: {n}" for n in names] * 2, fontsize=7.5, rotation=15)
a.set_title("a  Bias of the ageing rate λ (true λ = 0.06); letters = supply used by the analyst", fontsize=9.5); a.set_ylabel("estimated − true λ")
a.text(.02, .95, "databases", transform=a.transAxes, color=DB, fontsize=9, va="top"); a.text(.55, .95, "NLP", transform=a.transAxes, color=AC, fontsize=9, va="top")
a = ax[0, 1]; x = np.arange(len(s3)); a.bar(x - .2, s3.rise_ACL_est, .4, color=AC, label="NLP estimated"); a.bar(x + .2, s3.rise_DB_est, .4, color=DB, label="databases estimated")
a.axhline(s3.rise_ACL_true.iloc[0], color=AC, ls="--", lw=1); a.axhline(s3.rise_DB_true.iloc[0], color=DB, ls="--", lw=1)
a.set_xticks(x); a.set_xticklabels(s3.scenario, fontsize=7.5, rotation=15); a.set_ylim(0, .17); a.legend(fontsize=8, frameon=False, loc="upper left", ncol=2)
a.set_title("b  Rise of λ, 2013–16 → 2019–21 (dashed = truth in the simulation)", fontsize=9.5); a.set_ylabel("rise in λ")
a = ax[1, 0]; w = e6[e6.what == "slope_change_after_2017"]
for i, sname in enumerate(code):
    for f, col, off in (("DB", DB, -.25), ("ACL", AC, 0), ("ACL-DB", "#555", .25)):
        r = w[(w.field == f) & (w.supply == sname)].iloc[0]
        a.errorbar(i + off, r.est, yerr=[[r.est - r.lo], [r.hi - r.est]], fmt="o", color=col, capsize=3)
a.axhline(0, color="k", lw=.6); a.axhspan(0, .0083, color="grey", alpha=.18); a.text(-.45, .0042, "spurious band (constant λ, wrong supply)", fontsize=7, va="center")
a.set_xticks(range(3)); a.set_xticklabels(["own field (primary)", "OpenAlex CS", "OpenAlex all"]); a.set_ylabel("change in slope of λ after 2017 (per year)")
a.set_title("c  Post-2017 slope change: databases (blue), NLP (orange), difference (grey)", fontsize=9.5)
a = ax[1, 1]; d = e8[(e8.metric == "maoc")]; lab = {"crossref - oa": "Crossref − OpenAlex", "grobid - oa": "GROBID − OpenAlex", "union_lo - oa": "union (lower) − OA", "union_hi - oa": "union (upper) − OA", "grobid - crossref": "GROBID − Crossref"}
d = d[d.pair.isin(lab)]; y = np.arange(len(d))[::-1]
a.errorbar(d.est, y, xerr=[d.est - d.lo, d.hi - d.est], fmt="o", color=DB, capsize=3); a.axvline(0, color="k", lw=.6)
a.set_yticks(y); a.set_yticklabels([f"{lab[p]}  (n={n})" for p, n in zip(d.pair, d.papers)], fontsize=8); a.set_xlabel("difference in mean age per paper (years)")
a.set_title("d  Same database papers, different reference sources", fontsize=9.5)
for z in ax.flat: z.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(c.OUT + "figures/run2_overview.png", dpi=150); fig.savefig(c.OUT + "figures/run2_overview.pdf")
