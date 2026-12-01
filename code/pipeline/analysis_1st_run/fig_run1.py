"""Figure for improvement run 1: (a) cap30 vs main rule, (b) estimated breakpoints, (c) growth-normalised ageing rate, (d) inference on the post-2020 slope."""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "1st_run_of_improving/src")
import common as c

DB, AC = "#1f77b4", "#d95f02"
cap = pd.read_csv(c.OUT + "results/e2_cap30_yearly.csv"); fit = pd.read_csv(c.OUT + "results/e1_fitted.csv")
bp = pd.read_csv(c.OUT + "results/e1_breakpoints_ci.csv"); g = pd.read_csv(c.OUT + "results/e4_growth_normalised.csv"); inf = pd.read_csv(c.OUT + "results/e3_bootstrap_inference.csv")
fig, ax = plt.subplots(2, 2, figsize=(12, 8.2))
a = ax[0, 0]
for f, col in (("DB", DB), ("ACL", AC)):
    for cp, ls in ((100, "-"), (30, "--")):
        d = cap[(cap.field == f) & (cap.cap == cp)]
        a.plot(d.year, d.maoc, ls, color=col, lw=1.6, label=f"{'databases' if f == 'DB' else 'NLP (ACL)'}, {'main rule (ages ≤ 100)' if cp == 100 else 'Singh cap (ages ≤ 30)'}")
a.set_title("a  Mean age of references, two rules"); a.set_ylabel("Mean age of cited work (years)"); a.legend(fontsize=7.5, frameon=False)
a = ax[0, 1]
for f, col in (("DB", DB), ("ACL", AC)):
    d = fit[(fit.series == f) & (fit.metric == "maoc")]
    a.plot(d.year, d["mean"], "o", ms=3, color=col, alpha=.6); a.plot(d.year, d.fit, "-", color=col, lw=1.8)
    last = bp[(bp.series == f) & (bp.metric == "maoc") & bp.chosen & (bp.what == "breakpoint 3")].iloc[0]
    a.axvspan(last.lo, last.hi, color=col, alpha=.15); a.axvline(last.est, color=col, ls=":", lw=1)
    a.text(last.est - .4 if f == "ACL" else last.est + .3, 5.75, ha="right" if f == "ACL" else "left", s= f"{'NLP' if f == 'ACL' else 'DB'} break {last.est:.0f}\n(95% CI {last.lo:.0f}–{last.hi:.0f})", color=col, fontsize=8)
a.set_title("b  Estimated breakpoints (k = 3 by BIC; last one shown)"); a.set_ylabel("Mean age (years), yearly mean + fit")
a = ax[1, 0]
for f, col in (("DB", DB), ("ACL", AC)):
    d = g[(g.field == f) & (g.supply == "cs")].sort_values("year")
    a.plot(d.year, d.lam, "-", color=col, lw=1.8, label="databases" if f == "DB" else "NLP (ACL)"); a.fill_between(d.year, d.lam_lo, d.lam_hi, color=col, alpha=.18)
a.set_title("c  Per-work ageing rate after removing literature growth"); a.set_ylabel("Ageing rate λ per year (higher = forgets faster)"); a.legend(frameon=False, fontsize=8)
a.text(1990.3, a.get_ylim()[1] * .92, "supply = all computer-science works (OpenAlex); bands = 95% paper bootstrap", fontsize=7.2, color="#555")
a = ax[1, 1]
r = inf[(inf.model == "M5") & (inf.dep == "maoc") & (inf.term == "slope/decade 2020-2025")]
for i, (_, x) in enumerate(r.iterrows()):
    lab = f"clustered by year\n({int(x.G)} clusters)" if x.cluster == "year" else f"clustered by venue × year\n({int(x.G)} clusters)"
    a.errorbar(x.coef, i, xerr=[[x.coef - x.pairs_lo], [x.pairs_hi - x.coef]], fmt="o", color=DB, capsize=4)
    a.text(x.pairs_hi + .1, i, f"wild-bootstrap p = {x.p_wild:.2f}", va="center", fontsize=8); a.text(-2.6, i + .22, lab, fontsize=8, va="bottom")
a.axvline(0, color="#444", lw=1); a.set_ylim(-.6, 1.8); a.set_yticks([]); a.set_xlim(-2.7, 2.6)
a.set_xlabel("Slope after 2020, years per decade (model with controls)"); a.set_title("d  Is the post-2020 easing distinguishable from zero?")
for x in ax.flat:
    x.spines[["top", "right"]].set_visible(False)
    x.tick_params(labelsize=8)
fig.tight_layout(); fig.savefig(c.OUT + "figures/run1_overview.png", dpi=160); fig.savefig(c.OUT + "figures/run1_overview.pdf")
