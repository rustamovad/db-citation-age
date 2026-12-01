"""E23: study 6 re-done with several definitions of 'experimental / benchmark paper', none needing hand labels.
A = title keywords (as before); B = abstract wording (OpenAlex abstracts); A_or_B; A_and_B; B_strict (abstract says the paper's own contribution is an experimental study).
Same regression as e20: outcome ~ flag + survey + ml + log(refs) + venue + year, SE clustered by venue-year. Figure: f_study6_types_v2."""
import sys, json, re, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, statsmodels.formula.api as smf, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "2nd_run_of_improving/src"); import common as c
R = c.OUT + "results/"; F = c.OUT + "figures/"
P, CC = c.load_db(); P = P.reset_index(drop=True)
P["t"] = P.title.fillna("").str.lower(); P["old100"] = 100 * P.old; P["loglen"] = np.log(P.n); P["vy"] = P.venue + P.year.astype(str)
EAB = r"benchmark|experimental (evaluation|study|analysis|comparison|survey)|empirical (evaluation|study|analysis|comparison)|comparative|comparison of|reproducib|revisit|an evaluation|evaluating|experiments? (and|&|,) analys|in-depth|critical (look|evaluation)|how (good|well)|a (closer|second) look|lessons"
SURV = r"survey|tutorial|overview|state of the art|taxonomy|a review|literature"
MLT = r"\b(deep|neural|learn(ing|ed)?|transformer|bert|gpt|llm|language model|embedding|reinforcement|attention|representation)\b"
P["A"] = P.t.str.contains(EAB).astype(int); P["surv"] = P.t.str.contains(SURV).astype(int); P["ml"] = P.t.str.contains(MLT).astype(int)
ab = json.load(open(c.OUT + "data/e21_abstracts.json")); P["doi_l"] = P.doi.astype(str).str.lower().str.replace("https://doi.org/", "", regex=False)
P["abs"] = P.doi_l.map(ab).fillna("").str.lower(); P["has_abs"] = (P["abs"].str.len() > 80).astype(int)
# abstract wording: the paper's own contribution is an experimental study / benchmark / re-evaluation
B_STRICT = r"(this|our|the) (paper|work|study|article)[^.]{0,60}(experimental|empirical|comparative) (evaluation|study|analysis|comparison|survey)|(we|this paper) (present|provide|conduct|perform|report|offer|carry out)[^.]{0,40}(an? )(experimental|empirical|comparative|comprehensive|extensive|systematic|large-scale|in-depth)( and \\w+)? (evaluation|study|analysis|comparison|benchmark|survey|investigation)|we (experimentally |empirically )?(re-?evaluate|re-?implement|reproduce)|we (experimentally|empirically) (evaluate|compare|study|analy[sz]e|revisit|re-?examine)|reproducib(ility|le) (study|of|paper)|(new|novel|first|a|the) benchmark|benchmark(ing)? (suite|study|of (existing|several|\\d+|state-of-the-art|popular))|experimental (comparison|survey|study|evaluation|analysis) of|(revisit|re-?examine)[^.]{0,60}(experimental|empirically|evaluat)"
P["B"] = (P["abs"].str.contains(B_STRICT) & (P.has_abs == 1)).astype(int)
P["A_or_B"] = ((P.A == 1) | (P.B == 1)).astype(int); P["A_and_B"] = ((P.A == 1) & (P.B == 1)).astype(int)
print("papers", len(P), "with abstract", int(P.has_abs.sum()), f"({P.has_abs.mean():.1%})")
print(P[["A", "B", "A_or_B", "A_and_B"]].sum())
print("by year share with abstract:"); print(P.groupby(pd.cut(P.year, [1989, 1999, 2009, 2019, 2025])).has_abs.mean().round(3))
print("flag B rate among papers with abstract, by venue:"); print(P[P.has_abs == 1].groupby("venue").B.mean().round(3))
# agreement
a = P[P.has_abs == 1]; print("agreement A vs B among papers with abstract: both", int(((a.A == 1) & (a.B == 1)).sum()), "A only", int(((a.A == 1) & (a.B == 0)).sum()), "B only", int(((a.A == 0) & (a.B == 1)).sum()))
print("share of A flagged that B also flags:", round(((a.A == 1) & (a.B == 1)).sum() / max(1, (a.A == 1).sum()), 3), "; share of B flagged that A also flags:", round(((a.A == 1) & (a.B == 1)).sum() / max(1, (a.B == 1).sum()), 3))
rows = []
for flag, sub in [("A", P), ("B", P[P.has_abs == 1]), ("A_or_B", P[P.has_abs == 1]), ("A_and_B", P[P.has_abs == 1])]:
    for dep in ["maoc", "old100"]:
        m = smf.ols(f"{dep} ~ {flag} + surv + ml + loglen + C(venue) + C(year)", sub).fit(cov_type="cluster", cov_kwds={"groups": sub.vy.factorize()[0]})
        ci = m.conf_int().loc[flag]; rows.append(dict(flag=flag, dep=dep, n_flagged=int(sub[flag].sum()), n_papers=len(sub), coef=m.params[flag], lo=ci[0], hi=ci[1], p=m.pvalues[flag]))
# survey and ML terms from the title-flag model with abstract-sample too
Q = pd.DataFrame(rows); Q.to_csv(R + "e23_s6_flag_robustness.csv", index=False); print(Q.round(3).to_string(index=False))
reg = pd.read_csv(R + "e20_s6_regression.csv")
# ---- figure
lab = {"A": "Experimental / benchmark\n(title words; ~83% correct)", "A_and_B": "Experimental / benchmark\n(title AND abstract; ~98% correct)"}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
rowsy = [("Machine-learning paper\n(title words)", "ml"), ("Survey / tutorial\n(title words)", "surv")] + [(lab[k], k) for k in ["A", "A_and_B"]]
for a_, dep, ttl, unit in [(ax[0], "old100", "Share of references that are 10+ years old", "percentage points"), (ax[1], "maoc", "Average age of the references", "years")]:
    for i, (name, k) in enumerate(rowsy[::-1]):
        if k in ("ml", "surv"): r = reg[(reg.dep == dep) & (reg.term == k)].iloc[0]
        else: r = Q[(Q.flag == k) & (Q.dep == dep)].iloc[0]
        colr = "#6b6b6b" if k in ("ml", "surv") else "#1f5fa8"
        a_.errorbar(r.coef, i, xerr=[[r.coef - r.lo], [r.hi - r.coef]], fmt="o", color=colr, ecolor=colr, capsize=3, lw=1.5, ms=6)
        a_.text(1.02, i, f"{r.coef:+.1f}", va="center", ha="left", fontsize=9, color=colr, fontweight="bold", transform=a_.get_yaxis_transform())
    a_.axvline(0, color="k", lw=.8); a_.set_yticks(range(len(rowsy))); a_.set_yticklabels([n for n, _ in rowsy[::-1]], fontsize=8.8); a_.set_title(ttl, fontsize=10, loc="left"); a_.set_xlabel(f"Gap vs an ordinary paper, same venue and year ({unit})", fontsize=9)
    a_.axhspan(-.5, 1.5, color="#eaf1fa", zorder=0, lw=0)
    a_.set_ylim(-.6, len(rowsy) - .4)
ax[0].text(.01, .03, "closer to 0 = no difference", transform=ax[0].transAxes, fontsize=8, color="#444")
fig.suptitle("Do experimental and benchmark papers cite older work?  No detectable difference", fontsize=11.5, x=.01, ha="left", y=1.02)
fig.text(.01, -.03, "Dots are adjusted differences; lines are 95% intervals. A line crossing 0 means no detectable difference. Blue rows: papers flagged experimental/benchmark, with the share of flagged papers that a model reading 300 abstracts judged correct. The flags miss about half of such papers.\nGrey rows: other paper types for comparison. The abstract-based row uses papers with an OpenAlex abstract (79% of papers).", fontsize=7.8)
fig.subplots_adjust(wspace=.08); fig.tight_layout(); fig.savefig(F + "f_study6_types_v2.png", dpi=200, bbox_inches="tight"); fig.savefig(F + "f_study6_types_v2.pdf", bbox_inches="tight")
P[P.A.eq(1) | P.B.eq(1)][["pid", "title", "venue", "year", "A", "B"]].to_csv(R + "e23_s6_flagged_papers.csv", index=False)
