"""E34: two small studies requested by the professor (2026-11-20). Run from project root.
 (A) Relative position of the two journals between theory and systems conferences: R_J(t) = (m_J(t) - S(t)) / (T(t) - S(t)); T = mean mAoC of PODS+ICDT papers, S = SIGMOD+VLDB+ICDE+EDBT+CIDR papers (pooled over papers), per year and in centred 5-year windows. 95% intervals: bootstrap over papers.
 (B) mAoC as a feature that separates theory-oriented from systems-oriented venues: AUC of mAoC alone, balanced accuracy of a one-feature logistic model (5-fold CV), per period; comparison with reference-list length; application to the two journals. Uses no paper text and no citation links."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
sys.path.insert(0, "2nd_run_of_improving/src"); import common as c
R = c.OUT + "results/"; F = c.OUT + "figures/"; rng = np.random.default_rng(34)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
THEORY, SYSTEMS = ["PODS", "ICDT"], ["SIGMOD", "VLDB", "ICDE", "EDBT", "CIDR"]
P, _ = c.load_db(); P = P[P.venue.isin(THEORY + SYSTEMS + ["TODS", "VLDB Journal"])].copy()
P["grp"] = np.where(P.venue.isin(THEORY), "T", np.where(P.venue.isin(SYSTEMS), "S", P.venue))
print(P.groupby("grp").size().to_dict(), "papers; per-venue years:", P.groupby("venue").year.agg(["min", "max"]).to_dict("index"))
# ------------------------------------------------ (A)
def rel(df, B=0):
    g = {k: df[df.grp == k].maoc.values for k in ["T", "S", "TODS", "VLDB Journal"]}
    if min(len(v) for v in g.values()) < 3: return None
    def r(g_): T, S = g_["T"].mean(), g_["S"].mean(); return {j: (g_[j].mean() - S) / (T - S) for j in ["TODS", "VLDB Journal"]}, T, S, g_["TODS"].mean(), g_["VLDB Journal"].mean()
    base = r(g); out = dict(T=base[1], S=base[2], TODS=base[3], VLDBJ=base[4], R_TODS=base[0]["TODS"], R_VLDBJ=base[0]["VLDB Journal"], nT=len(g["T"]), nS=len(g["S"]), nTODS=len(g["TODS"]), nVLDBJ=len(g["VLDB Journal"]))
    if B:
        bs = {"TODS": [], "VLDB Journal": []}
        for _ in range(B):
            rr = r({k: rng.choice(v, len(v)) for k, v in g.items()})[0]
            for j in bs: bs[j].append(rr[j])
        for j, nm in [("TODS", "TODS"), ("VLDB Journal", "VLDBJ")]: out[f"R_{nm}_lo"], out[f"R_{nm}_hi"] = np.nanpercentile(bs[j], [2.5, 97.5])
    return out
rows = []
for y in range(1990, 2026):
    for win, w in [("year", 0), ("5yr", 2)]:
        d = P[P.year.between(y - w, y + w)]; o = rel(d, 400 if win == "5yr" else 0)
        if o: rows.append(dict(year=y, window=win, **o))
A = pd.DataFrame(rows); A["gap_T_minus_S"] = A["T"] - A["S"]; A.round(3).to_csv(R + "e34_journal_relative_position.csv", index=False)
a5 = A[A.window == "5yr"].set_index("year"); ay = A[A.window == "year"].set_index("year")
pd.set_option("display.width", 220); print(a5[["T", "S", "TODS", "VLDBJ", "gap_T_minus_S", "R_TODS", "R_TODS_lo", "R_TODS_hi", "R_VLDBJ", "R_VLDBJ_lo", "R_VLDBJ_hi", "nTODS", "nVLDBJ"]].loc[[1992, 1995, 1998, 2001, 2004, 2007, 2010, 2013, 2016, 2019, 2022, 2023]].round(2).to_string())
for lo, hi in [(1990, 2004), (2005, 2014), (2015, 2023)]:
    d = a5.loc[lo:hi]; print(f"{lo}-{hi}: mean R TODS {d.R_TODS.mean():.2f}, VLDBJ {d.R_VLDBJ.mean():.2f}, mean T-S gap {d.gap_T_minus_S.mean():.2f} years")
# slope after 2005 (5-yr window values, year as regressor)
for j in ["R_TODS", "R_VLDBJ"]:
    d = a5.loc[2005:2023]; sl = np.polyfit(d.index, d[j], 1)[0]; print(j, "slope per year 2005-2023:", round(sl, 4))
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1]})
unstable = a5.index[a5.gap_T_minus_S < 1.5]
for j, nm, cl in [("R_TODS", "TODS", "#1b7837"), ("R_VLDBJ", "VLDB Journal", "#2166ac")]:
    ax[0].plot(ay.index, ay[j], color=cl, lw=.8, alpha=.35, marker=".", ms=4)
    ax[0].plot(a5.index, a5[j], color=cl, lw=2.2, label=nm + " (5-year window)"); ax[0].fill_between(a5.index, a5[j + "_lo"], a5[j + "_hi"], color=cl, alpha=.15, lw=0)
for yv, tx in [(0, "systems"), (.5, "halfway"), (1, "theory")]: ax[0].axhline(yv, color="#888", lw=.8, ls=":"); ax[0].text(2025.2, yv, tx, va="center", fontsize=8.5, color="#555")
ax[0].text(1998.3, 1.62, "before 2000 theory and systems are within\n1.5 years of each other: R is unstable (see CSV)", fontsize=7.5, color="#666", va="top")
ax[0].set_ylim(-.1, 1.7); ax[0].set_xlim(1998, 2025); ax[0].set_ylabel("R = (journal - systems) / (theory - systems)"); ax[0].set_title("(a) Where the journals sit between systems (0) and theory (1)", loc="left", fontsize=10.5); ax[0].legend(frameon=False, fontsize=8.5, loc="upper left")
for k, nm, cl, ls in [("T", "Theory conferences (PODS, ICDT)", "#5b2a86", "-"), ("TODS", "TODS", "#1b7837", "-"), ("VLDBJ", "VLDB Journal", "#2166ac", "-"), ("S", "Systems conferences", "#d95f02", "-")]:
    ax[1].plot(a5.index, a5[k], color=cl, lw=2.2, ls=ls, label=nm)
ax[1].set_xlim(1990, 2025); ax[1].set_ylabel("mean age of references, mAoC (years)"); ax[1].set_title("(b) The group means behind R (5-year windows)", loc="left", fontsize=10.5); ax[1].legend(frameon=False, fontsize=8.5)
fig.text(.01, -.02, "Means over papers; band = 95% bootstrap interval over papers. R is shown from 1998; earlier the two conference groups are too close for the ratio to mean much. Reference-list length (b, right) points the opposite way in 2020-25, so its AUC falls below 0.5.", fontsize=8)
fig.savefig(F + "f_journal_relative_position.png", dpi=200, bbox_inches="tight"); fig.savefig(F + "f_journal_relative_position.pdf", bbox_inches="tight"); plt.close(fig)
# ------------------------------------------------ (B)
P["period"] = pd.cut(P.year, [1989, 1999, 2009, 2019, 2025], labels=["1990-99", "2000-09", "2010-19", "2020-25"])
conf = P[P.grp.isin(["T", "S"])].copy(); conf["y"] = (conf.grp == "T").astype(int)
def auc_ci(df, f, B=500):
    a = roc_auc_score(df.y, df[f]); bs = []
    for _ in range(B):
        s = df.sample(len(df), replace=True, random_state=int(rng.integers(1e9)))
        if s.y.nunique() == 2: bs.append(roc_auc_score(s.y, s[f]))
    return a, *np.percentile(bs, [2.5, 97.5])
def cv_bacc(df, feats):
    X = df[feats].values; X = (X - X.mean(0)) / X.std(0); y = df.y.values; skf = StratifiedKFold(5, shuffle=True, random_state=1)
    pr = cross_val_predict(LogisticRegression(class_weight="balanced"), X, y, cv=skf); return balanced_accuracy_score(y, pr)
rows = []
conf["n_refs"] = conf.n.astype(float)
for per, d in list(conf.groupby("period")) + [("2010-25", conf[conf.year >= 2010]), ("all years", conf)]:
    a = auc_ci(d, "maoc"); an = auc_ci(d, "n_refs")
    rows.append(dict(period=per, theory_papers=int(d.y.sum()), systems_papers=int((1 - d.y).sum()), AUC_mAoC=a[0], AUC_lo=a[1], AUC_hi=a[2], bal_acc_mAoC=cv_bacc(d, ["maoc"]), bal_acc_year_only=cv_bacc(d, ["year"]), bal_acc_mAoC_plus_year=cv_bacc(d, ["maoc", "year"]), AUC_reflist_length=an[0], AUC_len_lo=an[1], AUC_len_hi=an[2], bal_acc_length=cv_bacc(d, ["n_refs"])))
Bt = pd.DataFrame(rows).round(3); Bt.to_csv(R + "e34_mAoC_as_feature.csv", index=False); print(Bt.to_string(index=False))
# per-year AUC with 3-year windows
yr = []
for y in range(1992, 2025):
    d = conf[conf.year.between(y - 1, y + 1)]
    if d.y.sum() >= 10: a = auc_ci(d, "maoc", 300); yr.append(dict(year=y, AUC=a[0], lo=a[1], hi=a[2], nT=int(d.y.sum())))
Y = pd.DataFrame(yr).round(3); Y.to_csv(R + "e34_mAoC_auc_by_year.csv", index=False)
# journals: classify with model trained on conferences of the same period (mAoC alone); share predicted theory-like
rows = []
for per, d in conf.groupby("period"):
    X = d[["maoc"]].values; mu, sd = X.mean(), X.std(); m = LogisticRegression(class_weight="balanced").fit((X - mu) / sd, d.y)
    for j in ["TODS", "VLDB Journal"]:
        dj = P[(P.grp == j) & (P.period == per)]
        if len(dj): pr = m.predict_proba((dj[["maoc"]].values - mu) / sd)[:, 1]; rows.append(dict(period=per, journal=j, papers=len(dj), mean_P_theory_like=pr.mean(), share_classified_theory_like=(pr >= .5).mean()))
Jt = pd.DataFrame(rows).round(3); Jt.to_csv(R + "e34_journals_classified_by_mAoC.csv", index=False); print(Jt.to_string(index=False))
# figure: (a) distributions by period, (b) AUC by period and by year
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1.15, 1, 1]})
bins = np.arange(0, 31, 1.5)
for i, (per, cl) in enumerate([("2000-09", "#999"), ("2010-19", "#555"), ("2020-25", "#111")]): pass
d1 = conf[conf.year >= 2010]
for lab, k, cl in [("Theory (PODS, ICDT)", 1, "#5b2a86"), ("Systems (SIGMOD, VLDB, ICDE, EDBT, CIDR)", 0, "#d95f02")]:
    v = d1[d1.y == k].maoc; ax[0].hist(v, bins=bins, density=True, alpha=.55, color=cl, label=f"{lab}, n={len(v)}")
ax[0].set_xlabel("mAoC of a paper (years), papers 2010-25"); ax[0].set_ylabel("density"); ax[0].legend(frameon=False, fontsize=8); ax[0].set_title("(a) mAoC of theory and systems papers, 2010-25", loc="left", fontsize=10.5)
Bp = Bt[Bt.period.isin(["1990-99", "2000-09", "2010-19", "2020-25"])].reset_index(drop=True); x = np.arange(len(Bp))
ax[1].errorbar(x - .08, Bp.AUC_mAoC, yerr=[Bp.AUC_mAoC - Bp.AUC_lo, Bp.AUC_hi - Bp.AUC_mAoC], fmt="o-", color="#5b2a86", capsize=3, label="mAoC")
ax[1].errorbar(x + .08, Bp.AUC_reflist_length, yerr=[Bp.AUC_reflist_length - Bp.AUC_len_lo, Bp.AUC_len_hi - Bp.AUC_reflist_length], fmt="s--", color="#888", capsize=3, label="length of reference list")
ax[1].axhline(.5, color="#aaa", lw=.8, ls=":"); ax[1].set_xticks(x); ax[1].set_xticklabels(Bp.period); ax[1].set_ylim(.3, 1); ax[1].set_ylabel("AUC, theory vs systems"); ax[1].legend(frameon=False, fontsize=8.5); ax[1].set_title("(b) Separation by period", loc="left", fontsize=10.5)
ax[2].plot(Y.year, Y.AUC, color="#5b2a86", lw=2); ax[2].fill_between(Y.year, Y.lo, Y.hi, color="#5b2a86", alpha=.15, lw=0); ax[2].axhline(.5, color="#aaa", lw=.8, ls=":"); ax[2].set_ylim(.4, 1); ax[2].set_xlim(1992, 2024)
ax[2].set_ylabel("AUC of mAoC (3-year windows)"); ax[2].set_title("(c) Separation by year", loc="left", fontsize=10.5)
fig.text(.01, -.03, "AUC = chance that a randomly chosen theory paper has a higher mAoC than a randomly chosen systems paper (0.5 = no information). Uses only the ages of references; no text, no citation links.", fontsize=8)
fig.savefig(F + "f_mAoC_as_feature.png", dpi=200, bbox_inches="tight"); fig.savefig(F + "f_mAoC_as_feature.pdf", bbox_inches="tight"); plt.close(fig)
