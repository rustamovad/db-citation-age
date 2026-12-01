"""Venue-by-venue over time: do papers cite OLD works (>= 10 years) or NEW works (<= 2 years) more now than before?
Per venue and citing year: papers, mean age of citation (mean of paper means), share of references >= 10 years old, share <= 2 years old (both pooled over all
references of the venue-year). Years with < 15 papers are not drawn. Same sample/rules as src/analysis.py (main track, >= 5 dated refs, age 0..100, CIDR included).
Writes results/venue_over_time.csv and figures/f16_venue_maoc_by_venue.* and f17_venue_old_vs_new.*  (project root: python 1st_run_of_improving/src/venue_over_time.py)"""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "1st_run_of_improving/src")
import common as c

P, C = c.load_db(100)
C = C.merge(P[["pid", "venue", "year"]], left_on="citing_pid", right_on="pid")
C["new"] = C.aoc <= 2
rows = []
for (v, y), d in C.groupby(["venue", "year"]):
    pp = P[(P.venue == v) & (P.year == y)]
    rows.append(dict(venue=v, year=y, papers=len(pp), refs=len(d), maoc=pp.maoc.mean(), median_age=d.aoc.median(), share_old_ge10=d.old.mean(), share_new_le2=d.new.mean()))
T = pd.DataFrame(rows); T.to_csv("results/venue_over_time.csv", index=False)
V = sorted(T.venue.unique()); sm = lambda s: s.rolling(3, center=True, min_periods=1).mean()
allv = C.groupby("year").agg(old=("old", "mean"), new=("new", "mean")).join(P.groupby("year").maoc.mean())
def panel(metric, ylabel, name, title, extra=None):
    fig, ax = plt.subplots(3, 3, figsize=(11, 8.4), sharex=True, sharey=True)
    for a, v in zip(ax.ravel(), V):
        t = T[(T.venue == v) & (T.papers >= 15)].set_index("year")
        a.plot(allv.index, allv[extra] * (100 if extra != "maoc" else 1), color="#bbbbbb", lw=1.2, label="all 9 venues")
        a.plot(t.index, sm(t[metric]) * (100 if metric != "maoc" else 1), color="#1f77b4", lw=1.8, label=v)
        a.set_title(v, fontsize=10); a.grid(alpha=.2)
    ax[0, 0].legend(fontsize=7); [a.set_xlabel("Citing year") for a in ax[2]]; [a.set_ylabel(ylabel) for a in ax[:, 0]]
    fig.suptitle(title, fontsize=11); fig.tight_layout(); fig.savefig(f"figures/{name}.png", dpi=200); fig.savefig(f"figures/{name}.pdf"); plt.close(fig)
panel("maoc", "mean age of citation (years)", "f16_venue_maoc_by_venue", "Mean age of citation by venue (3-year smoothed; grey = all 9 venues)", "maoc")
fig, ax = plt.subplots(3, 3, figsize=(11, 8.4), sharex=True, sharey=True)
for a, v in zip(ax.ravel(), V):
    t = T[(T.venue == v) & (T.papers >= 15)].set_index("year")
    a.plot(t.index, sm(t.share_old_ge10) * 100, color="#d95f02", lw=1.8, label="refs >= 10 years old")
    a.plot(t.index, sm(t.share_new_le2) * 100, color="#1f77b4", lw=1.8, label="refs <= 2 years old")
    a.set_title(v, fontsize=10); a.grid(alpha=.2)
ax[0, 0].legend(fontsize=7); [a.set_xlabel("Citing year") for a in ax[2]]; [a.set_ylabel("% of references") for a in ax[:, 0]]
fig.suptitle("Old versus new works cited, by venue (share of all references, 3-year smoothed)", fontsize=11); fig.tight_layout(); fig.savefig("figures/f17_venue_old_vs_new.png", dpi=200); fig.savefig("figures/f17_venue_old_vs_new.pdf")
last = T[T.papers >= 15].pivot(index="year", columns="venue", values="share_old_ge10")
for lab, ys in (("1990-99", range(1990, 2000)), ("2000-09", range(2000, 2010)), ("2010-19", range(2010, 2020)), ("2020-25", range(2020, 2026))):
    d = C[C.year.isin(ys)].groupby("venue").agg(old=("old", "mean"), new=("new", "mean")); print(lab, (d * 100).round(1).to_dict("index") if False else "")
per = pd.concat({lab: C[C.year.isin(ys)].groupby("venue").agg(old=("old", "mean"), new=("new", "mean")) for lab, ys in (("1990-99", range(1990, 2000)), ("2000-09", range(2000, 2010)), ("2010-19", range(2010, 2020)), ("2020-25", range(2020, 2026)))}, axis=1).mul(100).round(1)
per.to_csv("results/venue_old_new_by_period.csv"); print(per.to_string())
