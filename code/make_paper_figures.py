#!/usr/bin/env python3
"""Regenerate the three trend figures of the paper from the RELEASED tables only (no network):
   f02_03_trend_two_panels  Section 'Results'  : databases vs NLP/ACL, (a) mean age of citation, (b) share of references >= 10 years old
   f07_venue_lines          Section 'Venues'   : mean age of citation by venue, 3-year moving average
   f_venue_story_clean      Appendix           : by venue, (a) mean age, (b) old references per paper, with the dates of reference-list rule changes
Usage: python make_paper_figures.py [data_dir] [out_dir]        (defaults: ../data  ../figures)
Inputs: papers.csv, references.csv.gz, benchmark_acl_yearly.csv (ACL numbers derived from Singh et al.'s public dataset; see s08a_acl_benchmark.py).
Moving average: papers of citing years y-1..y+1 pooled; a year is drawn only if the year itself and the window have >= 15 papers."""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data"); F = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "figures"); os.makedirs(F, exist_ok=True)
P = pd.read_csv(os.path.join(D, "papers.csv")); P = P[P.in_dataset & (P.track == "main")].copy()
P["old_n"] = P.old_share * P.n_refs_kept
R = pd.read_csv(os.path.join(D, "references.csv.gz"), usecols=["citing_dblp_key", "is_old"])
ACL = pd.read_csv(os.path.join(D, "benchmark_acl_yearly.csv")).set_index("citing_year")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
BLUE, RED = "#1f77b4", "#d62728"
# ------------------------------------------------------------------ f02_03
yy = P.groupby("year").agg(m=("mean_age_of_citation", "mean"), sd=("mean_age_of_citation", "std"), n=("dblp_key", "size"))
yy["ci"] = 1.96 * yy.sd / np.sqrt(yy.n)
R["year"] = R.citing_dblp_key.map(P.set_index("dblp_key").year); pooled = R.groupby("year").is_old.mean()
fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
ax[0].plot(yy.index, yy.m, "-o", ms=2.5, color=BLUE, lw=1.6, label="Databases (9 venues)"); ax[0].fill_between(yy.index, yy.m - yy.ci, yy.m + yy.ci, color=BLUE, alpha=.15, lw=0)
ax[0].plot(ACL.index, ACL.mean_maoc, "-o", ms=2.5, color=RED, lw=1.6, label="NLP / ACL (Singh et al.)"); ax[0].fill_between(ACL.index, ACL.mean_maoc - ACL.mean_maoc_ci95, ACL.mean_maoc + ACL.mean_maoc_ci95, color=RED, alpha=.15, lw=0)
ax[0].set_title("(a) Mean age of citation", loc="left"); ax[0].set_ylabel("Years"); ax[0].legend(frameon=False, fontsize=7.5, loc="upper left")
ax[1].plot(pooled.index, pooled.values, "-o", ms=2.5, color=BLUE, lw=1.6); ax[1].plot(ACL.index, ACL.old_share_pooled, "-o", ms=2.5, color=RED, lw=1.6)
ax[1].set_title("(b) Share of references at least 10 years old", loc="left"); ax[1].set_ylabel("Share")
for a in ax: a.set_xlabel("Year of citing paper"); a.set_xticks([1990, 2000, 2010, 2020])
fig.tight_layout(); fig.savefig(os.path.join(F, "f02_03_trend_two_panels.pdf")); fig.savefig(os.path.join(F, "f02_03_trend_two_panels.png"), dpi=200); plt.close(fig)
# ------------------------------------------------------------------ venue lines
COL = {"PODS": "#5b2a86", "ICDT": "#a77fd0", "TODS": "#1b7837", "VLDB Journal": "#7fbf7b", "SIGMOD": "#d95f02", "VLDB": "#555555", "ICDE": "#c9a227", "EDBT": "#e08fb0", "CIDR": "#2c7fb8"}
BOLD = {"PODS", "ICDT", "SIGMOD", "TODS", "VLDB Journal"}; DASH = {"TODS", "VLDB Journal"}
def series(v, fld):
    d = P[P.venue == v]; out = {}
    for y in range(1990, 2026):
        w = d[d.year.between(y - 1, y + 1)]
        if (d.year == y).sum() < 15 or len(w) < 15: continue
        out[y] = w[fld].mean()
    return pd.Series(out)
def dodge(ys, gap):
    """spread end-of-line labels so that they do not overlap: returns label positions in the same order as ys"""
    order = np.argsort(ys); pos = np.array(ys, float)[order].copy()
    for i in range(1, len(pos)): pos[i] = max(pos[i], pos[i - 1] + gap)
    shift = (np.array(ys, float)[order] - pos).mean() * 0 ; res = np.empty_like(pos); res[order] = pos; return res
def draw(a, fld, xl_end=2031):
    S = {v: series(v, fld) for v in COL}; ends = [S[v].iloc[-1] for v in COL]; lo, hi = a.get_ylim() if False else (min(min(s) for s in S.values()), max(max(s) for s in S.values()))
    for v, s in S.items():
        a.plot(s.index, s.values, color=COL[v], lw=2.4 if v in BOLD else 1.2, ls="--" if v in DASH else "-", alpha=1 if v in BOLD else .75, solid_capstyle="round")
    gap = (hi - lo) * 0.055; lab = dodge(ends, gap)
    for (v, s), yl in zip(S.items(), lab):
        xe = s.index[-1]; a.annotate(v, xy=(xe, s.iloc[-1]), xytext=(xe + 0.6, yl), color=COL[v], fontsize=8.5, va="center", fontweight="bold" if v in BOLD else "normal",
                                     arrowprops=dict(arrowstyle="-", color=COL[v], lw=.7, shrinkA=0, shrinkB=1) if abs(yl - s.iloc[-1]) > gap * .35 else None)
    a.set_xlim(1990, xl_end); a.set_xticks([1990, 2000, 2010, 2020])
fig, a = plt.subplots(figsize=(7, 3.7)); draw(a, "mean_age_of_citation"); a.set_ylabel("Mean age of citation (years)"); a.set_xlabel("Citing year (3-year moving average)"); a.grid(axis="y", color="#e8e8e8", lw=.8); a.set_axisbelow(True)
fig.tight_layout(); fig.savefig(os.path.join(F, "f07_venue_lines.pdf")); fig.savefig(os.path.join(F, "f07_venue_lines.png"), dpi=200); plt.close(fig)
# ------------------------------------------------------------------ venue story (appendix)
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.3))
for a, fld, ttl in [(ax[0], "mean_age_of_citation", "(a) Mean age of references (years)"), (ax[1], "old_n", "(b) Old references (10+ years) per paper")]:
    draw(a, fld); a.set_title(ttl, loc="left")
    a.axvline(2015, color="#777", lw=.9); a.axvline(2020, color="#777", lw=.9, ls="--"); a.axvline(2022, color="#777", lw=.9, ls=":")
fig.text(.5, -.01, "Citing year (3-year moving average). Vertical lines: SIGMOD 2015 (extra pages for references), SIGMOD 2020 (unlimited bibliography; dashed), PODS 2022 (unlimited references; dotted)", ha="center", fontsize=8.5)
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(os.path.join(F, "f_venue_story_clean.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(F, "f_venue_story_clean.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
print("written to", os.path.abspath(F))
