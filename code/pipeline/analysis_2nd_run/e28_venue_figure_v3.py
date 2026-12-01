"""E28 (e25 with panel c on OpenAlex-sourced papers only, because reference lists from other sources add recent references; see e27). E25: redraw of the venue figure (old f07_venues): mean age with 95% bands, and old / recent references per paper. Run from project root."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "2nd_run_of_improving/src"); import common as c
R = c.OUT + "results/"; F = c.OUT + "figures/"
P, CC = c.load_db(); P = P.reset_index(drop=True)
rec = CC[CC.aoc <= 2].groupby("citing_pid").size(); P["recent_n"] = P.pid.map(rec).fillna(0); P["old_n"] = P.old * P.n
col = {"PODS": "#5b2a86", "ICDT": "#a77fd0", "TODS": "#1b7837", "VLDB Journal": "#7fbf7b", "SIGMOD": "#d95f02", "VLDB": "#555555", "ICDE": "#c9a227", "EDBT": "#e08fb0", "CIDR": "#2c7fb8"}
band = {"PODS", "ICDT", "SIGMOD", "VLDB Journal"}
def series(v, field):
    d = P[(P.venue == v) & ((P.source == "oa") if field == "recent_n" else True)]; yrs = sorted(d.year.unique()); out = []
    for y in range(1990, 2026):
        w = d[d.year.between(y - 1, y + 1)]
        if (d.year == y).sum() < 15 or len(w) < 15: continue
        m = w[field].mean(); se = w[field].std() / np.sqrt(len(w)); out.append((y, m, m - 1.96 * se, m + 1.96 * se))
    return pd.DataFrame(out, columns=["year", "m", "lo", "hi"]).set_index("year")
fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))
spec = [("maoc", "(a) Average age of references (years)", "years"), ("old_n", "(b) Old references per paper (10+ years old)", "references"), ("recent_n", "(c) Recent references per paper (0-2 years old), OpenAlex-sourced papers only", "references")]
rows = []
for a, (field, ttl, yl) in zip(ax, spec):
    for v in col:
        s = series(v, field)
        if len(s) == 0: continue
        s.assign(venue=v, field=field).reset_index().to_csv(R + f"e28_{field}_{v.replace(' ', '_')}.csv", index=False)
        lw = 2.2 if v in band else 1.1; a.plot(s.index, s.m, color=col[v], lw=lw, alpha=1 if v in band else .75)
        if v in band: a.fill_between(s.index, s.lo, s.hi, color=col[v], alpha=.15, lw=0)
        a.text(s.index[-1] + .3, s.m.iloc[-1], v, color=col[v], fontsize=8.5, va="center", fontweight="bold" if v in band else "normal")
    a.set_title(ttl, fontsize=10.5, loc="left"); a.set_xlim(1990, 2031); a.set_xticks([1990, 2000, 2010, 2020]); a.spines[["top", "right"]].set_visible(False); a.set_xlabel("Year (3-year moving average; years with fewer than 15 papers left out)", fontsize=8)
ax[0].set_ylabel("years"); ax[1].set_ylabel("per paper"); ax[2].set_ylabel("per paper")
fig.suptitle("Theory papers cite older work, but systems papers now cite nearly as many old works per paper; recent references grow only modestly", fontsize=11.5, x=.01, ha="left", y=1.01)
fig.text(.01, -.03, "Purple: theory venues. Green: journals. Warm/grey/blue: systems venues. Bands are 95% intervals for the four labelled-in-bold venues (paper-level). Few papers (ICDT about 28 a year) make the ICDT band wide.", fontsize=8)
fig.tight_layout(); fig.savefig(F + "f_venue_story_v3.png", dpi=200, bbox_inches="tight"); fig.savefig(F + "f_venue_story_v3.pdf", bbox_inches="tight")
