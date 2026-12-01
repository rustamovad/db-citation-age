"""Checks and alternative views for the venue old-vs-new finding (f17) + ACL vs DB distribution of paper mAoC 1990-2021.
 f18: full age distribution by venue over time (100% stacked age buckets) - no single cutoff.
 f19: share old / new by venue and period with 95% bootstrap CI (papers resampled within venue-period) - tests whether changes exceed noise.
 f19b: change 1990-99 -> 2020-25 in percentage points under other cutoffs (old >= 5/10/15/20, new <= 1/2/3/5) - tests cutoff dependence.
 f20: distribution of per-paper mAoC, ACL vs DB, citing years 1990-2021.
Also writes results/venue_checks_*.csv  (python 1st_run_of_improving/src/venue_checks.py from project root)"""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "1st_run_of_improving/src")
import common as c

P, C = c.load_db(100)
C = C.merge(P[["pid", "venue", "year", "source"]], left_on="citing_pid", right_on="pid")
PER = {"1990-99": (1990, 1999), "2000-09": (2000, 2009), "2010-19": (2010, 2019), "2020-25": (2020, 2025)}
per_of = lambda y: next(k for k, (a, b) in PER.items() if a <= y <= b)
C["per"] = C.year.map(per_of); V = sorted(P.venue.unique()); rng = np.random.default_rng(7)
BUCK = [(0, 2, "0-2"), (3, 5, "3-5"), (6, 9, "6-9"), (10, 19, "10-19"), (20, 100, "20+")]
# ---- f18 stacked buckets
fig, ax = plt.subplots(3, 3, figsize=(11, 8.6), sharex=True, sharey=True); cols = ["#08306b", "#2171b5", "#9ecae1", "#fdae6b", "#a63603"]
for a, v in zip(ax.ravel(), V):
    d = C[C.venue == v]; t = pd.DataFrame({lab: d.groupby("year").aoc.apply(lambda s, lo=lo, hi=hi: ((s >= lo) & (s <= hi)).mean()) for lo, hi, lab in BUCK})
    n = P[P.venue == v].groupby("year").size(); t = t[n.reindex(t.index) >= 15].rolling(3, center=True, min_periods=1).mean().reindex(range(1990, 2026)).interpolate(limit=2, limit_area='inside')
    a.stackplot(t.index, (t.T * 100).values, labels=t.columns, colors=cols, linewidth=0); a.set_title(v, fontsize=10); a.set_ylim(0, 100)
ax[0, 0].legend(title="age of cited work (yrs)", fontsize=6.5, loc="lower left"); [a.set_xlabel("Citing year") for a in ax[2]]; [a.set_ylabel("% of references") for a in ax[:, 0]]
fig.suptitle("Age mix of references by venue (3-year smoothed): dark = recent, orange/brown = old", fontsize=11); fig.tight_layout(); fig.savefig("figures/f18_venue_age_mix.png", dpi=200); fig.savefig("figures/f18_venue_age_mix.pdf"); plt.close(fig)
# ---- f19 bootstrap by period
def boot(g, cut_old=10, cut_new=2, B=1000):
    pc = g.groupby("citing_pid").aoc.agg(n="size", o=lambda s: (s >= cut_old).sum(), w=lambda s: (s <= cut_new).sum())
    n, o, w = pc.n.values, pc.o.values, pc.w.values; idx = rng.integers(0, len(n), (B, len(n)))
    so, sw = o[idx].sum(1) / n[idx].sum(1), w[idx].sum(1) / n[idx].sum(1)
    return o.sum() / n.sum(), np.percentile(so, 2.5), np.percentile(so, 97.5), w.sum() / n.sum(), np.percentile(sw, 2.5), np.percentile(sw, 97.5), len(n)
rows = []
for (v, p), g in C.groupby(["venue", "per"]):
    r = boot(g); rows.append(dict(venue=v, period=p, papers=r[6], old=r[0], old_lo=r[1], old_hi=r[2], new=r[3], new_lo=r[4], new_hi=r[5]))
B = pd.DataFrame(rows); B.to_csv("results/venue_checks_bootstrap.csv", index=False)
fig, ax = plt.subplots(3, 3, figsize=(11, 8.6), sharex=True, sharey=True); pl = list(PER)
for a, v in zip(ax.ravel(), V):
    t = B[B.venue == v].set_index("period").reindex(pl)
    for k, col, lab in (("old", "#d95f02", ">= 10 yrs old"), ("new", "#1f77b4", "<= 2 yrs old")):
        a.errorbar(range(4), t[k] * 100, yerr=[(t[k] - t[k + "_lo"]) * 100, (t[k + "_hi"] - t[k]) * 100], color=col, marker="o", capsize=3, lw=1.6, label=lab)
    a.set_xticks(range(4)); a.set_xticklabels(pl, fontsize=7); a.set_title(v, fontsize=10); a.grid(alpha=.2)
ax[0, 0].legend(fontsize=7); [a.set_ylabel("% of references") for a in ax[:, 0]]
fig.suptitle("Old vs recent references by period with 95% bootstrap CI (papers resampled)", fontsize=11); fig.tight_layout(); fig.savefig("figures/f19_venue_old_new_ci.png", dpi=200); fig.savefig("figures/f19_venue_old_new_ci.pdf"); plt.close(fig)
# ---- f19b cutoff sensitivity (change 1990-99 -> 2020-25, pp) and 2010-19 -> 2020-25
def sh(g, cut, kind): return (g.aoc >= cut).mean() if kind == "old" else (g.aoc <= cut).mean()
S = []
for v in V:
    for kind, cuts in (("old", (5, 10, 15, 20)), ("new", (1, 2, 3, 5))):
        for cut in cuts:
            a, b, m = (sh(C[(C.venue == v) & (C.per == p)], cut, kind) for p in ("1990-99", "2020-25", "2010-19"))
            S.append(dict(venue=v, kind=kind, cutoff=cut, change_90s_to_20s_pp=100 * (b - a), change_10s_to_20s_pp=100 * (b - m)))
S = pd.DataFrame(S); S.to_csv("results/venue_checks_cutoffs.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for a, kind, ttl in ((ax[0], "old", "Old share: change 1990-99 to 2020-25 (pp)"), (ax[1], "new", "Recent share: change 1990-99 to 2020-25 (pp)")):
    m = S[S.kind == kind].pivot(index="venue", columns="cutoff", values="change_90s_to_20s_pp"); im = a.imshow(m.values, cmap="RdBu_r", vmin=-30, vmax=30, aspect="auto")
    a.set_xticks(range(m.shape[1])); a.set_xticklabels([f">= {x}" if kind == "old" else f"<= {x}" for x in m.columns]); a.set_yticks(range(len(m))); a.set_yticklabels(m.index); a.set_title(ttl, fontsize=10)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]): a.text(j, i, f"{m.values[i, j]:+.0f}", ha="center", va="center", fontsize=8)
fig.tight_layout(); fig.savefig("figures/f19b_cutoff_sensitivity.png", dpi=200); fig.savefig("figures/f19b_cutoff_sensitivity.pdf"); plt.close(fig)
# ---- source check: OpenAlex-only papers vs all, old share by period (is the trend a source artifact?)
rs = []
for (v, p), g in C.groupby(["venue", "per"]):
    for lab, d in (("all", g), ("openalex_only", g[g.source_x == "oa"])):
        if d.citing_pid.nunique() >= 30: rs.append(dict(venue=v, period=p, subset=lab, papers=d.citing_pid.nunique(), old=(d.aoc >= 10).mean(), new=(d.aoc <= 2).mean()))
pd.DataFrame(rs).to_csv("results/venue_checks_source.csv", index=False)
# ---- f20 ACL vs DB distribution
A, _, _ = c.load_acl(100); D = P[P.year.between(1990, 2021)]; A = A[A.year.between(1990, 2021)]
fig, ax = plt.subplots(1, 3, figsize=(14, 3.9)); bins = np.arange(0, 31, 1)
for d, col, lab in ((D, "#1f77b4", f"Databases (n={len(D):,})"), (A, "#d95f02", f"ACL (n={len(A):,})")):
    ax[0].hist(d.maoc.clip(upper=30), bins=bins, density=True, alpha=.5, color=col, label=lab)
    s = np.sort(d.maoc.values); ax[1].plot(s, np.arange(1, len(s) + 1) / len(s), color=col, label=lab)
    for lo, hi in ((1990, 2005), (2006, 2021)): pass
    ax[0].axvline(d.maoc.mean(), color=col, ls="--", lw=1)
ax[0].set_xlabel("mAoC of a paper (mean age of its references, years)"); ax[0].set_ylabel("density"); ax[0].set_title("Distribution of paper mAoC, 1990-2021"); ax[0].legend(fontsize=8)
ax[1].set_xlim(0, 30); ax[1].set_xlabel("paper mAoC"); ax[1].set_ylabel("cumulative share of papers"); ax[1].set_title("Same, cumulative"); ax[1].grid(alpha=.2)
pos = {}
for i, (lab, (a0, b0)) in enumerate({"1990-99": (1990, 1999), "2000-09": (2000, 2009), "2010-21": (2010, 2021)}.items()):
    for j, (d, col) in enumerate(((D, "#1f77b4"), (A, "#d95f02"))):
        x = d[d.year.between(a0, b0)].maoc; bp = ax[2].boxplot(x, positions=[i * 3 + j], widths=.8, showfliers=False, patch_artist=True); bp["boxes"][0].set_facecolor(col); bp["boxes"][0].set_alpha(.5)
ax[2].set_xticks([.5, 3.5, 6.5]); ax[2].set_xticklabels(["1990-99", "2000-09", "2010-21"]); ax[2].set_ylabel("paper mAoC"); ax[2].set_title("By period (box: quartiles; blue DB, orange ACL)")
fig.tight_layout(); fig.savefig("figures/f20_acl_vs_db_maoc_distribution.png", dpi=200); fig.savefig("figures/f20_acl_vs_db_maoc_distribution.pdf"); plt.close(fig)
q = lambda d: dict(n=len(d), mean=round(d.maoc.mean(), 2), median=round(d.maoc.median(), 2), p10=round(d.maoc.quantile(.1), 2), p90=round(d.maoc.quantile(.9), 2))
rows = [dict(field="DB", period="1990-2021", **q(D)), dict(field="ACL", period="1990-2021", **q(A))]
for lab, (a0, b0) in {"1990-99": (1990, 1999), "2000-09": (2000, 2009), "2010-21": (2010, 2021)}.items():
    rows += [dict(field="DB", period=lab, **q(D[D.year.between(a0, b0)])), dict(field="ACL", period=lab, **q(A[A.year.between(a0, b0)]))]
Q = pd.DataFrame(rows); Q.to_csv("results/acl_vs_db_paper_maoc_1990_2021.csv", index=False); print(Q.to_string())
print(B.assign(**{k: (B[k] * 100).round(1) for k in ("old", "old_lo", "old_hi", "new", "new_lo", "new_hi")}).to_string())
print(S[S.kind == "old"].pivot(index="venue", columns="cutoff", values="change_90s_to_20s_pp").round(1)); print(S[S.kind == "new"].pivot(index="venue", columns="cutoff", values="change_90s_to_20s_pp").round(1))
