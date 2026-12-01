"""Figures in the style of Singh et al. (ACL 2023): (1) violin plot of paper mAoC by publication year (their notebook cell 18: seaborn violin, inner box, Set3, cut=2),
(2) % of references by age of the cited paper, 0-30 years (their cell 21). ACL: their data, citing years 1990-2021. Databases: 9 venues, main track, >= 5 dated refs,
shown for 1990-2025 (full range) and 1990-2021 (same span as ACL). Writes figures/f20_*.png|pdf, f21_*.png|pdf and results/singh_style_counts.csv"""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
sys.path.insert(0, "1st_run_of_improving/src")
import common as c

P, C = c.load_db(100); A, ages_by, _ = c.load_acl(100)
D25, D21, A21 = P, P[P.year <= 2021], A[A.year <= 2021]; A21ids = set(A21.pid)
pd.DataFrame([dict(set="Databases 1990-2025 (9 venues)", papers=len(D25), refs=len(C)), dict(set="Databases 1990-2021", papers=len(D21), refs=int(C.citing_pid.isin(D21.pid).sum())),
              dict(set="ACL 1990-2021", papers=len(A21), refs=int(sum(len(v) for k, v in ages_by.items() if k in A21ids)))]).to_csv("results/singh_style_counts.csv", index=False)
# (1) violins by year
sns.set_style("whitegrid")
fig, ax = plt.subplots(2, 1, figsize=(20, 10), sharey=True)
for a, d, ttl in ((ax[0], A21, f"ACL (Singh et al.), {len(A21):,} papers, 1990-2021"), (ax[1], D25, f"Databases (9 venues), {len(D25):,} papers, 1990-2025")):
    sns.violinplot(x=d.year, y=d.maoc, inner="box", palette="Set3", cut=2, linewidth=1.2, ax=a, hue=d.year, legend=False)
    a.set_ylim(-2, 17); a.set_xlabel("Year of publication", fontsize=13); a.set_ylabel("mAoC of a paper (years)", fontsize=13); a.set_title(ttl, fontsize=14); a.tick_params(axis="x", labelsize=9, rotation=45)
fig.tight_layout(); fig.savefig("figures/f20_singh_style_violin_acl_vs_db.png", dpi=170); fig.savefig("figures/f20_singh_style_violin_acl_vs_db.pdf"); plt.close(fig)
# (2) % of references by age
def dist(ages): v = np.bincount(np.clip(ages, 0, 100), minlength=31)[:31]; return 100 * v / len(ages)
a_ages = np.concatenate([v for k, v in ages_by.items() if k in A21ids])
d25 = C.aoc.values.astype(int); d21 = C[C.citing_pid.isin(D21.pid)].aoc.values.astype(int)
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for a, log in zip(ax, (False, True)):
    a.plot(range(31), dist(a_ages), marker="o", color="#c85200", label=f"ACL 1990-2021 ({len(A21):,} papers)")
    a.plot(range(31), dist(d21), marker="s", color="#1170aa", ls="--", label=f"Databases 1990-2021 ({len(D21):,} papers)")
    a.plot(range(31), dist(d25), marker="^", color="#1170aa", label=f"Databases 1990-2025 ({len(D25):,} papers)")
    a.set_xlabel("Age of cited paper (years)", fontsize=13); a.set_ylabel("% of references", fontsize=13); a.grid(alpha=.3)
    if log: a.set_yscale("log"); a.set_title("same, log scale")
    else: a.set_title("Distribution of the age of cited papers"); a.legend(fontsize=9)
fig.tight_layout(); fig.savefig("figures/f21_singh_style_age_distribution.png", dpi=170); fig.savefig("figures/f21_singh_style_age_distribution.pdf")
q = lambda d: dict(papers=len(d), mean=round(d.maoc.mean(), 2), median=round(d.maoc.median(), 2), p10=round(d.maoc.quantile(.1), 2), p90=round(d.maoc.quantile(.9), 2))
rows = [dict(set="ACL 1990-2021", **q(A21)), dict(set="DB 1990-2021", **q(D21)), dict(set="DB 1990-2025", **q(D25))]
for lab, lo, hi in (("1990-99", 1990, 1999), ("2000-09", 2000, 2009), ("2010-21", 2010, 2021)):
    rows += [dict(set=f"ACL {lab}", **q(A[A.year.between(lo, hi)])), dict(set=f"DB {lab}", **q(P[P.year.between(lo, hi)]))]
rows += [dict(set="DB 2022-25", **q(P[P.year.between(2022, 2025)]))]
T = pd.DataFrame(rows); T.to_csv("results/acl_vs_db_paper_maoc_1990_2021.csv", index=False); print(T.to_string()); print(pd.read_csv("results/singh_style_counts.csv"))
