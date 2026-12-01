"""Figures 2, 4 and 7 of the paper, redrawn from the released tables only (no network, no keys).
    python make_more_figures.py [data_dir] [out_dir]
  f01_aoc_distribution   Figure 2  citation-age distribution: (a) databases vs NLP (ACL), (b) databases by publication period
  f11_ml_vs_other        Figure 4  mean age of citation of papers with and without ML-related terms in the title, 2010-2025
  f17_venue_old_vs_new   Figure 7  share of references >= 10 years old and <= 2 years old, by venue (3-year centred window, pooled over references)
No titles or footers inside the figures: put the explanation in the captions.  Writes <name>.pdf, <name>.png and <name>_values.csv."""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data"); F = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "figures"); os.makedirs(F, exist_ok=True)
P = pd.read_csv(os.path.join(D, "papers.csv")); P = P[P.in_dataset & (P.track == "main")].copy()
R = pd.read_csv(os.path.join(D, "references.csv.gz"), usecols=["citing_dblp_key", "age"]).merge(P[["dblp_key", "venue", "year", "period"]], left_on="citing_dblp_key", right_on="dblp_key")
ACL = pd.read_csv(os.path.join(D, "benchmark_acl_age_counts.csv.gz"))
BLUE, RED, ORANGE = "#1f77b4", "#d62728", "#e6720f"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.7})
def save(fig, name, vals=None):
    fig.savefig(os.path.join(F, name + ".pdf"), bbox_inches="tight"); fig.savefig(os.path.join(F, name + ".png"), dpi=170, bbox_inches="tight")
    if vals is not None: vals.round(4).to_csv(os.path.join(F, name + "_values.csv"), index=False)

# ---------------------------------------------------------------- Figure 2
ages = np.arange(0, 31)
def dist(counts):                                    # % of all references (age 0..100) at each age 0..30
    return np.array([counts.get(a, 0) for a in ages]) / sum(counts.values()) * 100
db = R.age.value_counts().to_dict(); acl = ACL.groupby("age").n_refs.sum().to_dict()
fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.1), sharey=False)
ax[0].plot(ages, dist(db), color=BLUE, lw=1.8, label="Databases (1990–2025)"); ax[0].plot(ages, dist(acl), color=RED, lw=1.8, label="NLP, ACL (1990–2021)")
ax[0].set_title("(a)", loc="left", fontsize=9, fontweight="bold"); ax[0].legend(frameon=False, loc="upper right")
sty = {"1990-99": (":", 1.5), "2000-09": ("--", 1.5), "2010-19": ("-.", 1.5), "2020-25": ("-", 2.0)}; rows = []
for per, (ls, lw) in sty.items():
    d = dist(R[R.period == per].age.value_counts().to_dict()); ax[1].plot(ages, d, color=BLUE, ls=ls, lw=lw, label=per.replace("-", "–")); rows += [dict(panel="b", series=per, age=a, pct=v) for a, v in zip(ages, d)]
ax[1].set_title("(b)", loc="left", fontsize=9, fontweight="bold"); ax[1].legend(frameon=False, loc="upper right")
for a in ax: a.set_xlabel("Age of citation (years)"); a.set_xlim(0, 30); a.set_ylim(bottom=0)
ax[0].set_ylabel("Share of references (%)"); fig.tight_layout()
save(fig, "f01_aoc_distribution", pd.DataFrame(rows + [dict(panel="a", series="DB", age=a, pct=v) for a, v in zip(ages, dist(db))] + [dict(panel="a", series="ACL", age=a, pct=v) for a, v in zip(ages, dist(acl))])); plt.close(fig)

# ---------------------------------------------------------------- Figure 4
Q = P[P.year.between(2010, 2025)]
y = Q.groupby(["year", "ml_title_flag"]).agg(m=("mean_age_of_citation", "mean"), n=("dblp_key", "size")).reset_index()
fig, a = plt.subplots(figsize=(3.5, 2.6))
for flag, col, lab in [(False, BLUE, "other"), (True, ORANGE, "ML-titled")]:
    s = y[y.ml_title_flag == flag]; a.plot(s.year, s.m, color=col, marker="o", ms=2.8, lw=1.4, label=lab)
a.set_xlabel("Year"); a.set_ylabel("Mean AoC (years)"); a.set_xticks(range(2010, 2026, 2)); a.tick_params(axis="x", labelsize=7); a.legend(frameon=False, loc="upper left")
fig.tight_layout(); save(fig, "f11_ml_vs_other", y.rename(columns={"ml_title_flag": "ml_titled", "m": "mean_aoc", "n": "papers"})); plt.close(fig)

# ---------------------------------------------------------------- Figure 7
ORDER = [["CIDR", "EDBT", "ICDE"], ["ICDT", "PODS", "SIGMOD"], ["TODS", "VLDB", "VLDB Journal"]]
fig, axs = plt.subplots(3, 3, figsize=(9.0, 6.4), sharex=True, sharey=True); vals = []
for i in range(3):
    for j in range(3):
        v = ORDER[i][j]; a = axs[i][j]; xs, o, n = [], [], []
        for yr in range(1990, 2026):
            w = R[(R.venue == v) & R.year.between(yr - 1, yr + 1)]
            if P[(P.venue == v) & P.year.between(yr - 1, yr + 1)].shape[0] < 15 or (P[(P.venue == v) & (P.year == yr)].shape[0] == 0): continue
            xs.append(yr); o.append((w.age >= 10).mean() * 100); n.append((w.age <= 2).mean() * 100)
        a.plot(xs, o, color=ORANGE, lw=1.5, label="references $\\geq$ 10 years old"); a.plot(xs, n, color=BLUE, lw=1.5, label="references $\\leq$ 2 years old")
        a.set_title(v, fontsize=8.5, pad=3); a.set_ylim(5, 58); a.set_xlim(1989, 2026)
        vals += [dict(venue=v, year=x, old_pct=p, recent_pct=q) for x, p, q in zip(xs, o, n)]
        if j == 0: a.set_ylabel("% of references")
        if i == 2: a.set_xlabel("Citing year")
h, l = axs[0][0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.03, 1, 1)); save(fig, "f17_venue_old_vs_new", pd.DataFrame(vals)); plt.close(fig)
print("wrote f01_aoc_distribution, f11_ml_vs_other, f17_venue_old_vs_new to", F)
