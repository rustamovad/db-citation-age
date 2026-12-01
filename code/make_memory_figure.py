"""Figure 'How far back do papers cite': distribution of references over four citation-age ranges (0-9, 10-19, 20-29, 30+ years)
by venue group and publication period, drawn from the released tables only.  Usage: python make_memory_figure.py [data_dir] [out_dir]
Shares are POOLED over the references of each group and period (as in the Methods section); the label above each bar is the pooled share of references
that are at least 20 years old.  Groups: theory (PODS, ICDT); systems (SIGMOD, VLDB, ICDE, EDBT; CIDR excluded to keep the venue set constant);
journals (TODS, VLDB Journal).  No title or footer inside the figure: put the explanation in the caption."""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data"); F = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "figures"); os.makedirs(F, exist_ok=True)
P = pd.read_csv(os.path.join(D, "papers.csv")); P = P[P.in_dataset & (P.track == "main")][["dblp_key", "venue", "period"]]
R = pd.read_csv(os.path.join(D, "references.csv.gz"), usecols=["citing_dblp_key", "age"]).merge(P, left_on="citing_dblp_key", right_on="dblp_key")
GROUPS = [("Theory venues\n(PODS, ICDT)", ["PODS", "ICDT"]), ("Systems venues\n(SIGMOD, VLDB, ICDE, EDBT)", ["SIGMOD", "VLDB", "ICDE", "EDBT"]), ("Journals\n(TODS, VLDB Journal)", ["TODS", "VLDB Journal"])]
PER = ["1990-99", "2000-09", "2010-19", "2020-25"]
BINS = [("under 10 years old", 0, 9, "#dbe2ec"), ("10-19 years old", 10, 19, "#a2b4cb"), ("20-29 years old", 20, 29, "#3f78b5"), ("30 or more years old", 30, 10 ** 6, "#14355c")]

plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
fig, axs = plt.subplots(1, 3, figsize=(9.2, 3.9), sharey=True)
out = []
for ax, (title, vens) in zip(axs, GROUPS):
    for i, per in enumerate(PER):
        r = R[R.venue.isin(vens) & (R.period == per)].age
        sh = [((r >= lo) & (r <= hi)).mean() * 100 for _, lo, hi, _ in BINS]
        bottom = 0
        for (lab, lo, hi, col), v in zip(BINS, sh):
            ax.bar(i, v, bottom=bottom, color=col, width=0.72, label=lab if (ax is axs[0] and i == 0) else None); bottom += v
        o20 = sh[2] + sh[3]; ax.text(i, 101.5, f"{o20:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#14355c")
        out.append(dict(group=title.split("\n")[0], period=per, refs=len(r), pct_0_9=sh[0], pct_10_19=sh[1], pct_20_29=sh[2], pct_30plus=sh[3], pct_20plus=o20))
    ax.set_xticks(range(4)); ax.set_xticklabels(PER, fontsize=7.5); ax.set_title(title, fontsize=9, pad=16); ax.set_ylim(0, 100); ax.set_xlim(-0.6, 3.6)
axs[0].set_ylabel("Share of references (%)")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(F, "f_study5_memory_v3.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(F, "f_study5_memory_v3.png"), dpi=170, bbox_inches="tight")
pd.DataFrame(out).round(2).to_csv(os.path.join(F, "f_study5_memory_v3_values.csv"), index=False)
print(pd.DataFrame(out)[["group", "period", "refs", "pct_20plus"]].round(1).to_string(index=False))
