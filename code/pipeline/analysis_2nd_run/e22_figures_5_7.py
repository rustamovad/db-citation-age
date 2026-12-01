"""E22: easier-to-read figures for studies 5 and 7 (study 6 in e23)."""
import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "2nd_run_of_improving/results/"; F = "2nd_run_of_improving/figures/"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
# ---- Figure 5: how far back do papers cite?
S = pd.read_csv(R + "e19_s5_memory_windows.csv"); PL = ["1990-99", "2000-09", "2010-19", "2020-25"]
bands = ["0-9", "10-19", "20-29", "30+"]; lab = {"0-9": "under 10 years old", "10-19": "10-19 years old", "20-29": "20-29 years old", "30+": "30 or more years old"}
col = {"0-9": "#d9e2ec", "10-19": "#9fb6cd", "20-29": "#3f78b0", "30+": "#12335a"}
names = {"Theory": "Theory venues\n(PODS, ICDT)", "Systems": "Systems venues\n(SIGMOD, VLDB, ICDE, EDBT)", "Journals": "Journals\n(TODS, VLDB Journal)"}
fig, ax = plt.subplots(1, 3, figsize=(11, 4.4), sharey=True)
for a, g in zip(ax, ["Theory", "Systems", "Journals"]):
    d = S[S.comm == g].pivot_table(index="period", columns="band", values="share").loc[PL, bands]; d = d.div(d.sum(axis=1), axis=0) * 100
    bot = np.zeros(4)
    for b in bands:
        a.bar(range(4), d[b], bottom=bot, color=col[b], width=.7, label=lab[b], edgecolor="white", lw=.8); bot += d[b].values
    for i, p in enumerate(PL):
        v = d.loc[p, "20-29"] + d.loc[p, "30+"]; a.text(i, 101.5, f"{v:.0f}%", ha="center", fontsize=10, fontweight="bold", color="#12335a")
    a.set_xticks(range(4)); a.set_xticklabels([p.replace("-", "-\n") if False else p for p in PL], fontsize=8.5); a.set_title(names[g], fontsize=10, pad=18); a.set_ylim(0, 108)
ax[0].set_ylabel("Share of a paper's references (%)"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], title="Age of the cited work when cited", loc="lower center", ncol=4, fontsize=8.5, title_fontsize=9, frameon=False, bbox_to_anchor=(.5, -.1))
fig.suptitle("How far back do papers cite?  The number above each bar is the share of references that are 20+ years old", fontsize=10.5, y=1.0)
fig.text(.5, -.19, "Each bar splits one period's references by the age of the cited work. The dark part grows because the field has more old work to cite, as well as because papers reach back further.", ha="center", fontsize=7.8, wrap=True)
fig.tight_layout(); fig.savefig(F + "f_study5_memory_v2.png", dpi=200, bbox_inches="tight"); fig.savefig(F + "f_study5_memory_v2.pdf", bbox_inches="tight"); plt.close()
# ---- Figure 7: topics
T = pd.read_csv(R + "e20_s7_topics.csv").sort_values("adj_effect_old_share_points")
fig, ax = plt.subplots(figsize=(8.2, 5.8))
c = ["#c4511b" if v < 0 else "#1f7a5c" for v in T.adj_effect_old_share_points]
ax.barh(T.topic, T.adj_effect_old_share_points, color=c, height=.68); ax.errorbar(T.adj_effect_old_share_points, range(len(T)), xerr=[T.adj_effect_old_share_points - T.lo, T.hi - T.adj_effect_old_share_points], fmt="none", ecolor="#222", lw=.9, capsize=2)
for i, (v, n, hi, lo) in enumerate(zip(T.adj_effect_old_share_points, T.papers, T.hi, T.lo)):
    ax.text((hi + .6) if v >= 0 else (lo - .6), i, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.5)
ax.set_yticks(range(len(T))); ax.set_yticklabels([f"{t}  (n={n:,})" for t, n in zip(T.topic, T.papers)], fontsize=8.8); ax.axvline(0, color="k", lw=.8)
ax.set_xlim(-23, 9.5); ax.set_xlabel("Percentage points of references that are 10+ years old,\ncompared with an ordinary paper in the same venue and year")
ax.text(-22.7, len(T) - .45, "cite LESS old work  ←", color="#c4511b", fontsize=9, fontweight="bold", va="bottom"); ax.text(9.3, len(T) - .45, "→  cite MORE old work", color="#1f7a5c", fontsize=9, fontweight="bold", ha="right", va="bottom")
ax.set_title("Which topics lean on old work?", fontsize=11.5, loc="left", pad=22)
fig.text(.01, -.02, "Bars show the adjusted gap; lines are 95% intervals. n is the number of papers whose title matches the topic. Topics come from title keywords, and a paper can have several.", fontsize=7.8)
fig.tight_layout(); fig.savefig(F + "f_study7_topics_v2.png", dpi=200, bbox_inches="tight"); fig.savefig(F + "f_study7_topics_v2.pdf", bbox_inches="tight"); plt.close()
