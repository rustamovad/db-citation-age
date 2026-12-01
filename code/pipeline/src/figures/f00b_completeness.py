"""F0b: where are reference lists INCOMPLETE, and where did the repair help?
Cell = share of papers (venue x year) whose list is shorter than 60% of Semantic Scholar's reference count (S2 count >= 10).
Top: OpenAlex lists only (before repair). Bottom: the final merged lists (after GROBID / Crossref repair). Cells with < 5 papers are left blank."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MIN_N = 5
VEN = ["CIDR", "EDBT", "ICDE", "ICDT", "PODS", "SIGMOD", "TODS", "VLDB", "VLDB Journal"]
P0 = pd.read_parquet("data/clean/papers.parquet"); MAIN = set(P0[P0.track == "main"].dblp_key)  # main track only, as in the paper
before = pd.read_parquet("data/clean/completeness.parquet"); before = before[before.dblp_key.isin(MAIN)].assign(flag=lambda d: d.ratio < 0.6)[["venue", "year", "flag"]]
p = P0[P0.track == "main"]; p = p[p.refs_s2_ratio.notna()]
after = p.assign(flag=p.incomplete.astype(bool))[["venue", "year", "flag"]]


DB = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key").merge(pd.read_parquet("data/clean/dblp_tracks.parquet"), on="dblp_key", how="left")
DB = DB[DB.track == "main"]; TOT = DB.groupby(["venue", "year"]).size().unstack().reindex(index=VEN, columns=range(1990, 2026)).fillna(0)  # main-track records per venue-year (all, usable or not)


def grid(d):
    g = d.groupby(["venue", "year"]).flag.agg(["mean", "size"]).reset_index()
    m = g.pivot(index="venue", columns="year", values="mean").reindex(index=VEN, columns=range(1990, 2026))
    n = g.pivot(index="venue", columns="year", values="size").reindex(index=VEN, columns=range(1990, 2026))
    return m.where(n >= MIN_N), n


INK, MUTED, GRID = "#1f2933", "#5f6c7b", "#e4e7eb"
fig, ax = plt.subplots(1, 1, figsize=(7.2, 2.9))
cmap = plt.get_cmap("Oranges").copy(); cmap.set_bad("#d9dde2")  # grey = fewer than 5 papers with an S2 count (not checkable)
for title, d in (("Final merged lists (OpenAlex + GROBID + Crossref + supplementary)", after),):
    m, n = grid(d)
    im = ax.imshow(np.ma.masked_invalid(m.values), aspect="auto", vmin=0, vmax=1, cmap=cmap)
    from matplotlib.colors import ListedColormap
    ax.imshow(np.ma.masked_where(TOT.values > 0, np.ones(TOT.shape)), aspect="auto", cmap=ListedColormap(["#ffffff"]), vmin=0, vmax=1)  # white = no meeting / no papers that year
    ax.set_yticks(range(len(VEN)), VEN, fontsize=7, color=INK)
    ax.set_xticks(range(0, 36, 5), range(1990, 2026, 5), fontsize=7, color=MUTED)
    ax.set_title(f"{title}   (n = {int(n.sum().sum()):,} papers with an S2 count)", loc="left", fontsize=7.5, color=INK)
    ax.set_xticks(np.arange(-.5, 36, 1), minor=True); ax.set_yticks(np.arange(-.5, len(VEN), 1), minor=True)
    ax.grid(which="minor", color=GRID, linewidth=0.6); ax.tick_params(which="both", length=0)
    for s in ax.spines.values(): s.set_visible(False)
ax.set_xlabel("Publication year", fontsize=7, color=MUTED)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, ticks=[0, .25, .5, .75, 1])
cb.ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7, color=MUTED); cb.outline.set_visible(False)
cb.set_label("Share with list < 60% of S2 count", fontsize=7, color=MUTED)
fig.subplots_adjust(left=0.09, right=0.88, top=0.90, bottom=0.16)
fig.savefig("figures/f00b_completeness.pdf", bbox_inches="tight"); fig.savefig("figures/f00b_completeness.png", dpi=200, bbox_inches="tight")
# numbers for the text
for nm, d in (("before", before), ("after", after)):
    print(nm, "overall flagged share:", round(float(d.flag.mean()), 4), "| by period:", d.groupby(pd.cut(d.year, [1989, 1999, 2009, 2019, 2025], labels=["90s", "00s", "10s", "20s"]), observed=True).flag.mean().round(3).to_dict())
