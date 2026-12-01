"""F0: share of DBLP papers that have at least one reference in the FINAL merged dataset (OpenAlex + GROBID + Crossref + S2 fallback), per venue x year.
This is coverage (any reference), not completeness of the lists and not the >= 5 references usable filter."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

cov = pd.read_parquet("data/clean/coverage.parquet")
grid = cov.pivot(index="venue", columns="year", values="has_refs")
fig, ax = plt.subplots(figsize=(11, 3.5))
im = ax.imshow(grid.values, aspect="auto", vmin=0, vmax=1, cmap="viridis")
ax.set_xticks(range(0, grid.shape[1], 5), grid.columns[::5])
ax.set_yticks(range(len(grid)), grid.index)
ax.set_xlabel("Year"); ax.set_ylabel("Venue")
fig.colorbar(im, label="Share of papers with a reference list", fraction=0.03, pad=0.02)
fig.text(0.01, 0.01, f"DB-AoC dataset, n = {int(cov.n.sum())} DBLP papers. Yellow = ~all papers covered, dark = few; white = no papers that year. Flag < 0.80.", fontsize=7)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig("figures/f00_coverage.pdf", bbox_inches="tight"); fig.savefig("figures/f00_coverage.png", dpi=200)
