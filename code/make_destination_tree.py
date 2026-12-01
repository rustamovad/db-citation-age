"""Destination tree of old references (Figure 'where old references point'), redrawn from the released
old_reference_pairs.csv.gz only.  Usage: python make_destination_tree.py [data_dir] [out_dir]
Unit: citing-paper--cited-work pairs (195,961 in the full data; the open tier has fewer).  No title or footer inside the figure: put the explanation in the caption.
Group names follow the final classification; geospatial data management (e.g. SIGSPATIAL) is counted as 'In database'."""
import sys, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

D = sys.argv[1] if len(sys.argv) > 1 else "data"; OUT = sys.argv[2] if len(sys.argv) > 2 else "figures"
O = pd.read_csv(f"{D}/old_reference_pairs.csv.gz"); N = len(O)
if N != 195961: print(f"note: {N:,} pairs in this tier (the paper uses the full data: 195,961 pairs); counts and shares differ slightly")
g = O.group_final.value_counts()

def items(grp):
    d = O[O.group_final == grp]
    if grp == "In database":
        v = d.venue9.value_counts(); gis = int((d.venue_subfield == "Spatial / GIS").sum())
        nine = [("SIGMOD", "SIGMOD"), ("VLDB", "VLDB"), ("ICDE", "ICDE"), ("TODS", "TODS"), ("PODS", "PODS"), ("VLDB Journal", "VLDB Journal"), ("ICDT", "ICDT"), ("EDBT", "EDBT"), ("CIDR", "CIDR")]
        resolved = int(d.group_before_resolution.str.startswith("Unclear").sum()); rest = int(d.venue9.isna().sum()) - gis - resolved
        return [("Nine study venues", int(v.sum()), "; ".join(f"{a} {v.get(b, 0):,}" for a, b in nine[:5]) + " ...")] + \
               [("Geospatial data management (e.g., SIGSPATIAL)", gis, ""), ("Other database venues", rest, ""), ("Resolved from unclear", resolved, "")]
    if grp in ("Neighbouring fields", "Theory CS, statistics, maths", "Other outside"):
        s = d.venue_subfield.value_counts(); out = [(k.replace("Other outside (sciences, engineering, other)", "Other (unspecified)").replace("Sciences (Nature, Science, physics, biology, medicine)", "Sciences (physics, biology, medicine)"), int(x), "") for k, x in s.items()]
        na = int(d.venue_subfield.isna().sum())
        if na: out.append(("Resolved from unclear", na, ""))
        return out
    if grp == "Placed by topic only":
        s = d.topic_label.value_counts(); y = int((d.topic_db_related == "yes").sum())
        return [(f"Topic: {k}", int(x), "") for k, x in s.items()] + [(f"of the above, judged database-related", y, "")]
    return []

COL = {"In database": "#1f5fa8", "Neighbouring fields": "#d95f02", "Theory CS, statistics, maths": "#5b2a86", "Other outside": "#4d4d4d",
       "Placed by topic only": "#0f8b8d", "Unclear": "#9a9a9a", "Unknown venue": "#bdbdbd"}
LAB = {"In database": "In database", "Neighbouring fields": "Neighboring research areas", "Theory CS, statistics, maths": "Theory CS, statistics, math",
       "Other outside": "Other research areas", "Placed by topic only": "Placed by topic only", "Unclear": "Unclear", "Unknown venue": "Unknown venue"}
order = ["In database", "Other outside", "Theory CS, statistics, maths", "Placed by topic only", "Neighbouring fields", "Unclear", "Unknown venue"]
order = [k for k in sorted(order, key=lambda k: -g[k])]

fig, ax = plt.subplots(figsize=(7.3, 6.2)); ax.axis("off")
rows = {k: items(k) for k in order}; H = 0.36; y = 0; pos = {}
for k in order:
    n = max(1, len(rows[k])); pos[k] = (y, n); y += n * H + 0.35
ax.set_xlim(0, 12.2); ax.set_ylim(y, -0.3)
def box(x, yc, w, t, fc, tc="white", fs=8.5, bold=False, h=0.3):
    ax.add_patch(FancyBboxPatch((x, yc - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.06", fc=fc, ec="none"))
    ax.text(x + 0.08, yc, t, ha="left", va="center", color=tc, fontsize=fs, fontweight="bold" if bold else "normal")
mid = y / 2
box(0, mid, 2.0, f"Older pairs\n{N:,}", "#222222", fs=7.4, bold=True, h=0.9)
for k in order:
    y0, n = pos[k]; yc = y0 + (n * H) / 2 - H / 2 + 0.0
    ax.plot([2.0, 2.5], [mid, yc], color="#aaaaaa", lw=0.9, zorder=0)
    box(2.5, yc, 3.9, f"{LAB[k]}\n{g[k]:,}  ({g[k] / N:.1%})", COL[k], fs=6.9, bold=True, h=0.55)
    for i, (t, c, extra) in enumerate(rows[k]):
        yi = y0 + i * H; ax.plot([6.4, 6.75], [yc, yi], color="#cccccc", lw=0.8, zorder=0)
        box(6.75, yi, 5.3, f"{t}   {c:,} ({c / N:.1%})", "#eeeeee", tc="#222222", fs=6.4)
fig.savefig(f"{OUT}/f_old_tree_v4.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/f_old_tree_v4.png", dpi=150, bbox_inches="tight")
print({k: round(g[k] / N * 100, 1) for k in order})
