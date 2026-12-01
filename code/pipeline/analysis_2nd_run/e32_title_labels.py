"""E32: step 3. Cited works whose venue is unclear (books, preprint servers, general outlets) or unknown get a field label from their TITLE (D database, A adjacent, N outside, X cannot tell).
Labels were assigned by reading the title (data/title_labels/labels_*.txt, ids in works_to_label.parquet): the 2,000 most cited such works individually; the rest (long tail) by a random sample of 900 works,
from which the shares among the other works are estimated (pair-weighted, bootstrap interval). Run from project root."""
import sys, glob, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "2nd_run_of_improving/src"); import common as c
R = c.OUT + "results/"; F = c.OUT + "figures/"; TL = c.OUT + "data/title_labels/"; rng = np.random.default_rng(32)
D = pd.read_parquet(c.OUT + "data/e31_pairs_dest.parquet")
T = D[D.dest.isin(["Unclear (books, preprints, general)", "Unknown venue"])].copy(); T["title"] = T.w_title.fillna(T.cited_title)
L = pd.read_parquet(TL + "works_to_label.parquet").set_index("id")
lab = {}
for f in sorted(glob.glob(TL + "labels_*.txt")):
    for ln in open(f):
        p = ln.split()
        if len(p) == 2: lab[int(p[0])] = p[1]
L["label"] = pd.Series(lab); print("labelled", L.label.notna().sum(), "of", len(L)); print(L.groupby("stratum").label.value_counts(normalize=True).round(3).unstack().to_string())
wl = L.set_index("wk")
T["stratum"] = T.wk.map(wl.stratum); T["label"] = T.wk.map(wl.label)
top = T.stratum == "top"; samp_w = L[L.stratum == "tail_sample"]
T["intail"] = ~top
T["per"] = T.period
# pair-weighted tail proportions by period from the sample (a sampled work stands for itself; weights = its number of pairs in each period)
S = T[T.stratum == "tail_sample"]; cats = ["D", "A", "N", "X"]
def shares(df): g = df.groupby("label").size().reindex(cats, fill_value=0); return (g / g.sum()).values
def est_by_period(S): return {p_: shares(S[S.per == p_]) for p_ in ["1990-99", "2000-09", "2010-19", "2020-25"]}
P0 = est_by_period(S); print("tail shares (D,A,N,X) by period:", {k: v.round(3).tolist() for k, v in P0.items()})
# works in the tail that have no title cannot be labelled: X
untitled = T[(T.intail) & (T.stratum.isna()) & (T.title.isna())]; titled_tail = T[(T.intail) & (T.stratum.isna()) & T.title.notna()]
print("pairs: top-labelled", top.sum(), "| titled tail", len(titled_tail), "(", (T.stratum == 'tail_sample').sum(), "of them sampled) | untitled", len(untitled))
rows = []
def tally(Pshare):
    out = []
    for (cm, pe), d in T.groupby(["comm", "period"]):
        n_top = d[top.loc[d.index]].label.value_counts().reindex(cats, fill_value=0).values.astype(float)
        tt = d[(d.intail) & (d.stratum.isna()) & d.title.notna()]; ts = d[d.stratum == "tail_sample"]   # sampled works counted with their labels, other titled tail works by the estimated shares
        n_s = ts.label.value_counts().reindex(cats, fill_value=0).values.astype(float)
        n_t = len(tt) * Pshare[pe]; n_u = np.array([0, 0, 0, (d.intail & d.stratum.isna() & d.title.isna()).sum()], float)
        out.append((cm, pe, n_top + n_s + n_t + n_u))
    return out
base = tally(P0)
B = []
for b in range(300):
    Sb = S.sample(len(S), replace=True, random_state=int(rng.integers(1e9))); Pb = est_by_period(Sb); B.append(tally(Pb))
A_ = pd.DataFrame([(cm, pe, *v) for cm, pe, v in base], columns=["comm", "period", "D", "A", "N", "X"])
Bs = np.array([[v for _, _, v in r] for r in B])   # (boot, groups, 4)
lo = np.percentile(Bs, 2.5, axis=0); hi = np.percentile(Bs, 97.5, axis=0)
# full destination table: add resolved T pairs to the other categories
NT = D[~D.dest.isin(["Unclear (books, preprints, general)", "Unknown venue"])]
other = pd.crosstab([NT.comm, NT.period], NT.dest)
tot = D.groupby(["comm", "period"]).size()
final = []
for i, (cm, pe, v) in enumerate(base):
    o = other.loc[(cm, pe)]; n = tot.loc[(cm, pe)]
    inside = o.get("Theory venues", 0) + o.get("Systems venues", 0) + o.get("Journals (TODS, VLDB J.)", 0) + o.get("Other DB venues", 0)
    final.append(dict(comm=cm, period=pe, pairs=n, theory=o.get("Theory venues", 0) / n, systems=o.get("Systems venues", 0) / n, journals=o.get("Journals (TODS, VLDB J.)", 0) / n, other_db_venue=o.get("Other DB venues", 0) / n,
                      other_db_title=v[0] / n, other_db_title_lo=lo[i][0] / n, other_db_title_hi=hi[i][0] / n, adjacent_venue=o.get("Adjacent areas", 0) / n, adjacent_title=v[1] / n, adjacent=(o.get("Adjacent areas", 0) + v[1]) / n, outside=(o.get("Outside DB", 0) + v[2]) / n, unresolved=v[3] / n, inside_DB=(inside + v[0]) / n, inside_DB_lo=(inside + lo[i][0]) / n, inside_DB_hi=(inside + hi[i][0]) / n,
                      inside_DB_among_resolved=(inside + v[0]) / (n - v[3]), inside_DB_or_adjacent=(inside + v[0] + v[1] + o.get("Adjacent areas", 0)) / n))
Fn = pd.DataFrame(final); Fn.round(4).to_csv(R + "e32_destinations_with_title_labels.csv", index=False)
pd.set_option("display.width", 250); print((Fn.set_index(["comm", "period"])[["theory", "systems", "journals", "other_db_venue", "other_db_title", "adjacent", "outside", "unresolved", "inside_DB", "inside_DB_lo", "inside_DB_hi", "inside_DB_among_resolved"]] * 100).round(1).to_string())
# the earlier (venue-only) inside-DB share for comparison
prev = pd.read_csv(R + "e31_destinations_known_only.csv").set_index(["comm", "period"])
print("earlier inside-DB share among venue-classified (%):\n", (prev[["Theory venues", "Systems venues", "Journals (TODS, VLDB J.)", "Other DB venues"]].sum(axis=1) * 100).round(1).to_string())
# top works examples that are DB-labelled (previously 'unclear')
ex = L[(L.stratum == "top") & (L.label == "D")].sort_values("n", ascending=False).head(12)[["title", "n"]]; print(ex.to_string())
# ---------------- figure
PL = ["1990-99", "2000-09", "2010-19", "2020-25"]; Fn = Fn.set_index(["comm", "period"])
cols = [("theory", "Theory venues", "#5b2a86"), ("systems", "Systems venues", "#d95f02"), ("journals", "Journals (TODS, VLDB J.)", "#1b7837"), ("other_db_venue", "Other DB venues", "#e0a030"), ("other_db_title", "Other DB work (found by title)", "#f2cf8a"),
        ("adjacent", "Adjacent: data mining, web, IR", "#8aa6c1"), ("outside", "Outside DB", "#777777"), ("unresolved", "Unresolved", "#eeeeee")]
fig, ax = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.6, 1]}); x = 0; tk = []; tl = []
for cm in ["Theory", "Systems", "Journals"]:
    for pe in PL:
        b = 0
        for k, nm, cl in cols:
            v = Fn.loc[(cm, pe), k] * 100; ax[0].bar(x, v, .8, bottom=b, color=cl, edgecolor="white", lw=.4, label=nm if x == 0 else None)
            if v > 6: ax[0].text(x, b + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white" if k in ("theory", "systems", "journals", "outside") else "black")
            b += v
        tk.append(x); tl.append(pe[:4] + ("s" if pe != "2020-25" else "-25")); x += 1
    x += .6
ax[0].set_xticks(tk); ax[0].set_xticklabels(tl, fontsize=7.5)
for xx, cm in [(1.5, "Theory venues"), (6.1, "Systems venues"), (10.7, "Journals")]: ax[0].text(xx, -13, "citing: " + cm, ha="center", fontsize=9.5, fontweight="bold")
ax[0].set_ylim(0, 100); ax[0].set_ylabel("% of old references"); ax[0].set_title("(a) Where old references point", loc="left", fontsize=10.5)
h, l = ax[0].get_legend_handles_labels(); ax[0].legend(h, l, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=4)
for cm, cl in [("Theory", "#5b2a86"), ("Systems", "#d95f02"), ("Journals", "#1b7837")]:
    d = Fn.loc[cm].loc[PL]; ax[1].plot(range(4), d.inside_DB_among_resolved * 100, color=cl, marker="o", lw=2); ax[1].fill_between(range(4), d.inside_DB_lo * 100 / (1 - d.unresolved), d.inside_DB_hi * 100 / (1 - d.unresolved), color=cl, alpha=.15, lw=0)
    ax[1].text(3.08, d.inside_DB_among_resolved.iloc[-1] * 100, "citing " + cm.lower(), color=cl, fontsize=8.5, va="center")
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(PL); ax[1].set_xlim(-.2, 4.4); ax[1].set_ylim(0, 70); ax[1].set_ylabel("% of old references inside the DB field (resolved references)")
ax[1].set_title("(b) Inside-DB share over time", loc="left", fontsize=10.5)
fig.suptitle("Systems and journals draw less on DB work over time; theory venues stay near a third", x=.01, ha="left", fontsize=11.5)
fig.text(.01, -.06, "Inside DB = theory + systems + journals + other DB venues + DB works identified by title. Title labels: top 2,000 works individually, remaining works estimated from a random sample of 900 (band: 95% bootstrap interval).", fontsize=8)
fig.savefig(F + "f_study12_destinations_v2.png", dpi=200, bbox_inches="tight"); fig.savefig(F + "f_study12_destinations_v2.pdf", bbox_inches="tight")
