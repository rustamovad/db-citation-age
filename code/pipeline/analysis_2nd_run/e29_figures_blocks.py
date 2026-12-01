"""E29: figures for blocks 8-11 and 13-16 (one figure each), drawn from results already computed (e12, e19, e20, e23, e26, e27) plus a fresh pass for the LSM-tree and Study 6 by venue. Run from project root."""
import sys, re, json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "2nd_run_of_improving/src"); import common as c, catdefs as K
R = c.OUT + "results/"; F = c.OUT + "figures/"; rng = np.random.default_rng(29)
TH, SY, JO = "#5b2a86", "#d95f02", "#1b7837"; GR = "#777777"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
def save(fig, name): fig.savefig(F + name + ".png", dpi=200, bbox_inches="tight"); fig.savefig(F + name + ".pdf", bbox_inches="tight"); plt.close(fig)
PL = ["1990-99", "2000-09", "2010-19", "2020-25"]; COMM = {"PODS": "Theory", "ICDT": "Theory", "SIGMOD": "Systems", "VLDB": "Systems", "ICDE": "Systems", "EDBT": "Systems", "CIDR": "Systems", "TODS": "Journals", "VLDB Journal": "Journals"}

# ---- Fig 8: awards vs citation rank
a = pd.read_csv(R + "e20_s8_awards_matched.csv"); m = a[a["rank"].notna()]
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.hist(np.log10(m["rank"]), bins=np.arange(1, 5.01, .25), color=SY, alpha=.85)
for r_, l in [(100, "top 100"), (1000, "top 1,000"), (10000, "top 10,000")]: ax.axvline(np.log10(r_), color=GR, ls="--", lw=1); ax.text(np.log10(r_) + .03, ax.get_ylim()[1] * .93, l, fontsize=8, color=GR)
ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xticklabels(["10", "100", "1,000", "10,000", "100,000"]); ax.set_xlabel("Citation rank of the award paper among old cited works (1 = most cited)"); ax.set_ylabel("Award papers")
ax.set_title(f"Test-of-time award papers are well cited but rarely the most cited (n = {len(m)} matched of {len(a)}; median rank {int(m['rank'].median()):,})", fontsize=10.5, loc="left"); save(fig, "f_block08_awards")

# ---- Fig 9: canon turnover
j = pd.read_csv(R + "e12_top100_persistence.csv"); print(j.round(2).to_string(index=False))
fig, ax = plt.subplots(figsize=(7.5, 4)); w = .25
for i, (g, col) in enumerate([("all", GR), ("Theory (PODS, ICDT)", TH), ("Systems (SIGMOD, VLDB, ICDE, EDBT)", SY)]):
    d = j[j.group == g]; ax.bar(np.arange(len(d)) + (i - 1) * w, d.shared, w, color=col, label=g.split(" (")[0].capitalize())
    for x, v in zip(np.arange(len(d)) + (i - 1) * w, d.shared): ax.text(x, v + .8, int(v), ha="center", fontsize=8)
ax.set_xticks(range(3)); ax.set_xticklabels([f"{x} to {y}" for x, y in zip(PL[:-1], PL[1:])]); ax.set_ylabel("Works shared by the two top-100 lists"); ax.set_ylim(0, 100); ax.legend(frameon=False)
ax.set_title("Most of the top-100 old works change from one period to the next", fontsize=10.5, loc="left"); save(fig, "f_block09_canon_turnover")

# ---- Fig 10: LSM-tree
P, CC = c.load_db(); P = P.reset_index(drop=True)
ab = json.load(open("2nd_run_of_improving/data/e21_abstracts.json")); P["abs"] = P.doi.fillna("").str.lower().str.replace("https://doi.org/", "").map(ab)
L = CC[CC.cited_title.fillna("").str.contains("log-structured merge", case=False) & CC.cited_year.between(1994, 1998)].drop_duplicates("citing_pid")
L = L.merge(P[["pid", "title", "abs", "year"]], left_on="citing_pid", right_on="pid"); print("LSM citing papers", len(L), "with abstract", L["abs"].notna().mean().round(2))
txt = (L.title.fillna("") + " " + L["abs"].fillna("")).str.lower()
themes = {"Flash / SSD": r"\bflash\b|\bssd|solid.state", "Key-value / NoSQL": r"key.value|nosql|rocksdb|leveldb|cassandra|hbase", "Write-heavy / ingestion": r"write.(heavy|intensive|optimi)|ingest|write amplification|compaction", "Persistent memory": r"persistent memory|\bnvm\b|non.volatile|optane|\bpmem\b", "Learned indexes": r"learned (index|model)|learned lsm|learning.based index|machine learning"}
L["per"] = pd.cut(L.year, [1989, 2012, 2017, 2021, 2025], labels=["to 2012", "2013-17", "2018-21", "2022-25"])
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1.1, 1]})
ax[0].bar(L.year.value_counts().sort_index().index, L.year.value_counts().sort_index().values, color=SY); ax[0].set_ylabel("Papers citing the LSM-tree paper"); ax[0].set_title("(a) Citing papers per year (any age of citation)", loc="left", fontsize=10.5)
for yv, t in [(2009, "flash/SSD\nindexing"), (2012, "bLSM"), (2018, "RocksDB")]: ax[0].annotate(t, (yv, L.year.value_counts().get(yv, 0)), xytext=(yv, L.year.value_counts().max() * .8), fontsize=8, ha="center", color=GR, arrowprops=dict(arrowstyle="-", color=GR, lw=.6))
cols = ["#2c7fb8", SY, "#555555", "#e08fb0", TH]; rows = []
for (nm, rx), co in zip(themes.items(), cols):
    s = L.assign(h=txt.str.contains(rx)).groupby("per", observed=True).h.mean() * 100; ax[1].plot(range(4), s.values, marker="o", color=co); ax[1].text(3.06, s.values[-1], nm, color=co, fontsize=8.5, va="center"); rows.append(dict(theme=nm, **s.round(1).to_dict()))
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(["to 2012", "2013-17", "2018-21", "2022-25"]); ax[1].set_xlim(-.2, 4.2); ax[1].set_ylabel("% of citing papers mentioning the theme"); ax[1].set_title("(b) What the citing papers are about (title + abstract keywords)", loc="left", fontsize=10.5)
pd.DataFrame(rows).to_csv(R + "e29_lsm_themes.csv", index=False)
fig.text(.01, -.03, "Keyword counts, not citation contexts: timing matches the flash and key-value era, but this is correlation. Abstracts exist for part of the citing papers.", fontsize=8); save(fig, "f_block10_lsm_tree")

# ---- Fig 11: Study 6 by venue
fl = pd.read_csv(R + "e23_s6_flagged_papers.csv"); P = P.merge(fl[["pid", "A"]], on="pid", how="left"); P["A"] = P.A.fillna(0)
P["t"] = P.title.str.lower(); P["ml"] = P.t.str.contains(r"\b(deep|neural|learn(ing|ed)?|transformer|bert|gpt|llm|language model|embedding|reinforcement|attention|representation)\b").astype(int); P["surv"] = P.t.str.contains(r"survey|tutorial|overview|state of the art|taxonomy|a review|literature").astype(int)
P["comm"] = P.venue.map(COMM); P["old100"] = P.old * 100
def gap(d, B=300):
    X = np.column_stack([d.A, d.ml, d.surv, np.log(d.n), pd.get_dummies(d.year, drop_first=True).astype(float).values, np.ones(len(d))]); y = d.old100.values
    est = np.linalg.lstsq(X, y, rcond=None)[0][0]; bs = []
    for _ in range(B):
        i = rng.integers(0, len(d), len(d)); bs.append(np.linalg.lstsq(X[i], y[i], rcond=None)[0][0])
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
gs = [("Systems venues", P[P.comm == "Systems"]), ("  of which VLDB", P[P.venue == "VLDB"]), ("Theory venues", P[P.comm == "Theory"]), ("Journals", P[P.comm == "Journals"])]
G = [(n, int(d.A.sum()), *gap(d)) for n, d in gs]; pd.DataFrame(G, columns=["group", "flagged", "gap", "lo", "hi"]).round(2).to_csv(R + "e29_s6_gap_by_group.csv", index=False)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1, 1.2, 1.1]})
order = ["VLDB", "SIGMOD", "ICDE", "EDBT", "VLDB Journal", "TODS", "PODS", "ICDT", "CIDR"]; cnt = P.groupby("venue").A.sum().reindex(order)
ax[0].barh(order[::-1], cnt.values[::-1], color=[{"Theory": TH, "Systems": SY, "Journals": JO}[COMM[v]] for v in order[::-1]]); ax[0].set_xlabel("Papers with experimental/benchmark words in the title"); ax[0].set_title("(a) Where they are", loc="left", fontsize=10.5)
for k, v in enumerate(order[::-1]): ax[0].text(cnt[v] + 2, k, int(cnt[v]), va="center", fontsize=8)
P["half"] = np.where(P.year < 2010, "before 2010", "2010-25")
for v, co in [("VLDB", "#555555"), ("EDBT", "#e08fb0"), ("TODS", JO), ("VLDB Journal", "#7fbf7b"), ("PODS", TH), ("ICDT", "#a77fd0")]:
    s = P[P.venue == v].groupby("half").A.mean().reindex(["before 2010", "2010-25"]) * 100; ax[1].plot([0, 1], s.values, marker="o", color=co); ax[1].text(1.04, s.values[1], v, color=co, fontsize=8.5, va="center")
ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["before 2010", "2010-25"]); ax[1].set_xlim(-.2, 1.5); ax[1].set_ylabel("% of papers flagged"); ax[1].set_title("(b) Growth is in systems and journals", loc="left", fontsize=10.5)
for k, (n, nf, e, lo, hi) in enumerate(G[::-1]): ax[2].errorbar(e, k, xerr=[[e - lo], [hi - e]], fmt="o", color=GR, capsize=3); ax[2].text(hi + .5, k, f"{e:+.1f}  (n={nf})", va="center", fontsize=8)
ax[2].set_yticks(range(len(G))); ax[2].set_yticklabels([g[0] for g in G[::-1]]); ax[2].axvline(0, color="k", lw=.8); ax[2].set_xlim(-12, 22); ax[2].set_xlabel("Difference in old share (points), 95% CI"); ax[2].set_title("(c) Do they cite older or younger work?", loc="left", fontsize=10.5)
fig.text(.01, -.03, "Title-keyword flag (about 83% correct, misses about half). Gap controls for year, list length, ML and survey titles. Theory has few flagged papers, so its interval is wide.", fontsize=8); save(fig, "f_block11_study6_by_venue")

# ---- Fig 13: counts by band
b = pd.read_csv(R + "e26_bands_comm_period.csv"); o = pd.read_csv(R + "e27_oa_only_bands_comm_period.csv").rename(columns={"per": "period"})
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
for a_, d, ttl in [(ax[0], b, "(a) All papers"), (ax[1], o, "(b) OpenAlex-sourced papers only (same source over time)")]:
    k = 0
    for cm in ["Theory", "Systems", "Journals"]:
        for pe in PL:
            r = d[(d.comm == cm) & (d.period == pe)].iloc[0]; bot = 0
            for fld, co in [("old", "#3b3b8f"), ("middle" if "middle" in r else "mid", "#9aa0c8"), ("recent", "#f0b35e")]:
                if fld not in r: continue
                a_.bar(k, r[fld], .8, bottom=bot, color=co); bot += r[fld]
            a_.text(k, bot + .8, f"{bot:.0f}", ha="center", fontsize=8); k += 1
        k += .6
    a_.set_xticks([i + (i // 4) * .6 for i in range(12)]); a_.set_xticklabels(["1990s", "2000s", "2010s", "2020-25"] * 3, fontsize=7.5); a_.set_title(ttl, loc="left", fontsize=10.5)
    for x, cm in [(1.5, "Theory"), (6.1, "Systems"), (10.7, "Journals")]: a_.text(x, -9, cm, ha="center", fontsize=10, fontweight="bold")
ax[0].set_ylabel("References per paper"); ax[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=x) for x in ["#3b3b8f", "#9aa0c8", "#f0b35e"]], labels=["old (10+ years)", "middle (3-9)", "recent (0-2)"], frameon=False, loc="upper left")
fig.suptitle("Old references per paper grow everywhere; systems also add younger references (all-source recent counts are inflated, see panel b)", x=.01, ha="left", fontsize=11.5); save(fig, "f_block13_counts_by_band")

# ---- Fig 14: within-author gap
w = pd.read_csv(R + "e26_within_author_gap.csv"); w = w[(w.measure == "maoc") & (w.scope != "all periods")]
pooled = {"1990-99": 6.27 - 5.50, "2000-09": 8.11 - 6.20, "2010-19": 10.85 - 8.11, "2020-25": 13.96 - 8.58}
fig, ax = plt.subplots(figsize=(7.5, 4.2)); x = np.arange(4)
ax.plot(x, [pooled[p] for p in PL], color=GR, marker="s", label="All theory vs all systems papers"); ax.errorbar(x, w.theory_minus_systems, yerr=[w.theory_minus_systems - w.lo, w.hi - w.theory_minus_systems], color=TH, marker="o", capsize=3, label="Same author, same period (966 authors)")
ax.set_xticks(x); ax.set_xticklabels(PL); ax.set_ylabel("Theory minus systems:\naverage age of references (years)"); ax.set_ylim(0, 6.2); ax.legend(frameon=False, loc="upper left")
ax.set_title("The same authors cite older work in theory venues, and the gap grows", fontsize=10.5, loc="left"); save(fig, "f_block14_within_author_gap")

# ---- Fig 15: closedness
k = pd.read_csv(R + "e27_closedness_known_venue.csv"); k["comm"] = k.venue.map(COMM); k = k[k.comm.isin(["Theory", "Systems"])]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for cm, tgt, nm, co, ls in [("Theory", "to_theory", "Theory venues citing theory venues", TH, "-"), ("Theory", "to_systems", "Theory venues citing systems venues", TH, "--"), ("Systems", "to_systems", "Systems venues citing systems venues", SY, "-"), ("Systems", "to_theory", "Systems venues citing theory venues", SY, "--")]:
    s = k[k.comm == cm].groupby("per").apply(lambda d: np.average(d[tgt], weights=d.refs_with_venue)) * 100; ax.plot(range(4), s.reindex(PL).values, color=co, ls=ls, marker="o"); ax.text(3.06, s.reindex(PL).values[-1], nm, color=co, fontsize=8, va="center")
ax.set_xticks(range(4)); ax.set_xticklabels(PL); ax.set_xlim(-.2, 5.6); ax.set_ylabel("% of references with a known venue"); ax.set_title("Theory venues read systems venues; systems venues almost never cite theory venues", fontsize=10.5, loc="left"); save(fig, "f_block15_closedness")

# ---- Fig 16: source artefact
s = pd.read_csv(R + "e27_sigmod_vldb_by_source_year.csv"); fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a_, fld, ttl in [(ax[0], "recent", "(a) Recent references (0-2 years) per paper"), (ax[1], "old", "(b) Old references (10+ years) per paper")]:
    for g, co in [("OpenAlex", "#2c7fb8"), ("GROBID/Crossref/other", "#d95f02")]:
        d = s[s.grp == g]; a_.plot(range(len(d)), d[fld], marker="o", color=co, label=g)
    a_.set_xticks(range(5)); a_.set_xticklabels(["2012-14", "2015-17", "2018-20", "2021-22", "2023-25"], fontsize=8.5); a_.set_title(ttl, loc="left", fontsize=10.5)
ax[0].set_ylabel("per paper (SIGMOD + VLDB)"); ax[0].legend(frameon=False)
fig.suptitle("Where the reference list comes from changes the recent count far more than the old count", x=.01, ha="left", fontsize=11.5); save(fig, "f_block16_source_effect")
print("done")
