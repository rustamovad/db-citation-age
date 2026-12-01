"""NLP rebuild, interim analysis with the sources available before the OpenAlex part is finished: GROBID (all sampled PDFs), Semantic Scholar live (by Anthology id),
Singh et al.'s 2022 S2 lists for the same papers (title + year match, <= 2021). Same rules as the DB pipeline (ref with a year, age 0..100, duplicates by title+year once, >= 5 refs).
Writes results/nlp_interim_yearly.csv, nlp_interim_coverage.csv, nlp_interim_paired.csv and figures/nlp_interim.png."""
import csv, json, re, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "1st_run_of_improving/src")
import common as c

N = c.OUT + "data/nlp/"
norm = lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip() if isinstance(t, str) else ""
S = pd.read_parquet(N + "sample.parquet")[["aid", "year", "title"]].rename(columns={"aid": "pid"}); yr = S.set_index("pid").year


def prep(r):
    r = r.dropna(subset=["cited_year"]).assign(citing_year=lambda d: d.citing_pid.map(yr))
    r = r.assign(aoc=(r.citing_year - r.cited_year).astype(int), t=r.cited_title.map(norm)).drop_duplicates(["citing_pid", "cited_id"])
    r = r[~((r.t != "") & r.duplicated(["citing_pid", "t", "cited_year"]))]
    return r[(r.aoc >= 0) & (r.aoc <= 100)]


g, s2l = prep(pd.read_parquet(N + "grobid_refs.parquet")), prep(pd.read_parquet(N + "s2_refs.parquet"))
csv.field_size_limit(10 ** 9)
p2r = {r[0]: r[1:] for r in csv.reader(open(c.D + "s2_paper_keys_for_references.csv"))}
det = json.load(open(c.D + "s2_paper_keys_to_paper_details.json"))
byt = {(norm(v.get("title")), int(v["year"])): k for k, v in det.items() if v.get("acl") and v.get("year") not in (None, "None", "")}
rows = []
for r in S[S.year <= 2021].itertuples():
    k = byt.get((norm(r.title), r.year))
    for ref in (p2r.get(k, []) if k else []):
        d = det.get(ref)
        if d and d.get("year") not in (None, "None", ""):
            rows.append(dict(citing_pid=r.pid, cited_id=ref, cited_year=int(d["year"]), cited_title=d.get("title")))
sing = prep(pd.DataFrame(rows))
V = {"GROBID (open PDFs)": g, "Semantic Scholar, live 2026": s2l, "Singh et al. S2 (2022 pull)": sing}


def per_paper(r, cap=100):
    r = r[r.aoc <= cap]; gg = r.groupby("citing_pid")
    d = pd.DataFrame({"n": gg.size(), "maoc": gg.aoc.mean(), "old": gg.aoc.apply(lambda a: (a >= 10).mean())}); d = d[d.n >= 5]; d["year"] = d.index.map(yr); return d


out = []
for cap in (100, 30):
    for name, r in V.items():
        for y, x in per_paper(r, cap).groupby("year"):
            out.append(dict(variant=name, cap=cap, year=y, papers=len(x), maoc=x.maoc.mean(), old=x.old.mean(), refs_per_paper=x.n.mean()))
T = pd.DataFrame(out); T.to_csv(c.OUT + "results/nlp_interim_yearly.csv", index=False)
cov = pd.DataFrame({"sampled": S.groupby("year").size()})
for name, r in V.items():
    cov[name + ": papers usable"] = per_paper(r).groupby("year").size()
cov.fillna(0).astype(int).to_csv(c.OUT + "results/nlp_interim_coverage.csv")
pp = {k: per_paper(r) for k, r in V.items()}
pair = []
for a, b in (("GROBID (open PDFs)", "Semantic Scholar, live 2026"), ("GROBID (open PDFs)", "Singh et al. S2 (2022 pull)"), ("Semantic Scholar, live 2026", "Singh et al. S2 (2022 pull)")):
    j = pp[a].join(pp[b], lsuffix="_a", rsuffix="_b", how="inner"); d = j.maoc_a - j.maoc_b
    pair.append(dict(a=a, b=b, papers=len(j), mean_diff_a_minus_b=d.mean(), ci95=1.96 * d.std() / np.sqrt(len(j)), corr=j.maoc_a.corr(j.maoc_b)))
pd.DataFrame(pair).to_csv(c.OUT + "results/nlp_interim_paired.csv", index=False)
pd.set_option("display.width", 200)
print(pd.DataFrame(pair).round(3).to_string(index=False))
w = T[T.cap == 100].pivot(index="year", columns="variant", values="maoc"); print(w.loc[[2000, 2005, 2010, 2014, 2016, 2018, 2020, 2021, 2022, 2023, 2024, 2025]].round(2).to_string())
DBy = pd.read_csv("results/q2_db_yearly.csv"); fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.plot(DBy.year, DBy.maoc, color="#1f77b4", lw=2.2, label="databases (full set, OpenAlex + repairs)")
for (name, col), ls in zip((("GROBID (open PDFs)", "#2ca02c"), ("Semantic Scholar, live 2026", "#7b3294"), ("Singh et al. S2 (2022 pull)", "#d95f02")), ("-", "-", "--")):
    d = T[(T.variant == name) & (T.cap == 100)]; ax.plot(d.year, d.maoc, color=col, ls=ls, lw=1.6, label="NLP sample: " + name)
ax.set_xlabel("Citing year"); ax.set_ylabel("Mean age of references (years)"); ax.legend(fontsize=7.5, frameon=False); ax.spines[["top", "right"]].set_visible(False)
ax.set_title("NLP rebuilt from independent sources (~300 papers per year)"); fig.tight_layout(); fig.savefig(c.OUT + "figures/nlp_interim.png", dpi=160)
