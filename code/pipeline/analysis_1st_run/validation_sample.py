"""Stratified validation sample for hand-checking the reference lists (database venues).
Strata = venue (8) x era (1990s, 2000s, 2010s, 2020s) = 32 cells, 6 papers per cell = 192 papers. Within a cell the draw guarantees up to 2 papers per source
group (oa / grobid / crossref+s2t) before filling at random, so the weak sources are over-represented on purpose; weights (cell size / drawn) restore the population.
Sheet columns to fill by hand (open the paper, count the entries of its reference list):
  true_n_refs        number of entries in the paper's own reference list
  refs_checked_ok    of the 5 listed references, how many appear in the paper AND carry the right publication year in our table
Run `python 1st_run_of_improving/src/validation_sample.py` to draw; `--score` reads the filled sheet and writes results/validation_scores.csv."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "1st_run_of_improving/src")
import common as c

PER, SEED = 6, 20261029
rng = np.random.default_rng(SEED)
SHEET = c.OUT + "data/validation_sample.csv"


def draw():
    P, C = c.load_db(100)
    P["era"] = pd.cut(P.year, [1989, 1999, 2009, 2019, 2025], labels=["1990s", "2000s", "2010s", "2020s"]).astype(str)
    P["sgrp"] = P.source.map({"oa": "oa", "grobid": "grobid"}).fillna("crossref+s2t")
    out = []
    for (v, e), g in P.groupby(["venue", "era"]):
        take = []
        for s in ("oa", "grobid", "crossref+s2t"):
            gs = g[g.sgrp == s]
            take += list(rng.choice(gs.pid.values, min(2, len(gs)), replace=False))
        rest = g[~g.pid.isin(take)]
        take += list(rng.choice(rest.pid.values, min(PER - len(take), len(rest)), replace=False)) if len(take) < PER else []
        take = take[:PER]
        sel = g[g.pid.isin(take)].copy(); sel["cell_n"] = len(g); sel["drawn"] = len(sel); sel["weight"] = len(g) / len(sel)
        out.append(sel)
    S = pd.concat(out)
    Cg = C.groupby("citing_pid")
    chk = []
    for pid in S.pid:
        g = Cg.get_group(pid); g = g[g.cited_title.notna()]
        g = g.sample(min(5, len(g)), random_state=SEED) if len(g) else g
        chk.append("; ".join(f"[{int(r.cited_year)}] {str(r.cited_title)[:90]}" for r in g.itertuples()))
    S["check_refs"] = chk
    S["link"] = np.where(S.doi.notna(), "https://doi.org/" + S.doi.fillna(""), "")
    S = S.rename(columns={"n": "our_n_refs"})
    S["true_n_refs"] = ""; S["refs_checked_ok"] = ""
    cols = ["pid", "venue", "year", "era", "source", "title", "link", "our_n_refs", "check_refs", "cell_n", "drawn", "weight", "true_n_refs", "refs_checked_ok"]
    S[cols].sort_values(["venue", "year"]).to_csv(SHEET, index=False)
    print(len(S), "papers;", S.source.value_counts().to_dict(), S.venue.value_counts().to_dict())


def score():
    S = pd.read_csv(SHEET).dropna(subset=["true_n_refs"])
    S["ratio"] = S.our_n_refs / S.true_n_refs.astype(float); S["prec"] = S.refs_checked_ok.astype(float) / 5
    rows = []
    for key in ("source", "era", "venue"):
        for k, g in S.groupby(key):
            rows.append(dict(by=key, level=k, n=len(g), completeness=np.average(g.ratio, weights=g.weight), exact=(g.ratio.round(2) == 1).mean(), precision=np.average(g.prec, weights=g.weight)))
    pd.DataFrame(rows).to_csv(c.OUT + "results/validation_scores.csv", index=False); print(pd.DataFrame(rows).round(3))


if __name__ == "__main__":
    score() if "--score" in sys.argv else draw()
