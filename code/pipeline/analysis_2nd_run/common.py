"""Shared loader for the improvement run. Rebuilds the same samples as src/analysis.py (main-track papers of 8 venues; Singh et al.'s ACL data)
with the same rules, so every number here is comparable with reports/PROJECT_REPORT.md. Run scripts from the project root:
    python 2nd_run_of_improving/src/<script>.py"""
import csv, json, os
import numpy as np, pandas as pd

OUT = "2nd_run_of_improving/"
YMIN, YMAX = 1990, 2025
D = "external/CitationalAmnesia/dataset/"
ML_TITLE = None  # set by ml_flag()


def load_db(max_age=100):
    P = pd.read_parquet("data/clean/papers.parquet")
    if os.environ.get("CITE_ORIG") == "1" or not os.path.exists("data/clean/citations_recovered.parquet"):   # CITE_ORIG=1 reproduces the numbers before the venue recovery (E30)
        C = pd.read_parquet("data/clean/citations.parquet")
    else:
        C = pd.read_parquet("data/clean/citations_recovered.parquet"); C["cited_venue_orig"] = C.cited_venue; C["cited_venue"] = C.cited_venue_best
    C = C[C.aoc.between(0, max_age) & C.cited_year.notna()].copy()
    C["old"] = C.aoc >= 10
    g = C.groupby("citing_pid")
    pp = pd.DataFrame({"n": g.size(), "maoc": g.aoc.mean(), "old": g.old.mean()})
    P = P.merge(pp, left_on="pid", right_index=True)
    P = P[(P.n >= 5) & P.year.between(YMIN, YMAX) & (P.track == "main")].copy()
    C = C[C.citing_pid.isin(P.pid)]
    return P, C


def load_acl(max_age=100):
    csv.field_size_limit(10 ** 9)
    p2r = {r[0]: r[1:] for r in csv.reader(open(D + "s2_paper_keys_for_references.csv"))}
    det = json.load(open(D + "s2_paper_keys_to_paper_details.json"))
    yr = {k: int(v["year"]) for k, v in det.items() if v.get("year") not in (None, "None", "")}
    rows, ages_by = [], {}
    for pid, refs in p2r.items():
        if pid not in yr or not (YMIN <= yr[pid] <= YMAX):
            continue
        ages = np.array([yr[pid] - yr[r] for r in refs if r in yr])
        ages = ages[(ages >= 0) & (ages <= max_age)]
        if len(ages) >= 5:
            rows.append(dict(pid=pid, year=yr[pid], n=len(ages), maoc=ages.mean(), old=(ages >= 10).mean()))
            ages_by[pid] = ages
    n_all = pd.Series({y: sum(1 for p in p2r if yr.get(p) == y) for y in range(YMIN, 2022)}, name="all_citing")
    return pd.DataFrame(rows), ages_by, n_all


def lam_hat(n, s):
    """Poisson-with-offset MLE of the ageing rate: n_a ~ Poisson(k * s_a * exp(-lam * a)); closed-form score equation solved by bisection."""
    from scipy.optimize import brentq
    a = np.arange(len(n)); target = (a * n).sum() / n.sum()
    f = lambda l: (a * s * np.exp(-l * a)).sum() / (s * np.exp(-l * a)).sum() - target
    try:
        return brentq(f, -1.0, 1.5)
    except ValueError:
        return np.nan
