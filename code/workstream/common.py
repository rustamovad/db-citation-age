"""Shared helpers for the data workstream (2026-11-30).

Everything in data_workstream/ is read-only with respect to the project: nothing here writes to data/clean or to any
existing results folder. Outputs go to data_workstream/outputs/<topic>/.

The FINAL DATASET is defined in exactly one place, `load_final()`, using the same rules as
2nd_run_of_improving/src/common.py::load_db (which produced every number in the paper):
  papers.parquet            (24,902 papers of all tracks that have >= 5 dated references after cleaning)
  citations_recovered.parquet (752,719 reference rows of those papers; adds recovered venue columns)
  filter: reference age in [0, 100] and a cited year; paper has >= 5 such references; 1990 <= year <= 2025; DBLP track == 'main'
  -> 21,781 papers, 686,072 reference rows (checked by assert below).

Run scripts from anywhere; paths are resolved from this file.
"""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WS = HERE.parent                                   # data_workstream/
ROOT = WS.parent.parent                            # CitationAmnesia/ (project root, holds data/, src/, 2nd_run_of_improving/)
CLEAN = ROOT / "data" / "clean"
RAW = ROOT / "data" / "raw"
R2 = ROOT / "2nd_run_of_improving"
OUT = WS / "outputs"

YMIN, YMAX = 1990, 2025
EXPECT_PAPERS, EXPECT_REFS = 21781, 686072
NINE = ["SIGMOD", "VLDB", "ICDE", "EDBT", "CIDR", "PODS", "ICDT", "TODS", "VLDB Journal"]
PERIODS = [(1990, 1999), (2000, 2009), (2010, 2019), (2020, 2025)]
PERIOD_LABELS = ["1990-99", "2000-09", "2010-19", "2020-25"]
# community groups as in the paper text: systems = SIGMOD VLDB ICDE EDBT; theory and journals = ICDT PODS TODS VLDB Journal; CIDR separate
COMMUNITY = {"SIGMOD": "systems", "VLDB": "systems", "ICDE": "systems", "EDBT": "systems",
             "CIDR": "CIDR", "PODS": "theory+journals", "ICDT": "theory+journals", "TODS": "theory+journals", "VLDB Journal": "theory+journals"}


def period_of(y):
    return pd.cut(y, [1989, 1999, 2009, 2019, 2025], labels=PERIOD_LABELS)


def load_final(max_age=100):
    """Return (P, C): final papers and final reference rows."""
    P = pd.read_parquet(CLEAN / "papers.parquet")
    C = pd.read_parquet(CLEAN / "citations_recovered.parquet")
    C["cited_venue_orig"] = C.cited_venue
    C["cited_venue"] = C.cited_venue_best
    C = C[C.aoc.between(0, max_age) & C.cited_year.notna()].copy()
    C["old"] = C.aoc >= 10
    g = C.groupby("citing_pid")
    pp = pd.DataFrame({"n": g.size(), "maoc": g.aoc.mean(), "old": g.old.mean()})
    P = P.merge(pp, left_on="pid", right_index=True)
    P = P[(P.n >= 5) & P.year.between(YMIN, YMAX) & (P.track == "main")].copy()
    C = C[C.citing_pid.isin(P.pid)].copy()
    assert len(P) == EXPECT_PAPERS and len(C) == EXPECT_REFS, (len(P), len(C))
    P["period"] = period_of(P.year)
    P["community"] = P.venue.map(COMMUNITY)
    C = C.merge(P[["pid", "venue", "year", "period", "community"]].rename(columns={"pid": "citing_pid", "venue": "citing_venue", "year": "cy"}), on="citing_pid")
    return P, C


def load_dblp(main_only=False):
    D = pd.read_parquet(CLEAN / "dblp_papers.parquet").drop_duplicates("dblp_key")
    T = pd.read_parquet(CLEAN / "dblp_tracks.parquet").drop_duplicates("dblp_key")
    D = D.merge(T, on="dblp_key", how="left")
    D["track"] = D.track.fillna("main")
    D["period"] = period_of(D.year)
    return D[D.track == "main"].copy() if main_only else D


def pct(a, b, nd=1):
    return round(100.0 * a / b, nd) if b else float("nan")


def md_table(df, floatfmt="{:,.2f}"):
    """Minimal markdown table writer (no tabulate dependency)."""
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{v:,}")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)
