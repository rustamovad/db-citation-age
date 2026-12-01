"""E15 (v2): paper-level uncertainty for the concentration metrics of e12/e17. Point estimate: mean over 200 draws of N pairs from the observed old pairs.
Standard error: delete-d jackknife by subsampling citing papers (80% of papers without replacement, pairs drawn at 0.8*N, 300 rounds); SE = sqrt(m/(n-m)) * SD = 2 * SD.
(The first version resampled papers with replacement; duplicated papers inflate concentration, so that version was biased for small groups and is replaced.)
Intervals = point +- 1.96 SE; differences use independent-sample SEs."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "2nd_run_of_improving/src"); import common as c
OUT = c.OUT + "results/"; rng = np.random.default_rng(15)
O = pd.read_parquet("2nd_run_of_improving/data/e18_pairs.parquet"); O["wid"] = pd.factorize(O.wk)[0]
O["comm"] = O.venue.map({"PODS": "Theory", "ICDT": "Theory", "SIGMOD": "Systems", "VLDB": "Systems", "ICDE": "Systems", "EDBT": "Systems", "CIDR": "Systems", "TODS": "Journals", "VLDB Journal": "Journals"})
NS = {"All": 8000, "Theory": 1700, "Systems": 1700, "Journals": 1700}


def stat(w, N):
    s = w[rng.choice(len(w), N, replace=False)]; b = np.bincount(s); cnt = np.sort(b[b > 0])[::-1]; return cnt[:100].sum() / N, 1000 * len(cnt) / N


def est(d, N, B=300, frac=.8):
    w = d.wid.values; pt = np.mean([stat(w, N) for _ in range(200)], axis=0)
    g = [x.wid.values for _, x in d.groupby("citing_pid")]; n = len(g); m = int(frac * n); sub = []
    for _ in range(B):
        ws = np.concatenate([g[i] for i in rng.choice(n, m, replace=False)]); sub.append(stat(ws, int(frac * N)))
    sd = np.std(np.array(sub), axis=0, ddof=1); return pt, np.sqrt(frac / (1 - frac)) * sd


res, E = [], {}
for grp, N in NS.items():
    for per in ["1990-99", "2000-09", "2010-19", "2020-25"]:
        d = O[(O.period == per) & ((O.comm == grp) if grp != "All" else True)]; pt, se = est(d, N); E[(grp, per)] = (pt, se)
        res.append(dict(group=grp, period=per, N=N, papers=d.citing_pid.nunique(), top100=pt[0], top100_lo=pt[0] - 1.96 * se[0], top100_hi=pt[0] + 1.96 * se[0], distinct=pt[1], distinct_lo=pt[1] - 1.96 * se[1], distinct_hi=pt[1] + 1.96 * se[1]))
R = pd.DataFrame(res); R.to_csv(OUT + "e15_ci_paper_bootstrap.csv", index=False); print(R.round(3).to_string(index=False))
rows = []
def contrast(lab, a, b):
    (pa, sa), (pb, sb) = E[a], E[b]; d = pa[0] - pb[0]; se = np.sqrt(sa[0] ** 2 + sb[0] ** 2); rows.append(dict(contrast=lab, est=100 * d, lo=100 * (d - 1.96 * se), hi=100 * (d + 1.96 * se)))
for g in NS: contrast(f"{g}: top-100 share 1990-99 minus 2020-25 (points)", (g, "1990-99"), (g, "2020-25"))
for p in ["1990-99", "2000-09", "2010-19", "2020-25"]: contrast(f"{p}: top-100 share theory minus systems (points)", ("Theory", p), ("Systems", p))
D = pd.DataFrame(rows); D.to_csv(OUT + "e15_ci_contrasts.csv", index=False); print(D.round(2).to_string(index=False))
# experimental/benchmark vs other papers (study 6)
P, _ = c.load_db(); t = P.title.fillna("").str.lower()
EAB = r"benchmark|experimental (?:evaluation|study|analysis|comparison|survey)|empirical (?:evaluation|study|analysis|comparison)|comparative|comparison of|reproducib|revisit|an evaluation|evaluating|experiments? (?:and|&|,) analys|in-depth|critical (?:look|evaluation)|how (?:good|well)|a (?:closer|second) look|lessons"
fl = pd.Series(t.str.contains(EAB).values, index=P.pid.values); O["eab"] = O.citing_pid.map(fl); rows = []
for per in ["2010-19", "2020-25"]:
    d = O[O.period == per]; (pa, sa), (pb, sb) = est(d[d.eab == True], 1200), est(d[d.eab == False], 1200); df = pa[0] - pb[0]; se = np.sqrt(sa[0] ** 2 + sb[0] ** 2)
    rows.append(dict(period=per, flagged_top100=pa[0], other_top100=pb[0], diff_points=100 * df, lo=100 * (df - 1.96 * se), hi=100 * (df + 1.96 * se)))
S6 = pd.DataFrame(rows); S6.to_csv(OUT + "e20_s6_concentration_ci.csv", index=False); print(S6.round(3).to_string(index=False))
