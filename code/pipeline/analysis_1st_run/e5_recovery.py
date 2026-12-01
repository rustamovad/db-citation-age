"""E5: recovery simulation for the ageing rate lambda (E4 estimator).
Generate reference ages from a KNOWN decay and a KNOWN supply, run the E4 estimator with a possibly WRONG supply, and report bias.
Generative model for citing year y: P(age = a) proportional to S_true(y-a) * exp(-lam_y * a), a = 0..AMAX; N_y references (real counts per year).
Estimator (identical to E4): Poisson fit with log-supply offset -> lam_hat (closed-form score equation).
Experiments
  S1  3x3 grid: truth supply in {own field, CS, all} x analyst supply in {own field, CS, all}; constant lam = 0.06; mean bias and RMSE.
  S2  exponential misspecification: analyst supply = truth * exp(delta * t); analytic result lam_hat = lam - delta, checked.
  S3  gap recovery: lam_NLP(y) and lam_DB(y) follow the E4 estimates (own-field supply); analyst uses CS supply for BOTH, and for ONE field only;
      reports bias of the gap lam_NLP - lam_DB and whether the 2018-2021 rise is recovered.
  S4  false positives / power for the change after 2017: constant lam (no change) vs lam doubling from 2018; share of replications in which the
      estimated slope change is called significant (bootstrap-free: z from OLS on yearly lam_hat with known sampling SD from the replications).
Output: results/e5_recovery_*.csv, results/e5_summary.json"""
import json, sys
import numpy as np, pandas as pd
from scipy.optimize import brentq

sys.path.insert(0, "1st_run_of_improving/src")
import common as c

rng = np.random.default_rng(20261029)
R = 300
AMAX = 15
YEARS = np.arange(2005, 2022)
sup = json.load(open(c.OUT + "data/openalex_supply.json"))
S = {k: {int(y): float(v) for y, v in d.items()} for k, d in sup.items()}
P, C = c.load_db(30); A, ab, nall = c.load_acl(30)
dbl = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key").merge(pd.read_parquet("data/clean/dblp_tracks.parquet"), on="dblp_key", how="left")
dbl = dbl[(dbl.track.fillna("main") == "main")]
FIELD = {"DB": dbl.groupby("year").size().to_dict(), "ACL": nall.to_dict()}
# real numbers of references (age <= AMAX) per citing year
NREF = {"DB": C[C.aoc <= AMAX].merge(P[["pid", "year"]], left_on="citing_pid", right_on="pid").groupby("year").size(),
        "ACL": pd.Series(pd.concat([A.set_index("pid").year, pd.Series({p: int((v <= AMAX).sum()) for p, v in ab.items()}, name="k")], axis=1).dropna().groupby("year").k.sum())}


def supply(kind, fld):
    d = FIELD[fld] if kind == "field" else S[kind]
    return lambda yy: float(d.get(yy, 0)) or 1.0


def lam_hat(n, s):
    """MLE of lam in n_a ~ Poisson(k * s_a * exp(-lam a)): score  sum a n_a = N * sum a w_a / sum w_a, w_a = s_a e^{-lam a}."""
    a = np.arange(len(n)); N = n.sum(); target = (a * n).sum() / N
    f = lambda l: (a * s * np.exp(-l * a)).sum() / (s * np.exp(-l * a)).sum() - target
    try:
        return brentq(f, -1.0, 1.5)
    except ValueError:
        return np.nan


def simulate(y, lam, s_true, n_ref):
    a = np.arange(AMAX + 1); w = np.array([s_true(y - k) for k in a]) * np.exp(-lam * a)
    return rng.multinomial(int(n_ref), w / w.sum()).astype(float)


def est(counts, y, s_an):
    a = np.arange(AMAX + 1)
    return lam_hat(counts, np.array([s_an(y - k) for k in a]))


rows = []
# S1: grid
LAM = 0.06
for fld in ("DB", "ACL"):
    for tk in ("field", "cs", "all"):
        for ak in ("field", "cs", "all"):
            err = []
            for y in YEARS:
                n = NREF[fld].get(y, 0)
                if n < 200: continue
                for _ in range(R):
                    err.append(est(simulate(y, LAM, supply(tk, fld), n), y, supply(ak, fld)) - LAM)
            err = np.array(err)
            rows.append(dict(exp="S1", field=fld, truth=tk, analyst=ak, lam_true=LAM, bias=np.nanmean(err), sd=np.nanstd(err), rmse=np.sqrt(np.nanmean(err ** 2))))
S1 = pd.DataFrame(rows); S1.to_csv(c.OUT + "results/e5_recovery_s1_grid.csv", index=False)

# S2: exponential misspecification
rows = []
for delta in (-0.04, -0.02, 0.0, 0.02, 0.04):
    for fld in ("DB", "ACL"):
        err = []
        for y in YEARS:
            n = NREF[fld].get(y, 0)
            for _ in range(R):
                st = supply("cs", fld)
                sa = lambda yy, st=st: st(yy) * np.exp(delta * (yy - 2000))
                err.append(est(simulate(y, LAM, st, n), y, sa) - LAM)
        rows.append(dict(exp="S2", field=fld, delta=delta, bias=np.nanmean(err), predicted=-delta, sd=np.nanstd(err)))
S2 = pd.DataFrame(rows); S2.to_csv(c.OUT + "results/e5_recovery_s2_exp.csv", index=False)

# S3: gap recovery. Truth = own-field supply, lam path = E4 own-field estimates (smoothed by interpolation)
E4_all = pd.read_csv(c.OUT + "results/e4_growth_normalised.csv"); E4 = E4_all[E4_all.supply == "field"]
path = {f: np.interp(YEARS, E4[E4.field == f].year, E4[E4.field == f].lam) for f in ("DB", "ACL")}
rows = []
for scen, (a_db, a_acl) in {"correct": ("field", "field"), "CS both": ("cs", "cs"), "all both": ("all", "all"), "CS for NLP only": ("field", "cs"), "CS for DB only": ("cs", "field")}.items():
    res = {f: np.full((R, len(YEARS)), np.nan) for f in ("DB", "ACL")}
    for i, y in enumerate(YEARS):
        for fld, ak in (("DB", a_db), ("ACL", a_acl)):
            n = NREF[fld].get(y, 0)
            if n < 200: continue
            for r in range(R):
                res[fld][r, i] = est(simulate(y, path[fld][i], supply("field", fld), n), y, supply(ak, fld))
    gap = res["ACL"] - res["DB"]; gap_true = path["ACL"] - path["DB"]
    rise = lambda m: np.nanmean(m[:, YEARS >= 2019], axis=1) - np.nanmean(m[:, (YEARS >= 2013) & (YEARS <= 2016)], axis=1)
    rows.append(dict(exp="S3", scenario=scen, gap_bias_2021=np.nanmean(gap[:, -1]) - gap_true[-1], gap_bias_mean=np.nanmean(gap - gap_true),
                     rise_ACL_true=np.mean(path["ACL"][YEARS >= 2019]) - np.mean(path["ACL"][(YEARS >= 2013) & (YEARS <= 2016)]),
                     rise_ACL_est=np.nanmean(rise(res["ACL"])), rise_ACL_sd=np.nanstd(rise(res["ACL"])),
                     rise_DB_true=np.mean(path["DB"][YEARS >= 2019]) - np.mean(path["DB"][(YEARS >= 2013) & (YEARS <= 2016)]), rise_DB_est=np.nanmean(rise(res["DB"]))))
S3 = pd.DataFrame(rows); S3.to_csv(c.OUT + "results/e5_recovery_s3_gap.csv", index=False)

# S4: false positives and power for a slope change after 2017 (analyst uses CS supply, truth own-field)
rows = []
post = np.where(YEARS >= 2018, YEARS - 2017, 0).astype(float)
X = np.column_stack([np.ones(len(YEARS)), YEARS - 2005, post])
for scen, p in {"no change (lam=0.06)": np.full(len(YEARS), 0.06), "rise: lam doubles by 2021": 0.06 + 0.06 * np.clip(YEARS - 2017, 0, 4) / 4,
                "DB-like (small rise)": 0.06 + 0.01 * np.clip(YEARS - 2017, 0, 4) / 4}.items():
    z = []; est_c = []
    for r in range(R):
        ls = np.array([est(simulate(y, p[i], supply("field", "ACL"), NREF["ACL"].get(y, 0)), y, supply("cs", "ACL")) for i, y in enumerate(YEARS)])
        beta, res_, *_ = np.linalg.lstsq(X, ls, rcond=None)
        s2 = ((ls - X @ beta) ** 2).sum() / (len(YEARS) - 3); cov = s2 * np.linalg.inv(X.T @ X)
        est_c.append(beta[2]); z.append(abs(beta[2] / np.sqrt(cov[2, 2])))
    rows.append(dict(exp="S4", scenario=scen, true_change=float(np.polyfit(YEARS[YEARS >= 2017], p[YEARS >= 2017], 1)[0] if p.max() > p.min() else 0), est_change_mean=np.mean(est_c), reject_5pct=float(np.mean(np.array(z) > 2.145))))
S4 = pd.DataFrame(rows); S4.to_csv(c.OUT + "results/e5_recovery_s4_power.csv", index=False)

# S5: observed post-2017 slope change of lam (E4, per supply) next to the misspecification band from S4
rows = []
for sname in ("field", "cs", "all"):
    for f in ("ACL", "DB"):
        e = E4_all[(E4_all.supply == sname) & (E4_all.field == f)].set_index("year").lam.reindex(YEARS)
        if e.isna().any(): e = e.interpolate(limit_direction="both")
        beta = np.linalg.lstsq(X, e.values, rcond=None)[0]
        rows.append(dict(exp="S5", supply=sname, field=f, obs_slope_change_per_year=beta[2]))
S5 = pd.DataFrame(rows); S5["spurious_band_no_change"] = float(S4.est_change_mean.iloc[0]); S5.to_csv(c.OUT + "results/e5_recovery_s5_observed.csv", index=False)
pd.set_option("display.width", 200)
print(S5.round(4).to_string(index=False))
print(S1.round(4).to_string(index=False)); print(S2.round(4).to_string(index=False)); print(S3.round(4).to_string(index=False)); print(S4.round(4).to_string(index=False))
json.dump(dict(R=R, AMAX=AMAX, years=[int(YEARS[0]), int(YEARS[-1])]), open(c.OUT + "results/e5_summary.json", "w"))
