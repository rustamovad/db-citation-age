"""S04b: compare the recovered reference list of each sampled paper with the reference section of its PDF (task 2).

For each paper in outputs/validation/validation_sample.csv:
  1. extract the PDF reference section with pdfrefs.py (independent of GROBID/OpenAlex/Crossref); entries get a year only when exactly one year is present;
  2. COMPLETENESS : n_ours / n_pdf, and the YEAR-MULTISET overlap: sum_y min(#pdf entries of year y, #our refs of year y) / #pdf entries with a year;
                    pdf entries 'in excess' of ours for a year y are the (probable) MISSING references, ours in excess are probable EXTRA references;
  3. CORRECTNESS  : our titles (>= 15 chars) located in the PDF text (support share = precision proxy); year agreement for titled refs matched to a PDF entry;
  4. BIAS         : age (citing year - cited year) of missing vs matched references; paper-level difference in mAoC (ours - PDF) and its bootstrap interval.
All of this rests on the extractor, whose accuracy is measured against the LLM-read counts of the earlier pre-screen (extractor_calibration_prescreen300.csv):
numbered lists (bracket_num) count correctly in about 60-70% of papers and UNDER-count otherwise, so recall estimates are, if anything, optimistic.
Primary analysis set = 'reliable': heading found, numbered segmentation, >= 8 entries.
"""
import sys, os, re, json
import numpy as np, pandas as pd
from rapidfuzz import fuzz, process
sys.path.insert(0, os.path.dirname(__file__))
import common as c, pdfrefs

OUTD = c.OUT / "validation"
S = pd.read_csv(OUTD / "validation_sample.csv")
P, C = c.load_final()
norm = lambda t: re.sub(r"[^a-z0-9]+", " ", str(t).lower()).strip()
rng = np.random.default_rng(5)
rows, miss_rows = [], []
for r in S.itertuples():
    if not os.path.exists(r.pdf_path): continue
    x = pdfrefs.extract(r.pdf_path, int(r.year))
    ent = x["entries"]; sec_norm = norm(x["section_text"])
    ours = C[C.citing_pid == r.pid]
    yrs_pdf = pd.Series([e["year"] for e in ent if e["year"] is not None], dtype=float)
    cnt_pdf = yrs_pdf.value_counts(); cnt_our = ours.cited_year.astype(int).value_counts()
    all_y = set(cnt_pdf.index.astype(int)) | set(cnt_our.index.astype(int))
    ov = sum(min(int(cnt_pdf.get(y, 0)), int(cnt_our.get(y, 0))) for y in all_y)
    for y in all_y:
        ex = int(cnt_pdf.get(y, 0)) - int(cnt_our.get(y, 0))
        if ex > 0: miss_rows += [dict(pid=r.pid, kind="missing", year=y, age=int(r.year) - y)] * ex
        elif ex < 0: miss_rows += [dict(pid=r.pid, kind="extra", year=y, age=int(r.year) - y)] * (-ex)
    # titles of ours supported by the PDF text, and year agreement for matched titled refs
    t = ours[ours.cited_title.astype(str).str.len() >= 15]
    sup, yagree, yerr, ysig = [], [], [], []
    ent_norm = [norm(e["text"]) for e in ent]
    for tt, yy in zip(t.cited_title, t.cited_year):
        nt = norm(tt)[:120]
        if len(nt) < 12: continue
        sup.append(fuzz.partial_ratio(nt, sec_norm) >= 88 if sec_norm else False)
        if ent_norm:
            m = process.extractOne(nt, ent_norm, scorer=fuzz.partial_ratio, score_cutoff=88)
            if m is not None:
                ey = ent[m[2]]["year"]
                if ey is not None: yagree.append(int(ey) == int(yy)); yerr.append(abs(int(ey) - int(yy))); ysig.append(int(yy) - int(ey))
    ages_pdf = (int(r.year) - yrs_pdf).values
    rows.append(dict(pid=r.pid, venue=r.venue, year=int(r.year), period=r.period, community=r.community, source=r.source, subframe=r.subframe,
                     found=x["found"], seg_method=x["seg_method"], n_pdf=x["n_entries"], n_pdf_year=len(yrs_pdf), n_ours=len(ours),
                     count_ratio=len(ours) / x["n_entries"] if x["n_entries"] else np.nan, year_overlap=ov, recall_year=ov / len(yrs_pdf) if len(yrs_pdf) else np.nan,
                     extra_year=len(ours) - ov, titled_ours=len(sup), supported_share=np.mean(sup) if sup else np.nan, year_agree_n=len(yagree), year_agree=np.mean(yagree) if yagree else np.nan, year_abs_err=np.mean(yerr) if yerr else np.nan, year_signed_err=np.mean(ysig) if ysig else np.nan, year_n_pairs=len(yerr), year_sum_abs=float(np.sum(yerr)) if yerr else 0.0, year_sum_signed=float(np.sum(ysig)) if ysig else 0.0, year_n_exact=int(np.sum(yagree)) if yagree else 0,
                     maoc_ours=ours.aoc.mean(), maoc_pdf=ages_pdf.mean() if len(ages_pdf) else np.nan, old_ours=(ours.aoc >= 10).mean(), old_pdf=(ages_pdf >= 10).mean() if len(ages_pdf) else np.nan))
R = pd.DataFrame(rows)
R["reliable"] = R.found & R.seg_method.isin(["bracket_num", "dot_num"]) & (R.n_pdf >= 8)
R["d_maoc"] = R.maoc_ours - R.maoc_pdf; R["d_old_pp"] = 100 * (R.old_ours - R.old_pdf)
R.to_csv(OUTD / "pdf_audit_by_paper.csv", index=False)
M = pd.DataFrame(miss_rows); M.to_csv(OUTD / "pdf_audit_excess_entries.csv", index=False)
print(len(R), "papers audited;", int(R.reliable.sum()), "reliable"); print(R.seg_method.value_counts().to_dict())

def boot(x, f=np.mean, B=2000):
    x = np.asarray([v for v in x if v == v]);
    if len(x) < 3: return (np.nan, np.nan)
    bs = [f(rng.choice(x, len(x))) for _ in range(B)]; return (np.percentile(bs, 2.5), np.percentile(bs, 97.5))
def summ(d):
    lo, hi = boot(d.recall_year)
    return pd.Series(dict(papers=len(d), recall_year_mean=d.recall_year.mean(), recall_year_ci_lo=lo, recall_year_ci_hi=hi, recall_year_median=d.recall_year.median(), share_recall_ge90=(d.recall_year >= 0.9).mean(),
                          count_ratio_median=d.count_ratio.median(), supported_share_mean=d.supported_share.mean(), year_agree_mean=d.year_agree.mean(), d_maoc_mean=d.d_maoc.mean(), d_maoc_lo=boot(d.d_maoc)[0], d_maoc_hi=boot(d.d_maoc)[1], d_old_pp_mean=d.d_old_pp.mean()))
Rr = R[R.reliable]
out = {}
for name, keys in (("by_source", ["source"]), ("by_period", ["period"]), ("by_community", ["community"]), ("by_source_period", ["source", "period"]), ("by_venue", ["venue"]), ("by_subframe", ["subframe"]), ("overall", None)):
    for lab, d in (("reliable", Rr), ("all", R)):
        t = d.groupby(keys, observed=True).apply(summ, include_groups=False) if keys else summ(d).to_frame().T
        t.to_csv(OUTD / f"pdf_audit_{name}_{lab}.csv"); out[(name, lab)] = t
print(out[("by_source", "reliable")].round(3).to_string()); print(out[("by_period", "reliable")].round(3).to_string()); print(out[("by_community", "reliable")].round(3).to_string()); print(out[("overall", "reliable")].round(3).to_string())

# ---------------- age bias of the missing references
Mr = M[M.pid.isin(Rr.pid)]
def band(a): return "0-2" if a <= 2 else "3-9" if a <= 9 else "10-19" if a <= 19 else "20+"
rowsb = []
for kind, d in Mr.groupby("kind"):
    sh = d.age.map(band).value_counts(normalize=True)
    rowsb.append(dict(kind=kind, n=len(d), mean_age=d.age.mean(), old_share=(d.age >= 10).mean(), recent_share=(d.age <= 2).mean(), **{f"band_{b}": sh.get(b, 0) for b in ["0-2", "3-9", "10-19", "20+"]}))
# baseline: ages of the references we hold in the audited papers
ours_ages = C[C.citing_pid.isin(Rr.pid)].aoc
rowsb.append(dict(kind="ours (all kept refs)", n=len(ours_ages), mean_age=ours_ages.mean(), old_share=(ours_ages >= 10).mean(), recent_share=(ours_ages <= 2).mean(), **{f"band_{b}": (ours_ages.map(band) == b).mean() for b in ["0-2", "3-9", "10-19", "20+"]}))
BIAS = pd.DataFrame(rowsb); BIAS.to_csv(OUTD / "pdf_audit_age_of_missing.csv", index=False); print(BIAS.round(3).to_string())
# paper-clustered bootstrap for the difference in mean age (missing minus ours) and in old share
pids = Rr.pid.unique(); mm = Mr[Mr.kind == "missing"]
diffs, dold = [], []
oa_by = C[C.citing_pid.isin(pids)].groupby("citing_pid").aoc.agg(["sum", "size"]); ol_by = C[C.citing_pid.isin(pids)].assign(o=lambda d: d.aoc >= 10).groupby("citing_pid").o.sum()
mg = mm.groupby("pid").age.agg(["sum", "size"]); mo = mm.assign(o=lambda d: d.age >= 10).groupby("pid").o.sum()
for _ in range(2000):
    b = rng.choice(pids, len(pids))
    ms, mn = mg["sum"].reindex(b).fillna(0).sum(), mg["size"].reindex(b).fillna(0).sum()
    if mn == 0: continue
    os_, on = oa_by["sum"].reindex(b).sum(), oa_by["size"].reindex(b).sum()
    diffs.append(ms / mn - os_ / on); dold.append(mo.reindex(b).fillna(0).sum() / mn - ol_by.reindex(b).sum() / on)
bias = dict(n_missing=int(len(mm)), mean_age_missing_minus_ours=float(mm.age.mean() - ours_ages.mean()), ci=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            old_share_missing_minus_ours=float((mm.age >= 10).mean() - (ours_ages >= 10).mean()), ci_old=[float(np.percentile(dold, 2.5)), float(np.percentile(dold, 97.5))])
# by period of the citing paper
byp = []
for pl in c.PERIOD_LABELS:
    pp = Rr[Rr.period == pl].pid; a = mm[mm.pid.isin(pp)]; o = C[C.citing_pid.isin(pp)].aoc
    byp.append(dict(period=pl, papers=len(pp), n_missing=len(a), mean_age_missing=a.age.mean() if len(a) else np.nan, mean_age_ours=o.mean(), old_share_missing=(a.age >= 10).mean() if len(a) else np.nan, old_share_ours=(o >= 10).mean(),
                    missing_per_paper=len(a) / max(len(pp), 1)))
pd.DataFrame(byp).to_csv(OUTD / "pdf_audit_age_of_missing_by_period.csv", index=False); print(pd.DataFrame(byp).round(3).to_string())
json.dump(bias, open(OUTD / "pdf_audit_bias_summary.json", "w"), indent=1); print(json.dumps(bias, indent=1))
