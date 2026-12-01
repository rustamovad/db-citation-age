"""S05: claim-by-claim audit of the numbers in the manuscript against the FINAL dataset (task 5).
Every row of outputs/consistency/claims_check.csv has: where the claim is, the value typed in the text, the value recomputed here from the final tables, and a status
  OK        text value equals the recomputed value after rounding
  ROUNDING  differs only in the last printed digit (|diff| <= 1.5 x last digit) - cosmetic
  MISMATCH  differs by more than that - needs an author decision
  STORED    not recomputed here; checked against the stored results table that the text cites (file named in `source`)
Also writes: old_reference_pairs_final_groups.csv.gz (final group of every old pair, rebuilt from the intermediate files) and group_shares_versions.csv.
"""
import sys, os, re, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import common as c

OUTD = c.OUT / "consistency"; OUTD.mkdir(parents=True, exist_ok=True)
P, C = c.load_final()
S = "scratch/"  # intermediates of the working project (not released; see private_intermediates)
claims = []

def claim(cid, where, text, said, got, digits=1, source="recomputed from final tables", unit=""):
    if said is None or got is None or (isinstance(got, float) and np.isnan(got)):
        status = "NOT_VERIFIED"
    else:
        d = abs(said - got); u = 10 ** (-digits)
        status = "OK" if round(got, digits) == round(said, digits) else ("ROUNDING" if d <= 1.5 * u else "MISMATCH")
    claims.append(dict(id=cid, where=where, claim=text, in_text=said, recomputed=None if got is None else round(float(got), 4), status=status, source=source))

# ------------------------------------------------------------------ Section 3: data
D = c.load_dblp(main_only=True)
claim("D01", "3.1/3.2", "main-track DBLP papers", 23832, len(D), 0)
claim("D02", "3.2", "papers in study", 21781, len(P), 0)
claim("D03", "3.2", "coverage %", 91.4, 100 * len(P) / len(D))
claim("D04", "3.1", "DBLP records of the nine venues (all tracks)", 27500, len(c.load_dblp()), 0)
claim("D05", "3.2", "reference rows", 686072, len(C), 0)
srcs = P.source.value_counts(); sr = C.source.value_counts()
for k, nm, ptxt, rtxt in [("oa", "OpenAlex", 14653, 62), ("grobid", "GROBID", 4203, 22), ("crossref", "Crossref", 2562, 15)]:
    claim(f"D06_{k}", "3.1", f"papers with list from {nm}", ptxt, srcs[k], 0)
    claim(f"D07_{k}", "3.2", f"share of rows from {nm} %", rtxt, 100 * sr[k] / len(C), 0)
claim("D08", "3.1", "papers agent-collected", 206, srcs["agent3"], 0); claim("D09", "3.1", "papers Semantic Scholar", 157, srcs["s2t"], 0)
oa_share = C.groupby("period", observed=True).apply(lambda d: (d.source == "oa").mean() * 100)
claim("D10", "3.2", "OpenAlex share of rows in 2020-25 %", 39, oa_share["2020-25"], 0)
claim("D11", "3.2", "OpenAlex share of rows 'falls from 87%' (2010-19 value; 1990-99 is 67%, so 'from 87%' is the peak decade, not the start)", 87, oa_share["2010-19"], 0)
cov_p = D.assign(inc=D.dblp_key.isin(P.dblp_key)).groupby("period", observed=True).inc.mean() * 100
claim("D12", "3.2", "coverage 1990-99 %", 85.5, cov_p["1990-99"]); claim("D13", "3.2", "coverage 2000-09 %", 85.9, cov_p["2000-09"])
cov_v = D.assign(inc=D.dblp_key.isin(P.dblp_key)).groupby("venue").inc.mean() * 100
claim("D14", "3.2", "coverage SIGMOD %", 87.5, cov_v["SIGMOD"]); claim("D15", "3.2", "coverage CIDR %", 77.3, cov_v["CIDR"])
miss = pd.read_csv(c.R2 / "results" / "e35_missing_papers.csv")
claim("D16", "3.2", "missing papers", 2051, len(miss), 0)
claim("D17", "3.2", "% of missing papers that are short/special/no pages", 92, 100 * miss.explained.mean(), 0)
def npg(s):
    if not isinstance(s, str): return np.nan
    m = re.match(r"^(?:\d+:)?(\d+)\s*-\s*(?:\d+:)?(\d+)$", s.strip())
    if m:
        a, b = int(m[1]), int(m[2]); return b - a + 1 if b >= a else np.nan
    return 1 if re.match(r"^\d+$", s.strip()) else np.nan
miss["pn"] = miss.pages.map(npg)
claim("D18", "3.2", "'only 157 full-length papers are missing' (>=5 pages and in DBLP)", 157, int((miss.pn >= 5).sum()), 0, "e35_missing_papers.csv; 157 = missing papers NOT explained by short/special/no pages, 167 = missing papers with >=5 pages")
claim("D19", "3.2", "coverage of papers with >=5 pages %", 99.1, 100 * (D.assign(inc=D.dblp_key.isin(P.dblp_key), pn=D.pages.map(npg)).query("pn>=5").inc.mean()))
y = pd.read_parquet(c.CLEAN / "cited_year_recovered.parquet")
claim("D20", "3.3", "rows lacking a year", 30764, len(y), 0); claim("D21", "3.3", "main-track rows (with + without year)", 716836, len(C) + len(y), 0)
claim("D22", "3.3", "'cited year present for 96.1% of rows'", 96.1, 100 * len(C) / (len(C) + len(y)), 1, "686,072/716,836 = 95.7%; 96.2% only if the 3,173 recovered years were added to the table (they are not)")
claim("D23", "3.3", "years recovered (rows)", 3173, int(y.new_year.notna().sum()), 0); claim("D24", "3.3", "recovered share of rows without year %", 10.3, 100 * y.new_year.notna().mean())
claim("D25", "3.3", "records deleted at OpenAlex", 13028, int((y.reason == "openalex id no longer resolves").sum()), 0)
claim("D26", "3.3", "remaining rows without year % of 716,836", 3.9, 100 * (len(y) - y.new_year.notna().sum()) / (len(C) + len(y)))
# metadata coverage (definitions as e36/e49: title >= 10 chars; venue final = recovered or LLM-identified)
a2 = set(pd.read_parquet(c.CLEAN / "venue_from_agents.parquet").k); a3 = set(pd.read_parquet(c.CLEAN / "venue_from_agents_rawstrings.parquet").k)
C["k"] = C.citing_pid + "|" + C.cited_id
vg = C.cited_venue_orig.notna() & (C.cited_venue_orig.astype(str).str.strip() != ""); vr = C.cited_venue_best.notna(); vf = vr | C.k.isin(a2 | a3)
ht = C.cited_title.notna() & (C.cited_title.astype(str).str.strip().str.len() >= 10); hd = C.cited_id.astype(str).str.startswith("10.") | C.cited_doi_found.notna()
claim("D27", "3.4", "title present %", 84.2, 100 * ht.mean()); claim("D28", "3.4", "DOI present %", 12.6, 100 * hd.mean()); claim("D29", "3.4", "venue as given %", 71.0, 100 * vg.mean())
claim("D30", "3.4", "venue known after recovery, all rows %", 95.1, 100 * vf.mean()); claim("D31", "3.4", "venue known, old references %", 98.9, 100 * vf[C.old].mean())
for k, nm, v in [("oa", "OpenAlex", 98.8), ("s2t", "Semantic Scholar", 95.6), ("grobid", "GROBID", 94.1), ("crossref", "Crossref", 82.6), ("agent3", "agent-collected", 59.3)]:
    claim(f"D32_{k}", "3.4", f"venue known, {nm} %", v, 100 * vf[C.source == k].mean())
claim("D33", "3.4", "old reference rows", 196869, int(C.old.sum()), 0)

# ------------------------------------------------------------------ final group shares of the 195,961 old pairs (rebuild: base groups + resolved unclear works)
OP = pd.read_parquet(S + "old_pairs_groups.parquet")
# DECISION 2026-11-30: geospatial data management (SIGSPATIAL/ACM GIS, GeoInformatica, ...) counts as database research. The venue rule of e55 filed it under
# 'Neighbouring fields'; the pairs are moved here, the original rule's result is kept in group_before_resolution_e55.
OP["main_e55"] = OP.main
OP.loc[(OP.nb == "Spatial / GIS") & (OP.main == "Neighbouring fields"), "main"] = "In database"
print("GIS pairs moved to In database:", int((OP.main_e55 != OP.main).sum()))
G = pd.read_csv(c.R2 / "results" / "e82_unclear_final_groups.csv")
N = len(OP); claim("G00", "3.5", "old reference-work pairs", 195961, N, 0)
base = OP.main.value_counts(); gp = G.groupby("final").pairs.sum()
fin = {"In database": base["In database"] + gp["In database"], "Neighbouring fields": base["Neighbouring fields"] + gp["Neighbouring fields"],
       "Theory CS, statistics, maths": base["Theory CS, statistics, maths"] + gp["Theory CS, statistics, maths"], "Other outside": base["Other outside (sciences, systems, engineering)"] + gp["Other outside"],
       "Placed by topic only": gp["Topic label"], "Unclear (reports, preprints, unsure, no title)": gp["Unresolved"] + gp["Report / preprint"], "Unknown venue": base["Unknown venue"]}
fin = pd.Series(fin); tot_check = int(fin.sum())
claim("G01", "3.5", "final groups sum to the 195,961 pairs", 195961, tot_check, 0, "sum of rebuilt final groups")
vers = pd.DataFrame({"count_before_unclear_resolution": base.reindex(["In database", "Neighbouring fields", "Theory CS, statistics, maths", "Other outside (sciences, systems, engineering)", "Unclear (books, series, preprints)", "Unknown venue"]).values.tolist() + [np.nan],
                     }, index=["In database", "Neighbouring fields", "Theory CS, statistics, maths", "Other outside", "Unclear (before resolution)", "Unknown venue", "Placed by topic only"]) if False else None
for k, v_text, v_old in [("In database", 36.2, 35.3), ("Neighbouring fields", 12.3, 10.9), ("Theory CS, statistics, maths", 15.7, 14.6), ("Other outside", 18.6, 17.6), ("Placed by topic only", 14.1, None), ("Unknown venue", 1.5, 1.5)]:
    claim(f"G_{k}", "3.5 (final, after resolving unclear)", f"{k} %", v_text, 100 * fin[k] / N, 1, "paper text still has the share BEFORE moving geospatial venues (496 pairs) into 'In database'" if k in ("In database", "Neighbouring fields") else "")
claim("G_unclear", "3.5", "unclear (reports, preprints, unsure, no title) %", 1.6, 100 * fin["Unclear (reports, preprints, unsure, no title)"] / N)
claim("G_unres", "3.5", "'unresolved' = unclear + unknown %", 3.1, 100 * (fin["Unclear (reports, preprints, unsure, no title)"] + fin["Unknown venue"]) / N)
n9 = OP.venue9.notna().sum() if "venue9" in OP else np.nan
claim("G_nine", "3.5", "the nine venues %", 31.0, 100 * OP.venue9.notna().mean())
claim("G_dbpred", "3.5/abstract", "topic-only pairs judged database-related %", 36.0, 100 * G[(G.final == "Topic label") & (G.db_related == "yes")].pairs.sum() / G[G.final == "Topic label"].pairs.sum(), 0)
# versions of the same shares that circulate in the project (stale ones are NOT wrong data, they are the stage before the unclear group was resolved)
ver = pd.DataFrame({"final_after_resolving_unclear (paper 3.5, abstract 36%)": 100 * fin / N,
                    "before_resolution_released_in_release_package_draft (README 35.3/10.9/14.6/17.6/20.0/1.5)": pd.Series({"In database": 100 * base["In database"] / N, "Neighbouring fields": 100 * base["Neighbouring fields"] / N, "Theory CS, statistics, maths": 100 * base["Theory CS, statistics, maths"] / N,
                                                                                                                       "Other outside": 100 * base["Other outside (sciences, systems, engineering)"] / N, "Unclear (reports, preprints, unsure, no title)": 100 * base["Unclear (books, series, preprints)"] / N, "Unknown venue": 100 * base["Unknown venue"] / N})})
ver.round(2).to_csv(OUTD / "group_shares_versions.csv")
# per-pair final group table (for the release)
wk2 = G.set_index("wk")
OP2 = OP.copy()
m_final = OP2.wk.map(wk2.final); m_topic = OP2.wk.map(wk2.topic); m_dbrel = OP2.wk.map(wk2.db_related)
isunc = OP2.main == "Unclear (books, series, preprints)"
OP2["group_final"] = np.where(isunc & m_final.notna(), m_final.map({"Other outside": "Other outside", "Report / preprint": "Unclear", "Unresolved": "Unclear", "Topic label": "Placed by topic only"}).fillna(m_final), OP2.main.replace({"Other outside (sciences, systems, engineering)": "Other outside", "Unclear (books, series, preprints)": "Unclear", "Unknown venue": "Unknown venue"}))
OP2["topic_label"] = np.where(OP2.group_final == "Placed by topic only", m_topic, None); OP2["topic_db_related"] = np.where(OP2.group_final == "Placed by topic only", m_dbrel, None)
chk = OP2.group_final.value_counts(); print(chk.to_string())
OP2[["citing_pid", "wk", "comm", "period", "citing_year", "aoc", "cited_year", "cited_venue", "venue9", "main", "group_final", "topic_label", "topic_db_related", "nb"]].rename(columns={"main": "group_before_resolution", "wk": "cited_work_key", "nb": "venue_subfield"}).to_csv(OUTD / "old_reference_pairs_final_groups.csv.gz", index=False)

# ------------------------------------------------------------------ Section 4/5: yearly table, periods, CAD
def gini(x):
    x = np.asarray(x, float); tot = sum(np.abs(xi - x[i:]).sum() for i, xi in enumerate(x[:-1], 1)); return tot / (len(x) ** 2 * x.mean())
def cad(ages):
    ages = np.asarray(ages); sub = ages[ages <= 20]
    return 1 - gini([(sub == i).mean() for i in range(20)]) if len(sub) else np.nan
yr = P.groupby("year").agg(papers=("pid", "size"), maoc=("maoc", "mean")); yo = C.groupby("citing_year").old.mean() * 100
for y_, pp, mm, oo in [(1990, 279, 5.40, 15.8), (2000, 275, 6.01, 19.7), (2010, 649, 7.38, 25.2), (2014, 708, 8.41, 30.7), (2015, 749, 8.63, 31.5), (2018, 772, 9.14, 34.7), (2019, 880, 9.17, 34.6), (2020, 1007, 9.13, 33.0), (2021, 1137, 8.82, 31.4), (2023, 1212, 9.11, 30.5), (2025, 1435, 8.94, 29.5)]:
    claim(f"Y{y_}p", "Table yearly", f"papers {y_}", pp, yr.papers[y_], 0); claim(f"Y{y_}m", "Table yearly", f"mAoC {y_}", mm, yr.maoc[y_], 2); claim(f"Y{y_}o", "Table yearly", f"old share {y_}", oo, yo[y_], 1)
claim("Y_rho", "RQ2", "Spearman rho of yearly mAoC with year", 0.94, pd.Series(yr.maoc).corr(pd.Series(yr.index, index=yr.index), method="spearman"), 2)
per = P.groupby("period", observed=True).agg(papers=("pid", "size"), refs=("n", "mean"), maoc=("maoc", "mean"))
for pl, (pp, rr, mm, cd) in {"1990-99": (2573, 19.2, 5.87, 0.543), "2000-09": (4692, 22.9, 6.57, 0.537), "2010-19": (7253, 27.8, 8.50, 0.620), "2020-25": (7263, 45.2, 9.02, 0.615)}.items():
    claim(f"T3_{pl}p", "Table rq3", f"papers {pl}", pp, per.papers[pl], 0); claim(f"T3_{pl}r", "Table rq3", f"refs/paper {pl}", rr, per.refs[pl], 1); claim(f"T3_{pl}m", "Table rq3", f"mAoC {pl}", mm, per.maoc[pl], 2)
    claim(f"T3_{pl}c", "Table rq3", f"CAD {pl}", cd, cad(C[C.period == pl].aoc.values), 3)
claim("R_all", "RQ1", "mean of paper mAoC 1990-2021 (databases)", 7.6, P[P.year <= 2021].maoc.mean()); claim("R_pool", "RQ1", "pooled mean age 1990-2025", 8.4, C.aoc.mean())
claim("R_per1", "RQ2", "mean mAoC 2010-14", 7.95, P[P.year.between(2010, 2014)].maoc.mean(), 2); claim("R_per2", "RQ2", "2015-19", 8.96, P[P.year.between(2015, 2019)].maoc.mean(), 2); claim("R_per3", "RQ2", "2020-25", 9.02, P[P.year.between(2020, 2025)].maoc.mean(), 2)
claim("R_a", "RQ2", "mean mAoC 2018-22", 9.04, P[P.year.between(2018, 2022)].maoc.mean(), 2); claim("R_b", "RQ2", "mean mAoC 2023-25", 9.05, P[P.year.between(2023, 2025)].maoc.mean(), 2)
claim("R_c", "RQ2", "old share 2018-22 % (text value = MEAN OVER PAPERS; pooled over references is 32.5)", 31.7, 100 * P[P.year.between(2018, 2022)].old.mean(), 1, "definition clash: Section 4 defines the old share as pooled over references, this sentence uses the mean over papers")
claim("R_d", "RQ2", "old share 2023-25 % (text value = MEAN OVER PAPERS; pooled is 30.1)", 30.6, 100 * P[P.year.between(2023, 2025)].old.mean(), 1, "same definition clash")
claim("R_e", "RQ2", "refs per paper 2018-22", 37.0, P[P.year.between(2018, 2022)].n.mean()); claim("R_f", "RQ2", "refs per paper 2023-25", 49.2, P[P.year.between(2023, 2025)].n.mean())
claim("R_g", "RQ2", "slope of yearly mAoC from 2015 (years/year)", 0.021, np.polyfit(yr.loc[2015:].index, yr.loc[2015:].maoc, 1)[0], 3)

# ------------------------------------------------------------------ Section 6: venues, communities
vm = P.groupby("venue").maoc.mean()
for v, x in {"TODS": 9.9, "ICDT": 9.8, "PODS": 9.6, "VLDB Journal": 9.2, "EDBT": 7.9, "SIGMOD": 7.8, "ICDE": 7.6, "VLDB": 7.4, "CIDR": 7.3}.items():
    claim(f"V_{v}", "Venues", f"venue mean {v}", x, vm[v], 1)
claim("V_ICDT2", "Venues (appendix)", "ICDT mean 'ICDT 9.8' in text, 9.9 in appendix", 9.9, vm["ICDT"], 1, "text of Section 6 says 9.8, appendix says 9.9; value 9.84")
grp = lambda v: "theory" if v in ("PODS", "ICDT") else "journal" if v in ("TODS", "VLDB Journal") else "systems"      # CIDR in systems (as in e19, e36, e49, classifier, appendix text)
grp2 = lambda v: "theory" if v in ("PODS", "ICDT") else "journal" if v in ("TODS", "VLDB Journal") else "CIDR" if v == "CIDR" else "systems"   # CIDR separate (as in Section 4 text)
P["g"] = P.venue.map(grp); P["g2"] = P.venue.map(grp2)
t = P.groupby(["period", "g"], observed=True).maoc.mean().unstack(); t2 = P.groupby(["period", "g2"], observed=True).maoc.mean().unstack()
for pl, th, sy, jn, gp_ in [("1990-99", 6.3, 5.5, 7.6, 0.8), ("2000-09", 8.1, 6.2, 8.0, 1.9), ("2010-19", 10.8, 8.1, 10.3, 2.7), ("2020-25", 14.0, 8.6, 11.2, 5.4)]:
    claim(f"C_th_{pl}", "App. venue lines", f"theory mean {pl}", th, t.theory[pl]); claim(f"C_sy_{pl}", "App. venue lines", f"systems mean {pl} (CIDR in systems)", sy, t.systems[pl]); claim(f"C_sy2_{pl}", "App. venue lines", f"systems mean {pl} (CIDR separate)", sy, t2.systems[pl])
    claim(f"C_jn_{pl}", "App. venue lines", f"journal mean {pl}", jn, t.journal[pl]); claim(f"C_gap_{pl}", "Abstract/RQ5", f"theory-systems gap {pl} (CIDR in systems)", gp_, t.theory[pl] - t.systems[pl]); claim(f"C_gap2_{pl}", "Abstract/RQ5", f"theory-systems gap {pl} (CIDR separate)", gp_, t2.theory[pl] - t2.systems[pl])
# share >= 20 years
C["g"] = C.citing_venue.map(grp); C["g2"] = C.citing_venue.map(grp2); C["o20"] = C.aoc >= 20
pooled = C.groupby(["period", "g"], observed=True).o20.mean().unstack() * 100
pm = C.groupby(["citing_pid"]).o20.mean().rename("o20p"); P2 = P.merge(pm, left_on="pid", right_index=True); papermean = P2.groupby(["period", "g"], observed=True).o20p.mean().unstack() * 100
for pl, g_, x in [("1990-99", "theory", 4.4), ("1990-99", "systems", 2.7), ("2020-25", "theory", 24.4), ("2020-25", "systems", 10.2)]:
    claim(f"O20_{pl}_{g_}", "App. venue lines", f"share >= 20 years {g_} {pl} % (pooled over references)", x, pooled.loc[pl, g_], 1, "text value matches the MEAN OVER PAPERS (next row), not the pooled share used elsewhere")
    claim(f"O20p_{pl}_{g_}", "App. venue lines", f"share >= 20 years {g_} {pl} % (mean over papers)", x, papermean.loc[pl, g_], 1)
q = P[P.year >= 2015]
claim("S_gap2015", "Variance", "since 2015: theory+journals 11.9 vs systems 8.6 (CIDR excluded)", 11.9, q[q.g.isin(["theory", "journal"])].maoc.mean()); claim("S_sys2015", "Variance", "systems since 2015 (SIGMOD VLDB ICDE EDBT)", 8.6, q[q.g2 == "systems"].maoc.mean())
cj = P.assign(j=P.venue.isin(["TODS", "VLDB Journal"])).groupby(["period", "j"], observed=True).maoc.mean().unstack()
for pl, cf, jn in [("1990-99", 5.7, 7.6), ("2000-09", 6.4, 8.0), ("2010-19", 8.3, 10.3), ("2020-25", 8.9, 11.2)]:
    claim(f"CJ_c_{pl}", "RQ5", f"conferences mean {pl}", cf, cj[False][pl]); claim(f"CJ_j_{pl}", "RQ5", f"journals mean {pl}", jn, cj[True][pl])
# variance explained
import statsmodels.api as sm
def r2(d, yv, cols):
    X = pd.concat([pd.get_dummies(d[x].astype(str), drop_first=True) for x in cols], axis=1).astype(float); X.insert(0, "c", 1.0)
    return sm.OLS(d[yv].values, X.values).fit().rsquared
for lab, d in (("since2015", P[P.year >= 2015]), ("all", P)):
    for yv, nm in (("maoc", "mAoC"), ("old", "old")):
        v = r2(d, yv, ["venue"]); yy = r2(d, yv, ["year"]); b = r2(d, yv, ["venue", "year"])
        tx = {("since2015", "maoc"): (9.8, 0.1, 10.1), ("all", "maoc"): (4.1, 11.4, 18.0), ("since2015", "old"): (7.9, 0.2, 8.1), ("all", "old"): (3.6, 8.7, 14.3)}[(lab, yv)]
        claim(f"VAR_{lab}_{yv}_v", "Table variance", f"R2 venue, {nm}, {lab} %", tx[0], 100 * v); claim(f"VAR_{lab}_{yv}_y", "Table variance", f"R2 year, {nm}, {lab} %", tx[1], 100 * yy); claim(f"VAR_{lab}_{yv}_b", "Table variance", f"R2 both, {nm}, {lab} %", tx[2], 100 * b)
# regression R2 and key coefficients
K = json.load(open(c.OUT / "regression" / "key_quantities.json"))
claim("REG_R2", "RQ4", "M5 R2 (text: 'explains 20%')", 0.20, K["M5_R2"], 2); claim("REG_ml", "RQ4", "ML effect M5", -1.83, K["M5_ml"][0], 2); claim("REG_dbl", "RQ4", "doubling of list length M5", 0.42, K["M5_doubling_effect"], 2)
claim("REG_s1", "RQ4", "slope 1990-2014", 1.37, K["M5_slopes"][0][0], 2); claim("REG_s2", "RQ4", "slope 2015-19", 2.34, K["M5_slopes"][1][0], 2); claim("REG_s3", "RQ4", "slope 2020-25", -0.35, K["M5_slopes"][2][0], 2)
claim("REG_old", "RQ4", "old share post-2020 slope (pp per decade)", -5.0, K["M5_old_post2020_pp"][0], 1)
claim("REG_ml_share", "RQ4", "papers with ML title words 2020-25 %", 16.2, 100 * P[P.year >= 2020].title.fillna("").str.contains(r"\b(deep|neural|learn(ing|ed)?|transformer|bert|gpt|llm|language model|embedding|reinforcement|gan|attention|convolution|representation)\b", case=False, regex=True).mean())
claim("REG_ml_since15", "RQ4", "ML-titled share of 2010s (3.3%)", 3.3, 100 * P[P.period == "2010-19"].title.fillna("").str.contains(r"\b(deep|neural|learn(ing|ed)?|transformer|bert|gpt|llm|language model|embedding|reinforcement|gan|attention|convolution|representation)\b", case=False, regex=True).mean())
# intro/abstract sentences
claim("A_5_4", "Abstract", "mAoC 1990", 5.4, yr.maoc[1990]); claim("A_9_2", "Abstract", "mAoC 2019", 9.2, yr.maoc[2019]); claim("A_8_9", "Abstract", "mAoC 2025", 8.9, yr.maoc[2025])
claim("I_45", "Intro", "refs with a year per paper 2020-25 (45)", 45, P[P.period == "2020-25"].n.mean(), 0)
claim("I_88", "Intro", "average reference in a database paper 2021 is 8.8 years old (pooled)", 8.8, C[C.citing_year == 2021].aoc.mean())
claim("I_88b", "Intro", "same, mean of paper mAoC 2021 (Table says 8.82)", 8.8, yr.maoc[2021])
# 37-51% old share of theory venues (abstract)
oldv = C.groupby("citing_venue").old.mean() * 100
cur = C[C.citing_year >= 2023].groupby("citing_venue").old.mean() * 100
cur = C[C.citing_year >= 2020].groupby("citing_venue").old.mean() * 100
claim("A_51", "Abstract/6", "old share ICDT 2020-25 (text: ICDT 51%)", 51, cur["ICDT"], 0); claim("A_50", "6", "old share PODS 2020-25 (50%)", 50, cur["PODS"], 0); claim("A_49", "6", "old share TODS 2020-25 (49%)", 49, cur["TODS"], 0); claim("A_37", "Abstract", "VLDB Journal 2020-25 (37%)", 37, cur["VLDB Journal"], 0)
claim("A_30", "Abstract", "systems venues old share about 30% (2020-25, SIGMOD VLDB ICDE EDBT pooled)", 30, C[(C.citing_year >= 2020) & C.g2.eq("systems")].old.mean() * 100, 0)
# ------------------------------------------------------------------ more claims: ML groups, windows, journal shift, stored files
MLT = re.compile(r"\b(deep|neural|learn(ing|ed)?|transformer|bert|gpt|llm|language model|embedding|reinforcement|gan|attention|convolution|representation)\b", re.I)
P["ml"] = P.title.fillna("").map(lambda t: bool(MLT.search(t)))
q = P[P.year >= 2015]; mg = q.groupby("ml").agg(m=("maoc", "mean"), o=("old", "mean"), n=("n", "mean"))
claim("ML1", "RQ4", "mAoC ML papers since 2015", 7.29, mg.m[True], 2); claim("ML2", "RQ4", "mAoC other papers since 2015", 9.23, mg.m[False], 2)
claim("ML3", "RQ4", "old share ML papers since 2015 % (mean over papers)", 21.8, 100 * mg.o[True]); claim("ML4", "RQ4", "old share other % (mean over papers)", 32.5, 100 * mg.o[False])
claim("ML5", "RQ4", "refs per paper ML", 47.3, mg.n[True]); claim("ML6", "RQ4", "refs per paper other", 38.6, mg.n[False])
claim("ML7", "RQ4", "raw ML gap 1.9", 1.9, mg.m[False] - mg.m[True])
claim("INT_vr", "6.1 text", "'venue and year together explain 11.9% since 2015' (table says 10.1%)", 11.9, 100 * r2(P[P.year >= 2015], "maoc", ["venue", "year"]), 1, "11.9 is the mean mAoC of theory venues+journals since 2015, not an R2; Table says 10.1")
js = pd.read_csv(c.R2 / "results" / "e9_journal_shift.csv"); co = pd.read_csv(c.R2 / "results" / "e9_conference_only.csv", header=None, index_col=0)[1]
claim("JS1", "RQ6", "gap 3.3 -> 2.8 -> 2.4 (shift 0,1,2)", 3.3, js.gap[0], 1, "e9_journal_shift.csv (stored)"); claim("JS2", "RQ6", "", 2.8, js.gap[1], 1, "e9_journal_shift.csv (stored)"); claim("JS3", "RQ6", "", 2.4, js.gap[2], 1, "e9_journal_shift.csv (stored)")
claim("JS4", "RQ6", "venue R2 9.8 / 8.6 / 8.1", 8.6, 100 * js.r2_venue[1], 1, "e9_journal_shift.csv (stored)"); claim("JS5", "RQ6", "conference-only gap: 12.9 vs 8.6", 12.9, co["theory_conf"], 1, "e9_conference_only.csv (stored)"); claim("JS6", "RQ6", "conference-only venue R2 8.0%", 8.0, 100 * co["r2_venue"], 1, "e9_conference_only.csv"); claim("JS7", "RQ6", "conference-only year R2 0.2%", 0.2, 100 * co["r2_year"], 1, "e9_conference_only.csv")
rv = pd.read_csv(c.R2 / "results" / "e10_rolling_variance.csv")
w10 = rv[(rv.end - rv.start) == 9]; claim("W10a", "6.1", "ten-year windows: venue R2 min 6%", 6, 100 * w10.r2_venue.min(), 0, "e10_rolling_variance.csv (stored)"); claim("W10b", "6.1", "ten-year windows: venue R2 max 10%", 10, 100 * w10.r2_venue.max(), 0, "stored"); claim("W10c", "6.1", "ten-year windows: year R2 max 3.7%", 3.7, 100 * w10.r2_year.max(), 1, "stored")
def rolling(L):
    out = []
    for st_ in range(1990, 2026 - L + 1):
        d = P[P.year.between(st_, st_ + L - 1)]
        if d.year.nunique() < 2: continue
        out.append(dict(start=st_, end=st_ + L - 1, papers=len(d), r2_venue=r2(d, "maoc", ["venue"]), r2_year=r2(d, "maoc", ["year"])))
    return pd.DataFrame(out)
w5 = rolling(5); w15 = rolling(15); w5.to_csv(OUTD / "rolling_variance_5y.csv", index=False); w15.to_csv(OUTD / "rolling_variance_15y.csv", index=False)
claim("W5n", "6.1", "number of five-year windows", 32, len(w5), 0, "recomputed (not stored in the project before)"); claim("W5a", "6.1", "five-year venue R2 min 6%", 6, 100 * w5.r2_venue.min(), 0, "recomputed"); claim("W5b", "6.1", "five-year venue R2 max 14%", 14, 100 * w5.r2_venue.max(), 0, "recomputed"); claim("W5c", "6.1", "five-year year R2 max 2%", 2, 100 * w5.r2_year.max(), 0, "recomputed")
failing = w15[w15.r2_year > w15.r2_venue].start.tolist()
claim("W15a", "6.1", "15-year windows where year beats venue: first start 2001", 2001, min(failing) if failing else np.nan, 0, "recomputed"); claim("W15b", "6.1", "15-year windows where year beats venue: last start 2005", 2005, max(failing) if failing else np.nan, 0, f"failing starts: {failing}")
# CIDR
cidr = P[P.venue == "CIDR"]
claim("CIDR1", "App. A / README", "CIDR usable papers in main sample (analysis.py comment says 488; Data section 511)", 488, len(cidr), 0, "analysis.py comment dated 5 Nov; final data has 511")
claim("CIDR2", "3.2", "CIDR papers in DBLP (main track)", 661, int((D.venue == "CIDR").sum()), 0)
oo = pd.read_csv(c.R2 / "results" / "e80_outside_works_labelled.csv")
claim("G_30", "Abstract/3.5/8", "'about 30% of old references outside database venues are database-related' (pairs-weighted topic labels of works outside DB venues)", 30, 100 * (oo.pairs * (oo.db_related == "yes")).sum() / oo.pairs.sum(), 0, "e80_outside_works_labelled.csv: 27.9% (all labelled works outside the nine venues, incl. books/series); 36.3% for the topic-only group (3.5)")
claim("G_intro20", "Intro", "'20% were in venues that name no field' (before resolution; final topic-only share is 14.1%)", 20, 100 * fin["Placed by topic only"] / N, 0, "20.0 is the share BEFORE the unclear group was resolved (release_package_draft README: 35.3/10.9/14.6/17.6/20.0/1.5)")
CL = pd.DataFrame(claims)
# ------------------------------------------------------------------ output
CL.to_csv(OUTD / "claims_check.csv", index=False)
print(CL.status.value_counts().to_string()); print(CL[CL.status.isin(["MISMATCH", "ROUNDING"])].to_string(max_colwidth=90))
