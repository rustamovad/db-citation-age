"""S01b: what the repair stage (OpenAlex list replaced by a longer GROBID/Crossref list) contributes to the final dataset and to the headline series.
Counterfactual: keep the (shorter) OpenAlex list for every repaired paper that has >= 5 dated OpenAlex references, drop the others."""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); import common as c
OUTD = c.OUT / "pipeline"
P, C = c.load_final()
av = pd.read_csv(OUTD / "paper_source_availability.csv.gz")
oa_r = pd.read_parquet(c.CLEAN / "oa_refs.parquet"); dblp = c.load_dblp()
d2k = dblp.dropna(subset=["doi"]).assign(doi=lambda d: d.doi.str.lower()).drop_duplicates("doi").set_index("doi").dblp_key
oa_r["pid"] = oa_r.citing_doi.map(d2k); oa_r = oa_r.dropna(subset=["pid"])
rep = P[P.source.isin(["grobid", "crossref"])].merge(av[["dblp_key", "oa"]], on="dblp_key"); rep = rep[rep.oa > 0]
sub = oa_r[oa_r.pid.isin(rep.dblp_key)].merge(dblp[["dblp_key", "year"]].rename(columns={"dblp_key": "pid", "year": "cy"}), on="pid")
sub = sub[sub.cited_year.notna()].copy(); sub["aoc"] = sub.cy - sub.cited_year; sub = sub[sub.aoc.between(0, 100)].drop_duplicates(["pid", "cited_id"])
g = sub.groupby("pid").aoc.agg(["mean", "size"]); g = g[g["size"] >= 5]
m = rep.set_index("dblp_key").join(g.rename(columns={"mean": "maoc_oa", "size": "n_oa_dated"}), how="left"); mm = m[m.maoc_oa.notna()]
N = dict(repaired_papers=len(rep), repaired_by_grobid=int((rep.source == "grobid").sum()), repaired_by_crossref=int((rep.source == "crossref").sum()), repaired_share_of_dataset_pct=round(100 * len(rep) / len(P), 1),
         final_rows_of_repaired=int(rep.n.sum()), openalex_dated_rows_of_repaired=int(m.n_oa_dated.fillna(0).sum()), papers_with_ge5_openalex_dated=len(mm),
         maoc_openalex_list=round(float(mm.maoc_oa.mean()), 2), maoc_final_list=round(float(mm.maoc.mean()), 2))
by = mm.groupby("period", observed=True).apply(lambda d: pd.Series(dict(papers=len(d), maoc_openalex=d.maoc_oa.mean(), maoc_final=d.maoc.mean(), refs_openalex=d.n_oa_dated.mean(), refs_final=d.n.mean())), include_groups=False)
by.round(3).to_csv(OUTD / "repair_effect_by_period.csv")
Q = P.set_index("dblp_key").copy(); Q["maoc_cf"] = Q.maoc; Q.loc[mm.index, "maoc_cf"] = mm.maoc_oa; Q = Q.drop(m.index.difference(mm.index))
y = pd.DataFrame({"final": P.groupby("year").maoc.mean(), "counterfactual_keep_openalex_lists": Q.groupby("year").maoc_cf.mean()}); y["difference"] = y.counterfactual_keep_openalex_lists - y.final
y.round(3).to_csv(OUTD / "counterfactual_without_repair_yearly.csv"); N["counterfactual_2025_gap_years"] = round(float(y.difference[2025]), 2); N["counterfactual_2023_gap_years"] = round(float(y.difference[2023]), 2)
json.dump(N, open(OUTD / "repair_effect_numbers.json", "w"), indent=1); print(json.dumps(N, indent=1)); print(by.round(2)); print(y.loc[[2015, 2019, 2021, 2023, 2025]].round(2))
