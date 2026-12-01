"""E20: study 6 (experimental/benchmark papers), 7 (topics), 8 (test-of-time awards vs most cited old works)."""
import sys, re, numpy as np, pandas as pd, statsmodels.formula.api as smf
sys.path.insert(0, "2nd_run_of_improving/src"); import common as c
R = c.OUT + "results/"; rng = np.random.default_rng(20)
O = pd.read_parquet("2nd_run_of_improving/data/e18_pairs.parquet"); import warnings; warnings.filterwarnings("ignore"); P, CC = c.load_db(); P = P.reset_index(drop=True)
P["t"] = P.title.fillna("").str.lower(); P["old100"] = 100 * P.old; P["loglen"] = np.log(P.n); P["vy"] = P.venue + P.year.astype(str)
EAB = r"benchmark|experimental (evaluation|study|analysis|comparison|survey)|empirical (evaluation|study|analysis|comparison)|comparative|comparison of|reproducib|revisit|an evaluation|evaluating|experiments? (and|&|,) analys|in-depth|critical (look|evaluation)|how (good|well)|a (closer|second) look|lessons"
SURV = r"survey|tutorial|overview|state of the art|taxonomy|a review|literature"
MLT = r"\b(deep|neural|learn(ing|ed)?|transformer|bert|gpt|llm|language model|embedding|reinforcement|attention|representation)\b"
P["eab"] = P.t.str.contains(EAB).astype(int); P["surv"] = P.t.str.contains(SURV).astype(int); P["ml"] = P.t.str.contains(MLT).astype(int)
print("S6 papers flagged: experimental/benchmark", int(P.eab.sum()), "survey", int(P.surv.sum()), "both", int((P.eab & P.surv).sum()), "of", len(P))
rows = []
for dep in ["maoc", "old100"]:
    m = smf.ols(f"{dep} ~ eab + surv + ml + loglen + C(venue) + C(year)", P).fit(cov_type="cluster", cov_kwds={"groups": P.vy.factorize()[0]})
    for k in ["eab", "surv", "ml"]: rows.append(dict(dep=dep, term=k, coef=m.params[k], lo=m.conf_int().loc[k, 0], hi=m.conf_int().loc[k, 1], p=m.pvalues[k]))
S6 = pd.DataFrame(rows); S6.to_csv(R + "e20_s6_regression.csv", index=False); print(S6.round(3).to_string(index=False))
raw = P.groupby("eab").agg(n=("pid", "size"), maoc=("maoc", "mean"), old=("old", "mean"), refs=("n", "mean")); print(raw.round(3)); raw.to_csv(R + "e20_s6_raw_means.csv")
flag = P.set_index("pid").eab; O["eab"] = O.citing_pid.map(flag)
def conc(d, N, B=200):
    if len(d) < N: return None
    w = d.wk.values; res = []
    for _ in range(B):
        s = w[rng.choice(len(w), N, replace=False)]; cnt = np.sort(np.unique(s, return_counts=True)[1])[::-1]; res.append((cnt[:100].sum() / N, 1000 * len(cnt) / N))
    return np.mean(res, axis=0)
rows = []
for per in ["2010-19", "2020-25"]:
    for e in (0, 1):
        r = conc(O[(O.period == per) & (O.eab == e)], 1500); rows.append(dict(period=per, flagged=e, old_pairs=int(((O.period == per) & (O.eab == e)).sum()), top100=None if r is None else r[0], distinct_per_1000=None if r is None else r[1]))
S6c = pd.DataFrame(rows); S6c.to_csv(R + "e20_s6_concentration.csv", index=False); print(S6c.round(3).to_string(index=False))
chk = pd.concat([P[P.eab == 1].sample(min(50, int(P.eab.sum())), random_state=1), P[P.eab == 0].sample(50, random_state=1)])[["pid", "title", "venue", "year", "eab"]]
chk["human_is_experimental_or_benchmark"] = ""; chk.to_csv(R + "e20_s6_handcheck_sample.csv", index=False)

# ---- Study 7: topics (keyword subfields, as in the main analysis), 2010-2025 concentration and adjusted old-share effect
SUB = {"Query processing/optimization": r"query optimi|query process|\bjoins?\b|query plan|cardinality|query evaluation|selectivity", "Transactions/concurrency": r"transaction|concurren|isolation|serializab|\block|recovery|consensus|replicat",
 "Indexing/storage": r"\bindex|b-tree|b\+-tree|storage|\blsm|buffer|caching|\bcache|compression|columnar", "Data mining": r"\bmining|clustering|outlier|frequent|association rule|classification|\bpattern",
 "Machine learning/AI": MLT, "Graphs/RDF": r"\bgraphs?\b|subgraph|\brdf\b|sparql|knowledge graph|reachability|shortest path", "Streams/time series": r"\bstreams?\b|streaming|time series|continuous quer|sliding window",
 "Privacy/security": r"privacy|differential|secur|encrypt|trusted|oblivious", "Data integration/cleaning": r"integration|entity resolution|record linkage|data cleaning|data quality|schema matching|deduplicat|wrangling",
 "XML/semistructured": r"\bxml\b|xpath|xquery|semistructured|semi-structured|\bjson\b", "Spatial/temporal": r"spatial|trajector|moving object|geograph|temporal|location", "Crowdsourcing/HCI": r"crowd|human|interactive|visuali",
 "Theory/logic": r"datalog|first-order|complexity|conjunctive quer|constraint|dependenc|\bchase\b|containment|\blogic|expressiv|decidab|tractab", "Distributed/cloud": r"distributed|\bcloud|parallel|serverless|mapreduce|hadoop|\bspark\b|disaggregat",
 "LLM/foundation models": r"language model|\bllms?\b|\bgpt|foundation model|text-to-sql|prompt|large language"}
rows = []
for name, rx in SUB.items():
    f = P.t.str.contains(rx); P["f"] = f.astype(int)
    m = smf.ols("old100 ~ f + C(venue) + C(year)", P).fit(cov_type="cluster", cov_kwds={"groups": P.vy.factorize()[0]})
    ids = set(P.pid[f]); d = O[O.citing_pid.isin(ids) & (O.citing_year >= 2010)]
    r = conc(d, 1500) if len(d) >= 1500 else None
    rows.append(dict(topic=name, papers=int(f.sum()), old_share_raw=100 * P[f].old.mean(), adj_effect_old_share_points=m.params["f"], lo=m.conf_int().loc["f", 0], hi=m.conf_int().loc["f", 1],
                     old_pairs_2010_25=len(d), top100_at_1500=None if r is None else r[0], distinct_per_1000=None if r is None else r[1]))
S7 = pd.DataFrame(rows).sort_values("adj_effect_old_share_points"); S7.to_csv(R + "e20_s7_topics.csv", index=False); print(S7.round(2).to_string(index=False))

# ---- Study 8: test-of-time awards vs most cited old works
A = pd.read_csv("2nd_run_of_improving/data/awards_raw.csv"); normt = lambda t: re.sub(r"[^a-z0-9]+", " ", str(t).lower()).strip()
W = O.groupby("wk").agg(title=("w_title", "first"), year=("w_year", "first"), n=("citing_pid", "size"), venue9=("venue9", "first")).sort_values("n", ascending=False); W["rank"] = np.arange(1, len(W) + 1)
W["nt"] = W.title.map(normt); lk = {}
for wk, r in W.iterrows(): lk.setdefault(r.nt, wk)
A["title_clean"] = A.title.str.replace(r"\s+(Proc\.? ?VLDB|PVLDB|Proceedings of|In Proceedings|ACM Trans|VLDB J).*$", "", regex=True).str.replace(r"\.\s*$", "", regex=True); A["nt"] = A.title_clean.map(normt); A["wk"] = A.nt.map(lk)
A["rank"] = A.wk.map(W["rank"]); A["old_cites"] = A.wk.map(W.n); A["matched"] = A.wk.notna()
A.drop(columns=["nt"]).to_csv(R + "e20_s8_awards_matched.csv", index=False)
print("awards", len(A), "matched to a cited work:", int(A.matched.sum()), "by award:", A.groupby("award").matched.agg(["sum", "size"]).to_dict("index") if "award" in A else "")
m = A[A.matched].drop_duplicates("wk"); print("distinct awarded works found:", len(m), "median rank", m["rank"].median(), "in top 100:", int((m["rank"] <= 100).sum()), "top 300:", int((m["rank"] <= 300).sum()), "top 1000:", int((m["rank"] <= 1000).sum()))
t100 = W.head(100); t300 = W.head(300); aw = set(A.wk.dropna())
print("of top-100 most cited old works:", int(t100.index.isin(aw).sum()), "are awarded; among those in nine venues:", int(t100.venue9.notna().sum()), "awarded:", int((t100.venue9.notna() & t100.index.isin(aw)).sum()))
print("of top-300:", int(t300.index.isin(aw).sum()), "awarded; in nine venues:", int(t300.venue9.notna().sum()))
from scipy.stats import spearmanr
print("matched awarded works: Spearman(rank among all works vs award year)", spearmanr(m["rank"], m["award_year"])[0] if "award_year" in m else "")
print(m.sort_values("rank")[["award", "award_year", "title", "old_cites", "rank"]].head(15).to_string(index=False))
nm = A[~A.matched][["award", "award_year", "title"]]; nm.to_csv(R + "e20_s8_unmatched.csv", index=False); print("unmatched", len(nm)); print(nm.head(8).to_string(index=False))
print("top-100 DB-venue works without an award (first 12):"); print(t100[t100.venue9.notna() & ~t100.index.isin(aw)].title.head(12).to_string(index=False))

el = W[(W.year >= 1990) & (W.year <= 2015) & W.venue9.notna()].head(300 if False else 10**9); t300e = el.head(100)
print("eligible window (published 1990-2015, in the nine venues): of the 100 most cited such works,", int(t300e.index.isin(aw).sum()), "hold an award; of the 300 most cited:", int(el.head(300).index.isin(aw).sum()))
print("unmatched after title cleaning:", int((~A.matched).sum()), "of", len(A))
