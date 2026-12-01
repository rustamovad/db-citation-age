# Two independent, venue-free labels for 'theory-like' papers inside SIGMOD/VLDB/ICDE/TODS, and their mAoC (year-relative to the systems median).
import pandas as pd, numpy as np, re
from scipy.stats import mannwhitneyu
R = '2nd_run_of_improving/results/'
S = pd.read_csv(R + 'e63_paper_scores.csv', index_col=0)
P = pd.read_parquet('data/clean/papers.parquet').drop_duplicates('dblp_key').set_index('dblp_key')
dp = pd.read_parquet('data/clean/dblp_papers.parquet').drop_duplicates('dblp_key')
al = lambda a: list(a) if hasattr(a, '__len__') and not isinstance(a, str) else []
cnt = {}
for a in dp[dp.venue.isin(['PODS', 'ICDT'])].authors.map(al):
    for x in a: cnt[x] = cnt.get(x, 0) + 1
S['title'] = P.title.reindex(S.index); S['authors'] = P.authors.reindex(S.index)
S['maxth'] = S.authors.map(lambda a: max([cnt.get(x, 0) for x in al(a)] or [0]))
KW = re.compile(r'\b(complexity|np-hard|np-complete|hardness|approximation|lower bounds?|upper bounds?|provabl\w*|dichotom\w*|decidab\w*|undecidab\w*|worst-case optimal|conjunctive quer\w*|datalog|first-order|containment|axiomati\w*|expressive\w*|tractab\w*|fixed-parameter|sampling lower|tight bounds?|optimal algorithms?|polynomial[- ]time|semiring|provenance|certain answers|consistent query answering)\b', re.I)
S['kw'] = S.title.fillna('').map(lambda t: bool(KW.search(t)))
S['rel'] = S.mean_age - S.groupby('year').mean_age.transform(lambda s: s.median())
rows = []
for v in ['PODS', 'SIGMOD', 'VLDB', 'ICDE', 'EDBT', 'CIDR', 'TODS', 'VLDB Journal']:
    g = S[S.venue == v]
    for lab, m in [('title keyword', g.kw), ('author with >=5 PODS/ICDT papers', g.maxth >= 5)]:
        a, b = g[m], g[~m]
        rows.append(dict(venue=v, label=lab, n=len(g), labelled=int(m.sum()), share=round(m.mean(), 3), maoc_labelled=round(a.mean_age.mean(), 2), maoc_other=round(b.mean_age.mean(), 2), rel_labelled=round(a.rel.mean(), 2), rel_other=round(b.rel.mean(), 2), mwu_p=float(mannwhitneyu(a.mean_age, b.mean_age).pvalue) if len(a) > 5 and len(b) > 5 else np.nan))
T = pd.DataFrame(rows); T.to_csv(R + 'e64_sigmod_labels.csv', index=False); pd.set_option('display.width', 250); print(T.to_string(index=False))
sg = S[S.venue == 'SIGMOD']; print('\nSIGMOD kw by period'); print(sg.groupby(pd.cut(sg.year, [1989, 1999, 2009, 2019, 2025])).kw.agg(['mean', 'sum']).round(3))
print('\nSIGMOD sample theory-keyword titles'); print(sg[sg.kw].sample(8, random_state=1)[['year', 'title', 'mean_age']].to_string(max_colwidth=80))
