# Does SIGMOD (and TODS, VLDB Journal) contain theory-like papers? Train theory(PODS,ICDT) vs systems(VLDB,ICDE,EDBT,CIDR) WITHOUT SIGMOD, score SIGMOD/TODS/VLDBJ.
# Independent check (not from the venue label, not from references): a paper is 'theory-author' if one of its authors has >=2 PODS/ICDT papers (any year) other than... (counted on all DBLP records of PODS/ICDT).
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
exec(open('2nd_run_of_improving/src/e58_classify_theory_systems.py').read().split('rows = []; cvp = {}')[0])
R = '2nd_run_of_improving/results/'
# author theory record from all DBLP records (not only study papers)
dp = pd.read_parquet('data/clean/dblp_papers.parquet').drop_duplicates('dblp_key')
def al(a): return list(a) if hasattr(a, '__len__') and not isinstance(a, str) else []
th = dp[dp.venue.isin(TH)]
cnt = {}
for a in th.authors.map(al):
    for x in a: cnt[x] = cnt.get(x, 0) + 1
F['th_author_n'] = F.authors.map(lambda a: max([cnt.get(x, 0) for x in al(a)] or [0]))
F['th_author'] = (F.th_author_n >= 2).astype(int)
AGEN = ['mean_age', 'median_age', 'p10', 'p25', 'p75', 'p90']
ref = F[F.venue.isin(SY)].groupby('year')[AGEN].median()
for c in AGEN: F[c + '_rel'] = F[c] - F.year.map(ref[c])
cols = [c + '_rel' for c in AGEN] + ['n_refs']
mk = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=.05, class_weight='balanced', random_state=0)
tr = F[F.venue.isin(['PODS', 'ICDT', 'VLDB', 'ICDE', 'EDBT', 'CIDR'])].copy(); tr['y'] = tr.venue.isin(TH).astype(int)
# CV predictions inside the training venues; fitted model for the held-out venues
cvp = pd.Series(np.mean([cross_val_predict(mk(), tr[cols], tr.y, cv=StratifiedKFold(5, shuffle=True, random_state=s), method='predict_proba')[:, 1] for s in range(2)], axis=0), index=tr.index)
ts = np.quantile(cvp, np.linspace(.05, .95, 91)); thr = ts[np.argmax([balanced_accuracy_score(tr.y, cvp >= t) for t in ts])]
m = mk().fit(tr[cols], tr.y)
H = F[F.venue.isin(['SIGMOD', 'TODS', 'VLDB Journal'])].copy(); H['p'] = m.predict_proba(H[cols])[:, 1]
tr['p'] = cvp
ALL = pd.concat([tr.drop(columns='y'), H])
ALL['per'] = pd.cut(ALL.year, [1989, 1999, 2009, 2019, 2025], labels=['1990-99', '2000-09', '2010-19', '2020-25'])
print('features (year-normalised ages + n_refs):', cols); print('threshold (max balanced acc in training CV): %.3f; training venues AUC %.3f' % (thr, roc_auc_score(tr.y, cvp)))
rows = []
for v, g in ALL.groupby('venue'):
    rows.append(dict(venue=v, n=len(g), mean_p=round(g.p.mean(), 3), share_theory_like=round((g.p >= thr).mean(), 3), p90=round(g.p.quantile(.9), 3), th_author_share=round(g.th_author.mean(), 3), mean_maoc=round(g.mean_age.mean(), 2)))
V = pd.DataFrame(rows).sort_values('share_theory_like', ascending=False); print(V.to_string(index=False)); V.to_csv(R + 'e63_venue_theory_like.csv', index=False)
pv = ALL.groupby(['venue', 'per']).apply(lambda g: pd.Series({'n': len(g), 'share_theory_like': (g.p >= thr).mean(), 'th_author_share': g.th_author.mean()})).round(3).reset_index(); pv.to_csv(R + 'e63_venue_period_theory_like.csv', index=False)
print(pv[pv.venue.isin(['SIGMOD', 'TODS', 'VLDB Journal', 'VLDB', 'PODS'])].to_string(index=False))
# independent check: does the (venue-label-free) score recover 'theory-author' within non-theory venues?
chk = []
for v in ['SIGMOD', 'VLDB', 'ICDE', 'EDBT', 'TODS', 'VLDB Journal']:
    g = ALL[ALL.venue == v]
    if g.th_author.nunique() > 1: chk.append(dict(venue=v, n=len(g), theory_author_papers=int(g.th_author.sum()), auc_score_vs_theory_author=round(roc_auc_score(g.th_author, g.p), 3), mean_p_theory_author=round(g.p[g.th_author == 1].mean(), 3), mean_p_other=round(g.p[g.th_author == 0].mean(), 3), maoc_theory_author=round(g.mean_age[g.th_author == 1].mean(), 2), maoc_other=round(g.mean_age[g.th_author == 0].mean(), 2)))
C2 = pd.DataFrame(chk); print(C2.to_string(index=False)); C2.to_csv(R + 'e63_theory_author_check.csv', index=False)
# bimodality: histogram of p for SIGMOD vs VLDB
for v in ['SIGMOD', 'VLDB', 'TODS']:
    h, _ = np.histogram(ALL.p[ALL.venue == v], bins=np.linspace(0, 1, 11)); print(v, 'p histogram (10 bins 0..1):', (h / h.sum()).round(3).tolist())
ALL[['venue', 'year', 'p', 'mean_age', 'n_refs', 'th_author', 'th_author_n']].to_csv(R + 'e63_paper_scores.csv')
