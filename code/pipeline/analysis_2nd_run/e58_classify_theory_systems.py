# Can a classifier tell a theory paper (PODS, ICDT) from a systems paper (SIGMOD, VLDB, ICDE, EDBT, CIDR) from age/year metadata alone?
# Ground truth = the venue. Features: per-paper reference-age statistics (mean, median, sd, quantiles, shares), reference count, publication year, optionally pages and author count.
# Evaluation: 5x repeated stratified CV; ablations; time-forward splits (train early, test late); per-period AUC; permutation importance; application to the journals (no ground truth).
import pandas as pd, numpy as np, re, warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, f1_score
from sklearn.inspection import permutation_importance
R = '2nd_run_of_improving/results/'
P = pd.read_parquet('data/clean/papers.parquet').drop_duplicates('dblp_key'); P = P[P.track == 'main'].set_index('dblp_key')
C = pd.read_parquet('data/clean/citations_recovered.parquet'); C = C[C.citing_pid.isin(P.index) & (C.aoc >= 0) & (C.aoc <= 100)]
g = C.groupby('citing_pid').aoc
F = pd.DataFrame({'n_refs': g.size(), 'mean_age': g.mean(), 'median_age': g.median(), 'sd_age': g.std(), 'p10': g.quantile(.1), 'p25': g.quantile(.25), 'p75': g.quantile(.75), 'p90': g.quantile(.9), 'max_age': g.max(),
                  'share_old10': g.apply(lambda s: (s >= 10).mean()), 'share_20plus': g.apply(lambda s: (s >= 20).mean()), 'share_30plus': g.apply(lambda s: (s >= 30).mean()), 'share_le2': g.apply(lambda s: (s <= 2).mean()), 'share_le5': g.apply(lambda s: (s <= 5).mean())})
F = F[F.n_refs >= 5].join(P[['venue', 'year', 'pages', 'authors']])
def npages(s):
    m = re.match(r'(\d+)-(\d+)$', str(s)); return int(m.group(2)) - int(m.group(1)) + 1 if m else np.nan
F['pages_n'] = F.pages.map(npages); F['n_authors'] = F.authors.map(lambda a: len(a) if hasattr(a, '__len__') and not isinstance(a, str) else (len(str(a).split(';')) if pd.notna(a) else np.nan))
TH, SY = ['PODS', 'ICDT'], ['SIGMOD', 'VLDB', 'ICDE', 'EDBT', 'CIDR']
D = F[F.venue.isin(TH + SY)].copy(); D['y'] = D.venue.isin(TH).astype(int); J = F[F.venue.isin(['TODS', 'VLDB Journal'])].copy()
print('missing values per feature:', D[['year','pages_n','n_authors','sd_age']].isna().sum().to_dict()); print('papers with >=5 refs: theory', int(D.y.sum()), 'systems', int((1 - D.y).sum()), 'baseline (all systems) accuracy', round(1 - D.y.mean(), 3))
AGE = ['mean_age', 'median_age', 'sd_age', 'p10', 'p25', 'p75', 'p90', 'max_age', 'share_old10', 'share_20plus', 'share_30plus', 'share_le2', 'share_le5']
SETS = {'year only': ['year'], 'n_refs only': ['n_refs'], 'mean age only (mAoC)': ['mean_age'], 'age statistics': AGE, 'age statistics + n_refs': AGE + ['n_refs'], 'age + n_refs + year': AGE + ['n_refs', 'year'], 'age + n_refs + year + pages + authors': AGE + ['n_refs', 'year', 'pages_n', 'n_authors'], 'pages + authors + year (no ages)': ['pages_n', 'n_authors', 'year']}
def models():
    return {'logistic': make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced')), 'gradient boosting': HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight='balanced', random_state=0)}
def best_thr(y, p):   # threshold maximising balanced accuracy on the scores given
    ts = np.quantile(p, np.linspace(.05, .95, 91)); return ts[np.argmax([balanced_accuracy_score(y, p >= t) for t in ts])]
rows = []; cvp = {}
for sname, cols in SETS.items():
    X = D[cols]; y = D.y.values
    for mname, mdl in models().items():
        aucs, aps, bas = [], [], []; P_all = np.zeros(len(D)); cnt = 0
        for rep in range(3):
            p = cross_val_predict(mdl, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=rep), method='predict_proba')[:, 1]
            aucs.append(roc_auc_score(y, p)); aps.append(average_precision_score(y, p)); bas.append(balanced_accuracy_score(y, p >= best_thr(y, p))); P_all += p; cnt += 1
        cvp[(sname, mname)] = P_all / cnt
        rows.append(dict(features=sname, model=mname, auc=np.mean(aucs), auc_sd=np.std(aucs), pr_auc=np.mean(aps), balanced_acc=np.mean(bas)))
T = pd.DataFrame(rows).round(3); T.to_csv(R + 'e58_classifier_cv.csv', index=False); print('\n5-fold CV x3 (theory = positive class; PR-AUC baseline = %.3f)' % D.y.mean()); print(T.to_string(index=False))
# time-forward splits
tf = []
for name, tr, te in [('train <=2009, test 2010-25', D.year <= 2009, D.year >= 2010), ('train <=2014, test 2015-25', D.year <= 2014, D.year >= 2015), ('train 1990-2009, test 2020-25', D.year <= 2009, D.year >= 2020)]:
    for sname in ['mean age only (mAoC)', 'age + n_refs', 'age statistics + n_refs', 'age + n_refs + year']:
        if sname not in SETS: continue
    for sname in ['mean age only (mAoC)', 'age statistics + n_refs', 'age + n_refs + year']:
        cols = SETS[sname]; mdl = models()['gradient boosting']; mdl.fit(D.loc[tr, cols], D.y[tr]); p = mdl.predict_proba(D.loc[te, cols])[:, 1]
        tf.append(dict(split=name, features=sname, n_test=int(te.sum()), theory_share_test=round(D.y[te].mean(), 3), auc=round(roc_auc_score(D.y[te], p), 3), pr_auc=round(average_precision_score(D.y[te], p), 3)))
TF = pd.DataFrame(tf); TF.to_csv(R + 'e58_classifier_timesplit.csv', index=False); print('\ntime-forward splits (gradient boosting)'); print(TF.to_string(index=False))
# per-period AUC of the best CV model
best = ('age + n_refs + year', 'gradient boosting'); p = cvp[best]
per = D.year.map(lambda y: '1990-99' if y < 2000 else '2000-09' if y < 2010 else '2010-19' if y < 2020 else '2020-25')
pp = pd.DataFrame([dict(period=k, papers=int((per == k).sum()), theory=int(D.y[per == k].sum()), auc=round(roc_auc_score(D.y[per == k], p[(per == k).values]), 3)) for k in ['1990-99', '2000-09', '2010-19', '2020-25']]); print('\nper-period AUC (CV, %s)' % (best,)); print(pp.to_string(index=False)); pp.to_csv(R + 'e58_classifier_by_period.csv', index=False)
# within-venue-type: does it split SIGMOD/VLDB (systems) vs PODS only?
for v_ in ['SIGMOD', 'VLDB', 'ICDE', 'EDBT', 'CIDR', 'PODS', 'ICDT']:
    m_ = (D.venue == v_).values; print(f'  mean predicted theory-probability, {v_}: {p[m_].mean():.3f}')
# permutation importance, age+n_refs+year, gradient boosting trained on a 70/30 split
cols = SETS['age + n_refs + year']; idx = np.random.RandomState(1).rand(len(D)) < .7; mdl = models()['gradient boosting'].fit(D.loc[idx, cols], D.y[idx])
pi = permutation_importance(mdl, D.loc[~idx, cols], D.y[~idx], scoring='roc_auc', n_repeats=10, random_state=0); imp = pd.Series(pi.importances_mean, index=cols).sort_values(ascending=False); print('\npermutation importance (drop in AUC):'); print(imp.round(3).head(8).to_string()); imp.round(4).to_csv(R + 'e58_classifier_importance.csv')
# application: journals (no ground truth)
mdl_all = models()['gradient boosting'].fit(D[cols], D.y); J['p_theory'] = mdl_all.predict_proba(J[cols])[:, 1]
Jp = J.groupby('venue').p_theory.describe()[['count', 'mean', '25%', '50%', '75%']]; print('\njournal papers: predicted theory-probability'); print(Jp.round(3).to_string())
J['period'] = J.year.map(lambda y: '1990-99' if y < 2000 else '2000-09' if y < 2010 else '2010-19' if y < 2020 else '2020-25'); print(J.groupby(['venue', 'period']).p_theory.mean().unstack().round(3).to_string())
print('\nshare of journal papers with p_theory >= 0.5:', J.groupby('venue').p_theory.apply(lambda s: round((s >= .5).mean(), 3)).to_dict())
