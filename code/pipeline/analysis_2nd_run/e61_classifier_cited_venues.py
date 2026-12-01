# Theory (PODS, ICDT) vs systems (SIGMOD, VLDB, ICDE, EDBT, CIDR) paper: add 'which venues does the paper cite' (shares of its old references per cited-venue group) to the age features.
# Cited-venue groups come from e55 (old reference pairs only). Evaluation: repeated CV, time-forward split, 2020-25 precision/recall. Ground truth = citing venue.
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, confusion_matrix
from sklearn.inspection import permutation_importance
exec(open('2nd_run_of_improving/src/e58_classify_theory_systems.py').read().split('def models():')[0])
R = '2nd_run_of_improving/results/'; S = 'scratch/'
G = pd.read_parquet(S + 'old_pairs_groups.parquet'); G['grp'] = np.select([G.venue9.isin(['PODS', 'ICDT']), G.venue9.isin(['SIGMOD', 'VLDB', 'ICDE', 'EDBT', 'CIDR']), G.venue9.isin(['TODS', 'VLDB Journal']), G.dest == 'Other DB venues', G.nb.eq('Theoretical computer science'), G.nb.eq('Statistics & mathematics'), G.nb.eq('Machine learning'), G.nb.eq('Artificial intelligence & NLP, vision'), G.nb.eq('Data mining'), G.nb.isin(['Web & semantic web', 'Information retrieval & recommenders', 'Spatial / GIS']), G.dest.eq('Unclear (books, preprints, general)'), G.dest.eq('Unknown venue')],
    ['c_theory_venues', 'c_systems_venues', 'c_journals', 'c_other_db', 'c_theory_cs', 'c_stats_math', 'c_ml', 'c_ai', 'c_datamining', 'c_web_ir_gis', 'c_unclear', 'c_unknown'], default='c_other_outside')
CV = pd.crosstab(G.citing_pid, G.grp, normalize='index'); CV['n_old'] = G.groupby('citing_pid').size()
for v_ in ['PODS', 'ICDT', 'SIGMOD', 'VLDB', 'ICDE']: CV['s_' + v_] = (G.venue9.eq(v_)).groupby(G.citing_pid).mean()
D = D.join(CV); CVC = [c for c in CV.columns if c != 'n_old'] + ['n_old']
print('papers with cited-venue features', int(D.c_systems_venues.notna().sum()), 'of', len(D))
SETS2 = {'ages (stats + n_refs)': AGE + ['n_refs'], 'cited venues only': CVC, 'ages + cited venues': AGE + ['n_refs'] + CVC, 'ages + cited venues + year': AGE + ['n_refs'] + CVC + ['year'], 'ages + cited venues + pages + authors + year': AGE + ['n_refs'] + CVC + ['year', 'pages_n', 'n_authors']}
mk = lambda: HistGradientBoostingClassifier(max_iter=250, learning_rate=.05, class_weight='balanced', random_state=0)
rows = []; PRED = {}
for name, cols in SETS2.items():
    p = np.mean([cross_val_predict(mk(), D[cols], D.y, cv=StratifiedKFold(5, shuffle=True, random_state=s), method='predict_proba')[:, 1] for s in range(2)], axis=0); PRED[name] = p
    ts = np.quantile(p, np.linspace(.05, .95, 91)); t = ts[np.argmax([balanced_accuracy_score(D.y, p >= t_) for t_ in ts])]
    rows.append(dict(features=name, auc=round(roc_auc_score(D.y, p), 3), pr_auc=round(average_precision_score(D.y, p), 3), balanced_acc=round(balanced_accuracy_score(D.y, p >= t), 3)))
A = pd.DataFrame(rows); A.to_csv(R + 'e61_classifier_cited_venues_cv.csv', index=False); print('\nall years, 5-fold CV (base rate %.3f)' % D.y.mean()); print(A.to_string(index=False))
per = D.year.map(lambda y: '1990-99' if y < 2000 else '2000-09' if y < 2010 else '2010-19' if y < 2020 else '2020-25')
pr = []
for name in ['ages (stats + n_refs)', 'cited venues only', 'ages + cited venues']:
    p = PRED[name]; pr.append(dict(features=name, **{k: round(roc_auc_score(D.y[per == k], p[(per == k).values]), 3) for k in ['1990-99', '2000-09', '2010-19', '2020-25']}))
print('\nAUC by period (CV predictions, model trained on all periods)'); print(pd.DataFrame(pr).to_string(index=False))
# time-forward
tf = []
for nm, tr, te in [('train <=2009 -> test 2010-25', D.year <= 2009, D.year >= 2010), ('train <=2014 -> test 2020-25', D.year <= 2014, D.year >= 2020)]:
    for name in ['ages (stats + n_refs)', 'cited venues only', 'ages + cited venues']:
        cols = SETS2[name]; m = mk().fit(D.loc[tr, cols], D.y[tr]); p = m.predict_proba(D.loc[te, cols])[:, 1]; tf.append(dict(split=nm, features=name, auc=round(roc_auc_score(D.y[te], p), 3)))
TF = pd.DataFrame(tf); TF.to_csv(R + 'e61_classifier_cited_venues_timesplit.csv', index=False); print('\ntime-forward'); print(TF.to_string(index=False))
# 2020-25 precision / recall
d = D[D.year >= 2020]; out = []
for name in ['ages (stats + n_refs)', 'cited venues only', 'ages + cited venues', 'ages + cited venues + pages + authors + year']:
    cols = SETS2[name]; p = np.mean([cross_val_predict(mk(), d[cols], d.y, cv=StratifiedKFold(5, shuffle=True, random_state=s), method='predict_proba')[:, 1] for s in range(2)], axis=0)
    ts = np.quantile(p, np.linspace(.05, .95, 91)); t = ts[np.argmax([balanced_accuracy_score(d.y, p >= t_) for t_ in ts])]; pred = p >= t; tn, fp, fn, tp = confusion_matrix(d.y, pred).ravel()
    out.append(dict(features=name, auc=round(roc_auc_score(d.y, p), 3), flagged_share=round(pred.mean(), 3), recall=round(tp / (tp + fn), 3), precision=round(tp / (tp + fp), 3), top10pct_theory_share=round(d.y.values[np.argsort(-p)[:int(.1 * len(d))]].mean(), 3)))
O = pd.DataFrame(out); O.to_csv(R + 'e61_classifier_cited_venues_2020_25.csv', index=False); print('\n2020-25 only (theory = %.1f%% of %d papers)' % (d.y.mean() * 100, len(d))); print(O.to_string(index=False))
cols = SETS2['ages + cited venues']; idx = np.random.RandomState(1).rand(len(D)) < .7; m = mk().fit(D.loc[idx, cols], D.y[idx])
pi = permutation_importance(m, D.loc[~idx, cols], D.y[~idx], scoring='roc_auc', n_repeats=8, random_state=0); print('\npermutation importance, ages + cited venues'); print(pd.Series(pi.importances_mean, index=cols).sort_values(ascending=False).round(3).head(10).to_string())
