# Age/year metadata only: does (a) equal class sizes in training, (b) hyper-parameter tuning (nested CV), (c) richer age features improve theory-vs-systems classification?
# Labels, papers, base age features as e58. Richer features: age histogram bins, cited-year decade shares, skew. Evaluation always on untouched test folds with the natural class mix.
import pandas as pd, numpy as np, warnings, time; warnings.filterwarnings('ignore')
from scipy.stats import skew
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, confusion_matrix
exec(open('2nd_run_of_improving/src/e58_classify_theory_systems.py').read().split('def models():')[0])
R = '2nd_run_of_improving/results/'
# richer age features from the same reference rows
Cc = C[C.citing_pid.isin(D.index)].copy(); Cc['cy'] = Cc.cited_year
bins = [(0, 1), (2, 3), (4, 5), (6, 9), (10, 14), (15, 19), (20, 29), (30, 49), (50, 100)]
H = pd.DataFrame({f'bin_{a}_{b}': Cc.groupby('citing_pid').aoc.apply(lambda s, a=a, b=b: ((s >= a) & (s <= b)).mean()) for a, b in bins})
dec = [(0, 1969), (1970, 1979), (1980, 1989), (1990, 1999), (2000, 2009), (2010, 2019), (2020, 2030)]
Hd = pd.DataFrame({f'cy_{a}_{b}': Cc.groupby('citing_pid').cy.apply(lambda s, a=a, b=b: ((s >= a) & (s <= b)).mean()) for a, b in dec})
sk = Cc.groupby('citing_pid').aoc.apply(lambda s: skew(s) if len(s) > 2 else np.nan).rename('skew_age')
D = D.join(H).join(Hd).join(sk); BIN = list(H.columns); DEC = list(Hd.columns)
BASE = AGE + ['n_refs']; RICH = BASE + BIN + ['skew_age']; RICHY = RICH + DEC
mk = lambda **k: HistGradientBoostingClassifier(**{**dict(max_iter=300, learning_rate=.05, class_weight='balanced', random_state=0), **k})
grid = dict(learning_rate=[.02, .05, .1], max_iter=[100, 200, 400], max_depth=[2, 3, 4, 6, None], min_samples_leaf=[10, 20, 50, 100], l2_regularization=[0, .1, 1, 10], max_leaf_nodes=[8, 15, 31])
def run(d, cols, tune=False, undersample=None, seed=0, label=''):
    y = d.y.values; X = d[cols].reset_index(drop=True); y = pd.Series(y); p = np.zeros(len(d)); t0 = time.time()
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)):
        rng = np.random.RandomState(seed + k)
        if undersample:   # keep all theory, sample systems to undersample x theory count
            pos = tr[y[tr] == 1]; neg = rng.choice(tr[y[tr] == 0], size=min(len(pos) * undersample, (y[tr] == 0).sum()), replace=False); tr = np.concatenate([pos, neg])
        if tune: m = RandomizedSearchCV(mk(), grid, n_iter=10, cv=StratifiedKFold(3, shuffle=True, random_state=k), scoring='roc_auc', random_state=k, n_jobs=1).fit(X.iloc[tr], y[tr]).best_estimator_
        else: m = mk(class_weight=None if undersample else 'balanced').fit(X.iloc[tr], y[tr])
        p[te] = m.predict_proba(X.iloc[te])[:, 1]
    ts = np.quantile(p, np.linspace(.05, .95, 91)); t = ts[np.argmax([balanced_accuracy_score(y, p >= t_) for t_ in ts])]; tn, fp, fn, tp = confusion_matrix(y, p >= t).ravel()
    return dict(setting=label, auc=round(roc_auc_score(y, p), 3), pr_auc=round(average_precision_score(y, p), 3), recall=round(tp / (tp + fn), 3), precision=round(tp / (tp + fp), 3), seconds=int(time.time() - t0))
exps = [('baseline: age stats + n_refs, balanced weights', BASE, dict()), ('equal classes in training (1:1 undersampling)', BASE, dict(undersample=1)), ('3:1 undersampling', BASE, dict(undersample=3)), ('tuned (random search, 10 draws, nested)', BASE, dict(tune=True)),
        ('richer ages (histogram bins + skew)', RICH, dict()), ('richer ages + cited-year decades', RICHY, dict()), ('richer ages + cited-year decades, tuned', RICHY, dict(tune=True)), ('richer ages + decades + year, tuned', RICHY + ['year'], dict(tune=True))]
out = []
for scope, d in [('all years', D), ('2020-25 only', D[D.year >= 2020])]:
    for name, cols, kw in exps:
        r = run(d, cols, label=name, **kw); r['scope'] = scope; out.append(r); print(scope, '|', r, flush=True)
O = pd.DataFrame(out)[['scope', 'setting', 'auc', 'pr_auc', 'recall', 'precision', 'seconds']]; O.to_csv(R + 'e62_age_only_improvements.csv', index=False); print('\n', O.to_string(index=False)); print('DONE')
