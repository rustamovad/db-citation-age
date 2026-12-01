# 2020-25 only: how useful is an age-only theory/systems classifier? Precision, recall, confusion at a balanced-accuracy threshold, and top-decile lift. 5-fold CV, model trained and tested within 2020-25.
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix
exec(open('2nd_run_of_improving/src/e58_classify_theory_systems.py').read().split('def models():')[0])
R = '2nd_run_of_improving/results/'
d = D[D.year >= 2020].copy(); print('2020-25: papers', len(d), 'theory', int(d.y.sum()), f'({d.y.mean():.1%})')
rows = []
for name, cols in [('mean age only (mAoC)', ['mean_age']), ('age statistics only (no reference count)', AGE), ('age statistics + n_refs', AGE + ['n_refs'])]:
    p = np.mean([cross_val_predict(HistGradientBoostingClassifier(max_iter=200, learning_rate=.05, class_weight='balanced', random_state=0), d[cols], d.y, cv=StratifiedKFold(5, shuffle=True, random_state=s), method='predict_proba')[:, 1] for s in range(3)], axis=0)
    ts = np.quantile(p, np.linspace(.05, .95, 91)); t = ts[np.argmax([balanced_accuracy_score(d.y, p >= t_) for t_ in ts])]; pred = p >= t
    tn, fp, fn, tp = confusion_matrix(d.y, pred).ravel(); top = d.y.values[np.argsort(-p)[:int(.1 * len(d))]].mean()
    rows.append(dict(features=name, auc=round(roc_auc_score(d.y, p), 3), threshold_flags_share=round(pred.mean(), 3), recall_theory=round(tp / (tp + fn), 3), precision_theory=round(tp / (tp + fp), 3), specificity=round(tn / (tn + fp), 3), tp=tp, fp=fp, fn=fn, tn=tn, theory_share_in_top10pct=round(top, 3), base_rate=round(d.y.mean(), 3)))
W = pd.DataFrame(rows); W.to_csv(R + 'e60_classifier_2020_25.csv', index=False); print(W.T.to_string())
