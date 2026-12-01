# Follow-up to e58: age-only classifier within each period (no year), and the summary figure.
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
exec(open('2nd_run_of_improving/src/e58_classify_theory_systems.py').read().split('def models():')[0])   # reuse feature construction (D, SETS, AGE)
R = '2nd_run_of_improving/results/'
D['per'] = D.year.map(lambda y: '1990-99' if y < 2000 else '2000-09' if y < 2010 else '2010-19' if y < 2020 else '2020-25')
rows = []
for per in ['1990-99', '2000-09', '2010-19', '2020-25']:
    d = D[D.per == per]
    for sname in ['mean age only (mAoC)', 'age statistics + n_refs', 'pages + authors + year (no ages)', 'age + n_refs + year + pages + authors']:
        cols = [c for c in SETS[sname] if not (c == 'year' and False)]
        aucs = [roc_auc_score(d.y, cross_val_predict(HistGradientBoostingClassifier(max_iter=200, learning_rate=.05, class_weight='balanced', random_state=0), d[cols], d.y, cv=StratifiedKFold(5, shuffle=True, random_state=s), method='predict_proba')[:, 1]) for s in range(2)]
        rows.append(dict(period=per, features=sname, papers=len(d), theory=int(d.y.sum()), auc=round(np.mean(aucs), 3)))
W = pd.DataFrame(rows); W.to_csv(R + 'e59_classifier_within_period.csv', index=False); print(W.pivot(index='features', columns='period', values='auc').to_string())
cv = pd.read_csv(R + 'e58_classifier_cv.csv'); gb = cv[cv.model == 'gradient boosting'].set_index('features').auc
order = ['n_refs only', 'year only', 'mean age only (mAoC)', 'age statistics', 'age statistics + n_refs', 'age + n_refs + year', 'pages + authors + year (no ages)', 'age + n_refs + year + pages + authors']
fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={'width_ratios': [1.4, 1]})
cols_ = ['#bbbbbb', '#bbbbbb', '#d95f02', '#d95f02', '#d95f02', '#d95f02', '#4a90c4', '#4a90c4']
ax[0].barh(range(len(order)), [gb[o] for o in order], color=cols_); ax[0].set_yticks(range(len(order))); ax[0].set_yticklabels(order, fontsize=9); ax[0].invert_yaxis(); ax[0].axvline(.5, color='k', lw=1, ls='--'); ax[0].set_xlim(.45, 1); ax[0].set_xlabel('AUC (0.5 = chance, 1 = perfect), 5-fold CV, gradient boosting')
for i, o in enumerate(order): ax[0].text(gb[o] + .005, i, f'{gb[o]:.2f}', va='center', fontsize=9)
ax[0].set_title('(a) Theory vs systems paper: how well do features tell them apart?', loc='left', fontsize=10.5)
for sname, c_, lab in [('mean age only (mAoC)', '#d95f02', 'mean age only'), ('age statistics + n_refs', '#a03a00', 'age statistics + n_refs'), ('pages + authors + year (no ages)', '#4a90c4', 'pages + authors + year (no ages)')]:
    d_ = W[W.features == sname]; ax[1].plot(range(4), d_.auc, marker='o', lw=2, color=c_, label=lab)
ax[1].axhline(.5, color='k', lw=1, ls='--'); ax[1].set_xticks(range(4)); ax[1].set_xticklabels(['1990-99', '2000-09', '2010-19', '2020-25']); ax[1].set_ylim(.45, 1); ax[1].set_ylabel('AUC within the period'); ax[1].legend(frameon=False, fontsize=8.5, loc='upper left'); ax[1].set_title('(b) Within each period (no year feature)', loc='left', fontsize=10.5)
fig.suptitle('Can age metadata alone tell a theory paper (PODS, ICDT) from a systems paper (SIGMOD, VLDB, ICDE, EDBT, CIDR)?', x=.01, ha='left', fontsize=11.5)
fig.text(.01, -.03, '1,779 theory and 18,132 systems papers with at least 5 references; theory papers are 9% of the sample, so accuracy alone is misleading (always answering "systems" is 91% accurate).', fontsize=8.5)
fig.savefig('2nd_run_of_improving/figures/f_classifier_theory_systems.png', dpi=160, bbox_inches='tight'); print('saved')
