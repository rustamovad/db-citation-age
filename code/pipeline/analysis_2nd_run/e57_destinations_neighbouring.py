# Block A rerun with the tree-v2 grouping: venue-resolved pairs use the groups of e55 (neighbouring fields = data mining, AI, ML, web, IR, GIS by venue name; theory CS/statistics/maths; other outside);
# pairs with unclear/unknown venue take the title-step labels of e32 (D -> other DB, A -> neighbouring, N -> outside (not split), X -> unresolved). Inside-DB shares are identical to e32 by construction.
import sys, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
src = open('2nd_run_of_improving/src/e32_title_labels.py').read().split('\n'); k = [i for i, l in enumerate(src) if l.startswith('base = tally(P0)')][0]
ns = {'__name__': 'e32part'}; exec(compile('\n'.join(src[:k + 1]), 'e32part', 'exec'), ns)
D, base = ns['D'], ns['base']
S = 'scratch/'
G = pd.read_parquet(S + 'old_pairs_groups.parquet'); assert len(G) == len(D) and (G.dest.values == D.dest.values).all()
D = D.assign(main=G.main.values, nb=G.nb.values)
R = '2nd_run_of_improving/results/'; F = '2nd_run_of_improving/figures/'
NT = D[~D.dest.isin(['Unclear (books, preprints, general)', 'Unknown venue'])]
sysd = {'Systems venues': 'systems', 'Theory venues': 'theory', 'Journals (TODS, VLDB J.)': 'journals', 'Other DB venues': 'other_db_venue'}
rows = []
tot = D.groupby(['comm', 'period']).size()
for cm, pe, v in base:
    d = NT[(NT.comm == cm) & (NT.period == pe)]; n = tot.loc[(cm, pe)]; r = dict(comm=cm, period=pe, pairs=int(n))
    for kk, nm in sysd.items(): r[nm] = (d.dest == kk).sum() / n
    r['other_db_title'] = v[0] / n
    r['neighbouring_venue'] = (d.main == 'Neighbouring fields').sum() / n; r['neighbouring_title'] = v[1] / n
    r['theory_cs_stat_venue'] = (d.main == 'Theory CS, statistics, maths').sum() / n
    r['other_outside_venue'] = (d.main == 'Other outside (sciences, systems, engineering)').sum() / n; r['outside_title_unsplit'] = v[2] / n; r['unresolved'] = v[3] / n
    r['inside_DB'] = r['systems'] + r['theory'] + r['journals'] + r['other_db_venue'] + r['other_db_title']; r['neighbouring'] = r['neighbouring_venue'] + r['neighbouring_title']
    r['outside_total'] = r['theory_cs_stat_venue'] + r['other_outside_venue'] + r['outside_title_unsplit']; r['check_sum'] = r['inside_DB'] + r['neighbouring'] + r['outside_total'] + r['unresolved']
    r['neighbouring_among_resolved'] = r['neighbouring'] / (1 - r['unresolved']); r['inside_DB_among_resolved'] = r['inside_DB'] / (1 - r['unresolved']); rows.append(r)
Fn = pd.DataFrame(rows); Fn.round(4).to_csv(R + 'e57_destinations_neighbouring.csv', index=False)
old = pd.read_csv(R + 'e32_destinations_with_title_labels.csv').set_index(['comm', 'period']); Fi = Fn.set_index(['comm', 'period'])
print('check sums (should be 1):', Fi.check_sum.round(4).unique()); print('inside-DB identical to e32:', np.allclose(Fi.inside_DB.values, old.loc[Fi.index].inside_DB.values, atol=1e-4))
pd.set_option('display.width', 250)
out = (Fi[['systems', 'theory', 'journals', 'other_db_venue', 'other_db_title', 'neighbouring', 'theory_cs_stat_venue', 'other_outside_venue', 'outside_title_unsplit', 'unresolved', 'inside_DB', 'neighbouring_among_resolved']] * 100).round(1)
print(out.to_string()); print('\nold "adjacent" (e32) vs new neighbouring (%):'); print(pd.DataFrame({'adjacent_old': old.loc[Fi.index].adjacent * 100, 'neighbouring_new': Fi.neighbouring * 100}).round(1).to_string())
PL = ['1990-99', '2000-09', '2010-19', '2020-25']
cols = [('theory', 'Theory venues', '#5b2a86'), ('systems', 'Systems venues', '#d95f02'), ('journals', 'Journals (TODS, VLDB J.)', '#1b7837'), ('other_db_venue', 'Other DB venues', '#e0a030'), ('other_db_title', 'Other DB work (by title)', '#f2cf8a'), ('neighbouring', 'Neighbouring: data mining, AI, ML, web, IR', '#4a90c4'), ('theory_cs_stat_venue', 'Theory CS, statistics, maths', '#b9a3d3'), ('other_outside_venue', 'Other outside (venue)', '#777777'), ('outside_title_unsplit', 'Outside (by title)', '#aaaaaa'), ('unresolved', 'Unresolved', '#eeeeee')]
fig, ax = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={'width_ratios': [1.7, 1]}); x = 0; tk = []; tl = []
for cm in ['Theory', 'Systems', 'Journals']:
    for pe in PL:
        b = 0
        for kk, nm, cl in cols:
            v = Fi.loc[(cm, pe), kk] * 100; ax[0].bar(x, v, .8, bottom=b, color=cl, edgecolor='white', lw=.4, label=nm if x == 0 else None)
            if v > 6: ax[0].text(x, b + v / 2, f'{v:.0f}', ha='center', va='center', fontsize=7.5, color='white' if kk in ('theory', 'systems', 'journals', 'other_outside_venue', 'neighbouring') else 'black')
            b += v
        tk.append(x); tl.append(pe[:4] + ('s' if pe != '2020-25' else '-25')); x += 1
    x += .6
ax[0].set_xticks(tk); ax[0].set_xticklabels(tl, fontsize=7.5)
for xx, cm in [(1.5, 'Theory venues'), (6.1, 'Systems venues'), (10.7, 'Journals')]: ax[0].text(xx, -13, 'citing: ' + cm, ha='center', fontsize=9.5, fontweight='bold')
ax[0].set_ylim(0, 100); ax[0].set_ylabel('% of old references'); ax[0].set_title('(a) Where old references point', loc='left', fontsize=10.5)
h, l = ax[0].get_legend_handles_labels(); ax[0].legend(h, l, frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(.5, -.2), ncol=3)
for cm, cl in [('Theory', '#5b2a86'), ('Systems', '#d95f02'), ('Journals', '#1b7837')]:
    d = Fi.loc[cm].loc[PL]; ax[1].plot(range(4), d.neighbouring_among_resolved * 100, color=cl, marker='o', lw=2); ax[1].text(3.08, d.neighbouring_among_resolved.iloc[-1] * 100, 'citing ' + cm.lower(), color=cl, fontsize=8.5, va='center')
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(PL); ax[1].set_xlim(-.2, 4.4); ax[1].set_ylim(0, 30); ax[1].set_ylabel('% of old references in neighbouring fields (resolved)'); ax[1].set_title('(b) Neighbouring fields over time', loc='left', fontsize=10.5)
fig.suptitle('Old references of database papers, tree-v2 grouping', x=.01, ha='left', fontsize=11.5)
fig.text(.01, -.27, 'Neighbouring fields (data mining, AI, ML, web, IR, GIS) by venue name; pairs with unclear venue use title labels (adjacent = neighbouring, outside not split). Inside-DB shares are identical to the earlier figure.', fontsize=8)
fig.savefig(F + 'f_destinations_v3.png', dpi=170, bbox_inches='tight'); print('saved')
