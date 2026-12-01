# Tree of old references (cited >=10 years before the citing paper): inside/outside the database field, theory vs systems venues, and a donut of the nine venues.
# Unit: reference-work pairs (one per citing paper and cited work), 195,961 old pairs. Needs scratchpad parquet written by the e31 prefix (venue9 column).
import pandas as pd, numpy as np, re, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
S = 'scratch/'
D = pd.read_parquet(S + 'old_pairs_v9.parquet'); N = len(D)
TH = re.compile(r'journal of the acm|\bstoc\b|theory of computing|siam journal on computing|journal of computer and system|theoretical computer science|\bfocs\b|foundations of computer science|\bsoda\b|discrete algorithms|information processing letters|acta informatica|journal of algorithms|algorithmica|information and (computation|control)|\bicalp\b|combinatorica|computational geometry|journal of symbolic logic|\blics\b|siam journal on discrete', re.I)
out = D[D.dest == 'Outside DB']; tcs = out.cited_venue.astype(str).str.contains(TH).sum()
n9 = D.venue9.value_counts()
cnt = {'Theory (PODS, ICDT)': int(n9.get('PODS', 0) + n9.get('ICDT', 0)), 'Systems (SIGMOD, VLDB, ICDE, EDBT, CIDR)': int(sum(n9.get(v, 0) for v in ['SIGMOD', 'VLDB', 'ICDE', 'EDBT', 'CIDR'])), 'Journals (TODS, VLDB Journal)': int(n9.get('TODS', 0) + n9.get('VLDB Journal', 0))}
dd = D.dest.value_counts()
rows = [('Old references (all)', N), ('Nine venues', sum(cnt.values())), *cnt.items(), ('Other database venues', int(dd['Other DB venues'])), ('Adjacent (mining, web, IR)', int(dd['Adjacent areas'])), ('Outside database', int(dd['Outside DB'])), ('  of which theoretical CS (JACM, STOC, SICOMP, FOCS...)', int(tcs)), ('Unclear (books, preprints)', int(dd['Unclear (books, preprints, general)'])), ('Unknown venue', int(dd['Unknown venue']))]
T = pd.DataFrame(rows, columns=['group', 'pairs']); T['share'] = (T.pairs / N).round(4); T.to_csv('2nd_run_of_improving/results/e50_old_tree.csv', index=False); print(T.to_string())
by = D[D.venue9.notna()].groupby(['comm', 'venue9']).size().unstack(0).fillna(0).astype(int); print(by)
# ---- figure
C = {'Theory': '#5b2a86', 'Systems': '#d95f02', 'Journals': '#1b7837', 'Other': '#e0a030', 'Adj': '#8aa6c1', 'Out': '#777777', 'Unc': '#cfcfcf'}
fig = plt.figure(figsize=(15, 8.2)); ax = fig.add_axes([0, 0, 0.62, 1]); ax.axis('off'); ax.set_xlim(0, 10.6); ax.set_ylim(0, 10)
def box(x, y, w, h, t, col, tc='white'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.12', fc=col, ec='none')); ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', color=tc, fontsize=10.5, fontweight='bold', linespacing=1.25)
def pct(k): return f'{k / N:.1%}'
box(0.1, 4.4, 2.3, 1.3, f'Old references\n{N:,}\n(cited 10+ years ago)', '#333333')
ys = {'nine': 8.0, 'other': 6.7, 'adj': 5.6, 'out': 4.2, 'unc': 2.5, 'unk': 1.3}
lab = {'nine': ('Nine venues', sum(cnt.values()), '#444444'), 'other': ('Other database venues', dd['Other DB venues'], C['Other']), 'adj': ('Adjacent (mining, web, IR)', dd['Adjacent areas'], C['Adj']), 'out': ('Outside database', dd['Outside DB'], C['Out']), 'unc': ('Books, preprints (unclear)', dd['Unclear (books, preprints, general)'], '#9a9a9a'), 'unk': ('Unknown venue', dd['Unknown venue'], '#bbbbbb')}
for k, y in ys.items():
    t, v, col = lab[k]; box(3.2, y, 3.3, 0.9, f'{t}\n{v:,}  ({pct(v)})', col); ax.annotate('', xy=(3.2, y + 0.45), xytext=(2.4, 5.05), arrowprops=dict(arrowstyle='-', color='#999999', lw=1))
sub = [('Systems venues', cnt['Systems (SIGMOD, VLDB, ICDE, EDBT, CIDR)'], C['Systems'], 8.95), ('Theory venues', cnt['Theory (PODS, ICDT)'], C['Theory'], 8.0), ('Journals', cnt['Journals (TODS, VLDB Journal)'], C['Journals'], 7.05)]
for t, v, col, y in sub:
    box(7.3, y - 0.2, 2.8, 0.8, f'{t}\n{v:,}  ({pct(v)})', col); ax.annotate('', xy=(7.3, y + 0.2), xytext=(6.5, 8.45), arrowprops=dict(arrowstyle='-', color='#999999', lw=1))
box(7.3, 3.8, 3.2, 0.8, f'of which theoretical CS:\nJACM, STOC, SICOMP...\n{tcs:,} ({tcs / N:.1%})', '#555555'); ax.annotate('', xy=(7.3, 4.2), xytext=(6.5, 4.65), arrowprops=dict(arrowstyle='-', color='#999999', lw=1))
ax.text(0.1, 9.75, 'Where do old references go?', fontsize=14, fontweight='bold')
ax2 = fig.add_axes([0.64, 0.3, 0.34, 0.6])
order = [('SIGMOD', 'Systems'), ('VLDB', 'Systems'), ('ICDE', 'Systems'), ('EDBT', 'Systems'), ('CIDR', 'Systems'), ('PODS', 'Theory'), ('ICDT', 'Theory'), ('TODS', 'Journals'), ('VLDB Journal', 'Journals')]
vals = [int(n9[v]) for v, _ in order]; shade = {'Systems': plt.cm.Oranges, 'Theory': plt.cm.Purples, 'Journals': plt.cm.Greens}
cols = [shade[g](0.85 - 0.12 * i) for i, (v, g) in enumerate([(v, g) for v, g in order if g == 'Systems'])] + [shade['Theory'](0.85), shade['Theory'](0.55), shade['Journals'](0.85), shade['Journals'](0.55)]
tot = sum(vals); ax2.pie(vals, labels=None, colors=cols, startangle=90, counterclock=False, wedgeprops=dict(width=0.42, edgecolor='white'), textprops=dict(fontsize=9.5), labeldistance=1.12)
ax2.legend([f'{v}  {n / tot:.0%}' for (v, g), n in zip(order, vals)], loc='lower center', bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=10)
ax2.text(0, 0, f'{tot:,}\nreferences\nto the nine\nvenues', ha='center', va='center', fontsize=10); ax2.set_title('Which of the nine venues?', fontsize=13, fontweight='bold')
fig.text(0.01, 0.008, 'Unit: reference-work pairs, 195,961 old pairs, main-track papers 1990-2025. Venue labels of cited works are partly model-identified (see Data section); theoretical-CS venues are counted by name.', fontsize=8.5, color='#555555')
fig.savefig('2nd_run_of_improving/figures/f_old_tree.png', dpi=170); print('saved')
