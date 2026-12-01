# Tree of old references (v2): in database = nine venues + named other DB venues; neighbouring fields = data mining, AI, ML, web, IR (GIS); beside it two donuts.
# Needs scratchpad old_pairs_groups.parquet written by e55 (groups assigned by venue-name keywords for neighbouring/outside/unclear; heuristic).
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
S = 'scratch/'
D = pd.read_parquet(S + 'old_pairs_groups.parquet'); N = len(D); m = D.main.value_counts(); dd = D.dest.value_counts(); n9 = D.venue9.value_counts(); nb = D[D.main == 'Neighbouring fields'].nb.value_counts()
sysv, thv, jv = ['SIGMOD', 'VLDB', 'ICDE', 'EDBT', 'CIDR'], ['PODS', 'ICDT'], ['TODS', 'VLDB Journal']
cnt = {'sys': sum(int(n9.get(v, 0)) for v in sysv), 'th': sum(int(n9.get(v, 0)) for v in thv), 'jn': sum(int(n9.get(v, 0)) for v in jv), 'od': int(dd['Other DB venues'])}
def pct(k): return f'{k:,}  ({k / N:.1%})'
fig = plt.figure(figsize=(17, 10)); ax = fig.add_axes([0, 0, 0.64, 1]); ax.axis('off'); ax.set_xlim(0, 10.4); ax.set_ylim(0, 10.4)
def box(x, y, w, h, t, col, tc='white', fs=10, bold=True):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle='round,pad=0.02,rounding_size=0.1', fc=col, ec='none')); ax.text(x + w / 2, y, t, ha='center', va='center', color=tc, fontsize=fs, fontweight='bold' if bold else 'normal', linespacing=1.2)
def line(x0, y0, x1, y1): ax.plot([x0, x1], [y0, y1], color='#999999', lw=1, zorder=0)
ax.text(0.1, 10.1, 'Where do old references go?', fontsize=15, fontweight='bold')
root = (0.1, 5.2, 2.2, 1.3); box(*root[:2], 2.2, 1.3, f'Old references\n{N:,}\n(cited 10+ years ago)', '#333333')
L1 = [('In database', m['In database'], '#1f5fa8', 8.6), ('Neighbouring fields\n(AI, ML, web, IR...)', m['Neighbouring fields'], '#d95f02', 5.9), ('Theory CS, statistics,\nmathematics', m['Theory CS, statistics, maths'], '#5b2a86', 3.9), ('Other outside\n(sciences, systems, engineering)', m['Other outside (sciences, systems, engineering)'], '#777777', 2.9), ('Unclear\n(publisher, series, general outlet)', m['Unclear (books, series, preprints)'], '#9a9a9a', 1.85), ('Unknown venue', m['Unknown venue'], '#bbbbbb', 0.75)]
for t, v, col, y in L1:
    box(3.0, y, 3.1, 0.8, f'{t}\n{int(v):,}  ({v / N:.1%})', col, fs=9.5); line(2.3, 5.85, 3.0, y)
L2 = [('Systems venues\nSIGMOD, VLDB, ICDE, EDBT, CIDR', cnt['sys'], '#d95f02', 9.55, 8.6), ('Theory venues\nPODS, ICDT', cnt['th'], '#5b2a86', 8.85, 8.6), ('Journals\nTODS, VLDB Journal', cnt['jn'], '#1b7837', 8.15, 8.6), ('Other database venues\nTKDE, Information Systems, Data Eng. Bull., DB books', cnt['od'], '#e0a030', 7.45, 8.6)]
for t, v, col, y, py in L2:
    box(6.8, y, 3.5, 0.62, f'{t}\n{pct(int(v))}', col, fs=8.3); line(6.1, py, 6.8, y)
NB = [('Data mining (KDD, ICDM, SDM)', 'Data mining'), ('AI, NLP, vision (IJCAI, AAAI, ACL)', 'Artificial intelligence & NLP, vision'), ('Machine learning (ICML, NeurIPS, JMLR)', 'Machine learning'), ('Web, semantic web (WWW, WSDM)', 'Web & semantic web'), ('Information retrieval, recommenders (SIGIR, CIKM)', 'Information retrieval & recommenders'), ('Spatial, GIS (SIGSPATIAL)', 'Spatial / GIS')]
for i, (t, k) in enumerate(NB):
    y = 6.7 - 0.4 * i; box(6.8, y, 3.5, 0.34, f'{t}   {int(nb[k]):,} ({nb[k] / N:.1%})', '#f4a259', tc='#222222', fs=7.8, bold=False); line(6.1, 5.9, 6.8, y)
for t, y in [('JACM, STOC, SICOMP, FOCS, SODA;\nstatistics, mathematics', 3.9), ('Nature, Science, operating systems,\nnetworks, operations research', 2.9), ('Lecture Notes in CS, Springer/Elsevier\ne-books, CACM, repositories, reports', 1.85), ('web pages, parsing fragments, venue not found', 0.75)]:
    box(6.8, y, 3.5, 0.62, t, '#eeeeee', tc='#333333', fs=8, bold=False); line(6.1, y, 6.8, y)
def donut(rect, labels, vals, cols, title):
    a = fig.add_axes(rect); tot = sum(vals); a.pie(vals, colors=cols, startangle=90, counterclock=False, wedgeprops=dict(width=0.45, edgecolor='white')); a.set_title(title, fontsize=12, fontweight='bold'); a.text(0, 0, f'{tot:,}', ha='center', va='center', fontsize=10)
    a.legend([f'{l}  {v / tot:.0%}' for l, v in zip(labels, vals)], loc='center left', bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=9)
nine_l = sysv + thv + jv; cs = [plt.cm.Oranges(0.85 - 0.12 * i) for i in range(5)] + [plt.cm.Purples(0.85), plt.cm.Purples(0.55), plt.cm.Greens(0.85), plt.cm.Greens(0.55), '#e0a030']
donut([0.65, 0.54, 0.2, 0.38], nine_l + ['Other database venues'], [int(n9[v]) for v in nine_l] + [cnt['od']], cs, 'In database: which venues?')
ordn = [k for _, k in NB]; donut([0.65, 0.08, 0.2, 0.38], ['Data mining', 'AI, NLP, vision', 'Machine learning', 'Web', 'IR, recommenders', 'Spatial / GIS'], [int(nb[k]) for k in ordn], plt.cm.Oranges(np.linspace(0.9, 0.3, 6)), 'Neighbouring fields')
fig.text(0.01, 0.01, 'Unit: reference-work pairs, 195,961 old pairs, main-track papers 1990-2025. Neighbouring/outside/unclear groups are assigned by venue name (keyword rules, heuristic); venue labels of cited works are partly model-identified.', fontsize=8.5, color='#555555')
fig.savefig('2nd_run_of_improving/figures/f_old_tree_v2.png', dpi=140); print('saved')
