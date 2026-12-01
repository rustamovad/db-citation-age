# Tree of old references (v3, unclear group resolved by Crossref, web search and topic labels; see e78/e82). Based on v2:: in database = nine venues + named other DB venues; neighbouring fields = data mining, AI, ML, web, IR (GIS); beside it two donuts.
# Needs scratchpad old_pairs_groups.parquet written by e55 (groups assigned by venue-name keywords for neighbouring/outside/unclear; heuristic).
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
S = 'scratch/'
D = pd.read_parquet(S + 'old_pairs_groups.parquet'); N = len(D); m = D.main.value_counts(); dd = D.dest.value_counts(); n9 = D.venue9.value_counts(); nb = D[D.main == 'Neighbouring fields'].nb.value_counts()
G = pd.read_csv('2nd_run_of_improving/results/e82_unclear_final_groups.csv'); gp = G.groupby('final').pairs.sum(); tp = G[G.final == 'Topic label'].groupby('topic').pairs.sum(); dbyes = int(G[(G.final == 'Topic label') & (G.db_related == 'yes')].pairs.sum())
add = {'In database': int(gp['In database']), 'Neighbouring fields': int(gp['Neighbouring fields']), 'Theory CS, statistics, maths': int(gp['Theory CS, statistics, maths']), 'Other outside (sciences, systems, engineering)': int(gp['Other outside'])}
for k, v in add.items(): m[k] = int(m[k]) + v
m['Topic'] = int(gp['Topic label']); m['Unclear'] = int(gp['Unresolved'] + gp['Report / preprint']); m['Unclear (books, series, preprints)'] = m['Unclear']
sysv, thv, jv = ['SIGMOD', 'VLDB', 'ICDE', 'EDBT', 'CIDR'], ['PODS', 'ICDT'], ['TODS', 'VLDB Journal']
nbk = None
cnt = {'sys': sum(int(n9.get(v, 0)) for v in sysv), 'th': sum(int(n9.get(v, 0)) for v in thv), 'jn': sum(int(n9.get(v, 0)) for v in jv), 'od': int(dd['Other DB venues']) + 0}
def pct(k): return f'{k:,}  ({k / N:.1%})'
fig = plt.figure(figsize=(17, 10)); ax = fig.add_axes([0, 0, 0.64, 1]); ax.axis('off'); ax.set_xlim(0, 10.4); ax.set_ylim(-0.7, 10.4)
def box(x, y, w, h, t, col, tc='white', fs=10, bold=True):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle='round,pad=0.02,rounding_size=0.1', fc=col, ec='none')); ax.text(x + w / 2, y, t, ha='center', va='center', color=tc, fontsize=fs, fontweight='bold' if bold else 'normal', linespacing=1.2)
def line(x0, y0, x1, y1): ax.plot([x0, x1], [y0, y1], color='#999999', lw=1, zorder=0)
ax.text(0.1, 10.1, 'Where do old references go?', fontsize=15, fontweight='bold')
root = (0.1, 5.2, 2.2, 1.3); box(*root[:2], 2.2, 1.3, f'Old references\n{N:,}\n(cited 10+ years ago)', '#333333')
L1 = [('In database', m['In database'], '#1f5fa8', 8.9), ('Neighbouring fields\n(AI, ML, web, IR...)', m['Neighbouring fields'], '#d95f02', 6.0), ('Theory CS, statistics,\nmathematics', m['Theory CS, statistics, maths'], '#5b2a86', 3.6), ('Other outside\n(sciences, systems, engineering)', m['Other outside (sciences, systems, engineering)'], '#777777', 2.7), ('Placed by topic only\n(venue names no field)', m['Topic'], '#0f8b8d', 1.75), ('Unresolved\n(report, preprint, no venue,\nno title or unsure label)', m['Unclear'] + m['Unknown venue'], '#9a9a9a', 0.35)]
for t, v, col, y in L1:
    box(3.0, y, 3.1, 0.7, f'{t}\n{int(v):,}  ({v / N:.1%})', col, fs=9.2); line(2.3, 5.85, 3.0, y)
L2 = [('Systems venues\nSIGMOD, VLDB, ICDE, EDBT, CIDR', cnt['sys'], '#d95f02', 9.55, 8.6), ('Theory venues\nPODS, ICDT', cnt['th'], '#5b2a86', 8.85, 8.6), ('Journals\nTODS, VLDB Journal', cnt['jn'], '#1b7837', 8.15, 8.6), ('Other database venues, incl. works resolved\nfrom unclear (TKDE, Inf. Systems, DB books...)', cnt['od'] + add['In database'], '#e0a030', 7.45, 8.6)]
for t, v, col, y, py in L2:
    box(6.8, y, 3.5, 0.62, f'{t}\n{pct(int(v))}', col, fs=8.3); line(6.1, py, 6.8, y)
NB = [('Resolved from unclear (Crossref, web)', '_res'), ('Data mining (KDD, ICDM, SDM)', 'Data mining'), ('AI, NLP, vision (IJCAI, AAAI, ACL)', 'Artificial intelligence & NLP, vision'), ('Machine learning (ICML, NeurIPS, JMLR)', 'Machine learning'), ('Web, semantic web (WWW, WSDM)', 'Web & semantic web'), ('Information retrieval, recommenders (SIGIR, CIKM)', 'Information retrieval & recommenders'), ('Spatial, GIS (SIGSPATIAL)', 'Spatial / GIS')]
nb['_res'] = add['Neighbouring fields']
for i, (t, k) in enumerate(NB):
    y = 6.95 - 0.4 * i; box(6.8, y, 3.5, 0.34, f'{t}   {int(nb[k]):,} ({nb[k] / N:.1%})', '#f4a259', tc='#222222', fs=7.8, bold=False); line(6.1, 6.0, 6.8, y)
for t, y in [('JACM, STOC, SICOMP, FOCS, SODA;\nstatistics, mathematics', 3.6), ('Nature, Science, operating systems,\nnetworks, operations research', 2.7)]:
    box(6.8, y, 3.5, 0.62, t, '#eeeeee', tc='#333333', fs=8, bold=False); line(6.1, y, 6.8, y)
TO = [('DB-Systems', 'DB-Systems'), ('DB-Theory', 'DB-Theory'), ('Machine learning', 'ML'), ('Algorithms', 'Algorithms'), ('Other', 'Other')]
for i, (t, k) in enumerate(TO):
    y = 2.15 - 0.3 * i; box(6.8, y, 3.5, 0.26, f'{t}   {int(tp[k]):,} ({tp[k] / N:.1%})', '#9fd3d4', tc='#222222', fs=7.6, bold=False); line(6.1, 1.75, 6.8, y)
ax.text(6.8, 0.55, f'Judged database-related: {dbyes:,} pairs ({dbyes / int(m["Topic"]):.0%} of this group)', fontsize=7.8, color='#0f8b8d', fontweight='bold')
def donut(rect, labels, vals, cols, title):
    a = fig.add_axes(rect); tot = sum(vals); a.pie(vals, colors=cols, startangle=90, counterclock=False, wedgeprops=dict(width=0.45, edgecolor='white')); a.set_title(title, fontsize=12, fontweight='bold'); a.text(0, 0, f'{tot:,}', ha='center', va='center', fontsize=10)
    a.legend([f'{l}  {v / tot:.0%}' for l, v in zip(labels, vals)], loc='center left', bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=9)
nine_l = sysv + thv + jv; cs = [plt.cm.Oranges(0.85 - 0.12 * i) for i in range(5)] + [plt.cm.Purples(0.85), plt.cm.Purples(0.55), plt.cm.Greens(0.85), plt.cm.Greens(0.55), '#e0a030']
donut([0.65, 0.54, 0.2, 0.38], nine_l + ['Other database venues'], [int(n9[v]) for v in nine_l] + [cnt['od'] + add['In database']], cs, 'In database: which venues?')
ordn = [k for _, k in NB]; donut([0.65, 0.08, 0.2, 0.38], ['Resolved from unclear', 'Data mining', 'AI, NLP, vision', 'Machine learning', 'Web', 'IR, recommenders', 'Spatial / GIS'], [int(nb[k]) for k in ordn], plt.cm.Oranges(np.linspace(0.9, 0.3, 7)), 'Neighbouring fields')
fig.text(0.01, 0.005, 'Unit: reference-work pairs (195,961 old pairs, 1990-2025). Groups follow the cited venue; Crossref and web search resolve some unclear venues, and where a venue names no field a topic label from title and abstract places the work.', fontsize=8.5, color='#555555')
fig.savefig('2nd_run_of_improving/figures/f_old_tree_v3.png', dpi=140); fig.savefig('2nd_run_of_improving/figures/f_old_tree_v3.pdf'); print('saved')
