# Old references split: inside the database field (nine venues + named other DB venues), neighbouring fields (data mining, AI, ML, web, IR), other outside fields, unclear (publisher/series/general outlets), unknown.
# Sub-groups of 'Adjacent' and 'Outside DB' are assigned by venue NAME keywords (heuristic, first match wins); the main category (dest) is the one used in the paper.
import pandas as pd, numpy as np, re, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S = 'scratch/'
R = '2nd_run_of_improving/results/'
D = pd.read_parquet(S + 'old_pairs_full.parquet'); N = len(D); v = D.cited_venue.fillna('').astype(str)
def rx(p): return v.str.contains(p, case=False, regex=True)
# ---- other database venues: named groups
od = D.dest == 'Other DB venues'
OD = [('IEEE Trans. on Knowledge and Data Engineering (TKDE)', r'knowledge and data eng|knowl\. data eng'), ('Information Systems', r'^information systems$|^inf\. syst\.'), ('IEEE Data Engineering Bulletin', r'data eng.*bull|database eng.*bull'), ('Data & Knowledge Engineering', r'data (&|and) knowledge eng|data knowl\. eng'),
      ('Distributed and Parallel Databases', r'distributed and parallel databases'), ('DB books and series (Addison-Wesley, Morgan Kaufmann,\n Foundations & Trends, Encyclopedia of DB Systems)', r'encyclopedia of database|benchmark handbook|transaction processing|concurrency control and recovery|advances in database|addison|morgan kaufmann|foundations of databases|trends in databases|synthesis lectures|computer science press|mcgraw|benjamin|prentice|managing and mining'),
      ('DB workshops/conferences (SSDBM, DaMoN,\n DASFAA, WebDB, ER, BTW, DBPL, HPTS)', r'scientific and statistical|ssdbm|damon|new hardware|dasfaa|webdb|^er$|conceptual model|parallel and distributed information|^pdis$|^btw$|dbpl|database programming|hpts|tpctc|expert database|\bsstd\b|dolap|\bideas\b')]
def od_grp(s):
    for n, p in OD:
        if re.search(p, s, re.I): return n
    return 'Other DB venues (rest)'
D['odsub'] = None; D.loc[od, 'odsub'] = [od_grp(s) for s in v[od]]
# ---- neighbouring fields and other outside: keyword rules on venue names
RULES = [('Data mining', r'kdd|data mining|knowledge discovery|icdm|\bsdm\b|knowledge and information systems|knowl\. inf\. syst'),
         ('Information retrieval & recommenders', r'sigir|retrieval|cikm|information and knowledge management|information systems$|transactions on information systems|recommender|recsys|information processing (&|and) management|inf\. process\. manag|information science'),
         ('Web & semantic web', r'world wide web|\bwww\b|web search|wsdm|semantic web|web semant|\bweb\b|iswc|icwsm|social media'),
         ('Machine learning', r'machine learning|mach\. learn|neural|icml|neurips|\bnips\b|jmlr|\bcolt\b|ecml|learning'),
         ('Artificial intelligence & NLP, vision', r'artificial intelligence|ijcai|aaai|\buai\b|knowledge representation|reasoning|computational linguistics|\bacl\b|emnlp|natural language|vision|cvpr|iccv|robotic|pattern (analysis|recognition)|pattern anal|\bkr\b|agents'),
         ('Spatial / GIS', r'spatial|geograph|geoinformatica|\bgis\b'),
         ('Theoretical computer science', r'journal of the acm|j\. acm|comput\. syst\. sci|theor\. comput\. sci|information theory|\bstoc\b|theory of computing|siam journal on computing|journal of computer and system|theoretical computer science|\bfocs\b|foundations of computer science|\bsoda\b|discrete algorithms|information processing letters|acta informatica|journal of algorithms|algorithmica|information and (computation|control)|\bicalp\b|combinatorica|computational geometry|symbolic logic|\blics\b|siam journal on discrete|complexity|automata'),
         ('Sciences (Nature, Science, physics, biology, medicine)', r'^nature$|^science$|physical review|national academy|bioinformatics|biolog|medic|chemi|physics|neuroscience|genom'),
         ('Statistics & mathematics', r'statistic|biometrika|annals of|siam|mathemat|probability|econometr|operations research|technometrics|numerische|biometric|journal of the royal'),
         ('Operating systems, networks, architecture', r'cloud computing|socc|transactions on computers|sosp|osdi|operating|computer systems|network|sigcomm|architecture|isca|distributed comput|parallel|supercomput|usenix|dependable|software engineering|programming')]
def cat(s):
    for n, p in RULES:
        if re.search(p, s, re.I): return n
    return None
mask = D.dest.isin(['Adjacent areas', 'Outside DB'])
sub = pd.Series([cat(s) for s in v[mask]], index=v[mask].index)
D['nb'] = None; D.loc[mask, 'nb'] = sub.fillna('Other outside (sciences, engineering, other)')
# 'Information systems' alone is DB (kept in Other DB); Data mining etc. count as neighbouring whichever dest they had
# ---- unclear
un = D.dest == 'Unclear (books, preprints, general)'
UN = [('Lecture Notes in CS / Proceedings (series)', r'lecture notes|^proceedings$'), ('General magazines (CACM, Computing Surveys...)', r'communications of the acm|commun\. acm|computing surveys|comput\. surv|^computer$|computer journal|proceedings of the ieee'),
      ('Publisher e-books (Springer, Elsevier, MIT Press...)', r'ebooks|wiley series|choice reviews'), ('Preprints (arXiv, CoRR)', r'arxiv|corr'), ('Repositories (university, HAL, PubMed, RePEc, DSpace)', r'dspace|repositor|minds at|digital|^hal |pubmed|repec|escholarship|euclid|universit|institute|centrum|max planck|vtech|\buc \b|^ucla|stanford|massachusetts'), ('Reports (CERN, DTIC, defense libraries)', r'cern|dtic|defen[cs]e|technical information'), ('IBM, Information Sciences and other journals', r'ibm|information sciences')]
def un_grp(s):
    for n, p in UN:
        if re.search(p, s, re.I): return n
    return 'Other (no venue string recognised as a field)'
D['un'] = None; D.loc[un, 'un'] = [un_grp(s) for s in v[un]]
# ---- main groups for pie 1
def main(r):
    if r.dest in ('Theory venues', 'Systems venues', 'Journals (TODS, VLDB J.)', 'Other DB venues'): return 'In database'
    if r.dest in ('Adjacent areas', 'Outside DB'):
        return {'Data mining': 'Neighbouring fields', 'Information retrieval & recommenders': 'Neighbouring fields', 'Web & semantic web': 'Neighbouring fields', 'Machine learning': 'Neighbouring fields', 'Artificial intelligence & NLP, vision': 'Neighbouring fields', 'Spatial / GIS': 'Neighbouring fields', 'Theoretical computer science': 'Theory CS, statistics, maths'}.get(r.nb, 'Theory CS, statistics, maths' if r.nb == 'Statistics & mathematics' else 'Other outside (sciences, systems, engineering)')
    return {'Unclear (books, preprints, general)': 'Unclear (books, series, preprints)', 'Unknown venue': 'Unknown venue'}[r.dest]
D['main'] = [main(r) for r in D[['dest', 'nb']].itertuples()]
D.to_parquet(S + 'old_pairs_groups.parquet')
m = D.main.value_counts(); print(m.to_string()); print((m / N).round(3).to_string())
print('\nOTHER DB venues'); print(D[od].odsub.value_counts().to_string())
print('\nNEIGHBOURING / OUTSIDE sub-groups'); print(D[mask].nb.value_counts().to_string())
print('\nUNCLEAR sub-groups'); print(D[un].un.value_counts().to_string())
t = pd.concat([m.rename('pairs').rename_axis('group').reset_index().assign(level='main'), D[od].odsub.value_counts().rename('pairs').rename_axis('group').reset_index().assign(level='other_db'), D[mask].nb.value_counts().rename('pairs').rename_axis('group').reset_index().assign(level='outside_sub'), D[un].un.value_counts().rename('pairs').rename_axis('group').reset_index().assign(level='unclear_sub')])
t['share_of_all_old'] = (t.pairs / N).round(4); t.to_csv(R + 'e55_old_groups.csv', index=False)
print(D[mask & (D.nb == 'Other outside (sciences, engineering, other)')].cited_venue.value_counts().head(15).to_string())

print('\nTOP residual venues, Other DB (rest)'); print(D[od & (D.odsub=='Other DB venues (rest)')].cited_venue.value_counts().head(25).to_string())
print('\nTOP residual venues, Unclear other'); print(D[un & D.un.str.startswith('Other')].cited_venue.value_counts().head(25).to_string())
# ---------------- figure: six pies
nine = D.venue9.value_counts()
def pie(ax, labels, vals, cols, title, sub=None):
    tot = sum(vals); ax.pie(vals, colors=cols, startangle=90, counterclock=False, wedgeprops=dict(width=0.45, edgecolor='white'))
    ax.set_title(title, fontsize=12, fontweight='bold', pad=6); ax.text(0, 0, sub or f'{tot:,}', ha='center', va='center', fontsize=10)
    ax.legend([f'{l}  {v / tot:.0%}' for l, v in zip(labels, vals)], loc='upper center', bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=8.8, ncol=1)
fig, axs = plt.subplots(2, 3, figsize=(18, 17)); axs = axs.ravel()
G = ['In database', 'Neighbouring fields', 'Theory CS, statistics, maths', 'Other outside (sciences, systems, engineering)', 'Unclear (books, series, preprints)', 'Unknown venue']
c6 = ['#1f5fa8', '#d95f02', '#5b2a86', '#777777', '#bdbdbd', '#e6e6e6']
pie(axs[0], G, [int(m[g]) for g in G], c6, f'a. All old references\n(cited 10+ years earlier)', f'{N:,}\npairs')
nine_l = ['SIGMOD', 'VLDB', 'ICDE', 'EDBT', 'CIDR', 'PODS', 'ICDT', 'TODS', 'VLDB Journal']; ndb = int(D.dest.eq('Other DB venues').sum())
cs = [plt.cm.Oranges(0.85 - 0.12 * i) for i in range(5)] + [plt.cm.Purples(0.85), plt.cm.Purples(0.55), plt.cm.Greens(0.85), plt.cm.Greens(0.55), '#e0a030']
pie(axs[1], nine_l + ['Other database venues'], [int(nine[v_]) for v_ in nine_l] + [ndb], cs, 'b. Inside the database field:\nthe nine venues and others')
ob = D[od].odsub.value_counts(); pie(axs[2], list(ob.index), list(ob.values), [plt.cm.YlOrBr(0.9 - 0.1 * i) for i in range(len(ob))], 'c. "Other database venues",\nnamed')
nbv = D[D.main == 'Neighbouring fields'].nb.value_counts(); ordn = [k for k in ['Data mining', 'Artificial intelligence & NLP, vision', 'Machine learning', 'Web & semantic web', 'Information retrieval & recommenders', 'Spatial / GIS'] if k in nbv.index]
pie(axs[3], ordn, [int(nbv[k]) for k in ordn], plt.cm.Oranges(np.linspace(0.9, 0.3, len(ordn))), 'd. Neighbouring fields:\nAI, ML, web, IR, data mining')
uv = D[un].un.value_counts(); pie(axs[4], list(uv.index), list(uv.values), [plt.cm.Greys(0.8 - 0.1 * i) for i in range(len(uv))], 'e. What "unclear" contains\n(books, series, preprints)')
ov = D[D.main.isin(['Theory CS, statistics, maths', 'Other outside (sciences, systems, engineering)'])].nb.value_counts(); pie(axs[5], list(ov.index), list(ov.values), plt.cm.Purples(np.linspace(0.9, 0.25, len(ov))), 'f. Other fields outside databases')
fig.text(0.01, 0.005, 'Unit: reference-work pairs, 195,961 old pairs, main-track papers 1990-2025. Groups d, e, f are assigned by venue name (keyword rules, heuristic); venue labels of cited works are partly model-identified.', fontsize=9, color='#555555')
fig.subplots_adjust(left=0.03, right=0.97, top=0.95, bottom=0.12, hspace=0.5, wspace=0.12); fig.savefig('2nd_run_of_improving/figures/f_old_pies.png', dpi=140); print('saved')
