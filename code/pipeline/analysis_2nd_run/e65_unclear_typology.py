# Part A step 0 (no network): size the 'unclear' group (20%) of old reference-work pairs and sort it into the professor's three buckets by rules.
#   A  venue known but hard to place (series, publishers, magazines, repositories, reports, preprints, or a named outlet our keyword rules do not know)
#   B  extraction error (venue string is the title, a whole citation, a patent, or the title field holds the raw string)
#   C  venue missing (empty string)
# Writes results/e65_unclear_sizes.csv, e65_unclear_works.parquet (one row per work), e65_unclear_sample150.csv (hand-check sheet).
import pandas as pd, numpy as np, re
S = 'scratch/'
R = '2nd_run_of_improving/results/'
D = pd.read_parquet(S + 'old_pairs_groups.parquet'); N = len(D)
u = D[D.main.str.startswith('Unclear')].copy()
v = u.cited_venue.fillna('').astype(str).str.strip(); t = u.cited_title.fillna('').astype(str).str.strip()
def norm(s): return re.sub(r'[^a-z0-9]+', ' ', s.lower()).strip()
same = pd.Series([bool(a) and norm(a)[:60] == norm(b)[:60] for a, b in zip(v, t)], index=u.index)
cit = v.str.contains(r'\bet al\b|\bpp\.? ?\d|\b(19|20)\d\d\b.*\b(19|20)\d\d\b|\d+\(\d+\):\d+|,\s*(19|20)\d\d\.?$|\bvol\.? ?\d', case=False, regex=True)
patent = v.str.contains(r'patent|\bus ?\d{6,}|\bwo ?\d{4}', case=False, regex=True)
rawtitle = t.str.match(r'^\[[^\]]{1,12}\]') | t.str.contains(r'\bet al\b', case=False, regex=True)
longv = v.str.len() > 110
bucket = np.where(v == '', 'C venue missing', np.where(same | cit | patent | longv | rawtitle, 'B extraction error', 'A venue known, hard to place'))
u['bucket'] = bucket
def kind(s, b):
    if b.startswith('B'): return 'whole citation / title in venue field' if not re.search('patent', s, re.I) else 'patent'
    if b.startswith('C'): return 'empty'
    n = s.lower()
    if re.search(r'lecture notes|^proceedings$|lncs|advances in|studies in|series|^the \d+(st|nd|rd|th)|international conference$|^proceedings of', n): return 'series / generic proceedings'
    if re.search(r'ebooks|\bpress\b|publisher|wiley|springer|elsevier|crc|morgan kaufmann|addison|prentice|mcgraw|choice reviews', n): return 'book / publisher'
    if re.search(r'arxiv|corr|ssrn|preprint|researchgate|zenodo', n): return 'preprint / repository'
    if re.search(r'dspace|repositor|hal$|^hal |infoscience|pubmed|repec|escholarship|universit|institut|centrum|max planck|library|dtic|cern|defen[cs]e|report|technical', n): return 'repository / report'
    if re.search(r'communications of the acm|commun\. acm|computing surveys|comput\. surv|^computer$|proc\. ieee|proceedings of the ieee|ieee spectrum|byte|datamation', n): return 'magazine / survey journal'
    if re.search(r'workshop|symposium|conference|congress|proc\.|proceedings|meeting', n): return 'workshop / conference (name known)'
    if re.search(r'journal|j\.|trans|review|letters|annals|bulletin|acta|magazine', n): return 'journal (name known)'
    return 'other string'
u['kind'] = [kind(s, b) for s, b in zip(v, u.bucket)]
W = u.groupby('wk').agg(pairs=('wk', 'size'), bucket=('bucket', lambda x: x.mode().iat[0]), kind=('kind', lambda x: x.mode().iat[0]), venue=('cited_venue', 'first'), title=('cited_title', 'first'), year=('cited_year', 'first'), comm=('comm', lambda x: x.mode().iat[0]))
W.to_parquet(S + 'e65_unclear_works.parquet')
t1 = u.groupby(['bucket', 'kind']).agg(pairs=('wk', 'size'), works=('wk', 'nunique')).reset_index(); t1['share_of_unclear_pairs'] = (t1.pairs / len(u)).round(4); t1['share_of_all_old_pairs'] = (t1.pairs / N).round(4)
b = u.groupby('bucket').agg(pairs=('wk', 'size'), works=('wk', 'nunique')).reset_index(); b['kind'] = 'ALL'; b['share_of_unclear_pairs'] = (b.pairs / len(u)).round(4); b['share_of_all_old_pairs'] = (b.pairs / N).round(4)
pd.concat([b, t1]).sort_values(['bucket', 'kind']).to_csv(R + 'e65_unclear_sizes.csv', index=False)
print('unclear pairs', len(u), f'({len(u)/N:.1%})', 'works', u.wk.nunique()); print(pd.concat([b, t1]).sort_values(['bucket', 'kind']).to_string())
print(u.groupby(['period', 'bucket']).size().unstack().pipe(lambda x: x.div(x.sum(1), axis=0)).round(3))
smp = W.groupby('bucket', group_keys=False).apply(lambda g: g.sample(min(len(g), 50), random_state=0)).reset_index()
smp['my_bucket(A/B/C)'] = ''; smp['true_venue_or_type'] = ''; smp['topic'] = ''
smp.to_csv(R + 'e65_unclear_sample150.csv', index=False); print(len(smp))
