# Part A: turn the Crossref results (e66) into new group labels for the unclear works, with the same keyword rules as e55 (RULES, OD) plus database-venue patterns.
# Outcome per work: new_group (In database / Neighbouring fields / Theory CS, stats, maths / Other outside) or a remaining type (book, preprint, report, repository, series without volume, unresolved).
# Outputs results/e67_unclear_resolved_works.csv, e67_unclear_resolution_summary.csv.
import pandas as pd, numpy as np, json, re
from rapidfuzz import fuzz
S = 'scratch/'; R = '2nd_run_of_improving/results/'
src = open('2nd_run_of_improving/src/e55_old_pies.py').read()
blk = src[src.index('RULES = ['):src.index('mask = D.dest')]; exec(blk)                 # RULES, cat()
DB = r'database|data base|data engineering|data management|very large data|knowledge and data eng|\bsigmod\b|\bpods\b|\bicdt\b|\bedbt\b|\bcidr\b|\bvldb\b|\bicde\b|dasfaa|ssdbm|\bdbpl\b|datalog|deductive|query (processing|optimi)|transaction processing|data warehous|\bolap\b|information systems$|conceptual model'
GENERIC = r'^(lecture notes in computer science|lecture notes in artificial intelligence|springer|.*ebooks?|proceedings|lncs|advances in .*|studies in .*|series)$|^$'
def lab(name):
    n = (name or '').strip()
    if re.match(GENERIC, n, re.I): return None
    if re.search(DB, n, re.I): return 'In database'
    c = cat(n)
    if c in ('Data mining', 'Information retrieval & recommenders', 'Web & semantic web', 'Machine learning', 'Artificial intelligence & NLP, vision', 'Spatial / GIS'): return 'Neighbouring fields'
    if c in ('Theoretical computer science', 'Statistics & mathematics'): return 'Theory CS, statistics, maths'
    if c: return 'Other outside'
    return None
W = pd.read_parquet(S + 'e65_unclear_works.parquet')
rows = []
for l in open('2nd_run_of_improving/data/e66_crossref_unclear.jsonl'):
    r = json.loads(l); wk = r['wk']; name = None; how = None; typ = None
    if 'work' in r and isinstance(r['work'], dict):
        w = r['work']; typ = w['type']
        if 'book' in r and isinstance(r['book'], dict): name = (r['book']['title'] + ' ' + (r['book']['sub'] or '')).strip(); how = 'springer volume title'
        elif w.get('event'): name = w['event']; how = 'crossref event'
        else: name = w['container'] or w['title']; how = 'crossref container'
        if typ == 'posted-content': how = 'preprint'
        elif typ in ('report', 'report-component'): how = 'report'
        elif typ in ('monograph', 'book', 'edited-book', 'reference-book') and not name: how = 'book'
    elif 'hits' in r and isinstance(r['hits'], list):
        t = str(r['query']).lower()
        for h in r['hits']:
            if h['title'] and fuzz.ratio(t, h['title'].lower()) >= 90 and (r['year'] is None or h['year'] is None or abs(h['year'] - r['year']) <= 1):
                typ = h['type']; name = h['container'] or h['event']; how = 'crossref title match'
                if typ == 'posted-content': how = 'preprint'
                break
    rows.append({'wk': wk, 'type': typ, 'resolved_name': name, 'how': how, 'new_group': lab(name) if name else None})
X = pd.DataFrame(rows).merge(W[['pairs', 'bucket', 'kind', 'venue']], left_on='wk', right_index=True)
X.loc[X.how.eq('preprint'), 'new_group'] = 'Still unclear: preprint'; X.loc[X.how.eq('report'), 'new_group'] = 'Still unclear: report'; X.loc[X.how.eq('book') & X.new_group.isna(), 'new_group'] = 'Still unclear: book'
X['new_group'] = X.new_group.fillna('Still unclear: venue name not placed')
X.to_csv(R + 'e67_unclear_resolved_works.csv', index=False)
s = X.groupby('new_group').agg(works=('wk', 'size'), pairs=('pairs', 'sum')).reset_index(); s['share_of_looked_up_pairs'] = (s.pairs / s.pairs.sum()).round(4); s.to_csv(R + 'e67_unclear_resolution_summary.csv', index=False)
print(len(X), 'works looked up,', X.pairs.sum(), 'pairs'); print(s.to_string())
print(X[X.new_group.str.startswith('In database') & X.how.eq('springer volume title')].sample(8, random_state=0)[['resolved_name', 'venue']].to_string(max_colwidth=80))
print(X[X.new_group.str.startswith('Still') & X.how.eq('springer volume title')].sample(8, random_state=0)[['resolved_name']].to_string(max_colwidth=100))
