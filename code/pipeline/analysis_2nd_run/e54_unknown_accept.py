# Acceptance of OpenAlex candidates for type-4 unknown-venue works (e52). Same strict rule as e48. Output results/e54_unknown_openalex_found.csv. Does not modify any table.
import pandas as pd, json, re
from rapidfuzz import fuzz
R = '2nd_run_of_improving/'
def norm(s): return re.sub(r'[^a-z0-9]+', ' ', str(s).lower()).strip()
OKT = {'article', 'book', 'book-chapter', 'dissertation', 'report', 'preprint', 'review', 'other'}
rows = []
for l in open(R + 'data/e52_openalex_unknown_raw.jsonl'):
    j = json.loads(l)
    if 'error' in j: continue
    q = norm(j['text']); best = None
    for it in j['items']:
        t = norm(it['title'] or ''); ok = it['type'] in OKT and len(t.split()) >= 3 and (not it['year'] or abs(int(it['year']) - j['year']) <= 1)
        if ok: ok = fuzz.ratio(q, t) >= 90 if j['from_title'] == 'True' else (len(t.split()) >= 5 and fuzz.partial_ratio(t, q) >= 92)
        if ok: best = it; break
    rows.append((j['key'], j['text'][:100], j['year'], j['n'], 'found' if best and best['source'] else 'match_no_venue' if best else 'no_match', best['source'] if best else None))
d = pd.DataFrame(rows, columns=['key', 'text', 'year', 'pairs', 'status', 'openalex_venue']); d.to_csv(R + 'results/e54_unknown_openalex_found.csv', index=False)
print('queried works', len(d), 'pairs', int(d.pairs.sum())); print(d.status.value_counts().to_string()); print('pairs by status:', d.groupby('status').pairs.sum().to_dict())
print(d[d.status == 'found'].head(25)[['text', 'year', 'openalex_venue']].to_string(max_colwidth=60))
