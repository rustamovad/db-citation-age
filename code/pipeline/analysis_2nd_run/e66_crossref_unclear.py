# Part A, bucket A/B resolution (free Crossref API, no budget): for each unclear work
#   D: works -> /works/{doi}: type, container-title, event name, subject; for Springer chapters (10.1007/..._NN) also the parent book /works/{book doi}: title + subtitle (= conference name)
#   T: works -> query.bibliographic = title, rows 3, kept only with title ratio >= 90 and year within 1 (decided later in e67, raw hits stored here)
# Resumable; polite rate (~4 requests/s, generic client name, no contact data sent). Output data/e66_crossref_unclear.jsonl (one line per work).
import pandas as pd, requests, json, re, time, sys
from pathlib import Path
S = 'scratch/'
OUT = Path('2nd_run_of_improving/data/e66_crossref_unclear.jsonl')
W = pd.read_parquet(S + 'e65_unclear_works.parquet')
done = set(json.loads(l)['wk'] for l in OUT.read_text().splitlines()) if OUT.exists() else set()
H = {'User-Agent': 'citation-research-script/1.0'}
def get(url, params=None):
    for a in range(4):
        try:
            r = requests.get(url, params=params, headers=H, timeout=30)
            if r.status_code == 200: return r.json()['message']
            if r.status_code == 404: return None
            time.sleep(5 * (a + 1))
        except Exception: time.sleep(5 * (a + 1))
    return 'ERR'
def brief(m): return {'type': m.get('type'), 'container': (m.get('container-title') or [''])[0], 'title': (m.get('title') or [''])[0], 'sub': (m.get('subtitle') or [''])[0], 'event': (m.get('event') or {}).get('name'), 'subject': m.get('subject'), 'year': ((m.get('issued') or {}).get('date-parts') or [[None]])[0][0], 'doi': m.get('DOI')}
todo = [k for k in W.index if k not in done and (k.startswith('D:') or k.startswith('T:'))]
todo.sort(key=lambda k: (not k.startswith('D:'), -W.loc[k, 'pairs'])); print('to do', len(todo), flush=True)
with OUT.open('a') as f:
    for i, k in enumerate(todo):
        rec = {'wk': k}
        if k.startswith('D:'):
            doi = k[2:]; m = get('https://api.crossref.org/works/' + doi)
            rec['work'] = brief(m) if isinstance(m, dict) else m
            mm = re.match(r'(10\.1007/(?:978-[\d-]+|\d-\d+-\d+|b\d+))(?:_\d+)?$', doi)
            if mm and isinstance(m, dict) and m.get('type') == 'book-chapter':
                b = get('https://api.crossref.org/works/' + mm.group(1)); rec['book'] = brief(b) if isinstance(b, dict) else b
        else:
            t = str(W.loc[k, 'title'] if isinstance(W.loc[k, 'title'], str) else W.loc[k, 'venue'])[:200]; y = W.loc[k, 'year']
            m = get('https://api.crossref.org/works', {'query.bibliographic': t, 'rows': 3, 'select': 'DOI,title,subtitle,container-title,type,issued,event,subject'})
            rec['query'] = t; rec['year'] = None if pd.isna(y) else int(y); rec['hits'] = [brief(x) for x in m.get('items', [])] if isinstance(m, dict) else m
        f.write(json.dumps(rec) + '\n')
        if i % 200 == 0: f.flush(); print(i, time.strftime('%H:%M:%S'), flush=True)
        time.sleep(0.22)
print('DONE', flush=True)
