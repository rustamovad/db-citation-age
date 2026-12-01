# Fetch abstracts of cited works from Semantic Scholar (free, unauthenticated, ~1 request/s): by DOI when the work key is a DOI, else title search with strict match (ratio>=90, year within 1).
# Usage: python e70_fetch_abstracts.py SHEET.csv KEY.csv OUT.jsonl   (SHEET has row,title,year; KEY has row,wk). Resumable. Sends only DOIs/titles.
import pandas as pd, requests, json, sys, time, re
from rapidfuzz import fuzz
from pathlib import Path
sheet, key, out = sys.argv[1:4]; out = Path(out)
D = pd.read_csv(sheet).merge(pd.read_csv(key)[['row', 'wk']], on='row')
done = set(json.loads(l)['row'] for l in out.read_text().splitlines()) if out.exists() else set()
H = {'User-Agent': 'citation-research-script/1.0'}; F = 'title,year,abstract,externalIds'
def get(url, params=None):
    for a in range(5):
        r = requests.get(url, params=params, headers=H, timeout=30)
        if r.status_code == 200: return r.json()
        if r.status_code == 404: return None
        time.sleep(8 * (a + 1))
    return 'ERR'
n = 0
with out.open('a') as f:
    for _, r in D.iterrows():
        if int(r.row) in done: continue
        res = None; how = None
        if str(r.wk).startswith('D:'):
            res = get('https://api.semanticscholar.org/graph/v1/paper/DOI:' + r.wk[2:], {'fields': F}); how = 'doi'
        if not isinstance(res, dict) or not res.get('abstract'):
            m = get('https://api.semanticscholar.org/graph/v1/paper/search', {'query': str(r.title)[:200], 'limit': 3, 'fields': F}); how = 'title'; res = None
            for h in (m or {}).get('data', []) if isinstance(m, dict) else []:
                if h.get('title') and fuzz.ratio(str(r.title).lower(), h['title'].lower()) >= 90 and (pd.isna(r.year) or not h.get('year') or abs(h['year'] - r.year) <= 1): res = h; break
        f.write(json.dumps({'row': int(r.row), 'how': how, 'abstract': (res or {}).get('abstract') if isinstance(res, dict) else None, 'matched_title': (res or {}).get('title') if isinstance(res, dict) else None}) + '\n'); f.flush(); n += 1
        if n % 25 == 0: print(n, time.strftime('%H:%M:%S'), flush=True)
        time.sleep(1.1)
print('done')
