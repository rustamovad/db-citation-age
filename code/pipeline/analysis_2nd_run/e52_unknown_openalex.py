# Lookup of type-4 (candidate paper) unknown-venue works in OpenAlex: distinct (text, year), most-cited first, $0.001 per search, cap CAP per run, resumable.
# Strict acceptance as e48: year within 1, title ratio >= 90 (titled) or candidate title (>=5 words) inside the raw string (partial_ratio >= 92). Does NOT modify any table.
# Usage: python 2nd_run_of_improving/src/e52_unknown_openalex.py [CAP]
import pandas as pd, json, re, sys, time
from pathlib import Path
from rapidfuzz import fuzz
sys.path.insert(0, 'src'); import openalex as oa
CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 900
R = '2nd_run_of_improving/'; OUT = Path(R + 'data/e52_openalex_unknown_raw.jsonl')
U = pd.read_csv(R + 'results/e51_unknown_pairs_typed.csv', keep_default_na=False); U = U[U.type == 'T4 candidate paper'].copy()
U['key'] = U.text.str.lower().str.replace(r'\s+', ' ', regex=True).str.strip() + '|' + U.cited_year.astype(str)
W = U.groupby('key').agg(text=('text', 'first'), year=('cited_year', 'first'), n=('key', 'size'), from_title=('from_title', 'first')).sort_values('n', ascending=False)
seen = set(json.loads(l)['key'] for l in OUT.read_text().splitlines()) if OUT.exists() else set()
todo = W[~W.index.isin(seen)]; print('distinct works', len(W), 'done', len(seen), 'to do now', min(CAP, len(todo)), flush=True)
SEL = 'id,title,publication_year,type,doi,primary_location'; k = 0
with OUT.open('a') as f:
    for key, r in todo.iterrows():
        if k >= CAP: break
        text = re.sub(r'[^A-Za-z0-9 ]+', ' ', r.text)[:200]; y = int(r.year)
        try:
            flt = f'publication_year:{y-1}|{y}|{y+1}'
            res = oa._get('/works', {'filter': f'title.search:{text},{flt}' if r.from_title in (True, 'True') else flt, 'search': None if r.from_title in (True, 'True') else text, 'per-page': 3, 'select': SEL} if r.from_title not in (True, 'True') else {'filter': f'title.search:{text},{flt}', 'per-page': 3, 'select': SEL})
        except oa.BudgetExhausted as e:
            print('BUDGET EXHAUSTED after', k, str(e)[:100], flush=True); break
        except Exception as e:
            f.write(json.dumps({'key': key, 'error': str(e)[:80]}) + '\n'); continue
        items = [{'title': x.get('title'), 'year': x.get('publication_year'), 'type': x.get('type'), 'doi': x.get('doi'), 'source': ((x.get('primary_location') or {}).get('source') or {}).get('display_name')} for x in (res or {}).get('results', [])]
        f.write(json.dumps({'key': key, 'text': r.text, 'year': y, 'n': int(r.n), 'from_title': str(r.from_title), 'items': items}) + '\n'); f.flush(); k += 1
        if k % 100 == 0: print(k, time.strftime('%H:%M:%S'), flush=True)
        time.sleep(0.3)
print('DONE', k, 'queried; remaining', len(todo) - k, flush=True)
