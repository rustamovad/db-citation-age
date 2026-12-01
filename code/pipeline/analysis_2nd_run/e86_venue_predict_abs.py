# In-context venue predictor v2: from title + abstract (+year) predict which of nine database venues published a paper. 3 few-shot titles per venue (from e75 sample, excluded from the test), temperature 0, local Gemma server.
# Usage (from CitationAmnesia root): python 2nd_run_of_improving/src/e81_venue_predict.py
import pandas as pd, requests, json, re, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
d = Path('2nd_run_of_improving'); URL = 'http://127.0.0.1:8002/v1/chat/completions'
I = pd.read_csv(d/'data/e84_citing_titleabs_input.csv').merge(pd.read_csv(d/'data/e75_citing_key.csv')[['row', 'venue']], on='row')
V = ['SIGMOD', 'VLDB', 'ICDE', 'EDBT', 'CIDR', 'PODS', 'ICDT', 'TODS', 'VLDB Journal']
shots = I.groupby('venue').sample(2, random_state=7); T = I[~I.row.isin(shots.row)]
T.to_csv(d/'data/e86_test_key.csv', index=False)
SYS = ("You classify a database-research paper by the venue that published it. Venues: SIGMOD (ACM SIGMOD conference: systems, query processing, data management, wide scope), VLDB (VLDB conference/PVLDB: systems and data management), ICDE (IEEE ICDE conference: systems, mining, applications), EDBT (European conference, systems and applications), CIDR (innovative systems conference, vision papers), PODS (ACM PODS: theory of databases, logic, complexity, query languages), ICDT (International Conference on Database Theory: theory), TODS (ACM Transactions on Database Systems: journal, theory and systems), VLDB Journal (journal, extended systems papers). "
       "Use the title, abstract and year. Reply with JSON only: {\"venue\": one of the nine names, \"confidence\": 1-5}.")
msgs0 = [{'role': 'system', 'content': SYS}]
for r in shots.sample(frac=1, random_state=3).itertuples(): msgs0 += [{'role': 'user', 'content': f'Title: {r.title}\nAbstract: {str(r.abstract)[:900]}\nYear: {r.year}'}, {'role': 'assistant', 'content': json.dumps({'venue': r.venue, 'confidence': 3})}]
out = d/'results/e86_venue_predict_abs.jsonl'; done = set(json.loads(l)['row'] for l in out.read_text().splitlines()) if out.exists() else set()
def one(r):
    for _ in range(3):
        try:
            x = requests.post(URL, json={'model': 'gemma-4', 'messages': msgs0 + [{'role': 'user', 'content': f'Title: {r.title}\nAbstract: {str(r.abstract)[:900]}\nYear: {r.year}'}], 'temperature': 0, 'max_tokens': 60, 'chat_template_kwargs': {'enable_thinking': False}}, timeout=120).json()['choices'][0]['message']['content']
            j = json.loads(re.search(r'\{.*\}', x, re.S).group(0)); j['row'] = int(r.row); return j
        except Exception as e: time.sleep(2)
    return {'row': int(r.row), 'error': 1}
rows = [r for r in T.itertuples() if r.row not in done]; t = time.time()
with out.open('a') as f, ThreadPoolExecutor(4) as ex:
    for i, j in enumerate(ex.map(one, rows)):
        f.write(json.dumps(j) + '\n'); f.flush()
        if i % 100 == 0: print(i, f'{time.time()-t:.0f}s', flush=True)
print('done')
