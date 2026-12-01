# Step 3 of verification: OpenAlex title/string search for agent-identified works still unconfirmed after local DBLP (e41) and Crossref (e46).
# Priority: (1) works where the agent claims one of the nine venues, (2) works where DBLP lists a nine venue but the agent says another outlet, (3) rest by number of citing rows.
# Cost: $0.001 per search; self-cap CAP calls per run (daily budget $1). Stores top-3 raw candidates; resumable; stops cleanly on BudgetExhausted.
# Usage: python 2nd_run_of_improving/src/e47_openalex_fetch.py [CAP]
import pandas as pd, json, re, sys, time
from pathlib import Path
sys.path.insert(0, 'src'); import openalex as oa
CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 850
R = '2nd_run_of_improving/'; OUT = Path(R + 'data/e47_openalex_raw.jsonl')
o = pd.read_csv(R + 'results/e41_local_dblp_verification.csv'); d = pd.read_csv(R + 'results/e46_crossref_verification.csv')
conf = set(o[o.status == 'confirmed_dblp'].wid) | set(d[d.status == 'confirmed_crossref'].wid)
n = o.groupby('wid').size().rename('rows')
w = o.drop_duplicates('wid').set_index('wid').join(n); w = w[~w.index.isin(conf)]
w['prio'] = 3; w.loc[w.status == 'dblp_hit_agent_elsewhere', 'prio'] = 2; w.loc[w.agent_v9.notna(), 'prio'] = 1
q = {}
for l in open(R + 'data/e42_crossref_raw.jsonl'):
    j = json.loads(l)
    if 'query' in j: q[j['wid']] = j
w = w[w.index.isin(q)].sort_values(['prio', 'rows'], ascending=[True, False])
seen = set(json.loads(l)['wid'] for l in OUT.read_text().splitlines()) if OUT.exists() else set()
todo = w[~w.index.isin(seen)]
print('unconfirmed with a query', len(w), 'by priority', w.prio.value_counts().to_dict(), 'already done', len(seen), 'this run cap', CAP, flush=True)
SEL = 'id,title,publication_year,type,doi,primary_location'
k = 0
with OUT.open('a') as f:
    for wid, r in todo.iterrows():
        if k >= CAP: break
        j = q[wid]; text = re.sub(r'[^A-Za-z0-9 ]+', ' ', j['query'])[:200]; y = j.get('year') or int(r.cited_year)
        try:
            if j['tier'] == 'step2_title':
                res = oa._get('/works', {'filter': f'title.search:{text},publication_year:{y-1}|{y}|{y+1}', 'per-page': 3, 'select': SEL})
            else:
                res = oa._get('/works', {'search': text, 'filter': f'publication_year:{y-1}|{y}|{y+1}', 'per-page': 3, 'select': SEL})
        except oa.BudgetExhausted as e:
            print('BUDGET EXHAUSTED after', k, str(e)[:100], flush=True); break
        except Exception as e:
            f.write(json.dumps({'wid': wid, 'tier': j['tier'], 'error': str(e)[:80]}) + '\n'); continue
        items = [{'title': x.get('title'), 'year': x.get('publication_year'), 'type': x.get('type'), 'doi': x.get('doi'),
                  'source': ((x.get('primary_location') or {}).get('source') or {}).get('display_name')} for x in (res or {}).get('results', [])]
        f.write(json.dumps({'wid': wid, 'tier': j['tier'], 'prio': int(r.prio), 'query': j['query'], 'year': y, 'items': items}) + '\n'); f.flush(); k += 1
        if k % 100 == 0: print(k, 'of', min(CAP, len(todo)), time.strftime('%H:%M:%S'), flush=True)
        time.sleep(0.3)
print('DONE', k, 'queried this run; remaining', len(todo) - k, flush=True)
