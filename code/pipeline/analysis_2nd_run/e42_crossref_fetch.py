# Step 2 of source verification: Crossref bibliographic lookup for agent-identified works not confirmed by local DBLP (e41).
# Stores the top-3 raw Crossref candidates per work (title, container-title, year, type, DOI) so the acceptance rule can be changed later without re-querying.
# Query: cited title (step 2 works) or raw reference string (step 3 works). Ordered by number of citing rows (most-cited works first). Resumable. No contact email is sent (public pool, ~1 request/s).
# Usage: python 2nd_run_of_improving/src/e42_crossref_fetch.py   (run from the project root)
import pandas as pd, json, time, re, urllib.request, urllib.parse, urllib.error
from pathlib import Path
OUT = Path('2nd_run_of_improving/data/e42_crossref_raw.jsonl')
o = pd.read_csv('2nd_run_of_improving/results/e41_local_dblp_verification.csv')
c = pd.read_parquet('data/clean/citations_recovered.parquet'); c['k'] = c.citing_pid + '|' + c.cited_id
a2 = pd.read_parquet('data/clean/venue_from_agents.parquet')[['k', 'wid']].merge(c[['k', 'cited_title']], on='k')
a3 = pd.read_parquet('data/clean/venue_from_agents_rawstrings.parquet')[['k', 'wid', 'cited_id', 'citing_pid']].merge(
    pd.read_parquet('data/clean/notitle_raw_strings.parquet')[['cited_id', 'citing_pid', 'raw']].drop_duplicates(['cited_id', 'citing_pid']), on=['cited_id', 'citing_pid'], how='left')
q = pd.concat([a2.rename(columns={'cited_title': 'query'}).assign(tier='step2_title'), a3.rename(columns={'raw': 'query'}).assign(tier='step3_raw')[['k', 'wid', 'query', 'tier']]])
done_local = set(o[o.status == 'confirmed_dblp'].wid)
n = o.groupby('wid').size().rename('n_rows')
w = q.dropna(subset=['query']).drop_duplicates('wid').merge(n, left_on='wid', right_index=True)
w = w[~w.wid.isin(done_local)].sort_values('n_rows', ascending=False)
w['year'] = w.k.map(o.drop_duplicates('k').set_index('k').cited_year)
seen = set()
if OUT.exists():
    for line in OUT.read_text().splitlines():
        try: seen.add(json.loads(line)['wid'])
        except Exception: pass
todo = w[~w.wid.isin(seen)]
print('works to query', len(todo), 'already done', len(seen), flush=True)
def get(url, tries=6):
    for a in range(tries):
        try:
            r = urllib.request.Request(url, headers={'User-Agent': 'citation-amnesia-verification/1.0'})
            return json.loads(urllib.request.urlopen(r, timeout=30).read())
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(120, 5 * 2 ** a)); continue
            return {'error': f'HTTP {e.code}'}
        except Exception as e:
            time.sleep(5 * (a + 1))
    return {'error': 'failed'}
with OUT.open('a') as f:
    for i, r in enumerate(todo.itertuples()):
        text = re.sub(r'\s+', ' ', str(r.query))[:280]
        j = get('https://api.crossref.org/works?rows=3&select=title,container-title,issued,type,DOI&query.bibliographic=' + urllib.parse.quote(text))
        if 'error' in j: rec = {'wid': r.wid, 'tier': r.tier, 'error': j['error']}
        else:
            items = [{'title': (x.get('title') or [''])[0], 'container': (x.get('container-title') or [''])[0], 'year': (x.get('issued', {}).get('date-parts') or [[None]])[0][0], 'type': x.get('type'), 'doi': x.get('DOI')} for x in j['message']['items']]
            rec = {'wid': r.wid, 'tier': r.tier, 'query': text, 'year': None if pd.isna(r.year) else int(r.year), 'items': items}
        f.write(json.dumps(rec) + '\n'); f.flush()
        if i % 200 == 0: print(i, 'of', len(todo), time.strftime('%H:%M:%S'), flush=True)
        time.sleep(1.0)
print('DONE', flush=True)
