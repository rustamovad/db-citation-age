# Acceptance of OpenAlex candidates (e47) for agent-identified venues not confirmed by local DBLP (e41).
# Strict rule: candidate type is a work (not reference-entry/peer-review/other); year within 1 of cited year (when known);
# title match: step2 = ratio>=90 against the cited title; step3 = candidate title (>=5 words) contained in the raw string (partial_ratio>=92).
# Venue: candidate container compared with agent outlet: both map to the same nine venue (v9) or fuzzy ratio>=80 on normalised names -> confirmed;
# otherwise venue_differs (review list, never overwrites). Output: results/e48_openalex_verification.csv + summary.
import pandas as pd, json, re, sys
from rapidfuzz import fuzz
sys.path.insert(0, '2nd_run_of_improving/src')
R = '2nd_run_of_improving/results/'
V9 = {"sigmod": "SIGMOD", "acm sigmod": "SIGMOD", "vldb": "VLDB", "pvldb": "VLDB", "proceedings of the vldb endowment": "VLDB", "icde": "ICDE", "pods": "PODS", "icdt": "ICDT", "edbt": "EDBT", "cidr": "CIDR", "tods": "TODS", "acm transactions on database systems": "TODS", "the vldb journal": "VLDB Journal", "vldb journal": "VLDB Journal"}
def norm(s): return re.sub(r'[^a-z0-9]+', ' ', str(s).lower()).strip()
def v9(o):
    n = ' '.join(re.sub(r'[^a-z ]+', ' ', str(o).lower()).split())
    if n in V9: return V9[n]
    if 'workshop' in n or 'record' in n or 'companion' in n or 'demo' in n: return None
    if 'pvldb' in n or 'vldb endowment' in n: return 'VLDB'
    if 'vldb journal' in n: return 'VLDB Journal'
    if re.search(r'\btods\b', n) or 'transactions on database systems' in n: return 'TODS'
    for k, v in [('management of data', 'SIGMOD'), ('principles of database systems', 'PODS'), ('international conference on data engineering', 'ICDE'), ('extending database technology', 'EDBT'), ('very large data bases', 'VLDB'), ('database theory', 'ICDT'), ('innovative data systems research', 'CIDR')]:
        if k in n: return v
    return None
o = pd.read_csv(R + 'e41_local_dblp_verification.csv')
w = o.drop_duplicates('wid').set_index('wid')[['agent_outlet', 'agent_v9', 'cited_year']]
OKT = {'article', 'book', 'book-chapter', 'dissertation', 'report', 'preprint', 'review', 'other'}
rows = []
for line in open('2nd_run_of_improving/data/e47_openalex_raw.jsonl'):
    j = json.loads(line); wid = j['wid']
    if wid not in w.index: continue
    a = w.loc[wid]
    if 'error' in j: rows.append((wid, j['tier'], a.agent_outlet, 'error', None, None, None)); continue
    q = norm(j['query']); y = j.get('year') or (None if pd.isna(a.cited_year) else int(a.cited_year)); best = None
    for it in j['items']:
        t = norm(it['title'] or ''); ok = it['type'] in OKT and len(t.split()) >= 3
        if ok and y and it['year'] and abs(int(it['year']) - int(y)) > 1: ok = False
        if ok:
            ok = fuzz.ratio(q, t) >= 90 if j['tier'] == 'step2_title' else (len(t.split()) >= 5 and fuzz.partial_ratio(t, q) >= 92)
        if ok: best = it; break
    if not best: rows.append((wid, j['tier'], a.agent_outlet, 'no_openalex_match', None, None, None)); continue
    c = best['source']; cv = v9(c)
    if not c: st = 'match_no_container'
    elif a.agent_v9 and cv: st = 'confirmed_openalex' if cv == a.agent_v9 else 'venue_differs'
    else: st = 'confirmed_openalex' if fuzz.token_set_ratio(norm(c), norm(a.agent_outlet)) >= 80 else 'venue_differs'
    rows.append((wid, j['tier'], a.agent_outlet, st, c, best['title'], best['doi']))
d = pd.DataFrame(rows, columns=['wid', 'tier', 'agent_outlet', 'status', 'openalex_source', 'openalex_title', 'doi'])
d.to_csv(R + 'e48_openalex_verification.csv', index=False)
print('works with a OpenAlex record fetched', len(d))
print(d.status.value_counts()); print(pd.crosstab(d.tier, d.status))
loc = o[o.status == 'confirmed_dblp'].wid.nunique() + (pd.read_csv(R + 'e46_crossref_verification.csv').status == 'confirmed_crossref').sum(); print('confirmed locally (e41):', loc)
tot = o.wid.nunique(); conf = loc + (d.status == 'confirmed_openalex').sum(); print('total works', tot, 'confirmed (local+OpenAlex)', conf, round(conf / tot, 3))
print(d[d.status == 'venue_differs'][['agent_outlet', 'openalex_source']].head(15).to_string())
