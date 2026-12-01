# Review list for the user's Reference Check Desk: agent-identified works claimed to be in one of the nine venues and still unconfirmed after local DBLP (e41), Crossref (e46) and OpenAlex (e48).
# Main-track old pairs only. One row per work (claim), most-cited first. Column 'why_flagged' says what the checks found.
import pandas as pd, json
R = '2nd_run_of_improving/'
p = pd.read_parquet('data/clean/papers.parquet').drop_duplicates('dblp_key'); main = set(p[p.track == 'main'].dblp_key)
o = pd.read_csv(R + 'results/e41_local_dblp_verification.csv'); o['citing_pid'] = o.k.str.split('|').str[0]; o = o[o.citing_pid.isin(main)]
d46 = pd.read_csv(R + 'results/e46_crossref_verification.csv').set_index('wid'); d48 = pd.read_csv(R + 'results/e48_openalex_verification.csv').set_index('wid')
conf = set(o[o.status == 'confirmed_dblp'].wid) | set(d46[d46.status == 'confirmed_crossref'].index) | set(d48[d48.status == 'confirmed_openalex'].index)
u = o[o.agent_v9.notna() & ~o.wid.isin(conf)]
q = {}
for l in open(R + 'data/e42_crossref_raw.jsonl'):
    j = json.loads(l)
    if 'query' in j: q[j['wid']] = j['query']
g = u.groupby(['wid', 'agent_v9']).agg(agent_outlet=('agent_outlet', 'first'), cited_year=('cited_year', 'first'), rows=('k', 'size'), example_citing_paper=('citing_pid', 'first'), e41=('status', 'first')).reset_index()
g['title_or_raw_string'] = g.wid.map(q)
g['crossref_says'] = g.wid.map(d46.status); g['crossref_venue'] = g.wid.map(d46.crossref_container); g['crossref_title'] = g.wid.map(d46.crossref_title)
g['openalex_says'] = g.wid.map(d48.status); g['openalex_venue'] = g.wid.map(d48.openalex_source)
def why(r):
    w = []
    if r.e41 == 'venue_differs': w.append('DBLP lists the match in a different venue')
    if r.crossref_says == 'venue_differs': w.append('Crossref lists a different venue')
    if r.openalex_says == 'venue_differs': w.append('OpenAlex lists a different venue')
    if not w: w.append('pre-1990 (DBLP list starts 1990), no match elsewhere' if r.cited_year < 1990 else 'not found in DBLP (1990+), Crossref or OpenAlex')
    return '; '.join(w)
g['why_flagged'] = g.apply(why, axis=1)
g['priority'] = (g.cited_year >= 1990).astype(int) * 2 + g.why_flagged.str.contains('different venue').astype(int) * 3
g = g.sort_values(['priority', 'rows'], ascending=[False, False]).drop(columns='priority')
g.to_csv(R + 'results/e53_core_venue_review_list.csv', index=False)
print('works', len(g), 'rows', int(g.rows.sum())); print(g.why_flagged.value_counts().to_string()); print(g.agent_v9.value_counts().to_dict())
print(g.head(12)[['agent_outlet', 'cited_year', 'rows', 'title_or_raw_string']].to_string(max_colwidth=80))
