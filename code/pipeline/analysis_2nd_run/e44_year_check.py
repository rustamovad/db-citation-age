# Accuracy check of cited year: 200 random references (main-track study papers, stratified by reference source) against an independent record.
# Independent record: Crossref by DOI when the reference id is a DOI, otherwise Crossref bibliographic search on the cited title (accepted at title similarity >= 90).
# Sources whose year came from Crossref itself (DOI rows) are compared with OpenAlex by DOI instead. Sample seed 11. Output: results/e44_year_check.csv and a summary.
import pandas as pd, numpy as np, re, time, json, sys, urllib.request, urllib.parse
from rapidfuzz import fuzz
sys.path.insert(0, 'src'); import openalex as oa
R = '2nd_run_of_improving/results/'
c = pd.read_parquet('data/clean/citations_recovered.parquet')
p = pd.read_parquet('data/clean/papers.parquet'); main = set(p[p.track == 'main'].dblp_key)
c = c[c.citing_pid.isin(main) & c.cited_year.notna()].copy()
c['is_doi'] = c.cited_id.str.startswith('10.')
c['usable'] = c.is_doi | (c.cited_title.fillna('').str.len() >= 15)
print('usable for a check (title or DOI):', round(c.usable.mean(), 3), 'of', len(c), flush=True)
c = c[c.usable]
quota = {'oa': 70, 'grobid': 60, 'crossref': 60, 's2t': 10}
s = pd.concat([c[c.source == k].sample(n, random_state=11) for k, n in quota.items()], ignore_index=True)
def norm(t): return re.sub(r'[^a-z0-9]+', ' ', str(t).lower()).strip()
def get(u):
    r = urllib.request.Request(u, headers={'User-Agent': 'citation-amnesia-verification/1.0'})
    return json.loads(urllib.request.urlopen(r, timeout=30).read())
out = []
for r in s.itertuples():
    ref_year, how, rec_title, rec_type = None, None, None, None
    try:
        if r.is_doi:
            if r.source == 'crossref':   # year came from Crossref: compare with OpenAlex
                j = oa._get(f'/works/doi:{r.cited_id.lower()}', {'select': 'publication_year,title'}, retries=3) or {}
                ref_year, how, rec_title = j.get('publication_year'), 'openalex_doi', j.get('title')
            else:
                m = get('https://api.crossref.org/works/' + urllib.parse.quote(r.cited_id))['message']
                ref_year, how, rec_title, rec_type = (m.get('issued', {}).get('date-parts') or [[None]])[0][0], 'crossref_doi', (m.get('title') or [''])[0], m.get('type')
        else:
            items = get('https://api.crossref.org/works?rows=3&select=title,issued,type&query.bibliographic=' + urllib.parse.quote(str(r.cited_title)[:250]))['message']['items']
            best = max(items, key=lambda x: fuzz.ratio(norm(r.cited_title), norm((x.get('title') or [''])[0])), default=None)
            if best and fuzz.ratio(norm(r.cited_title), norm((best.get('title') or [''])[0])) >= 90 and best.get('type') not in ('reference-entry', 'peer-review'):
                ref_year, how, rec_title, rec_type = (best.get('issued', {}).get('date-parts') or [[None]])[0][0], 'crossref_title', (best.get('title') or [''])[0], best.get('type')
    except Exception as e: how = 'error ' + str(e)[:30]
    out.append(dict(source=r.source, cited_id=r.cited_id, cited_title=r.cited_title, our_year=int(r.cited_year), ref_year=ref_year, how=how, rec_type=rec_type, citing_year=r.citing_year))
    time.sleep(1.2)
d = pd.DataFrame(out); d.to_csv(R + 'e44_year_check.csv', index=False)
f = d[d.ref_year.notna()].copy(); f['diff'] = f.our_year - f.ref_year
print('sample', len(d), 'with an independent record', len(f), round(len(f) / len(d), 3))
print('exact', round((f['diff'] == 0).mean(), 3), 'within 1 year', round((f['diff'].abs() <= 1).mean(), 3), 'off by more than 1', int((f['diff'].abs() > 1).sum()), 'of', len(f))
print(f.groupby('source').apply(lambda g: pd.Series({'n': len(g), 'exact': (g['diff'] == 0).mean(), 'within1': (g['diff'].abs() <= 1).mean(), 'mean_diff': g['diff'].mean()})).round(3))
print('mean absolute AoC error (years):', round(f['diff'].abs().mean(), 3), ' mean signed (ours minus record):', round(f['diff'].mean(), 3))
print(f[f['diff'].abs() > 1][['source', 'cited_title', 'our_year', 'ref_year']].to_string(max_colwidth=55))
