# Step 1 of source verification of agent-identified venues (no network): compare each agent outlet with the local DBLP list of the nine venues (1990-2025).
# Step 2 works (title known): fuzzy title match (rapidfuzz ratio >= 88 on normalised titles, or one title is a >=25-char prefix of the other), DBLP year within 1 of cited year.
#   Fuzzy because reference titles are damaged (ligatures 'e!cient', truncation).
# Step 3 works (raw string only): a DBLP title (>=5 words) inside the normalised raw string (exact), or for agent claims of a nine venue a partial_ratio >= 92 against DBLP titles of that venue, year within 1.
# Status: confirmed_dblp | venue_differs | not_in_dblp (agent says a nine venue, no DBLP match) | dblp_hit_agent_elsewhere (agent says another outlet, DBLP lists it in a nine venue) | no_check
# 'era' pre-1990: cited work older than the DBLP list, so a missing match says nothing; those rows are reported separately.
import pandas as pd, numpy as np, re
from rapidfuzz import fuzz, process
R = '2nd_run_of_improving/results/'
V9 = {"sigmod": "SIGMOD", "acm sigmod": "SIGMOD", "vldb": "VLDB", "pvldb": "VLDB", "proceedings of the vldb endowment": "VLDB", "icde": "ICDE", "pods": "PODS", "icdt": "ICDT", "edbt": "EDBT", "cidr": "CIDR", "tods": "TODS", "acm transactions on database systems": "TODS", "the vldb journal": "VLDB Journal", "vldb journal": "VLDB Journal"}
def norm(s): return re.sub(r'[^a-z0-9]+', ' ', str(s).lower()).strip()
def v9_strict(o): return V9.get(re.sub(r'[^a-z ]+', ' ', str(o).lower()).strip().replace('  ', ' '))
def v9(o):  # broader: also 'PVLDB (VLDB)', 'ACM TODS', 'ACM PODS', full conference names; workshops and SIGMOD Record excluded
    s = v9_strict(o)
    if s: return s
    n = ' '.join(re.sub(r'[^a-z ]+', ' ', str(o).lower()).split())
    if 'workshop' in n or 'record' in n or '@' in str(o) or 'companion' in n or 'demo' in n: return None
    if 'pvldb' in n or 'vldb endowment' in n: return 'VLDB'
    if 'vldb journal' in n: return 'VLDB Journal'
    if re.search(r'\btods\b', n) or 'transactions on database systems' in n: return 'TODS'
    if re.fullmatch(r'(acm |ieee )?(sigmod|pods|icde|icdt|edbt|cidr|vldb)( conference| symposium)?', n): return V9.get(re.sub(r'^(acm|ieee) ', '', n).split()[0])
    for k, v in [('management of data', 'SIGMOD'), ('principles of database systems', 'PODS'), ('international conference on data engineering', 'ICDE'), ('extending database technology', 'EDBT'), ('very large data bases', 'VLDB'), ('database theory', 'ICDT'), ('innovative data systems research', 'CIDR')]:
        if k in n: return v
    return None
d = pd.read_parquet('data/clean/dblp_papers.parquet'); d = d[d.title.notna()].copy()
d['nt'] = d.title.map(norm); d = d[d.nt.str.split().str.len() >= 3].reset_index(drop=True)
Y = {y: (g.nt.tolist(), g.venue.tolist(), g.dblp_key.tolist(), g.year.astype(int).tolist()) for y, g in d.groupby('year')}
def cands(y):
    nt, ve, ke, yr = [], [], [], []
    for yy in (y - 1, y, y + 1):
        if yy in Y: a = Y[yy]; nt += a[0]; ve += a[1]; ke += a[2]; yr += a[3]
    return nt, ve, ke, yr
def title_hits(t, y):
    nt, ve, ke, yr = cands(y); hits = []
    for m, sc, i in process.extract(t, nt, scorer=fuzz.ratio, score_cutoff=88, limit=3): hits.append((yr[i], ve[i], ke[i], sc))
    if not hits and len(t) >= 25:
        for i, x in enumerate(nt):
            if x.startswith(t) or (len(x) >= 25 and t.startswith(x)): hits.append((yr[i], ve[i], ke[i], 90))
    return hits
def status(agent_v9, hits):
    if hits:
        venues = {h[1] for h in hits}
        if agent_v9: return ('confirmed_dblp' if agent_v9 in venues else 'venue_differs'), (agent_v9 if agent_v9 in venues else sorted(venues)[0]), hits[0][2]
        return 'dblp_hit_agent_elsewhere', sorted(venues)[0], hits[0][2]
    return ('not_in_dblp' if agent_v9 else 'no_check'), None, None
c = pd.read_parquet('data/clean/citations_recovered.parquet'); c['k'] = c.citing_pid + '|' + c.cited_id
a2 = pd.read_parquet('data/clean/venue_from_agents.parquet').merge(c[['k', 'cited_title', 'cited_year']], on='k')
a3 = pd.read_parquet('data/clean/venue_from_agents_rawstrings.parquet')
raw = pd.read_parquet('data/clean/notitle_raw_strings.parquet')[['cited_id', 'citing_pid', 'cited_year', 'raw']].drop_duplicates(['cited_id', 'citing_pid'])
a3 = a3.merge(raw, on=['cited_id', 'citing_pid'], how='left')
rows = []
for r in a2.itertuples():
    y = int(r.cited_year); t = norm(r.cited_title); hits = title_hits(t, y) if len(t.split()) >= 3 else []
    s, dv, dk = status(v9(r.outlet), hits); rows.append((r.k, 'step2_title', r.wid, r.outlet, v9(r.outlet), s, dv, dk, y))
for r in a3.itertuples():
    av = v9(r.outlet); y = int(r.cited_year)
    if not isinstance(r.raw, str): rows.append((r.k, 'step3_raw', r.wid, r.outlet, av, 'no_check' if not av else 'not_in_dblp', None, None, y)); continue
    rn = ' ' + norm(r.raw) + ' '; nt, ve, ke, yr = cands(y); hits = []
    for i, x in enumerate(nt):
        if len(x.split()) >= 5 and (' ' + x + ' ') in rn: hits.append((yr[i], ve[i], ke[i], 100))
    if not hits and av:
        for i, x in enumerate(nt):
            if ve[i] == av and len(x.split()) >= 5 and fuzz.partial_ratio(x, rn) >= 92: hits.append((yr[i], ve[i], ke[i], 92))
    s, dv, dk = status(av, hits); rows.append((r.k, 'step3_raw', r.wid, r.outlet, av, s, dv, dk, y))
o = pd.DataFrame(rows, columns=['k', 'tier', 'wid', 'agent_outlet', 'agent_v9', 'status', 'dblp_venue', 'dblp_key', 'cited_year'])
o['era'] = np.where(o.cited_year < 1990, 'pre-1990', '1990+')
o['agent_v9_strict'] = o.agent_outlet.map(v9_strict)
print('rows where the main-pipeline alias list misses a nine-venue outlet:', int((o.agent_v9.notna() & o.agent_v9_strict.isna()).sum()), '->', o[o.agent_v9.notna() & o.agent_v9_strict.isna()].agent_outlet.value_counts().head(8).to_dict())
o.to_csv(R + 'e41_local_dblp_verification.csv', index=False)
print('rows', len(o), 'works', o.wid.nunique())
n9 = o[o.agent_v9.notna()]
print('\nagent claims one of the nine venues:', len(n9), 'rows')
print(pd.crosstab([n9.tier, n9.era], n9.status))
print('\nby claimed venue, 1990+ only'); m = n9[n9.era == '1990+']; print(pd.crosstab(m.agent_v9, m.status))
print('\nconflicts (agent elsewhere, DBLP lists it in a nine venue):', (o.status == 'dblp_hit_agent_elsewhere').sum())
print(o[o.status == 'dblp_hit_agent_elsewhere'][['tier', 'agent_outlet', 'dblp_venue']].value_counts().head(10))
