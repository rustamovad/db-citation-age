# Final coverage numbers for the Data section: (a) share of old references touched by unconfirmed nine-venue claims, (b) venue coverage by source, period, community
# after ALL recovery steps (original + e30 recovery + agent steps 2-3), main track, chosen source only. (c) reconciliation of the 4.84% vs 5.13% unknown share.
import pandas as pd, numpy as np
R = '2nd_run_of_improving/results/'
p = pd.read_parquet('data/clean/papers.parquet').drop_duplicates('dblp_key')
main = set(p[p.track == 'main'].dblp_key)
c = pd.read_parquet('data/clean/citations_recovered.parquet'); c['k'] = c.citing_pid + '|' + c.cited_id
c = c[c.citing_pid.isin(main)].copy()
pv = p.set_index('dblp_key').venue
c['community'] = c.citing_pid.map(pv).map({'PODS': 'Theory', 'ICDT': 'Theory', 'TODS': 'Journal', 'VLDB Journal': 'Journal'}).fillna('Systems')
c['period'] = pd.cut(c.citing_year, [1989, 1999, 2009, 2019, 2025], labels=['1990-99', '2000-09', '2010-19', '2020-25'])
c['old'] = c.aoc >= 10
a2 = set(pd.read_parquet('data/clean/venue_from_agents.parquet').k); a3 = set(pd.read_parquet('data/clean/venue_from_agents_rawstrings.parquet').k)
c['agent'] = c.k.isin(a2 | a3)
c['v_orig'] = c.cited_venue.notna() & (c.cited_venue.str.strip() != '')
c['v_rec'] = c.cited_venue_best.notna()
c['v_final'] = c.v_rec | c.agent
print('main-track rows', len(c), 'old rows', int(c.old.sum()), 'chosen source only (as in analysis table)')
# (a) unconfirmed nine-venue claims
o = pd.read_csv(R + 'e41_local_dblp_verification.csv'); d46 = pd.read_csv(R + 'e46_crossref_verification.csv'); d48 = pd.read_csv(R + 'e48_openalex_verification.csv')
conf = set(o[o.status == 'confirmed_dblp'].wid) | set(d46[d46.status == 'confirmed_crossref'].wid) | set(d48[d48.status == 'confirmed_openalex'].wid)
u = o[o.agent_v9.notna() & ~o.wid.isin(conf) & o.k.isin(set(c.k))]
oldk = set(c[c.old].k)
print('unconfirmed nine-venue claims: works', u.wid.nunique(), 'rows (main track)', len(u), 'of which old', int(u.k.isin(oldk).sum()))
print('share of old rows', round(u.k.isin(oldk).sum() / c.old.sum(), 5), ' share of all rows', round(len(u) / len(c), 5))
print('claimed venues (rows):', u.agent_v9.value_counts().to_dict())
# (b) coverage
f = ['v_orig', 'v_rec', 'v_final']
rows = []
for k in ['source', 'period', 'community']:
    g = c.groupby(k, observed=True)[f].mean(); g['n'] = c.groupby(k, observed=True).size(); g.insert(0, 'by', k); rows.append(g.reset_index().rename(columns={k: 'value'}))
og = c[c.old].groupby('period', observed=True)[f].mean(); og['n'] = c[c.old].groupby('period', observed=True).size(); og.insert(0, 'by', 'old, period'); rows.append(og.reset_index().rename(columns={'period': 'value'}))
oc = c[c.old].groupby('community', observed=True)[f].mean(); oc['n'] = c[c.old].groupby('community', observed=True).size(); oc.insert(0, 'by', 'old, community'); rows.append(oc.reset_index().rename(columns={'community': 'value'}))
rows.append(pd.DataFrame([dict(by='all', value='all', **c[f].mean().to_dict(), n=len(c))])); rows.append(pd.DataFrame([dict(by='old', value='old', **c[c.old][f].mean().to_dict(), n=int(c.old.sum()))]))
T = pd.concat(rows); T.round(4).to_csv(R + 'e49_venue_coverage_final.csv', index=False); print(T.round(3).to_string())
sp = c.groupby(['source', 'period'], observed=True)[f].mean().round(3); sp['n'] = c.groupby(['source', 'period'], observed=True).size(); sp.to_csv(R + 'e49_venue_coverage_source_period.csv'); print(sp.to_string())
# (c) the two unknown shares
print('unknown (all rows, no venue after recovery, before agents):', round(1 - c.v_rec.mean(), 4), ' after agents:', round(1 - c.v_final.mean(), 4))
D = pd.read_parquet('2nd_run_of_improving/data/e31_pairs_dest.parquet')
print('e31 pairs', len(D), 'unknown venue share of pairs', round((D.dest == 'Unknown venue').mean(), 4))
