# Coverage of reference metadata (year, title, venue before/after recovery, DOI) by source, period, community
import pandas as pd, numpy as np
R='2nd_run_of_improving/results/'
c=pd.read_parquet('data/clean/citations_recovered.parquet')
p=pd.read_parquet('data/clean/papers.parquet')[['dblp_key','venue']].rename(columns={'venue':'cv'})
c=c.merge(p,left_on='citing_pid',right_on='dblp_key',how='left')
c['community']=c.cv.map({'PODS':'Theory','ICDT':'Theory','TODS':'Journal','VLDB Journal':'Journal'}).fillna('Systems')
c['period']=pd.cut(c.citing_year,[1989,1999,2009,2019,2025],labels=['1990-99','2000-09','2010-19','2020-25'])
c['old']=c.aoc>=10
c['has_year']=c.cited_year.notna()
c['has_title']=c.cited_title.notna()&(c.cited_title.str.strip().str.len()>=10)
c['venue_original']=c.cited_venue.notna()&(c.cited_venue.str.strip()!='')
c['venue_after_recovery']=c.cited_venue_best.notna()
c['has_doi']=c.cited_id.astype(str).str.startswith('10.')|c.cited_doi_found.notna()
f=['has_year','has_title','venue_original','venue_after_recovery','has_doi']
rows=[]
for k in ['source','period','community']:
    g=c.groupby(k,observed=True)[f].mean(); g['n']=c.groupby(k,observed=True).size(); g.insert(0,'by',k); rows.append(g.reset_index().rename(columns={k:'value'}))
o=c[c.old].groupby('period',observed=True)[f].mean(); o['n']=c[c.old].groupby('period',observed=True).size(); o.insert(0,'by','old references, period'); rows.append(o.reset_index().rename(columns={'period':'value'}))
a=pd.DataFrame([dict(by='all',value='all',**c[f].mean().to_dict(),n=len(c))]); rows.append(a)
sp=c.groupby(['source','period'],observed=True)[f].mean(); sp['n']=c.groupby(['source','period'],observed=True).size()
sp.reset_index().round(3).to_csv(R+'e36_reference_metadata_by_source_period.csv',index=False)
pd.concat(rows).round(3).to_csv(R+'e36_reference_metadata_coverage.csv',index=False)
# dropped references: raw lists, rows without a cited year (these are not in the analysis table)
meta=c.drop_duplicates('citing_doi')[['citing_doi','source','citing_year']].set_index('citing_doi')
out=[]
for fn,src in [('oa_refs','oa'),('grobid_refs','grobid'),('crossref_refs','crossref'),('crossref2_refs','crossref'),('s2t_refs','s2t'),('agent3_refs','agent3')]:
    d=pd.read_parquet(f'data/clean/{fn}.parquet'); d=d[d.citing_doi.isin(meta.index[meta.source==src])]
    out.append(dict(file=fn,source=src,raw_rows=len(d),no_year=int(d.cited_year.isna().sum()),share_no_year=round(d.cited_year.isna().mean(),3)))
D=pd.DataFrame(out); D.to_csv(R+'e36_references_dropped_no_year.csv',index=False); print(D); print(D.no_year.sum()/D.raw_rows.sum())
print(pd.concat(rows).round(3).to_string())
