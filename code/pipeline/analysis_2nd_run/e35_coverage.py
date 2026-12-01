# Coverage checks: (1) who is missing from the study, (2) are incomplete reference lists biased for mAoC
import pandas as pd, numpy as np, re
R='2nd_run_of_improving/results/'
t=pd.read_parquet('data/clean/dblp_tracks.parquet').drop_duplicates('dblp_key')
d=pd.read_parquet('data/clean/dblp_papers.parquet').merge(t,on='dblp_key')
d=d[(d.track=='main')&d.year.between(1990,2025)].copy()
p=pd.read_parquet('data/clean/papers.parquet'); p=p[(p.track=='main')&p.year.between(1990,2025)].copy()
d['in_study']=d.dblp_key.isin(p.dblp_key)
def npg(s):
    if not isinstance(s,str): return np.nan
    m=re.match(r'^(?:\d+:)?(\d+)\s*-\s*(?:\d+:)?(\d+)$',s.strip())
    if m:
        a,b=int(m[1]),int(m[2]); return b-a+1 if b>=a else np.nan
    return 1 if re.match(r'^\d+$',s.strip()) else np.nan
d['pages_n']=d.pages.map(npg)
d['short']=d.pages_n<=4
pat='keynote|panel|tutorial|invited|demo|abstract|workshop|session|index|foreword|preface|welcome|message|committee|award|talk|introduction'
d['special']=d.title.str.lower().str.contains(pat)
d['period']=pd.cut(d.year,[1989,1999,2009,2019,2025],labels=['1990-99','2000-09','2010-19','2020-25'])
A=d.groupby('in_study').agg(n=('dblp_key','size'),short_le4=('short','mean'),pages_unknown=('pages_n',lambda s:s.isna().mean()),
    special_title=('special','mean'),median_pages=('pages_n','median')).round(3)
print(A)
# among missing, how many are 'short or special or no pages'
m=d[~d.in_study]
m_explained=(m.short|m.special|m.pages_n.isna())
print('missing',len(m),'short/special/no-pages',m_explained.sum(),round(m_explained.mean(),3))
# coverage among papers that look like full papers (>=5 pages)
f=d[(d.pages_n>=5)]
cov_full=f.groupby('venue').in_study.agg(['size','mean']).round(3); print(cov_full)
print('full papers coverage',round(f.in_study.mean(),3), 'by period'); print(f.groupby('period',observed=True).in_study.mean().round(3))
cov=d.groupby(['venue','period'],observed=True).in_study.agg(n='size',covered='mean').round(3)
cov.to_csv(R+'e35_coverage_by_venue_period.csv')
fc=f.groupby(['venue','period'],observed=True).in_study.agg(n='size',covered='mean').round(3)
fc.to_csv(R+'e35_coverage_fullpapers_by_venue_period.csv')
A.to_csv(R+'e35_missing_vs_included.csv')
m.assign(explained=m_explained)[['dblp_key','venue','year','pages','title','short','special','explained']].to_csv(R+'e35_missing_papers.csv',index=False)

# (2) mAoC by completeness
c=pd.read_parquet('data/clean/citations_recovered.parquet')
c['age']=c.citing_year-c.cited_year
g=c.groupby('citing_pid').age.mean().rename('maoc')
p=p.merge(g,left_on='dblp_key',right_index=True,how='left')
p['period']=pd.cut(p.year,[1989,1999,2009,2019,2025],labels=['1990-99','2000-09','2010-19','2020-25'])
p['grp']=p.venue.map({'PODS':'Theory','ICDT':'Theory','TODS':'Journal','VLDB Journal':'Journal'}).fillna('Systems')
p['complete']=np.where(p.incomplete,'flagged incomplete',np.where(p.refs_s2_ratio.notna()&(p.refs_s2_ratio<0.8),'ratio<0.8',np.where(p.refs_s2_ratio.isna(),'no S2 check','complete (ratio>=0.8)')))
print(p.complete.value_counts())
T=p.groupby(['period','complete'],observed=True).maoc.agg(['size','mean']).round(2).unstack(); print(T)
T.to_csv(R+'e35_maoc_by_completeness.csv')
# paired comparison within venue x period
ok=p[p.complete=='complete (ratio>=0.8)']
bad=p[p.complete.isin(['flagged incomplete','ratio<0.8'])]
for nm,x in [('complete',ok),('incomplete/low ratio',bad)]:
    print(nm,len(x),x.maoc.mean().round(2))
# sensitivity: theory-systems gap and group means with all vs complete only
rows=[]
for lab,x in [('all papers',p),('complete lists only',ok)]:
    s=x.groupby(['period','grp'],observed=True).maoc.mean().unstack(); s['gap_T-S']=s.Theory-s.Systems; s['n']=x.groupby('period',observed=True).size(); s['set']=lab; rows.append(s.reset_index())
S=pd.concat(rows).round(2); print(S); S.to_csv(R+'e35_sensitivity_complete_only.csv',index=False)
# regression-ish check: within venue-period, difference incomplete - complete
dd=[]
for (v,pe),x in p.groupby(['venue','period'],observed=True):
    a=x[x.complete=='complete (ratio>=0.8)'].maoc; b=x[x.complete.isin(['flagged incomplete','ratio<0.8'])].maoc
    if len(a)>=10 and len(b)>=10: dd.append((v,pe,len(a),len(b),b.mean()-a.mean()))
dd=pd.DataFrame(dd,columns=['venue','period','n_complete','n_incomplete','diff_incomplete_minus_complete'])
w=np.average(dd.diff_incomplete_minus_complete,weights=np.minimum(dd.n_complete,dd.n_incomplete))
print(dd.round(2)); print('weighted mean diff (years)',round(w,2), 'cells',len(dd), 'positive',(dd.diff_incomplete_minus_complete>0).sum())
dd.to_csv(R+'e35_incomplete_vs_complete_by_cell.csv',index=False)
