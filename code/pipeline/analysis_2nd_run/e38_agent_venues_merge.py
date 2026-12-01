# Step 2: merge agent-identified outlets for old, titled, unknown-venue works. Field is assigned from the existing venue-string labels (same convention); agent field only as fallback.
import pandas as pd, numpy as np, glob, re
S='scratch/ag/'
R='2nd_run_of_improving/results/'
w=pd.read_parquet(S+'works.parquet'); rm=pd.read_parquet(S+'rowmap.parquet')
o=pd.concat([pd.read_csv(f).assign(batch=f[-7:-4]) for f in sorted(glob.glob(S+'out_*.csv'))],ignore_index=True)
print('works',len(w),'agent rows',len(o),'unique wid',o.wid.nunique(),'missing',len(set(w.wid)-set(o.wid)))
o=o.drop_duplicates('wid')
o['outlet']=o.outlet.fillna('').astype(str).str.strip()
o['ident']=(o.outlet!='')&o.confidence.isin(['high','medium'])
print(o.confidence.value_counts().to_dict(),'identified',o.ident.sum(),round(o.ident.mean(),3))
# lexicon from existing labels: normalised venue string -> field
c=pd.read_parquet('data/clean/citations_recovered.parquet')
kn=c[c.cited_venue_best.notna()&c.venue_field_llm.isin(['D','A','N'])]
def norm(s): return re.sub(r'[^a-z0-9 ]+',' ',s.lower()).strip()
kn=kn.assign(nv=kn.cited_venue_best.map(norm)); kn=kn[kn.nv.str.len()>=3]
lex=kn.groupby('nv').venue_field_llm.agg(lambda s:s.mode().iat[0])
# acronym aliases frequently output by agents
alias={'pvldb':'proceedings of the vldb endowment','vldb':'vldb','sigmod':'sigmod','icde':'icde','pods':'pods','icdt':'icdt','edbt':'edbt','tods':'acm transactions on database systems','vldbj':'the vldb journal'}
def field_for(out,agent_field):
    n=norm(out); n=alias.get(n,n)
    if n in lex.index: return lex[n],'lexicon'
    return (agent_field if agent_field in ('D','A','N') else 'U'),'agent'
r=o.apply(lambda x: field_for(x.outlet,x.field) if x.ident else (None,None),axis=1,result_type='expand'); o['field_final']=r[0]; o['field_src']=r[1]
print(o[o.ident].field_src.value_counts().to_dict(), o[o.ident].field_final.value_counts().to_dict())
# attach to rows
m=rm.merge(w[['key','wid']],on='key').merge(o[['wid','outlet','outlet_type','confidence','ident','field_final','field_src']],on='wid')
m=m[m.ident]
m.to_parquet('data/clean/venue_from_agents.parquet')
print('rows recovered',len(m),'of',len(rm))
o.to_csv(R+'e38_agent_outlets_by_work.csv',index=False)
# coverage effect on old pairs
c['k']=c.citing_pid+'|'+c.cited_id
old=c.aoc>=10
t=pd.read_parquet('data/clean/venue_from_title_text.parquet'); t['k']=t.citing_pid+'|'+t.cited_id
unk=old&c.cited_venue_best.isna()
print('old rows',old.sum(),'unknown before',unk.sum(),round(unk.sum()/old.sum(),4))
r1=unk&c.k.isin(t.k); r2=unk&c.k.isin(m.k)
print('recovered step1',r1.sum(),'step2',r2.sum(),'unknown after',(unk&~r1&~r2).sum(),round((unk&~r1&~r2).sum()/old.sum(),4))
x=m.merge(c[['k','cited_year']],on='k'); print(x.field_final.value_counts(normalize=True).round(3).to_dict(), x.outlet_type.value_counts().head(6).to_dict())
print(m.outlet.value_counts().head(25))
