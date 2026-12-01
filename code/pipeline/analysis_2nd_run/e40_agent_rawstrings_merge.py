# Option 3: merge agent-identified outlets for old, unknown-venue references WITHOUT title (raw strings from Crossref/GROBID).
# Outlet from agents; field from existing venue-string lexicon, agent field only as fallback (same convention as e38).
import pandas as pd, glob, re
S='scratch/ag3/'
R='2nd_run_of_improving/results/'
w=pd.read_parquet(S+'works.parquet'); rm=pd.read_parquet(S+'rowmap.parquet')
o=pd.concat([pd.read_csv(f,keep_default_na=False).assign(batch=f[-7:-4]) for f in sorted(glob.glob(S+'out_*.csv'))],ignore_index=True)
print('works',len(w),'agent rows',len(o),'unique wid',o.wid.nunique(),'missing',len(set(w.wid)-set(o.wid)))
o=o.drop_duplicates('wid')
o['outlet']=o.outlet.astype(str).str.strip()
o['ident']=(o.outlet!='')&o.confidence.isin(['high','medium'])
print(o.confidence.value_counts().to_dict(),'identified',o.ident.sum(),round(o.ident.mean(),3))
c=pd.read_parquet('data/clean/citations_recovered.parquet')
kn=c[c.cited_venue_best.notna()&c.venue_field_llm.isin(['D','A','N'])]
def norm(s): return re.sub(r'[^a-z0-9 ]+',' ',s.lower()).strip()
kn=kn.assign(nv=kn.cited_venue_best.map(norm)); kn=kn[kn.nv.str.len()>=3]
lex=kn.groupby('nv').venue_field_llm.agg(lambda s:s.mode().iat[0])
alias={'pvldb':'proceedings of the vldb endowment','vldb':'vldb','sigmod':'sigmod','icde':'icde','pods':'pods','icdt':'icdt','edbt':'edbt','tods':'acm transactions on database systems','vldbj':'the vldb journal'}
def field_for(out,af):
    n=norm(out); n=alias.get(n,n)
    if n in lex.index: return lex[n],'lexicon'
    return (af if af in ('D','A','N') else 'U'),'agent'
r=o.apply(lambda x: field_for(x.outlet,x.field) if x.ident else (None,None),axis=1,result_type='expand'); o['field_final']=r[0]; o['field_src']=r[1]
print(o[o.ident].field_src.value_counts().to_dict(), o[o.ident].field_final.value_counts().to_dict())
m=rm.merge(w[['key','wid']],on='key').merge(o[['wid','outlet','outlet_type','confidence','ident','field_final','field_src']],on='wid')
m=m[m.ident]
g=pd.read_parquet('data/clean/notitle_raw_strings.parquet')[['cited_id','citing_pid']]
m=m.merge(g,on='cited_id'); m['k']=m.citing_pid+'|'+m.cited_id
m=m.drop_duplicates('k'); m.to_parquet('data/clean/venue_from_agents_rawstrings.parquet')
o.merge(w[['wid','raw','cited_year']],on='wid').to_csv(R+'e40_agent_outlets_rawstrings_by_work.csv',index=False)
m[['k','outlet','outlet_type','field_final','field_src','confidence']].to_csv(R+'e40_agent_outlets_rawstrings_keyed.csv',index=False)
c['k']=c.citing_pid+'|'+c.cited_id
old=c.aoc>=10
t=pd.read_parquet('data/clean/venue_from_title_text.parquet'); t['k']=t.citing_pid+'|'+t.cited_id
a=pd.read_parquet('data/clean/venue_from_agents.parquet')
ck=(c.cited_title.astype('string').str.lower().str.replace(r'\s+',' ',regex=True).str.strip()+'|'+c.cited_year.astype('Int64').astype('string'))
unk=old&c.cited_venue_best.isna(); r1=unk&c.k.isin(t.k); r2=unk&ck.isin(a.key)&~r1; r3=unk&c.k.isin(m.k)&~r1&~r2
print('old rows',old.sum(),'unknown before',unk.sum(),'step1',r1.sum(),'step2',r2.sum(),'step3',r3.sum(),
      'unknown after',(unk&~r1&~r2&~r3).sum(),round((unk&~r1&~r2&~r3).sum()/old.sum(),4))
print(m.field_final.value_counts(normalize=True).round(3).to_dict(), m.outlet_type.value_counts().head(6).to_dict())
print(m.outlet.value_counts().head(25))
