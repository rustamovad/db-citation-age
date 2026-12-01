# Step 1: venue text already present inside cited_title / fragments. Lexicon = venue strings already classified (field D/A/N), matched as whole phrases.
import pandas as pd, numpy as np, re
R='2nd_run_of_improving/results/'
c=pd.read_parquet('data/clean/citations_recovered.parquet')
known=c[c.cited_venue_best.notna()&c.venue_field_llm.isin(['D','A','N'])]
lex=known.groupby(known.cited_venue_best.str.strip().str.lower()).agg(n=('aoc','size'),field=('venue_field_llm',lambda s:s.mode().iat[0]),stype=('venue_type_llm',lambda s:s.mode().iat[0] if s.notna().any() else None),venue=('cited_venue_best','first'))
lex=lex[(lex.index.str.len()>=9)&(lex.n>=20)]   # long and frequent enough to be safe
lex=lex[~lex.index.str.fullmatch(r'[\W\d]+')]
KW=r'journal|proceedings|proc\.|conference|conf\.|transactions|trans\.|advances in|symposium|workshop|annals|letters|review|bulletin|communications of|international|acm |ieee |siam |lecture notes|arxiv|usenix'
lex=lex[lex.index.str.contains(KW)]
print('lexicon',len(lex))
pat=re.compile(r'(?<![a-z])('+'|'.join(sorted(map(re.escape,lex.index),key=len,reverse=True))+r')(?![a-z])')
def find(t):
    if not isinstance(t,str): return None
    m=pat.search(t.lower()); return m.group(1) if m else None
# precision check on rows whose venue is known and whose title contains a venue phrase
chk=known[known.cited_title.notna()].sample(60000,random_state=0).copy()
chk['hit']=chk.cited_title.map(find); h=chk[chk.hit.notna()]
h=h.assign(pred=h.hit.map(lex.field))
print('hits among known',len(h),'field agree',round((h.pred==h.venue_field_llm).mean(),3), 'venue string equal',round((h.hit==h.cited_venue_best.str.strip().str.lower()).mean(),3))
# apply to unknown
u=c[c.cited_venue_best.isna()].copy(); u['hit']=u.cited_title.map(find)
r=u[u.hit.notna()].copy(); r['field_new']=r.hit.map(lex.field); r['venue_new']=r.hit.map(lex.venue); r['type_new']=r.hit.map(lex.stype)
old=c.aoc>=10
print('unknown rows',len(u),'matched',len(r),'old unknown',(u.aoc>=10).sum(),'old matched',(r.aoc>=10).sum())
print(r.field_new.value_counts().to_dict()); print(r.venue_new.value_counts().head(15))
r[['citing_pid','cited_id','cited_year','cited_title','aoc','venue_new','field_new','type_new']].to_parquet('data/clean/venue_from_title_text.parquet')
r.sample(25,random_state=1)[['cited_title','venue_new','field_new']].to_csv(R+'e37_sample_check.csv',index=False)
