# Compare prompt v1 vs v2 labels on the 300-work sample (title-only and title+abstract).
import pandas as pd, sys
R='results/'
T=pd.read_csv(R+'e68_topic_sample300.csv').set_index('row').title; K=pd.read_csv(R+'e68_topic_sample300_KEY_do_not_open.csv').set_index('row')
def L(f): return pd.read_json(R+f,lines=True).set_index('row')
for name,f1,f2 in [('title only','e69_gemma_sample300_title.jsonl','e69_gemma_sample300_title_v2.jsonl'),('title+abstract','e69_gemma_sample300_titleabs.jsonl','e69_gemma_sample300_titleabs_v2.jsonl')]:
    a,b=L(f1),L(f2); idx=a.index.intersection(b.index)
    if name!='title only': idx=[r for r in idx if a.loc[r,'mode']=='title+abstract']
    a,b=a.loc[idx],b.loc[idx]; n=len(idx); print(f'\n=== {name}: {n} works')
    ch=a.topic!=b.topic; print('topic changed',ch.sum(),f'({ch.mean():.1%})','; db_related changed',(a.db_related!=b.db_related).sum())
    print('conf mean',a.confidence.mean().round(2),'->',b.confidence.mean().round(2),'; conf>=4:',(a.confidence>=4).sum(),'->',(b.confidence>=4).sum())
    print(pd.crosstab(a.topic,b.topic,rownames=['v1'],colnames=['v2']))
    ts=a.topic.isin(['DB-Theory','DB-Systems'])|b.topic.isin(['DB-Theory','DB-Systems'])
    print('theory<->systems flips: v1 Theory->v2 Systems',((a.topic=='DB-Theory')&(b.topic=='DB-Systems')).sum(),'; v1 Systems->v2 Theory',((a.topic=='DB-Systems')&(b.topic=='DB-Theory')).sum())
    g=K.loc[idx,'group'];v9=K.loc[idx,'venue9']
    for lab,nm in [(a,'v1'),(b,'v2')]:
        p=lab[v9.isin(['PODS','ICDT']).values]; s=lab[v9.isin(['SIGMOD','VLDB','ICDE','EDBT','CIDR']).values]
        print(nm,f'theory venues -> DB-Theory {(p.topic=="DB-Theory").sum()}/{len(p)}; systems venues -> DB-Systems {(s.topic=="DB-Systems").sum()}/{len(s)}, DB-Theory {(s.topic=="DB-Theory").sum()}/{len(s)}')
    x=a[['topic','confidence']].join(b[['topic','confidence']],rsuffix='2').join(T)
    print(x[ch.values][['title','topic','topic2','confidence','confidence2']].head(14).to_string(max_colwidth=62))
    if 1 in idx: print('row 1:',a.loc[1,'topic'],a.loc[1,'confidence'],'->',b.loc[1,'topic'],b.loc[1,'confidence'])
