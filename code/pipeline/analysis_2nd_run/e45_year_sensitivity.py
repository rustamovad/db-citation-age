# Effect of dropped (no-year) references on mAoC: (1) add the 3,173 recovered years; (2) bound for the rows still without a year.
import pandas as pd, numpy as np
R='2nd_run_of_improving/results/'
P=pd.read_parquet('data/clean/papers.parquet').drop_duplicates('dblp_key').set_index('dblp_key'); P=P[P.track=='main']
C=pd.read_parquet('data/clean/citations_recovered.parquet'); C=C[C.citing_pid.isin(P.index)]
rec=pd.read_parquet('data/clean/cited_year_recovered.parquet'); rec['pid']=rec.pid.astype(str)
comm={'PODS':'Theory','ICDT':'Theory','SIGMOD':'Systems','VLDB':'Systems','ICDE':'Systems','EDBT':'Systems','CIDR':'Systems','TODS':'Journals','VLDB Journal':'Journals'}
per=lambda y:'1990-99' if y<2000 else '2000-09' if y<2010 else '2010-19' if y<2020 else '2020-25'
base=C[['citing_pid','aoc']].rename(columns={'citing_pid':'pid'}); base=base[(base.aoc>=0)&(base.aoc<=100)]
new=rec[rec.new_year.notna()].copy(); new['aoc']=new.citing_year-new.new_year; new=new[(new.aoc>=0)&(new.aoc<=100)][['pid','aoc']]
rem=rec[rec.new_year.isna()].groupby('pid').size().rename('n_missing')
def mA(d):
    g=d.groupby('pid').aoc.agg(['mean','size']); g=g[g['size']>=5]; return g['mean']
m0=mA(base); m1=mA(pd.concat([base,new]))
t=pd.DataFrame({'m0':m0,'m1':m1}).join(P[['venue','year']]); t['comm']=t.venue.map(comm); t['per']=t.year.map(per)
nk=base.groupby('pid').size().rename('n_kept'); t=t.join(nk).join(rem).fillna({'n_missing':0}); t['share_missing']=t.n_missing/(t.n_kept+t.n_missing)
g=t.groupby(['comm','per']).agg(papers=('m0','size'),mAoC_now=('m0','mean'),mAoC_with_recovered=('m1','mean'),share_missing=('share_missing','mean')); g['change']=(g.mAoC_with_recovered-g.mAoC_now)
g['max_shift_if_dropped_differ_by_10y']=g.share_missing*10
print(g.round(3).to_string()); g.round(4).to_csv(R+'e45_year_sensitivity.csv')
gap=lambda c:(t[t.comm=='Theory'].groupby('per')[c].mean()-t[t.comm=='Systems'].groupby('per')[c].mean())
print('theory-minus-systems gap now',gap('m0').round(2).to_dict()); print('with recovered years',gap('m1').round(2).to_dict())
print('papers whose list loses >10% of references to missing years:',int((t.share_missing>0.10).sum()),'of',len(t))
print('share of rows still without year (main track):',round(rec.new_year.isna().sum()/(len(C)+rec.new_year.isna().sum()),4))
