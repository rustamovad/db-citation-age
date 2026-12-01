# Draft hand-labelling sheet for the topic labeller: 300 old cited works, stratified by current group. Internal use only (titles; not part of the release).
import pandas as pd
S = 'scratch/'
D = pd.read_parquet(S + 'old_pairs_groups.parquet')
W = D.groupby('wk').agg(title=('cited_title', 'first'), venue=('cited_venue', 'first'), year=('cited_year', 'first'), pairs=('wk', 'size'), group=('main', 'first'), dest=('dest', 'first'), venue9=('venue9', 'first')).reset_index()
W = W[W.title.notna() & (W.title.str.len() > 12)]
Q = [('Unclear (books, series, preprints)', 100), ('Neighbouring fields', 50), ('Theory CS, statistics, maths', 30), ('Other outside (sciences, systems, engineering)', 30), ('In database', 90)]
parts = []
for g, n in Q:
    x = W[W.group == g]
    if g == 'In database': x = pd.concat([x[x.venue9.isin(['PODS', 'ICDT'])].sample(25, random_state=1), x[x.venue9.isin(['SIGMOD', 'VLDB', 'ICDE', 'EDBT', 'CIDR'])].sample(40, random_state=1), x[x.dest == 'Other DB venues'].sample(25, random_state=1)])
    else: x = x.sample(n, random_state=1)
    parts.append(x)
T = pd.concat(parts).sample(frac=1, random_state=7).reset_index(drop=True)   # shuffled, so the labeller does not see the group
T.insert(0, 'row', range(1, len(T) + 1))
T[['row', 'title', 'year']].assign(abstract='', topic_hand='', db_related_hand='', topic_hand_2='', db_related_hand_2='', note='').to_csv('2nd_run_of_improving/results/e68_topic_sample300.csv', index=False)
T[['row', 'wk', 'group', 'dest', 'venue9', 'venue', 'pairs']].to_csv('2nd_run_of_improving/results/e68_topic_sample300_KEY_do_not_open.csv', index=False)
print(len(T), T.group.value_counts().to_string())
