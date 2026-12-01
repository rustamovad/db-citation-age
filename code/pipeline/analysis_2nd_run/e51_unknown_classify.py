# Classify the 2,936 old reference pairs with unknown venue (after all recovery steps) into four types by rule, count them, write results/e51_unknown_types.csv.
# T1 web page / software / dataset / documentation (no venue exists); T2 parsing fragment (title field holds author names, a venue acronym or a few characters);
# T3 general topic or book-like title; T4 candidate paper (>=5 words, not T1-T3): lookup target for e52.
# Rules are heuristics; the sample printed at the end is for checking them by eye.
import sys, re, pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
S = 'scratch/'
src = open('2nd_run_of_improving/src/e31_scope_tasks.py').read().split('\n')
i = [n for n, l in enumerate(src) if 'to_parquet(c.OUT + "data/e31_pairs_dest.parquet")' in l][0]
code = '\n'.join(src[:i]) + '\nD[["citing_pid","wk","comm","period","citing_year","aoc","cited_year","cited_title","cited_venue","venue9","dest","field"]].to_parquet("' + S + 'old_pairs_full.parquet")\n'
exec(compile(code, 'e31part', 'exec'), {'__name__': '__main__'})
D = pd.read_parquet(S + 'old_pairs_full.parquet'); U = D[D.dest == 'Unknown venue'].copy().reset_index(drop=True)
raw = pd.read_parquet('data/clean/notitle_raw_strings.parquet')[['citing_pid', 'cited_id', 'raw']].drop_duplicates(['citing_pid', 'cited_id'])
U = U.merge(raw, left_on=['citing_pid', 'wk'], right_on=['citing_pid', 'cited_id'], how='left')
U['text'] = np.where(U.cited_title.fillna('').str.strip().str.len() >= 10, U.cited_title, U.raw.fillna('').str.replace(r'^unstructured:\s*', '', regex=True))
U['text'] = U.text.fillna('').astype(str).str.strip(); U['from_title'] = U.cited_title.fillna('').str.strip().str.len() >= 10
URL = re.compile(r'https?://|www\.|github|\.com\b|\.org\b|\.io\b|\.net\b|\.edu\b|repository|data ?set|documentation|manual|user guide|release notes|\bapi\b|website|blog|wikipedia|\bfaq\b|\bdocs\b|whitepaper|white paper|readme|\bsdk\b|download', re.I)
BOOK = re.compile(r'handbook|textbook|encyclopedia|lecture notes|ph\.?d\.? thesis|dissertation|master.?s thesis|^introduction to |^principles of |^foundations of |^fundamentals of |\bbook\b|\bchapter\b', re.I)
MONTH = r'(January|February|March|April|May|June|July|August|September|October|November|December)'
def author_like(t):
    t = t.strip(' .')
    if re.search(r'\bet al\b', t) and len(t.split()) < 14: return True
    if re.fullmatch(r"([A-Z][\w\.\'-]+ ){0,3}[A-Z][\w\.\'-]+(, (and )?([A-Z][\w\.\'-]+ ){0,3}[A-Z][\w\.\'-]+)+", t): return True      # Name Name, Name Name, and Name Name
    if re.fullmatch(r"([A-Z][\w\.\'-]+ ){1,3}and ([A-Z][\w\.\'-]+ ){0,3}[A-Z][\w\.\'-]+", t): return True
    if len(re.findall(r'\b[A-Z]\. ?([A-Z]\. ?)?[A-Z][a-z]+', t)) >= 2 and len(t.split()) < 12: return True
    return False
VENUEWORD = re.compile(r'^(proceedings|symposium|conference|workshop|annual|international|acm|ieee|journal|transactions)\b|\b\d+ ?-+ ?\d+\b|^pages?\b|\bpp\.|^[A-Z][a-z]+, [A-Z][a-z]+(, [A-Za-z]+)? ?\d*', re.I)
def typ(r):
    t = r.text; w = len(t.split())
    if len(t) < 10: return 'T2 parsing fragment'
    if URL.search(t) or re.search(r'\b(19|20)\d\d\. ' + MONTH + r' \d', t) or re.search(MONTH + r' \d+, (19|20)\d\d\b', t) and w <= 8: return 'T1 web / software / dataset'
    if author_like(t) or w == 1 or (VENUEWORD.search(t) and w <= 7) or re.search(r'\d+--\d+', t) and w <= 6: return 'T2 parsing fragment'
    if BOOK.search(t) or w <= 4: return 'T3 general topic / book-like'
    return 'T4 candidate paper'
U['type'] = [typ(r) for r in U.itertuples()]
cnt = U.type.value_counts().rename_axis('type').reset_index(name='pairs'); cnt['share'] = (cnt.pairs / len(U)).round(3)
cnt['distinct_works'] = cnt.type.map(U.groupby('type').text.apply(lambda s: s.str.lower().nunique()))
U.to_csv('2nd_run_of_improving/results/e51_unknown_pairs_typed.csv', index=False); cnt.to_csv('2nd_run_of_improving/results/e51_unknown_types.csv', index=False)
print('unknown pairs', len(U)); print(cnt.to_string())
print(pd.crosstab(U.type, U.period, normalize='columns').round(2).to_string())
pd.set_option('display.width', 250)
for t in sorted(U.type.unique()):
    print('\n==', t); print(U[U.type == t].sample(min(14, (U.type == t).sum()), random_state=1).text.str[:110].to_string())
