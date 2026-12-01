# Abstracts for the 2,500 sampled citing papers by DOI (OpenAlex singleton lookup; <= 2,500 lookups). Resumable.
import pandas as pd, json, sys, time
from pathlib import Path
sys.path.insert(0, 'src'); import openalex as oa
d = Path('2nd_run_of_improving')
K = pd.read_csv(d/'data/e75_citing_key.csv'); P = pd.read_parquet('data/clean/dblp_papers_ee.parquet')[['dblp_key', 'doi', 'ee']]
K = K.merge(P, on='dblp_key', how='left')
import re
def doi(r):
    for v in (r.doi, r.ee):
        if isinstance(v, str):
            m = re.search(r'10\.\d{4,9}/\S+', v)
            if m: return m.group(0)
K['d'] = K.apply(doi, axis=1); print('with DOI', K.d.notna().sum(), 'of', len(K), flush=True)
out = d/'data/e83_citing_abstracts.jsonl'; done = set(pd.read_json(out, lines=True).row) if out.exists() and out.stat().st_size else set()
def inv(ix): return ' '.join(t for _, t in sorted((p, t) for t, ps in ix.items() for p in ps)) if ix else None
with out.open('a') as f:
    for r in K[K.d.notna() & ~K.row.isin(done)].itertuples():
        ab = None
        try: x = oa._get('/works/doi:' + r.d, {'select': 'id,abstract_inverted_index'}); ab = inv((x or {}).get('abstract_inverted_index'))
        except oa.BudgetExhausted: print('budget exhausted', flush=True); break
        except Exception: pass
        f.write(json.dumps({'row': int(r.row), 'abstract': ab}) + '\n'); f.flush(); time.sleep(0.15)
print('DONE', flush=True)
