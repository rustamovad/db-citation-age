# Abstracts by DOI (OpenAlex singleton lookup) for borderline works (Unclear or confidence<=3) already labelled title-only. Resumable; stops on budget exhaustion.
# Usage: python e76_abstracts_borderline.py  (run from CitationAmnesia root)
import pandas as pd, json, sys, time
from pathlib import Path
sys.path.insert(0, 'src'); import openalex as oa
d = Path('2nd_run_of_improving/')
K = pd.read_csv(d/'data/e71_full_key.csv'); L = pd.read_json(d/'results/e71_gemma_full_title.jsonl', lines=True)
M = L.merge(K, on='row'); M = M[(M.topic == 'Unclear') | (M.confidence <= 3)]; M = M[M.wk.astype(str).str.startswith('D:')]
out = d/'data/e76_abstracts.jsonl'; done = set(pd.read_json(out, lines=True).row) if out.exists() and out.stat().st_size else set()
def inv(ix):
    if not ix: return None
    return ' '.join(t for _, t in sorted((p, t) for t, ps in ix.items() for p in ps))
M = M[~M.row.isin(done)]; print('to do', len(M), flush=True)
with out.open('a') as f:
    for i, r in enumerate(M.itertuples()):
        ab = None
        try:
            x = oa._get('/works/doi:' + r.wk[2:], {'select': 'id,abstract_inverted_index'}); ab = inv((x or {}).get('abstract_inverted_index'))
        except oa.BudgetExhausted: print('budget exhausted', flush=True); break
        except Exception: pass
        f.write(json.dumps({'row': int(r.row), 'abstract': ab}) + '\n'); f.flush(); time.sleep(0.15)
        if i % 500 == 0: print(i, time.strftime('%H:%M:%S'), flush=True)
print('DONE', flush=True)
