# Abstracts by DOI singleton lookup in OpenAlex (/works/doi:..., select abstract_inverted_index); works with a DOI key only (the Semantic Scholar route was rate-limited to ~1 row per 2 min).
# Usage: python e70b_abstracts_openalex_doi.py SHEET.csv KEY.csv OUT.jsonl
import pandas as pd, json, sys, time
from pathlib import Path
sys.path.insert(0, 'src'); import openalex as oa
sheet, key, out = sys.argv[1:4]; out = Path(out)
D = pd.read_csv(sheet).merge(pd.read_csv(key)[['row', 'wk']], on='row')
def inv(ix):
    if not ix: return None
    w = sorted((p, t) for t, ps in ix.items() for p in ps); return ' '.join(t for _, t in w)
with out.open('w') as f:
    for _, r in D.iterrows():
        ab = None
        if str(r.wk).startswith('D:'):
            try:
                x = oa._get('/works/doi:' + r.wk[2:], {'select': 'id,title,abstract_inverted_index'}); ab = inv((x or {}).get('abstract_inverted_index'))
            except oa.BudgetExhausted: print('budget exhausted'); break
            except Exception as e: pass
            time.sleep(0.15)
        f.write(json.dumps({'row': int(r.row), 'abstract': ab, 'has_doi': str(r.wk).startswith('D:')}) + '\n'); f.flush()
A = pd.read_json(out, lines=True); print(len(A), 'rows;', A.has_doi.sum(), 'with DOI;', A.abstract.notna().sum(), 'abstracts')
