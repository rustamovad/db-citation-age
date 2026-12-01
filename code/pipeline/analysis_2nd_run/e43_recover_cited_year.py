# Recover cited year for reference rows that were dropped for having none (main-track papers, chosen source only; 30,764 rows).
# A. DOI-only Crossref rows: OpenAlex single-record lookup by DOI (free), Crossref as fallback.
# B. Raw reference strings (GROBID biblStruct text, Crossref record fields): a year is accepted only if exactly one distinct 4-digit year 1900..citing_year+1 occurs outside page ranges.
#    The rule is calibrated on rows whose year is already known (precision reported).
# C. OpenAlex ids that no longer resolve: not recoverable by id (refetch already returned nothing); reported as the remainder.
# Writes data/clean/cited_year_recovered.parquet and results/e43_*.csv. Does NOT modify citations_recovered.parquet. Usage: python 2nd_run_of_improving/src/e43_recover_cited_year.py
import pandas as pd, numpy as np, re, json, glob, sys, time, requests
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import xml.etree.ElementTree as ET
sys.path.insert(0, 'src'); import openalex as oa
S = 'scratch/'
R = '2nd_run_of_improving/results/'
ch = pd.read_parquet(S + 'noyear_chosen.parquet').reset_index(drop=True)
P = pd.read_parquet('data/clean/papers.parquet').drop_duplicates('dblp_key').set_index('dblp_key')
ch['citing_year'] = ch.pid.map(P.year)
ch['idx'] = ch.cited_id.str.extract(r'#(\d+)$')[0]
res = {}   # row position -> (year, method)
# ---------- A. DOI rows
doi_rows = ch[ch.idtype == 'doi'].copy()
# data fixes found on inspection: Crossref/Springer ids with doubled hyphens ('978--3--642'); ACM 10.5555/* DOIs are not registered in Crossref or OpenAlex (skipped, counted)
doi_rows['doi_clean'] = doi_rows.cited_id.str.lower().str.replace('--', '-', regex=False).str.rstrip('.,;)')
skip5555 = doi_rows.doi_clean.str.startswith('10.5555/')
print('A: DOI rows', len(doi_rows), 'ACM 10.5555 (not resolvable, skipped)', int(skip5555.sum()), flush=True)
dois = sorted(set(doi_rows[~skip5555].doi_clean))
print('A: unique DOIs to look up', len(dois), flush=True)
def f_oa(d):
    try: j = oa._get(f'/works/doi:{d}', {'select': 'publication_year'}, retries=3)
    except Exception: return d, None
    return d, (j or {}).get('publication_year')
with ThreadPoolExecutor(8) as ex: yd = dict(ex.map(f_oa, dois))
miss = [d for d in dois if not yd.get(d)]
print('A: OpenAlex resolved', len(dois) - len(miss), 'missing', len(miss), flush=True)
for d in miss[:1500]:
    try:
        j = requests.get('https://api.crossref.org/works/' + d, headers={'User-Agent': 'citation-amnesia-verification/1.0'}, timeout=30)   # no 'select' (Crossref returns 400 for it on single records)
        if j.status_code == 200:
            y = (j.json()['message'].get('issued', {}).get('date-parts') or [[None]])[0][0]
            if y: yd[d] = y
    except Exception: pass
    time.sleep(0.8)
print('A: after Crossref fallback resolved', sum(1 for d in dois if yd.get(d)), flush=True)
for i, r in doi_rows.iterrows():
    y = yd.get(r.doi_clean)
    if y: res[i] = (int(y), 'doi_openalex_crossref')
# ---------- B. raw strings
FIELDS = ["author", "article-title", "volume-title", "journal-title", "series-title", "unstructured"]   # not year, volume, first-page, DOI
need = ch[(ch.idtype == 'synthetic')]
doi2key = None
dd = pd.read_parquet('data/clean/dblp_papers.parquet'); dd = dd[dd.doi.notna()].drop_duplicates('dblp_key'); doi2key = dict(zip(dd.doi.str.lower(), dd.dblp_key))
need_cr = set(need[need.fsrc == 'crossref'].pid)
# gold rows: references of the same kind whose year is known (calibration)
C = pd.read_parquet('data/clean/citations_recovered.parquet')
gold = C[C.cited_id.str.contains('#') & C.source.isin(['grobid', 'crossref'])].sample(6000, random_state=5)
gold['idx'] = gold.cited_id.str.extract(r'#(\d+)$')[0]; gold['pid'] = gold.citing_pid; gold['fsrc'] = gold.source
need_cr |= set(gold[gold.fsrc == 'crossref'].pid)
cr = {}
for f in sorted(glob.glob('data/raw/crossref/works_*.json') + glob.glob('data/raw/crossref_pre2015/works_*.json')):
    b = json.load(open(f))
    for doi, rs in zip(b['dois'], b['refs']):
        k = doi2key.get(doi.lower())
        if k in need_cr and rs: cr[k] = rs
print('B: crossref papers loaded', len(cr), flush=True)
def tei(path):
    root = ET.fromstring(Path(path).read_text())
    return [re.sub(r'\s+', ' ', ' '.join(e.itertext())).strip() for e in root.iter() if e.tag.endswith('}biblStruct')]
gr = {}
for k in set(need[need.fsrc == 'grobid'].pid) | set(gold[gold.fsrc == 'grobid'].pid):
    fp = Path('data/raw/grobid') / (k.replace('/', '_') + '.tei.xml')
    if fp.exists():
        try: gr[k] = tei(fp)
        except Exception: pass
print('B: grobid papers loaded', len(gr), flush=True)
def raw_of(pid, fsrc, idx):
    if idx is None or (isinstance(idx, float) and np.isnan(idx)) or pd.isna(idx): return None
    i = int(idx)
    if fsrc == 'grobid':
        L = gr.get(pid, []); return L[i] if i < len(L) else None
    L = cr.get(pid, []); x = L[i] if i < len(L) else None
    return ' | '.join(str(x[k]) for k in FIELDS if x and x.get(k)) if x else None
YR = re.compile(r'(?<![\d-])((?:19|20)\d{2})(?![\d-])')
def year_from(s, citing_year):
    if not isinstance(s, str): return None
    ys = {int(m) for m in YR.findall(s) if 1900 <= int(m) <= citing_year + 1}
    return ys.pop() if len(ys) == 1 else None
# calibration on known-year rows
gold['raw'] = [raw_of(r.pid, r.fsrc, r.idx) for r in gold.itertuples()]
gold['cy'] = gold.citing_pid.map(P.year)
gold = gold[gold.raw.notna()]
gold['yr'] = [year_from(a, b) for a, b in zip(gold.raw, gold.cy)]
cal = gold.groupby('fsrc').apply(lambda g: pd.Series({'n_with_raw': len(g), 'rule_accepts': g.yr.notna().mean(), 'precision': (g.yr[g.yr.notna()] == g.cited_year[g.yr.notna()]).mean(), 'within_1': ((g.yr[g.yr.notna()] - g.cited_year[g.yr.notna()]).abs() <= 1).mean()}))
print('B: calibration on known-year rows\n', cal.round(3), flush=True); cal.to_csv(R + 'e43_string_rule_calibration.csv')
need = need.assign(raw=[raw_of(r.pid, r.fsrc, r.idx) for r in need.itertuples()])
need['yr'] = [year_from(a, b) for a, b in zip(need.raw, need.citing_year)]
print('B: synthetic no-year rows', len(need), 'raw found', need.raw.notna().sum(), 'year from string', need.yr.notna().sum(), flush=True)
for i, r in need.iterrows():
    if pd.notna(r.yr): res[i] = (int(r.yr), 'string_rule')
# ---------- summary
ch['new_year'] = [res.get(i, (np.nan, None))[0] for i in ch.index]; ch['method'] = [res.get(i, (np.nan, None))[1] for i in ch.index]
ch['reason'] = np.where(ch.idtype == 'openalex', 'openalex id no longer resolves', np.where(ch.idtype == 'doi', 'doi', np.where(ch.idtype == 'synthetic', 'raw string', 'other')))
ch[['pid', 'fsrc', 'file', 'idtype', 'cited_id', 'citing_year', 'new_year', 'method', 'reason']].to_parquet('data/clean/cited_year_recovered.parquet')
s = ch.groupby(['file', 'idtype']).agg(rows=('new_year', 'size'), recovered=('new_year', lambda x: x.notna().sum())); s['share'] = (s.recovered / s.rows).round(3)
print(s); s.to_csv(R + 'e43_cited_year_recovery.csv')
print('TOTAL rows', len(ch), 'recovered', ch.new_year.notna().sum(), round(ch.new_year.notna().mean(), 3))
print('DONE', flush=True)
