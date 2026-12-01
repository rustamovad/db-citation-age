#!/usr/bin/env python3
"""Build a first-party item list for VLDB 1990-2007 from www.vldb.org.

Stage 'fetch': download directory listings / program pages / TOC PDFs (cached under
data/venue_sites/vldb_old/) and, for years whose site only offers a bare list of PDFs,
the first page of every paper PDF (reduced to a text file; the PDF itself is deleted).
Stage 'build': parse caches -> results/venue_counts/site_lists/VLDB_old_site_items.csv
Usage: python3 src/fetch_vldb_old.py [fetch|build|all]
Polite: honest UA, 2.5 s between network requests, no logins, no DBLP.
"""
import os, re, sys, time, subprocess, csv, html
import requests
from bs4 import BeautifulSoup

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
CACHE = os.path.join(ROOT, 'data/venue_sites/vldb_old')
OUT = os.path.join(ROOT, 'results/venue_counts/site_lists/VLDB_old_site_items.csv')
QC = os.path.join(ROOT, 'results/venue_counts/site_lists/VLDB_old_site_items_qc.csv')
BASE = 'https://www.vldb.org'
UA = 'CitationAmnesia-research (academic replication study)'
DELAY = 2.5
SES = requests.Session(); SES.headers['User-Agent'] = UA
_last = [0.0]
BLOCK = []   # URLs where a bot challenge / block was seen

def get(url, path, binary=False):
    """Fetch url to cache path (skip if cached). Returns bytes or None."""
    path = os.path.join(CACHE, path)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return open(path, 'rb').read()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    w = DELAY - (time.time() - _last[0])
    if w > 0: time.sleep(w)
    for attempt in range(3):
        try:
            r = SES.get(url, timeout=60); _last[0] = time.time()
            break
        except requests.RequestException as e:
            time.sleep(5)
    else:
        print('FAILED', url); return None
    if r.status_code in (403, 429, 503) or b'captcha' in r.content[:5000].lower():
        BLOCK.append((url, r.status_code)); print('BLOCKED/ERR', r.status_code, url); return None
    if r.status_code != 200:
        print('HTTP', r.status_code, url); return None
    open(path, 'wb').write(r.content)
    return r.content

def listing(year, sub=''):
    """Apache directory listing -> list of hrefs."""
    c = get(f'{BASE}/conf/{year}/{sub}', f'idx_{year}{"_"+sub.strip("/") if sub else ""}.html')
    if c is None: return []
    return [h for h in re.findall(r'href="([^"?]+)"', c.decode('latin-1')) if not h.startswith(('/', '?', 'http'))]

PAPER_RE = re.compile(r'^[pP]\d+(-[\w%.\-]+)?\.(pdf|PDF)$')
def classify_files(files, year):
    papers, other = [], []
    for f in files:
        if not f.lower().endswith('.pdf'): continue
        if PAPER_RE.match(f) or re.match(r'^(tut\d|DEMP|IND\d|KEY|PAN|RS\d|TUT)', f, re.I) and year in (2001, 2004):
            papers.append(f)
        else:
            other.append(f)
    return papers, other

PDF_YEARS = list(range(1990, 2002)) + [2004, 2005, 2006]
def page1_text(year, base_url, fname):
    """Cached first-page text (pdftotext -layout) of a PDF; the PDF itself is not kept."""
    tp = os.path.join(CACHE, 'page1', str(year), fname + '.txt')
    if os.path.exists(tp): return open(tp, encoding='utf-8').read()
    tmp = os.path.join(CACHE, 'page1', str(year), fname + '.tmp.pdf')
    c = get(base_url + fname, f'page1/{year}/{fname}.tmp.pdf')
    if c is None: return None
    try:
        t = subprocess.run(['pdftotext', '-layout', '-f', '1', '-l', '1', tmp, '-'], capture_output=True, timeout=120).stdout.decode('utf-8', 'replace')
        n = subprocess.run(['pdfinfo', tmp], capture_output=True, timeout=60).stdout.decode('utf-8', 'replace')
        m = re.search(r'Pages:\s+(\d+)', n)
        t = f'#PAGES {m.group(1) if m else "?"}\n' + t
    except Exception as e:
        t = f'#PAGES ?\n'
    open(tp, 'w', encoding='utf-8').write(t)
    os.remove(tmp)
    return t

def year_base(y): return f'{BASE}/conf/{y}/' + ('papers/' if y == 2005 else '')

def bad_title(t):
    t = t or ''
    if not t.strip() or re.search(r'[\x00-\x08\x0e-\x1f]', t) or 'no text layer' in t: return True
    return sum(c.isalpha() for c in t) / len(t) < 0.6

def meta_title(year, fname):
    """Title/Author from the PDF metadata (re-downloads the PDF once; used only where the text layer is garbled)."""
    mp = os.path.join(CACHE, 'page1', str(year), fname + '.meta')
    if os.path.exists(mp): return open(mp, encoding='utf-8').read().split('\n', 1)
    c = get(year_base(year) + fname, f'page1/{year}/{fname}.tmp2.pdf')
    if c is None: return None
    tmp = os.path.join(CACHE, 'page1', str(year), fname + '.tmp2.pdf')
    n = subprocess.run(['pdfinfo', tmp], capture_output=True, timeout=60).stdout.decode('utf-8', 'replace')
    t = re.search(r'^Title:\s*(.*)$', n, re.M); a = re.search(r'^Author:\s*(.*)$', n, re.M)
    out = (t.group(1).strip() if t else '') + '\n' + (a.group(1).strip() if a else '')
    open(mp, 'w', encoding='utf-8').write(out); os.remove(tmp)
    return out.split('\n', 1)

def fetch_meta_titles():
    for y in PDF_YEARS:
        files = listing(y, 'papers/') if y == 2005 else listing(y)
        papers, _ = classify_files(files, y)
        for f in papers:
            txt = page1_text(y, year_base(y), f)
            if txt is None: continue
            if bad_title(p1_parse(txt)[0]): meta_title(y, f)

def fetch_all():
    # index pages / program pages
    get(f'{BASE}/conf/', 'conf_index.html'); get(f'{BASE}/archives/website.html', 'arch_website.html')
    get(f'{BASE}/pvldb/', 'pvldb_index.html')
    for y in range(1990, 2008): listing(y)
    listing(2005, 'papers/')
    get(f'{BASE}/conf/2002/', 'idx_2002.html')
    get(f'{BASE}/conf/2007/toc.html', 'toc_2007.html')
    get(f'{BASE}/conf/2003/homepage/uni_hro/proceedings.html', 'proc_2003.html')
    for p in ['fullprog', 'key', 'tut', 'panel', 'demo']:
        get(f'{BASE}/archives/website/2004/{p}.html', f'a2004_{p}.html')
    # TOC PDFs
    for y in range(1990, 1998): get(f'{BASE}/conf/{y}/TOC.PDF', f'toc/{y}.pdf')
    get(f'{BASE}/conf/1998/toc.pdf', 'toc/1998.pdf')
    get(f'{BASE}/conf/1999/frontmatter.pdf', 'toc/1999.pdf'); get(f'{BASE}/conf/2000/frontmatter.pdf', 'toc/2000.pdf')
    get(f'{BASE}/conf/2005/papers/pvii-VLDB05-contents.pdf', 'toc/2005.pdf')
    for f in os.listdir(os.path.join(CACHE, 'toc')):
        if f.endswith('.pdf'):
            subprocess.run(['pdftotext', '-layout', os.path.join(CACHE, 'toc', f), os.path.join(CACHE, 'toc', f[:-4] + '.txt')], capture_output=True)
    # first pages of PDFs
    for y in PDF_YEARS:
        files = listing(y, 'papers/') if y == 2005 else listing(y)
        papers, other = classify_files(files, y)
        todo = papers + [o for o in other if y < 2005 or y == 2005]
        for f in todo:
            page1_text(y, year_base(y), f)
            if BLOCK: print('stopping on block', BLOCK); return
    fetch_meta_titles()
    print('fetch done; blocks:', BLOCK)

# ---------------------------------------------------------------- build stage
from difflib import SequenceMatcher

def norm(s): return re.sub(r'\s+', ' ', s or '').strip()
def tokset(s): return set(re.findall(r'[a-z0-9]{3,}', (s or '').lower()))
def sim(a, b):
    ta, tb = tokset(a), tokset(b)
    if not ta or not tb: return 0.0
    return len(ta & tb) / min(len(ta), len(tb))
def jac(a, b):
    ta, tb = tokset(a), tokset(b)
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0
def dehyph(s): return re.sub(r'(\w)-\s+([a-z])', r'\1\2', s)

def rd(path):
    p = os.path.join(CACHE, path)
    return open(p, encoding='utf-8', errors='ignore').read() if os.path.exists(p) else ''

# ---- first-page heuristic ---------------------------------------------------
JUNK = re.compile(r'proceedings|permission to|copyright|\bvldb\b|international conference|very large data|^\W*\d+\W*$|©|acm|ieee|invited (paper|talk)|^\s*(research|industrial|demo)', re.I)
AFFIL = re.compile(r'univers|institut|laborator|dept|department|school of|research|corporation|inc\.|ltd|@|abstract|e-mail|email|usa|germany|france|italy|japan|china|canada|australia|\bcenter\b|centre|labs\b|college|polytechn', re.I)
STOPW = {'and', 'of', 'the', 'for', 'in', 'on', 'to', 'a', 'an', 'with', 'by', 'from', 'using', 'over', 'at', 'is', 'as'}
NAME_OK = {'de', 'van', 'von', 'der', 'di', 'da', 'del', 'la', 'le', 'du', 'and', 'dos', 'bin'}
TITLEWORDS = re.compile(r'\\b(data|databases?|quer(y|ies)|systems?|models?|modeling|algorithms?|processing|management|integration|translation|index(es|ing)?|objects?|transactions?|schema|design|analysis|performance|optimization|distributed|parallel|logic|constraints?|storage|memory|mining|retrieval|networks?|language|approach|framework|evaluation|architecture|information|knowledge|web|xml|streams?)\\b', re.I)
def author_like(line, nxt=None):
    toks = re.findall(r"[^\s,]+", line)
    if len(toks) < 2 or re.search(r'\d{3}', line): return False
    low = [t for t in toks if t[0].islower() and t.lower() not in NAME_OK]
    if low: return False
    if re.search(r',|\band\b|&', line): return True
    if len(toks) <= 4 and all(t[0].isupper() for t in toks) and not any(t.lower() in STOPW for t in toks) and nxt is not None and (AFFIL.search(nxt) or len(nxt.split()) <= 4):
        return True
    return False

def p1_parse(text):
    lines = text.split('\n')[1:]
    blocks, cur = [], []
    for l in lines:
        if not l.strip():
            if cur: blocks.append(cur); cur = []
        else:
            cur.append(re.sub(r'\s{8,}', '  ', re.sub(r'\s{2,7}', ' ', l.strip())))
    if cur: blocks.append(cur)
    while blocks and all(JUNK.search(x) for x in blocks[0]): blocks.pop(0)
    if not blocks: return '', ''
    title = []; rest = []; bi = 0
    while True:
        tb = blocks[bi]; rest = []
        for k, x in enumerate(tb):
            nxt = tb[k + 1] if k + 1 < len(tb) else (blocks[bi + 1][0] if len(blocks) > bi + 1 else None)
            if (k > 0 or title) and ((('  ' in x) and not (k == 0 and bi > 0)) or AFFIL.search(x) or author_like(x, nxt)):
                rest = tb[k:]; break
            title.append(x)
        cur = norm(' '.join(title))
        last = cur.split()[-1].lower().strip(',') if cur else ''
        if not rest and len(blocks) > bi + 1 and (last in STOPW or cur.endswith((':', '-', ','))) and bi < 2:
            bi += 1; continue
        break
    title = clean_title(dehyph(norm(' '.join(title))))
    pool = rest + (blocks[bi + 1] if len(blocks) > bi + 1 else [])
    a = []
    for x in pool[:6]:
        if '  ' in x or re.search(r'abstract', x, re.I): break
        if AFFIL.search(x) and not author_like(x): break
        a.append(x)
    return title, norm(' '.join(a))

COUNTRY = r'(USA|U\.S\.A\.|GERMANY|FRANCE|ITALY|JAPAN|CANADA|ISRAEL|UK|SPAIN|GREECE|CHINA|INDIA|AUSTRALIA|SWITZERLAND|AUSTRIA|NETHERLANDS|BELGIUM|FINLAND|PORTUGAL|IRELAND|SINGAPORE)'
def clean_title(t):
    t = re.sub(r'\s*[\u2217*\u2020\u2021\u00a7]+\s*$', '', t.strip())
    t = re.sub(r'^(?:' + COUNTRY + r'\s+)+', '', t)
    return t.strip()

# ---- TOC (kind/section source for 1990-1999) ---------------------------------
TOC_LEAD = re.compile(r'(?:\.\s*){4,}|\.{3,}')
TOC_HDR = re.compile(r'^\s*(session\b|invited|keynote|research sessions?|industrial|tutorial|panel|demo|experience|\(asterisk)', re.I)
def toc_split(line):
    m = TOC_LEAD.search(line)
    if not m: return line, None, False
    tail = line[m.end():]
    mp = re.search(r'(\d{1,4}|[ivxl]{1,5})\s*$', tail.strip())
    return line[:m.start()], (mp.group(1) if mp else None), True
def toc_indent(l): return len(l) - len(l.lstrip())
def parse_toc(lines, layout):
    ents = []; section = ''; block = []
    raw = [l.rstrip() for l in lines]; n = len(raw); i = 0
    while i < n:
        l = raw[i]
        if not l.strip(): i += 1; continue
        head, pg, lead = toc_split(l)
        if layout == 'A':
            if not lead:
                lone = (i == 0 or not raw[i - 1].strip()) and (i + 1 >= n or not raw[i + 1].strip()) and len(l.strip()) < 70
                if not block and (TOC_HDR.match(l) or lone or re.match(r'^\s*[A-Z][A-Z &/,\-0-9]{6,}$', l)):
                    section = norm(l); i += 1; continue
                block.append(l); i += 1; continue
            title = norm(' '.join(block + [head])); block = []; i += 1
            auth = []
            while i < n and raw[i].strip() and not toc_split(raw[i])[2]:
                if TOC_HDR.match(raw[i]) and auth: break
                auth.append(raw[i]); i += 1
                j = ' '.join(auth)
                if j.count('(') <= j.count(')'): break
            ents.append(dict(section=section, title=title, authors=norm(' '.join(auth)), page=pg))
        else:
            if lead:
                base = min([toc_indent(b) for b in block]) if block else 0
                tl = [b for b in block if toc_indent(b) <= base + 1]
                al = [b for b in block if toc_indent(b) > base + 1]
                k = 0
                while len(tl) - k > 1 and not tl[k].rstrip().endswith('-') and (tl[k].strip().isupper() or len(tl[k].strip()) <= 30):
                    section = norm(tl[k]); k += 1
                tl = tl[k:]
                ents.append(dict(section=section, title=norm(' '.join(tl)), authors=norm(' '.join(al) + ' ' + head), page=pg)); block = []
            else: block.append(l)
            i += 1
    return ents
TOC_LAYOUT = {1990: 'A', 1991: 'B', 1992: 'B', 1993: 'A', 1994: 'B', 1995: 'A', 1996: 'A', 1997: 'A', 1998: 'A', 1999: 'B'}

KIND_PATS = [('keynote', r'keynote|invited|plenary'), ('tutorial', r'tutorial'), ('panel', r'panel'),
             ('demo', r'demo'), ('industrial', r'industr|vendor|application session'), ]
def kind_from_label(*labels):
    t = ' '.join(l or '' for l in labels).lower()
    for k, pat in KIND_PATS:
        if re.search(pat, t): return k
    return None

FRONT = {'toc': 'Table of contents', 'cover': 'Cover', 'org': 'Organization', 'pc': 'Program committee', 'preface': 'Preface',
         'ref': 'Referees', 'review': 'Referees', 'reviewer': 'Referees', 'refer': 'Referees', 'reffer': 'Referees', 'sponsors': 'Sponsors', 'authors': 'Author index', 'aindex': 'Author index',
         'title': 'Title page', 'acks': 'Acknowledgements', 'endow': 'VLDB Endowment', 'ocomm': 'Organizing committee',
         'pcomm': 'Program committee', 'order': 'Ordering information', 'foreword': 'Foreword', 'contrib': 'Contributors',
         'regional': 'Regional committees', 'supp': 'Supporters', 'support': 'Supporters', 'orga': 'Organization',
         'exper': 'Experience papers (front matter)', 'italks': 'Invited talks (front matter)', 'frontmatter': 'Front matter',
         'chr': 'Chairs', 'editors': 'Editors', 'members1': 'Endowment members', 'members2': 'Endowment members', 'thanks': 'Thanks', 'trustees': 'Trustees'}
def front_title(fname):
    stem = re.sub(r'\.pdf$', '', fname, flags=re.I).lower()
    return FRONT.get(stem, stem)

def keynote_titles():
    s = BeautifulSoup(rd('arch_keynotes.html'), 'html.parser')
    t = s.get_text('\n'); res = {}
    cur = None
    for ln in t.split('\n'):
        ln = norm(ln)
        if re.fullmatch(r'(19|20)\d\d', ln): cur = int(ln); res.setdefault(cur, []); continue
        if cur and ln: res[cur].append(ln)
    return res

def sort_key_file(f):
    m = re.search(r'(\d+)', f); return int(m.group(1)) if m else 0

def build():
    rows = []   # dicts: year,title,authors,kind,pdf_url,source_url + qc fields
    kn = keynote_titles()
    for y in range(1990, 2008):
        src = f'{BASE}/conf/{y}/'
        if y == 2002: rows += parse_2002(); continue
        if y == 2003: rows += parse_2003(); continue
        if y == 2007: rows += parse_2007(); continue
        files = listing(y, 'papers/') if y == 2005 else listing(y)
        papers, other = classify_files(files, y)
        base = year_base(y)
        # TOC entries
        toc = []
        tp = rd(f'toc/{y}.txt')
        if tp and y in TOC_LAYOUT: toc = parse_toc(tp.split('\n'), TOC_LAYOUT[y])
        bypage = {}
        for e in toc:
            if e['page'] and e['page'].isdigit(): bypage.setdefault(int(e['page']), e)
        for f in other:
            rows.append(dict(year=y, title=front_title(f), authors='', kind='front_back', pdf_url=base + f, source_url=src, qc='front_back from filename'))
        for idx, f in enumerate(sorted(papers, key=sort_key_file) if y != 2004 else papers):
            txt = rd(f'page1/{y}/{f}.txt')
            pages = re.match(r'#PAGES (\S+)', txt)
            t1, a1 = p1_parse(txt) if txt else ('', '')
            title, authors, qc = t1, a1, 'title/authors from PDF page 1 (OCR/heuristic)'
            kind, klabel = None, ''
            e, best, tpos = None, 0.0, None
            if not title or title.lower().startswith('abstract') or len(title) < 8: qc += '; page-1 title unusable'; title = ''
            for cand in toc:
                if len(tokset(cand['title'])) < 2: continue
                sc = sim(cand['title'], txt[:900])
                if sc > best: best, e, tpos = sc, cand, toc.index(cand)
            if best < 0.7: e, tpos = None, None
            if e:
                klabel = e['section'] + ' ' + e['title'][:12]
                title, authors, qc = clean_title(e['title']), e['authors'], 'title/authors from printed TOC (OCR, matched to PDF by title)'
            elif toc:
                qc += '; no TOC match'
            if not title and not [l for l in txt.split('\n')[1:] if len(norm(l)) > 8]:
                # PDF without text layer: fall back to the printed-contents entry with the same start page
                pgn = sort_key_file(f); e2 = bypage.get(pgn)
                if e2 and y != 1999:
                    title, authors, qc = clean_title(e2['title']), e2['authors'], qc + '; PDF has no text layer; title/authors from printed TOC by page number'
                    klabel = e2['section'] + ' ' + e2['title'][:12]
                else:
                    qc += '; PDF has no text layer; title unavailable'; title = '(no text layer: ' + f + ')'
            if not title:
                raw = [norm(l) for l in txt.split('\n')[1:] if len(norm(l)) > 8 and not JUNK.search(l)]
                title = clean_title(' '.join(raw[:2]))[:150]; qc += '; title unreliable (raw first lines)'
            if bad_title(title) or 'title unreliable' in qc or 'title unavailable' in qc:
                mp = os.path.join(CACHE, 'page1', str(y), f + '.meta')
                if os.path.exists(mp):
                    mt, ma = (open(mp, encoding='utf-8').read().split('\n', 1) + [''])[:2]
                    if mt and not bad_title(mt):
                        title, qc = clean_title(mt), qc + '; title from PDF metadata'
                        if ma and not authors: authors = ma
            kind = kind_from_label(klabel)
            if y == 2004:
                m = re.match(r'(DEMP|IND|KEY|PAN|RS|TUT)', f, re.I)
                kind = {'DEMP': 'demo', 'IND': 'industrial', 'KEY': 'keynote', 'PAN': 'panel', 'RS': 'paper', 'TUT': 'tutorial'}[m.group(1).upper()]
                qc += '; kind from file prefix'
            if y == 2001 and f.startswith('tut'): kind = 'tutorial'
            if y == 2005:
                # section boundaries read from the printed contents page (toc/2005.pdf): p1 keynote, p2 ten-year award,
                # p13-p1018 research, p1031-p1240 industrial, p1241 panel, p1247-p1358 demos, p1363-p1368 tutorials
                pg = sort_key_file(f); qc += '; kind from page ranges in printed contents'
                kind = ('keynote' if pg == 1 else 'other' if pg == 2 else 'paper' if pg < 1031 else 'industrial' if pg < 1241
                        else 'panel' if pg == 1241 else 'demo' if pg < 1363 else 'tutorial')
                if 'authorindex' in f: kind = 'front_back'
            if not kind:
                if any(jac(title, k) >= 0.6 for k in kn.get(y, [])): kind = 'keynote'; qc += '; kind=keynote via archives/keynotes.html'
            rows.append(dict(year=y, title=title, authors=authors, kind=kind or 'paper', pdf_url=base + f, source_url=src,
                             qc=qc + ('; kind defaulted' if not kind else ''), tpos=tpos, pages=pages.group(1) if pages else '', toc_label=klabel, toc_n=len(toc)))
    fix_by_toc_order(rows, 1999)
    write_rows(rows)

def fix_by_toc_order(rows, y):
    """1999: some PDFs have unusable titles. Papers appear in the same order as in the printed contents, so a bad
    title between two matched neighbours is filled from the TOC entries lying between them (only if counts agree)."""
    toc = parse_toc(rd(f'toc/{y}.txt').split('\n'), TOC_LAYOUT[y])
    idx = [i for i, r in enumerate(rows) if r['year'] == y and r['kind'] != 'front_back']
    i = 0
    while i < len(idx):
        r = rows[idx[i]]
        if bad_title(r['title']):
            j = i
            while j < len(idx) and bad_title(rows[idx[j]]['title']): j += 1
            lo = rows[idx[i - 1]].get('tpos') if i > 0 else -1
            hi = rows[idx[j]].get('tpos') if j < len(idx) else len(toc)
            if lo is not None and hi is not None and hi - lo - 1 == j - i:
                for k in range(i, j):
                    e = toc[lo + 1 + k - i]; rr = rows[idx[k]]
                    rr['title'], rr['authors'] = clean_title(e['title']), e['authors']
                    rr['qc'] += '; title from printed TOC by order between matched neighbours'
            i = j
        else: i += 1

def write_rows(rows):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh); w.writerow(['venue', 'year', 'title', 'authors', 'kind', 'pdf_url', 'source_url'])
        for r in rows: w.writerow(['VLDB', r['year'], r['title'], r['authors'], r['kind'], r.get('pdf_url', ''), r['source_url']])
    with open(QC, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh); w.writerow(['year', 'pdf_url', 'kind', 'title', 'qc_note', 'pdf_pages', 'toc_label', 'toc_entries'])
        for r in rows: w.writerow([r['year'], r.get('pdf_url', ''), r['kind'], r['title'], r.get('qc', ''), r.get('pages', ''), r.get('toc_label', ''), r.get('toc_n', '')])
    print('wrote', len(rows), 'rows')

def kind_of_section(sec):
    return kind_from_label(sec) or 'paper'
def sect_kind(sec):
    s = sec.lower()
    if 'ten-year' in s or '10 year' in s or '10-year' in s: return 'other'
    if 'poster' in s: return 'other'
    if 'author' in s: return 'other'
    return kind_of_section(sec)

def parse_2002():
    src = f'{BASE}/conf/2002/'; s = BeautifulSoup(rd('idx_2002.html'), 'html.parser'); rows = []
    sec = ''; ses = ''
    for el in s.find_all(['b', 'a', 'i']):
        if el.name == 'b':
            t = norm(el.get_text())
            if el.find_parent('font') and el.find_parent('font').get('color', '').upper() == '#FFFFFF' and t.isupper(): sec = t; ses = ''
            elif re.match(r'(Research|Industry|Demo|Panel)\s*\d*:', t): ses = t
        elif el.name == 'a' and el.get('href', '').lower().endswith('.pdf'):
            title = dehyph(norm(el.get_text()))
            nxt = el.find_next('i'); au = norm(nxt.get_text()) if nxt else ''
            rows.append(dict(year=2002, title=title, authors=au, kind=sect_kind(sec), pdf_url=src + el['href'], source_url=src, qc=f'section={sec}; session={ses}'))
    return rows

def parse_2003():
    src = f'{BASE}/conf/2003/homepage/uni_hro/proceedings.html'; s = BeautifulSoup(rd('proc_2003.html'), 'html.parser'); rows = []
    sec = ''; ses = ''
    for el in s.find_all(['h2', 'h3', 'li']):
        if el.name == 'h2': sec = norm(el.get_text()); ses = ''
        elif el.name == 'h3': ses = norm(el.get_text())
        else:
            t = el.find('span', class_='title')
            if not t: continue
            a = el.find('a', href=True); au = el.find('span', class_='author')
            pdf = ''
            if a:
                pdf = a['href']
                if pdf.startswith('../../'): pdf = f'{BASE}/conf/2003/' + pdf[6:]
            rows.append(dict(year=2003, title=norm(t.get_text()), authors=norm(au.get_text()) if au else '', kind=sect_kind(sec), pdf_url=pdf, source_url=src, qc=f'section={sec}; session={ses}'))
    return rows

def parse_2007():
    src = f'{BASE}/conf/2007/toc.html'; s = BeautifulSoup(rd('toc_2007.html'), 'html.parser'); rows = []
    sec = ''; ses = ''
    for el in s.find_all(['h1', 'h2', 'h3', 'li']):
        if el.name in ('h1',): sec = norm(el.get_text()); ses = ''
        elif el.name in ('h2', 'h3'): ses = norm(el.get_text())
        else:
            a = el.find('a', href=True)
            if not a: continue
            href = a['href']
            if href.startswith('frontmatter/'):
                rows.append(dict(year=2007, title=norm(a.get_text()), authors='', kind='front_back', pdf_url=f'{BASE}/conf/2007/' + href, source_url=src, qc='front matter')); continue
            if not href.startswith('papers/'): continue
            full = [norm(x) for x in el.get_text('\n').split('\n') if norm(x)]
            title = norm(a.get_text()); au = ''
            if title in full:
                k = full.index(title); au = norm(' '.join(full[k + 1:]))
            rows.append(dict(year=2007, title=title, authors=au, kind=sect_kind(sec), pdf_url=f'{BASE}/conf/2007/' + href, source_url=src, qc=f'section={sec}; session={ses}'))
    return rows


if __name__ == '__main__':
    st = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if st in ('fetch', 'all'): fetch_all()
    if st in ('build', 'all'):
        build()
