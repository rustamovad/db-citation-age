#!/usr/bin/env python3
"""Build publisher-side item list for ICDT proceedings (no DBLP). Rerunnable; caches under data/venue_sites/icdt/.
Sources: Dagstuhl DROPS (2015-), OpenProceedings (2009-2014 pages), Springer Link TOCs (1990-2007).
"""
import os, re, sys, time, csv, hashlib, requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, 'data/venue_sites/icdt')
OUT = os.path.join(ROOT, 'results/venue_counts/site_lists/ICDT_site_items.csv')
os.makedirs(CACHE, exist_ok=True); os.makedirs(os.path.dirname(OUT), exist_ok=True)
S = requests.Session()
S.headers['User-Agent'] = 'CitationAmnesia-research (academic replication study)'
UNREACHABLE = {}

def get(url):
    f = os.path.join(CACHE, hashlib.md5(url.encode()).hexdigest()[:12] + '_' + re.sub(r'\W+', '_', url)[-60:] + '.html')
    if os.path.exists(f):
        return open(f, encoding='utf-8').read()
    time.sleep(2.5)
    r = S.get(url, timeout=60)
    if r.status_code != 200 or 'captcha' in r.text[:3000].lower():
        UNREACHABLE[url] = r.status_code
        return None
    open(f, 'w', encoding='utf-8').write(r.text)
    return r.text

def kind_of(title, cat=''):
    t = (title + ' ' + cat).lower()
    if re.search(r'front matter|back matter|frontmatter|backmatter|complete volume|^preface|table of contents|list of authors|^index$|author index', t): return 'front_back'
    if re.search(r'invited|keynote|tutorial', t): return 'invited'
    return 'paper'

rows = []
def add(year, title, doi, authors, kind, source, url):
    rows.append(dict(venue='ICDT', year=year, title=re.sub(r'\s+', ' ', title).strip(), doi=doi,
                     authors='; '.join(authors), kind=kind, source=source, source_url=url))

# ---- DROPS
def drops():
    h = get('https://drops.dagstuhl.de/entities/conference/ICDT')
    vols = sorted(set(re.findall(r'entities/volume/(LIPIcs-volume-\d+)', h)))
    for v in vols:
        u = 'https://drops.dagstuhl.de/entities/volume/' + v
        t = get(u)
        s = BeautifulSoup(t, 'html.parser')
        m = re.search(r'ICDT (\d{4})', s.title.get_text())
        if not m: continue
        y = int(m.group(1))
        for d in s.select('div.entity-list-item.document'):
            ce = d.select_one('.category'); cat = ce.get_text(strip=True) if ce else ''
            title = d.select_one('.card-title').get_text(' ', strip=True)
            doi = d['data-permanent-id'].replace('document/', '')
            au = [x['data-value'] for x in d.select('.selectors span')]
            k = kind_of(title, cat)
            if cat == 'Complete Volume': k = 'front_back'
            elif 'Invited' in cat: k = 'invited'
            elif cat in ('Front Matter', 'Back Matter'): k = 'front_back'
            if cat in ('Front Matter', 'Complete Volume'): au = []
            add(y, title, doi, au, k, 'dagstuhl_drops', u)

# ---- OpenProceedings (2009-2014)
def openproc():
    for y in range(2009, 2015):
        u = f'https://openproceedings.org/html/pages/{y}_icdt.html'
        t = get(u)
        if not t: continue
        s = BeautifulSoup(t, 'html.parser')
        if True:
            for p in s.select('div.paper'):
                h4 = p.find_previous('h4'); sec = h4.get_text(strip=True) if h4 else ''
                te = p.find('b') or p.find('i')
                title = te.get_text(' ', strip=True)
                doi = ''
                for a in p.find_all('a', href=True):
                    m = re.search(r'(10\.\d{4,}/[^\s"?]+)', a['href'])
                    if m: doi = m.group(1)
                dv = p.find('div')
                au = []
                if dv:
                    txt = re.sub(r'\s*pp?\.\s*[\d\-–]+.*$', '', dv.get_text(' ', strip=True))
                    au = [a.strip() for a in re.split(r',| and ', txt) if a.strip()]
                k = 'front_back' if re.search('front|back', sec, re.I) else ('invited' if re.search('invited', sec, re.I) else kind_of(title))
                add(y, title, doi, au, k, 'openproceedings', u)

# ---- Springer (1990-2007)
SPR = {1990: '3-540-53507-1', 1992: '3-540-56039-4', 1995: '3-540-58907-4', 1997: '3-540-62222-5',
       1999: '3-540-49257-7', 2001: '3-540-44503-X', 2003: '3-540-36285-1', 2005: 'b104421', 2007: '11965893'}
def springer():
    S.get('https://link.springer.com/book/10.1007/' + SPR[1990], allow_redirects=True)  # cookie check handshake
    for y, b in SPR.items():
        pg = 1
        while True:
            u = f'https://link.springer.com/book/10.1007/{b}' + (f'?page={pg}' if pg > 1 else '')
            t = get(u)
            if not t: break
            if 'cookies_not_supported' in t[:3000] and 'chapter' not in t: break
            s = BeautifulSoup(t, 'html.parser')
            cards = s.select('div.app-card-open')
            for c in cards:
                hd = c.select_one('.app-card-open__heading')
                a = hd.select_one('a[href*="/chapter/"]') if hd else None
                if not a:
                    if hd and hd.get('data-test') in ('front-matter', 'back-matter'):
                        add(y, hd.get_text(' ', strip=True), '', [], 'front_back', 'springer_link', f'https://link.springer.com/book/10.1007/{b}')
                    continue
                doi = a['href'].split('/chapter/')[1]
                au = [x.get_text(strip=True) for x in c.select('.app-author-list__item')]
                title = a.get_text(' ', strip=True)
                add(y, title, doi, au, kind_of(title), 'springer_link', f'https://link.springer.com/book/10.1007/{b}')
            nxt = s.select_one('a[rel=next], a[data-test=next-page], li.eds-c-pagination__item--next a')
            if not nxt or not cards: break
            pg += 1

if __name__ == '__main__':
    drops(); openproc(); springer()
    seen = set(); out = []
    for r in rows:
        key = (r['year'], r['doi'] or r['title'])
        if key in seen: continue
        seen.add(key); out.append(r)
    out.sort(key=lambda r: (r['year'], r['source']))
    with open(OUT, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, ['venue','year','title','doi','authors','kind','source','source_url']); w.writeheader(); w.writerows(out)
    import collections
    c = collections.Counter((r['year'], r['kind']) for r in out)
    for y in sorted({r['year'] for r in out}):
        print(y, {k: c[(y, k)] for k in ('paper','invited','front_back','other') if c[(y,k)]})
    print('UNREACHABLE', UNREACHABLE)
