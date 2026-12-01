#!/usr/bin/env python3
"""Build a first-party list of every item in the CIDR proceedings (2003-2025).

Sources (all static pages on www.cidrdb.org / the official proceedings site
vldb.org/cidrdb linked from the cidrdb.org main page; no DBLP, no logins):

  2003  cidr2003/program/program.html           (Word-HTML <li> list)
  2005  cidr2005/program.html                   (HTML tables)
  2007  cidr2007/program.html                   (Word-HTML paragraphs)
  2009  cidr2009/program.pdf                    (program is an EditGrid iframe that is
                                                 dead; the PDF program is parsed with
                                                 PyMuPDF.  No per-paper PDF links.)
  2011  cidr2011/CIDR2011TOC.html               (iframe of program.html)
  2013  cidr2013/CIDR2013TOC.html               (iframe)
  2015  cidr2015/CIDR2015TOC_Final1.html        (iframe)
  2017  cidr2017/CIDR-sessions.html             (iframe)
  2019-2025  vldb.org/cidrdb/YYYY/index.html    (official proceedings pages: papers and
                                                 "Extended Abstracts"), plus keynotes /
                                                 panels / invited talks from
                                                 cidrdb.org/cidrYYYY/program.html

HTML is cached in data/venue_sites/cidr/ ; delete a cache file to refetch.
Politeness: honest User-Agent, 2.5 s between *network* requests, no logins.
If a page returns 403/429/503 or looks like a bot challenge we stop for that
source, record it in data/venue_sites/cidr/_blocked.txt, and carry on.

Run:  python3 src/fetch_cidr.py
Out:  results/venue_counts/site_lists/CIDR_site_items.csv
"""
import csv
import os
import re
import sys
import time
import zipfile
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup, NavigableString, Tag

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "data", "venue_sites", "cidr")
OUT = os.path.join(ROOT, "results", "venue_counts", "site_lists", "CIDR_site_items.csv")
UA = {"User-Agent": "CitationAmnesia-research (academic replication study)"}
BASE = "https://www.cidrdb.org/"
VLDB = "https://vldb.org/cidrdb/"
DELAY = 2.5
os.makedirs(CACHE, exist_ok=True)
os.makedirs(os.path.dirname(OUT), exist_ok=True)

_last = [0.0]
BLOCKED = []


class Blocked(Exception):
    pass


def fetch(name, url, binary=False):
    """Return cached bytes for `name`, downloading politely if absent."""
    path = os.path.join(CACHE, name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return open(path, "rb").read()
    wait = DELAY - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    r = requests.get(url, headers=UA, timeout=60, allow_redirects=True)
    _last[0] = time.time()
    body = r.content
    head = body[:3000].lower()
    if r.status_code in (401, 403, 429, 503) or b"just a moment" in head or b"captcha" in head \
            or b"cf-challenge" in head:
        BLOCKED.append(f"{url} -> HTTP {r.status_code} (stopped for this source)")
        raise Blocked(url)
    if r.status_code != 200:
        BLOCKED.append(f"{url} -> HTTP {r.status_code}")
        raise Blocked(url)
    open(path, "wb").write(body)
    return body


def text_of(b):
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return b.decode("cp1252", errors="replace")


def soup_of(name, url):
    return BeautifulSoup(text_of(fetch(name, url)), "html.parser")


# ----------------------------------------------------------------- helpers
def ws(s):
    s = (s or "").replace("\xa0", " ").replace("�", "'")
    return re.sub(r"\s+", " ", s).strip()


def strip_parens(s):
    """Remove balanced (...) groups (affiliations)."""
    out, depth = [], 0
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth:
                depth -= 1
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def clean_authors(s):
    s = ws(s)
    s = re.sub(r"\[[^\]]*\]", " ", s)                  # [Slides: ...]
    s = re.sub(r"\S+\.(pdf|pptx?|ppt)\b", " ", s, flags=re.I)
    s = strip_parens(s)
    s = re.sub(r"^\s*(by|:)\s+", "", s)
    parts = re.split(r"\s*[;,]\s*|\s+and\s+|\s*&\s*", s)
    parts = [re.sub(r"^(and|&)\s+", "", ws(p).strip(" .:")) for p in parts]
    parts = [p for p in parts if p and p.lower() not in ("and", "presentation")]
    return "; ".join(parts)


def clean_title(t):
    t = ws(t)
    t = re.sub(r"\s*\((Demo|Demonstration)\)\s*$", "", t, flags=re.I)
    return t.strip(" ,:;")


ROWS = []
SEEN = set()


def add(year, title, authors, kind, pdf, src, raw_authors=False):
    title = clean_title(title)
    if not title:
        return
    a = ws(authors) if raw_authors else clean_authors(authors)
    key = (year, title.lower(), pdf)
    if key in SEEN:
        return
    SEEN.add(key)
    ROWS.append(dict(venue="CIDR", year=year, title=title, authors=a, kind=kind,
                     pdf_url=pdf or "", source_url=src))


def tokens(root):
    """Flatten into ('t', text) and ('a', text, href) tokens, document order."""
    out = []

    def walk(n):
        for c in n.children:
            if isinstance(c, NavigableString):
                if c.__class__.__name__ in ("Comment", "Doctype", "Declaration"):
                    continue
                t = ws(str(c))
                if t:
                    out.append(("t", t))
            elif isinstance(c, Tag):
                if c.name in ("script", "style"):
                    continue
                if c.name == "a" and c.get("href"):
                    out.append(("a", ws(c.get_text(" ")), c["href"]))
                else:
                    walk(c)
    walk(root)
    return out


TIME = re.compile(r"^\d{1,2}(:\d\d)?\s*(am|pm)?\b|^\d{1,2}:\d\d", re.I)
BREAKS = re.compile(r"^(breakfast|coffee|lunch|dinner|break|gong|snack|registration|evening)", re.I)


def stream_entries(toks, href_re, year, src, base, default_kind="paper", stop_hrefs=None):
    """For every anchor whose href matches href_re: title=anchor text,
    authors=following text tokens up to the next anchor / time / break label."""
    for i, tk in enumerate(toks):
        if tk[0] != "a" or not re.search(href_re, tk[2]):
            continue
        title, href = tk[1], tk[2]
        j, auth = i + 1, []
        while j < len(toks) and toks[j][0] == "t" and len(auth) < 14:
            tx = toks[j][1]
            if TIME.match(tx) or BREAKS.match(tx):
                break
            auth.append(tx)
            j += 1
        # kind from preceding labels (look back over text tokens until an anchor)
        kind, k, seen = default_kind, i - 1, 0
        while k >= 0 and toks[k][0] == "t" and seen < 4:
            if re.search(r"keynote", toks[k][1], re.I):
                kind = "keynote"
                break
            k -= 1
            seen += 1
        if re.search(r"\(\s*Demo(nstration)?\s*\)\s*$", title, re.I) and kind == "paper":
            kind = "other"
        add(year, title, " ".join(auth), kind, urljoin(base, href), src)


def supplement(year, title, authors, kind, src, page_text, check, pdf=""):
    """Item that is printed on the page without a link. `check` must occur in the page."""
    if ws(check).lower() not in ws(page_text).lower():
        print(f"  !! supplement check failed {year}: {check}")
        return
    add(year, title, authors, kind, pdf, src)


# ----------------------------------------------------------------- 2003
def y2003():
    url = BASE + "cidr2003/program/program.html"
    html = text_of(fetch("2003_program.html", url))
    s = BeautifulSoup(html, "html.parser")
    for li in s.find_all("li"):
        a = li.find("a", href=re.compile(r"\.pdf$", re.I))
        if not a:
            continue
        title = ws(a.get_text(" ")).rstrip(", ")
        rest = ws(li.get_text(" ")).replace(ws(a.get_text(" ")), "", 1)
        add(2003, title, rest.lstrip(", "), "paper", urljoin(url, a["href"]), url)
    pt = ws(s.get_text(" "))
    supplement(2003, '"Out of the Box" is Out of Control', "Eric Brewer", "keynote", url, pt,
               "is Out of Control , Eric Brewer")
    supplement(2003, "Reflections on database systems", "Pat Selinger", "keynote", url, pt,
               "Reflections on database systems , Pat Selinger")
    supplement(2003, 'Is "schema last" ever a good idea?',
               "David DeWitt (moderator); Joe Hellerstein; Jennifer Widom; Michael Stonebraker; Alon Halevy",
               "panel", url, pt, "ever a good idea?")
    supplement(2003, "Has the DBMS research community lost its way? If so, what should be done?",
               "Jim Gray (moderator); Dieter Gawlick; Mike Brodie; Hans Schek; Jeff Naughton",
               "panel", url, pt, "lost its way?")


# ----------------------------------------------------------------- 2005
def y2005():
    url = BASE + "cidr2005/program.html"
    html = text_of(fetch("2005_program.html", url))
    s = BeautifulSoup(html, "html.parser")
    toks = tokens(s)
    stream_entries(toks, r"papers/.*\.pdf$", 2005, url, url)
    pt = ws(s.get_text(" "))
    supplement(2005, "Pain and Opportunity: Perspective from the Investment Community",
               "Duncan McCallum; Jo Tango", "keynote", url, pt,
               "Pain and Opportunity: Perspective from the Investment Community")
    # panel on search: one entry per panelist talk as printed
    for who, ttl in [("Gerhard Weikum", "Web and Intranet Search: What's Next After Google?"),
                     ("Prabhakar Raghavan", "Enterprise Search"),
                     ("Jan Pedersen", "Web and Internet Search: What's Next"),
                     ("Hector Garcia-Molina", "P2P Search"),
                     ("Eric Brill", "The NLP Silver Bullet for Search")]:
        chk = ttl.replace("'", "").replace("’", "")
        if chk.lower()[:25] in pt.replace("’", "").lower():
            add(2005, ttl, who, "panel", "", url)
        else:
            print("  !! 2005 panel item not found", ttl)
    supplement(2005, "The golden years of computer science: are they in front of us or behind us?",
               "Mike Stonebraker", "panel", url, pt,
               "The golden years of computer science: are they in front of us or behind us?")


# ----------------------------------------------------------------- 2007
def y2007():
    url = BASE + "cidr2007/program.html"
    html = text_of(fetch("2007_program.html", url))
    s = BeautifulSoup(html, "html.parser")
    toks = tokens(s)
    stream_entries(toks, r"papers/.*\.pdf$", 2007, url, url)
    pt = ws(s.get_text(" "))
    supplement(2007, "All Roads Lead to CIDR: A Funny Thing Happened to me on the Way to Proactive Computing",
               "David Tennenhouse", "keynote", url, pt, "David Tennenhouse")


# ----------------------------------------------------------------- 2009 (PDF program)
def y2009():
    import fitz
    url = BASE + "cidr2009/program.pdf"
    data = fetch("2009_program.pdf", url)
    doc = fitz.open(stream=data, filetype="pdf")
    for pno in range(1, len(doc)):                     # page 1 = welcome text
        pg = doc[pno]
        for x0, x1 in ((0, 396), (396, 792)):
            lines = []
            for b in pg.get_text("dict")["blocks"]:
                for l in b.get("lines", []):
                    sp = [x for x in l["spans"] if x["text"].strip()]
                    if not sp or not (x0 <= l["bbox"][0] < x1):
                        continue
                    lines.append((l["bbox"][1], round(sp[0]["size"], 1), l["bbox"][0],
                                  "".join(x["text"] for x in l["spans"])))
            lines.sort()
            groups, cur, last_y, heading = [], [], None, ""
            for y, size, x, txt in lines:
                txt = ws(txt)
                if not txt or re.fullmatch(r"\d{1,2}", txt):
                    continue
                if size > 6.6:                           # time labels / session headings
                    if cur:
                        groups.append((heading, cur))
                        cur = []
                    mi = re.match(r"^(.+?), (.+?): (.+)$", txt)
                    if mi and heading.startswith("Invited Talk"):
                        add(2009, mi.group(3), mi.group(1), "keynote", "", url)
                        heading = "INVITED-ABSTRACT"
                        last_y = None
                        continue
                    if not re.match(r"^\d{1,2}(:\d\d)?\s*(AM|PM)|^(Mon|Tues|Wednes|Sun)day", txt):
                        heading = txt
                    last_y = None
                    continue
                lone = len(cur) == 1 and "(" not in cur[0]
                if last_y is not None and y - last_y > (15 if lone else 10) and cur:
                    groups.append((heading, cur))
                    cur = []
                cur.append(txt)
                last_y = y
            if cur:
                groups.append((heading, cur))
            for heading, g in groups:
                g = [x.lstrip("!").strip() if i == 0 else x for i, x in enumerate(g)]
                g = [x.replace("!ór", "Þór") for x in g]
                if heading == "INVITED-ABSTRACT":
                    continue
                if len(g) < 2:
                    continue
                title = [g[0]]
                k = 1
                while k < len(g) - 1 and not re.search(r"[(,]| and ", g[k]) and len(title) < 3:
                    title.append(g[k])
                    k += 1
                auth = " ".join(g[k:])
                if "(" not in auth:                      # not an entry (e.g. abstract text)
                    continue
                add(2009, " ".join(title), auth, "paper", "", url)


# ----------------------------------------------------------------- 2011 / 2013 / 2015
def toc_p_entries(year, name, url, base, extra_hdr=None):
    s = soup_of(name, url)
    n = 0
    for a in s.find_all("a", href=re.compile(r"Papers/.*\.pdf$", re.I)):
        if "slides" in a["href"].lower():
            continue
        p = a.find_parent("p")
        if p is None:
            continue
        t = ws(p.get_text(" "))
        t = re.sub(r"[\[(]\s*(PDF|SLIDES)\s*[\])]", " ", t, flags=re.I)
        t = re.sub(r"\s*\b\d{1,3}\s*$", "", ws(t))           # trailing page number
        title = ws(t)
        if year == 2015:
            title = title.title() if title.isupper() else title
        nxt, parts = p.find_next_sibling("p"), []
        for _ in range(8):
            if nxt is None:
                break
            tx = ws(nxt.get_text(" "))
            if tx.startswith("[Slides") or nxt.find("a", href=re.compile(r"\.pdf$", re.I)) and parts:
                break
            if not tx or tx == "-":
                if parts:
                    break
            else:
                parts.append(tx)
            nxt = nxt.find_next_sibling("p")
        auth = " ".join(parts)
        add(year, title, auth, "paper", urljoin(base, a["href"]), url)
        n += 1
    return s


def y2011():
    url = BASE + "cidr2011/CIDR2011TOC.html"
    toc_p_entries(2011, "2011_toc.html", url, url)
    purl = BASE + "cidr2011/program.html"
    ptxt = text_of(fetch("2011_program.html", purl))
    supplement(2011, "Data, Decisions, and Intelligence: Amidst the Foothills of a Revolution",
               "Eric Horvitz", "keynote", purl, ptxt, "was presented by Eric Horvitz",
               urljoin(purl, "Keynote.pdf"))


def y2013():
    url = BASE + "cidr2013/CIDR2013TOC.html"
    toc_p_entries(2013, "2013_toc.html", url, url)
    purl = BASE + "cidr2013/program.html"
    ptxt = text_of(fetch("2013_program.html", purl))
    supplement(2013, "The Informatics of Large Multisite Brain Mapping Projects", "Arthur W. Toga",
               "keynote", purl, ptxt, "The Informatics of Large Multisite Brain Mapping Projects")


def p_info(p):
    """(text without [PDF]/(SLIDES) markers, share of text that is bold)"""
    full = ws(p.get_text(" "))
    bold = ws(" ".join(b.get_text(" ") for b in p.find_all(["b", "strong"])
                       if not b.find_parent("a")))
    t = re.sub(r"[\[(]\s*(PDF|SLIDES)\s*[\])]", " ", full, flags=re.I)
    t = ws(t)
    return t, (len(bold) / max(1, len(t)))


HDR15 = re.compile(r"\d{1,2}(:\d\d)?\s*[AP]M|\bSESSION \d|GONG SHOW|\bBREAK\b|\bLUNCH\b|\bDINNER\b|"
                   r"^(SUN|MON|TUES|WEDNES)DAY", re.I)


def y2015_abstracts():
    """Gong-show 'accepted abstracts' list (PDF on the program page): 28 entries."""
    import fitz
    url = BASE + "cidr2015/CIDR2015ACCEPTEDABSTRACTS.pdf"
    doc = fitz.open(stream=fetch("2015_acceptedabstracts.pdf", url), filetype="pdf")
    for pg in doc:
        links = [l for l in pg.get_links() if l.get("uri")]
        lines = []
        for b in pg.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                t = ws("".join(x["text"] for x in l["spans"]))
                if t:
                    lines.append((l["bbox"][1], l["bbox"][3], t))
        lines.sort()
        blocks, cur = [], []
        for y0, y1, t in lines:
            if cur and y0 - cur[-1][1] > 6:
                blocks.append(cur)
                cur = []
            cur.append((y0, y1, t))
        if cur:
            blocks.append(cur)
        for blk in blocks:
            if len(blk) != 2 or blk[0][2].startswith(("CIDR 2015", "ACCEPTED")):
                continue
            t0, t1 = [re.sub(r"\(PDF\)", "", x[2]).strip() for x in blk]
            ya, yb = blk[0][0] - 2, blk[1][1] + 2
            uri = ""
            for l in links:
                if ya <= (l["from"].y0 + l["from"].y1) / 2 <= yb:
                    uri = l["uri"]
            add(2015, t0, t1, "abstract", urljoin(url, uri) if uri else "", url)


def y2015():
    """Word-HTML: title = bold <p>(s) (possibly several), '(PDF)' sits in the last title <p>
    (papers) or in the authors <p> (gong-show abstracts)."""
    url = BASE + "cidr2015/CIDR2015TOC_Final1.html"
    s = soup_of("2015_toc.html", url)
    ps = s.find_all("p")
    for i, p in enumerate(ps):
        a = p.find("a", href=re.compile(r"\.pdf$", re.I))
        if a is None or "slides" in a["href"].lower() or "Papers/" not in a["href"]:
            continue
        if "KeyNote" in a["href"]:
            continue
        txt, bold = p_info(p)
        if "Abstract" in a["href"]:
            continue                                     # taken from the accepted-abstracts PDF
        kind = "paper"
        if bold >= 0.5:                                  # title paragraph(s) + authors after
            title = [txt]
            j = i - 1
            while j >= 0:
                t2, b2 = p_info(ps[j])
                if not t2 or b2 < 0.8 or HDR15.search(t2) or ps[j].find("a", href=re.compile(r"\.pdf$", re.I)):
                    break
                title.insert(0, t2)
                j -= 1
            auth, j = [], i + 1
            while j < len(ps) and len(auth) < 8:
                t2, b2 = p_info(ps[j])
                if not t2 or b2 >= 0.5 or ps[j].find("a", href=re.compile(r"\.pdf$", re.I)):
                    break
                auth.append(t2)
                j += 1
            ttl = re.sub(r"^([A-Z]) (?=[A-Z]{4})", r"\1", " ".join(title))
            add(2015, ttl, " ".join(auth), kind, urljoin(url, a["href"]), url)
        else:                                            # authors + PDF; title is previous bold p
            j = i - 1
            title = []
            while j >= 0:
                t2, b2 = p_info(ps[j])
                if not t2 and not title:
                    j -= 1
                    continue
                if not t2 or b2 < 0.8:
                    break
                title.insert(0, t2)
                j -= 1
            add(2015, " ".join(title), txt, kind, urljoin(url, a["href"]), url)
    y2015_abstracts()
    purl = BASE + "cidr2015/program.html"
    ptxt = text_of(fetch("2015_program.html", purl))
    supplement(2015, "Specialized Evolution of the General Purpose CPU", "Ravi Rajwar", "keynote",
               purl, ptxt, "Specialized Evolution of the General Purpose CPU",
               urljoin(purl, "CIDR15_KeyNote.pdf"))


# ----------------------------------------------------------------- 2017 / 2019 programs
Q = "[\u201c\u201d\"]"


def toc_quoted(year, name, url, papers=True):
    """2017/2019 session pages: <a papers/x.pdf> N. Authors: "Title" (Slides) ; keynotes are
    printed as 'KEYNOTE ... "Title" by Who' or 'KEYNOTE: Who "Title"'."""
    s = soup_of(name, url)
    toks = tokens(s)
    flat = []
    for tk in toks:
        if tk[0] == "a":
            flat.append("<<%s>>" % tk[2] if "papers/" in tk[2] else "")
        else:
            flat.append(tk[1])
    text = ws(" ".join(x for x in flat if x))
    if papers:
        pat = (r"<<(papers/[^>]+\.pdf)>>\s*(?:\d+\.\s*)?(.*?):\s*" + Q + r"\s*(.+?)\s*" + Q)
        for m in re.finditer(pat, text):
            add(year, m.group(3), m.group(2), "paper", urljoin(url, m.group(1)), url)
    for m in re.finditer(r"KEYNOTE\b", text):
        reg = text[m.end(): m.end() + 450]
        cut = re.search(r"\d{1,2}\s*:\s*\d\d\s*(AM|PM)", reg)
        if cut:
            reg = reg[:cut.start()]
        reg = re.sub(r"^\s*\d?\s*:?\s*", "", reg)
        reg = re.sub(r"\(Session chair[^)]*\)", " ", reg)
        q = re.search(Q + r"\s*(.+?)\s*" + Q, reg)
        if not q:
            continue
        before, after = reg[:q.start()], reg[q.end():]
        who = re.sub(r"^[\s,]*by\s+", "", after.strip(" ,")) if after.strip(" ,") else before
        add(year, q.group(1), who, "keynote", "", url)
    return text


def y2017():
    toc_quoted(2017, "2017_toc.html", BASE + "cidr2017/CIDR-sessions.html")


def keynote_2019():
    toc_quoted(2019, "2019_toc.html", BASE + "cidr2019/CIDR-sessions.html", papers=False)



# ----------------------------------------------------------------- 2019-2025
def proceedings_page(year):
    url = f"{VLDB}{year}/index.html"
    s = soup_of(f"vldb_{year}.html", f"{VLDB}{year}/")
    n = 0
    for sess in s.select("div.session"):
        st = ws(sess.select_one(".session-title").get_text(" "))
        sec_kind = "abstract" if re.search(r"extended abstract", st, re.I) else "paper"
        for c in sess.select("div.paper-card"):
            title = ws(c.select_one(".title").get_text(" "))
            au = ws(c.select_one(".authors").get_text(" "))
            a = c.select_one("a.btn-pdf")
            pdf = urljoin(url, a["href"]) if a else ""
            kind = sec_kind
            # 2020: p3-dittrich is filed under "Extended Abstracts" on the page, but it is a
            # regular numbered paper (p3, Session 1 in the program, in the papers/ zip dir).
            if kind == "abstract" and re.search(r"/p\d+-[^/]*-cidr\d\d\.pdf$", pdf):
                kind = "paper"
            add(year, title, au.replace(", ", "; "), kind, pdf, f"{VLDB}{year}/", raw_authors=True)
            n += 1
    return n


def program_extras(year):
    """keynotes / panels / invited talks from cidrdb.org/cidrYYYY/program.html"""
    url = f"{BASE}cidr{year}/program.html"
    s = soup_of(f"{year}_program.html", url)
    kt = {}
    if year == 2020:
        ks = text_of(fetch("2020_keynotes.html", f"{BASE}cidr2020/keynotespeakers.html"))
        kt = [ws(x) for x in re.findall(r"Title:\s*(.+?)\s*Abstract", ws(BeautifulSoup(ks, "html.parser").get_text(" ")))]
    kn = 0
    for d in s.select("div.session"):
        head = d.select_one(".session-title")
        if not head:
            continue
        h = ws(head.get_text(" "))
        if re.match(r"Keynote \d", h):
            ttl = ""
            tt = d.select_one(".session-talk")
            if tt:
                ttl = ws(tt.get_text(" "))
            else:
                hs = d.select("h3.session-title")
                if len(hs) > 1:
                    ttl = ws(hs[1].get_text(" "))
            ttl = re.sub(r"^Title:\s*", "", ttl).strip("“”\" ")
            if not ttl and kt:
                ttl = kt[kn] if kn < len(kt) else ""
            kn += 1
            pres = ws(" ".join(x.get_text(" ") for x in d.select(".keynote-presenter")))
            pres = re.sub(r"\s*\bTalk$", "", pres).split(",")[0]
            add(year, ttl, pres, "keynote", "", url)
        elif h == "Panel":
            talk = d.select_one(".session-talk")
            members = [ws(x.get_text(" ")) for x in d.select(".keynote-presenter")]
            chair = d.select_one(".session-presenter")
            ttl = ws(talk.get_text(" ")) if talk else "Panel"
            who = "; ".join([m for m in members if m and not m.startswith("Panelists")])
            add(year, ttl, who, "panel", "", url)
        elif year == 2020 and h == "Talks":
            for tt in d.select(".session-talk"):
                ttl = ws(tt.get_text(" "))
                pr = tt.find_next_sibling("span", class_="session-presenter")
                if ttl.lower() == "introduction":
                    continue
                add(year, ttl, pr.get_text(" ") if pr else "", "other", "", url)
        elif year == 2025 and h == "Invited Talk":
            hs = d.select("h3.session-title")
            for h3 in hs[1:]:
                pass
            pres = d.select_one(".keynote-presenter")
            if len(hs) > 1:
                add(year, ws(hs[1].get_text(" ")),
                    ws(pres.get_text(" ")).split("ACM")[0] if pres else "", "other", "", url)


def zip_only_extras():
    """Items present in the official proceedings zip but missing from the proceedings page.
    Title/authors read from the first page of the PDF inside cidr2021proceedings.zip
    (fetched once with an HTTP range request; PDF not stored)."""
    url = BASE + "cidr2021/cidr2021proceedings.zip"
    listing = os.path.join(CACHE, "zip_2021.txt")
    if os.path.exists(listing) and "cidr2021_abstract01.pdf" in open(listing).read():
        add(2021, "Workload Interference Analysis for HTAP", "Utku Sirin; Sandhya Dwarkadas",
            "abstract", "", url + "!/cidr2021_abstract01.pdf", raw_authors=True)


def program_only(year):
    """Papers linked from the cidrdb.org program but absent from the proceedings page."""
    url = f"{BASE}cidr{year}/program.html"
    s = soup_of(f"{year}_program.html", url)
    base = lambda u: re.sub(r"_v\d+(?=\.pdf)", "", os.path.basename(u))
    have_pdf = {base(r["pdf_url"]) for r in ROWS if r["year"] == year}
    have_t = {re.sub(r"\W+", "", r["title"].lower()) for r in ROWS if r["year"] == year}
    for tt in s.select(".session-talk"):
        a = tt.find("a", href=re.compile(r"papers/.*\.pdf$", re.I))
        pr = tt.find_next_sibling("span", class_="session-presenter")
        if a is None and pr is not None:
            a = pr.find("a", href=re.compile(r"papers/.*\.pdf$", re.I))
        if a is None:
            continue
        title = ws(tt.get_text(" "))
        if base(a["href"]) in have_pdf or re.sub(r"\W+", "", clean_title(title).lower()) in have_t:
            continue
        au = ws(pr.get_text(" ")) if pr else ""
        au = re.sub(r"\bTalk\b\s*$", "", au)
        print(f"  note {year}: on program but not on proceedings page: {title}")
        add(year, title, au, "paper", urljoin(url, a["href"]), url)


def program_papers_titles(year):
    """titles listed on cidrdb.org program (for cross-check only)"""
    url = f"{BASE}cidr{year}/program.html"
    s = soup_of(f"{year}_program.html", url)
    out = set()
    for tt in s.select(".session-talk"):
        a = tt.find("a", href=re.compile(r"\.pdf$", re.I))
        if a is None:
            pr = tt.find_next_sibling("span", class_="session-presenter")
            a = pr.find("a", href=re.compile(r"\.pdf$", re.I)) if pr else None
        if a is not None:
            out.add(re.sub(r"\W+", "", ws(tt.get_text(" ")).lower()))
    return out


# ----------------------------------------------------------------- zip listings (cross-check only)
def zip_count(name, url):
    """Count pdf entries in a proceedings zip using HTTP range (no full download)."""
    path = os.path.join(CACHE, f"zip_{name}.txt")
    if os.path.exists(path):
        return open(path).read().splitlines()
    try:
        wait = DELAY - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        h = requests.head(url, headers=UA, allow_redirects=True, timeout=60)
        n = int(h.headers["content-length"])
        tail = min(n, 600000)
        _last[0] = time.time()
        time.sleep(DELAY)
        r = requests.get(url, headers={**UA, "Range": f"bytes={n - tail}-"}, timeout=120)
        _last[0] = time.time()
        tmp = os.path.join(CACHE, "_sparse.zip")
        with open(tmp, "wb") as f:
            f.truncate(n - tail)
            f.seek(n - tail)
            f.write(r.content)
        names = [i.filename for i in zipfile.ZipFile(tmp).infolist() if not i.filename.endswith("/")]
        os.remove(tmp)
    except Exception as e:                                   # noqa
        names = [f"ERROR {e}"]
    open(path, "w").write("\n".join(names))
    return names


ZIPS = {2005: "cidr2005/cidr05cd-rom.zip", 2009: "cidr2009/cidr2009.zip",
        2011: "cidr2011/Papers/CIDR11Papers.zip", 2013: "cidr2013/cidr2013proceedings.zip",
        2015: "cidr2015/cidr2015proceedings.zip", 2017: "cidr2017/cidr2017proceedings.zip",
        2019: "cidr2019/cidr2019proceedings.zip", **{y: f"cidr{y}/cidr{y}proceedings.zip" for y in range(2020, 2026)}}


def main():
    jobs = [(2003, y2003), (2005, y2005), (2007, y2007), (2009, y2009), (2011, y2011),
            (2013, y2013), (2015, y2015), (2017, y2017), (2019, keynote_2019)]
    for y, fn in jobs:
        try:
            fn()
        except Blocked as e:
            print(f"BLOCKED {y}: {e}")
        except Exception as e:                               # noqa
            print(f"ERROR {y}: {e!r}")
            raise
    for y in range(2019, 2026):
        try:
            proceedings_page(y)
            program_extras(y)
            program_only(y)
            if y == 2021:
                zip_only_extras()
        except Blocked as e:
            print(f"BLOCKED {y}: {e}")
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["venue", "year", "title", "authors", "kind", "pdf_url", "source_url"])
        w.writeheader()
        for r in sorted(ROWS, key=lambda r: (r["year"], 0)):
            w.writerow(r)
    if BLOCKED:
        open(os.path.join(CACHE, "_blocked.txt"), "w").write("\n".join(BLOCKED))
    # summary
    from collections import Counter
    c = Counter((r["year"], r["kind"]) for r in ROWS)
    years = sorted({r["year"] for r in ROWS})
    print("year  total  " + "paper keynote abstract panel other")
    for y in years:
        print(y, sum(v for (yy, k), v in c.items() if yy == y), [c[(y, k)] for k in ("paper", "keynote", "abstract", "panel", "other")])
    if "--zips" in sys.argv:
        for y, p in ZIPS.items():
            nm = zip_count(str(y), BASE + p)
            print(y, "zip entries:", len(nm), "pdf-like:", sum(1 for n in nm if n.lower().endswith(".pdf")))


if __name__ == "__main__":
    main()
