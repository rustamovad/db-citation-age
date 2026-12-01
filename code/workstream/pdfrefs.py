"""Independent reference extraction from a PDF text layer (no GROBID, no web service): used as the 'truth proxy' of the PDF audit.
extract(pdf_path, citing_year) -> dict(found, n_entries, seg_method, entries=[{text, year, year_status}], section_text)
Steps: pdftotext -> last 'References/Bibliography' heading -> segmentation (bracket numbers, dotted numbers, bracket keys, author-initial fallback)
-> year per entry (exactly one distinct year 1900..citing_year+1 after removing DOIs, URLs, arXiv ids, page ranges; else 'ambiguous'/'none').
The extractor is deliberately simple and its accuracy is MEASURED against the 300 LLM-read reference counts of the earlier pre-screen (see s04b).
"""
import re, subprocess

HEAD = re.compile(r"^\s*(\d+\.?\s*|[IVX]+\.?\s*)?(references|bibliography|literature cited|references and notes|reference list)\s*:?\s*$", re.I | re.M)
BRK_NUM = re.compile(r"(?m)^\s*\[(\d{1,3})\]\s*")
DOT_NUM = re.compile(r"(?m)^\s*(\d{1,3})\.\s+(?=[A-Z\[“\"])")
BRK_KEY = re.compile(r"(?m)^\s*\[([A-Za-z][A-Za-z+\-]{0,12}\d{2,4}[a-z]?|[A-Za-z]{2,12}\+?[A-Za-z]*\d{2})\]\s*")
AUTH = re.compile(r"(?m)^(?=(?:[A-Z][a-zA-Z’'\-]+,\s+(?:[A-Z]\.\s*){1,3}|(?:[A-Z]\.\s*){1,3}[A-Z][a-zA-Z’'\-]+,?\s))")
YEAR = re.compile(r"(?<![\d.])(19\d{2}|20[0-4]\d)(?![\d])")
STRIP = [re.compile(r"https?://\S+"), re.compile(r"10\.\d{4,9}/\S+"), re.compile(r"(?i)arxiv[:\s]*\d{4}\.\d{4,5}(v\d+)?"), re.compile(r"\b\d{4}\.\d{4,5}\b"), re.compile(r"(?i)\b(pp?\.?|pages?)\s*\d+\s*[-–—]\s*\d+"),
         re.compile(r"\b\d{1,4}\s*[-–—]\s*\d{1,4}\b"), re.compile(r"(?i)\bvol(ume|\.)?\s*\d+"), re.compile(r"\bISBN[\s:\-0-9Xx]+")]


def pdftext(path):
    try:
        return subprocess.run(["pdftotext", "-nopgbrk", str(path), "-"], capture_output=True, text=True, timeout=120).stdout
    except Exception:
        return ""


def clean_entry(s):
    s = re.sub(r"-\s*\n\s*", "", s)              # hyphenation at line ends
    s = re.sub(r"\s+", " ", s).strip()
    return s


def entry_year(s, citing_year):
    t = s
    for p in STRIP: t = p.sub(" ", t)
    ys = {int(y) for y in YEAR.findall(t) if 1900 <= int(y) <= citing_year + 1}
    if len(ys) == 1: return ys.pop(), "unique"
    if not ys: return None, "none"
    # several years: take the one in parentheses (author-year style) or after a venue-ish comma if it is the only parenthesised year
    par = {int(y) for y in re.findall(r"\((?:[^()]*?\b)?(19\d{2}|20[0-4]\d)[a-z]?\)", t) if 1900 <= int(y) <= citing_year + 1}
    if len(par) == 1: return par.pop(), "paren"
    return None, "ambiguous"


def split_numbered(txt, rx, check_seq=True):
    ms = list(rx.finditer(txt))
    if len(ms) < 4: return None
    nums = [int(m.group(1)) for m in ms] if rx in (BRK_NUM, DOT_NUM) else None
    if check_seq and nums:
        # two-column PDFs break the numeric order, so do NOT require 1,2,3...: keep every marker whose number was not seen before
        seen, keep = set(), []
        for m, n in zip(ms, nums):
            if n not in seen and n <= 600: seen.add(n); keep.append(m)
        if len(keep) < 4 or max(seen) > 2 * len(keep) + 5: return None
        ms = keep
    out = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(txt)
        out.append(txt[m.end():end])
    return out


def split_auth(txt):
    """fallback for unnumbered lists: an entry starts at a line that begins with author initials/surname after a line that ended an entry."""
    lines = txt.split("\n"); entries, cur = [], []
    for ln in lines:
        s = ln.strip()
        if not s: continue
        starts = bool(AUTH.match(s)) and cur and re.search(r"[.\d)\]]\s*$", cur[-1].strip() or " ")
        if starts and sum(len(x) for x in cur) > 25:
            entries.append(" ".join(cur)); cur = [s]
        else:
            cur.append(s)
    if cur: entries.append(" ".join(cur))
    return entries if len(entries) >= 4 else None


def extract(path, citing_year):
    txt = pdftext(path)
    hs = list(HEAD.finditer(txt)); found = bool(hs)
    sec = txt[hs[-1].end():] if found else txt[-18000:]
    sec = re.sub(r"[ \t]+", " ", sec)
    # stop at an appendix heading that follows the list
    m = re.search(r"(?mi)^\s*(appendix|a\s+appendix|supplementary material|acknowledg(e)?ments?)\b.*$", sec)
    if m and m.start() > 1500: sec = sec[:m.start()]
    segs, method = None, None
    for name, fn in (("bracket_num", lambda: split_numbered(sec, BRK_NUM)), ("dot_num", lambda: split_numbered(sec, DOT_NUM)), ("bracket_key", lambda: split_numbered(sec, BRK_KEY, check_seq=False)), ("author_initial", lambda: split_auth(sec))):
        segs = fn()
        if segs: method = name; break
    entries = []
    for s in (segs or []):
        t = clean_entry(s)
        if len(t) < 12: continue
        y, st = entry_year(t, citing_year)
        entries.append(dict(text=t, year=y, year_status=st))
    return dict(found=found, n_entries=len(entries), seg_method=method or "none", entries=entries, section_text=sec)
