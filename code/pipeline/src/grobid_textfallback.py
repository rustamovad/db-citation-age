"""Text fallback for PDFs where GROBID processReferences returned nothing (HTTP 204 -> 42-byte stub TEI) but the PDF has a text layer.
pdftotext -> last 'References' heading -> split into entries ([n] / n. / blank-line / author-initial heuristics) -> GROBID /api/processCitationList.
The new TEI replaces the stub in data/raw/grobid and starts with an XML comment naming the method, so it is distinguishable;
every attempt (also failures) is logged in data/raw/grobid_text_fallback_log.csv. Local only: no network except localhost GROBID.
Usage: python src/grobid_textfallback.py [--limit N]    then python src/grobid_refs.py --parse"""
import re, subprocess, sys
from pathlib import Path
import pandas as pd, requests

PDF, TEI = Path("data/raw/pdf"), Path("data/raw/grobid")
LOG = Path("data/raw/grobid_text_fallback_log.csv")
G = "http://localhost:8070/api/processCitationList"
HEAD = re.compile(r"(?im)^\s*(?:\d+\.?\s*|[IVX]+\.?\s*)?(references(?: and notes)?|bibliography|literature cited|references cited)\s*:?\s*$")
NUM = re.compile(r"(?m)^\s*\[(\d{1,3})\]\s*")
DOT = re.compile(r"(?m)^\s*(\d{1,3})[.)]\s+(?=[A-Z])")
AUTH = re.compile(r"(?m)^(?=[A-Z][A-Za-z'`\-]+,\s+(?:[A-Z]\.[\s\-]*)+)")


def text_of(pdf):
    return subprocess.run(["pdftotext", "-q", str(pdf), "-"], capture_output=True, text=True, timeout=120).stdout


def entries(t):
    hs = list(HEAD.finditer(t))
    if not hs:
        return [], "no heading"
    s = t[hs[-1].end():]
    for name, rx in (("[n]", NUM), ("n.", DOT)):
        parts = rx.split(s)
        parts = parts[2::2] if rx.groups else parts[1:]       # drop text before first marker, keep entry bodies
        if len(parts) >= 3:
            return clean(parts), name
    paras = [p for p in re.split(r"\n\s*\n", s) if len(p.strip()) > 25]
    if len(paras) >= 3:
        return clean(paras), "blank-line"
    parts = [p for p in AUTH.split(s) if len(p.strip()) > 25]
    return (clean(parts), "author-initial") if len(parts) >= 3 else ([], "unsplittable")


def clean(parts):
    out = []
    for p in parts:
        p = re.sub(r"-\s*\n\s*", "", p)
        p = re.sub(r"\s+", " ", p).strip()
        if 25 <= len(p) <= 700:
            out.append(p)
    return out


def main():
    stubs = [f for f in sorted(TEI.glob("*.tei.xml")) if f.stat().st_size < 100]
    done = set(pd.read_csv(LOG).key) if LOG.exists() else set()
    lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    pre = sys.argv[sys.argv.index("--prefix") + 1] if "--prefix" in sys.argv else ""
    rows = []
    for f in stubs:
        if not f.name.startswith(pre):
            continue
        key = f.name[:-8]
        pdf = PDF / (key + ".pdf")
        if key in done or not pdf.exists():
            continue
        if lim and len(rows) >= lim:
            break
        try:
            t = text_of(pdf)
            ent, how = entries(t) if len(t) > 500 else ([], "no text layer")
            n = 0
            if ent:
                r = requests.post(G, data={"citations": ent, "consolidateCitations": "0"}, timeout=300)
                if r.status_code == 200 and r.text.count("<biblStruct") >= 3:
                    f.write_text("<!-- method: pdftotext + GROBID processCitationList -->\n" + r.text)
                    n = r.text.count("<biblStruct")
            rows.append(dict(key=key, split=how, n_entries=len(ent), n_biblStruct=n))
        except Exception as e:
            rows.append(dict(key=key, split="error " + repr(e)[:50], n_entries=0, n_biblStruct=0))
    new = pd.DataFrame(rows)
    pd.concat([pd.read_csv(LOG), new]).to_csv(LOG, index=False) if LOG.exists() else new.to_csv(LOG, index=False)
    print(new.split.value_counts().to_string()); print("recovered:", (new.n_biblStruct > 0).sum(), "of", len(new))


if __name__ == "__main__":
    main()
