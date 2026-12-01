"""Option 3: recover raw reference strings for old, unknown-venue references that have no usable title.
Output: data/clean/notitle_raw_strings.parquet (cited_id, citing_pid, cited_year, citing_year, source, raw)."""
import json, re, glob, pandas as pd
import xml.etree.ElementTree as ET
from pathlib import Path

D = pd.read_parquet("data/clean/citations_recovered.parquet")
T = pd.read_parquet("data/clean/venue_from_title_text.parquet")
unk = D.cited_venue_best.isna() & ~D.cited_id.isin(T.cited_id)
old = (D.citing_year - D.cited_year) >= 10
g = D[unk & old & (D.cited_title.fillna("").str.len() < 10)].copy()
g["idx"] = g.cited_id.str.extract(r"#(\d+)$")[0]
print("group", len(g), g.source.value_counts().to_dict(), "with #index:", g.idx.notna().sum())

# --- Crossref: DOI-less refs have id 'dblp:<key>#i' with i = position in the raw reference list
d = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key")
d = d[d.doi.notna()]
doi2key = dict(zip(d.doi.str.lower(), d.dblp_key))
FIELDS = ["author", "year", "article-title", "volume-title", "journal-title", "series-title", "unstructured", "volume", "first-page", "DOI"]
need_cr = set(g[g.source == "crossref"].citing_pid)
cr = {}
for f in sorted(glob.glob("data/raw/crossref/works_*.json") + glob.glob("data/raw/crossref_pre2015/works_*.json")):
    b = json.load(open(f))
    for doi, rs in zip(b["dois"], b["refs"]):
        k = doi2key.get(doi.lower())
        if k in need_cr and rs: cr[k] = rs
print("crossref papers loaded", len(cr), "of", len(need_cr))

# --- GROBID: i = position of <biblStruct> in the TEI file
def tei_refs(path):
    root = ET.fromstring(Path(path).read_text())
    out = []
    for b in [e for e in root.iter() if e.tag.endswith("}biblStruct")]:
        out.append(re.sub(r"\s+", " ", " ".join(b.itertext())).strip())
    return out
need_gr = set(g[g.source == "grobid"].citing_pid)
gr = {}
for k in need_gr:
    f = Path("data/raw/grobid") / (k.replace("/", "_") + ".tei.xml")
    if f.exists(): gr[k] = tei_refs(f)
print("grobid papers loaded", len(gr), "of", len(need_gr))

def raw_for(r):
    i = int(r.idx) if pd.notna(r.idx) else None
    if r.source == "crossref":
        if i is None: return None   # id is a DOI: raw record is addressed by DOI instead
        x = (cr.get(r.citing_pid) or [None] * (i + 1))[i] if i < len(cr.get(r.citing_pid, [])) else None
        return " | ".join(f"{k}: {x[k]}" for k in FIELDS if x and x.get(k)) if x else None
    if r.source == "grobid":
        L = gr.get(r.citing_pid, [])
        return L[i] if i is not None and i < len(L) else None
    return None
g["raw"] = [raw_for(r) for r in g.itertuples()]

# crossref refs addressed by DOI (id is the DOI): find them inside the citing paper's list
mask = g.raw.isna() & (g.source == "crossref")
for k, sub in g[mask].groupby("citing_pid"):
    rs = cr.get(k) or []
    byd = {(x.get("DOI") or "").lower(): x for x in rs}
    for ix, r in sub.iterrows():
        x = byd.get(str(r.cited_id).lower())
        if x: g.at[ix, "raw"] = " | ".join(f"{kk}: {x[kk]}" for kk in FIELDS if x.get(kk))
print("raw found", g.raw.notna().sum(), "of", len(g))
g["raw_len"] = g.raw.fillna("").str.len()
print(g.groupby("source").raw_len.describe())
g[["cited_id", "citing_pid", "cited_year", "citing_year", "source", "cited_title", "raw"]].to_parquet("data/clean/notitle_raw_strings.parquet")
