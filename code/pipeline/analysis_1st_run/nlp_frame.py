"""NLP same-pipeline rebuild, step 1: sampling frame from the ACL Anthology (anthology.bib.gz, downloaded 2026-10-28).
Main-track definition (mirrors the DB main/workshop split): ACL, EMNLP, NAACL, EACL, COLING long/short/main volumes, TACL, CL (journals).
Old-style ids (P19-1234): letter = venue family, number after the dash = volume (1,2 main for P/N/E/C; 1 for D; all for Q/J). New-style ids (2023.acl-long.5): track names listed in NEW.
Output: data/nlp/frame.parquet (all main-track papers 1990-2025) and data/nlp/sample.parquet (stratified sample, n per year)."""
import gzip, re, sys
import numpy as np, pandas as pd

OUT = "1st_run_of_improving/data/nlp/"
N_PER_YEAR = int(sys.argv[1]) if len(sys.argv) > 1 else 300
txt = gzip.open(OUT + "anthology.bib.gz", "rt", encoding="utf8").read()
ents = re.split(r"\n(?=@)", txt)
fld = lambda e, k: (re.search(rf'^\s*{k}\s*=\s*"(.*?)"\s*,?\s*$', e, re.M | re.S) or [None, None])[1]
rows = []
for e in ents:
    m = re.match(r"@(\w+)\{([^,]+),", e)
    if not m or m.group(1) != "inproceedings" and m.group(1) != "article":
        continue
    url = fld(e, "url") or ""
    aid = re.sub(r"^https?://aclanthology.org/|/$", "", url)
    rows.append(dict(key=m.group(2), type=m.group(1), aid=aid, title=re.sub(r"[{}]", "", fld(e, "title") or ""), year=fld(e, "year"), doi=(fld(e, "doi") or "").lower() or None,
                     pages=fld(e, "pages"), booktitle=fld(e, "booktitle") or fld(e, "journal")))
D = pd.DataFrame(rows); D["year"] = pd.to_numeric(D.year, errors="coerce")
NEW = {"acl": {"long", "short", "main"}, "emnlp": {"main", "long", "short"}, "naacl": {"main", "long", "short"}, "eacl": {"long", "short", "main"}, "coling": {"main", "long", "short"},
       "tacl": {"1"}, "cl": {"1"}}
OLD = {"P": ("ACL", {1, 2}), "N": ("NAACL", {1, 2}), "E": ("EACL", {1, 2}), "C": ("COLING", {1, 2}), "D": ("EMNLP", {1}), "H": ("HLT-NAACL/EMNLP", {1}), "Q": ("TACL", None), "J": ("CL", None)}


def classify(aid):
    m = re.match(r"^(\d{4})\.([a-z]+)-([a-z0-9]+)\.(\d+)$", aid)
    if m:
        v, tr = m.group(2), m.group(3)
        return (v.upper(), tr in NEW.get(v, set()))
    m = re.match(r"^([A-Z])(\d{2})-(\d)(\d+)$", aid)
    if m and m.group(1) in OLD:
        v, vols = OLD[m.group(1)]
        return (v, vols is None or int(m.group(3)) in vols)
    return (None, False)


cl = D.aid.map(classify)
D["venue"] = [c[0] for c in cl]; D["main"] = [c[1] for c in cl]
F = D[D.main & D.year.between(1990, 2025) & ~D.title.str.contains(r"^Proceedings|^Front Matter|^Preface|^Introduction to", case=False, regex=True)].copy()
F = F.drop_duplicates("aid"); F["year"] = F.year.astype(int)
F["pdf"] = "https://aclanthology.org/" + F.aid + ".pdf"
F.to_parquet(OUT + "frame.parquet")
t = F.groupby(["year", "venue"]).size().unstack(fill_value=0); t["total"] = t.sum(1)
print(t.loc[[1990, 1995, 2000, 2005, 2010, 2014, 2017, 2019, 2021, 2022, 2023, 2024, 2025]].to_string())
rng = np.random.default_rng(20261028)
S = pd.concat([d.sample(min(N_PER_YEAR, len(d)), random_state=int(rng.integers(1e9))) for _, d in F[F.year >= 2000].groupby("year")]).sort_values(["year", "aid"])
S.to_parquet(OUT + "sample.parquet")
print("frame", len(F), "sample", len(S), "with doi", S.doi.notna().mean().round(3))
