"""Journals only (ISSN filter is exact): which Crossref papers are (a) in DBLP with a DOI, (b) in DBLP WITHOUT a DOI in our table (DOI recoverable), (c) not in DBLP at all (new)?
Matching by normalised title within +-1 year. Usage: python src/crossref_discovery2.py"""
import re, time
import pandas as pd, requests

S = requests.Session(); UA = {"User-Agent": "citation-age-research/0.1 (academic bibliometrics; low rate)"}
ISSN = {"VLDB": ["2150-8097"], "TODS": ["0362-5915", "1557-4644"], "VLDB Journal": ["1066-8888", "0949-877X"]}
norm = lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip() if isinstance(t, str) else ""
d = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key"); d["doi"] = d.doi.str.lower(); d["nt"] = d.title.map(norm)


def pull(issn, y):
    out, cur = [], "*"
    while True:
        for a in range(6):
            r = S.get("https://api.crossref.org/works", params={"filter": f"issn:{issn},type:journal-article,from-pub-date:{y}-01-01,until-pub-date:{y}-12-31", "rows": 1000, "cursor": cur, "select": "DOI,title,references-count"}, headers=UA, timeout=90)
            if r.status_code != 429: break
            time.sleep(2 ** a)
        m = r.json()["message"]; it = m["items"]
        if not it: return out
        out += it; cur = m["next-cursor"]; time.sleep(0.2)


rows, new_samples, rec_samples = [], [], []
for venue, issns in ISSN.items():
    y0 = 2008 if venue == "VLDB" else 1990
    for y in range(y0, 2026):
        items = {}
        for i in issns:
            for x in pull(i, y): items[x["DOI"].lower()] = x
        dv = d[(d.venue == venue) & d.year.between(y - 1, y + 1)]
        by_t = dict(zip(dv.nt, zip(dv.doi, dv.year)))
        a = b = c = 0; refs_b = 0
        for doi, x in items.items():
            t = norm((x.get("title") or [""])[0])
            if not t: continue
            if doi in set(dv.doi.dropna()): a += 1
            elif t in by_t:
                b += 1; refs_b += (x.get("references-count") or 0) > 0
                if len(rec_samples) < 6: rec_samples.append((venue, y, t[:70], doi))
            else:
                c += 1
                if len(new_samples) < 12: new_samples.append((venue, y, (x["title"][0])[:80], doi, x.get("references-count")))
        rows.append(dict(venue=venue, year=y, crossref=len(items), dblp=int((d.venue == venue).__and__(d.year == y).sum()), in_dblp_with_doi=a, in_dblp_doi_missing=b, doi_missing_with_refs=refs_b, not_in_dblp=c))
    print(venue, "done", flush=True)
df = pd.DataFrame(rows); df.to_csv("data/clean/crossref_discovery_journals.csv", index=False)
print(df.groupby("venue")[["crossref", "dblp", "in_dblp_with_doi", "in_dblp_doi_missing", "doi_missing_with_refs", "not_in_dblp"]].sum().to_string())
print("\nrecent years (2018-2025) per venue:"); print(df[df.year >= 2018].groupby("venue")[["crossref", "in_dblp_with_doi", "in_dblp_doi_missing", "not_in_dblp"]].sum().to_string())
print("\nDOI recoverable, examples:", *rec_samples, sep="\n  ")
print("\nNot in DBLP, examples:", *new_samples, sep="\n  ")
