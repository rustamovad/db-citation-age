"""Does Crossref list papers of our venues that DBLP does not? Per venue-year: Crossref DOIs (ISSN filter for journals; proceedings-article + container-title match for conferences)
vs the DBLP list. Prints counts and samples of Crossref-only items. Usage: python src/crossref_discovery.py"""
import re, time, sys
import pandas as pd, requests

S = requests.Session(); UA = {"User-Agent": "citation-age-research/0.1 (academic bibliometrics; low rate)"}
YEARS = [2008, 2012, 2016, 2020, 2023]
JOURNALS = {"VLDB": ["2150-8097"], "TODS": ["0362-5915", "1557-4644"], "VLDB Journal": ["1066-8888", "0949-877X"], "SIGMOD": ["2836-6573"], "PODS": ["2836-6573"]}
CONF = {"SIGMOD": "management of data", "ICDE": "data engineering", "PODS": "principles of database systems"}
d = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key"); d["doi"] = d.doi.str.lower()


def get(params):
    for a in range(6):
        r = S.get("https://api.crossref.org/works", params=params, headers=UA, timeout=90)
        if r.status_code == 429: time.sleep(2 ** a); continue
        r.raise_for_status(); return r.json()["message"]
    raise RuntimeError("crossref failed")


def pull(filt, extra=None, cap=2000):
    out, cur = [], "*"
    while len(out) < cap:
        p = {"filter": filt, "rows": 1000, "cursor": cur, "select": "DOI,title,container-title,type,page"}; p.update(extra or {})
        m = get(p); it = m["items"]
        if not it: break
        out += it; cur = m["next-cursor"]; time.sleep(0.3)
    return out


rows, samples = [], []
for y in YEARS:
    rng = f"from-pub-date:{y}-01-01,until-pub-date:{y}-12-31"
    for venue, issns in JOURNALS.items():
        if venue in ("SIGMOD", "PODS") and y < 2023: continue
        items = []
        for i in issns: items += pull(f"issn:{i},{rng}")
        items = {x["DOI"].lower(): x for x in items}
        if venue in ("SIGMOD", "PODS"): continue     # PACMMOD mixes the two; reported once below
        dv = d[(d.venue == venue) & (d.year == y)]
        both = set(items) & set(dv.doi.dropna()); cr_only = set(items) - set(dv.doi.dropna())
        rows.append(dict(venue=venue, year=y, how="ISSN", crossref=len(items), dblp=len(dv), dblp_with_doi=int(dv.doi.notna().sum()), both=len(both), crossref_only=len(cr_only)))
        samples += [(venue, y, x) for x in list(cr_only)[:3]]
    for venue, phrase in CONF.items():
        items = pull(f"type:proceedings-article,{rng}", {"query.container-title": phrase})
        items = {x["DOI"].lower(): x for x in items if phrase in " ".join(x.get("container-title", [])).lower()}
        dv = d[(d.venue == venue) & (d.year == y)]
        both = set(items) & set(dv.doi.dropna()); cr_only = set(items) - set(dv.doi.dropna())
        rows.append(dict(venue=venue, year=y, how="proceedings", crossref=len(items), dblp=len(dv), dblp_with_doi=int(dv.doi.notna().sum()), both=len(both), crossref_only=len(cr_only)))
        samples += [(venue, y, items[k]) for k in list(cr_only)[:4]]
    print("year", y, "done", flush=True)
df = pd.DataFrame(rows); df.to_csv("data/clean/crossref_discovery.csv", index=False)
print(df.to_string(index=False))
print("\nSamples of Crossref-only items:")
for v, y, x in samples[:40]:
    x = x if isinstance(x, dict) else {}
    print(f"  {v} {y} | {(x.get('title') or ['?'])[0][:80]} | {', '.join(x.get('container-title', []))[:60]} | pages {x.get('page','-')}")
