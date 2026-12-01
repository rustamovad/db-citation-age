"""Item-level lists from Crossref (publisher-deposited DOIs) for journals/PVLDB, matched to our DBLP data by DOI/title."""
import requests, time, json, re, sys, pandas as pd
UA = {"User-Agent": "CitationAmnesia-research (academic replication study)"}
ISSN = {"TODS": "0362-5915", "VLDB Journal": "0949-877X", "VLDB": "2150-8097"}
def fetch(issn, name):
    f = f"data/crossref_lists/{name.replace(' ','_')}.json"
    try: return json.load(open(f))
    except Exception: pass
    out, cur = [], "*"
    while cur:
        r = requests.get(f"https://api.crossref.org/journals/{issn}/works", headers=UA, timeout=60,
            params=dict(rows=1000, cursor=cur, select="DOI,title,type,issued,page,volume,issue,container-title",
                        filter="from-pub-date:1990,until-pub-date:2025-12-31"))
        r.raise_for_status(); m = r.json()["message"]
        out += m["items"]; cur = m.get("next-cursor") if m["items"] else None
        time.sleep(1.5)
    json.dump(out, open(f, "w")); return out
norm = lambda t: re.sub(r"[^a-z0-9]", "", (t or "").lower())
p = pd.read_parquet("../data/clean/dblp_papers.parquet")
p["doi_l"] = p.doi.str.lower(); p["tn"] = p.title.map(norm)
rows = []
for v, issn in ISSN.items():
    it = fetch(issn, v); print(v, len(it), flush=True)
    pv = p[p.venue == v]; dset = set(pv.doi_l.dropna()); tset = set(zip(pv.tn))
    for x in it:
        t = (x.get("title") or [""])[0]
        y = (x.get("issued", {}).get("date-parts") or [[None]])[0][0]
        d = x["DOI"].lower()
        rows.append(dict(venue=v, year=y, doi=d, title=t, type=x.get("type"), volume=x.get("volume"),
                         issue=x.get("issue"), page=x.get("page"), by_doi=d in dset, by_title=(norm(t),) in tset))
pd.DataFrame(rows).to_csv("results/venue_counts/crossref_items_all.csv", index=False)
