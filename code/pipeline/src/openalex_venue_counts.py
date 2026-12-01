"""Independent check of the paper list: OpenAlex works per venue-year (sources matched by name) vs DBLP. Usage: python src/openalex_venue_counts.py"""
import re, sys
import pandas as pd
sys.path.insert(0, "src")
import openalex as oa

SPEC = {"ICDE": r"data engineering", "SIGMOD": r"sigmod|management of data", "PODS": r"principles of database systems", "EDBT": r"extending database technology|\bedbt\b",
        "ICDT": r"database theory", "CIDR": r"innovative data systems research", "VLDB": r"very large data bases|vldb endowment"}
d = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key")
rows, chosen = [], {}
for v, rx in SPEC.items():
    src, page = {}, 1
    while page <= 4:
        j = oa._get("/sources", {"search": rx.split("|")[0].replace("\\b", ""), "per-page": 100, "page": page, "select": "id,display_name,works_count,type"})
        for s in (j or {}).get("results", []):
            if re.search(rx, s["display_name"], re.I) and s["type"] in ("conference", "journal", "book series", "ebook platform", "repository"): src[s["id"]] = (s["display_name"], s["works_count"])
        if not j or len(j["results"]) < 100: break
        page += 1
    chosen[v] = src
    ids = "|".join(i.rsplit("/", 1)[-1] for i in src)
    if not ids: continue
    j = oa._get("/works", {"filter": f"primary_location.source.id:{ids},publication_year:1990-2025", "group_by": "publication_year", "per-page": 200})
    g = {int(x["key"]): x["count"] for x in (j or {}).get("group_by", [])}
    dv = d[d.venue == v].groupby("year").size()
    for y in range(1990, 2026):
        rows.append(dict(venue=v, year=y, openalex=g.get(y, 0), dblp=int(dv.get(y, 0))))
    print(v, "sources matched:", len(src), "| e.g.", list(src.values())[:3], flush=True)
df = pd.DataFrame(rows); df["ratio"] = (df.openalex / df.dblp).round(2); df.to_csv("data/clean/openalex_venue_counts.csv", index=False)
t = df.assign(dec=df.year // 10 * 10).groupby(["venue", "dec"])[["openalex", "dblp"]].sum(); t["oa/dblp"] = (t.openalex / t.dblp).round(2)
print(t.unstack("dec").to_string())
