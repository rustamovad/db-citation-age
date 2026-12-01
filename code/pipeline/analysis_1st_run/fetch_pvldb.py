"""PVLDB first-party paper lists: vldb.org/pvldb/vol<N>/ embeds the full list as JSON (__NEXT_DATA__)."""
import requests, json, re, time, os
UA = {"User-Agent": "CitationAmnesia-research (academic replication study)"}
def walk(o, out):
    if isinstance(o, dict):
        if "title" in o and "start_page" in o: out.append(o)
        for v in o.values(): walk(v, out)
    elif isinstance(o, list):
        for v in o: walk(v, out)
rows = []
for vol in range(1, 20):
    f = f"data/venue_sites/pvldb_vol{vol}.html"
    if not os.path.exists(f):
        r = requests.get(f"https://www.vldb.org/pvldb/vol{vol}/", headers=UA, timeout=60, allow_redirects=True)
        open(f, "w").write(r.text); time.sleep(3)
    s = open(f).read()
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', s, re.S)
    out = []
    if m: walk(json.loads(m.group(1)), out)
    seen = set()
    for o in out:
        k = (o.get("issue"), o["title"], o.get("start_page"))
        if k in seen: continue
        seen.add(k); rows.append(dict(volume=vol, issue=o.get("issue"), title=o["title"], authors=o.get("authors"),
                                      start_page=o.get("start_page"), pdf=o.get("pdf")))
    print(vol, len(seen), flush=True)
import pandas as pd
pd.DataFrame(rows).to_csv("results/venue_counts/pvldb_site_items.csv", index=False)
