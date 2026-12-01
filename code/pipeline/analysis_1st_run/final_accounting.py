"""Per-venue accounting: every paper on the venue website gets exactly one status. Run from project root after src/clean.py.
Inputs: data/clean/{citations,papers}.parquet, /tmp/site_matched3.pkl (site-matched papers), agent verdicts in data/grobid_verify/.
Outputs: results/venue_counts/FINAL_accounting_9venues.csv and FINAL_accounting_papers.csv"""
import sys, re; sys.path.insert(0, "src")
import pandas as pd, grobid_refs as G
R = "1st_run_of_improving/"; D = R + "data/grobid_verify/"
C = pd.read_parquet("data/clean/citations.parquet")
n = C[C.cited_year.notna()].groupby("citing_pid").cited_id.nunique(); ok = set(n[n >= 5].index)
Pp = pd.read_parquet("data/clean/papers.parquet"); norm = lambda t: re.sub(r"[^a-z0-9]+", " ", str(t).lower()).strip()
inc_t = set(zip(Pp.title.map(norm), Pp.year)); inc_d = set(Pp.doi.str.lower().dropna())
S = pd.read_pickle("/tmp/site_matched3.pkl").reset_index(drop=True); S["usable"] = S.dblp_key.isin(ok)
S["twin"] = [(norm(t), y) in inc_t or (isinstance(d, str) and d.lower() in inc_d) for t, y, d in zip(S.title, S.year, S.doi)]
sv = pd.read_csv(D + "short_list_agent_verdicts.csv").drop_duplicates("dblp_key").set_index("dblp_key").verdict
NONRES = re.compile(r"\b(panel|tutorial|keynote|invited|talk|demo|demonstration|abstract|poster|award|session|plenary|workshop|lecture|perspective|exhibit)\b", re.I)
def npages(p):
    m = re.match(r"\s*(\d+)\s*[-–]\s*(\d+)", str(p))
    if m: return int(m.group(2)) - int(m.group(1)) + 1
    return 1 if re.fullmatch(r"\s*\d+\s*", str(p)) else None   # a single page number = one-page item (dblp lists SIGMOD demos/keynotes this way)
NAT = "2 No reference list by nature (short item / scan, verified)"
def cat(r):
    if r.usable or r.twin: return "1 Usable reference list"
    k = r.dblp_key; pg = npages(r.pages); t = G.TEI / (k.replace("/", "_") + ".tei.xml")
    if sv.get(k) == "genuine_short" or NONRES.search(r.title or "") or (pg is not None and pg <= 3) or (t.exists() and t.stat().st_size < 100): return NAT
    if r.venue in ("SIGMOD", "ICDE", "PODS", "TODS", "VLDB Journal") or (r.venue in ("EDBT", "ICDT") and not (r.doi and re.match(r"10\.(48786|5441|4230)", r.doi))): return "3 Publisher-only, no open source"
    if r.venue == "EDBT" and not t.exists(): return "4 Open PDF, fetch pending / failed"
    return "6 Unresolved (to check)"
S["cat"] = S.apply(cat, axis=1)
v = pd.read_csv(D + "notindata_agent_verdicts.csv"); dp = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key")
d2k = dict(zip(dp.doi.str.lower().dropna(), dp.dblp_key[dp.doi.notna()])); NR = "5 Not a research paper (front/back matter, talk, duplicate)"
rows = []
for _, r in v.iterrows():
    if r.verdict in ("front_back_matter", "non_research_item", "duplicate_of_other_entry"): c = NR
    elif r.verdict == "real_paper_missing_from_dblp":
        k = d2k.get(str(r.doi).lower()); c = "1 Usable reference list" if (k and k in ok) else "6 Unresolved (to check)"
    else: c = "6 Unresolved (to check)"
    rows.append((r.venue, c))
X = pd.concat([S[["venue", "cat"]], pd.DataFrame(rows, columns=["venue", "cat"])], ignore_index=True)
t = pd.crosstab(X.venue, X.cat)
for c in ("1 Usable reference list", NAT, "3 Publisher-only, no open source", "4 Open PDF, fetch pending / failed", NR, "6 Unresolved (to check)"):
    if c not in t: t[c] = 0
t = t[sorted(t.columns)]; t["Papers on website"] = t.sum(axis=1); t.loc["ALL"] = t.sum()
t["Usable share of all"] = (100 * t["1 Usable reference list"] / t["Papers on website"]).round(1)
t["Usable share of research papers"] = (100 * t["1 Usable reference list"] / (t["Papers on website"] - t[NR])).round(1)
t.to_csv(R + "results/venue_counts/FINAL_accounting_9venues.csv"); S[["dblp_key", "venue", "year", "title", "cat"]].to_csv(R + "results/venue_counts/FINAL_accounting_papers.csv", index=False)
pd.set_option("display.width", 300); print(t.T.to_string())
