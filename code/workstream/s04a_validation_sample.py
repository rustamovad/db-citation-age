"""S04a: stratified validation sample for the PDF audit (task 2) and polite retrieval of freely available PDFs.

Why a new sample: the earlier LLM pre-screen (2nd_run_of_improving/prescreen) could only use PDFs that were already stored locally, which exist ONLY for open-access
venues (VLDB/PVLDB, EDBT, ICDT, CIDR, VLDB Journal). SIGMOD, ICDE, PODS and TODS (and every Crossref-sourced list) had no PDF at all, so the
theory-versus-systems comparison was never checked against PDFs. Here the frame is extended with repository / arXiv / open-access copies listed by OpenAlex.

Frame      all 21,781 papers of the final dataset.
Strata     source (OpenAlex, GROBID, Crossref, agent-collected, Semantic Scholar) x community (systems, theory+journals, CIDR) x period (4).
Two sub-frames: (A) PDF already stored locally; (B) PDF located through OpenAlex `locations` (non-publisher or open-access pdf_url), downloaded here.
Sampling   up to K per stratum, fixed seed, in sub-frame B only papers with an available PDF can be drawn -> sub-frame B is a sample of
           "papers with a free copy", NOT of all papers; this is reported with the results (availability by venue/period is written to frame_availability.csv).
Politeness one request per 2 s per host, descriptive User-Agent without contact data, stops on 429/403 for that host.
Outputs    outputs/validation/validation_sample.csv, frame_availability.csv, pdfs_fetched/ (NOT part of any release: publisher/author copyright)
"""
import sys, os, re, time, json, hashlib
from urllib.parse import urlparse
import numpy as np, pandas as pd, requests
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3] / "src"))
import common as c
import openalex as oa

OUTD = c.OUT / "validation"; OUTD.mkdir(parents=True, exist_ok=True)
PDFD = OUTD / "pdfs_fetched"; PDFD.mkdir(exist_ok=True)
K_A, K_B = 14, 12           # max papers per stratum in sub-frames A and B
rng = np.random.default_rng(20261130)
P, C = c.load_final()
P["fn"] = P.dblp_key.str.replace("/", "_") + ".pdf"
local = set(os.listdir(c.RAW / "pdf")) | set(os.listdir(c.RAW / "new_manual_pdf"))
P["has_local_pdf"] = P.fn.isin(local)
P["comm2"] = P.community.map({"systems": "systems", "theory+journals": "theory+journals", "CIDR": "systems"})   # CIDR joins systems here (n too small for its own cell)
P["srcg"] = P.source.replace({"s2t": "other", "agent3": "agent3"})

# ---------------- sub-frame A: local PDFs
A = P[P.has_local_pdf].copy(); A["subframe"] = "A_local_pdf"; A["pdf_path"] = A.fn.map(lambda f: str((c.RAW / "pdf" / f) if (c.RAW / "pdf" / f).exists() else (c.RAW / "new_manual_pdf" / f)))
# ---------------- sub-frame B: probe OpenAlex for a free PDF of papers without a local one
B0 = P[~P.has_local_pdf & P.doi.notna()].copy()
# probe a stratified random subset (<= 160 per stratum) to keep API cost small
def strat(df, k):
    parts = [g.sample(min(len(g), k), random_state=int(rng.integers(1e6))) for _, g in df.groupby(["srcg", "comm2", "period"], observed=True)]
    return pd.concat(parts)
pr = strat(B0, 160)
print("probing", len(pr), "papers")
loc = {}
dois = [d.lower() for d in pr.doi]
for i in range(0, len(dois), 50):
    j = oa._get("/works", {"filter": "doi:" + "|".join(dois[i:i + 50]), "per-page": 50, "select": "doi,open_access,locations"})
    for w in (j or {}).get("results", []):
        loc[w["doi"].replace("https://doi.org/", "").lower()] = w
def best_url(w):
    if not w: return None, None
    cands = []
    for l in w.get("locations", []):
        u = l.get("pdf_url")
        if not u: continue
        st = (l.get("source") or {}).get("type") or "none"
        cands.append((0 if st == "repository" else 1, u, st, l.get("version")))
    cands.sort(key=lambda x: x[0])
    return (cands[0][1], f"{cands[0][2]}/{cands[0][3]}") if cands else (None, None)
bu = [best_url(loc.get(d.lower())) for d in pr.doi]
pr["pdf_url"] = [b[0] for b in bu]; pr["pdf_kind"] = [b[1] for b in bu]
avail = pr.assign(has_url=pr.pdf_url.notna()).groupby(["venue", "period"], observed=True).has_url.agg(["size", "sum"]).rename(columns={"size": "probed", "sum": "with_free_pdf"})
avail["share"] = (avail.with_free_pdf / avail.probed).round(3); avail.to_csv(OUTD / "frame_availability.csv")
print(avail.to_string())

SA = strat(A, K_A)
SB = strat(pr[pr.pdf_url.notna()], K_B).assign(subframe="B_free_copy")
# ---------------- download sub-frame B politely
UA = "citation-age-research-validation/1.0 (academic; bibliographic audit)"
sess = requests.Session(); sess.headers["User-Agent"] = UA
last = {}; blocked = set(); paths = []; status = []
for r in SB.itertuples():
    out = PDFD / r.fn
    host = urlparse(r.pdf_url).netloc
    if out.exists() and out.stat().st_size > 5000:
        paths.append(str(out)); status.append("cached"); continue
    if host in blocked: paths.append(None); status.append("host_blocked"); continue
    dt = time.time() - last.get(host, 0)
    if dt < 2.0: time.sleep(2.0 - dt)
    try:
        resp = sess.get(r.pdf_url, timeout=60, allow_redirects=True); last[host] = time.time()
        if resp.status_code in (403, 429): blocked.add(host); paths.append(None); status.append(f"http_{resp.status_code}"); continue
        if resp.status_code == 200 and resp.content[:5] == b"%PDF-" and len(resp.content) > 5000:
            out.write_bytes(resp.content); paths.append(str(out)); status.append("ok")
        else:
            paths.append(None); status.append(f"not_pdf_{resp.status_code}")
    except Exception as e:
        paths.append(None); status.append("error:" + type(e).__name__)
SB["pdf_path"] = paths; SB["fetch_status"] = status
print(SB.fetch_status.value_counts().to_string())
SA["fetch_status"] = "local"; SA["pdf_url"] = None; SA["pdf_kind"] = "local copy used for extraction"
S = pd.concat([SA, SB[SB.pdf_path.notna()]], ignore_index=True)
cols = ["dblp_key", "pid", "title", "venue", "year", "period", "community", "comm2", "source", "n", "subframe", "pdf_path", "pdf_url", "pdf_kind", "fetch_status"]
S[cols].to_csv(OUTD / "validation_sample.csv", index=False)
print(len(S), "papers in the validation sample"); print(pd.crosstab([S.subframe, S.source], S.period).to_string()); print(pd.crosstab(S.venue, S.subframe).to_string())
