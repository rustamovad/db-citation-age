"""Sample test: can Crossref repair OpenAlex's truncated reference lists for ACM/IEEE venues (SIGMOD, ICDE, PODS, TODS)?
Sample: papers 2015-2025 with OpenAlex refs and a DOI, ~8 per year, plus the hand-checked non-VLDB papers (true counts known).
Usage: python src/compare_crossref.py   -> data/clean/crossref_vs_oa.csv"""
import json, re, time, sys
import numpy as np, pandas as pd
import requests

VEN = ["SIGMOD", "ICDE", "PODS", "TODS"]
S = requests.Session()


def cr(doi):
    for a in range(7):
        r = S.get(f"https://api.crossref.org/works/{doi}", timeout=60)
        if r.status_code == 429:
            time.sleep(2 ** a); continue
        return r.json()["message"] if r.status_code == 200 else None
    return None


def year_of(ref, cy):
    if str(ref.get("year", "")).isdigit():
        return int(ref["year"])
    ys = [int(y) for y in re.findall(r"\b(19[5-9]\d|20[0-2]\d)\b", ref.get("unstructured", "") or "") if int(y) <= cy + 1]
    return ys[-1] if ys else None


pap = pd.read_parquet("data/clean/papers.parquet")
d = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key"); d["doi"] = d.doi.str.lower()
s2 = pd.read_parquet("data/clean/s2_counts.parquet").set_index("doi").s2_refcount
oa = pd.read_parquet("data/clean/oa_refs.parquet")
cand = pap[(pap.source == "oa") & pap.venue.isin(VEN) & (pap.year >= 2015)].dropna(subset=["doi"])
samp = pd.concat([g.sample(min(len(g), 8), random_state=4) for _, g in cand.groupby("year")])
samp["doi"] = samp.doi.str.lower()
hc = {p["doi"]: p["id"] for p in json.load(open("data/clean/handcheck_papers.json")) if p["venue"] in ("PODS", "ICDE", "TODS")}
extra = d[d.doi.isin(hc)][["dblp_key", "doi", "venue", "year"]]
samp = pd.concat([samp[["dblp_key", "doi", "venue", "year"]], extra]).drop_duplicates("doi")
truth = pd.read_csv("data/clean/handcheck_results.csv").set_index("id")
rows = []
for r in samp.itertuples():
    m = cr(r.doi); time.sleep(0.25)
    refs = (m or {}).get("reference") or []
    o = oa[oa.citing_doi == r.doi].drop_duplicates("cited_id")
    ages_c = [r.year - y for y in (year_of(x, r.year) for x in refs) if y is not None and 0 <= r.year - y <= 100]
    ages_o = (r.year - o.cited_year.dropna()).clip(lower=0).tolist()
    row = dict(doi=r.doi, venue=r.venue, year=r.year, n_cr=len(refs), n_oa=len(o), s2=s2.get(r.doi), cr_found=m is not None,
               cr_year_share=len(ages_c) / max(len(refs), 1), m_cr=np.mean(ages_c) if ages_c else np.nan, m_oa=np.mean(ages_o) if ages_o else np.nan,
               old_cr=np.mean(np.array(ages_c) >= 10) if ages_c else np.nan, old_oa=np.mean(np.array(ages_o) >= 10) if ages_o else np.nan)
    if r.doi in hc and hc[r.doi] in truth.index:
        row.update(hand=hc[r.doi], pdf_true=truth.loc[hc[r.doi], "pdf"])
    rows.append(row)
df = pd.DataFrame(rows); df.to_csv("data/clean/crossref_vs_oa.csv", index=False)
print("papers:", len(df), "| Crossref record found:", f"{df.cr_found.mean():.0%}", "| with >=1 reference:", f"{(df.n_cr>0).mean():.0%}")
print("by venue (has refs):", df.groupby("venue").apply(lambda x: (x.n_cr > 0).mean()).round(2).to_dict())
print("by period (has refs):", df.groupby(pd.cut(df.year, [2014, 2019, 2022, 2025], labels=["15-19", "20-22", "23-25"]), observed=True).apply(lambda x: (x.n_cr > 0).mean()).round(2).to_dict())
d2 = df[df.n_cr > 0].copy(); d2["cr_s2"] = d2.n_cr / d2.s2; d2["oa_s2"] = d2.n_oa / d2.s2
print(f"\nmedian refs: Crossref {d2.n_cr.median():.0f} | OpenAlex {d2.n_oa.median():.0f} | S2 count {d2.s2.median():.0f}")
print(f"median ratio to S2 count: Crossref {d2.cr_s2.median():.2f} | OpenAlex {d2.oa_s2.median():.2f}")
short = d2[d2.oa_s2 < 0.8]
print(f"\nOA-short papers (OA < 0.8 x S2 count): {len(short)} of {len(d2)} | Crossref ratio to S2 on them: median {short.cr_s2.median():.2f}; Crossref >= 0.8 x S2 in {np.mean(short.cr_s2>=0.8):.0%}")
print(f"year available in Crossref refs: {d2.cr_year_share.mean():.0%} (OA: ~97%)")
for lab, g in (("OA complete (>=0.8)", d2[d2.oa_s2 >= 0.8]), ("OA short (<0.8)", short)):
    g = g.dropna(subset=["m_cr", "m_oa"])
    if len(g):
        print(f"{lab}: n={len(g)} | mAoC Crossref {g.m_cr.mean():.2f} vs OA {g.m_oa.mean():.2f} (diff {g.m_cr.mean()-g.m_oa.mean():+.2f}) | %old {100*g.old_cr.mean():.1f} vs {100*g.old_oa.mean():.1f}")
h = df.dropna(subset=["hand"]) if "hand" in df else pd.DataFrame()
if len(h):
    print("\nhand-checked (true PDF count):"); print(h[["hand", "venue", "year", "pdf_true", "n_cr", "n_oa", "s2"]].to_string(index=False))
    print(f"mean |error|: Crossref {np.mean(abs(h.n_cr-h.pdf_true)):.1f} | OpenAlex {np.mean(abs(h.n_oa-h.pdf_true)):.1f}")
