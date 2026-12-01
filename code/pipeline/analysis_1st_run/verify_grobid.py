"""Verification layer for GROBID-extracted reference lists (papers with no DOI-based list from OpenAlex/Crossref).
Three layers, each cached so the agent is never asked the same question twice:
  1. auto     : cheap checks on every GROBID paper (counts, years plausible, titles present, recall proxy vs. the PDF's own reference section).
  2. agent    : a Claude subagent reads the PDF's reference-section text next to our extracted list and returns a verdict. Verdicts are STORED in
                data/grobid_verify/agent_verdicts.csv keyed by (dblp_key, tei_sha1): same input -> reuse, changed TEI -> re-judge.
  3. human    : a random subset of agent verdicts goes to a sheet; the human fills `human_verdict`; `score` reports agreement. Once agreement is
                high enough (rule: >= 90 % on >= 50 papers), the agent verdicts are accepted for the unreviewed rest (column verified_by).
Usage (project root):  python 1st_run_of_improving/src/verify_grobid.py auto | bundle [--n 300] | ingest | sheet [--n 60] | score
"""
import sys, re, json, hashlib, subprocess
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "src")
import grobid_refs as G
import grobid_textfallback as T

OUT = Path("1st_run_of_improving/data/grobid_verify"); OUT.mkdir(parents=True, exist_ok=True)
AUTO, VERD, SHEET = OUT / "autochecks.csv", OUT / "agent_verdicts.csv", OUT / "human_review_sheet.csv"
SEED = 20261103


def sha(p):
    return hashlib.sha1(p.read_bytes()).hexdigest()[:12]


def ref_section(pdf):
    try:
        t = T.text_of(pdf)
    except Exception:
        return "", len(T.text_of.__doc__ or "")
    hs = list(T.HEAD.finditer(t))
    return (t[hs[-1].end():] if hs else ""), len(t)


def auto():
    d = pd.read_parquet("data/clean/dblp_papers_ee.parquet").drop_duplicates("dblp_key").set_index("dblp_key")
    fn = {k.replace("/", "_"): k for k in d.index}
    rows = []
    for f in sorted(G.TEI.glob("*.tei.xml")):
        key = fn.get(f.name[:-8])
        if key is None or f.stat().st_size < 100:
            continue
        refs = G.parse_tei(f)
        n, cy = len(refs), int(d.loc[key, "year"])
        ys = [r["cited_year"] for r in refs if r["cited_year"]]
        pdf = G.PDF / (f.name[:-8] + ".pdf")
        sec, _ = ref_section(pdf) if pdf.exists() else ("", 0)
        ent, how = T.entries(("References\n" + sec)) if sec else ([], "no heading")
        titles = [(r["cited_title"] or "").lower() for r in refs]
        rows.append(dict(dblp_key=key, venue=d.loc[key, "venue"], year=cy, tei_sha1=sha(f), n_refs=n, n_with_year=len(ys),
                         year_share=round(len(ys) / n, 3) if n else 0, n_year_implausible=sum(1 for y in ys if y < 1900 or y > cy + 1),
                         title_share=round(sum(bool(t) for t in titles) / n, 3) if n else 0,
                         dup_titles=n - len(set(titles)), n_entries_in_pdf=len(ent), split_method=how,
                         recall_proxy=round(n / len(ent), 2) if ent else np.nan, method="text-fallback" if f.read_text()[:12] == "<!-- method:" else "processReferences"))
    a = pd.DataFrame(rows)
    a["flag"] = ((a.n_refs < 5) | (a.year_share < .5) | (a.n_year_implausible > 2) | (a.recall_proxy < .6) | (a.recall_proxy > 1.5) | (a.dup_titles > .2 * a.n_refs)).astype(int)
    a.to_csv(AUTO, index=False)
    print(len(a), "GROBID lists checked;", int(a.flag.sum()), "flagged"); print(a.groupby("venue").agg(n=("flag", "size"), flagged=("flag", "sum"), med_refs=("n_refs", "median")).to_string())


def bundle(n=300, per_file=12):
    a = pd.read_csv(AUTO)
    done = pd.read_csv(VERD) if VERD.exists() else pd.DataFrame(columns=["dblp_key", "tei_sha1"])
    a = a.merge(done[["dblp_key", "tei_sha1"]].assign(judged=1), on=["dblp_key", "tei_sha1"], how="left")
    a = a[a.judged.isna()]
    rng = np.random.default_rng(SEED)
    fl = a[a.flag == 1]; ok = a[a.flag == 0]
    pick = pd.concat([fl.sample(min(len(fl), n // 2), random_state=SEED), ok.sample(min(len(ok), n - min(len(fl), n // 2)), random_state=SEED)])
    meta = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key").set_index("dblp_key")
    items = []
    for _, r in pick.iterrows():
        k = r.dblp_key; stem = k.replace("/", "_")
        refs = G.parse_tei(G.TEI / (stem + ".tei.xml"))
        sec, _ = ref_section(G.PDF / (stem + ".pdf"))
        items.append(dict(dblp_key=k, tei_sha1=r.tei_sha1, paper_title=meta.loc[k, "title"], venue=r.venue, year=int(r.year),
                          our_n_refs=int(r.n_refs), pdf_reference_section_text=re.sub(r"[ \t]+", " ", sec)[:9000],
                          our_refs=[f"{i+1}. {x['cited_title']} | year={x['cited_year']} | venue={x['cited_venue']}" for i, x in enumerate(refs[:80])]))
    bd = OUT / "bundles"; bd.mkdir(exist_ok=True)
    for f in bd.glob("batch_*.json"):
        f.unlink()
    for i in range(0, len(items), per_file):
        (bd / f"batch_{i // per_file:03d}.json").write_text(json.dumps(items[i:i + per_file], indent=1))
    print(len(items), "papers in", -(-len(items) // per_file), "batches ->", bd)


def ingest():
    fs = sorted((OUT / "bundles").glob("verdicts_*.csv"))
    new = pd.concat([pd.read_csv(f) for f in fs]) if fs else pd.DataFrame()
    old = pd.read_csv(VERD) if VERD.exists() else pd.DataFrame()
    m = pd.concat([old, new]).drop_duplicates(["dblp_key", "tei_sha1"], keep="last")
    m.to_csv(VERD, index=False); print(len(m), "stored agent verdicts"); print(m.verdict.value_counts().to_string())


def sheet(n=60):
    v = pd.read_csv(VERD)
    prev = pd.read_csv(SHEET) if SHEET.exists() else pd.DataFrame(columns=["dblp_key"])
    v = v[~v.dblp_key.isin(prev.dblp_key)]
    # stratify by agent verdict so the human sees each kind, then fill randomly
    take = pd.concat([g.sample(min(len(g), max(8, n // 3)), random_state=SEED) for _, g in v.groupby("verdict")]).head(n)
    meta = pd.read_parquet("data/clean/dblp_papers.parquet").drop_duplicates("dblp_key").set_index("dblp_key")
    take = take.assign(title=take.dblp_key.map(meta.title), pdf=take.dblp_key.map(lambda k: "data/raw/pdf/" + k.replace("/", "_") + ".pdf"),
                       tei=take.dblp_key.map(lambda k: "data/raw/grobid/" + k.replace("/", "_") + ".tei.xml"), human_verdict="", human_note="")
    pd.concat([prev, take]).to_csv(SHEET, index=False); print(len(take), "papers added to", SHEET, "-> fill human_verdict with ok / partial / bad")


def score():
    s = pd.read_csv(SHEET).dropna(subset=["human_verdict"])
    s = s[s.human_verdict.astype(str).str.strip() != ""]
    s["h"] = s.human_verdict.str.strip().str.lower()
    agree = (s.h == s.verdict).mean(); coarse = ((s.h == "ok") == (s.verdict == "ok")).mean()
    print(len(s), "human-reviewed; exact agreement", round(agree, 3), "; ok-vs-not-ok agreement", round(coarse, 3))
    print(pd.crosstab(s.verdict, s.h).to_string())
    print("RULE: accept agent for the rest when n >= 50 and ok-vs-not-ok agreement >= 0.90 ->", "PASS" if len(s) >= 50 and coarse >= .9 else "NOT YET")


if __name__ == "__main__":
    c = sys.argv[1]
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else None
    {"auto": auto, "bundle": lambda: bundle(n or 300), "ingest": ingest, "sheet": lambda: sheet(n or 60), "score": score}[c]()
