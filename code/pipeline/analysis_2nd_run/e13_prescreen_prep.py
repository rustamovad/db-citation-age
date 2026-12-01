"""E13: sample papers for the LLM pre-screen of reference extraction and write one input file per paper.
Frame: main-track usable papers whose PDF is stored locally (GROBID 4,203; OpenAlex 932; supplementary 87). Stratified by source and era, seed 13.
Input file = reference-section text from the PDF (pdftotext) + our numbered reference list (title, year) as used in the analysis.
Papers from Crossref (2,562) and most OpenAlex papers (13,721) have no local PDF: not in this frame (stated in the paper)."""
import os, re, subprocess, sys
import numpy as np, pandas as pd
sys.path.insert(0, "2nd_run_of_improving/src"); import common as c
rng = np.random.default_rng(13)
P, C = c.load_db()
P["fn"] = P.dblp_key.str.replace("/", "_") + ".pdf"
have = set(os.listdir("data/raw/pdf")); P = P[P.fn.isin(have)].copy()
P["era"] = pd.cut(P.year, [1989, 1999, 2009, 2019, 2025], labels=["1990-99", "2000-09", "2010-19", "2020-25"])
quota = {"grobid": 150, "oa": 120, "agent3": 30}
parts = []
for src, q in quota.items():
    d = P[P.source == src]; k = d.groupby("era", observed=True).size(); share = (k / k.sum() * q).round().astype(int).clip(lower=1)
    for era, m in share.items():
        g = d[d.era == era]; parts.append(g.sample(min(m, len(g)), random_state=int(rng.integers(1e6))))
S = pd.concat(parts)
print(S.groupby(["source", "era"], observed=True).size().unstack())
HEAD = re.compile(r"^\s*(\d+\.?\s*)?(references|bibliography|literature cited|references and notes)\s*$", re.I | re.M)
rows = []
for r in S.itertuples():
    txt = subprocess.run(["pdftotext", "-nopgbrk", "data/raw/pdf/" + r.fn, "-"], capture_output=True, text=True, timeout=120).stdout
    hs = list(HEAD.finditer(txt)); found = bool(hs)
    ref = txt[hs[-1].end():] if found else txt[-20000:]
    ref = re.sub(r"[ \t]+", " ", ref)[:24000]
    refs = C[C.citing_pid == r.pid].sort_values("cited_id")
    lines = [f"[{i + 1}] year={int(y) if y == y else 'NA'} | {t if isinstance(t, str) else '(no title)'}" for i, (t, y) in enumerate(zip(refs.cited_title, refs.cited_year))]
    key = r.pid.replace("/", "_")
    open(f"2nd_run_of_improving/prescreen/inputs/{key}.txt", "w").write(f"PAPER: {r.title} ({r.venue} {r.year}) source={r.source}\nREFERENCE SECTION FOUND BY HEADING: {found}\n\n=== PDF REFERENCE TEXT ===\n{ref}\n\n=== OUR EXTRACTED REFERENCES ({len(lines)}) ===\n" + "\n".join(lines) + "\n")
    rows.append(dict(key=key, pid=r.pid, title=r.title, venue=r.venue, year=r.year, source=r.source, era=r.era, our_n=len(lines), ref_section_found=found, ref_chars=len(ref)))
M = pd.DataFrame(rows); M.to_csv("2nd_run_of_improving/prescreen/sample.csv", index=False)
print(len(M), "papers; heading found", M.ref_section_found.mean().round(3), "median ref chars", M.ref_chars.median())
