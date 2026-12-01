"""Builds the report for 29.10: reports/PROJECT_REPORT.md (version 3) + the improvement-run sections -> 1st_run_of_improving/reports/Report_29.10.md and .html (same CSS as the earlier report, images embedded)."""
import base64, re
from pathlib import Path
import markdown

SRC = Path("reports/PROJECT_REPORT.md"); OUT = Path("1st_run_of_improving/reports")
s = SRC.read_text()


def sub(old, new, count=1):
    global s
    assert s.count(old) >= 1, "anchor not found: " + old[:70]
    s = s.replace(old, new, count)


sub("](../figures/", "](../../figures/", s.count("](../figures/"))
sub("Project report, version 3, 27 October 2026. Reproduce every number with `python src/clean.py` then `python src/analysis.py` (tables in `results/`, figures in `figures/`). Versions 1 and 2 are kept as `reports/PROJECT_REPORT_v1.md` and `reports/PROJECT_REPORT_v2.md`.",
    "Project report, version 4 (**Report for 29.10**), 29 October 2026. Reproduce the main numbers with `python src/clean.py` then `python src/analysis.py` (tables in `results/`, figures in `figures/`); the numbers added in this version come from `1st_run_of_improving/src/` (tables in `1st_run_of_improving/results/`, figures in `1st_run_of_improving/figures/`, full log in `1st_run_of_improving/notes/log.md`). Versions 1 to 3 are kept as `reports/PROJECT_REPORT_v1.md`, `reports/PROJECT_REPORT_v2.md` and `reports/PROJECT_REPORT.md`. The main analysis (Sections 1–5 except 5.2b and 5.8b) is unchanged from version 3.")

NEW_TOP = """## What changed since version 3 (improvement run of 28–29 October)

| Change | Result |
|---|---|
| **Breakpoints are now estimated, not chosen by eye** (Section 5.2b). Segmented regression on the yearly series with bootstrap confidence intervals. | NLP turns in **2014** (95% CI 2014–2016) and falls by 0.31 years per year afterwards. Databases turn in **2017** (CI 2016–2021) and afterwards are flat in mAoC (−0.02 per year, CI −0.06 to +0.05). |
| **Singh et al.'s 30-year cap shown next to our main rule** (Section 5.2b). | Databases 6.87 vs NLP 6.12 under the cap (7.97 vs 7.11 under our rule). The database peak year depends on the rule (2019 vs 2017); the NLP peak does not (2014). |
| **Inference that respects clustering** (Section 5.8b). Wild cluster bootstrap and pairs bootstrap, by year (36 clusters) and by venue and year (267 clusters). | The post-2020 mAoC decline (−0.39 years per decade) is **not established** (p = 0.28 and 0.56). The change of slope at 2020 and all venue and ML effects hold. The old-share decline after 2020 holds under year clusters (p = 0.03) but not under venue-year clusters (p = 0.11). |
| **Growth-normalised age** (Section 6.1b). A null model in which references follow the supply of work published each year. | Growth does not explain the NLP–database divergence: the per-work ageing rate is equal until about 2005, then reaches 0.129 in NLP (half-life 5.4 years) against 0.060 in databases (11.6 years) in 2021. |
| **Same-pipeline NLP rebuild started** (Section 6.4). 7,678 main-track Anthology papers (2000–2025) are processed with sources independent of Singh et al.'s data. | GROBID on open PDFs is finished and Semantic Scholar is 70% finished. Both reproduce the 2014 NLP peak and show the fall continuing to 2025 (mAoC 5.0). The OpenAlex part is waiting for its daily budget. |
| **Tooling facts learned.** OpenAlex's free plan allows $1 a day: 10,000 list calls but only 1,000 title searches. | The NLP lookups were changed to cheap list calls. Everything is backed up and logged. |

"""
sub("## What changed since version 2\n", NEW_TOP + "## What changed since version 2\n")

sub("This is the early part of a trend that has to be watched, not a collapse.",
    "This is the early part of a trend that has to be watched, not a collapse. The cluster-bootstrap tests added in this version (Section 5.8b) put the mAoC part of the post-2020 easing at p = 0.28 (clustered by year) and 0.56 (by venue and year), so it stays **preliminary**.")
sub("In 2021 the old-citation share is 31.5% in databases and 17.3% in NLP.",
    "In 2021 the old-citation share is 31.5% in databases and 17.3% in NLP. The estimated turning point is 2014 for NLP (CI 2014–2016) and 2017 for databases (CI 2016–2021). An NLP rebuild from open PDFs and live Semantic Scholar data reproduces the 2014 peak (8.3) and shows the fall continuing to 5.0 years in 2025 (Section 6.4).")
sub("Within a publication year the citation count is uncorrelated with mAoC (Spearman −0.06).",
    "Within a publication year the citation count is uncorrelated with mAoC (Spearman −0.06).\n9. **The divergence is not just literature growth.** After removing the growth of the literature, the per-work ageing rate of citations is the same in both fields until about 2005; in 2021 it is 0.129 in NLP and 0.060 in databases (Section 6.1b).")
sub("2023–25 values are preliminary because about 64% of those papers use a repaired list.",
    "2023–25 values are preliminary because about 64% of those papers use a repaired list. This version adds three checks: clustered bootstrap inference, a growth null model and an independent rebuild of the NLP series; the last one is not finished (Section 6.4).")

S52B = """### 5.2b Estimated breakpoints and the 30-year rule

Version 3 placed the slope changes at 2015 and 2020 by eye. They are now **estimated**: a piecewise-linear line with 0 to 3 breakpoints is fitted to the yearly means (weights = papers per year), the number of breakpoints is chosen by BIC, and 95% intervals come from 500 bootstrap resamples of the papers within each year (`1st_run_of_improving/src/e1_breakpoints.py`).

| Series | Metric | Last breakpoint (95% CI) | Slope after it, per year (95% CI) |
|---|---|---|---|
| Databases | mAoC | **2017** (2016–2021) | −0.016 (−0.061 to +0.053) |
| NLP (Singh et al. data) | mAoC | **2014** (2014–2016) | −0.311 (−0.384 to −0.295) |
| Databases | old share | 2018 (2016–2020) | −0.0043 (−0.0067 to −0.0016) |
| NLP | old share | 2015 (2014–2015) | −0.0212 (−0.0221 to −0.0187) |

For mAoC, BIC picks three breakpoints in both fields; the first two (databases 1997 and 2003, NLP 1996 and 2005) have wide intervals (the second database breakpoint spans 2002–2018) and are not interpreted. The reading is: NLP turns sharply in 2014; databases keep rising three years longer and then stay on a plateau in mAoC, while their old-citation share declines slowly (−0.4 points per year, an interval that excludes zero). **Caveats:** the bootstrap resamples papers inside years, so it does not include the uncertainty of choosing three breakpoints, and the NLP series ends in 2021 (seven years after the break).

**The 30-year rule.** Singh et al. drop references older than 30 years before averaging. Both rules side by side:

| Rule | Databases, mean per paper | NLP, mean per paper | Databases, peak (year) | NLP, peak (year) | Old share, DB / NLP |
|---|---:|---:|---|---|---|
| Ages up to 100 (this report) | 7.97 | 7.11 | 9.21 (2019) | 8.26 (2014) | 28.8% / 23.2% |
| Ages up to 30 (Singh et al.) | 6.87 | 6.12 | 7.66 (2017) | 7.07 (2014) | 26.0% / 21.0% |

The database peak year depends on the rule (2019 against 2017), the NLP peak does not. Under either rule the database series stays on a high plateau after its peak, while NLP falls.

![Figure 16](../figures/run1_overview.png)

*Figure 16. (a) Mean age of references under both rules. (b) Estimated last breakpoint with 95% interval and fitted line. (c) Per-work ageing rate after removing literature growth (Section 6.1b). (d) The post-2020 slope with its bootstrap interval (Section 5.8b).*

"""
sub("### 5.3 Q3 — Which old works are cited", S52B + "### 5.3 Q3 — Which old works are cited")

S58B = """### 5.8b Inference that respects clustering

The regression above uses errors clustered by year (36 clusters). Because papers of the same year and venue share topics and authors, the tests were repeated with a **wild cluster bootstrap-t** (Rademacher weights, null imposed, 1,999 resamples) and a **pairs cluster bootstrap**, clustering by year and by venue and year (267 clusters) (`1st_run_of_improving/src/e3_bootstrap.py`). Model M5 of Section 5.8:

| Quantity | Estimate | Analytic p (by year) | Wild-bootstrap p, by year | Wild-bootstrap p, by venue × year | 95% interval (pairs, by year) |
|---|---:|---:|---:|---:|---|
| mAoC slope after 2020, years per decade | −0.39 | 0.24 | 0.28 | 0.56 | −2.25 to +0.27 |
| mAoC change of slope at 2020 | −2.75 | <0.001 | 0.004 | 0.012 | −5.63 to −1.68 |
| Old share, slope after 2020, per decade | −0.050 | 0.004 | 0.028 | 0.105 | −0.148 to −0.019 |
| ML word in title, mAoC years | −1.84 | <0.001 | <0.001 | <0.001 | −2.07 to −1.34 |

Without the source terms (model M4) the post-2020 mAoC slope is −0.86 (wild p = 0.075 by year, 0.19 by venue and year). **Reading.** The turn around 2020 (the change of slope) is solid. A continuing *decline* after 2020 is not established for mAoC under any of the tests; for the old-citation share it is established when clustering by year but not when clustering by venue and year. The venue effects (TODS, ICDT, PODS +2.8 to +2.9 years; VLDB Journal +1.7; SIGMOD, EDBT, ICDE +0.4 to +0.7) and the ML effect hold under every method. **The post-2020 claim should therefore be written as preliminary.**

"""
sub("### 5.9 Subfields by title keyword", S58B + "### 5.9 Subfields by title keyword")

S61B = """### 6.1b Is the divergence just growth? Growth-normalised age

NLP's output grew faster than databases', and fast growth alone makes the average cited work younger. To check this, a **null model** was built: in each citing year a reference falls on age *a* with probability proportional to the number of works published *a* years earlier. The null was run with three measures of supply: all computer-science works (OpenAlex), all works, and the field's own output (DBLP counts of the eight venues; ACL papers in Singh et al.'s data, for cited years from 1990 on). For each citing year a Poisson model with the supply as exposure gives a **per-work ageing rate λ**: the yearly decay of the citation rate to a work after growth is removed (higher = older work is forgotten faster). Ages up to 30 are used; intervals are 95% paper bootstraps (`1st_run_of_improving/src/e4_growth_norm.py`). Supply here is all computer-science works.

| Year | Field | Observed mean age | Mean age under the null | Old share, observed / null | Ageing rate λ (95% CI) | Half-life (years) |
|---|---|---:|---:|---|---|---:|
| 2005 | Databases | 6.08 | 8.67 | 0.20 / 0.38 | 0.053 (0.047–0.060) | 13.0 |
| 2005 | NLP | 5.73 | 8.67 | 0.19 / 0.38 | 0.063 (0.059–0.067) | 11.0 |
| 2012 | Databases | 7.34 | 8.62 | 0.27 / 0.36 | 0.025 (0.020–0.029) | 27.8 |
| 2012 | NLP | 6.86 | 8.62 | 0.25 / 0.36 | 0.036 (0.033–0.038) | 19.4 |
| 2014 | Databases | 7.34 | 8.85 | 0.28 / 0.37 | 0.030 (0.026–0.034) | 23.1 |
| 2014 | NLP | 7.06 | 8.85 | 0.28 / 0.37 | 0.037 (0.035–0.038) | 18.9 |
| 2021 | Databases | 7.42 | 10.35 | 0.28 / 0.48 | 0.060 (0.056–0.064) | 11.6 |
| 2021 | NLP | 5.19 | 10.35 | 0.15 / 0.48 | 0.129 (0.126–0.131) | 5.4 |
| 2025 | Databases | 7.16 | 10.82 | 0.26 / 0.52 | 0.068 (0.065–0.072) | 10.2 |

**Reading.** (1) Authors in both fields cite younger work than the supply alone would predict, in every year. (2) Growth does not explain the divergence: the two fields have about the same ageing rate until 2005, both slow down until 2012–14, and then NLP's rate rises to 0.129 in 2021 (half-life 5.4 years) against 0.060 in databases (11.6 years). The same ordering holds with the other two supply measures; with the field's own output the ratio of observed to expected old share in 2021 is 0.35 in NLP and 0.55 in databases. (3) Databases are not unchanged after adjustment: their rate also rises from 0.025 (2012) to 0.068 (2025), a weaker version of NLP's pattern. Part of this may come from the fast growth of recent computer-science output in OpenAlex, which raises the null's share of young work. **Caveats:** computer-science supply is not specific to either field; the own-field version covers only citing years from 2005 and ages up to 15; 2023–25 supply counts may still be rising.

"""
sub("### 6.2 N3 — After 2022", S61B + "### 6.2 N3 — After 2022")

S64 = """### 6.4 N5 — Same-pipeline NLP rebuild (in progress)

**Why.** The database series comes from OpenAlex, GROBID and Crossref, the NLP series from Singh et al.'s 2022 Semantic Scholar pull, so the comparison mixes pipelines and the NLP data stop in 2021. All ACL Anthology PDFs are open, so NLP can be rebuilt with sources independent of Singh et al.

**Design.** Frame: 35,075 main-track Anthology papers 1990–2025 (ACL, EMNLP, NAACL, EACL, COLING, TACL, CL; main track defined from the Anthology id, `1st_run_of_improving/src/nlp_frame.py`). Sample: up to 300 per year for 2000–2025, 7,678 papers, in a fixed shuffled order. Rules are the same as for databases (reference with a year, age 0–100, duplicates by title and year counted once, at least 5 references).

| Source | Status | Papers with a usable list |
|---|---|---|
| GROBID on the open PDF | finished: 7,663 PDFs, median 25 references, 95.8% of references with a parsed year | 7,358 |
| Semantic Scholar, live 2026, by Anthology id | 54 of 77 batches (rate-limited) | 3,605 of 4,933 found |
| Singh et al. 2022 Semantic Scholar lists, same papers (title and year match, to 2021) | available | 4,820 |
| OpenAlex (+ the database repair rule, and a union of sources) | **not finished**: the free daily budget ran out | pending |

**Yearly mean age of references (ages up to 100).** A dash means fewer than 30 usable papers (Semantic Scholar has almost no lists for ACL papers of 2010 and none yet for 2025).

| Year | GROBID | Semantic Scholar, live | Singh et al. 2022 lists | Databases (full set) |
|---|---:|---:|---:|---:|
| 2000 | 7.25 | 6.88 | 6.78 | 6.19 |
| 2005 | 6.69 | 6.41 | 6.40 | 6.27 |
| 2010 | 7.45 | – | 7.39 | 7.41 |
| 2014 | **8.30** | 8.21 | 7.79 | 8.41 |
| 2016 | 7.80 | 7.69 | 7.57 | 8.95 |
| 2018 | 6.64 | 6.75 | 6.42 | 9.16 |
| 2020 | 6.17 | 6.08 | 5.90 | 9.20 |
| 2021 | 5.75 | 5.83 | 5.82 | 8.89 |
| 2022 | 6.01 | 6.07 | – | 9.10 |
| 2023 | 5.93 | 6.24 | – | 9.11 |
| 2024 | 5.26 | 5.59 | – | 9.10 |
| 2025 | **5.02** | – | – | 8.97 |

![Figure 17](../figures/nlp_interim.png)

*Figure 17. NLP mean age of references from three independent sources against the database series.*

**Results so far.** (1) The two new sources agree with each other: on 3,389 papers present in both, GROBID minus Semantic Scholar is +0.006 ± 0.033 years (correlation 0.95). Singh et al.'s 2022 lists give slightly lower ages than both (0.12–0.14 years, correlation 0.92–0.96). (2) The NLP peak in 2014 is reproduced from independent sources (8.30 and 8.21; Singh et al. 8.26). (3) The fall continues to 2025: GROBID gives 5.0 years in 2025 and an old-citation share that drops from 30% (2014) to 11% (2025), while databases stay at about 9. **What is not yet established:** the OpenAlex-plus-repair variant that mirrors the database pipeline, the union of sources, and the final symmetric comparison. Database papers have not been put through GROBID where PDFs are open. Until then, "the pipelines are symmetric" cannot be claimed; the evidence so far is that the NLP result does not depend on Singh et al.'s data source. **Caveats:** a sample of about 300 papers per year, not the full set; GROBID year parsing has not been audited; the Semantic Scholar run is 70% complete.

"""
sub("\n---\n\n## 7. Robustness and what could change the conclusions", "\n" + S64 + "---\n\n## 7. Robustness and what could change the conclusions")

sub("| Autocorrelated yearly series | Trend p-values are descriptive | Report effect sizes |",
    "| Autocorrelated yearly series | Trend p-values are descriptive | Report effect sizes |\n| Clustering of papers within years and venue-years | Wild and pairs cluster bootstrap (Section 5.8b): the post-2020 mAoC slope has p = 0.28 and 0.56; venue and ML effects unchanged | Post-2020 claim stays preliminary |\n| Breakpoints chosen by eye | Estimated breakpoints with bootstrap intervals (Section 5.2b): NLP 2014 (2014–2016), databases 2017 (2016–2021) | Handled; interval ignores the choice of three breakpoints |\n| NLP grew faster, so it must cite younger work | Growth null model (Section 6.1b): ageing rates equal until 2005, then 0.129 against 0.060 in 2021 | Not just growth |\n| Different pipelines for the two fields | NLP rebuilt from GROBID and live Semantic Scholar (Section 6.4): same 2014 peak, fall continues to 2025 | Partly answered; OpenAlex variant pending |")

lim = re.search(r"10\. \*\*Statistics treat papers as independent\*\*[^\n]*", s)
assert lim
s = s.replace(lim.group(0), lim.group(0) + "\n11. **Bootstrap intervals for breakpoints** resample papers within years and do not include the uncertainty from choosing the number of breakpoints; the NLP series has only seven years after its break.\n12. **The growth null uses computer-science output** as supply (own-field supply only for citing years from 2005, ages up to 15); recent supply counts may still be rising.\n13. **The NLP rebuild is partial.** A sample of about 300 papers per year; the Semantic Scholar run is 70% complete; the OpenAlex variant is not finished because the free daily budget ($1: 10,000 list calls or 1,000 title searches) was used up; GROBID year parsing is not audited. The database papers have not been re-run through GROBID.", 1)
sub("4. **NLP comparison data end in 2021** and use another pipeline.", "4. **NLP comparison data end in 2021** (Singh et al.) and use another pipeline; the rebuild in Section 6.4 extends the NLP series to 2025 on a sample.")

NEXT = """## 9. Next steps

1. **Finish the NLP rebuild** (Section 6.4): the OpenAlex step resumes after the daily budget resets (`1st_run_of_improving/src/nlp_oa_daily.sh`), the Semantic Scholar step is retried by `nlp_s2_loop.sh`; then run `python 1st_run_of_improving/src/nlp_analyze.py` for the repair-rule and union variants. If the divergence weakens in the same-pipeline version, the story changes, so this comes first.
2. **Union-list sensitivity for databases**: OpenAlex ∪ Crossref ∪ GROBID, deduplicated with the entity-resolution map, so the source choice drops out.
3. **Stratified validation sample** of 150–200 papers by venue, era and source, to put confidence intervals on the source bias (the 2023–25 repaired lists matter most).
4. **Data statement** for GROBID-derived tables (release derived reference tuples and identifiers only; check the terms of the hosts).
5. Run `python src/grobid_datacite.py --workers 1` again in a few days until the ~775 EDBT PDFs are processed; then re-run `clean.py`, `audit_checks.py`, `entity_resolution.py` and `analysis.py`.
6. Replace the title-keyword ML flag by a classifier or by OpenAlex topic labels (N4 and the subfield curves).
7. Add roman-numeral and "vol" tokens to the fuzzy rule so that volume I and II of a book are never merged; consider a DOI lookup through Crossref for the 12% of old references without title.
8. Check the data section of Singh et al.'s paper against their released files, and verify the author list in the reference below.
9. Write the paper for ISSI 2027 (deadline 15 January 2027) or *Quantitative Science Studies* / *Scientometrics*; Sections 1–7 map to Introduction, Data, Methods and Results, Appendices A and B to a supplement.

---

"""
m = re.search(r"## 9\. Next steps.*?(?=## Appendix A)", s, re.S); assert m
s = s.replace(m.group(0), NEXT, 1)

sub("and fixed #12 (duplicate choice), #14 (identical lists) and #18 (PACMMOD).",
    "and fixed #12 (duplicate choice), #14 (identical lists) and #18 (PACMMOD). The improvement run added #27–31 (an API key printed in an error trace, singular bootstrap resamples, Singh's `acl` field being a boolean, the OpenAlex daily budget, a DOI prefix); see section F of `notes/BUGS_AND_CHECKS.md` and `1st_run_of_improving/notes/log.md`.")
sub("| NLP data | `external/CitationalAmnesia/` (Singh et al.'s release) |",
    "| NLP data | `external/CitationalAmnesia/` (Singh et al.'s release) |\n| Improvement run (this version) | `1st_run_of_improving/`: `src/e1_breakpoints.py`, `e2_cap30.py`, `e3_bootstrap.py`, `e4_growth_norm.py`, `nlp_frame.py`, `nlp_oa.py`, `nlp_grobid.py`, `nlp_s2.py`, `nlp_interim.py`, `nlp_analyze.py`, `build_report.py` |\n| Improvement run results | `1st_run_of_improving/results/*.csv`, `figures/run1_overview.png`, `figures/nlp_interim.png`, `README.md`, `notes/log.md`, `backup/` |")

OUT.mkdir(exist_ok=True)
(OUT / "Report_29.10.md").write_text(s)
CSS = "body{font:15px/1.55 system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 16px;color:#222}table{border-collapse:collapse;margin:1rem 0;font-size:13px}td,th{border:1px solid #ccc;padding:4px 8px}th{background:#f2f2f2}img{max-width:100%}code{background:#f4f4f4;padding:0 3px}h1{font-size:1.6rem}"
body = markdown.markdown(s, extensions=["tables", "toc", "fenced_code"])


def emb(m):
    p = (OUT / m.group(1)).resolve()
    return 'src="data:image/png;base64,' + base64.b64encode(p.read_bytes()).decode() + '"' if p.exists() else m.group(0)


body = re.sub(r'src="(\.\./[^"]+\.png)"', emb, body)
(OUT / "Report_29.10.html").write_text(f'<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Citational Amnesia in Database Research (Report for 29.10)</title><style>{CSS}</style>{body}')
print("md", len(s), "html", len(body))
