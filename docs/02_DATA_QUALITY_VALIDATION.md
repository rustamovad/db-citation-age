# 2. Data quality: coverage, completeness, correctness (and bias)

Written 2026-11-30. Scripts: `code/s04a_validation_sample.py` (sample + retrieval), `s04b_pdf_audit.py` (PDF comparison), `s04c_completeness_bias.py` (whole-dataset evidence), `s04d_human_audit_sheet.py` (human protocol + scorer), `pdfrefs.py` (independent reference extractor). Tables are in `outputs/validation/`.

**Bottom line.** (1) *Coverage* is high where it matters (99.1% of papers with ≥5 pages) and weak in three cells (CIDR 2010–19, SIGMOD 1990–2009, ICDE 2000–09), all explained by short items. (2) *Completeness*: against PDFs, our lists recover about **88%** of the references of a typical paper whose PDF can be segmented (median paper 90%; GROBID lists 99%, OpenAlex 85%, Crossref 88%, agent-collected 78%; theory venues and journals 82% vs systems venues 90%). (3) *Correctness*: the cited year equals the year printed in the PDF for **88.5%** of title-matched references (GROBID 99%, Crossref 94%, OpenAlex 83%), with a small tilt toward *earlier* years in OpenAlex/Crossref lists (−0.15 and −0.38 years). (4) *Bias*: the evidence does **not** show a systematic bias of large size in either direction; where lists are short the missing references are on average older (PDF audit: +1.7 years, 95% interval 0.0 to 3.6; share of old among missing 36% vs 31%), but the whole-dataset comparison against Semantic Scholar counts shows no consistent direction (short lists −0.2 years, interval ±0.35). **The audit is blind in the 1990s** (1 paper), because the PDFs are scans; this is the period and the stratum (theory, older work) on which the central claim rests, so the human audit (§6) is needed there.

## 1. Definitions used (to put in the paper)

| Aspect | Question | Unit | Measured by |
|---|---|---|---|
| **Coverage** | How many of the target papers are in the dataset? | paper | in dataset / DBLP main-track papers, overall and by venue × period; for papers with ≥5 pages (DBLP page counts); absent papers classified by reason |
| **Completeness** | How many of the references printed in a paper do we hold? | reference | recall = matched references / references in the PDF reference list; (proxy) length of our list relative to Semantic Scholar's reference count |
| **Correctness** | Are the held references real and their metadata right? | reference | share of our references found in the PDF (support); cited year equal to the year printed in the PDF; venue agreement with DBLP/Crossref |
| **Bias** | Do the gaps change the quantities we report (age)? | paper / group | age of missing vs held references; paper-level difference in mean age (ours − PDF); mean age of complete vs short lists within venue × year |

## 2. Coverage (all 23,832 DBLP main-track papers; `s02`, `s04c`)

| | Result |
|---|---|
| Overall | 21,781 of 23,832 = **91.4%**; papers with ≥5 pages (DBLP): 17,525 of 17,692 = **99.1%** |
| Period | 1990–99 85.5% · 2000–09 85.9% · 2010–19 93.0% · 2020–25 96.1% |
| Venue | PODS 97.1 · ICDT 96.5 · TODS 96.1 · EDBT 95.5 · VLDB Journal 95.0 · VLDB 93.3 · ICDE 89.8 · SIGMOD 87.5 · CIDR 77.3 |
| Weak cells (`coverage_missing_by_venue_period.csv`) | CIDR 2010–19 64.5%, SIGMOD 1990–99 70.9% and 2000–09 78.1%, ICDE 2000–09 81.9%, CIDR 2000–09 92.1% |
| Why papers are absent (2,051) | 92.3% are ≤4 pages, keynotes/panels/tutorials/demos or have no page data; **167 absent papers have ≥5 pages** (157 of them are not explained by short/special/no-page; the Data section says "157 full-length papers", the number of absent ≥5-page papers is 167). Of the 2,051: 1,108 had a list but fewer than 5 dated references, 943 no list in any source. |
| Where the 167 are | VLDB 57 (27 in 1990–99, 19 in 2000–09), SIGMOD 50 (23 in 2020–25), ICDE 35 |
| Bias from absent papers | not measurable directly (their lists are unknown). Sensitivity already in the project: restricting to complete lists changes group means by ≤0.4 years and does not change the theory–systems gap (`e35`). Absent papers are short items, which have short lists anyway. |

*Limit:* page counts come from DBLP and are missing for CIDR, so "papers with ≥5 pages" is a proxy.

## 3. Completeness and correctness against the PDFs

### 3.1 Why the earlier checks could not answer the question
The existing LLM pre-screen (`2nd_run_of_improving/prescreen`, 299 papers) drew its sample from PDFs stored locally. **All local PDFs belong to open-access venues** (VLDB/PVLDB, EDBT, ICDT, CIDR, VLDB Journal); **none** to SIGMOD, ICDE, PODS or TODS, and none to the 2,562 Crossref-sourced papers. So the theory side of the headline comparison (PODS, TODS) and every Crossref list had never been compared with a PDF (only 2 PODS, 1 TODS in the 16-paper hand check).

### 3.2 New design (`s04a`)
* Frame: all 21,781 papers. Strata: source × community (systems incl. CIDR / theory+journals) × period.
* Sub-frame A: PDF already stored (5,222 papers). Sub-frame B: papers without a stored PDF for which OpenAlex lists a freely available PDF (repository, arXiv, open-access publisher copy), probed for 2,388 papers drawn per stratum (≤160). Free copies exist for 0–95% of papers depending on the cell (`frame_availability.csv`: PODS 2020–25 91%, TODS 1990–99 95%, SIGMOD 2020–25 62%, ICDE 2000–09 4%, VLDB Journal 1990–99 0%). **Sub-frame B is therefore a sample of "papers with a free copy" (typically author versions), not of all papers.**
* Draw: ≤14 per stratum (A), ≤12 (B), seed 20261130 → 311 papers with a PDF (79 + 68 usable below, plus 164 whose text layer could not be segmented).
* Retrieval: one request per 2 s per host, descriptive user-agent without contact data, host skipped after a 403/429 (108 PDFs retrieved; 89 skipped because the host had answered 403/429; 20 not a PDF or a network error). PDFs are kept in `outputs/validation/pdfs_fetched/` and are **not** to be redistributed.

### 3.3 Method (`s04b`, `pdfrefs.py`)
1. Independent extractor: `pdftotext`, last "References/Bibliography" heading, segmentation by `[n]` markers (numbered lists), dotted numbers, bracket keys, or author-initial fallback; the year of an entry counts only if exactly one year 1900…citing year+1 remains after removing DOIs, URLs, arXiv ids and page ranges.
2. **Calibration** against the 245 papers of the LLM pre-screen with a count (`extractor_calibration_summary.json`): exact count in 63% (69% for numbered lists), within 10% in 69% (74%), correlation 0.91; the extractor **under-counts** in 35% of papers and over-counts in 2%, and finds no entries in 14% (scans, font-garbled text layers, e.g. VLDB 1990s). Hence recall estimates below are, if anything, optimistic, and only papers with a numbered list of ≥8 entries are analysed ("reliable": **147 papers**, 79 from A and 68 from B).
3. Recall by **year multiset** (works even when our list has no titles, 73% of Crossref rows): Σ_y min(#PDF entries with year y, #our references with year y) / #PDF entries with a unique year. Entries of the PDF in excess of ours, per year, are the probable **missing** references; ours in excess are probable extra references (inflated by PDF entries without a unique year, so **not interpreted**).
4. Correctness: our titles (≥15 characters) located in the reference text with `rapidfuzz.partial_ratio ≥ 88` (support share); for titled references matched to a PDF entry, year agreement and signed error (ours − PDF).
5. Bias: ages of missing vs held references; paper-level mean-age difference ours − PDF.

### 3.4 Results (reliable set, n = 147; all tables in `outputs/validation/pdf_audit_*.csv`)

**Completeness** (recall by year multiset; mean over papers [95% bootstrap interval]; "≥90%" = share of papers with recall ≥0.9)

| Stratum | Papers | Recall | ≥90% |
|---|---|---|---|
| All | 147 | 0.884 [0.863, 0.903] | 52% |
| GROBID lists | 37 | 0.989 [0.981, 0.996] | 97% |
| Crossref | 22 | 0.878 [0.819, 0.930] | 64% |
| OpenAlex | 66 | 0.852 [0.826, 0.875] | 32% |
| Semantic Scholar | 13 | 0.819 [0.769, 0.869] | 23% |
| Agent-collected | 9 | 0.784 [0.645, 0.901] | 22% |
| Systems venues (incl. CIDR) | 110 | 0.895 [0.873, 0.914] | 56% |
| **Theory venues and journals** | **30** | **0.824 [0.774, 0.875]** | **33%** |
| 2000–09 / 2010–19 / 2020–25 | 28 / 61 / 57 | 0.883 / 0.913 / 0.851 | |
| Local PDF (A) / free copy (B) | 79 / 68 | 0.919 / 0.843 | |

(GROBID lists agree with the independent extractor at 99%, which also says the extractor is sound on clean text layers.) By venue: PODS 0.79 (14), TODS 0.76 (6), ICDE 0.75 (3), SIGMOD 0.90 (16), VLDB 0.91 (68), EDBT 0.88 (23). The earlier LLM pre-screen (`completeness_prescreen_by_source_era.csv`, 245 papers with a verdict) gives the same order: pooled recall GROBID 0.86–0.94, OpenAlex 0.84–0.88, agent-collected 0.81–0.95.
Whole-dataset proxy (`completeness_s2_ratio_by_stratum.csv`, 17,524 papers with a Semantic Scholar count ≥10): median ratio ours/S2 1.00; share below 0.8: OpenAlex 14.0%, Crossref 6.8%, GROBID 3.9%; by community theory+journals 16.9% vs systems 10.9% (PODS 22.8%); by period 22.1% (1990s), 12.5%, 12.3%, 8.5% (2020s).

**Correctness**

| | Titled references with a PDF counterpart | Year equal | Mean abs. error (years) | Mean signed error (ours − PDF) |
|---|---|---|---|---|
| All | 3,371 | **88.5%** | 0.52 | −0.12 |
| GROBID | 1,000 | 99.1% | 0.07 | −0.02 |
| Crossref | 151 | 94.0% | 0.57 | **−0.38** |
| OpenAlex | 1,790 | 82.7% | 0.78 | **−0.15** |
| Semantic Scholar | 341 | 84.8% | 0.51 | −0.16 |
| Agent-collected | 89 | 92.1% | 0.25 | +0.07 |

Support (our titled references found in the PDF text): 92.7% overall (GROBID 96.1%, OpenAlex 94.9%, Crossref 87.8%, S2 79.0%); the pre-screen found 0–9% spurious entries (OpenAlex 3–5%, GROBID ≤3%). **Two earlier figures disagree with the new year check**: the paper reports 92.5% exact years (200-reference sample against Crossref/OpenAlex records, `e44`) and 11.3% wrong years in the 16-paper hand check; the pre-screen (PDF text) found 12.6% (2010–19) and 16.2% (2020–25) wrong years among checked OpenAlex references; the new audit gives 17.3% for OpenAlex. The independent-record check (e44) compares OpenAlex to *another database*; the PDF-based checks compare it to the printed year — the paper should quote the PDF-based figure and say which year is meant (printed year vs record year: arXiv/online-first vs proceedings year).

**Bias** (`pdf_audit_age_of_missing.csv`, `pdf_audit_bias_summary.json`)

| | Mean age | Old share (≥10 y) | Recent share (≤2 y) |
|---|---|---|---|
| Missing references (n = 544) | 10.5 | 36.4% | 31.2% |
| References we hold (5,226) | 8.9 | 30.6% | 23.8% |
| Difference | **+1.65 y [0.01, 3.58]** | **+5.8 pts [0.1, 11.6]** | |

Paper-clustered bootstrap, 2,000 draws. By period of the citing paper: missing references are *younger* than held in 2000–09 (6.2 vs 7.6 y; n = 67), *much older* in 2010–19 (12.9 vs 8.8; n = 175) and slightly older in 2020–25 (10.1 vs 9.3; n = 302): **no stable direction across periods**. At paper level (ours − PDF mean age): overall +0.04 y [−0.22, 0.27]; systems +0.13 (n = 110), theory+journals **−0.50 [−1.37, 0.23]** (n = 30; PODS −1.53 with n = 14), i.e. where our lists are shorter than the PDF's the *true* theory venues would be even older. Whole-dataset check (`completeness_bias_short_lists_fe.csv`; papers with S2 count; venue×year fixed effects, cell-clustered SE): papers whose list is <0.6 of S2's count are **0.18 y younger** than complete ones (SE 0.18; 1990–99 −0.58 (0.26); 2010–19 −0.50 (0.27); 2020–25 +0.60 (0.53)); share old −1.0 pts (SE 1.0). **Conclusion on bias:** missing references are not systematically old or young; any bias is below ±0.5 years on mean age for the strata with data, smaller than the effects reported (theory–systems gap 5.4 years; post-2020 slope −0.35 per decade is *not* robust to this magnitude, which the paper already says). The one place where the direction could matter for the headline is the **repair stage** (§3 of the pipeline document): without it the 2025 mean age is 0.6 years older.

## 4. What the validation cannot say (limits to state in the paper)
1. **1990–99 is essentially unaudited by PDF** (1 reliable paper): old VLDB/CIDR PDFs are scans or font-garbled (of the 203 papers with a local PDF, 64 yield no reference entries and only 79 a numbered list); OCR is not installed here (the agent lists were OCR'd in a browser). The 1990–99 period is also where the S2 proxy shows the highest shortfall (22% of lists <0.8).
2. Sub-frame B covers papers with a free copy, usually author versions; reference lists of author versions can differ from the camera-ready.
3. The extractor under-counts in a third of papers; recall is an upper-ish bound; the year-multiset recall treats a wrong year as a miss plus an extra, so it understates recall when years are wrong (it is a lower bound on exact matching and an upper bound on count recall).
4. n = 147 gives wide intervals for the theory venues (30 papers) and for any period×source cell.
5. The LLM steps are validated in their own samples (pipeline document §6); the 300 human labels used for the topic labeller are not on disk.

## 5. Mapping of this document to the paper (suggested)
Main text (Data section, ~10 lines): the three-aspect definition; coverage 91.4% / 99.1%; PDF audit "recall 88% (n=147; 82% for theory venues and journals), year agreement 88.5%, no systematic age bias, interval ±0.5 y"; pointer to the audit table. Appendix: Tables of §3.4, the extractor calibration, limits §4.

## 6. Human audit (to complete the validation)
`outputs/validation/human_audit_sheet.csv` (72 papers: 3 blocks × 4 periods × 6; 54 PDFs already local, 18 free copies located; the 1990–99 and theory strata are over-represented on purpose), `our_lists/` (one CSV per paper), `HUMAN_AUDIT_INSTRUCTIONS.md`. Two people should double-code ≥12 papers. After filling: `python code/s04d_human_audit_sheet.py --score outputs/validation/human_audit_sheet_filled.csv` prints recall, spurious share, wrong-year share and the age of the missing references. The previous review sheet (`prescreen/human_review_sheet_v2.csv`, 109 rows, all human columns empty) was never completed; the Appendix text "a person reviewed 28" refers to an earlier round.
