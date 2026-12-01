# 1. Data construction pipeline (draft for the Data section and the dataset paper)

Status: written 2026-11-30 from the project code and from numbers **recomputed from the final tables** (`code/s01_pipeline_stages.py`, `s01b_repair_effect.py`, `s02_dataset_summary.py`). Figure: `outputs/pipeline/fig_pipeline.pdf` (PNG beside it). Every count below is produced by a script; nothing is typed in except where marked *(from earlier result file)*.

Reproducibility check done for this document: re-running the project's own merge and cleaning code (`src/clean.py`, unchanged, in memory only) on the stored source tables gives **exactly** the stored `papers.parquet` (24,902 papers, same set, 100% same source per paper) and `citations.parquet` (752,719 rows). So stages 1–3 are deterministic given the source tables; what is *not* deterministic is re-collecting the source tables from the web (APIs change), see §8.

## 0. One-paragraph summary (usable as the opening of the Data section)

We start from the DBLP XML dump and keep the 23,832 main-track papers of nine venues (1990–2025). For each paper we collect a reference list from the first of up to five sources that yields one (OpenAlex, Semantic Scholar, GROBID on open-access PDFs, Crossref, and lists read from publisher pages by a browser agent), replace an OpenAlex list by a GROBID or Crossref list when it holds less than 80% of the references the other source found, and clean the rows (duplicates, missing or implausible years, fewer than five dated references). This leaves 21,781 papers (91.4% of the DBLP main-track papers; 99.1% of those with at least five pages) and 686,072 reference rows. We then recover the publication venue of cited works from OpenAlex records, DOIs, a local DBLP copy, reference strings and, for the remainder, language-model identification from title or string, raising the share of rows with a known venue from 71.0% to 95.1% (68.4% to 98.9% for old references); we link old cited works across sources (102,829 records → 64,167 works) and label where old references point.

## 1. Stage 1 — Papers (DBLP)

| Item | Value | Where |
|---|---|---|
| Input | `data/raw/dblp.xml.gz` (DBLP dump), key prefixes of the nine venues (table in `src/dblp_papers.py`) | `src/dblp_papers.py` |
| Records of the nine venues, 1990–2025 | 27,500 | |
| Track | main 23,832; workshop 3,369; companion 299 | `src/tracks.py`: the DBLP proceedings key (`booktitle`) decides: ICDE, SIGMOD Conference, EDBT, VLDB, PODS, ICDT, CIDR = main; "…Companion" = companion; any other proceedings filed under the same key prefix (ICDE Workshops, PhD@VLDB, …) = workshop; journals, PVLDB and PACMMOD are main |
| PACMMOD | 96 PODS papers inside the PACMMOD journal are relabelled PODS (volumes 2–4, issues listed in `src/pacmmod_split.py`) | |
| Title filter | records whose title contains *proceedings, keynote, panel, tutorial, front matter, editorial* are dropped at parse time (substring match; 345 items, 2–4 of them real papers, known and left, see `notes/BUGS_AND_CHECKS.md` #11) | |
| De-duplication | same DOI, else same normalised title + year: 58 records removed; ties are broken deterministically (has a list, journal version, has DOI, smaller key) | `src/clean.py` rule 1 |
| Used in the study | main track only (workshop/companion kept out of every number; Appendix B of the earlier paper) | |

## 2. Stage 2 — Reference lists, sources and their order

No source holds every list. **Order of precedence in code** (`PRIORITY` in `src/clean.py`): agent-collected → OpenAlex → (OpenAlex title search, built but not used) → GROBID → Crossref → Semantic Scholar. *The paper text lists the order of collection (OpenAlex, S2, GROBID, Crossref, agents); the order of precedence in code differs for S2 and agents. In practice the difference is immaterial because agent lists exist only for papers that had no usable list and S2 lists exist only for papers that had nothing else; the text should say "in order of precedence".*

| # | Source | How it is queried | Papers with ≥1 list (main track) | Final lists from it |
|---|---|---|---|---|
| 1 | OpenAlex | citing papers by DOI, batches of 100 (`src/oa_fetch.py`); cited works by OpenAlex id (100 per call); 14,042 ids lost in a batch call re-fetched one by one (`oa_refetch.py`, 7,534 found); papers without DOI: title search built but too expensive, skipped | 19,974 | 14,653 papers (67.3%), 424,774 rows (61.9%) |
| 2 | Semantic Scholar | title match for papers OpenAlex did not cover (`src/s2_title_fallback.py`); S2 returns a list for only 7.6% of the matched papers (publisher-elided references) | 301 | 157 papers (0.7%), 5,068 rows (0.7%) |
| 3 | GROBID | local service on 6,752 open-access PDFs (VLDB/PVLDB, EDBT, ICDT, CIDR, VLDB Journal); download ≥2 s per host, honest user-agent; `processReferences`; text-layer fallback when GROBID returns nothing (`grobid_textfallback.py`); EDBT/ICDT DataCite DOIs resolved to PDF URLs (`grobid_datacite.py`) | 5,410 | 4,203 papers (19.3%), 148,332 rows (21.6%) |
| 4 | Crossref | publisher-deposited lists by DOI (`src/crossref_fetch.py`), run for non-VLDB papers 2015+ and for non-VLDB papers before 2015; cited years of DOI-only rows resolved through OpenAlex (`works?filter=doi:`) | 13,949 | 2,562 papers (11.8%), 105,079 rows (15.3%) |
| 5 | Browser agent (LLM) | for papers still without a usable list: PDF text layers or OCR on vldb.org / cidrdb.org, ACM DL and IEEE Xplore reference pages, Crossref, OpenCitations; 6–14 s between requests; deliverables ingested by `1st_run_of_improving/src/build_agent3.py` | 212 | 206 papers (0.9%), 2,819 rows (0.4%) |

Cumulative effect of adding the sources in this order (papers with at least one list, of 23,832): OpenAlex 19,974 (83.8%) → +S2 20,275 (85.1%) → +GROBID 22,745 (95.4%) → +Crossref 22,795 (95.6%) → +agents 22,889 (96.0%) (`outputs/pipeline/cumulative_coverage_by_source_order.csv`). After the ≥5-dated-references rule 21,781 remain.

## 3. Stage 3 — Incomplete or conflicting lists: detection and reconciliation

**One list per paper.** The final table keeps exactly one source per paper (no merging of lists), so no reference is double-counted across sources (`audit_duplicates.py`: 0 repeated cited ids in a paper in the final tables).

| Problem | Detection | Reconciliation | Size in the final dataset |
|---|---|---|---|
| **OpenAlex truncates lists** (recent VLDB/SIGMOD/ICDE/PODS/TODS) | OpenAlex count < 0.8 × the count GROBID or Crossref found for the same paper (hand check, 16 papers, and VLDB sample: *notes/log.md 2026-10-22/24*) | replace by the **longer** of GROBID / Crossref | **4,321 papers (19.8% of the dataset)**: 1,763 by GROBID, 2,558 by Crossref; their dated rows grow from 118,989 (OpenAlex) to 187,951 (**+58%**); mean age on the 4,134 of them with ≥5 OpenAlex dated references falls from **9.04 to 8.25 years** |
| **One list attached to two papers** (OpenAlex bug, e.g. consecutive ICDE-workshop DOIs) | identical set of cited ids in ≥2 papers (`identical_list_pids`) | take the longest GROBID/Crossref list, else drop the paper | 14 papers, all repaired |
| **Same reference twice in one paper** | same cited id; same normalised title + year | keep one | 11,323 rows removed (1.4% of 817,899 raw rows) |
| **List too short to be usable** | fewer than 5 references with a cited year in [0, 100] years | paper dropped | 1,257 papers dropped (all tracks); 1,108 main-track papers had a list but fewer than 5 dated references |
| **Still short after repair** | stored list < 0.6 × Semantic Scholar's reference count (S2 count ≥ 10) | **flag only** (`incomplete`), no repair possible | 2.2% of papers (525 of 24,902 all tracks) |
| **Agent lists copied between papers** | identical to another paper's list | dropped | (build_agent3) |

**Effect of the repair stage on the headline series** (`s01b_repair_effect.py`; counterfactual: keep the shorter OpenAlex list for the repaired papers): the yearly mean age would be higher by 0.06 (2015), 0.15 (2019), 0.19 (2021), **0.49 (2023) and 0.61 years (2025)**, i.e. 9.55 instead of 8.94 in 2025. *The "rose then levelled off" description of the recent series therefore depends on this stage; the paper should say so (it is currently only in the robustness appendix as "source" effects).*

## 4. Stage 4 — Cleaning rules (all in `src/clean.py`, applied in this order)

1. duplicate DBLP records (58) · 2. drop references without id · 3. exact duplicate (paper, cited id) pairs · 4. same title+year twice in a paper (11,323 rows) · 5. reference without cited year dropped (4.36% of rows) · 6. age = citing year − cited year; **negative ages dropped** (1.5%), **ages > 100 dropped** (3,671 rows) · 7. paper must keep ≥5 references (1,257 papers dropped) · 8. DBLP year is the citing year (OpenAlex year differs for 5.8% of OpenAlex/S2 papers, ignored).
Waterfall (all tracks, as in `notes/clean_report.json`, reproduced): 817,899 raw rows → 806,576 after de-duplication → 752,719 rows in 24,902 papers; main track only: **686,072 rows in 21,781 papers** (`outputs/pipeline/cleaning_waterfall_all_tracks.csv`).
Note: the 3,173 cited years recovered in stage 5 are **not** in these rows.

## 5. Stage 5 — Recovering cited year, title, venue

| Field | Before | Recovery | After | Where |
|---|---|---|---|---|
| **Cited year** | 30,764 main-track rows lack a year (4.3% of 716,836) | (a) DOI-only rows: OpenAlex single-record lookup, Crossref fallback (780 rows); (b) years in the raw string accepted only if exactly one year 1900…citing year appears outside page ranges (2,393 rows; rule agrees with the known year in 99.2% of Crossref and 99.7% of GROBID cases); (c) OpenAlex ids that no longer resolve (13,028 rows) cannot be recovered | 3,173 recoverable (10.3%); **not applied to the dataset** (`cited_year_recovered.parquet` is a separate table; sensitivity in `results/e45_year_sensitivity.csv`) | `e43`, `e44`, `e45` |
| **Cited title** | present (≥10 characters) for 84.2% of rows (OpenAlex 93.7%, GROBID 97.2%, Crossref 26.7%) | none: titles are used as given | – | `e36` |
| **DOI** | 12.6% of rows | OpenAlex DOI lookup for ids; no further recovery | – | |
| **Cited venue** | **71.0%** of rows (68.4% of old rows) have a venue as given | in order: (A) OpenAlex record ids → `primary_location`/`locations` source; (B) DOIs → OpenAlex, then Crossref `container-title`; (C) title+year records → OpenAlex title search accepted only on exact normalised title and year within 1; (E) exact title+year match in a local copy of the DBLP list (`dblp_title`; for the nine venues `dblp_override_nine` overrides a conflicting string); (F) venue fragments inside the reference string | **93.3%** (92.6% of old) | `e30`, `e37` |
| | | (G) **LLM identification** of the outlet from title or raw string for old references still unknown (13,626 reference rows = 6,705 distinct works), *then verified* (§6) | **95.1%** (**98.9% of old**) | `e38`, `e40`, `e41/46/48` |

Rows recovered per method (`outputs/pipeline/venue_recovery_by_method.csv`; rows that had no venue before): OpenAlex DOI 56,362 · OpenAlex id 46,272 · DBLP title 35,509 · reference string 11,685 · Crossref DOI 2,912 · Crossref title 323 · DBLP override (nine venues) 214; then the LLM step adds ≈12,400 rows, nearly all old (old rows: 92.6% → 98.9%).

## 6. Stage 6 — Where LLMs are used, what they see, how outputs are validated

*Complete list; "model" is what the files show. The exact prompts of the browser-agent and sub-agent steps (rows 1–4) were typed in the chat sessions and are **not archived in the project** — only their inputs and outputs are (`scratchpad/ag`, `ag3`). They must be reconstructed from the authors' session logs before release (open item R2).*

| # | Use | Model (as recorded) | Input to the model | Output | Validation / how it enters the data | Scale |
|---|---|---|---|---|---|---|
| 1 | **Reference lists for papers with no usable list** | browser agent (LLM) driving the authors' Chrome; fetching only, OCR of scans | DBLP key list with status files; the paper's PDF / ACM or IEEE reference page | one CSV per paper: `ref_index, raw_text, cited_title, cited_year, source` | ≥5 refs with a year; page title ≈ DBLP title (80% word overlap, 4 wrong pages dropped); lists identical to another paper's dropped; **not hand-verified**; 30 of the 206 papers are in the LLM pre-screen against the PDF (row 7) | 206 papers, 2,819 rows (0.4% of rows) |
| 2 | **Outlet (venue) identification of cited works** | sub-agents (LLM) in batches (`scratchpad/ag/in_*.csv` → `out_*.csv`) | `cited_year` + `cited_title` (or raw reference string, up to a few hundred characters); no paper context | `outlet, outlet_type, field (D/A/N/U), confidence` | each claim checked against (i) local DBLP (title similarity ≥88, year ±1), (ii) Crossref, (iii) OpenAlex (title ≥90, year ±1, container name); **conflicts never overwrite**; claims that name one of the nine venues but are unconfirmed concern **312 rows = 0.16% of old rows**; of 6,705 works 2,040 (30.4%) confirmed *(from earlier result file)*; category agreement with the original string where both exist 73% (4,175 records) | 13,626 rows / 6,705 works |
| 3 | **Field label of venue strings** (database / adjacent / outside) | sub-agents (LLM), 10 chunks, then rule check | 49,133 distinct venue strings (+ example) | group label | disagreements between keyword rule and LLM listed in `llm_labels/review_disagreements_rule_vs_llm.csv`; rule used as default, LLM as fallback | 49,133 strings |
| 4 | **Field label of works with unclear venue** (books, series, repositories) | sub-agents (LLM) reading titles; later web search + memory (`e79`) | title (+year) of the 2,000 most cited works + a random 900 of the rest | D/A/N/X; for e79: venue, type, field, confidence, evidence "memory"/URL | shares of the long tail estimated from the random sample (pair-weighted, bootstrap interval); Crossref resolution first (`e66/e67`, 7,392 pairs) | 2,900 + 360 works |
| 5 | **Topic label of works whose venue names no field** | **local Gemma (llama.cpp, alias `gemma-4`), temperature 0, JSON** (prompt file says "Qwen", a draft name) | title, optionally abstract; prompt v2 `prompts/topic_labeller_prompt.md` with a theory-vs-systems tie-break; no venue, no authors | `topic` (DB-Theory, DB-Systems, ML, Algorithms, Other, Unclear), `db_related`, `confidence 1–5`, short evidence | **300 works labelled by an author**: database-related agreement 94% (262 clear), precision 97% / recall 82% for works outside the nine venues; theory/systems 85% from title, 98% with abstract *(paper values; the file with the 300 human labels was not found on disk, open item R3)*; v1 vs v2 compared (`e73`) | 27,582 old pairs (14.1% of pairs); 48,343 title-only + 4,283 title+abstract labels |
| 6 | **Venue prediction of citing papers** (Section "classifier") | local Gemma, 2 few-shot examples per venue | title, abstract, year | one of nine venues | evaluated against the true venue (no label needed): 37.2% nine-way, 79.7% community; baseline 25.8% | 1,897 papers |
| 7 | **PDF pre-screen of reference extraction** (validation only) | LLM agents | PDF reference text + our numbered list (`prescreen/inputs`) | counts of missing/spurious entries, wrong years, verdict | 299 papers; 28 reviewed by a person (75% agreement) *(paper, Appendix B)* | not part of the data |
| 8 | **"Hand" labels of 100 citing papers** (`e85`) | **labelled by Claude, not by a person** (`n = "AI label (Claude)"` for all 100 rows) | – | topic labels used to test Gemma | must **not** be described as human labels | validation only |

Rule for all LLM outputs: an LLM output never changes a cited **year**, **title** or **DOI**; it only fills **venue/outlet** and **field/topic** labels, and a verified external record always takes precedence.

## 7. Stage 7 — Linking cited works (entity resolution of old references)

Unit: reference–work pair (one per citing paper and cited work). Old references only (age ≥ 10). Keys, in order: DOI (OpenAlex DOI lookup for 100 ids per call); else normalised title (≥2 words or ≥8 characters, not generic); else record id; then a **fuzzy pass** on titles (`rapidfuzz.token_sort_ratio ≥ 93`, same block, years within 3, "Proceedings of…" titles excluded, identical numbers required). Effect (`outputs/pipeline/entity_resolution_steps.csv`, *from `e17`*): 102,829 records → 96,425 (DOI only) → 72,430 (DOI, else title) → 64,503 (title linked to DOI) → **64,167 works** after the fuzzy pass; fuzzy-merge precision ≈92% on 60 pairs (hand check; a first rule merged volumes of proceedings series, about a third wrong, and was fixed). 195,961 paper–work pairs. *All-reference entity resolution is not done; the 349,214 distinct cited records of the dataset are record-level (id) counts.*

## 8. Stage 8 — Group labels of old references (where old references point)

Venue of the cited work → group by keyword rules on the venue name (`e50`, `e55`): the nine venues, other database venues (TKDE, Information Systems, Data Engineering Bulletin, workshops, books), neighbouring fields (data mining, AI/NLP, machine learning, web, IR); geospatial data management (SIGSPATIAL/ACM GIS, GeoInformatica; 496 pairs) counts as database research since 2026-11-30 (decision of the authors), theory CS/statistics/mathematics, other outside, *unclear* (series, books, magazines, repositories, reports, preprints), *unknown*. The unclear group (20.0% of pairs) is resolved in steps: Crossref container/type lookup (`e66/e67`), web search/agent (`e79`), then topic label by the local LLM (row 5). **Final shares of the 195,961 old pairs** (`outputs/consistency/group_shares_versions.csv`): in database 36.5% (the nine venues 31.0%; includes geospatial venues 0.25%), neighbouring 12.1%, theory CS/statistics/maths 15.7%, other outside 18.6%, placed by topic only 14.1% (36.3% of them database-related), unclear 1.6%, unknown 1.5%.

## 9. Contribution of each stage to the final dataset (single table for the paper)

| Stage | Input | Output | Contribution to the final dataset |
|---|---|---|---|
| 1 DBLP | 27,500 records | 23,832 main-track papers | frame (3,668 workshop/companion excluded) |
| 2a OpenAlex | 23,832 | 19,974 with list | 14,653 papers kept as OpenAlex lists (67.3% of papers, 61.9% of rows) |
| 2b Semantic Scholar | 3,858 without list | +301 | 157 papers (0.7%) |
| 2c GROBID | | +2,470 papers with a list | 4,203 papers (19.3%): **2,440 only because of GROBID** + 1,763 repaired |
| 2d Crossref | | +50 | 2,562 papers (11.8%): 4 only because of Crossref + **2,558 repaired** |
| 2e Browser agent | | +94 | 206 papers (0.9%), 0.4% of rows |
| 3 Repair | 4,321 papers | longer lists | +58% dated rows on these papers; mean age −0.79 years on them; 2025 yearly mean −0.61 years |
| 4 Cleaning | 22,889 papers with a list | 21,781 papers | 1,108 papers lost to the ≥5-reference rule |
| 5 Cited venue | 71.0% known | 95.1% known | +24.1 points overall (OpenAlex/Crossref/DBLP +22.3, LLM +1.8); old rows 68.4% → 98.9% (+24.2, then LLM +6.3) |
| 5 Cited year | 95.7% of rows | 95.7% | recovery of 3,173 rows (+0.4 points) available, not applied |
| 6 Entity resolution | 102,829 old records | 64,167 works | −37.6% |
| 7 Group labels | 195,961 pairs | 7 groups | topic labels (LLM) fix the group of 14.1% of pairs |

(2,807 papers, 12.9% of the dataset, exist only because GROBID, Crossref, the agent or S2 provided a list where OpenAlex gave none; 4,321, 19.8%, have a replaced list. Together a third of the dataset depends on stages after the first.)

## 10. Things that cannot be re-run from the project as it stands (to fix before release)

1. Several steps read or write intermediates in a temporary scratch directory (`/tmp/…/scratchpad`): `old_pairs_groups.parquet`, `old_pairs_v9.parquet`, `ag/`, `ag3/` (LLM inputs/outputs), `e65_unclear_works.parquet`, `noyear_*.parquet`. **A reboot would delete them.** Copy to a durable folder (done: copied to `private_intermediates/`, not for release).
2. The prompts of the browser-agent and sub-agent steps (table rows 1–4) are not stored.
3. The 300 human topic labels (row 5) and the e85 sheet are not in the project folder.
4. `src/analysis.py` comments still describe CIDR as "488 usable papers"; the data have 511.
5. The scripts of the second run assume the working directory is the project root and names like `1st_run_of_improving/…`.
