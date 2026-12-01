# Licences and provenance — what we may share, and what we do not

Status 2026-11-30. This is a working analysis for the authors, **not legal advice**. Items marked **[VERIFY]** I could not confirm from a primary text and someone must read before publication.

## 1. Principle
We publish only (a) metadata about DBLP papers, (b) per-reference **facts** (cited year, venue string, identifiers, derived age and labels) and (c) our own derived labels. We publish **no** PDFs, no full text, no abstracts, no raw reference strings, no cited titles, no cited authors, no HTML pages, and none of the files in `data/raw/`. Checked: `release/` contains no PDF, TEI, HTML or parquet files and no personal paths or e-mail addresses.

## 2. Source by source
| Source | Used for | Upstream terms (checked 2026-11-30) | What we release from it | Tier |
|---|---|---|---|---|
| **DBLP** XML dump | frame of 27,500 records, citing-paper metadata (key, venue, year, pages, DOI, title) | CC0 1.0 for all dblp metadata and dumps; credit requested, not required ([dblp licence](https://dblp.org/xml/docu/licence.txt), [licence-change note](https://www.dagstuhl.de/en/dblp/news/2019/license-change-to-cc0)) | citing-paper metadata incl. titles | open |
| **OpenAlex** API | 14,653 reference lists; cited years, venues, ids | CC0 ([OpenAlex licences](https://help.openalex.org/data/licenses/)); API now needs a free key (not a licence issue) | cited year, venue string, OpenAlex id | open |
| **Crossref** REST API | 2,562 lists; venue/type lookups | bibliographic metadata, including references, treated as facts without restriction ([Crossref licence information](https://crossref.org/documentation/retrieve-metadata/rest-api/rest-api-metadata-license-information)); only abstracts may be copyrighted (we use none) | cited year, venue, DOI | open |
| **GROBID** parse of open-access PDFs | 4,203 lists; software Apache-2.0 **[VERIFY]** | PDFs were downloaded only from `vldb.org`, `cidrdb.org`, `ceur-ws.org`, `openproceedings.org`, `drops.dagstuhl.de` (host whitelist in `src/grobid_refs.py`), slowly (≥2 s per host), with an honest user agent. PDF licences differ per proceedings **[VERIFY each]**; we publish no PDF text, only the cited year/venue facts | cited year, venue string | open |
| **Semantic Scholar** API | 157 lists (title lookup), S2 reference counts for the completeness proxy (`refs_s2_ratio`) | Two API licence texts exist; both grant a limited, non-sublicensable licence and ask for attribution; one covers "Derived Data" ([API licence](https://api.semanticscholar.org/license), [product page](https://semanticscholar.org/product/api/license)). Bulk datasets are ODC-BY. **Redistribution of derived API data is unclear — [VERIFY] or ask AI2** | cited year/venue of 157 lists; one ratio per paper | **restricted** |
| **Browser agent** (LLM) | 206 lists read from publisher reference pages (ACM DL, IEEE Xplore) and PDFs | Publisher site terms usually forbid systematic harvesting and redistribution of page content; individual facts (a cited year) are not copyrightable, but the collection method may breach terms **[VERIFY with the library / publisher terms]** | cited year, venue of 206 lists | **restricted** |
| **ACL benchmark** (Singh et al. 2023 dataset, itself built from Semantic Scholar) | the NLP comparison series | licence of the dataset **[VERIFY]**; we do not redistribute it, only 32 yearly aggregates and a year × age count table derived from it | `benchmark_acl_yearly.csv`, `benchmark_acl_age_counts.csv.gz` | open (aggregates) — confirm |
| **Local LLM labels** (Gemma via llama.cpp) | topic labels of works with no field in the venue name | outputs are ours; check the model's terms of use **[VERIFY]**; model files not redistributed | `topic_label`, `topic_db_related` | open |
| **Claude / sub-agents** | outlet identification, venue-string labels | outputs are ours under the provider's terms **[VERIFY]**; prompts must be added (`RELEASE_CHECKLIST` R2) | `cited_venue_llm_outlet` | open |

## 3. Two release tiers (already built)
* `data/` — everything (21,781 papers, 686,072 rows). Reproduces the paper.
* `data_open_only/` — drops the 363 papers whose list comes from the two **restricted** sources (Semantic Scholar 157, browser agent 206): 21,418 papers, 678,185 rows. They stay in `papers.csv`, flagged `exclusion_reason = list_source_restricted`. The columns `refs_s2_ratio` and `incomplete_flag` (computed from Semantic Scholar reference counts) are blank for all papers in this tier. Built by `code/workstream/make_open_tier.py`; the effect is in `results/open_tier_effect.csv`: yearly mean ages move by ≤0.02 years, venue means by ≤0.1, M5 slopes by ≤0.04, group shares by ≤0.1 points; coverage of DBLP main-track papers falls from 91.4% to 89.9%.

**Recommendation:** publish `data_open_only/` as the default public dataset and keep `data/` internal until the Semantic Scholar and publisher-terms points are cleared; state in the paper that the 363 papers (1.7%) are excluded from the public tables and that conclusions do not depend on them. If both points are cleared, publish `data/`. This is an authors' decision.

## 4. Other rules we follow
* DBLP asks to be credited and cited; OpenAlex, Crossref, Semantic Scholar should be cited (`CITATION.cff`, README). S2 requires attribution in published material.
* The cited-work identifiers are one-way hashes; the key text contains the title and does not leave the project.
* The validation sample used freely available PDFs only; they are kept locally (`outputs/validation/pdfs_fetched/`) and are **not** part of any release.
* No personal data beyond what DBLP publishes (citing-paper titles and keys; no author names are released).
* The 6,752 PDFs in `data/raw/pdf` and the saved publisher HTML pages in `data/pages` are inputs only; do not upload them.

## 5. Licences proposed for our own contributions (decision needed)
Data tables, labels and documentation: **CC BY 4.0** (compatible with all CC0 inputs; the restricted tier is excluded). Code: **MIT**. Drafts: `LICENSE-CODE`, `LICENSE-DATA.md`, `CITATION.cff` (author names are placeholders).
