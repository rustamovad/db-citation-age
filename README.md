# Looking Back Without Rolling Back: A Longitudinal Study of Citation Age in Database Research — data, code and documentation

Citation-age dataset of **21,418 main-track papers** and **678,185 references** of nine database venues (SIGMOD, VLDB/PVLDB, ICDE, EDBT, CIDR, PODS, ICDT, TODS, VLDB Journal), 1990–2025, with the code and documentation behind the paper *"Looking Back Without Rolling Back: A Longitudinal Study of Citation Age in Database Research"* (PVLDB submission).

For every paper the dataset gives the references that could be recovered with their cited year (hence the **age of citation**), the recovered venue of the cited work, which source supplied the list, and — for references that are ≥10 years old — the group (database / neighboring field / theory / other) of the cited work.

> **Status: submission version.** Authors, DOI and final licence confirmation are added at publication. See `CITATION.cff`.

**Authors:** Sanobar Rustamova and Eduard C. Dragut.

**Supplementary appendix:** [`supplementary/appendix.pdf`](supplementary/appendix.pdf) (data collection, quality validation, cited-work classification, prompts, robustness checks). Section numbers in the paper (e.g. Appendix A.6, the PDF audit) refer to it.

| I want to… | Go to |
|---|---|
| reproduce the paper's numbers | `make reproduce` (below) |
| use the data for my own study | `data/DATA_DICTIONARY.md`, then `data/papers.csv`, `data/references.csv.gz` |
| understand how the data were built | `docs/01_DATA_PIPELINE.md` and `supplementary/appendix.pdf` |
| check data quality and limits | `docs/02_DATA_QUALITY_VALIDATION.md` and "What the data can and cannot tell you" below |

## Quick start (no network, under a minute)
```bash
git clone https://github.com/rustamovad/citation_amnesia_databases && cd citation_amnesia_databases
pip install -r requirements.txt
make reproduce        # recomputes 77 headline numbers and table values of the paper from data/ and prints them next to the paper's values
make tables           # writes the paper's tables to tables/
make figures          # redraws Figures 2-8 of the paper that are built from the released tables to figures/
```
Python ≥ 3.9 with pandas, numpy, statsmodels, matplotlib is enough for these commands.

**Full data versus this release.** The paper analyses the full dataset (21,781 papers, 686,072 reference records, 91.4% coverage of the DBLP main-track papers). This public release contains the open tier: 21,418 papers, 678,185 reference records, 89.9% coverage, because the reference lists of 363 papers come from sources whose terms do not permit redistribution. `make reproduce` therefore compares the open tier with the paper and reports the differences (at most 0.1 on the headline numbers); numbers that use Semantic Scholar counts (the ratio of our reference counts to Semantic Scholar's and the incomplete-list flag) cannot be reproduced from the open tier.

## What is in this repository
| Path | Content |
|---|---|
| `data/papers.csv` | 27,500 DBLP records of the nine venues (main track and workshops) with `in_dataset`, `exclusion_reason`, source of the reference list, paper-level mean age and share of old references |
| `data/references.csv.gz` | one row per kept reference: cited year, age, source, cited venue (as given / recovered / final), identifiers, hashed cited-work id |
| `data/old_reference_pairs.csv.gz` | one row per (citing paper, cited work) for references ≥10 years old, with the venue group and topic label |
| `data/benchmark_acl_*.csv` | the NLP/ACL benchmark of the paper as derived aggregates (from Singh et al.'s public dataset, not redistributed): yearly statistics and a year × age count table |
| `data/DATA_DICTIONARY.md`, `data/SCHEMA.json` | every column defined; **read this before using the data** |
| `code/reproduce_from_release.py`, `make_paper_tables.py`, `make_paper_figures.py` | reproduction of the numbers (77 checks), tables and trend figures from the released tables only |
| `code/workstream/` | scripts that built the tables, the summary, the regression table, the validation and the consistency audit (they need the unreleased working tables) |
| `code/pipeline/`, `code/prompts/` | collection, cleaning, entity-resolution and analysis scripts of the project and the LLM prompts that survive; see `docs/CODE_INVENTORY.md` for what each needs (network, API keys, GROBID, …) |
| `docs/` | pipeline description with counts per stage (`01`), quality validation (`02`), dataset summary (`03`), regression models and growth adjustment (`04`), pipeline figure |
| `results/`, `tables/` | CSV tables of the paper and of the audits |
| `LICENSES_AND_PROVENANCE.md` | what each upstream source allows and what we do and do not publish |
| `supplementary/appendix.pdf` | the supplementary appendix of the paper |
| `MANIFEST.sha256` | checksums of all files |

## Three levels of reproduction
1. **Tables → numbers** (`make reproduce`): everything in the paper's results and tables from the released data. Deterministic.
2. **Working tables → released tables**: `code/workstream/` (needs the unreleased working tables, which are rebuilt by level 3).
3. **Sources → working tables**: the collection scripts in `code/pipeline/`. They query OpenAlex, Crossref, Semantic Scholar and download open-access PDFs; external services change over time, so a fresh run will not reproduce the counts exactly. The merge/clean step (`src/clean.py`) is deterministic: re-run on the stored source tables it reproduces the final table bit for bit.

## What the data can and cannot tell you
* Reference lists are complete for about 88% of references in a PDF audit (lower for theory venues); missing references are not systematically older or younger (`docs/02_DATA_QUALITY_VALIDATION.md`).
* Cited years come from OpenAlex, GROBID, Crossref; they match printed years for 88.5% of references.
* Venue groups of old references are estimates, partly made by a language model (hand-checked sample in the paper).
* Four sources supply the lists and their share changes over time: **include source controls** when you model age over time.
* The public tables exclude 363 papers (1.7%) whose list came from sources with unclear redistribution terms; the effect on every headline number is ≤0.1 (`results/open_tier_effect.csv`).

## Not included
No PDFs, full texts, abstracts, cited titles, cited authors or raw reference strings (copyright). Cited works are identified by DOI/OpenAlex id and a hashed work id.

## Licence and citation
Code: MIT (`LICENSE`). Data and documentation: CC BY 4.0 (`LICENSE-DATA.md`); upstream facts keep their own terms (`LICENSES_AND_PROVENANCE.md`). Please cite the paper and dblp, OpenAlex, Crossref, and Semantic Scholar where used (`CITATION.cff`).

## How to cite
Please cite the paper (*Looking Back Without Rolling Back: A Longitudinal Study of Citation Age in Database Research*, PVLDB submission) and this repository; machine-readable metadata are in `CITATION.cff`.
