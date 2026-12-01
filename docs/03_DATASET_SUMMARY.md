# 3. Summary of the final dataset (one table)

The table is **`outputs/summary/tab_dataset_summary.md`** (readable), **`.tex`** (a `table*` with four panels, ready for the paper or the dataset appendix) and the CSV files beside it (`summary_by_period.csv`, `summary_by_venue.csv`, `summary_source.csv`, `summary_metadata.csv`, `coverage_venue_period.csv`, `source_by_venue_papers.csv`, `summary_numbers.json`). It is produced by `code/s02_dataset_summary.py` from the final tables, so every number in it reproduces; each was also compared with the number printed in the manuscript (`05_CONSISTENCY_AUDIT.md`).

What a reader gets from one place:

| Panel | Content |
|---|---|
| Unit counts (header) | 21,781 papers · 686,072 reference rows · 349,214 distinct cited records · 64,167 distinct cited works among 196,869 old reference rows (195,961 old paper–work pairs) |
| A. by period | DBLP papers, papers in dataset, **coverage** (all papers and papers with ≥5 pages), reference rows, median references per paper, mean age of citation, share ≥10 years |
| B. by venue | years covered, DBLP papers, in dataset, coverage %, ≥5-page coverage %, reference rows, median references per paper, mean age, old share |
| C. source | papers per source and period, share of papers and of rows, so the source mix over time is visible |
| D. metadata | title, DOI and venue completeness **before and after recovery**, for all rows, old rows, by source and by period |

Points that the table makes visible and that the text should state once:
* "Distinct cited works" exist only for **old** references (entity resolution is not applied to the other 490k rows); the 349,214 distinct cited *records* are identifier counts and overcount works (the same work appears under OpenAlex ids, DOIs and synthetic ids).
* Venue completeness is **not uniform**: Crossref lists 12.2% as given → 82.6% after all steps; agent-collected 0% → 59.3%; 2020–25 rows are the least complete (62.9% → 93.4%) because Crossref supplies most of them.
* Year is 100% by construction; before the year filter 95.7% of rows have a year (note under the table).
* Coverage is a property of DBLP papers (the denominator), not of references; CIDR (77.3%) and SIGMOD (87.5%) are the weak venues.

Not in the table (to avoid overloading it): validation results (`02_DATA_QUALITY_VALIDATION.md`), old-reference destinations (Section 3.5; `group_shares_versions.csv`), subfield/ML flags (`papers.csv: ml_title_flag`).
