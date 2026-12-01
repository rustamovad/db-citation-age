### Table D1. The final dataset at a glance

Unit counts: **21,781** papers; **686,072** reference rows (citing paper x cited record); **349,214** distinct cited records; **64,167** distinct cited works among the **196,869** old reference rows (195,961 old paper-work pairs; entity resolution applied to old references only).

**A. Papers and references by period**

| | 1990--99 | 2000--09 | 2010--19 | 2020--25 | All |
|---|---|---|---|---|---|
| Main-track papers listed by DBLP | 3,009 | 5,463 | 7,800 | 7,560 | 23,832 |
| Papers in the dataset (>=5 dated references) | 2,573 | 4,692 | 7,253 | 7,263 | 21,781 |
| Coverage of DBLP papers (%) | 85.5 | 85.9 | 93.0 | 96.1 | 91.4 |
| Coverage of papers with >=5 pages (%) | 98.0 | 98.3 | 99.6 | 99.4 | 99.1 |
| Reference rows (cited year known, age 0--100) | 49,312 | 107,454 | 201,307 | 327,999 | 686,072 |
| References per paper, median | 17 | 21 | 26 | 44 | 27 |
| Mean age of citation, mean of papers (years) | 5.87 | 6.57 | 8.50 | 9.02 | 7.95 |
| References >=10 years old (%) | 19.2 | 22.1 | 31.3 | 30.7 | 28.7 |

**B. By venue**

| Venue | Years | DBLP papers | In dataset | Coverage % | >=5 pp coverage % | Ref. rows | Median refs/paper | Mean mAoC | Old share % |
|---|---|---|---|---|---|---|---|---|---|
| SIGMOD | 1990-2025 | 4,806 | 4,207 | 87.5 | 98.6 | 140,811 | 29 | 7.81 | 29.1 |
| VLDB | 1990-2025 | 6,382 | 5,952 | 93.3 | 98.8 | 194,948 | 28 | 7.42 | 26.7 |
| ICDE | 1990-2025 | 6,240 | 5,603 | 89.8 | 99.2 | 155,993 | 24 | 7.62 | 25.9 |
| EDBT | 1990-2025 | 1,946 | 1,859 | 95.5 | 99.2 | 45,647 | 22 | 7.91 | 28.0 |
| CIDR | 2003-2025 | 661 | 511 | 77.3 | 94.8 | 13,341 | 23 | 7.33 | 24.2 |
| PODS | 1990-2025 | 1,154 | 1,120 | 97.1 | 100.0 | 32,624 | 26 | 9.55 | 37.0 |
| ICDT | 1990-2025 | 683 | 659 | 96.5 | 99.5 | 17,662 | 24 | 9.84 | 36.7 |
| TODS | 1990-2025 | 743 | 714 | 96.1 | 99.4 | 29,620 | 38 | 9.87 | 36.7 |
| VLDB Journal | 1992-2025 | 1,217 | 1,156 | 95.0 | 99.9 | 55,426 | 42 | 9.22 | 32.6 |

**C. Source of the reference list (papers)**

| Source | 1990-99 | 2000-09 | 2010-19 | 2020-25 | All papers | % of papers | Ref. rows | % of rows |
|---|---|---|---|---|---|---|---|---|
| OpenAlex | 1,708 | 3,724 | 6,121 | 3,100 | 14,653 | 67.3 | 424,774 | 61.9 |
| GROBID (open-access PDFs) | 594 | 566 | 657 | 2,386 | 4,203 | 19.3 | 148,332 | 21.6 |
| Crossref | 219 | 282 | 410 | 1,651 | 2,562 | 11.8 | 105,079 | 15.3 |
| Agent-collected | 48 | 95 | 33 | 30 | 206 | 0.9 | 2,819 | 0.4 |
| Semantic Scholar | 4 | 25 | 32 | 96 | 157 | 0.7 | 5,068 | 0.7 |

**D. Metadata completeness of reference rows, before and after recovery (% of rows)**

| Rows | N | Year | Title | DOI | Venue as given | Venue after OpenAlex/Crossref/DBLP recovery | Venue after LLM identification |
|---|---|---|---|---|---|---|---|
| All references | 686,072 | 100 | 84.2 | 12.6 | 71.0 | 93.3 | 95.1 |
| Old references (age >= 10) | 196,869 | 100 | 85.4 | 13.5 | 68.4 | 92.6 | 98.9 |
|   source: OpenAlex | 424,774 | 100 | 93.7 | 6.0 | 85.3 | 98.2 | 98.8 |
|   source: GROBID (open-access PDFs) | 148,332 | 100 | 97.2 | 0.1 | 72.3 | 91.3 | 94.1 |
|   source: Crossref | 105,079 | 100 | 26.7 | 57.6 | 12.2 | 77.8 | 82.6 |
|   source: Agent-collected | 2,819 | 100 | 97.6 | 0.0 | 0.0 | 52.1 | 59.3 |
|   source: Semantic Scholar | 5,068 | 100 | 99.1 | 0.0 | 91.8 | 92.4 | 95.6 |
|   period: 1990-99 | 49,312 | 100 | 93.1 | 6.1 | 75.2 | 92.2 | 93.4 |
|   period: 2000-09 | 107,454 | 100 | 93.9 | 6.9 | 76.3 | 95.1 | 96.1 |
|   period: 2010-19 | 201,307 | 100 | 89.5 | 8.2 | 80.3 | 96.5 | 97.8 |
|   period: 2020-25 | 327,999 | 100 | 76.5 | 18.2 | 62.9 | 90.9 | 93.4 |

Notes. Year: before the year filter 95.7% of the 716,836 reference rows of the kept main-track papers have a cited year; rows without one are dropped, so the year column is 100% by construction. Recovery of 3,173 of the 30,764 missing years (DOI lookup, years in the reference string) would add 0.4 points and is NOT applied to this table. Title = at least 10 characters. Coverage >=5 pp uses DBLP page counts (heuristic; CIDR has none). Community groups: see data dictionary.