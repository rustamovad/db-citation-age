# Prompt: venue identification of older cited works (pipeline stage 6, row 2)

**Model.** Sub-agents of Claude Code started with `subagent_type: general-purpose` and `model: sonnet` (the alias recorded in the session transcript; the session itself ran on `claude-sonnet-5-5`; the alias-to-version mapping at the time is not recorded). No web search or other tools: the agent only reads the input CSV and writes the output CSV.
**Dates.** The 35 agent calls were issued on 2026-11-20 (21:34-21:39 UTC); 95 input batches of up to 80 works each (`in_000.csv` ... `in_094.csv`).
**Variants.** All calls use the instructions below; 3 variants differ only in processing 3-4 batch files one after another ("Task: venue identification for cited works, N files one after another"), one variant omits the `D=` variable name.
**Source.** Recovered from the authors' Claude Code session log of 2026-11-20; the prompt text below is verbatim except that scratch file paths are replaced by placeholders.
**Validation.** Outputs are checked against DBLP, Crossref and OpenAlex and never overwrite their values (see docs/01_DATA_PIPELINE.md, Stage 6). A separate agent run on works with known venues (`val_in/val_out/val_truth.csv` in the project scratch folder) exists but has not been analysed for this document.

## Prompt (verbatim)

```
Task: venue identification for cited works. Read <batch input file: in_NNN.csv> (columns wid, cited_year, cited_title; up to 80 rows). Each row is a work cited by a database-research paper; cited_title may be a full title, a title with extra reference text (pages, venue, authors) or a fragment; cited_year may occasionally be wrong. Using ONLY your own knowledge (no web search, no tools besides reading and writing the files), identify the work's publication outlet. Do not guess: if you are not sure, give outlet empty and confidence low.
Write <batch output file: out_NNN.csv> with columns exactly: wid, outlet, outlet_type (conference|journal|workshop|preprint|book|report|thesis|web|unknown), field (D=database/data management incl. DB theory, query processing, transactions, indexing for DBMS, provenance, data integration/cleaning, DB textbooks; A=adjacent: data mining, information retrieval, web/knowledge graphs, recommender systems, graph mining, stream sketches, differential privacy, text/time-series mining; N=outside: ML, general algorithms/theory, math/statistics, OS, networks, security, hardware, other sciences; U=unknown), confidence (high|medium|low). One output row per input wid, quote fields with commas. Write the file in one Write call, then reply with a single line: counts of high/medium/low.
```
