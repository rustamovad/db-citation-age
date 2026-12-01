# Code inventory: stage → script → what it needs

Legend: **R** = runs from the released tables only · **W** = needs the unreleased working tables (`data/clean/*.parquet`) · **N** = needs network/API (OpenAlex key in `.oakey` or env `OPENALEX_API_KEY`, Crossref, Semantic Scholar key `.s2key`) · **G** = needs a GROBID service on :8070 and downloaded PDFs · **S** = reads intermediates from `scratch/` (see `private_intermediates/`) · **L** = needs a local llama.cpp server (OpenAI-compatible, port 8002, model alias `gemma-4`).

| Stage | Scripts (`code/pipeline/…`) | Needs | Notes |
|---|---|---|---|
| 1 DBLP papers, tracks | `src/dblp_papers.py`, `src/tracks.py`, `src/pacmmod_split.py`, `src/dblp_title_years.py` | DBLP dump (`dblp.xml.gz`, `dblp.dtd`) | key prefixes in `dblp_papers.py` (note "UNVERIFIED" in its docstring: verified by coverage audit) |
| 2a OpenAlex | `src/oa_fetch.py`, `oa_refetch.py`, `openalex.py`, (`oa_title_fallback.py` unused) | N | daily budget; results change over time |
| 2b S2 | `src/s2_fetch.py`, `s2_title_fallback.py`, `s2_counts.py` | N | counts used for the completeness flag |
| 2c GROBID | `src/grobid_refs.py`, `grobid_textfallback.py`, `grobid_datacite.py`, `grobid_gap.py`, `grobid_recent_vldb.py` | G, N | PDFs from open-access hosts, ≥2 s per host |
| 2d Crossref | `src/crossref_fetch.py`, `crossref_discovery*.py` | N | years of DOI-only rows via OpenAlex |
| 2e agent lists | `analysis_1st_run/build_agent3.py` (ingest only) | files from the agent deliverables (`data/raw/agent_out_*`) | the agent runs themselves are not scripts |
| 3–4 merge, repair, clean | `src/clean.py` (+ `tests/test_clean.py`) | W (source tables) | deterministic: re-run reproduces stored tables bit-for-bit (checked) |
| 5 cited venue/year | `analysis_2nd_run/e30_recover_venue.py`, `e37`, `e38`, `e39`, `e40`, `e41`, `e42`, `e43`, `e44`, `e45`, `e46`, `e47`, `e48`, `e49`, `e52`, `e54` | N, S, W | LLM steps e38/e40 read agent outputs from `scratch/ag*` |
| 6 entity resolution | `analysis_2nd_run/e17_entity_resolution_v2.py` | W (+ OpenAlex DOI lookup for ids) | writes `cited_work_map_v2.parquet` |
| 7 groups of old refs | `e18_base`, `e19`, `e31`, `e32`, `e50`, `e55`, `e56`, `e57`, `e65`, `e66`, `e67`, `e78`/`e79` (no script, agent rounds), `e82_old_tree_v3.py` | S, W, N | final groups = `old_pairs_groups` + `e82_unclear_final_groups.csv`; rebuilt in `workstream/s05_consistency_audit.py` |
| 7 topic labels (LLM) | `e68_topic_sample300.py`, `e69_topic_label.py`, `e70*`, `e71`, `e72_label_interface.py`, `e73_compare_prompts.py`, `e76`, `e77`, `e83`–`e86` | L, S | prompt `code/prompts/topic_labeller_prompt.md` |
| Analysis | `src/analysis.py` (Q1–Q7, N1–N4, regression M1–M5), `src/venue_vs_year_variance.py`, `analysis_2nd_run/e1`–`e12`, `e24`–`e29`, `e34`, `e58`–`e64` | W | `workstream/s03_regression_table.py` re-fits M1–M5 and checks against `src/analysis.py` output (1e-13) |
| Dataset tables | `workstream/make_release_tables.py` | W | writes `data/*` |
| Summary, audit, validation | `workstream/s01*`, `s02`, `s03`, `s04a`–`s04d`, `s05`, `s05b`, `s06`, `s07`, `pdfrefs.py` | W (+N for `s04a`) | outputs in `results/` |
| Reproduction from release | `reproduce_from_release.py`, `make_paper_tables.py` | **R** | |

Run order (working copy): `workstream/run_all.sh` (rebuilds every table and document number of this workstream from `data/clean`, about 10 minutes, `s04a` excluded because it downloads PDFs).
