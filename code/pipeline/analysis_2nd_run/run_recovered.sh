#!/bin/bash
# Re-runs the venue-dependent analyses on the recovered citation table (data/clean/citations_recovered.parquet, built by e30). Run from the project root.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for s in e18_base e19_studies_1_2_3_4_5_9 e20_studies_6_7_8 e22_figures_5_7 e23_study6_flags e26_deeper_lens e27_source_check e28_venue_figure_v3 e29_figures_blocks; do
  echo "=== $s $(date +%T)"; $PY 2nd_run_of_improving/src/$s.py > 2nd_run_of_improving/notes/rec_$s.log 2>&1 && echo "ok $s" || echo "FAILED $s"
done
echo "=== done $(date +%T)"
