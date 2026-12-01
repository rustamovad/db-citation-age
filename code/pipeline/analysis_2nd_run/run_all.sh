#!/bin/bash
# Re-runs the improvement chain (e1-e8, min-refs, run1/run2 figures) on the final data (data/clean, 21,781 main-track papers).
# Run from the project root:  bash 2nd_run_of_improving/run_all.sh
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for s in e1_breakpoints e2_cap30 e3_bootstrap e4_growth_norm e5_recovery e6_three_supplies e7_subfield_author_ml e8_db_sources minrefs_sensitivity fig_run1 fig_run2; do
  echo "=== $s $(date +%T)" ; $PY 2nd_run_of_improving/src/$s.py > 2nd_run_of_improving/notes/$s.log 2>&1 && echo "ok $s" || echo "FAILED $s"
done
echo "=== done $(date +%T)"
