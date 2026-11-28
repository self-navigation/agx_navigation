#!/usr/bin/env bash
# Job 270: review item 5, scenario switching with delay. Slide zones + 8 corrector cells, truth, v3f6 test seed 0.
# 8 cells x 42 plans = 336 runs, 12 workers.
CONFIG_FILE=${CONFIG_FILE:-tools/jobs/c1/scenario_zones.txt} \
OUT_DIR=${OUT_DIR:-$HOME/run_data/2026-11-29_job270_scenario-zones} \
PLAN_FILE=${PLAN_FILE:-tools/jobs/v3f6_test.txt} \
WORKERS=${WORKERS:-"1 2 3 4 5 6 7 8 9 10 11 12"} \
SEEDS=${SEEDS:-"0"} \
bash tools/jobs/170_loc_factors.sh
