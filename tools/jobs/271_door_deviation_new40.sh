#!/usr/bin/env bash
# Job 271 (review item 11): job 268's door-deviation cells verbatim on 40 new floor-6 routes at v_max 0.9.
# 6 cells x 40 plans x seeds 3-5 = 720 runs, 12 workers. Plans: tools/jobs/v090_new40.txt (built 2026-11-30).
D=${OUT_ROOT:-$HOME/run_data/2026-11-30_job271_door-deviation-new40}
JOB_NAME=job271 CONFIG_FILE=tools/jobs/c1/door_dev_new40.txt OUT_DIR=$D/runs PLAN_FILE=tools/jobs/v090_new40.txt \
  WORKERS="1 2 3 4 5 6 7 8 9 10 11 12" SEEDS="3 4 5" bash tools/jobs/170_loc_factors.sh
