#!/usr/bin/env bash
# Job 272 (#64): minimal extremal catalogue. 83 v090 routes solved at both k = 0 and k = -0.10 (tools/jobs/v090_cat83.txt);
# cells in tools/jobs/c1/catalogue_k.txt (template x feedback under truth, the primary pair under amcl). Seeds 3-5 as jobs 268/271.
# 6 cells x 83 plans x 3 seeds = 1494 runs, 12 workers. Needs ~/run_data/2026-11-30_nojob_catalogue-k/k010_v090/plans on the VM.
D=${OUT_ROOT:-$HOME/run_data/2026-11-30_job272_catalogue-k}
JOB_NAME=job272 CONFIG_FILE=tools/jobs/c1/catalogue_k.txt OUT_DIR=$D/runs PLAN_FILE=tools/jobs/v090_cat83.txt \
  WORKERS="1 2 3 4 5 6 7 8 9 10 11 12" SEEDS="3 4 5" bash tools/jobs/170_loc_factors.sh
