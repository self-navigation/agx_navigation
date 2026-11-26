#!/usr/bin/env bash
# Job 269: sensitivity of the scenario side-slip prior to its error (review round 1, item 4).
# Part B: calibrated tyre at v_max 0.9 (job 268's plant), 63 plans, seeds 3-5. Part A: original tyre (Table 7's
# plant), 42 test plans, seeds 0-2. Fixed k at 0.5-1.5 x k_true, adaptive TVLQR with a prior, TVLQR control.
# Ends with an urgent push.
D=${OUT_ROOT:-$HOME/run_data/2026-11-26_job269_dk-sweep}
W=${WORKERS:-"1 2 3 4 5 6 7 8 9 10 11 12 13 14"}
source tools/jobs/lib_ntfy.sh
t0=$(date +%s)
for part in "B test tools/jobs/c1/dk_sweep_v090.txt tools/jobs/v090_test.txt 3 4 5" \
            "B dev tools/jobs/c1/dk_sweep_v090.txt tools/jobs/v090_dev.txt 3 4 5" \
            "A test tools/jobs/c1/dk_sweep_orig.txt tools/jobs/v3f6_test.txt 0 1 2"; do
    set -- $part
    JOB_NAME=job269-$1-$2 CONFIG_FILE=$3 OUT_DIR=$D/$1_$2 PLAN_FILE=$4 WORKERS="$W" SEEDS="$5 $6 $7" \
        bash tools/jobs/170_loc_factors.sh
done
n=$(cat "$D"/*/*/rows.s*.jsonl 2>/dev/null | wc -l)
f=$(cat "$D"/*/failed_units.txt 2>/dev/null | wc -l)
ntfy_push "agx: job269 ALL DONE ($(( ($(date +%s) - t0) / 60 )) min)" urgent "rotating_light,white_check_mark" \
    "Review item 4 (k-error sweep) finished: $n rows, $f failed units. Data: $D"
echo "[269] all parts finished rows=$n failed=$f"
