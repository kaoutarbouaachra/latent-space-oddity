#!/usr/bin/env bash
# Run a job file on a single machine (workstation or one big node), P runs at a time.
#   P=8 THREADS=4 bash scripts/cluster/run_local.sh [jobs file]
# Use P x THREADS <= number of cores, and about 2.5 GB of memory per parallel run.
set -euo pipefail
cd "$(dirname "$0")/../.."
JOBS=${1:-scripts/cluster/jobs_mednist.txt}
P=${P:-4}
export OMP_NUM_THREADS=${THREADS:-4}
source scripts/cluster/common.sh
N=$(job_lines "$JOBS" | wc -l)
AGG_CMD=$(aggregate_cmd "$JOBS")
bash scripts/cluster/prepare_all.sh "$JOBS"
mkdir -p logs_local
seq 1 "$N" | xargs -P "$P" -I{} bash -c \
  "bash scripts/cluster/run_job.sh {} $JOBS > logs_local/job_{}.log 2>&1 && echo 'run {} done' || echo 'run {} FAILED, see logs_local/job_{}.log'"
echo "aggregation: $AGG_CMD"
bash -c "$AGG_CMD"
