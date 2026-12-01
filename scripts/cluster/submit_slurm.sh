#!/usr/bin/env bash
# Submit a job file as a SLURM job array, then the aggregation once every run has finished.
#   source .venv/bin/activate          # the jobs inherit the submission environment
#   bash scripts/cluster/submit_slurm.sh [jobs file]
# Resources and cluster options through environment variables, e.g.
#   PARTITION=cpu ACCOUNT=myproject CPUS=4 MEM=6G TIME=03:00:00 MAX_PARALLEL=24 bash scripts/cluster/submit_slurm.sh
# Measured on 2 CPU cores: 30-40 min and 2.1 GB peak memory per run (M2 and M4 are the longest steps).
set -euo pipefail
cd "$(dirname "$0")/../.."
JOBS=${1:-scripts/cluster/jobs_mednist.txt}
CPUS=${CPUS:-4}
MEM=${MEM:-6G}
TIME=${TIME:-03:00:00}
MAX_PARALLEL=${MAX_PARALLEL:-30}
SETUP=${SETUP:-true}                       # e.g. SETUP="module load python/3.11 && source ~/envs/lso/bin/activate"
EXTRA=()
[ -n "${PARTITION:-}" ] && EXTRA+=(--partition="$PARTITION")
[ -n "${ACCOUNT:-}" ] && EXTRA+=(--account="$ACCOUNT")
source scripts/cluster/common.sh
N=$(job_lines "$JOBS" | wc -l)
AGG_CMD=$(aggregate_cmd "$JOBS")

[ "${PREPARE:-1}" = "1" ] && bash scripts/cluster/prepare_all.sh "$JOBS"   # data + splits, once

mkdir -p logs_slurm
ARRAY_ID=$(sbatch --parsable ${EXTRA[@]+"${EXTRA[@]}"} --job-name=lso --array="1-$N%$MAX_PARALLEL" \
  --cpus-per-task="$CPUS" --mem="$MEM" --time="$TIME" --output=logs_slurm/%x_%A_%a.out \
  --wrap="$SETUP && bash scripts/cluster/run_job.sh \$SLURM_ARRAY_TASK_ID $JOBS")
ARRAY_ID=${ARRAY_ID%%;*}
AGG_ID=$(sbatch --parsable ${EXTRA[@]+"${EXTRA[@]}"} --job-name=lso_aggregate --dependency="afterany:$ARRAY_ID" \
  --cpus-per-task=1 --mem=2G --time=00:20:00 --output=logs_slurm/%x_%j.out \
  --wrap="$SETUP && $AGG_CMD")
echo "submitted array $ARRAY_ID ($N runs, at most $MAX_PARALLEL at once) and aggregation ${AGG_ID%%;*}: $AGG_CMD"
echo "follow: squeue -u \$USER ; logs in logs_slurm/ ; failed runs can be resubmitted (finished steps are skipped)"
