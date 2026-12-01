#!/usr/bin/env bash
# Download the data and build the splits of every configuration of a job file, once, before
# launching runs in parallel. Needs internet the first time (often only on the login node).
#   bash scripts/cluster/prepare_all.sh [jobs file]
set -euo pipefail
cd "$(dirname "$0")/../.."
JOBS=${1:-scripts/cluster/jobs_mednist.txt}
source scripts/cluster/common.sh
for CFG in $(job_lines "$JOBS" | awk '{print $1}' | sort -u); do
  OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} python scripts/prepare_data.py --config "$CFG"
done
