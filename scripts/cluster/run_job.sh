#!/usr/bin/env bash
# Run one line of a job file (see jobs_mednist.txt):  <config> <seed> [overrides] [+m5] [-m4] [-m1]
#   bash scripts/cluster/run_job.sh <line number, 1-based> [jobs file]
# Finished steps are skipped (RESUME=1, default), so a job killed by a time limit can simply be
# resubmitted. RESUME=0 recomputes everything.
set -euo pipefail
cd "$(dirname "$0")/../.."
LINE_NO=${1:?usage: run_job.sh <line number> [jobs file]}
JOBS=${2:-scripts/cluster/jobs_mednist.txt}
source scripts/cluster/common.sh
LINE=$(job_lines "$JOBS" | sed -n "${LINE_NO}p")
if [ -z "$LINE" ]; then echo "no job number $LINE_NO in $JOBS"; exit 1; fi
read -r CONFIG SEED REST <<< "$LINE"
OVR=()
WITH_M5=0
WITH_M4=1
WITH_M1=1
for tok in ${REST:-}; do
  case "$tok" in
    +m5) WITH_M5=1 ;;
    -m4) WITH_M4=0 ;;
    -m1) WITH_M1=0 ;;
    *) OVR+=("$tok") ;;
  esac
done
# one process per job, a few threads each (the networks are small: more threads help little)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}
export MKL_NUM_THREADS=$OMP_NUM_THREADS OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
ARGS=(--config "$CONFIG" "seed=$SEED" ${OVR[@]+"${OVR[@]}"})
RUN_DIR=$(python scripts/print_run_dir.py "${ARGS[@]}")
echo "[job $LINE_NO] $CONFIG seed=$SEED ${OVR[*]:-} | M1=$WITH_M1 M4=$WITH_M4 M5=$WITH_M5 | $OMP_NUM_THREADS threads | $RUN_DIR"

EXP_DIR=$(dirname "$RUN_DIR")
step() {  # step <script> <marker> [marker ...]: files (relative to the run directory) that mark it as done
  local script=$1 done=1 m base
  shift
  base="$RUN_DIR"
  [ "$script" = "prepare_data" ] && base="$EXP_DIR"
  for m in "$@"; do [ -e "$base/$m" ] || done=0; done
  if [ "${RESUME:-1}" = "1" ] && [ "$done" = "1" ]; then
    echo "  skip $script (found $*)"
  else
    echo "  run  $script  $(date +%H:%M:%S)"
    python "scripts/$script.py" "${ARGS[@]}"
  fi
}
step prepare_data      splits.json
step train_vae         checkpoints/vae.pt
step train_variance    checkpoints/variance_rbf.pt
if [ "$WITH_M1" = "1" ]; then step m1_variance results/m1_variance.json; fi
# m2_done.json is written last (runs made before it existed, without the inputs of M6, are redone)
step m2_m3_clustering  results/m2_done.json
if [ "$WITH_M4" = "1" ]; then step m4_interpolation results/m4_summary_median.csv; fi
if [ "$WITH_M5" = "1" ]; then step m5_sensitivity   results/m5_selection.json; fi
echo "[job $LINE_NO] done $(date +%H:%M:%S)"
