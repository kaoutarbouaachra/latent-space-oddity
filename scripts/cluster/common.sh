# Helpers shared by the cluster scripts (sourced, not executed).
job_lines() { grep -v '^[[:space:]]*#' "$1" | grep -v '^[[:space:]]*$'; }

# Root of the results of a job file (runs/<dataset>), from its first line, for the aggregation.
aggregate_root() {
  local cfg seed rest tok
  read -r cfg seed rest <<< "$(job_lines "$1" | head -1)"
  local args=(--config "$cfg" "seed=$seed")
  for tok in ${rest:-}; do case "$tok" in +m5|-m4|-m1) ;; *) args+=("$tok") ;; esac; done
  dirname "$(dirname "$(python scripts/print_run_dir.py "${args[@]}")")"
}

# Command run once every run of a job file has finished: the line "#! aggregate: <command>" of the
# job file if there is one, otherwise scripts/aggregate.py on the results root.
aggregate_cmd() {
  local cmd
  cmd=$(grep -m1 '^#![[:space:]]*aggregate:' "$1" | sed 's/^#![[:space:]]*aggregate:[[:space:]]*//' || true)
  if [ -n "$cmd" ]; then echo "$cmd"; else echo "python scripts/aggregate.py --root $(aggregate_root "$1")"; fi
}
