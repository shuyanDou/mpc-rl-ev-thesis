#!/usr/bin/env bash
# One fresh process per checkpoint (switching checkpoints inside one process exceeded 2.5 GB).
# Usage: bash t1r2_eval_seq.sh RUN "STEP STEP ..." [extra args]
set -eu
cd "$(dirname "$0")"
run=$1; steps=$2; shift 2
for st in $steps; do
  /home/shuyan/thesis/.venv/bin/python t1r2_eval_policy.py --run "$run" --steps "$st" --shard 0/1 "$@"
done
