#!/usr/bin/env bash
# Start one formal run as a detached, memory-capped job. Same command on the laptop and the VM.
#
#   bash formal/launch.sh EXPERIMENT RUN_NAME [MEM] -- python -m formal.EXPERIMENT.SCRIPT args...
#
#   job     exp-formal-EXPERIMENT-RUN_NAME   (gce/stop_when_idle.sh waits for all exp-* jobs)
#   log     output/formal/EXPERIMENT/RUN_NAME.log, next to the run directory
#   MEM     hard RAM cap of the job, default 4G
#
#   systemctl --user list-units 'exp-formal-*'      # what is running
#   systemctl --user stop exp-formal-EXP-RUN        # stop one job
#
# OMP_NUM_THREADS defaults to 1 per job, so a run's numbers do not depend on how many jobs
# share the machine. ALLOW_DIRTY and FORMAL_OUTPUT are passed through to the job (systemd
# does not inherit the calling shell's environment).
set -euo pipefail

if [[ $# -lt 4 ]]; then
    sed -n '2,15p' "$0"; exit 2
fi
repo=$(cd "$(dirname "$0")/.." && pwd)
exp=$1; run=$2; shift 2
mem=4G
if [[ $1 != -- ]]; then mem=$1; shift; fi
[[ $1 == -- ]] || { echo "expected -- before the command" >&2; exit 2; }
shift

out_root=${FORMAL_OUTPUT:-$repo/output/formal}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export VIRTUAL_ENV=$repo/.venv
cd "$repo"
bash "$repo/external/leap-c/scripts/race_car/run_capped.sh" \
    "formal-$exp-$run" "$out_root/$exp/$run.log" "$mem" -- \
    env ACADOS_SOURCE_DIR="$repo/external/acados" \
        LD_LIBRARY_PATH="$repo/external/acados/lib" \
        FORMAL_OUTPUT="$out_root" \
        ${ALLOW_DIRTY:+ALLOW_DIRTY="$ALLOW_DIRTY"} \
        "$@"
