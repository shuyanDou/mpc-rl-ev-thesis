#!/usr/bin/env bash
# Start the four Q[0] sweep runs as detached jobs that together use CORES single-threaded
# workers. The split follows the number of laps per run, so the four finish at about the
# same time (about 25 min on 16 cores).
#
#   bash formal/nmpc_q0_sweeps/launch_sweeps.sh 16
#
# Results: output/formal/nmpc_q0_sweeps/{fixed,fixed_above_box,schedule,per_vehicle}/
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cores=${1:-$(nproc)}
(( cores >= 4 )) || { echo "need at least 4 cores" >&2; exit 2; }

# share of the cores per run: fixed 3, above box 1, schedule 7, per vehicle 5 (of 16)
w_fixed=$(( cores * 3 / 16 > 0 ? cores * 3 / 16 : 1 ))
w_above=$(( cores / 16 > 0 ? cores / 16 : 1 ))
w_pv=$(( cores * 5 / 16 > 0 ? cores * 5 / 16 : 1 ))
w_sched=$(( cores - w_fixed - w_above - w_pv ))
echo "workers: fixed $w_fixed, above box $w_above, schedule $w_sched, per vehicle $w_pv"

launch() {  # run name, workers, sweep args...
    local run=$1 workers=$2; shift 2
    bash "$here/../launch.sh" nmpc_q0_sweeps "$run" "$(( workers + 2 ))G" -- \
        python -m formal.nmpc_q0_sweeps.sweep --run-name "$run" --workers "$workers" "$@"
    sleep 2
}
launch fixed "$w_fixed" --sweep fixed
launch fixed_above_box "$w_above" --sweep fixed --q0-grid 0.175:0.25:0.005
launch schedule "$w_sched" --sweep schedule
launch per_vehicle "$w_pv" --sweep per_vehicle
