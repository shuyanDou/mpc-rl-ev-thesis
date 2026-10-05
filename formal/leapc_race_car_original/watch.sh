#!/usr/bin/env bash
# Pull the leap-c original race-car run from thesis-vm3 and print its progress.
#
#   bash formal/leapc_race_car_original/watch.sh            # run seed0
#   bash formal/leapc_race_car_original/watch.sh seed0_val25k_stopped
#
# Validation lap times, completed laps, training-lap summary and the weights the actor has
# moved; figure in gce_results/thesis-vm3/formal/leapc_race_car_original/<run>/progress.png
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
run=${1:-seed0}
export PATH=$HOME/google-cloud-sdk/bin:$PATH
VM=thesis-vm3 ZONE=europe-west4-a bash "$repo/gce/pull_results.sh" --formal leapc_race_car_original \
    > /dev/null
cd "$repo"
set +u; source activate.sh > /dev/null 2>&1; set -u
python -m formal.leapc_race_car_original.progress \
    "gce_results/thesis-vm3/formal/leapc_race_car_original/$run" 2>&1 | grep -viE "warn"
