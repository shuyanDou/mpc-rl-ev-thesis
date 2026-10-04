#!/usr/bin/env bash
# Start formal MPCC nominal-car training runs: one detached job per configuration, one seed.
#
#   bash formal/mpcc_nominal_training/launch_runs.sh SEED CONFIG [CONFIG ...]
#   bash formal/mpcc_nominal_training/launch_runs.sh 0 state_auto_alpha global_mu_per_lap
#
# Each job uses 4 batch-solver threads (BATCH_THREADS to change; threads never change a result),
# so start at most (cores / 4) jobs per machine. Run names: <config>_seed<SEED>.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
seed=$1; shift
threads=${BATCH_THREADS:-4}
for config in "$@"; do
    bash "$here/../launch.sh" mpcc_nominal_training "${config}_seed${seed}" 8G -- \
        python -m formal.mpcc_nominal_training.train --config "$config" --seed "$seed" \
        --threads "$threads"
    sleep 5  # stagger start-up; every job builds its solvers in private temp dirs
done
