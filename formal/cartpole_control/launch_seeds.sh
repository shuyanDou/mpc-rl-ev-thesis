#!/usr/bin/env bash
# Start one cartpole SAC-FOP training job per seed, all in parallel (one OpenMP thread each).
#
#   bash formal/cartpole_control/launch_seeds.sh          # seeds 0 1 2 3 4
#   bash formal/cartpole_control/launch_seeds.sh 5 6      # more seeds later
#
# Each run takes about 2.5 h on the laptop. Results: output/formal/cartpole_control/seed<N>/
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
seeds=("$@")
[[ ${#seeds[@]} -gt 0 ]] || seeds=(0 1 2 3 4)
for s in "${seeds[@]}"; do
    bash "$here/../launch.sh" cartpole_control "seed$s" 4G -- \
        python -m formal.cartpole_control.train --seed "$s"
    sleep 2  # stagger the start-up; every job builds its solver in its own temp dir
done
