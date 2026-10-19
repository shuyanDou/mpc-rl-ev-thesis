#!/usr/bin/env bash
# Start the three runs of PROTOCOL.md on this machine (seed 0 of each arm), each a detached,
# memory-capped formal job (formal/launch.sh). Run from ~/thesis.
#
#   bash formal/mpcc_two_param/launch.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
L="$here/../launch.sh"
E=mpcc_two_param

bash "$L" "$E" fop_state_seed0 8G -- python -m formal.mpcc_two_param.train2 \
    --algo fop --actor state --seed 0 --threads 4
sleep 2
for actor in state global; do
    bash "$L" "$E" "zop_${actor}_seed0" 6G -- python -m formal.mpcc_two_param.train2 \
        --algo zop --actor "$actor" --seed 0 --threads 1
    sleep 2
done
