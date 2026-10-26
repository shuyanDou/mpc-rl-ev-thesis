#!/usr/bin/env bash
# PROTOCOL.md, supplement of 2026-10-26: the two SAC-FOP runs to 100 000 steps (seed 0), each a
# detached, memory-capped formal job (formal/launch.sh). Run from ~/thesis.
#
#   bash formal/mpcc_two_param/launch_fop100k.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
L="$here/../launch.sh"
E=mpcc_two_param

for actor in state global; do
    bash "$L" "$E" "fop_${actor}_seed0_100k" 8G -- python -m formal.mpcc_two_param.train2 \
        --algo fop --actor "$actor" --seed 0 --threads 4 --steps 100000 --run-name "fop_${actor}_seed0_100k"
    sleep 2
done
