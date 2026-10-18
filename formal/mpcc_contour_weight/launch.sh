#!/usr/bin/env bash
# Start the 15 jobs of PROTOCOL.md on this machine (laptop or VM), each a detached,
# memory-capped formal job (formal/launch.sh), one thread each. Run from ~/thesis.
#
#   bash formal/mpcc_contour_weight/launch.sh          # reconcile + 2 mu x 7 shards
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
L="$here/../launch.sh"
E=mpcc_contour_weight
n=7

bash "$L" "$E" reconcile 3G -- python -m formal.mpcc_contour_weight.sweep --stage reconcile
for mu in 0.0 0.10; do
    t=$(python3 -c "print(f'{float(\"$mu\"):g}'.replace('.', 'p'))")
    for ((i = 0; i < n; i++)); do
        sleep 1
        bash "$L" "$E" "sweep_mu${t}_shard$(printf %02d $i)of$(printf %02d $n)" 3G -- \
            python -m formal.mpcc_contour_weight.sweep --stage run --mu "$mu" --shard "$i/$n"
    done
done
