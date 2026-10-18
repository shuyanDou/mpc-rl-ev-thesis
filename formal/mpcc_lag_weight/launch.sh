#!/usr/bin/env bash
# Start the 16 jobs of PROTOCOL.md on this machine (laptop or VM), each a detached,
# memory-capped formal job (formal/launch.sh), one thread each. Run from ~/thesis.
#
#   bash formal/mpcc_lag_weight/launch.sh          # reconcile + 5 mu x 3 shards
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
L="$here/../launch.sh"
E=mpcc_lag_weight
n=3

bash "$L" "$E" reconcile 3G -- python -m formal.mpcc_lag_weight.sweep --stage reconcile
for mu in 0.0 0.10 0.20 0.241 0.35; do
    t=$(python3 -c "print(f'{float(\"$mu\"):g}'.replace('.', 'p'))")
    for ((i = 0; i < n; i++)); do
        sleep 1
        bash "$L" "$E" "sweep_mu${t}_shard$(printf %02d $i)of$(printf %02d $n)" 3G -- \
            python -m formal.mpcc_lag_weight.sweep --stage run --mu "$mu" --shard "$i/$n"
    done
done
