#!/usr/bin/env bash
# Start the jobs of one phase of PROTOCOL.md on this machine (laptop or VM), each as a detached,
# memory-capped formal job (formal/launch.sh). Run from ~/thesis.
#
#   bash formal/mpcc_margin_schedule/launch.sh phase1        # E1/E2 sweep, E3 validation, E4a, E4b
#   bash formal/mpcc_margin_schedule/launch.sh e3test        # after `reeval --stage select`
#   bash formal/mpcc_margin_schedule/launch.sh train RUN...  # e.g. e5a_seed0 e6_seed1
#   bash formal/mpcc_margin_schedule/launch.sh e7            # after `evaluate --stage plan`
#
# phase1 uses 16 single-threaded jobs (sweep 6 shards, e3val 6, pairs_a 2, pairs_b 2), sized so
# that all four stages end at about the same time on 16 cores. Training jobs use 4 batch-solver
# threads each, so at most cores/4 of them per machine.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
L="$here/../launch.sh"
E=mpcc_margin_schedule
phase=${1:?phase}; shift || true

shards() {  # shards STAGE_NAME N MEM -- python -m ... (the shard flag is appended)
    local name=$1 n=$2 mem=$3; shift 4
    for ((i = 0; i < n; i++)); do
        bash "$L" "$E" "${name}_shard$(printf %02d $i)of$(printf %02d $n)" "$mem" -- \
            "$@" --shard "$i/$n"
        sleep 2
    done
}

case $phase in
    phase1)
        shards sweep 6 3G -- python -m formal.mpcc_margin_schedule.sweep --stage run
        shards e3val 6 3G -- python -m formal.mpcc_margin_schedule.reeval --stage val
        shards pairs_a 2 3G -- python -m formal.mpcc_margin_schedule.pairs --kind a --stage run
        shards pairs_b 2 3G -- python -m formal.mpcc_margin_schedule.pairs --kind b --stage run
        ;;
    pairs)   # E4a and E4b alone, 5 shards each (used after the 2-shard start was stopped)
        shards pairs_a 5 3G -- python -m formal.mpcc_margin_schedule.pairs --kind a --stage run
        shards pairs_b 5 3G -- python -m formal.mpcc_margin_schedule.pairs --kind b --stage run
        ;;
    e3test)
        shards e3test 16 3G -- python -m formal.mpcc_margin_schedule.reeval --stage test
        ;;
    train)
        for run in "$@"; do
            config=${run%_seed*}; seed=${run##*_seed}
            bash "$L" "$E" "$run" 8G -- python -m formal.mpcc_margin_schedule.train \
                --config "$config" --seed "$seed" --threads "${BATCH_THREADS:-4}"
            sleep 5
        done
        ;;
    e7)
        # 6G: at 3G five shards were OOM-killed (a worker holds up to three controllers)
        shards e7 16 6G -- python -m formal.mpcc_margin_schedule.evaluate --stage run
        ;;
    *) sed -n '2,14p' "$0"; exit 2 ;;
esac
