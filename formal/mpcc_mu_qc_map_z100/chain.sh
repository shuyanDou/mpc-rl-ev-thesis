#!/usr/bin/env bash
# PROTOCOL.md steps 1 and 2 on one machine, unattended. Run from anywhere:
#
#   systemd-run --user --unit=exp-muqcz-chain --collect --quiet -- bash ~/thesis/formal/mpcc_mu_qc_map_z100/chain.sh
#
# The reconcile (old slack weights repeat section 9), then step 1 (seed 0, 576 laps) in 16 shards,
# wait, then step 2 (20 validation starts, 11520 laps) in 16 shards, wait. Being an exp-* unit
# itself, the chain keeps gce/stop_when_idle.sh from stopping the VM before step 2 has started. Every job is single-threaded.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
E=mpcc_mu_qc_map_z100
L="$repo/formal/launch.sh"
PY="$repo/.venv/bin/python"
cd "$repo"
n=16

wait_for() {  # wait_for UNIT_GLOB
    sleep 30
    # not `systemctl ... | grep -q .`: with pipefail, grep -q closing the pipe early makes systemctl
    # fail (broken pipe) and the loop end while units are still active (2026-10-18)
    while [ -n "$(systemctl --user list-units "$1" --state=active --no-legend)" ]; do sleep 30; done
}

bash "$L" "$E" reconcile 3G -- "$PY" -m formal.mpcc_mu_qc_map_z100.map --stage reconcile
for set in seed0 val; do
    for ((i = 0; i < n; i++)); do
        bash "$L" "$E" "${set}_shard$(printf %02d $i)of$(printf %02d $n)" 3G -- \
            "$PY" -m formal.mpcc_mu_qc_map_z100.map --stage run --set "$set" --shard "$i/$n"
        sleep 1
    done
    wait_for "exp-formal-$E-${set}_shard*"
    echo "$set done $(date -Is)"
done
echo "chain done $(date -Is)"
