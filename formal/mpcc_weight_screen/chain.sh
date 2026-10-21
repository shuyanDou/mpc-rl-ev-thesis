#!/usr/bin/env bash
# PROTOCOL.md on one machine, unattended. Run from anywhere:
#
#   systemd-run --user --unit=exp-wscreen-chain --collect --quiet -- bash ~/thesis/formal/mpcc_weight_screen/chain.sh
#
# The reconcile (z = 100 repeats section 11 bitwise), then part A (slack weight, 6552 laps) in 16
# shards, wait, then part B (cost weights, 6363 laps) in 16 shards, wait. Being an exp-* unit itself,
# the chain keeps gce/stop_when_idle.sh from stopping the VM between the parts. Every job is
# single-threaded.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
E=mpcc_weight_screen
L="$repo/formal/launch.sh"
PY="$repo/.venv/bin/python"
cd "$repo"
n=16

wait_for() {  # wait_for UNIT_GLOB
    sleep 30
    # not `systemctl ... | grep -q .` (broken pipe under pipefail ends the loop early, 2026-10-18)
    while [ -n "$(systemctl --user list-units "$1" --state=active --no-legend)" ]; do sleep 30; done
}

bash "$L" "$E" reconcile 3G -- "$PY" -m formal.mpcc_weight_screen.screen --stage reconcile
wait_for "exp-formal-$E-reconcile*"
out=${FORMAL_OUTPUT:-$repo/output/formal}/$E
if ! grep -q '"status": "finished"' "$out/reconcile/manifest.json"; then
    echo "reconcile did not repeat section 11 bitwise; stopping $(date -Is)"; exit 1
fi
echo "reconcile done $(date -Is)"
for part in slack cost; do
    for ((i = 0; i < n; i++)); do
        bash "$L" "$E" "${part}_shard$(printf %02d $i)of$(printf %02d $n)" 4G -- \
            "$PY" -m formal.mpcc_weight_screen.screen --stage run --part "$part" --shard "$i/$n"
        sleep 1
    done
    wait_for "exp-formal-$E-${part}_shard*"
    echo "$part done $(date -Is)"
done
echo "chain done $(date -Is)"
