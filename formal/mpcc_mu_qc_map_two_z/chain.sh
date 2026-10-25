#!/usr/bin/env bash
# PROTOCOL.md on one machine, unattended. Run from anywhere:
#
#   systemd-run --user --unit=exp-maptwoz-chain --collect --quiet -- bash ~/thesis/formal/mpcc_mu_qc_map_two_z/chain.sh
#
# The reconcile (z = 100 repeats section 11 bitwise), then 16 shards that take (z, mu) blocks from a
# shared claims directory until none is left, then wait. Being an exp-* unit itself, the chain keeps
# gce/stop_when_idle.sh from stopping the VM while the shards run. Every job is single-threaded.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
E=mpcc_mu_qc_map_two_z
L="$repo/formal/launch.sh"
PY="$repo/.venv/bin/python"
cd "$repo"
n=16
out=${FORMAL_OUTPUT:-$repo/output/formal}/$E

wait_for() {  # wait_for UNIT_GLOB
    sleep 30
    # not `systemctl ... | grep -q .` (broken pipe under pipefail ends the loop early, 2026-10-18)
    while [ -n "$(systemctl --user list-units "$1" --state=active --no-legend)" ]; do sleep 30; done
}

bash "$L" "$E" reconcile 3G -- "$PY" -m formal.mpcc_mu_qc_map_two_z.map2 --stage reconcile
wait_for "exp-formal-$E-reconcile*"
if ! grep -q '"status": "finished"' "$out/reconcile/manifest.json"; then
    echo "reconcile did not repeat section 11 bitwise; stopping $(date -Is)"; exit 1
fi
echo "reconcile done $(date -Is)"
mkdir "$out/claims"            # fails if it exists: a formal run is never resumed
for ((i = 0; i < n; i++)); do
    bash "$L" "$E" "run_shard$(printf %02d $i)of$(printf %02d $n)" 4G -- \
        "$PY" -m formal.mpcc_mu_qc_map_two_z.map2 --stage run --shard "$i/$n"
    sleep 1
done
wait_for "exp-formal-$E-run_shard*"
echo "chain done $(date -Is)"
