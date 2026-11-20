#!/usr/bin/env bash
# PROTOCOL.md on one machine, unattended:
#
#   systemd-run --user --unit=exp-mismatch-chain --collect --quiet -- bash ~/thesis/formal/mpcc_mismatch_map/chain.sh
#
# Waits for the test-start evaluation chain (exp-test60-chain) to end, then: reconcile (nominal car
# = the z = 100 map, bitwise; stops otherwise) -> coarse map (16 shards taking (car, mu) blocks
# from a claims directory) -> refine plan -> refine (16 shards) -> select -> test (16 shards) ->
# aggregate. Every job is single-threaded. Being an exp-* unit itself, the chain keeps
# gce/stop_when_idle.sh from stopping the VM while it runs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
E=mpcc_mismatch_map
L="$repo/formal/launch.sh"
PY="$repo/.venv/bin/python"
cd "$repo"
n=16
out=${FORMAL_OUTPUT:-$repo/output/formal}/$E

wait_for() {  # wait_for UNIT_GLOB
    sleep 30
    while [ -n "$(systemctl --user list-units "$1" --state=active --no-legend)" ]; do sleep 30; done
}
finished() { grep -q '"status": "finished"' "$1"; }
shards() {  # shards STAGE
    for ((i = 0; i < n; i++)); do
        s="$1_shard$(printf %02d $i)of$(printf %02d $n)"
        bash "$L" "$E" "$s" 4G -- "$PY" -m formal.mpcc_mismatch_map.map3 --stage "$1" --shard "$i/$n"
        sleep 1
    done
    wait_for "exp-formal-$E-$1_shard*"
    for ((i = 0; i < n; i++)); do
        finished "$out/$1_shard$(printf %02d $i)of$(printf %02d $n)/manifest.json" || { echo "$1 shard $i failed"; exit 1; }
    done
    echo "$1 done $(date -Is)"
}
step() {  # step STAGE  (one quick job)
    bash "$L" "$E" "$1" 4G -- "$PY" -m formal.mpcc_mismatch_map.map3 --stage "$1"
    wait_for "exp-formal-$E-$1.service"
}

mkdir -p "$out"
wait_for "exp-test60-chain*"
echo "mismatch chain start $(date -Is)"
step reconcile
finished "$out/reconcile/manifest.json" || { echo "reconcile not bitwise; stopping $(date -Is)"; exit 1; }
mkdir "$out/coarse_claims"            # fails if it exists: a formal run is never resumed
shards coarse
step refine_plan
[ -f "$out/refine_plan/plan.json" ] || { echo "refine plan failed"; exit 1; }
shards refine
step select
[ -f "$out/select/select.json" ] || { echo "select failed"; exit 1; }
shards test
step aggregate
echo "mismatch chain done $(date -Is)"
