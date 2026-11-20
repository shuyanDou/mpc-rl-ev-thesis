#!/usr/bin/env bash
# PROTOCOL.md, supplement 2026-11-20 (b), on one machine, unattended:
#
#   systemd-run --user --unit=exp-test60-chain --collect --quiet -- bash ~/thesis/formal/mpcc_two_param/chain_test60.sh
#
# plan (validation files only) -> reconcile (bitwise against the validation and map laps; the chain
# stops on any difference) -> 16 single-threaded shards -> aggregate. Being an exp-* unit itself,
# the chain keeps gce/stop_when_idle.sh from stopping the VM while it runs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
E=mpcc_two_param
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

echo "test60 chain start $(date -Is)"
for arm in zop_state zop_global; do for k in 0 1 2; do
    finished "$out/${arm}_seed$k/manifest.json" || { echo "${arm}_seed$k not finished"; exit 1; }
done; done
for arm in fop_state fop_global; do for k in 0 1 2; do
    finished "$out/${arm}_seed${k}_100k/manifest.json" || { echo "${arm}_seed${k}_100k not finished"; exit 1; }
done; done

bash "$L" "$E" test60_plan 2G -- "$PY" -m formal.mpcc_two_param.test60 --stage plan
wait_for "exp-formal-$E-test60_plan*"
[ -f "$out/test60_plan/plan.json" ] || { echo "plan failed $(date -Is)"; exit 1; }

bash "$L" "$E" test60_reconcile 4G -- "$PY" -m formal.mpcc_two_param.test60 --stage reconcile
wait_for "exp-formal-$E-test60_reconcile*"
finished "$out/test60_reconcile/manifest.json" || { echo "reconcile not bitwise; stopping $(date -Is)"; exit 1; }
echo "reconcile bitwise $(date -Is)"

for ((i = 0; i < n; i++)); do
    s="test60_shard$(printf %02d $i)of$(printf %02d $n)"
    bash "$L" "$E" "$s" 4G -- "$PY" -m formal.mpcc_two_param.test60 --stage run --shard "$i/$n"
    sleep 1
done
wait_for "exp-formal-$E-test60_shard*"

bash "$L" "$E" test60_aggregate 4G -- "$PY" -m formal.mpcc_two_param.test60 --stage aggregate
wait_for "exp-formal-$E-test60_aggregate*"
echo "test60 chain done $(date -Is)"
