#!/usr/bin/env bash
# Start the next seed of one configuration on this machine as soon as the previous seed's run
# has finished, so the two seeds of a configuration never run at the same time.
#
#   bash formal/mpcc_nominal_training/chain_next_seed.sh CONFIG            # seed 0 -> seed 1
#   BATCH_THREADS=8 bash formal/mpcc_nominal_training/chain_next_seed.sh state_alpha0
#
# It detaches itself as the systemd user unit exp-chain-CONFIG-seed1, so gce/stop_when_idle.sh
# keeps the VM on while it waits. The next run starts only if the previous manifest.json says
# "finished"; otherwise the reason is in `journalctl --user -u exp-chain-CONFIG-seed1`.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
config=$1; from=${2:-0}; to=${3:-1}
if [[ ${4:-} != watch ]]; then
    systemd-run --user --unit="exp-chain-${config}-seed${to}" --collect --quiet \
        --setenv=BATCH_THREADS="${BATCH_THREADS:-4}" \
        -- bash "$(realpath "$0")" "$config" "$from" "$to" watch
    echo "queued ${config} seed ${to} after seed ${from} (unit exp-chain-${config}-seed${to})"
    exit 0
fi

unit="exp-formal-mpcc_nominal_training-${config}_seed${from}"
for _ in $(seq 1 60); do   # the previous run may still be starting
    systemctl --user is-active --quiet "$unit" && break
    sleep 10
done
while systemctl --user is-active --quiet "$unit"; do sleep 60; done

manifest="${FORMAL_OUTPUT:-$repo/output/formal}/mpcc_nominal_training/${config}_seed${from}/manifest.json"
status=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["status"])' "$manifest" \
         2>/dev/null || echo missing)
echo "$(date -Is) ${config} seed ${from} ended with status ${status}"
if [[ $status != finished ]]; then
    echo "not starting seed ${to}"
    exit 1
fi
cd "$repo"
bash formal/mpcc_nominal_training/launch_runs.sh "$to" "$config"
