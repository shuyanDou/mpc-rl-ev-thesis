#!/usr/bin/env bash
# Phase 3z on one machine, unattended (PROTOCOL.md, phase 3z). Run from ~/thesis:
#
#   systemd-run --user --unit=exp-p3z-chain --collect --quiet -- bash ~/thesis/formal/mpcc_track_bound/chain3z.sh
# (an absolute path: systemd-run does not start in ~/thesis)
#
# Starts the six SAC-ZOP runs (entropy in z), waits for them, writes the test plan from their
# validations, runs the test laps in 16 shards, waits, and aggregates. Being an exp-* unit itself,
# the chain keeps gce/stop_when_idle.sh from powering the VM off until the summary is written.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
E=mpcc_track_bound
L="$repo/formal/launch.sh"
PY="$repo/.venv/bin/python"
cd "$repo"

wait_for() {  # wait_for UNIT_GLOB
    sleep 30
    while systemctl --user list-units "$1" --state=active --no-legend | grep -q .; do sleep 60; done
}

bash "$here/launch.sh" train3z
wait_for "exp-formal-$E-p3z_*"
bash "$L" "$E" eval3z_plan 3G -- "$PY" -m formal.mpcc_track_bound.eval3 --set p3z --stage plan
wait_for "exp-formal-$E-eval3z_plan*"
bash "$here/launch.sh" eval3z
wait_for "exp-formal-$E-eval3z_shard*"
bash "$L" "$E" eval3z_aggregate 3G -- "$PY" -m formal.mpcc_track_bound.eval3 --set p3z --stage aggregate
wait_for "exp-formal-$E-eval3z_aggregate*"
echo "phase 3z chain done $(date -Is)"
