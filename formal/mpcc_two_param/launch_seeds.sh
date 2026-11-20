#!/usr/bin/env bash
# PROTOCOL.md, supplement of 2026-11-20: seeds 1 and 2 of the four learners in the thesis, with the
# settings of the seed-0 runs (SAC-ZOP 50 000 steps as launch.sh, SAC-FOP 100 000 steps as
# launch_fop100k.sh). Unattended on one 16-core machine; run from anywhere on the VM:
#
#   systemd-run --user --unit=exp-seeds-chain --collect --quiet -- bash ~/thesis/formal/mpcc_two_param/launch_seeds.sh
#
# Packing without oversubscription: three SAC-FOP runs (4 batch-solver threads each, 12 cores) and the
# four SAC-ZOP runs (1 thread each, 4 cores) start at once; the fourth SAC-FOP run starts when every
# SAC-ZOP run has ended. Being an exp-* unit itself, the chain keeps gce/stop_when_idle.sh from
# stopping the VM in between.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
E=mpcc_two_param
L="$repo/formal/launch.sh"
cd "$repo"

fop() {  # fop ACTOR SEED   (= launch_fop100k.sh with another seed)
    bash "$L" "$E" "fop_$1_seed$2_100k" 8G -- python -m formal.mpcc_two_param.train2 \
        --algo fop --actor "$1" --seed "$2" --threads 4 --steps 100000 --run-name "fop_$1_seed$2_100k"
    sleep 2
}
zop() {  # zop ACTOR SEED   (= launch.sh with another seed)
    bash "$L" "$E" "zop_$1_seed$2" 6G -- python -m formal.mpcc_two_param.train2 \
        --algo zop --actor "$1" --seed "$2" --threads 1
    sleep 2
}
wait_for() {  # wait_for UNIT_GLOB
    sleep 30
    # not `systemctl ... | grep -q .` (broken pipe under pipefail ends the loop early, 2026-10-18)
    while [ -n "$(systemctl --user list-units "$1" --state=active --no-legend)" ]; do sleep 30; done
}

echo "chain start $(date -Is)"
fop state 1
fop state 2
fop global 1
for seed in 1 2; do
    for actor in state global; do zop "$actor" "$seed"; done
done
wait_for "exp-formal-$E-zop_*_seed[12]*"
echo "SAC-ZOP seeds 1-2 ended $(date -Is)"
fop global 2
wait_for "exp-formal-$E-fop_*_seed[12]_100k*"
echo "chain done $(date -Is)"
