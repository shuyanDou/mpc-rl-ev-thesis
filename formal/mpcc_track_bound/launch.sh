#!/usr/bin/env bash
# Start the jobs of one phase of PROTOCOL.md on this machine (laptop or VM), each as a detached,
# memory-capped formal job (formal/launch.sh). Run from ~/thesis.
#
#   bash formal/mpcc_track_bound/launch.sh phase1          # 10 configurations x 2 shards
#   bash formal/mpcc_track_bound/launch.sh phase1b CFG...  # step 1b: CFG with max_iter 400
#   bash formal/mpcc_track_bound/launch.sh phase1r2        # second round: 4 MPC bounds x 4 shards
#   bash formal/mpcc_track_bound/launch.sh phase2          # after `prize --stage plan`
#   bash formal/mpcc_track_bound/launch.sh hand_ext        # only if select_hand asks for it
#   bash formal/mpcc_track_bound/launch.sh hand_test       # after `prize --stage select_hand`
#   bash formal/mpcc_track_bound/launch.sh train3z         # phase 3z: SAC-ZOP x 2 actors x 3 seeds, entropy in z
#   bash formal/mpcc_track_bound/launch.sh eval3z          # phase 3z test laps, after `eval3 --set p3z --stage plan`
#   bash formal/mpcc_track_bound/launch.sh train3np        # SAC-FOP without pair loss x 2 actors, seed 0, 100k, CPUs 8-15
#
# Every job is single-threaded (one batch-solver thread, OMP_NUM_THREADS=1).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
L="$here/../launch.sh"
E=mpcc_track_bound
phase=${1:?phase}; shift || true

shards() {  # shards STAGE_NAME N MEM -- python -m ... (the shard flag is appended)
    local name=$1 n=$2 mem=$3; shift 4
    for ((i = 0; i < n; i++)); do
        bash "$L" "$E" "${name}_shard$(printf %02d $i)of$(printf %02d $n)" "$mem" -- \
            "$@" --shard "$i/$n"
        sleep 1
    done
}

configs=(z0p1_smooth z0p1_tight z10_smooth z10_tight z30_smooth z30_tight
         z100_smooth z100_tight z1000_smooth z1000_tight)

case $phase in
    phase1)
        for c in "${configs[@]}"; do
            shards "tune_$c" 2 3G -- python -m formal.mpcc_track_bound.tune --stage run --config "$c"
        done
        ;;
    phase1b)
        for c in "$@"; do
            shards "tune_${c}_it400" 2 3G -- python -m formal.mpcc_track_bound.tune --stage run \
                --config "${c}_it400"
        done
        ;;
    phase1r2)   # second round (Shuyan 2026-10-12): slack weight 100, tau 1e-3, MPC bound 0.12/0.11/0.10/0.09
        for c in z100_smooth z100_smooth_b0p11 z100_smooth_b0p10 z100_smooth_b0p09; do
            shards "tune2_$c" 4 3G -- python -m formal.mpcc_track_bound.tune2 --stage run --config "$c"
        done
        ;;
    phase2)
        shards const 10 3G -- python -m formal.mpcc_track_bound.prize --stage const
        shards hand_val 4 3G -- python -m formal.mpcc_track_bound.prize --stage hand_val
        for r in old_const old_hand old_alpha0 old_e6 new_alpha0 new_e6; do
            bash "$L" "$E" "ref_${r}_shard00of01" 4G -- \
                python -m formal.mpcc_track_bound.prize --stage ref --ref "$r" --shard 0/1
            sleep 1
        done
        ;;
    phase2b)    # Shuyan 2026-10-12, after phase 2: constants 0.355-0.450 and 32 schedules around 0.35
        shards const_ext 10 3G -- python -m formal.mpcc_track_bound.prize2 --stage const_ext
        shards hand2_val 6 3G -- python -m formal.mpcc_track_bound.prize2 --stage hand2_val
        ;;
    hand2_test)
        shards hand2_test 2 3G -- python -m formal.mpcc_track_bound.prize2 --stage hand2_test
        ;;
    pairs3)     # phase 3 pair data on the chosen platform
        shards pairs3 10 3G -- python -m formal.mpcc_track_bound.pairs3 --stage run
        ;;
    train3)     # phase 3 runs, e.g. `train3 fop_state_seed0 zop_global_seed2`; SAC-FOP 4 batch-solver
                # threads (its batch solves keep ~4 cores busy anyway), SAC-ZOP 1 (no batch solve)
        for run in "$@"; do
            algo=${run%%_*}; rest=${run#*_}; actor=${rest%_seed*}; seed=${run##*_seed}
            threads=1; [[ $algo == fop ]] && threads=4
            bash "$L" "$E" "p3_${run}" 8G -- python -m formal.mpcc_track_bound.train3 \
                --algo "$algo" --actor "$actor" --seed "$seed" --threads "$threads"
            sleep 2
        done
        ;;
    train3_waves)   # wave 1 now; wave 2 once wave 1's SAC-FOP runs have ended (thesis-vm, 16 cores)
        bash "$here/launch.sh" train3 fop_state_seed0 fop_state_seed1 fop_state_seed2 \
            zop_state_seed0 zop_state_seed1 zop_state_seed2 zop_global_seed0
        systemd-run --user --unit=exp-p3-wave2 --collect --quiet -- bash -c '
            while systemctl --user list-units "exp-formal-mpcc_track_bound-p3_fop_state_*" --state=active --no-legend | grep -q .; do sleep 120; done
            bash '"$here/launch.sh"' train3 fop_global_seed0 fop_global_seed1 fop_global_seed2 zop_global_seed1 zop_global_seed2'
        echo "wave 2 queued (unit exp-p3-wave2)"
        ;;
    train3z)    # phase 3z (Shuyan 2026-10-13): the six SAC-ZOP runs again with the entropy in z, 1 thread each
        for actor in state global; do
            for seed in 0 1 2; do
                bash "$L" "$E" "p3z_zop_${actor}_seed${seed}" 8G -- python -m formal.mpcc_track_bound.train3 \
                    --algo zop --actor "$actor" --seed "$seed" --threads 1 --entropy-coord z
                sleep 2
            done
        done
        ;;
    train3np)   # Shuyan 2026-10-18: SAC-FOP without the pair loss, both actors, seed 0, 100 000 steps;
                # 4 batch-solver threads each, both pinned to CPUs ${CPUS:-8-15} so that the two runs
                # never use more than 8 of thesis-vm's 16 cores
        for actor in state global; do
            bash "$L" "$E" "p3_fop_nopair_${actor}_seed0" 8G -- taskset -c "${CPUS:-8-15}" \
                python -m formal.mpcc_track_bound.train3 --algo fop --actor "$actor" --seed 0 \
                --threads 4 --pair-weight 0 --steps 100000
            sleep 2
        done
        ;;
    eval3z)     # after `eval3 --set p3z --stage plan`
        shards eval3z 16 3G -- python -m formal.mpcc_track_bound.eval3 --set p3z --stage run
        ;;
    hand_ext)
        shards hand_ext 4 3G -- python -m formal.mpcc_track_bound.prize --stage hand_ext
        ;;
    hand_test)
        shards hand_test 2 3G -- python -m formal.mpcc_track_bound.prize --stage hand_test
        ;;
    *) sed -n '2,13p' "$0"; exit 2 ;;
esac
