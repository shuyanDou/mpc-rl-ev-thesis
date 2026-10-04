#!/usr/bin/env bash
# Task-1 round 2: the two pre-registered actor runs (output/exp12/task1_r2/EXPERIMENT_LOG.md §7).
#   A = exp13.md prescription (remedies 1, 2, 4 + start jitter), old reward
#   C = A + --aligned-reward (sub-step |n|>0.17 and fallback are training failures)
#   B = C + frozen sustained-mu safety critic (lambda 10)
# Usage (from scripts/exp12):  bash t1r2_launch_actor_runs.sh A|B|C|both [extra smoke.py args]
set -euo pipefail
cd "$(dirname "$0")"
PY=/home/shuyan/thesis/.venv/bin/python
OUT=../../output/exp12/task1_r2
which=${1:-both}; shift || true

common_args=(
  --stage c --steps 3000 --seed 0 --group p1
  --init-from r1/step_e_pw10
  --actor-chain-verdict r1/step_e_pw10/audit_actor_chain_1000_muactor/verdict.json
  --baseline r1/baseline_fixed_mu_fine
  --alat-mode report --plant-mode nominal --warm-start-mode shifted --solver-profile smooth
  --mu-lo 0.08 --mu-hi 0.14 --mu-start 0.1169
  --lr-pi 1e-4 --actor-terms all
  --pair-data task1/combined_multiscale_v1/smooth/train.jsonl
  --pair-holdout-data task1/combined_multiscale_v1/smooth/holdout.jsonl
  --pair-weight 10 --pair-loss-mode slope
  --cliff-pair-data task1/combined_multiscale_v1/cliff/train.jsonl
  --cliff-pair-holdout-data task1/combined_multiscale_v1/cliff/holdout.jsonl
  --cliff-pair-weight 1.0
  --refresh-every 500 --refresh-states 48 --refresh-h 0.01
  --train-init-jitter --update-freq 1 --actor-start 700 --val-freq 250
)

launch() {
  local tag=$1; shift
  ../race_car/run_capped.sh "t1r2-run${tag}" "$OUT/run${tag}.log" 5G -- \
    $PY smoke.py --name "task1_r2/run${tag}" "${common_args[@]}" "$@"
}

case $which in
  A) launch A "$@" ;;
  C) launch C --aligned-reward "$@" ;;
  B) launch B --aligned-reward --lambda-risk 10 \
       --risk-pretrained task1_r2/risk_v1/risk_model.pt "$@" ;;   # log section 12/19
  B2) launch B2 --aligned-reward --lambda-risk 10 \
       --risk-pretrained task1_r2/risk_v1/risk_model.pt "$@" ;;   # rerun of B after OOM kill
  both) launch A "$@"; sleep 40; launch C --aligned-reward "$@" ;;
  *) echo "usage: $0 A|B|C|both" >&2; exit 2 ;;
esac
