#!/usr/bin/env bash
# =============================================================================
# launch.sh -- run the FULL 500k race_car SAC-FOP training (original params).
#
# Run this INSIDE tmux so it survives an SSH disconnect:
#     tmux new -s train
#     bash scripts/race_car/cloud/launch.sh
#     # detach with Ctrl-b then d ; reattach with: tmux attach -t train
#
# The output dir is FIXED, so if the process crashes it can be restarted and
# leap-c's init_run() resumes from the last checkpoint (saved every val_freq =
# 25k steps). This script already auto-restarts on non-zero exit (capped).
# =============================================================================
set -uo pipefail

LEAPC_DIR="${LEAPC_DIR:-$HOME/leapc}"
ACADOS_DIR="${ACADOS_DIR:-$HOME/acados}"
VENV_DIR="${VENV_DIR:-$HOME/leapc-venv}"
SEED="${SEED:-0}"
OUT="${OUT:-$LEAPC_DIR/output/race_car_sac_fop_500k_seed${SEED}}"
NPROC="$(nproc)"
THREADS="${THREADS:-$NPROC}"            # batch-solver threads (main speed lever)
MAX_RETRIES="${MAX_RETRIES:-30}"

export ACADOS_SOURCE_DIR="$ACADOS_DIR"
export LD_LIBRARY_PATH="$ACADOS_DIR/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="$THREADS"
export PYTHONUNBUFFERED=1

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
cd "$LEAPC_DIR"
mkdir -p "$OUT"
LOG="$OUT/run.log"

echo "=============================================================="
echo " race_car SAC-FOP -- FULL 500k run (ORIGINAL upstream params)"
echo "   seed          = $SEED"
echo "   output        = $OUT"
echo "   batch threads = $THREADS  (of $NPROC vCPUs)"
echo "   log           = $LOG"
echo " Params: train_steps=500000 train_start=5000 val_freq=25000"
echo "         batch=256 update_freq=4 gamma=0.995 tau=0.005 variant=fop"
echo "         reward=progress  mismatch: Cm1x0.85 Cr0=Cr2x1.30"
echo "=============================================================="

n=0
while true; do
  echo "[launch] starting run_sac_fop (attempt $((n+1))) at $(date -u +%FT%TZ)" | tee -a "$LOG"
  python scripts/race_car/run_sac_fop.py \
      --seed "$SEED" \
      --with-val \
      --reuse-code \
      --num-threads "$THREADS" \
      --output-path "$OUT" \
      2>&1 | tee -a "$LOG"
  status=${PIPESTATUS[0]}
  if [[ $status -eq 0 ]]; then
    echo "[launch] training finished cleanly (exit 0) at $(date -u +%FT%TZ)" | tee -a "$LOG"
    break
  fi
  n=$((n+1))
  if [[ $n -ge $MAX_RETRIES ]]; then
    echo "[launch] GIVING UP after $n retries (last exit $status)" | tee -a "$LOG"
    break
  fi
  echo "[launch] exited $status; resuming from last checkpoint in 15s [retry $n/$MAX_RETRIES]" | tee -a "$LOG"
  sleep 15
done

echo "[launch] done. Results in: $OUT"
