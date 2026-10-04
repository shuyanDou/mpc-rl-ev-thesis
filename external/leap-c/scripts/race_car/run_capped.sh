#!/usr/bin/env bash
# Launch a long experiment as a detached, memory-capped systemd user service.
#
#   run_capped.sh NAME LOGFILE [MEM] -- python3 script.py args...
#
#   NAME     unit becomes exp-NAME   (status: systemctl --user status exp-NAME)
#   LOGFILE  stdout+stderr appended here
#   MEM      hard RAM cap, default 5G; swap is disabled for the unit
#
# Why not `setsid nohup ... &`: WSL has ~7.7 GiB and no per-process limit, so one leaking
# python process drags the whole VM into swap-thrash before the kernel OOM killer fires.
# VS Code's server stops answering heartbeats, the window reloads in a loop, and twice
# (2026-09-27 10:41, 14:42) WSL itself went down with it. Under a cgroup cap the kernel
# kills only this unit, immediately, and nothing else notices. Running under the user
# systemd manager also takes the job out of the VS Code / Claude Code process tree, so a
# window reload cannot take it down.
#
#   systemctl --user status exp-NAME      # running? peak memory?
#   systemctl --user stop exp-NAME        # stop it
#   journalctl --user -u exp-NAME         # "oom-kill" here means the cap was hit
set -euo pipefail

if [[ $# -lt 4 ]]; then
    sed -n '2,8p' "$0"; exit 2
fi
name=$1; log=$2; shift 2
mem=5G
if [[ $1 != -- ]]; then mem=$1; shift; fi
[[ $1 == -- ]] || { echo "expected -- before the command" >&2; exit 2; }
shift

unit="exp-${name}"
if systemctl --user is-active --quiet "$unit"; then
    echo "$unit is already running" >&2; exit 1
fi
systemctl --user reset-failed "$unit" 2>/dev/null || true

mkdir -p "$(dirname "$log")"
log=$(realpath "$log")
venv=${VIRTUAL_ENV:-/home/shuyan/thesis/.venv}

systemd-run --user --unit="$unit" --collect --quiet \
    -p MemoryMax="$mem" -p MemorySwapMax=0 \
    -p StandardOutput="append:$log" -p StandardError="append:$log" \
    --working-directory="$PWD" \
    --setenv=VIRTUAL_ENV="$venv" \
    --setenv=PATH="$venv/bin:/usr/local/bin:/usr/bin:/bin" \
    --setenv=PYTHONUNBUFFERED=1 \
    ${OMP_NUM_THREADS:+--setenv=OMP_NUM_THREADS="$OMP_NUM_THREADS"} \
    -- "$@"

echo "started $unit (MemoryMax=$mem) -> $log"
