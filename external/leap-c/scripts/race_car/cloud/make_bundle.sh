#!/usr/bin/env bash
# =============================================================================
# make_bundle.sh -- run LOCALLY (on Shuyan's machine) to package the leap-c
# source tree, INCLUDING the uncommitted race_car reproduction, into a single
# tarball for transfer to the cloud VM.
#
# A plain `git clone` on the VM would miss all the local (staged + working-tree)
# edits, so we ship the actual working tree instead. acados is NOT included
# (it's rebuilt on the VM from the pinned commit); build artifacts, outputs and
# caches are excluded to keep the tarball small.
#
# Usage:   bash make_bundle.sh [OUTPUT_TARBALL]
#   default output: ~/leapc-bundle.tar.gz
# =============================================================================
set -euo pipefail

SRC="${SRC:-/home/shuyan/thesis/external/leap-c}"
OUT="${1:-$HOME/leapc-bundle.tar.gz}"

if [[ ! -d "$SRC/leap_c" ]]; then
  echo "ERROR: $SRC does not look like the leap-c repo" >&2
  exit 1
fi

echo "packaging $SRC -> $OUT ..."
tar --exclude-vcs \
    --exclude='./external/acados' \
    --exclude='./external' \
    --exclude='./output' \
    --exclude='./.venv' \
    --exclude='./venv' \
    --exclude='*/__pycache__' \
    --exclude='*.pyc' \
    --exclude='*/c_generated_code' \
    --exclude='./**/build' \
    --exclude='./docs/_build' \
    --exclude='./docs/build' \
    --exclude='./.pytest_cache' \
    --exclude='./.ruff_cache' \
    --exclude='./.mypy_cache' \
    --exclude='*.egg-info' \
    -czf "$OUT" -C "$SRC" .

echo ""
echo "bundle created: $OUT"
du -h "$OUT" | awk '{print "  size: "$1}'
echo ""
echo "Next: copy it to the VM and extract, e.g."
echo "    scp \"$OUT\" USER@VM_IP:~/"
echo "    ssh USER@VM_IP 'mkdir -p ~/leapc && tar -xzf ~/leapc-bundle.tar.gz -C ~/leapc'"
echo "    # then also copy this cloud/ dir is already inside the bundle:"
echo "    ssh USER@VM_IP 'bash ~/leapc/scripts/race_car/cloud/bootstrap.sh'"
