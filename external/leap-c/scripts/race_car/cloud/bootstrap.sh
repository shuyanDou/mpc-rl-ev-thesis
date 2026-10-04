#!/usr/bin/env bash
# =============================================================================
# bootstrap.sh -- provision a fresh Ubuntu (22.04/24.04) x86-64 cloud VM to run
# the leap-c race_car SAC-FOP example. Idempotent-ish: safe to re-run.
#
# It:
#   1. installs OS build deps
#   2. clones acados @ the EXACT commit this project was built against and
#      rebuilds it with OpenMP (ACADOS_NUM_THREADS=1 -> clean batch parallelism)
#   3. creates a Python venv, installs CPU torch + pinned deps
#   4. installs acados_template (editable) and leap-c (editable, from the bundle)
#
# Assumes the leap-c source bundle has already been extracted to $LEAPC_DIR
# (see README.md -> "make_bundle.sh" + scp).
#
# Usage:   bash bootstrap.sh
# Override paths with env vars, e.g.:  LEAPC_DIR=$HOME/leapc bash bootstrap.sh
# =============================================================================
set -euo pipefail

# --- paths (override via env) -------------------------------------------------
LEAPC_DIR="${LEAPC_DIR:-$HOME/leapc}"          # extracted leap-c bundle
ACADOS_DIR="${ACADOS_DIR:-$HOME/acados}"       # acados clone/build
VENV_DIR="${VENV_DIR:-$HOME/leapc-venv}"
ACADOS_COMMIT="e0759960cae76e4f2e8177cf2866a6ab088f4e86"   # v0.5.4-6, matches local
NPROC="$(nproc)"

echo "=============================================================="
echo " leap-c race_car cloud bootstrap"
echo "   LEAPC_DIR = $LEAPC_DIR"
echo "   ACADOS_DIR= $ACADOS_DIR"
echo "   VENV_DIR  = $VENV_DIR"
echo "   nproc     = $NPROC"
echo "=============================================================="

if [[ ! -d "$LEAPC_DIR/leap_c" ]]; then
  echo "ERROR: $LEAPC_DIR does not look like the extracted leap-c bundle" >&2
  echo "       (expected $LEAPC_DIR/leap_c/ to exist). Extract the bundle first." >&2
  exit 1
fi

# --- 1. OS deps ---------------------------------------------------------------
echo "[1/4] installing OS packages (needs sudo)..."
sudo apt-get update -y
sudo apt-get install -y --no-install-recommends \
  build-essential cmake git ca-certificates \
  python3 python3-venv python3-dev python3-pip \
  libgomp1 ffmpeg tmux rsync

# leap-c requires python >=3.11. Ubuntu 24.04 ships 3.12 (good); 22.04 ships 3.10 (too old).
PYBIN="$(command -v "${PYBIN_OVERRIDE:-python3}")"
PYVER="$("$PYBIN" -c 'import sys; print("%d.%d"%sys.version_info[:2])')"
echo "     python = $PYVER ($PYBIN)"
if ! "$PYBIN" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] >= (3,11) else 1)'; then
  echo "ERROR: $PYBIN is $PYVER but leap-c needs >=3.11." >&2
  echo "       Use an Ubuntu 24.04 image, or install python3.11:" >&2
  echo "         sudo add-apt-repository -y ppa:deadsnakes/ppa" >&2
  echo "         sudo apt-get install -y python3.11 python3.11-venv python3.11-dev" >&2
  echo "       then re-run:  PYBIN_OVERRIDE=python3.11 bash bootstrap.sh" >&2
  exit 1
fi

# --- 2. acados (clone + build with OpenMP) ------------------------------------
if [[ ! -f "$ACADOS_DIR/lib/libacados.so" ]]; then
  echo "[2/4] cloning + building acados @ $ACADOS_COMMIT ..."
  if [[ ! -d "$ACADOS_DIR/.git" ]]; then
    git clone https://github.com/acados/acados.git "$ACADOS_DIR"
  fi
  cd "$ACADOS_DIR"
  git fetch --all --tags || true
  git checkout "$ACADOS_COMMIT"
  git submodule update --init --recursive
  mkdir -p build
  cd build
  # OpenMP ON + ACADOS_NUM_THREADS=1: each OCP solve runs single-threaded, and the
  # batch solver parallelizes ACROSS the batch (controlled at runtime by
  # --num-threads). This is the acados-recommended setup for batch solving.
  cmake -DACADOS_WITH_OPENMP=ON \
        -DACADOS_NUM_THREADS=1 \
        -DACADOS_INSTALL_DIR="$ACADOS_DIR" \
        -DBLASFEO_TARGET=X64_AUTOMATIC \
        -DCMAKE_BUILD_TYPE=Release \
        ..
  make -j"$NPROC" install
  echo "     acados built. OpenMP link check:"
  ldd "$ACADOS_DIR/lib/libacados.so" | grep -i gomp || echo "     WARNING: libgomp not linked!"
else
  echo "[2/4] acados already built at $ACADOS_DIR (skipping)."
fi

# recreate the symlink leap-c expects (external/acados -> the clone)
mkdir -p "$LEAPC_DIR/external"
ln -sfn "$ACADOS_DIR" "$LEAPC_DIR/external/acados"

# --- 3. python venv + deps ----------------------------------------------------
echo "[3/4] creating venv + installing python deps..."
if [[ ! -d "$VENV_DIR" ]]; then
  "$PYBIN" -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
pip install --upgrade pip wheel

# CPU torch (matches local torch 2.6.0, CPU build)
pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0"
# pinned rest
pip install -r "$LEAPC_DIR/scripts/race_car/cloud/requirements-cloud.txt"

# --- 4. editable installs -----------------------------------------------------
echo "[4/4] installing acados_template + leap-c (editable)..."
pip install -e "$ACADOS_DIR/interfaces/acados_template"
pip install -e "$LEAPC_DIR" --no-deps   # deps already pinned above

echo "=============================================================="
echo " DONE. Sanity check:"
export ACADOS_SOURCE_DIR="$ACADOS_DIR"
export LD_LIBRARY_PATH="$ACADOS_DIR/lib:${LD_LIBRARY_PATH:-}"
python - <<'PY'
import leap_c, torch, casadi, acados_template
print("  leap_c OK, torch", torch.__version__, "casadi", casadi.__version__)
PY
echo ""
echo " Next: launch training with"
echo "     bash $LEAPC_DIR/scripts/race_car/cloud/launch.sh"
echo "=============================================================="
