#!/bin/bash
# Source this file to activate the thesis venv:
#   source ~/thesis/activate.sh
source "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.venv/bin/activate"
export ACADOS_SOURCE_DIR=$HOME/thesis/external/acados
export LD_LIBRARY_PATH=$ACADOS_SOURCE_DIR/lib:$LD_LIBRARY_PATH
