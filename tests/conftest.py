"""Pytest fixtures/config shared across the suite.

Ensures acados can find its source dir and shared library when tests build an
OCP solver, so the acados-dependent tests run without manually sourcing
``activate.sh`` (LD_LIBRARY_PATH is still best honoured when sourced).
"""

import os
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_ACADOS = _REPO / "external" / "acados"

os.environ.setdefault("ACADOS_SOURCE_DIR", str(_ACADOS))
_lib = str(_ACADOS / "lib")
if _lib not in os.environ.get("LD_LIBRARY_PATH", ""):
    os.environ["LD_LIBRARY_PATH"] = _lib + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: end-to-end tests that train (compile + run several steps)"
    )
