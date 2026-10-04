"""Where formal experiments read code from and write results to.

Every formal run writes to   <OUTPUT_ROOT>/<experiment>/<run_name>/
OUTPUT_ROOT defaults to ~/thesis/output/formal (gitignored, synced to the bucket / laptop),
and can be moved with the FORMAL_OUTPUT environment variable.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LEAPC_ROOT = REPO_ROOT / "external" / "leap-c"
ACADOS_ROOT = REPO_ROOT / "external" / "acados"
OUTPUT_ROOT = Path(os.environ.get("FORMAL_OUTPUT", REPO_ROOT / "output" / "formal"))

# Written by gce/push_code.sh on the VM, where ~/thesis has no .git directory.
GCE_CODE_VERSION = REPO_ROOT / "gce_code_version.txt"


def run_dir(experiment: str, run_name: str) -> Path:
    """Output directory of one run, e.g. run_dir("cartpole_control", "seed0")."""
    return OUTPUT_ROOT / experiment / run_name
