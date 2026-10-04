"""manifest.json: the record that ties one result directory to the exact code that made it.

Written at the start of every formal run and completed at the end. It holds the code version
(git commit on the laptop, gce/push_code.sh's stamp on the VM), the full command line, the
resolved config, package versions and the machine. A formal run refuses to start from code
with uncommitted changes, unless ALLOW_DIRTY=1 (meant for smoke tests only; the diff is then
saved next to the manifest so the run can still be traced).
"""

import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from formal.common.paths import ACADOS_ROOT, GCE_CODE_VERSION, REPO_ROOT

# Only these parts of the repo can change what an experiment computes.
CODE_PATHS = ["formal", "external/leap-c", "src"]
PACKAGES = ["torch", "numpy", "scipy", "casadi", "gymnasium", "acados_template", "leap-c"]


def _git(*args: str, cwd: Path = REPO_ROOT) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout.strip()


def code_version() -> dict:
    """Commit and dirty flag of the code this process runs."""
    if (REPO_ROOT / ".git").exists():
        status = _git("status", "--porcelain", "--untracked-files=normal", "--", *CODE_PATHS)
        return {
            "source": "git",
            "commit": _git("rev-parse", "HEAD"),
            "dirty": bool(status),
            "status": status.splitlines(),
        }
    if GCE_CODE_VERSION.exists():
        text = GCE_CODE_VERSION.read_text()
        return {"source": GCE_CODE_VERSION.name, "dirty": _stamp_dirty(text), "stamp": text}
    return {"source": "none", "dirty": True}


def _stamp_dirty(stamp: str) -> bool:
    """Read the dirty flag off gce/push_code.sh's stamp (its `git status --short` listing)."""
    in_leapc_section = False
    for line in stamp.splitlines():
        if line.startswith("leap-c uncommitted changes"):
            in_leapc_section = True  # leap-c was still a separate repo: any change counts
            continue
        match = re.match(r"^[ MADRCU?!]{2} (.+)$", line)
        if match is None:
            continue
        path = match.group(1).split(" -> ")[-1]
        if in_leapc_section or any(path.startswith(p + "/") for p in CODE_PATHS):
            return True
    return False


def _uncommitted_diff() -> str:
    """Diff of tracked changes plus the full text of untracked files under CODE_PATHS."""
    parts = [_git("diff", "HEAD", "--", *CODE_PATHS)]
    untracked = _git("ls-files", "--others", "--exclude-standard", "--", *CODE_PATHS)
    for path in untracked.splitlines():
        # --no-index exits with 1 when the files differ, which is always the case here
        parts.append(subprocess.run(
            ["git", "diff", "--no-index", "--", "/dev/null", path],
            cwd=REPO_ROOT, capture_output=True, text=True,
        ).stdout)
    return "\n".join(p for p in parts if p) + "\n"


def _acados_commit() -> str | None:
    try:
        return _git("rev-parse", "HEAD", cwd=ACADOS_ROOT)
    except Exception:
        return None


def _versions() -> dict:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def start(run_dir: Path, experiment: str, config: dict, seed: int | None = None) -> dict:
    """Write manifest.json into run_dir before the run starts; return it for finish()."""
    code = code_version()
    if code["dirty"] and os.environ.get("ALLOW_DIRTY") != "1":
        raise SystemExit(
            "refusing to start a formal run from uncommitted code "
            f"(git status of {', '.join(CODE_PATHS)} is not clean, or the VM stamp says "
            "code_dirty). Commit first, or set ALLOW_DIRTY=1 for a smoke test."
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    if code["dirty"] and code["source"] == "git":
        (run_dir / "code_diff.patch").write_text(_uncommitted_diff())

    manifest = {
        "experiment": experiment,
        "run_dir": str(run_dir),
        "seed": seed,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": [sys.executable, *sys.argv],
        "cwd": os.getcwd(),
        "code": code,
        "acados_commit": _acados_commit(),
        "packages": _versions(),
        "python": platform.python_version(),
        "host": socket.gethostname(),
        "cpu_count": os.cpu_count(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "config": config,
        "status": "running",
        "_t0": time.time(),
    }
    _write(run_dir, manifest)
    return manifest


def finish(run_dir: Path, manifest: dict, status: str, **results) -> None:
    """Complete manifest.json with the end time, wall time, exit status and headline results."""
    manifest = dict(manifest)
    manifest["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest["wall_time_s"] = round(time.time() - manifest["_t0"], 1)
    manifest["status"] = status
    manifest["results"] = results
    _write(run_dir, manifest)


def _write(run_dir: Path, manifest: dict) -> None:
    public = {k: v for k, v in manifest.items() if not k.startswith("_")}
    (run_dir / "manifest.json").write_text(json.dumps(public, indent=2, default=str) + "\n")
