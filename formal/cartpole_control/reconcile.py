"""Check that formal/cartpole_control/train.py is the same experiment as the July laptop run.

1. Config: build_cfg() must equal leap-c's scripts/run_sac_fop.py create_cfg() for
   `--env cartpole --variant fop --with-val`, field by field (ckpt_modus excepted, see train.py).
2. Numbers: train.py is run for --steps steps (default 10 000, i.e. the validations at step 0
   and 10 000) and its val_log.csv is compared with the 2026-07-23 run
   output/cartpole_fop_200k_seed0, seed 0.

Identical numbers mean neither the new script nor the leap-c edits made since July changed
cartpole. A difference is reported, not hidden: then the July run is no longer a valid
reference and only the formal runs count.

    ALLOW_DIRTY=1 python -m formal.cartpole_control.reconcile
"""

import argparse
import csv
import importlib.util
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from formal.cartpole_control.train import EXPERIMENT, build_cfg
from formal.common.paths import LEAPC_ROOT, REPO_ROOT, run_dir

JULY_RUN = REPO_ROOT / "output" / "cartpole_fop_200k_seed0"
IGNORED_FIELDS = {"trainer.ckpt_modus"}


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = tuple(v) if isinstance(v, list) else v
    return out


def compare_configs(seed: int) -> list[str]:
    spec = importlib.util.spec_from_file_location("run_sac_fop", LEAPC_ROOT / "scripts" / "run_sac_fop.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    old = _flatten(asdict(module.create_cfg("cartpole", None, seed, "fop", "best")))
    new = _flatten(asdict(build_cfg(seed)))
    return [
        f"{k}: run_sac_fop.py={old.get(k)!r} formal={new.get(k)!r}"
        for k in sorted(old.keys() | new.keys())
        if k not in IGNORED_FIELDS and old.get(k) != new.get(k)
    ]


def _val_rows(path: Path) -> dict[int, dict]:
    with open(path) as f:
        return {int(float(r["timestamp"])): r for r in csv.DictReader(f)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--run-name", default="reconcile_july_seed0")
    args = parser.parse_args()

    config_diffs = compare_configs(seed=0)
    print("config differences:", *(config_diffs or ["none"]), sep="\n  ")

    out = run_dir(EXPERIMENT, args.run_name)
    if not out.exists():
        subprocess.run(
            [sys.executable, "-m", "formal.cartpole_control.train", "--seed", "0",
             "--steps", str(args.steps), "--out", str(out)],
            cwd=REPO_ROOT, check=True,
        )
    july, new = _val_rows(JULY_RUN / "val_log.csv"), _val_rows(out / "val_log.csv")
    rows = []
    for step in sorted(new):
        if step in july:
            j, n = july[step], new[step]
            rows.append({
                "step": step,
                "july_score": float(j["score"]), "formal_score": float(n["score"]),
                "abs_diff": abs(float(j["score"]) - float(n["score"])),
                "july_length": float(j["length"]), "formal_length": float(n["length"]),
            })
    print(f"\n{'step':>7} {'July score':>14} {'formal score':>14} {'|diff|':>10}")
    for r in rows:
        print(f"{r['step']:>7} {r['july_score']:14.6f} {r['formal_score']:14.6f} {r['abs_diff']:10.2e}")
    worst = max((r["abs_diff"] for r in rows), default=float("nan"))
    verdict = (
        "identical" if worst == 0.0
        else "round-off" if worst < 1e-4
        else "different"
    )
    print(f"\nverdict: {verdict} (largest |diff| = {worst:.3g})")
    (out / "reconcile.json").write_text(json.dumps(
        {"config_differences": config_diffs, "ignored_fields": sorted(IGNORED_FIELDS),
         "july_run": str(JULY_RUN), "rows": rows, "verdict": verdict}, indent=2) + "\n")


if __name__ == "__main__":
    main()
