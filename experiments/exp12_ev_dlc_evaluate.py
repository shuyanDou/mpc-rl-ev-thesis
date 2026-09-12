"""Run the locked EV-DLC evaluation matrix and write traceable episode CSV rows.

The learned policies are always trained on the nominal plant.  During evaluation
the controller model remains nominal while the nonlinear double-track plant is
changed to ``mu=0.7`` or 80-percent lateral tyre stiffness.  Evaluation seeds are
paired across every method and TV mode.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("ACADOS_SOURCE_DIR", str(_REPO / "external" / "acados"))
_ACADOS_LIB = str(_REPO / "external" / "acados" / "lib")
if _ACADOS_LIB not in os.environ.get("LD_LIBRARY_PATH", ""):
    os.environ["LD_LIBRARY_PATH"] = _ACADOS_LIB + os.pathsep + os.environ.get(
        "LD_LIBRARY_PATH", ""
    )
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ev_tv_matplotlib")

import numpy as np

from ev_tv.controllers.dlc_mpc import DLCMPCController
from ev_tv.controllers.sac import DLCSACController
from ev_tv.envs.dlc_env import DLCEnv
from ev_tv.metrics.dlc import rollout_controller
from ev_tv.reference.dlc import DLCReference
from ev_tv.vehicle.params import VehicleParams


METHODS = ("pure_mpc", "pure_sac", "residual_sac")


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def plant_conditions(nominal: VehicleParams) -> dict[str, VehicleParams]:
    return {
        "nominal": nominal,
        "mu_0p7": nominal.with_overrides(mu=0.7),
        "cornering_stiffness_0p8": nominal.with_overrides(
            cornering_stiffness_front=0.8 * nominal.cornering_stiffness_front,
            cornering_stiffness_rear=0.8 * nominal.cornering_stiffness_rear,
        ),
    }


def learned_checkpoint(
    training_root: Path, method: str, tv_enabled: bool, seed: int, checkpoint: str
) -> Path:
    tv = "on" if tv_enabled else "off"
    return training_root / method / f"tv_{tv}" / f"seed_{seed}" / f"{checkpoint}_pi.ckpt"


def parse_ints(value: str) -> list[int]:
    return [int(part) for part in value.split(",") if part.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-root", type=Path, default=Path("output/exp11_ev_dlc_sac")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("output/exp12_ev_dlc_evaluate")
    )
    parser.add_argument("--speed-kmh", type=float, default=70.0)
    parser.add_argument("--training-seeds", type=parse_ints, default=[0, 1, 2])
    parser.add_argument("--evaluation-seeds", type=parse_ints, default=list(range(10)))
    parser.add_argument("--checkpoint", choices=["best", "last"], default="best")
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    trajectory_dir = args.output / "trajectories"
    trajectory_dir.mkdir(exist_ok=True)
    code_dir = args.output / "controller_code"
    nominal = VehicleParams()
    reference = DLCReference(target_speed=args.speed_kmh / 3.6)
    commit = git_commit()

    rows: list[dict] = []
    checkpoint_records: list[dict] = []
    for tv_enabled in (False, True):
        tv_label = "on" if tv_enabled else "off"
        controllers: list[tuple[str, int, object]] = []
        if "pure_mpc" in args.methods:
            controllers.append(
                (
                    "pure_mpc",
                    -1,
                    DLCMPCController(
                        nominal,
                        reference,
                        tv_enabled=tv_enabled,
                        export_dir=code_dir / f"mpc_tv_{tv_label}",
                    ),
                )
            )

        for method in ("pure_sac", "residual_sac"):
            if method not in args.methods:
                continue
            for training_seed in args.training_seeds:
                checkpoint = learned_checkpoint(
                    args.training_root, method, tv_enabled, training_seed, args.checkpoint
                )
                if not checkpoint.exists():
                    message = f"missing checkpoint: {checkpoint}"
                    if args.allow_missing:
                        print(f"skip: {message}")
                        continue
                    raise FileNotFoundError(message)
                baseline = None
                if method == "residual_sac":
                    baseline = DLCMPCController(
                        nominal,
                        reference,
                        tv_enabled=tv_enabled,
                        export_dir=code_dir / f"residual_tv_{tv_label}_seed_{training_seed}",
                    )
                controller = DLCSACController(
                    nominal,
                    reference,
                    tv_enabled=tv_enabled,
                    checkpoint=checkpoint,
                    baseline=baseline,
                    residual_fraction=0.2,
                )
                controllers.append((method, training_seed, controller))
                checkpoint_records.append(
                    {
                        "method": method,
                        "tv_enabled": tv_enabled,
                        "training_seed": training_seed,
                        "path": str(checkpoint.resolve()),
                        "sha256": sha256(checkpoint),
                    }
                )

        for method, training_seed, controller in controllers:
            for condition, plant_params in plant_conditions(nominal).items():
                for evaluation_seed in args.evaluation_seeds:
                    env = DLCEnv(
                        plant_params,
                        reference,
                        tv_enabled=tv_enabled,
                        randomize_initial=True,
                    )
                    rollout = rollout_controller(
                        env,
                        controller,
                        seed=evaluation_seed,
                        method=method,
                        plant_condition=condition,
                    )
                    row = rollout.summary.to_dict()
                    row.update(
                        {
                            "training_seed": training_seed,
                            "checkpoint": args.checkpoint if training_seed >= 0 else "fixed",
                            "git_commit": commit,
                        }
                    )
                    rows.append(row)
                    uid = (
                        f"{method}_tv_{tv_label}_{condition}_train_{training_seed}_"
                        f"eval_{evaluation_seed}"
                    )
                    np.savez_compressed(
                        trajectory_dir / f"{uid}.npz",
                        states=rollout.states,
                        actions=rollout.actions,
                        rewards=rollout.rewards,
                    )
                    print(
                        f"{uid}: success={row['success']} "
                        f"ey_rms={row['lateral_rms_m']:.3f} m"
                    )
                    env.close()

    if not rows:
        raise RuntimeError("evaluation produced no rows")
    csv_path = args.output / "episodes.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    manifest = {
        "protocol": "EV_TV_DLC_PROTOCOL.md",
        "git_commit": commit,
        "speed_kmh": args.speed_kmh,
        "training_seeds": args.training_seeds,
        "evaluation_seeds": args.evaluation_seeds,
        "methods": args.methods,
        "tv_modes": [False, True],
        "plant_conditions": list(plant_conditions(nominal)),
        "checkpoint_kind": args.checkpoint,
        "rows": len(rows),
        "checkpoints": checkpoint_records,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"wrote {len(rows)} episode rows to {csv_path}")


if __name__ == "__main__":
    main()
