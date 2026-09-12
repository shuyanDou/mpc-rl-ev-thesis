"""Run the first pure-MPC DLC baselines with torque vectoring on and off."""

from __future__ import annotations

from argparse import ArgumentParser
from csv import DictWriter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ev_tv.controllers.dlc_mpc import DLCMPCController
from ev_tv.envs.dlc_env import DLCEnv
from ev_tv.metrics.dlc import rollout_controller
from ev_tv.reference.dlc import DLCReference
from ev_tv.vehicle.params import VehicleParams


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--speed-kmh", type=float, default=50.0)
    parser.add_argument("--horizon-steps", type=int, default=30)
    parser.add_argument("--horizon-time", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("output/exp10_ev_dlc_mpc"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    params = VehicleParams()
    reference = DLCReference(target_speed=args.speed_kmh / 3.6)
    rollouts = []
    for tv_enabled in (False, True):
        env = DLCEnv(params, reference, tv_enabled=tv_enabled)
        controller = DLCMPCController(
            params,
            reference,
            N_horizon=args.horizon_steps,
            T_horizon=args.horizon_time,
            tv_enabled=tv_enabled,
        )
        rollout = rollout_controller(env, controller, seed=args.seed)
        rollouts.append(rollout)
        label = "tv_on" if tv_enabled else "tv_off"
        np.savez_compressed(
            args.output / f"{label}_{args.speed_kmh:g}kmh.npz",
            states=rollout.states,
            actions=rollout.actions,
            rewards=rollout.rewards,
        )
        print(label, rollout.summary.to_dict())

    csv_path = args.output / f"summary_{args.speed_kmh:g}kmh.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = DictWriter(handle, fieldnames=list(rollouts[0].summary.to_dict()))
        writer.writeheader()
        writer.writerows(item.summary.to_dict() for item in rollouts)

    x = np.linspace(0.0, reference.length, 1000)
    ref = reference.sample(x)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=False)
    axes[0].plot(x, ref.y, "k--", label="reference")
    axes[0].plot(x, ref.y + reference.corridor_half_width, color="0.7")
    axes[0].plot(x, ref.y - reference.corridor_half_width, color="0.7")
    for rollout in rollouts:
        label = "TV on" if rollout.summary.tv_enabled else "TV off"
        axes[0].plot(rollout.states[:, 0], rollout.states[:, 1], label=label)
        axes[1].plot(
            np.arange(len(rollout.actions)) * 0.05,
            rollout.actions[:, 1],
            label=label,
        )
    axes[0].set(xlabel="X [m]", ylabel="Y [m]", title=f"DLC at {args.speed_kmh:g} km/h")
    axes[0].legend()
    axes[1].set(xlabel="time [s]", ylabel="requested yaw moment [N m]")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(args.output / f"mpc_{args.speed_kmh:g}kmh.png", dpi=180)
    print(csv_path)


if __name__ == "__main__":
    main()
