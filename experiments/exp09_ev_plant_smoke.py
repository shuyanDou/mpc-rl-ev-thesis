"""Open-loop physical smoke tests for the full-size double-track EV plant.

This is the first experiment on the restored proposal route.  It exercises the same
plant, speed loop, and torque allocator later used by MPC and RL.  No mini-car or
LEAP-C controller is involved.
"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ev_tv.controllers.speed import LongitudinalSpeedPI
from ev_tv.vehicle.double_track import DoubleTrackPlant
from ev_tv.vehicle.params import VehicleParams
from ev_tv.vehicle.torque_allocator import TorqueAllocator


def run_case(*, yaw_moment: float, step_steer: bool, duration: float = 4.0) -> dict[str, np.ndarray]:
    params = VehicleParams()
    dt = 0.01
    plant = DoubleTrackPlant(params, dt=dt, num_substeps=2)
    allocator = TorqueAllocator(params)
    speed = LongitudinalSpeedPI(params)
    target = 70.0 / 3.6
    state = plant.initial_state(speed=target)
    n_steps = int(round(duration / dt))

    states = [state.copy()]
    commands: list[np.ndarray] = []
    achieved: list[np.ndarray] = []
    utilization: list[float] = []
    for k in range(n_steps):
        time = k * dt
        steer_rate = 0.12 if step_steer and 0.5 <= time < 0.9 else 0.0
        requested_mz = yaw_moment if 0.5 <= time < 1.5 else 0.0
        fx = speed.act(state[3], target, dt)
        allocation = allocator.allocate(
            fx,
            requested_mz,
            steering_angle=state[6],
            tv_enabled=True,
        )
        state, diag = plant.step(state, allocation.wheel_torques, steer_rate)
        states.append(state.copy())
        commands.append(np.array([steer_rate, requested_mz]))
        achieved.append(np.array([allocation.achieved_fx, diag.total_yaw_moment]))
        utilization.append(float(np.max(diag.tyre_utilization)))

    return {
        "time": np.arange(n_steps + 1) * dt,
        "state": np.asarray(states),
        "command": np.asarray(commands),
        "achieved": np.asarray(achieved),
        "utilization": np.asarray(utilization),
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("output/exp09_ev_plant_smoke"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    steer = run_case(yaw_moment=0.0, step_steer=True)
    yaw = run_case(yaw_moment=1500.0, step_steer=False)
    np.savez_compressed(args.output / "plant_smoke.npz", steer=steer, yaw=yaw)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes[0, 0].plot(steer["state"][:, 0], steer["state"][:, 1], label="step steer")
    axes[0, 0].plot(yaw["state"][:, 0], yaw["state"][:, 1], label="+1500 N m TV")
    axes[0, 0].set(xlabel="X [m]", ylabel="Y [m]", title="Vehicle path")
    axes[0, 0].legend()

    axes[0, 1].plot(steer["time"], steer["state"][:, 5], label="step steer")
    axes[0, 1].plot(yaw["time"], yaw["state"][:, 5], label="TV moment")
    axes[0, 1].set(xlabel="time [s]", ylabel="yaw rate [rad/s]", title="Yaw response")
    axes[0, 1].legend()

    axes[1, 0].plot(steer["time"], steer["state"][:, 3], label="step steer")
    axes[1, 0].plot(yaw["time"], yaw["state"][:, 3], label="TV moment")
    axes[1, 0].axhline(70.0 / 3.6, color="k", ls="--", lw=0.8)
    axes[1, 0].set(xlabel="time [s]", ylabel="speed [m/s]", title="Shared PI speed loop")

    axes[1, 1].plot(steer["time"][:-1], steer["utilization"], label="step steer")
    axes[1, 1].plot(yaw["time"][:-1], yaw["utilization"], label="TV moment")
    axes[1, 1].axhline(1.0, color="r", ls="--", lw=0.8)
    axes[1, 1].set(xlabel="time [s]", ylabel="max utilization", title="Tyre limit")
    axes[1, 1].legend()

    fig.tight_layout()
    fig.savefig(args.output / "plant_smoke.png", dpi=180)
    print(args.output / "plant_smoke.png")


if __name__ == "__main__":
    main()
