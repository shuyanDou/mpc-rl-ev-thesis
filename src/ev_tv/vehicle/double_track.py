"""Seven-state nonlinear double-track plant for the EV DLC experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ev_tv.vehicle.params import VehicleParams
from ev_tv.vehicle.tyre import BrushTyre

I_X = 0
I_Y = 1
I_PSI = 2
I_VX = 3
I_VY = 4
I_YAW_RATE = 5
I_DELTA = 6
N_STATE = 7
N_WHEELS = 4


@dataclass(frozen=True)
class PlantDiagnostics:
    slip_angles: np.ndarray
    fx_wheel: np.ndarray
    fy_wheel: np.ndarray
    fx_body: np.ndarray
    fy_body: np.ndarray
    normal_loads: np.ndarray
    tyre_utilization: np.ndarray
    saturated: np.ndarray
    total_fx_body: float
    total_fy_body: float
    total_yaw_moment: float
    beta: float


class DoubleTrackPlant:
    """Rigid planar body with four nonlinear tyre contact patches.

    Wheel torques are direct inputs.  Wheel rotational states are intentionally absent;
    torque is converted into requested longitudinal contact force and then combined with
    the lateral brush demand under a shared friction limit.
    """

    def __init__(
        self,
        params: VehicleParams | None = None,
        *,
        dt: float = 0.01,
        num_substeps: int = 2,
        tyre: BrushTyre | None = None,
    ) -> None:
        if dt <= 0 or num_substeps < 1:
            raise ValueError("dt must be positive and num_substeps at least one")
        self.params = VehicleParams() if params is None else params
        self.dt = float(dt)
        self.num_substeps = int(num_substeps)
        self.tyre = BrushTyre() if tyre is None else tyre

    @property
    def wheel_positions(self) -> tuple[np.ndarray, np.ndarray]:
        p = self.params
        half_track = p.track_width / 2.0
        return (
            np.array([p.lf, p.lf, -p.lr, -p.lr]),
            np.array([half_track, -half_track, half_track, -half_track]),
        )

    def _forces(self, state: np.ndarray, wheel_torques: np.ndarray) -> PlantDiagnostics:
        p = self.params
        state = np.asarray(state, dtype=float)
        torques = np.asarray(wheel_torques, dtype=float)
        if state.shape != (N_STATE,) or torques.shape != (N_WHEELS,):
            raise ValueError("state must have shape (7,) and wheel_torques shape (4,)")

        delta = float(np.clip(state[I_DELTA], -p.steering_angle_max, p.steering_angle_max))
        heading = np.array([delta, delta, 0.0, 0.0])
        ch, sh = np.cos(heading), np.sin(heading)
        x_pos, y_pos = self.wheel_positions

        vx_contact = state[I_VX] - state[I_YAW_RATE] * y_pos
        vy_contact = state[I_VY] + state[I_YAW_RATE] * x_pos
        vx_wheel = ch * vx_contact + sh * vy_contact
        vy_wheel = -sh * vx_contact + ch * vy_contact
        slip_angles = -np.arctan2(vy_wheel, np.maximum(np.abs(vx_wheel), 0.5))

        torque_limit = p.wheel_torque_max
        fx_request = np.clip(torques, -torque_limit, torque_limit) / p.wheel_radius
        fz = np.asarray(p.static_normal_loads)
        stiffness = np.array(
            [
                p.cornering_stiffness_front,
                p.cornering_stiffness_front,
                p.cornering_stiffness_rear,
                p.cornering_stiffness_rear,
            ]
        )
        tyre_result = self.tyre.forces(slip_angles, fx_request, fz, p.mu, stiffness)

        fx_body = ch * tyre_result.fx - sh * tyre_result.fy
        fy_body = sh * tyre_result.fx + ch * tyre_result.fy
        tyre_yaw = x_pos * fy_body - y_pos * fx_body
        beta = float(np.arctan2(state[I_VY], max(abs(state[I_VX]), 0.5)))
        return PlantDiagnostics(
            slip_angles=slip_angles,
            fx_wheel=tyre_result.fx,
            fy_wheel=tyre_result.fy,
            fx_body=fx_body,
            fy_body=fy_body,
            normal_loads=fz,
            tyre_utilization=tyre_result.utilization,
            saturated=tyre_result.saturated,
            total_fx_body=float(np.sum(fx_body)),
            total_fy_body=float(np.sum(fy_body)),
            total_yaw_moment=float(np.sum(tyre_yaw)),
            beta=beta,
        )

    def derivative(
        self,
        state: np.ndarray,
        wheel_torques: np.ndarray,
        steering_rate: float,
    ) -> np.ndarray:
        """Continuous rigid-body dynamics in the body and inertial frames."""
        p = self.params
        state = np.asarray(state, dtype=float)
        diag = self._forces(state, wheel_torques)
        vx, vy, yaw_rate, psi = (
            state[I_VX],
            state[I_VY],
            state[I_YAW_RATE],
            state[I_PSI],
        )
        drag = p.aero_drag_factor * vx * abs(vx)
        rolling = p.rolling_resistance_coefficient * p.m * p.g * np.tanh(vx / 0.5)

        derivative = np.zeros(N_STATE)
        derivative[I_X] = vx * np.cos(psi) - vy * np.sin(psi)
        derivative[I_Y] = vx * np.sin(psi) + vy * np.cos(psi)
        derivative[I_PSI] = yaw_rate
        derivative[I_VX] = (diag.total_fx_body - drag - rolling) / p.m + yaw_rate * vy
        derivative[I_VY] = diag.total_fy_body / p.m - yaw_rate * vx
        derivative[I_YAW_RATE] = diag.total_yaw_moment / p.Iz
        derivative[I_DELTA] = float(
            np.clip(steering_rate, -p.steering_rate_max, p.steering_rate_max)
        )
        return derivative

    def step(
        self,
        state: np.ndarray,
        wheel_torques: np.ndarray,
        steering_rate: float,
    ) -> tuple[np.ndarray, PlantDiagnostics]:
        """Advance one plant sample with RK4 and return end-of-step diagnostics."""
        p = self.params
        state_next = np.asarray(state, dtype=float).copy()
        torques = np.clip(
            np.asarray(wheel_torques, dtype=float), -p.wheel_torque_max, p.wheel_torque_max
        )
        if state_next.shape != (N_STATE,) or torques.shape != (N_WHEELS,):
            raise ValueError("state must have shape (7,) and wheel_torques shape (4,)")
        steer_rate = float(np.clip(steering_rate, -p.steering_rate_max, p.steering_rate_max))
        h = self.dt / self.num_substeps
        for _ in range(self.num_substeps):
            f = lambda x: self.derivative(x, torques, steer_rate)
            k1 = f(state_next)
            k2 = f(state_next + 0.5 * h * k1)
            k3 = f(state_next + 0.5 * h * k2)
            k4 = f(state_next + h * k3)
            state_next = state_next + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
            state_next[I_DELTA] = np.clip(
                state_next[I_DELTA], -p.steering_angle_max, p.steering_angle_max
            )
        if not np.all(np.isfinite(state_next)):
            raise FloatingPointError("double-track integration produced a non-finite state")
        return state_next, self._forces(state_next, torques)

    def initial_state(self, *, speed: float, x: float = 0.0, y: float = 0.0) -> np.ndarray:
        if speed <= 0:
            raise ValueError("initial speed must be positive")
        return np.array([x, y, 0.0, speed, 0.0, 0.0, 0.0], dtype=float)
