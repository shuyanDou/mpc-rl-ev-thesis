"""Control allocation from total longitudinal force/yaw moment to four wheel torques."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ev_tv.vehicle.params import VehicleParams

WHEEL_NAMES = ("fl", "fr", "rl", "rr")


@dataclass(frozen=True)
class AllocationResult:
    wheel_torques: np.ndarray
    wheel_forces: np.ndarray
    force_limits: np.ndarray
    requested_fx: float
    requested_mz: float
    achieved_fx: float
    achieved_mz: float
    saturated: bool
    tv_enabled: bool


def generalized_force_matrix(params: VehicleParams, steering_angle: float) -> np.ndarray:
    """Map wheel-frame longitudinal forces to body longitudinal force and yaw moment."""
    delta = float(np.clip(steering_angle, -params.steering_angle_max, params.steering_angle_max))
    c, s = np.cos(delta), np.sin(delta)
    half_track = params.track_width / 2.0
    x = np.array([params.lf, params.lf, -params.lr, -params.lr])
    y = np.array([half_track, -half_track, half_track, -half_track])
    heading = np.array([delta, delta, 0.0, 0.0])
    ch, sh = np.cos(heading), np.sin(heading)
    return np.vstack((ch, x * sh - y * ch))


class TorqueAllocator:
    """Small deterministic active-set allocator with motor/traction bounds."""

    def __init__(self, params: VehicleParams) -> None:
        self.params = params

    def force_limits(
        self,
        *,
        lateral_forces: np.ndarray | None = None,
        mu: float | None = None,
    ) -> np.ndarray:
        """Per-wheel symmetric longitudinal-force limits [N]."""
        fz = np.asarray(self.params.static_normal_loads)
        fy = np.zeros(4) if lateral_forces is None else np.asarray(lateral_forces, dtype=float)
        if fy.shape != (4,):
            raise ValueError("lateral_forces must have shape (4,)")
        mu_value = self.params.mu if mu is None else float(mu)
        if mu_value <= 0:
            raise ValueError("mu must be positive")
        friction = np.sqrt(np.maximum((mu_value * fz) ** 2 - fy**2, 0.0))
        return np.minimum(friction, self.params.wheel_force_max)

    @staticmethod
    def _bounded_minimum_norm(A: np.ndarray, b: np.ndarray, limits: np.ndarray) -> np.ndarray:
        """Solve ``A f ~= b`` with minimum norm and symmetric box bounds.

        There are only four variables.  At each iteration the most violated wheel is
        fixed at its bound and the residual equality is solved over the remaining free
        wheels.  If the request is infeasible, the returned bounded vector is the closest
        active-set solution and the caller can inspect achieved versus requested values.
        """
        f = np.zeros(4)
        free = list(range(4))
        fixed: list[int] = []
        for _ in range(5):
            residual = b - (A[:, fixed] @ f[fixed] if fixed else 0.0)
            if not free:
                break
            Af = A[:, free]
            candidate = np.linalg.pinv(Af) @ residual
            f[free] = candidate
            ratios = np.abs(f[free]) / np.maximum(limits[free], 1e-12)
            if np.all(ratios <= 1.0 + 1e-10):
                break
            local = int(np.argmax(ratios))
            idx = free.pop(local)
            f[idx] = np.copysign(limits[idx], f[idx])
            fixed.append(idx)
        return np.clip(f, -limits, limits)

    def allocate(
        self,
        fx_request: float,
        mz_request: float,
        *,
        steering_angle: float = 0.0,
        tv_enabled: bool = True,
        lateral_forces: np.ndarray | None = None,
        mu: float | None = None,
    ) -> AllocationResult:
        limits = self.force_limits(lateral_forces=lateral_forces, mu=mu)
        A = generalized_force_matrix(self.params, steering_angle)
        requested_fx = float(fx_request)
        requested_mz = float(
            np.clip(mz_request, -self.params.yaw_moment_max, self.params.yaw_moment_max)
            if tv_enabled
            else 0.0
        )

        if tv_enabled:
            wheel_forces = self._bounded_minimum_norm(
                A, np.array([requested_fx, requested_mz]), limits
            )
        else:
            # Static axle-load split with exact left/right equality.
            front_fraction = self.params.lr / self.params.wheelbase
            requested = np.array(
                [
                    requested_fx * front_fraction / 2.0,
                    requested_fx * front_fraction / 2.0,
                    requested_fx * (1.0 - front_fraction) / 2.0,
                    requested_fx * (1.0 - front_fraction) / 2.0,
                ]
            )
            wheel_forces = np.clip(requested, -limits, limits)

        achieved = A @ wheel_forces
        wheel_torques = wheel_forces * self.params.wheel_radius
        saturated = bool(
            np.any(np.isclose(np.abs(wheel_forces), limits, rtol=1e-7, atol=1e-7))
        )
        return AllocationResult(
            wheel_torques=wheel_torques,
            wheel_forces=wheel_forces,
            force_limits=limits,
            requested_fx=requested_fx,
            requested_mz=requested_mz,
            achieved_fx=float(achieved[0]),
            achieved_mz=float(achieved[1]),
            saturated=saturated,
            tv_enabled=tv_enabled,
        )
