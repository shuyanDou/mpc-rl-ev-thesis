"""Shared longitudinal speed loop used by every DLC controller."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ev_tv.vehicle.params import VehicleParams


@dataclass
class LongitudinalSpeedPI:
    """PI speed controller with road-load feed-forward and anti-windup."""

    params: VehicleParams
    kp: float = 1800.0
    ki: float = 500.0
    force_fraction_limit: float = 0.9
    integral_limit: float = 20.0

    def __post_init__(self) -> None:
        if self.kp < 0 or self.ki < 0:
            raise ValueError("PI gains must be non-negative")
        if not 0.0 < self.force_fraction_limit <= 1.0:
            raise ValueError("force_fraction_limit must lie in (0, 1]")
        self._integral = 0.0

    @property
    def force_limit(self) -> float:
        return self.force_fraction_limit * 4.0 * self.params.wheel_force_max

    def reset(self) -> None:
        self._integral = 0.0

    def road_load(self, speed: float) -> float:
        p = self.params
        return float(
            p.aero_drag_factor * speed * abs(speed)
            + p.rolling_resistance_coefficient * p.m * p.g * np.tanh(speed / 0.5)
        )

    def act(self, speed: float, target_speed: float, dt: float) -> float:
        if dt <= 0 or target_speed < 0:
            raise ValueError("dt must be positive and target speed non-negative")
        error = float(target_speed - speed)
        candidate_integral = np.clip(
            self._integral + error * dt, -self.integral_limit, self.integral_limit
        )
        raw = self.road_load(speed) + self.kp * error + self.ki * candidate_integral
        command = float(np.clip(raw, -self.force_limit, self.force_limit))
        # Conditional integration: do not wind up farther into saturation.
        if command == raw or np.sign(error) != np.sign(raw - command):
            self._integral = float(candidate_integral)
        return command
