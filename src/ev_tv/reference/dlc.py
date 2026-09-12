"""Smooth double-lane-change reference for the full-size EV experiments.

The repository's original cone file labels its dimensions as approximate.  Until
official ISO 3888-1 dimensions are verified, this class deliberately calls the route
``ISO 3888-1-inspired``.  Two quintic transitions give continuous position, heading,
and curvature, which are required by both MPC and the RL preview observation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ev_tv.vehicle.params import VehicleParams


# Fixed normalization shared by pure SAC and residual SAC.  Keeping this next to
# the observation definition prevents training and offline evaluation from silently
# using different scales.
DLC_OBSERVATION_SCALE = np.array(
    [0.7, 0.2, 5.0, 5.0, 1.0, 0.7, 1.0, 0.05, 0.05, 0.05, 1.0, 6000.0],
    dtype=float,
)


def wrap_angle(angle: np.ndarray | float) -> np.ndarray | float:
    """Wrap angles to ``[-pi, pi)`` while preserving scalar inputs."""
    wrapped = (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi
    return float(wrapped) if np.ndim(angle) == 0 else wrapped


@dataclass(frozen=True)
class DLCReferenceSample:
    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    curvature: np.ndarray
    speed: np.ndarray
    corridor_half_width: np.ndarray


@dataclass(frozen=True)
class DLCReference:
    """Analytic, finite-length, ISO-inspired double-lane-change centreline."""

    length: float = 125.0
    lane_offset: float = 3.5
    first_transition: tuple[float, float] = (15.0, 40.0)
    second_transition: tuple[float, float] = (60.0, 85.0)
    target_speed: float = 70.0 / 3.6
    corridor_half_width: float = 1.75
    name: str = "iso3888_1_inspired"

    def __post_init__(self) -> None:
        a0, a1 = self.first_transition
        b0, b1 = self.second_transition
        if not (0.0 <= a0 < a1 <= b0 < b1 <= self.length):
            raise ValueError("DLC transition intervals must be ordered within the route")
        if self.lane_offset < 0 or self.target_speed <= 0 or self.corridor_half_width <= 0:
            raise ValueError("lane offset must be non-negative; speed and width must be positive")

    @staticmethod
    def _smoothstep(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Quintic smoothstep and derivatives with respect to its unit argument."""
        h = 6.0 * t**5 - 15.0 * t**4 + 10.0 * t**3
        dh = 30.0 * t**4 - 60.0 * t**3 + 30.0 * t**2
        ddh = 120.0 * t**3 - 180.0 * t**2 + 60.0 * t
        return h, dh, ddh

    def _geometry(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=float)
        y = np.zeros_like(x)
        dy = np.zeros_like(x)
        ddy = np.zeros_like(x)

        a0, a1 = self.first_transition
        first = (x > a0) & (x < a1)
        after_first = x >= a1
        y[after_first] = self.lane_offset
        if np.any(first):
            scale = a1 - a0
            t = (x[first] - a0) / scale
            h, dh, ddh = self._smoothstep(t)
            y[first] = self.lane_offset * h
            dy[first] = self.lane_offset * dh / scale
            ddy[first] = self.lane_offset * ddh / scale**2

        b0, b1 = self.second_transition
        second = (x > b0) & (x < b1)
        after_second = x >= b1
        y[after_second] = 0.0
        if np.any(second):
            scale = b1 - b0
            t = (x[second] - b0) / scale
            h, dh, ddh = self._smoothstep(t)
            y[second] = self.lane_offset * (1.0 - h)
            dy[second] = -self.lane_offset * dh / scale
            ddy[second] = -self.lane_offset * ddh / scale**2
        return y, dy, ddy

    def sample(self, x: np.ndarray | float) -> DLCReferenceSample:
        """Evaluate centreline position, heading, curvature, speed, and corridor."""
        x_arr = np.atleast_1d(np.asarray(x, dtype=float))
        x_eval = np.clip(x_arr, 0.0, self.length)
        y, dy, ddy = self._geometry(x_eval)
        heading = np.arctan(dy)
        curvature = ddy / np.power(1.0 + dy**2, 1.5)
        return DLCReferenceSample(
            x=x_eval,
            y=y,
            heading=heading,
            curvature=curvature,
            speed=np.full_like(x_eval, self.target_speed),
            corridor_half_width=np.full_like(x_eval, self.corridor_half_width),
        )

    def horizon(self, x0: float, *, dt: float, steps: int, speed: float | None = None) -> DLCReferenceSample:
        """Sample a time-spaced preview horizon using a constant speed prediction."""
        if dt <= 0 or steps < 1:
            raise ValueError("dt must be positive and steps must be at least one")
        preview_speed = self.target_speed if speed is None else max(float(speed), 0.0)
        return self.sample(float(x0) + preview_speed * dt * np.arange(steps + 1))

    def tracking_errors(self, state: np.ndarray) -> tuple[float, float]:
        """Return approximate signed lateral and wrapped heading errors."""
        state = np.asarray(state, dtype=float)
        if state.shape != (7,):
            raise ValueError("state must have shape (7,)")
        ref = self.sample(state[0])
        heading = float(ref.heading[0])
        lateral = float((state[1] - ref.y[0]) * np.cos(heading))
        return lateral, float(wrap_angle(state[2] - heading))

    def vehicle_clearance(self, state: np.ndarray, params: VehicleParams) -> float:
        """Signed clearance between a rectangular vehicle footprint and corridor edge."""
        lateral, heading_error = self.tracking_errors(state)
        projected_half_width = (
            0.5 * params.vehicle_width * abs(np.cos(heading_error))
            + 0.5 * params.vehicle_length * abs(np.sin(heading_error))
        )
        return float(self.corridor_half_width - abs(lateral) - projected_half_width)

    def contains_vehicle(self, state: np.ndarray, params: VehicleParams) -> bool:
        return self.vehicle_clearance(state, params) >= 0.0

    @property
    def path_length(self) -> float:
        """Numerical centreline arc length [m]."""
        x = np.linspace(0.0, self.length, 4001)
        _, dy, _ = self._geometry(x)
        return float(np.trapezoid(np.sqrt(1.0 + dy**2), x))

    def policy_observation(
        self,
        state: np.ndarray,
        previous_action: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return the locked 12-value observation used by both learned methods."""
        state = np.asarray(state, dtype=float)
        previous = np.zeros(2) if previous_action is None else np.asarray(previous_action, dtype=float)
        if previous.shape != (2,):
            raise ValueError("previous_action must have shape (2,)")
        lateral, heading = self.tracking_errors(state)
        preview = self.sample(state[0] + np.array([5.0, 15.0, 30.0])).curvature
        return np.array(
            [
                lateral,
                heading,
                state[3] - self.target_speed,
                state[4],
                state[5],
                state[6],
                np.clip(state[0] / self.length, 0.0, 1.0),
                *preview,
                *previous,
            ],
            dtype=float,
        )
