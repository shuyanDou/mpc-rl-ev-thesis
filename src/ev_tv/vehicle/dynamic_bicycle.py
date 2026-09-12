"""Dynamic single-track prediction model for the DLC NMPC.

The state ordering is identical to :mod:`ev_tv.vehicle.double_track`; the control is
``[steering_rate, direct_yaw_moment]``.  A road-load feed-forward force at the target
speed represents the shared longitudinal loop inside the prediction horizon.
"""

from __future__ import annotations

from typing import Any

import casadi as ca
import numpy as np

from ev_tv.vehicle.double_track import (
    I_DELTA,
    I_PSI,
    I_VX,
    I_VY,
    I_X,
    I_Y,
    I_YAW_RATE,
    N_STATE,
)
from ev_tv.vehicle.params import VehicleParams

I_STEERING_RATE = 0
I_YAW_MOMENT = 1
N_CONTROL = 2


def _dynamics_expression(x: Any, u: Any, params: VehicleParams, target_speed: float, module: Any):
    """Backend-agnostic dynamics used by the CasADi and NumPy front-ends."""
    p = params
    vx_safe = module.sqrt(x[I_VX] ** 2 + 0.5**2)
    alpha_front = x[I_DELTA] - module.atan2(
        x[I_VY] + p.lf * x[I_YAW_RATE], vx_safe
    )
    alpha_rear = -module.atan2(x[I_VY] - p.lr * x[I_YAW_RATE], vx_safe)
    fy_front = 2.0 * p.cornering_stiffness_front * alpha_front
    fy_rear = 2.0 * p.cornering_stiffness_rear * alpha_rear

    feedforward = (
        p.aero_drag_factor * target_speed * np.sqrt(target_speed**2 + 0.5**2)
        + p.rolling_resistance_coefficient
        * p.m
        * p.g
        * np.tanh(target_speed / 0.5)
    )
    drag = p.aero_drag_factor * x[I_VX] * vx_safe
    # ``tanh`` keeps the rolling term differentiable through zero.
    rolling = p.rolling_resistance_coefficient * p.m * p.g * module.tanh(x[I_VX] / 0.5)
    c_delta = module.cos(x[I_DELTA])
    s_delta = module.sin(x[I_DELTA])

    dx = [None] * N_STATE
    dx[I_X] = x[I_VX] * module.cos(x[I_PSI]) - x[I_VY] * module.sin(x[I_PSI])
    dx[I_Y] = x[I_VX] * module.sin(x[I_PSI]) + x[I_VY] * module.cos(x[I_PSI])
    dx[I_PSI] = x[I_YAW_RATE]
    dx[I_VX] = (
        feedforward - drag - rolling - fy_front * s_delta
    ) / p.m + x[I_YAW_RATE] * x[I_VY]
    dx[I_VY] = (fy_front * c_delta + fy_rear) / p.m - x[I_YAW_RATE] * x[I_VX]
    dx[I_YAW_RATE] = (
        p.lf * fy_front * c_delta - p.lr * fy_rear + u[I_YAW_MOMENT]
    ) / p.Iz
    dx[I_DELTA] = u[I_STEERING_RATE]
    return dx


class _NumpyBackend:
    sqrt = staticmethod(np.sqrt)
    atan2 = staticmethod(np.arctan2)
    tanh = staticmethod(np.tanh)
    sin = staticmethod(np.sin)
    cos = staticmethod(np.cos)


def dynamic_bicycle_numpy(
    state: np.ndarray,
    control: np.ndarray,
    params: VehicleParams,
    target_speed: float,
) -> np.ndarray:
    state = np.asarray(state, dtype=float)
    control = np.asarray(control, dtype=float)
    if state.shape != (N_STATE,) or control.shape != (N_CONTROL,):
        raise ValueError("state must have shape (7,) and control shape (2,)")
    return np.asarray(
        _dynamics_expression(state, control, params, target_speed, _NumpyBackend), dtype=float
    )


def dynamic_bicycle_casadi(
    state: ca.SX,
    control: ca.SX,
    params: VehicleParams,
    target_speed: float,
) -> ca.SX:
    return ca.vertcat(*_dynamics_expression(state, control, params, target_speed, ca))


def sideslip_expression(state: Any, module: Any = ca):
    """Differentiable vehicle sideslip angle ``beta``."""
    return module.atan2(state[I_VY], module.sqrt(state[I_VX] ** 2 + 0.5**2))
